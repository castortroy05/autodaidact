"""
Ensemble Agent Framework

This module provides ensemble methods for combining multiple agents to
improve robustness and performance.
"""

import numpy as np
from collections import defaultdict, Counter
from scipy import stats
import torch

from autodaidact.autolearn.agents.base_agent import BaseAgent


class EnsembleAgent(BaseAgent):
    """
    Base class for ensemble agents that combine multiple base agents.
    """

    def __init__(self, agents, method="voting"):
        """
        Initialize ensemble agent.

        Parameters:
            agents (list): List of base agents
            method (str): Ensemble method ('voting', 'averaging', 'weighted')
        """
        super().__init__()
        self.agents = agents
        self.method = method
        self.weights = None

    def select_action(self, state, training=True):
        """
        Select action using ensemble method.

        Parameters:
            state: Current state
            training (bool): Whether in training mode

        Returns:
            Selected action
        """
        raise NotImplementedError("Subclasses must implement select_action")

    def learn(self, state, action, reward, next_state, done):
        """
        Update all base agents.

        Parameters:
            state: State before action
            action: Action taken
            reward: Reward received
            next_state: State after action
            done: Whether episode ended
        """
        for agent in self.agents:
            agent.learn(state, action, reward, next_state, done)

    def reset(self):
        """Reset all base agents."""
        for agent in self.agents:
            agent.reset()


class VotingEnsemble(EnsembleAgent):
    """
    Ensemble agent using majority voting for action selection.

    Best for discrete action spaces.
    """

    def __init__(self, agents, weighted=False, weights=None):
        """
        Initialize voting ensemble.

        Parameters:
            agents (list): List of base agents
            weighted (bool): Whether to use weighted voting
            weights (list): Weights for each agent (if weighted=True)
        """
        super().__init__(agents, method="voting")
        self.weighted = weighted

        if weighted:
            if weights is None:
                # Equal weights by default
                self.weights = np.ones(len(agents)) / len(agents)
            else:
                self.weights = np.array(weights)
                self.weights /= self.weights.sum()  # Normalize
        else:
            self.weights = None

    def select_action(self, state, training=True):
        """
        Select action by majority voting.

        Parameters:
            state: Current state
            training (bool): Whether in training mode

        Returns:
            Selected action (int)
        """
        # Get action from each agent
        actions = [agent.select_action(state, training) for agent in self.agents]

        if self.weighted:
            # Weighted voting
            action_scores = defaultdict(float)
            for action, weight in zip(actions, self.weights):
                action_scores[action] += weight

            # Select action with highest weighted vote
            return max(action_scores.items(), key=lambda x: x[1])[0]
        else:
            # Majority voting
            return Counter(actions).most_common(1)[0][0]


class AveragingEnsemble(EnsembleAgent):
    """
    Ensemble agent using action averaging.

    Best for continuous action spaces.
    """

    def __init__(self, agents, weights=None):
        """
        Initialize averaging ensemble.

        Parameters:
            agents (list): List of base agents
            weights (list): Weights for each agent
        """
        super().__init__(agents, method="averaging")

        if weights is None:
            self.weights = np.ones(len(agents)) / len(agents)
        else:
            self.weights = np.array(weights)
            self.weights /= self.weights.sum()

    def select_action(self, state, training=True):
        """
        Select action by weighted averaging.

        Parameters:
            state: Current state
            training (bool): Whether in training mode

        Returns:
            Selected action (array)
        """
        actions = [agent.select_action(state, training) for agent in self.agents]
        actions = np.array(actions)

        # Weighted average
        weighted_action = np.average(actions, axis=0, weights=self.weights)
        return weighted_action


class BoltzmannEnsemble(EnsembleAgent):
    """
    Ensemble agent using Boltzmann exploration over agent Q-values.

    Combines Q-values from multiple agents using softmax weighting.
    """

    def __init__(self, agents, temperature=1.0):
        """
        Initialize Boltzmann ensemble.

        Parameters:
            agents (list): List of DQN-style agents with Q-networks
            temperature (float): Temperature for softmax
        """
        super().__init__(agents, method="boltzmann")
        self.temperature = temperature

    def select_action(self, state, training=True):
        """
        Select action using Boltzmann exploration over ensemble Q-values.

        Parameters:
            state: Current state
            training (bool): Whether in training mode

        Returns:
            Selected action (int)
        """
        state_tensor = torch.FloatTensor(state).unsqueeze(0)

        # Get Q-values from each agent
        q_values_list = []
        for agent in self.agents:
            if hasattr(agent, "q_network"):
                with torch.no_grad():
                    q_vals = agent.q_network(state_tensor.to(agent.device))
                    q_values_list.append(q_vals.cpu().numpy()[0])

        if not q_values_list:
            # Fallback to first agent if no Q-networks
            return self.agents[0].select_action(state, training)

        # Average Q-values
        avg_q_values = np.mean(q_values_list, axis=0)

        # Boltzmann selection
        exp_q = np.exp(avg_q_values / self.temperature)
        probs = exp_q / exp_q.sum()

        # Sample action
        action = np.random.choice(len(probs), p=probs)
        return action


class StackingEnsemble(BaseAgent):
    """
    Stacking ensemble that uses a meta-learner to combine base agent predictions.

    The meta-learner learns to optimally weight base agents based on their
    predictions and the current state.
    """

    def __init__(self, base_agents, meta_agent):
        """
        Initialize stacking ensemble.

        Parameters:
            base_agents (list): List of base-level agents
            meta_agent: Meta-level agent that combines base agent outputs
        """
        super().__init__()
        self.base_agents = base_agents
        self.meta_agent = meta_agent
        self.base_predictions = []

    def select_action(self, state, training=True):
        """
        Select action using meta-learner on base agent predictions.

        Parameters:
            state: Current state
            training (bool): Whether in training mode

        Returns:
            Selected action
        """
        # Get predictions from all base agents
        base_actions = []
        for agent in self.base_agents:
            action = agent.select_action(state, training=False)
            base_actions.append(action)

        # Create meta-features (state + base predictions)
        meta_state = np.concatenate([state, base_actions])

        # Use meta-agent to select final action
        final_action = self.meta_agent.select_action(meta_state, training)

        self.base_predictions = base_actions
        return final_action

    def learn(self, state, action, reward, next_state, done):
        """
        Update base agents and meta-agent.

        Parameters:
            state: State before action
            action: Action taken
            reward: Reward received
            next_state: State after action
            done: Whether episode ended
        """
        # Update base agents
        for agent in self.base_agents:
            agent.learn(state, action, reward, next_state, done)

        # Create meta-state for meta-agent
        meta_state = np.concatenate([state, self.base_predictions])
        next_base_predictions = [
            agent.select_action(next_state, training=False)
            for agent in self.base_agents
        ]
        meta_next_state = np.concatenate([next_state, next_base_predictions])

        # Update meta-agent
        self.meta_agent.learn(meta_state, action, reward, meta_next_state, done)

    def reset(self):
        """Reset all agents."""
        for agent in self.base_agents:
            agent.reset()
        self.meta_agent.reset()
        self.base_predictions = []


class BaggingEnsemble(BaseAgent):
    """
    Bagging ensemble that trains multiple agents on bootstrapped data.

    Each agent sees a different subset of experiences, promoting diversity.
    """

    def __init__(self, agent_class, agent_kwargs, n_agents=5, bootstrap_ratio=0.8):
        """
        Initialize bagging ensemble.

        Parameters:
            agent_class: Class of agent to create
            agent_kwargs (dict): Arguments for agent initialization
            n_agents (int): Number of agents in ensemble
            bootstrap_ratio (float): Ratio of data each agent sees
        """
        super().__init__()
        self.agents = [agent_class(**agent_kwargs) for _ in range(n_agents)]
        self.bootstrap_ratio = bootstrap_ratio
        self.experience_buffer = []

    def select_action(self, state, training=True):
        """
        Select action by averaging/voting across agents.

        Parameters:
            state: Current state
            training (bool): Whether in training mode

        Returns:
            Selected action
        """
        actions = [agent.select_action(state, training) for agent in self.agents]

        # For continuous actions, average
        if isinstance(actions[0], np.ndarray):
            return np.mean(actions, axis=0)
        # For discrete actions, vote
        else:
            return Counter(actions).most_common(1)[0][0]

    def learn(self, state, action, reward, next_state, done):
        """
        Store experience and update agents with bootstrapped samples.

        Parameters:
            state: State before action
            action: Action taken
            reward: Reward received
            next_state: State after action
            done: Whether episode ended
        """
        self.experience_buffer.append((state, action, reward, next_state, done))

        # Update each agent with bootstrapped sample
        if len(self.experience_buffer) >= 100:  # Minimum buffer size
            for agent in self.agents:
                # Bootstrap sample
                sample_size = int(len(self.experience_buffer) * self.bootstrap_ratio)
                indices = np.random.choice(
                    len(self.experience_buffer), size=sample_size, replace=True
                )

                for idx in indices:
                    s, a, r, ns, d = self.experience_buffer[idx]
                    agent.learn(s, a, r, ns, d)

            # Clear old experiences periodically
            if len(self.experience_buffer) > 10000:
                self.experience_buffer = self.experience_buffer[-5000:]

    def reset(self):
        """Reset all agents."""
        for agent in self.agents:
            agent.reset()


class UncertaintyWeightedEnsemble(EnsembleAgent):
    """
    Ensemble that weights agents based on their prediction uncertainty.

    Agents with lower uncertainty get higher weights for the current state.
    """

    def __init__(self, agents):
        """
        Initialize uncertainty-weighted ensemble.

        Parameters:
            agents (list): List of agents with uncertainty estimates
        """
        super().__init__(agents, method="uncertainty")

    def _get_uncertainty(self, agent, state):
        """
        Get uncertainty estimate for an agent's prediction.

        Parameters:
            agent: Agent to query
            state: Current state

        Returns:
            float: Uncertainty estimate
        """
        # This requires agents to provide uncertainty estimates
        # For Q-learning agents, we can use Q-value variance
        if hasattr(agent, "q_network"):
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(agent.device)
            with torch.no_grad():
                q_values = agent.q_network(state_tensor).cpu().numpy()[0]
                uncertainty = np.std(q_values)
            return uncertainty
        else:
            return 1.0  # Default uncertainty

    def select_action(self, state, training=True):
        """
        Select action with uncertainty-based weighting.

        Parameters:
            state: Current state
            training (bool): Whether in training mode

        Returns:
            Selected action
        """
        actions = []
        uncertainties = []

        for agent in self.agents:
            action = agent.select_action(state, training)
            uncertainty = self._get_uncertainty(agent, state)
            actions.append(action)
            uncertainties.append(uncertainty)

        # Weight inversely to uncertainty
        uncertainties = np.array(uncertainties)
        weights = 1.0 / (uncertainties + 1e-6)
        weights /= weights.sum()

        # Discrete actions: weighted voting
        if isinstance(actions[0], (int, np.integer)):
            action_scores = defaultdict(float)
            for action, weight in zip(actions, weights):
                action_scores[action] += weight
            return max(action_scores.items(), key=lambda x: x[1])[0]
        # Continuous actions: weighted average
        else:
            return np.average(actions, axis=0, weights=weights)
