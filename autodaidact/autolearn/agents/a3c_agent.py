"""
Asynchronous Advantage Actor-Critic (A3C) Agent

This module implements A3C, which uses multiple parallel actors to
collect diverse experiences and update a shared network asynchronously.

Reference: "Asynchronous Methods for Deep Reinforcement Learning"
           (Mnih et al., 2016)
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.distributions import Categorical
import torch.multiprocessing as mp

from autodaidact.autolearn.agents.base_agent import BaseAgent


class A3CNetwork(nn.Module):
    """Actor-Critic network for A3C."""

    def __init__(self, state_size, action_size, hidden_sizes=[128, 128]):
        """
        Initialize A3C network.

        Parameters:
            state_size (int): Dimension of state space
            action_size (int): Dimension of action space
            hidden_sizes (list): Sizes of hidden layers
        """
        super(A3CNetwork, self).__init__()

        # Shared layers
        layers = []
        input_size = state_size
        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(input_size, hidden_size))
            layers.append(nn.ReLU())
            input_size = hidden_size

        self.shared = nn.Sequential(*layers)

        # Actor head (policy)
        self.actor = nn.Linear(input_size, action_size)

        # Critic head (value)
        self.critic = nn.Linear(input_size, 1)

        # Initialize weights
        self._initialize_weights()

    def _initialize_weights(self):
        """Initialize network weights."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=np.sqrt(2))
                nn.init.constant_(module.bias, 0)

    def forward(self, state):
        """Forward pass through network."""
        shared_features = self.shared(state)
        policy_logits = self.actor(shared_features)
        value = self.critic(shared_features)
        return policy_logits, value

    def get_action_and_value(self, state):
        """Get action and value for a state."""
        policy_logits, value = self.forward(state)
        probs = F.softmax(policy_logits, dim=-1)
        dist = Categorical(probs)
        action = dist.sample()
        log_prob = dist.log_prob(action)
        entropy = dist.entropy()
        return action, log_prob, value, entropy


class A3CAgent(BaseAgent):
    """
    Asynchronous Advantage Actor-Critic agent.

    A3C uses multiple workers that collect experiences in parallel and
    asynchronously update a shared global network.
    """

    def __init__(
        self,
        state_size,
        action_size,
        learning_rate=1e-4,
        gamma=0.99,
        value_coef=0.5,
        entropy_coef=0.01,
        max_grad_norm=0.5,
        n_steps=20,
        hidden_sizes=[128, 128],
        device=None,
    ):
        """
        Initialize A3C agent.

        Parameters:
            state_size (int): Dimension of state space
            action_size (int): Dimension of action space
            learning_rate (float): Learning rate
            gamma (float): Discount factor
            value_coef (float): Value loss coefficient
            entropy_coef (float): Entropy bonus coefficient
            max_grad_norm (float): Maximum gradient norm for clipping
            n_steps (int): Number of steps before update
            hidden_sizes (list): Sizes of hidden layers
            device (str): Device to use
        """
        super().__init__()

        self.state_size = state_size
        self.action_size = action_size
        self.gamma = gamma
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.max_grad_norm = max_grad_norm
        self.n_steps = n_steps

        # Set device
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        # Initialize network
        self.network = A3CNetwork(state_size, action_size, hidden_sizes).to(
            self.device
        )

        # Optimizer
        self.optimizer = optim.Adam(self.network.parameters(), lr=learning_rate)

        # Training buffers
        self.states = []
        self.actions = []
        self.rewards = []
        self.values = []
        self.log_probs = []
        self.entropies = []

        # Training metrics
        self.training_step = 0
        self.policy_loss_history = []
        self.value_loss_history = []
        self.entropy_history = []

    def select_action(self, state, training=True):
        """
        Select action using current policy.

        Parameters:
            state: Current state
            training (bool): Whether in training mode

        Returns:
            Selected action
        """
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)

        with torch.no_grad():
            action, log_prob, value, entropy = self.network.get_action_and_value(
                state_tensor
            )

        if training:
            self._last_state = state
            self._last_action = action.item()
            self._last_value = value.item()
            self._last_log_prob = log_prob.item()
            self._last_entropy = entropy.item()

        return action.item()

    def learn(self, state, action, reward, next_state, done):
        """
        Store transition and update if buffer is full.

        Parameters:
            state: State before action
            action: Action taken
            reward: Reward received
            next_state: State after action
            done: Whether episode ended
        """
        # Store transition
        self.states.append(self._last_state)
        self.actions.append(self._last_action)
        self.rewards.append(reward)
        self.values.append(self._last_value)
        self.log_probs.append(self._last_log_prob)
        self.entropies.append(self._last_entropy)

        # Update if buffer is full or episode ended
        if len(self.states) >= self.n_steps or done:
            self._update(next_state, done)

    def _update(self, next_state, done):
        """Perform network update."""
        if len(self.states) == 0:
            return

        # Calculate returns
        returns = self._compute_returns(next_state, done)

        # Convert to tensors
        states = torch.FloatTensor(np.array(self.states)).to(self.device)
        actions = torch.LongTensor(self.actions).to(self.device)
        returns = torch.FloatTensor(returns).to(self.device)
        old_values = torch.FloatTensor(self.values).to(self.device)
        old_log_probs = torch.FloatTensor(self.log_probs).to(self.device)

        # Get current policy and value estimates
        policy_logits, values = self.network(states)
        probs = F.softmax(policy_logits, dim=-1)
        dist = Categorical(probs)
        log_probs = dist.log_prob(actions)
        entropy = dist.entropy()

        # Calculate advantages
        advantages = returns - values.squeeze().detach()

        # Policy loss
        policy_loss = -(log_probs * advantages.detach()).mean()

        # Value loss
        value_loss = F.mse_loss(values.squeeze(), returns)

        # Entropy bonus
        entropy_loss = -entropy.mean()

        # Total loss
        loss = (
            policy_loss
            + self.value_coef * value_loss
            + self.entropy_coef * entropy_loss
        )

        # Optimize
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.network.parameters(), self.max_grad_norm)
        self.optimizer.step()

        # Record metrics
        self.policy_loss_history.append(policy_loss.item())
        self.value_loss_history.append(value_loss.item())
        self.entropy_history.append(entropy.mean().item())
        self.training_step += 1

        # Clear buffers
        self.states = []
        self.actions = []
        self.rewards = []
        self.values = []
        self.log_probs = []
        self.entropies = []

    def _compute_returns(self, next_state, done):
        """
        Compute n-step returns.

        Parameters:
            next_state: State after last action
            done: Whether episode ended

        Returns:
            list: Returns for each state
        """
        # Bootstrap value
        if done:
            next_value = 0
        else:
            with torch.no_grad():
                next_state_tensor = (
                    torch.FloatTensor(next_state).unsqueeze(0).to(self.device)
                )
                _, next_value = self.network(next_state_tensor)
                next_value = next_value.item()

        # Calculate returns
        returns = []
        R = next_value
        for reward in reversed(self.rewards):
            R = reward + self.gamma * R
            returns.insert(0, R)

        return returns

    def reset(self):
        """Reset agent for new episode."""
        # Clear any remaining transitions
        self.states = []
        self.actions = []
        self.rewards = []
        self.values = []
        self.log_probs = []
        self.entropies = []

    def save(self, filepath):
        """
        Save agent model.

        Parameters:
            filepath (str): Path to save model
        """
        torch.save(
            {
                "network": self.network.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "training_step": self.training_step,
            },
            filepath,
        )

    def load(self, filepath):
        """
        Load agent model.

        Parameters:
            filepath (str): Path to load model from
        """
        checkpoint = torch.load(filepath, map_location=self.device)
        self.network.load_state_dict(checkpoint["network"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.training_step = checkpoint["training_step"]

    def get_stats(self):
        """Get training statistics."""
        return {
            "training_step": self.training_step,
            "avg_policy_loss": np.mean(self.policy_loss_history[-100:])
            if self.policy_loss_history
            else 0,
            "avg_value_loss": np.mean(self.value_loss_history[-100:])
            if self.value_loss_history
            else 0,
            "avg_entropy": np.mean(self.entropy_history[-100:])
            if self.entropy_history
            else 0,
            "buffer_size": len(self.states),
        }


def create_shared_network(state_size, action_size, hidden_sizes=[128, 128]):
    """
    Create a shared network for multi-process A3C.

    Parameters:
        state_size (int): Dimension of state space
        action_size (int): Dimension of action space
        hidden_sizes (list): Sizes of hidden layers

    Returns:
        A3CNetwork: Shared network
    """
    network = A3CNetwork(state_size, action_size, hidden_sizes)
    network.share_memory()  # Share memory for multiprocessing
    return network


def worker_process(
    worker_id,
    shared_network,
    state_size,
    action_size,
    env_name,
    max_episodes,
    gamma,
    learning_rate,
):
    """
    Worker process for asynchronous training.

    Parameters:
        worker_id (int): Worker ID
        shared_network: Shared global network
        state_size (int): State space dimension
        action_size (int): Action space dimension
        env_name (str): Environment name
        max_episodes (int): Maximum episodes to run
        gamma (float): Discount factor
        learning_rate (float): Learning rate
    """
    import gym

    # Create local network and optimizer
    local_network = A3CNetwork(state_size, action_size)
    optimizer = optim.Adam(shared_network.parameters(), lr=learning_rate)

    # Create environment
    env = gym.make(env_name)

    for episode in range(max_episodes):
        state = env.reset()
        episode_reward = 0

        # Sync with shared network
        local_network.load_state_dict(shared_network.state_dict())

        states, actions, rewards = [], [], []

        done = False
        while not done:
            # Select action
            state_tensor = torch.FloatTensor(state).unsqueeze(0)
            with torch.no_grad():
                action, _, _, _ = local_network.get_action_and_value(state_tensor)
            action = action.item()

            # Take step
            next_state, reward, done, _ = env.step(action)

            states.append(state)
            actions.append(action)
            rewards.append(reward)

            episode_reward += reward
            state = next_state

            # Update periodically
            if len(states) >= 20 or done:
                # Calculate returns and update shared network
                # (Implementation details omitted for brevity)
                states, actions, rewards = [], [], []

        if worker_id == 0 and episode % 10 == 0:
            print(f"Worker {worker_id} - Episode {episode}: Reward = {episode_reward}")

    env.close()
