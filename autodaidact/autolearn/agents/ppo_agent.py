"""
Proximal Policy Optimization (PPO) Agent

This module implements PPO, a state-of-the-art policy gradient algorithm
that maintains stable training through clipped surrogate objectives.

Reference: "Proximal Policy Optimization Algorithms" (Schulman et al., 2017)
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical, Normal
import torch.nn.functional as F

from autodaidact.autolearn.agents.base_agent import BaseAgent


class ActorCriticNetwork(nn.Module):
    """Actor-Critic network for PPO."""

    def __init__(self, state_size, action_size, hidden_sizes=[64, 64], continuous=False):
        """
        Initialize Actor-Critic network.

        Parameters:
            state_size (int): Dimension of state space
            action_size (int): Dimension of action space
            hidden_sizes (list): Sizes of hidden layers
            continuous (bool): Whether action space is continuous
        """
        super(ActorCriticNetwork, self).__init__()

        self.continuous = continuous

        # Shared layers
        layers = []
        input_size = state_size
        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(input_size, hidden_size))
            layers.append(nn.Tanh())
            input_size = hidden_size

        self.shared = nn.Sequential(*layers)

        # Actor head
        if continuous:
            self.action_mean = nn.Linear(input_size, action_size)
            self.action_log_std = nn.Parameter(torch.zeros(1, action_size))
        else:
            self.actor = nn.Linear(input_size, action_size)

        # Critic head
        self.critic = nn.Linear(input_size, 1)

    def forward(self, state):
        """Forward pass through the network."""
        shared_features = self.shared(state)

        if self.continuous:
            action_mean = self.action_mean(shared_features)
            action_std = self.action_log_std.exp().expand_as(action_mean)
            value = self.critic(shared_features)
            return action_mean, action_std, value
        else:
            action_probs = F.softmax(self.actor(shared_features), dim=-1)
            value = self.critic(shared_features)
            return action_probs, value

    def get_action(self, state):
        """Sample action from policy."""
        if self.continuous:
            action_mean, action_std, value = self.forward(state)
            dist = Normal(action_mean, action_std)
            action = dist.sample()
            log_prob = dist.log_prob(action).sum(dim=-1)
            return action, log_prob, value
        else:
            action_probs, value = self.forward(state)
            dist = Categorical(action_probs)
            action = dist.sample()
            log_prob = dist.log_prob(action)
            return action, log_prob, value

    def evaluate_actions(self, states, actions):
        """Evaluate actions for training."""
        if self.continuous:
            action_mean, action_std, values = self.forward(states)
            dist = Normal(action_mean, action_std)
            log_probs = dist.log_prob(actions).sum(dim=-1)
            entropy = dist.entropy().sum(dim=-1)
            return log_probs, values, entropy
        else:
            action_probs, values = self.forward(states)
            dist = Categorical(action_probs)
            log_probs = dist.log_prob(actions)
            entropy = dist.entropy()
            return log_probs, values, entropy


class PPOBuffer:
    """Experience buffer for PPO."""

    def __init__(self):
        """Initialize buffer."""
        self.states = []
        self.actions = []
        self.rewards = []
        self.values = []
        self.log_probs = []
        self.dones = []

    def store(self, state, action, reward, value, log_prob, done):
        """Store a transition."""
        self.states.append(state)
        self.actions.append(action)
        self.rewards.append(reward)
        self.values.append(value)
        self.log_probs.append(log_prob)
        self.dones.append(done)

    def get(self):
        """Get all stored data."""
        return (
            self.states,
            self.actions,
            self.rewards,
            self.values,
            self.log_probs,
            self.dones,
        )

    def clear(self):
        """Clear buffer."""
        self.states = []
        self.actions = []
        self.rewards = []
        self.values = []
        self.log_probs = []
        self.dones = []

    def __len__(self):
        """Return buffer size."""
        return len(self.states)


class PPOAgent(BaseAgent):
    """
    Proximal Policy Optimization agent.

    PPO is a policy gradient method that uses a clipped surrogate objective
    to ensure stable training updates.
    """

    def __init__(
        self,
        state_size,
        action_size,
        continuous=False,
        learning_rate=3e-4,
        gamma=0.99,
        gae_lambda=0.95,
        clip_ratio=0.2,
        value_coef=0.5,
        entropy_coef=0.01,
        max_grad_norm=0.5,
        update_epochs=10,
        batch_size=64,
        hidden_sizes=[64, 64],
        device=None,
    ):
        """
        Initialize PPO agent.

        Parameters:
            state_size (int): Dimension of state space
            action_size (int): Dimension of action space
            continuous (bool): Whether action space is continuous
            learning_rate (float): Learning rate
            gamma (float): Discount factor
            gae_lambda (float): GAE lambda parameter
            clip_ratio (float): PPO clipping parameter
            value_coef (float): Value loss coefficient
            entropy_coef (float): Entropy bonus coefficient
            max_grad_norm (float): Maximum gradient norm for clipping
            update_epochs (int): Number of epochs for policy update
            batch_size (int): Mini-batch size for updates
            hidden_sizes (list): Sizes of hidden layers
            device (str): Device to use ('cuda' or 'cpu')
        """
        super().__init__()

        self.state_size = state_size
        self.action_size = action_size
        self.continuous = continuous
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_ratio = clip_ratio
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.max_grad_norm = max_grad_norm
        self.update_epochs = update_epochs
        self.batch_size = batch_size

        # Set device
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        # Initialize network
        self.network = ActorCriticNetwork(
            state_size, action_size, hidden_sizes, continuous
        ).to(self.device)

        # Optimizer
        self.optimizer = optim.Adam(self.network.parameters(), lr=learning_rate)

        # Experience buffer
        self.buffer = PPOBuffer()

        # Training metrics
        self.training_step = 0
        self.policy_loss_history = []
        self.value_loss_history = []
        self.entropy_history = []

    def select_action(self, state, training=True):
        """
        Select an action using the current policy.

        Parameters:
            state: Current state
            training (bool): Whether in training mode

        Returns:
            Action to take
        """
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)

        with torch.no_grad():
            action, log_prob, value = self.network.get_action(state_tensor)

        action_np = action.cpu().numpy()[0]

        if training:
            # Store for learning
            self._last_state = state
            self._last_action = action_np if self.continuous else action.item()
            self._last_value = value.item()
            self._last_log_prob = log_prob.item()

        if self.continuous:
            return action_np
        else:
            return action.item()

    def learn(self, state, action, reward, next_state, done):
        """
        Store experience and update policy when buffer is ready.

        Parameters:
            state: State before action
            action: Action taken
            reward: Reward received
            next_state: State after action
            done: Whether episode ended
        """
        # Store transition
        self.buffer.store(
            self._last_state,
            self._last_action,
            reward,
            self._last_value,
            self._last_log_prob,
            done,
        )

    def update(self):
        """
        Update policy using collected experiences.
        Should be called at the end of each episode or batch of episodes.
        """
        if len(self.buffer) == 0:
            return

        # Get buffer data
        states, actions, rewards, values, old_log_probs, dones = self.buffer.get()

        # Convert to tensors
        states = torch.FloatTensor(np.array(states)).to(self.device)
        actions = torch.FloatTensor(np.array(actions)).to(self.device)
        if not self.continuous:
            actions = actions.long()
        old_log_probs = torch.FloatTensor(old_log_probs).to(self.device)

        # Calculate advantages using GAE
        advantages, returns = self._compute_gae(rewards, values, dones)
        advantages = torch.FloatTensor(advantages).to(self.device)
        returns = torch.FloatTensor(returns).to(self.device)

        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # PPO update for multiple epochs
        dataset_size = len(states)
        indices = np.arange(dataset_size)

        for _ in range(self.update_epochs):
            np.random.shuffle(indices)

            for start in range(0, dataset_size, self.batch_size):
                end = start + self.batch_size
                batch_indices = indices[start:end]

                batch_states = states[batch_indices]
                batch_actions = actions[batch_indices]
                batch_old_log_probs = old_log_probs[batch_indices]
                batch_advantages = advantages[batch_indices]
                batch_returns = returns[batch_indices]

                # Evaluate actions
                log_probs, values, entropy = self.network.evaluate_actions(
                    batch_states, batch_actions
                )

                # Calculate ratio
                ratio = torch.exp(log_probs - batch_old_log_probs)

                # Clipped surrogate objective
                surr1 = ratio * batch_advantages
                surr2 = (
                    torch.clamp(ratio, 1 - self.clip_ratio, 1 + self.clip_ratio)
                    * batch_advantages
                )
                policy_loss = -torch.min(surr1, surr2).mean()

                # Value loss
                value_loss = F.mse_loss(values.squeeze(), batch_returns)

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
        self.buffer.clear()

    def _compute_gae(self, rewards, values, dones):
        """
        Compute Generalized Advantage Estimation.

        Parameters:
            rewards: List of rewards
            values: List of value estimates
            dones: List of done flags

        Returns:
            tuple: (advantages, returns)
        """
        advantages = []
        gae = 0

        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                next_value = 0
            else:
                next_value = values[t + 1]

            delta = rewards[t] + self.gamma * next_value * (1 - dones[t]) - values[t]
            gae = delta + self.gamma * self.gae_lambda * (1 - dones[t]) * gae
            advantages.insert(0, gae)

        returns = [adv + val for adv, val in zip(advantages, values)]

        return advantages, returns

    def reset(self):
        """Reset agent for new episode."""
        pass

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
            "buffer_size": len(self.buffer),
        }
