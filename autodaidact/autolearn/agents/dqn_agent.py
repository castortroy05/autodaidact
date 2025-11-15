"""
Deep Q-Network (DQN) Agent for Reinforcement Learning

This module implements a DQN agent based on the DeepMind paper:
"Playing Atari with Deep Reinforcement Learning" (Mnih et al., 2013)
"""

import numpy as np
import random
from collections import deque
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

from autodaidact.autolearn.agents.base_agent import BaseAgent


class QNetwork(nn.Module):
    """Neural network for Q-value approximation."""

    def __init__(self, state_size, action_size, hidden_sizes=[64, 64]):
        """
        Initialize the Q-Network.

        Parameters:
            state_size (int): Dimension of state space
            action_size (int): Dimension of action space
            hidden_sizes (list): Sizes of hidden layers
        """
        super(QNetwork, self).__init__()

        layers = []
        input_size = state_size

        # Build hidden layers
        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(input_size, hidden_size))
            layers.append(nn.ReLU())
            input_size = hidden_size

        # Output layer
        layers.append(nn.Linear(input_size, action_size))

        self.network = nn.Sequential(*layers)

    def forward(self, state):
        """Forward pass through the network."""
        return self.network(state)


class ReplayBuffer:
    """Experience replay buffer for storing and sampling transitions."""

    def __init__(self, capacity=10000):
        """
        Initialize replay buffer.

        Parameters:
            capacity (int): Maximum number of transitions to store
        """
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        """Add a transition to the buffer."""
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        """Sample a batch of transitions."""
        return random.sample(self.buffer, batch_size)

    def __len__(self):
        """Return current size of buffer."""
        return len(self.buffer)


class DQNAgent(BaseAgent):
    """
    Deep Q-Network agent for reinforcement learning.

    This agent uses a neural network to approximate Q-values and learns
    through experience replay and fixed Q-targets.
    """

    def __init__(
        self,
        state_size,
        action_size,
        learning_rate=1e-3,
        gamma=0.99,
        epsilon_start=1.0,
        epsilon_end=0.01,
        epsilon_decay=0.995,
        buffer_size=10000,
        batch_size=64,
        target_update_freq=10,
        hidden_sizes=[64, 64],
        device=None,
    ):
        """
        Initialize the DQN agent.

        Parameters:
            state_size (int): Dimension of state space
            action_size (int): Dimension of action space
            learning_rate (float): Learning rate for optimizer
            gamma (float): Discount factor
            epsilon_start (float): Initial exploration rate
            epsilon_end (float): Minimum exploration rate
            epsilon_decay (float): Decay rate for epsilon
            buffer_size (int): Size of replay buffer
            batch_size (int): Batch size for training
            target_update_freq (int): Frequency of target network updates
            hidden_sizes (list): Sizes of hidden layers
            device (str): Device to use ('cuda' or 'cpu')
        """
        super().__init__()

        self.state_size = state_size
        self.action_size = action_size
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        self.update_counter = 0

        # Set device
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        # Initialize Q-networks
        self.q_network = QNetwork(state_size, action_size, hidden_sizes).to(self.device)
        self.target_network = QNetwork(state_size, action_size, hidden_sizes).to(
            self.device
        )
        self.target_network.load_state_dict(self.q_network.state_dict())
        self.target_network.eval()

        # Optimizer
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=learning_rate)

        # Replay buffer
        self.replay_buffer = ReplayBuffer(buffer_size)

        # Training metrics
        self.training_step = 0
        self.loss_history = []

    def select_action(self, state, training=True):
        """
        Select an action using epsilon-greedy policy.

        Parameters:
            state: Current state
            training (bool): Whether in training mode (uses epsilon-greedy)

        Returns:
            Selected action (int)
        """
        # Epsilon-greedy exploration
        if training and random.random() < self.epsilon:
            return random.randrange(self.action_size)

        # Greedy action
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            q_values = self.q_network(state_tensor)
        return q_values.argmax().item()

    def learn(self, state, action, reward, next_state, done):
        """
        Update the agent's knowledge based on experience.

        Parameters:
            state: State before taking action
            action: Action taken
            reward: Reward received
            next_state: State after taking action
            done: Whether episode ended
        """
        # Store transition in replay buffer
        self.replay_buffer.push(state, action, reward, next_state, done)

        # Only train if we have enough samples
        if len(self.replay_buffer) < self.batch_size:
            return

        # Sample batch from replay buffer
        batch = self.replay_buffer.sample(self.batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        # Convert to tensors
        states = torch.FloatTensor(np.array(states)).to(self.device)
        actions = torch.LongTensor(actions).unsqueeze(1).to(self.device)
        rewards = torch.FloatTensor(rewards).unsqueeze(1).to(self.device)
        next_states = torch.FloatTensor(np.array(next_states)).to(self.device)
        dones = torch.FloatTensor(dones).unsqueeze(1).to(self.device)

        # Compute current Q values
        current_q_values = self.q_network(states).gather(1, actions)

        # Compute target Q values
        with torch.no_grad():
            next_q_values = self.target_network(next_states).max(1)[0].unsqueeze(1)
            target_q_values = rewards + (1 - dones) * self.gamma * next_q_values

        # Compute loss
        loss = F.mse_loss(current_q_values, target_q_values)

        # Optimize the model
        self.optimizer.zero_grad()
        loss.backward()
        # Gradient clipping to prevent exploding gradients
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), 1.0)
        self.optimizer.step()

        # Update metrics
        self.training_step += 1
        self.loss_history.append(loss.item())

        # Update target network
        self.update_counter += 1
        if self.update_counter % self.target_update_freq == 0:
            self.target_network.load_state_dict(self.q_network.state_dict())

        # Decay epsilon
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

    def reset(self):
        """Reset the agent for a new episode."""
        # Nothing to reset for DQN between episodes
        pass

    def save(self, filepath):
        """
        Save the agent's model.

        Parameters:
            filepath (str): Path to save the model
        """
        torch.save(
            {
                "q_network": self.q_network.state_dict(),
                "target_network": self.target_network.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "epsilon": self.epsilon,
                "training_step": self.training_step,
            },
            filepath,
        )

    def load(self, filepath):
        """
        Load the agent's model.

        Parameters:
            filepath (str): Path to load the model from
        """
        checkpoint = torch.load(filepath, map_location=self.device)
        self.q_network.load_state_dict(checkpoint["q_network"])
        self.target_network.load_state_dict(checkpoint["target_network"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.epsilon = checkpoint["epsilon"]
        self.training_step = checkpoint["training_step"]

    def get_stats(self):
        """Get training statistics."""
        return {
            "training_step": self.training_step,
            "epsilon": self.epsilon,
            "avg_loss": np.mean(self.loss_history[-100:])
            if self.loss_history
            else 0,
            "buffer_size": len(self.replay_buffer),
        }
