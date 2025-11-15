"""
Transfer Learning Utilities for RL

Tools for transferring knowledge between tasks and domains.
"""

import torch
import torch.nn as nn
import numpy as np
from copy import deepcopy


class TransferLearningAgent:
    """Agent with transfer learning capabilities."""

    def __init__(self, source_agent, target_agent=None, transfer_method="fine_tune"):
        """
        Initialize transfer learning agent.

        Parameters:
            source_agent: Pre-trained source agent
            target_agent: Target agent (if None, copy from source)
            transfer_method (str): Transfer method ('fine_tune', 'freeze', 'progressive')
        """
        self.source_agent = source_agent
        self.target_agent = target_agent if target_agent else deepcopy(source_agent)
        self.transfer_method = transfer_method

        if transfer_method == "freeze":
            self._freeze_layers()
        elif transfer_method == "progressive":
            self._setup_progressive_transfer()

    def _freeze_layers(self, n_layers=2):
        """Freeze early layers of the network."""
        if hasattr(self.target_agent, "q_network"):
            network = self.target_agent.q_network
        elif hasattr(self.target_agent, "network"):
            network = self.target_agent.network
        else:
            return

        # Freeze first n_layers
        layer_count = 0
        for param in network.parameters():
            if layer_count < n_layers:
                param.requires_grad = False
            layer_count += 1

    def _setup_progressive_transfer(self):
        """Setup for progressive neural network transfer."""
        # Progressive networks: add lateral connections from source to target
        pass  # Simplified for this implementation

    def select_action(self, state, training=True):
        """Select action using target agent."""
        return self.target_agent.select_action(state, training)

    def learn(self, state, action, reward, next_state, done):
        """Update target agent with optional source guidance."""
        if self.transfer_method == "distillation":
            # Knowledge distillation: use source agent predictions
            source_action = self.source_agent.select_action(state, training=False)
            # Could use source_action to guide learning
            pass

        self.target_agent.learn(state, action, reward, next_state, done)

    def evaluate_transfer(self, env, n_episodes=10):
        """
        Evaluate transfer learning performance.

        Parameters:
            env: Target environment
            n_episodes (int): Number of episodes

        Returns:
            dict: Transfer performance metrics
        """
        source_rewards = []
        target_rewards = []

        for _ in range(n_episodes):
            # Evaluate source agent
            state = env.reset()
            episode_reward = 0
            done = False

            while not done:
                action = self.source_agent.select_action(state, training=False)
                state, reward, done, _ = env.step(action)
                episode_reward += reward

            source_rewards.append(episode_reward)

            # Evaluate target agent
            state = env.reset()
            episode_reward = 0
            done = False

            while not done:
                action = self.target_agent.select_action(state, training=False)
                state, reward, done, _ = env.step(action)
                episode_reward += reward

            target_rewards.append(episode_reward)

        return {
            "source_avg_reward": np.mean(source_rewards),
            "target_avg_reward": np.mean(target_rewards),
            "transfer_ratio": np.mean(target_rewards) / (np.mean(source_rewards) + 1e-6),
        }


class DomainAdaptation:
    """Domain adaptation for transferring across different observation spaces."""

    def __init__(self, source_dim, target_dim, hidden_size=64):
        """
        Initialize domain adaptation.

        Parameters:
            source_dim (int): Source observation dimension
            target_dim (int): Target observation dimension
            hidden_size (int): Hidden layer size
        """
        self.adapter = nn.Sequential(
            nn.Linear(target_dim, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, source_dim),
        )

    def adapt(self, target_observation):
        """
        Adapt target observation to source domain.

        Parameters:
            target_observation: Target domain observation

        Returns:
            Source domain observation
        """
        target_tensor = torch.FloatTensor(target_observation).unsqueeze(0)
        adapted = self.adapter(target_tensor)
        return adapted.detach().numpy()[0]

    def train_adapter(self, target_data, source_data, n_epochs=100):
        """
        Train adapter network.

        Parameters:
            target_data: Target domain data
            source_data: Source domain data
            n_epochs (int): Training epochs
        """
        optimizer = torch.optim.Adam(self.adapter.parameters(), lr=0.001)
        criterion = nn.MSELoss()

        for epoch in range(n_epochs):
            optimizer.zero_grad()

            target_tensor = torch.FloatTensor(target_data)
            source_tensor = torch.FloatTensor(source_data)

            adapted = self.adapter(target_tensor)
            loss = criterion(adapted, source_tensor)

            loss.backward()
            optimizer.step()

            if (epoch + 1) % 20 == 0:
                print(f"Adapter training epoch {epoch + 1}/{n_epochs}, Loss: {loss.item():.4f}")


class SkillLibrary:
    """Library of reusable skills learned from multiple tasks."""

    def __init__(self):
        """Initialize skill library."""
        self.skills = {}

    def add_skill(self, skill_name, policy, description=""):
        """
        Add a skill to the library.

        Parameters:
            skill_name (str): Name of the skill
            policy: Policy network or agent
            description (str): Skill description
        """
        self.skills[skill_name] = {
            "policy": deepcopy(policy),
            "description": description,
            "usage_count": 0,
        }

    def get_skill(self, skill_name):
        """
        Retrieve a skill from the library.

        Parameters:
            skill_name (str): Skill name

        Returns:
            Policy for the skill
        """
        if skill_name in self.skills:
            self.skills[skill_name]["usage_count"] += 1
            return self.skills[skill_name]["policy"]
        return None

    def list_skills(self):
        """List all available skills."""
        return [(name, info["description"]) for name, info in self.skills.items()]

    def save(self, filepath):
        """Save skill library."""
        torch.save(self.skills, filepath)

    def load(self, filepath):
        """Load skill library."""
        self.skills = torch.load(filepath)
