"""
Soft Actor-Critic (SAC) Agent

This module implements SAC, a state-of-the-art off-policy algorithm
for continuous control that maximizes both expected return and entropy.

Reference: "Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement
            Learning with a Stochastic Actor" (Haarnoja et al., 2018)
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.distributions import Normal
from collections import deque
import random

from autodaidact.autolearn.agents.base_agent import BaseAgent


class Actor(nn.Module):
    """Gaussian policy network for SAC."""

    def __init__(self, state_size, action_size, hidden_sizes=[256, 256], log_std_min=-20, log_std_max=2):
        """
        Initialize actor network.

        Parameters:
            state_size (int): Dimension of state space
            action_size (int): Dimension of action space
            hidden_sizes (list): Sizes of hidden layers
            log_std_min (float): Minimum log standard deviation
            log_std_max (float): Maximum log standard deviation
        """
        super(Actor, self).__init__()

        self.log_std_min = log_std_min
        self.log_std_max = log_std_max

        # Build network
        layers = []
        input_size = state_size
        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(input_size, hidden_size))
            layers.append(nn.ReLU())
            input_size = hidden_size

        self.trunk = nn.Sequential(*layers)

        # Mean and log_std heads
        self.mean = nn.Linear(input_size, action_size)
        self.log_std = nn.Linear(input_size, action_size)

    def forward(self, state):
        """Forward pass through network."""
        x = self.trunk(state)
        mean = self.mean(x)
        log_std = self.log_std(x)
        log_std = torch.clamp(log_std, self.log_std_min, self.log_std_max)
        return mean, log_std

    def sample(self, state, deterministic=False):
        """
        Sample action from policy.

        Parameters:
            state: Input state
            deterministic (bool): Whether to sample deterministically

        Returns:
            tuple: (action, log_prob)
        """
        mean, log_std = self.forward(state)
        std = log_std.exp()

        if deterministic:
            action = torch.tanh(mean)
            log_prob = None
        else:
            normal = Normal(mean, std)
            x = normal.rsample()  # Reparameterization trick
            action = torch.tanh(x)

            # Calculate log probability
            log_prob = normal.log_prob(x)
            # Enforce action bounds (tanh squashing)
            log_prob -= torch.log(1 - action.pow(2) + 1e-6)
            log_prob = log_prob.sum(dim=-1, keepdim=True)

        return action, log_prob


class Critic(nn.Module):
    """Q-function network for SAC."""

    def __init__(self, state_size, action_size, hidden_sizes=[256, 256]):
        """
        Initialize critic network.

        Parameters:
            state_size (int): Dimension of state space
            action_size (int): Dimension of action space
            hidden_sizes (list): Sizes of hidden layers
        """
        super(Critic, self).__init__()

        # Q1 network
        layers_q1 = []
        input_size = state_size + action_size
        for hidden_size in hidden_sizes:
            layers_q1.append(nn.Linear(input_size, hidden_size))
            layers_q1.append(nn.ReLU())
            input_size = hidden_size
        layers_q1.append(nn.Linear(input_size, 1))
        self.q1 = nn.Sequential(*layers_q1)

        # Q2 network (for clipped double Q-learning)
        layers_q2 = []
        input_size = state_size + action_size
        for hidden_size in hidden_sizes:
            layers_q2.append(nn.Linear(input_size, hidden_size))
            layers_q2.append(nn.ReLU())
            input_size = hidden_size
        layers_q2.append(nn.Linear(input_size, 1))
        self.q2 = nn.Sequential(*layers_q2)

    def forward(self, state, action):
        """Forward pass through both Q-networks."""
        sa = torch.cat([state, action], dim=-1)
        q1 = self.q1(sa)
        q2 = self.q2(sa)
        return q1, q2


class SACAgent(BaseAgent):
    """
    Soft Actor-Critic agent for continuous control.

    SAC is an off-policy actor-critic algorithm that maximizes both
    expected return and entropy, leading to more robust policies.
    """

    def __init__(
        self,
        state_size,
        action_size,
        actor_lr=3e-4,
        critic_lr=3e-4,
        alpha_lr=3e-4,
        gamma=0.99,
        tau=0.005,
        alpha=0.2,
        auto_entropy_tuning=True,
        buffer_size=1000000,
        batch_size=256,
        hidden_sizes=[256, 256],
        device=None,
    ):
        """
        Initialize SAC agent.

        Parameters:
            state_size (int): Dimension of state space
            action_size (int): Dimension of action space
            actor_lr (float): Actor learning rate
            critic_lr (float): Critic learning rate
            alpha_lr (float): Temperature parameter learning rate
            gamma (float): Discount factor
            tau (float): Soft update parameter
            alpha (float): Initial temperature parameter
            auto_entropy_tuning (bool): Whether to automatically tune alpha
            buffer_size (int): Replay buffer size
            batch_size (int): Mini-batch size
            hidden_sizes (list): Sizes of hidden layers
            device (str): Device to use
        """
        super().__init__()

        self.state_size = state_size
        self.action_size = action_size
        self.gamma = gamma
        self.tau = tau
        self.batch_size = batch_size
        self.auto_entropy_tuning = auto_entropy_tuning

        # Set device
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        # Initialize networks
        self.actor = Actor(state_size, action_size, hidden_sizes).to(self.device)
        self.critic = Critic(state_size, action_size, hidden_sizes).to(self.device)
        self.critic_target = Critic(state_size, action_size, hidden_sizes).to(
            self.device
        )

        # Copy parameters to target network
        self.critic_target.load_state_dict(self.critic.state_dict())

        # Optimizers
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=critic_lr)

        # Temperature parameter
        if auto_entropy_tuning:
            self.target_entropy = -action_size  # Heuristic target entropy
            self.log_alpha = torch.zeros(1, requires_grad=True, device=self.device)
            self.alpha_optimizer = optim.Adam([self.log_alpha], lr=alpha_lr)
            self.alpha = self.log_alpha.exp()
        else:
            self.alpha = alpha

        # Replay buffer
        self.replay_buffer = deque(maxlen=buffer_size)

        # Training metrics
        self.training_step = 0
        self.actor_loss_history = []
        self.critic_loss_history = []
        self.alpha_history = []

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
            action, _ = self.actor.sample(state_tensor, deterministic=not training)

        return action.cpu().numpy()[0]

    def learn(self, state, action, reward, next_state, done):
        """
        Store experience and update networks.

        Parameters:
            state: State before action
            action: Action taken
            reward: Reward received
            next_state: State after action
            done: Whether episode ended
        """
        # Store transition
        self.replay_buffer.append((state, action, reward, next_state, done))

        # Update if buffer is large enough
        if len(self.replay_buffer) >= self.batch_size:
            self._update()

    def _update(self):
        """Update actor and critic networks."""
        # Sample batch
        batch = random.sample(self.replay_buffer, self.batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        # Convert to tensors
        states = torch.FloatTensor(np.array(states)).to(self.device)
        actions = torch.FloatTensor(np.array(actions)).to(self.device)
        rewards = torch.FloatTensor(rewards).unsqueeze(1).to(self.device)
        next_states = torch.FloatTensor(np.array(next_states)).to(self.device)
        dones = torch.FloatTensor(dones).unsqueeze(1).to(self.device)

        # Update critic
        with torch.no_grad():
            next_actions, next_log_probs = self.actor.sample(next_states)
            q1_next, q2_next = self.critic_target(next_states, next_actions)
            q_next = torch.min(q1_next, q2_next)

            if isinstance(self.alpha, torch.Tensor):
                alpha = self.alpha.detach()
            else:
                alpha = self.alpha

            target_q = rewards + (1 - dones) * self.gamma * (
                q_next - alpha * next_log_probs
            )

        q1, q2 = self.critic(states, actions)
        critic_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        # Update actor
        new_actions, log_probs = self.actor.sample(states)
        q1_new, q2_new = self.critic(states, new_actions)
        q_new = torch.min(q1_new, q2_new)

        if isinstance(self.alpha, torch.Tensor):
            alpha = self.alpha.detach()
        else:
            alpha = self.alpha

        actor_loss = (alpha * log_probs - q_new).mean()

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        # Update temperature parameter
        if self.auto_entropy_tuning:
            alpha_loss = -(
                self.log_alpha * (log_probs + self.target_entropy).detach()
            ).mean()

            self.alpha_optimizer.zero_grad()
            alpha_loss.backward()
            self.alpha_optimizer.step()

            self.alpha = self.log_alpha.exp()

        # Soft update target network
        for target_param, param in zip(
            self.critic_target.parameters(), self.critic.parameters()
        ):
            target_param.data.copy_(
                target_param.data * (1.0 - self.tau) + param.data * self.tau
            )

        # Record metrics
        self.actor_loss_history.append(actor_loss.item())
        self.critic_loss_history.append(critic_loss.item())
        if isinstance(self.alpha, torch.Tensor):
            self.alpha_history.append(self.alpha.item())
        else:
            self.alpha_history.append(self.alpha)
        self.training_step += 1

    def reset(self):
        """Reset agent for new episode."""
        pass

    def save(self, filepath):
        """
        Save agent model.

        Parameters:
            filepath (str): Path to save model
        """
        save_dict = {
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "critic_target": self.critic_target.state_dict(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
            "training_step": self.training_step,
        }

        if self.auto_entropy_tuning:
            save_dict["log_alpha"] = self.log_alpha
            save_dict["alpha_optimizer"] = self.alpha_optimizer.state_dict()

        torch.save(save_dict, filepath)

    def load(self, filepath):
        """
        Load agent model.

        Parameters:
            filepath (str): Path to load model from
        """
        checkpoint = torch.load(filepath, map_location=self.device)
        self.actor.load_state_dict(checkpoint["actor"])
        self.critic.load_state_dict(checkpoint["critic"])
        self.critic_target.load_state_dict(checkpoint["critic_target"])
        self.actor_optimizer.load_state_dict(checkpoint["actor_optimizer"])
        self.critic_optimizer.load_state_dict(checkpoint["critic_optimizer"])
        self.training_step = checkpoint["training_step"]

        if self.auto_entropy_tuning and "log_alpha" in checkpoint:
            self.log_alpha = checkpoint["log_alpha"]
            self.alpha_optimizer.load_state_dict(checkpoint["alpha_optimizer"])
            self.alpha = self.log_alpha.exp()

    def get_stats(self):
        """Get training statistics."""
        return {
            "training_step": self.training_step,
            "avg_actor_loss": np.mean(self.actor_loss_history[-100:])
            if self.actor_loss_history
            else 0,
            "avg_critic_loss": np.mean(self.critic_loss_history[-100:])
            if self.critic_loss_history
            else 0,
            "alpha": self.alpha_history[-1] if self.alpha_history else 0,
            "buffer_size": len(self.replay_buffer),
        }
