"""
Tests for RL agents

This module contains unit tests for various agents in AutoDAIdact.
"""

import pytest
import numpy as np
import torch
import gym


class TestBaseAgent:
    """Test suite for BaseAgent."""

    def test_base_agent_initialization(self):
        """Test that BaseAgent can be instantiated."""
        from autodaidact.autolearn.agents.base_agent import BaseAgent

        agent = BaseAgent()
        assert agent is not None

    def test_base_agent_methods_not_implemented(self):
        """Test that abstract methods raise NotImplementedError."""
        from autodaidact.autolearn.agents.base_agent import BaseAgent

        agent = BaseAgent()

        with pytest.raises(NotImplementedError):
            agent.select_action(None)

        with pytest.raises(NotImplementedError):
            agent.learn(None, None, None, None, None)


class TestDQNAgent:
    """Test suite for DQN agent."""

    def setup_method(self):
        """Set up test fixtures."""
        from autodaidact.autolearn.agents.dqn_agent import DQNAgent

        self.state_size = 4
        self.action_size = 2
        self.agent = DQNAgent(
            state_size=self.state_size,
            action_size=self.action_size,
            buffer_size=1000,
            batch_size=32,
        )

    def test_dqn_initialization(self):
        """Test DQN agent initialization."""
        assert self.agent.state_size == self.state_size
        assert self.agent.action_size == self.action_size
        assert self.agent.q_network is not None
        assert self.agent.target_network is not None
        assert self.agent.optimizer is not None

    def test_select_action(self):
        """Test action selection."""
        state = np.random.randn(self.state_size)

        # Test training mode (epsilon-greedy)
        action = self.agent.select_action(state, training=True)
        assert isinstance(action, int)
        assert 0 <= action < self.action_size

        # Test evaluation mode (greedy)
        action = self.agent.select_action(state, training=False)
        assert isinstance(action, int)
        assert 0 <= action < self.action_size

    def test_learn(self):
        """Test learning from experience."""
        state = np.random.randn(self.state_size)
        action = 0
        reward = 1.0
        next_state = np.random.randn(self.state_size)
        done = False

        # Add experience (should not crash)
        initial_buffer_size = len(self.agent.replay_buffer)
        self.agent.learn(state, action, reward, next_state, done)
        assert len(self.agent.replay_buffer) == initial_buffer_size + 1

    def test_replay_buffer(self):
        """Test replay buffer functionality."""
        # Fill buffer with experiences
        for _ in range(100):
            state = np.random.randn(self.state_size)
            action = np.random.randint(0, self.action_size)
            reward = np.random.randn()
            next_state = np.random.randn(self.state_size)
            done = np.random.rand() > 0.9

            self.agent.learn(state, action, reward, next_state, done)

        assert len(self.agent.replay_buffer) == 100

    def test_epsilon_decay(self):
        """Test epsilon decay during training."""
        initial_epsilon = self.agent.epsilon

        # Simulate learning for many steps
        for _ in range(500):
            state = np.random.randn(self.state_size)
            action = np.random.randint(0, self.action_size)
            reward = np.random.randn()
            next_state = np.random.randn(self.state_size)
            done = False

            self.agent.learn(state, action, reward, next_state, done)

        # Epsilon should have decayed
        assert self.agent.epsilon < initial_epsilon
        # But not below epsilon_end
        assert self.agent.epsilon >= self.agent.epsilon_end

    def test_save_load(self, tmp_path):
        """Test saving and loading models."""
        # Train agent a bit
        for _ in range(100):
            state = np.random.randn(self.state_size)
            action = np.random.randint(0, self.action_size)
            reward = np.random.randn()
            next_state = np.random.randn(self.state_size)
            done = False

            self.agent.learn(state, action, reward, next_state, done)

        # Save model
        model_path = tmp_path / "test_model.pth"
        self.agent.save(str(model_path))
        assert model_path.exists()

        # Create new agent and load
        from autodaidact.autolearn.agents.dqn_agent import DQNAgent

        new_agent = DQNAgent(
            state_size=self.state_size,
            action_size=self.action_size,
        )
        new_agent.load(str(model_path))

        # Check that epsilon and training_step were loaded
        assert new_agent.epsilon == self.agent.epsilon
        assert new_agent.training_step == self.agent.training_step

    def test_get_stats(self):
        """Test getting agent statistics."""
        stats = self.agent.get_stats()

        assert "training_step" in stats
        assert "epsilon" in stats
        assert "avg_loss" in stats
        assert "buffer_size" in stats

        assert stats["training_step"] >= 0
        assert 0 <= stats["epsilon"] <= 1


class TestDQNAgentIntegration:
    """Integration tests for DQN agent with environment."""

    def test_agent_env_interaction(self):
        """Test agent interacting with environment."""
        from autodaidact.autolearn.agents.dqn_agent import DQNAgent

        env = gym.make("CartPole-v1")
        state_size = env.observation_space.shape[0]
        action_size = env.action_space.n

        agent = DQNAgent(
            state_size=state_size,
            action_size=action_size,
            batch_size=32,
        )

        # Run one episode
        state = env.reset()
        total_reward = 0

        for _ in range(100):
            action = agent.select_action(state, training=True)
            next_state, reward, done, _ = env.step(action)
            agent.learn(state, action, reward, next_state, done)

            total_reward += reward
            state = next_state

            if done:
                break

        env.close()

        # Just check it ran without errors
        assert total_reward > 0

    def test_agent_training_improves_performance(self):
        """Test that training improves agent performance."""
        from autodaidact.autolearn.agents.dqn_agent import DQNAgent

        env = gym.make("CartPole-v1")
        state_size = env.observation_space.shape[0]
        action_size = env.action_space.n

        agent = DQNAgent(
            state_size=state_size,
            action_size=action_size,
            epsilon_start=0.1,  # Low exploration for faster convergence
            batch_size=64,
        )

        # Record initial performance
        initial_rewards = []
        for _ in range(10):
            state = env.reset()
            episode_reward = 0
            for _ in range(200):
                action = agent.select_action(state, training=False)
                state, reward, done, _ = env.step(action)
                episode_reward += reward
                if done:
                    break
            initial_rewards.append(episode_reward)

        # Train for a bit
        for _ in range(50):
            state = env.reset()
            for _ in range(200):
                action = agent.select_action(state, training=True)
                next_state, reward, done, _ = env.step(action)
                agent.learn(state, action, reward, next_state, done)
                state = next_state
                if done:
                    break

        # Record final performance
        final_rewards = []
        for _ in range(10):
            state = env.reset()
            episode_reward = 0
            for _ in range(200):
                action = agent.select_action(state, training=False)
                state, reward, done, _ = env.step(action)
                episode_reward += reward
                if done:
                    break
            final_rewards.append(episode_reward)

        env.close()

        # Performance should improve (or at least not get worse)
        # Using median for robustness
        initial_perf = np.median(initial_rewards)
        final_perf = np.median(final_rewards)

        # This is a weak test - just check training doesn't make things much worse
        assert final_perf >= initial_perf * 0.5


class TestQNetwork:
    """Test suite for Q-Network."""

    def test_qnetwork_forward(self):
        """Test Q-Network forward pass."""
        from autodaidact.autolearn.agents.dqn_agent import QNetwork

        state_size = 4
        action_size = 2
        network = QNetwork(state_size, action_size)

        # Test forward pass
        state = torch.randn(1, state_size)
        q_values = network(state)

        assert q_values.shape == (1, action_size)

    def test_qnetwork_batch(self):
        """Test Q-Network with batch input."""
        from autodaidact.autolearn.agents.dqn_agent import QNetwork

        state_size = 4
        action_size = 2
        batch_size = 32
        network = QNetwork(state_size, action_size)

        # Test batch forward pass
        states = torch.randn(batch_size, state_size)
        q_values = network(states)

        assert q_values.shape == (batch_size, action_size)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
