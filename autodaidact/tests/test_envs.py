"""
Tests for RL environments

This module contains unit tests for the AutoLearn environment.
"""

import pytest
import numpy as np
import gym


class TestAutoLearnEnv:
    """Test suite for AutoLearnEnv."""

    def setup_method(self):
        """Set up test fixtures."""
        from autodaidact.autolearn.envs.autolearn_env import AutoLearnEnv

        self.env = AutoLearnEnv()

    def teardown_method(self):
        """Clean up after tests."""
        if hasattr(self, "env"):
            self.env.close()

    def test_env_initialization(self):
        """Test that environment initializes correctly."""
        assert self.env.env is not None
        assert self.env.state is not None

    def test_env_reset(self):
        """Test environment reset."""
        from autodaidact.autolearn.envs.autolearn_env import AutoLearnEnv

        env = AutoLearnEnv()
        initial_state = env.state
        assert initial_state is not None
        assert len(initial_state) == 4  # CartPole has 4-dimensional state
        env.close()

    def test_env_step(self):
        """Test environment step."""
        action = self.env.env.action_space.sample()
        state, reward, done, info = self.env.env.step(action)

        assert state is not None
        assert isinstance(reward, (int, float))
        assert isinstance(done, bool)
        assert isinstance(info, dict)

    def test_action_space(self):
        """Test action space."""
        action_space = self.env.env.action_space
        assert isinstance(action_space, gym.spaces.Discrete)
        assert action_space.n == 2  # CartPole has 2 actions

    def test_observation_space(self):
        """Test observation space."""
        obs_space = self.env.env.observation_space
        assert isinstance(obs_space, gym.spaces.Box)
        assert obs_space.shape == (4,)  # CartPole has 4D observations

    def test_run_episode(self):
        """Test running an episode."""
        # This test just checks that run_episode doesn't crash
        try:
            self.env.run_episode(steps=10)
            assert True
        except Exception as e:
            pytest.fail(f"run_episode raised an exception: {e}")


class TestGymEnvironments:
    """Test standard Gym environments."""

    @pytest.mark.parametrize("env_name", ["CartPole-v1", "MountainCar-v0"])
    def test_gym_env_creation(self, env_name):
        """Test creating various Gym environments."""
        try:
            env = gym.make(env_name)
            assert env is not None

            # Test reset
            state = env.reset()
            assert state is not None

            # Test step
            action = env.action_space.sample()
            state, reward, done, info = env.step(action)
            assert state is not None

            env.close()
        except gym.error.Error:
            pytest.skip(f"Environment {env_name} not available")

    def test_env_seeding(self):
        """Test environment seeding for reproducibility."""
        env1 = gym.make("CartPole-v1")
        env2 = gym.make("CartPole-v1")

        env1.seed(42)
        env2.seed(42)

        state1 = env1.reset()
        state2 = env2.reset()

        np.testing.assert_array_equal(state1, state2)

        env1.close()
        env2.close()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
