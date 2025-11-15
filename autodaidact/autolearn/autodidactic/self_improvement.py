"""
Self-Improvement Loop System

This module implements autonomous self-improvement mechanisms where
agents identify weaknesses and focus training on improvement.
"""

import numpy as np
from collections import defaultdict, deque
import pickle


class SelfImprovementLoop:
    """
    Self-improvement system that identifies weaknesses and focuses learning.
    """

    def __init__(self, agent, evaluation_env, improvement_threshold=0.8):
        """
        Initialize self-improvement loop.

        Parameters:
            agent: RL agent to improve
            evaluation_env: Environment for evaluation
            improvement_threshold (float): Performance threshold for task mastery
        """
        self.agent = agent
        self.evaluation_env = evaluation_env
        self.improvement_threshold = improvement_threshold

        # Track performance by state/situation
        self.state_performance = defaultdict(lambda: deque(maxlen=50))
        self.weak_states = []

        # Self-generated goals
        self.goals = []
        self.goal_performance = {}

    def identify_weaknesses(self, n_episodes=50):
        """
        Identify weak states/situations through evaluation.

        Parameters:
            n_episodes (int): Number of evaluation episodes

        Returns:
            list: List of weak states
        """
        weak_states = []

        for _ in range(n_episodes):
            state = self.evaluation_env.reset()
            done = False

            while not done:
                # Store state snapshot
                state_key = self._state_to_key(state)

                action = self.agent.select_action(state, training=False)
                next_state, reward, done, _ = self.evaluation_env.step(action)

                # Track performance in this state
                self.state_performance[state_key].append(reward)

                state = next_state

        # Identify states with low performance
        for state_key, rewards in self.state_performance.items():
            avg_reward = np.mean(rewards)
            if avg_reward < self.improvement_threshold:
                weak_states.append((state_key, avg_reward))

        # Sort by weakness
        weak_states.sort(key=lambda x: x[1])
        self.weak_states = weak_states

        return weak_states

    def _state_to_key(self, state):
        """Convert state to hashable key."""
        # Discretize continuous states for tracking
        return tuple(np.round(state, decimals=1))

    def focused_training(self, n_episodes=100, focus_ratio=0.7):
        """
        Train with focus on weak states.

        Parameters:
            n_episodes (int): Number of training episodes
            focus_ratio (float): Ratio of time spent on weak states

        Returns:
            dict: Training statistics
        """
        stats = {"total_episodes": n_episodes, "weak_state_episodes": 0}

        for episode in range(n_episodes):
            # Decide whether to focus on weak states
            if np.random.random() < focus_ratio and self.weak_states:
                # Reset to weak state (if possible)
                state = self._reset_to_weak_state()
                stats["weak_state_episodes"] += 1
            else:
                state = self.evaluation_env.reset()

            # Run episode
            episode_reward = 0
            done = False

            while not done:
                action = self.agent.select_action(state, training=True)
                next_state, reward, done, _ = self.evaluation_env.step(action)
                self.agent.learn(state, action, reward, next_state, done)

                episode_reward += reward
                state = next_state

            stats[f"episode_{episode}_reward"] = episode_reward

        return stats

    def _reset_to_weak_state(self):
        """Reset environment to a weak state (if supported)."""
        # This requires environment support for state initialization
        # For now, just return normal reset
        return self.evaluation_env.reset()

    def generate_goals(self, n_goals=10):
        """
        Generate intrinsic goals for exploration.

        Parameters:
            n_goals (int): Number of goals to generate

        Returns:
            list: Generated goals
        """
        goals = []

        # Goal types:
        # 1. Reach unexplored states
        # 2. Improve performance in weak states
        # 3. Maximize state diversity

        # Type 1: Exploration goals
        for _ in range(n_goals // 2):
            goal = {"type": "explore", "target_state": self._sample_unexplored_state()}
            goals.append(goal)

        # Type 2: Improvement goals
        for weak_state, _ in self.weak_states[: n_goals // 2]:
            goal = {"type": "improve", "target_state": weak_state}
            goals.append(goal)

        self.goals = goals
        return goals

    def _sample_unexplored_state(self):
        """Sample a state that has been visited infrequently."""
        # Heuristic: generate random state
        sample_state = self.evaluation_env.reset()
        for _ in range(np.random.randint(1, 20)):
            action = self.evaluation_env.action_space.sample()
            sample_state, _, done, _ = self.evaluation_env.step(action)
            if done:
                break
        return self._state_to_key(sample_state)

    def goal_directed_training(self, goal, n_episodes=50):
        """
        Train to achieve a specific goal.

        Parameters:
            goal (dict): Goal specification
            n_episodes (int): Number of training episodes

        Returns:
            float: Success rate
        """
        successes = 0

        for _ in range(n_episodes):
            state = self.evaluation_env.reset()
            done = False
            achieved = False

            while not done:
                action = self.agent.select_action(state, training=True)
                next_state, reward, done, _ = self.evaluation_env.step(action)

                # Check if goal achieved
                if self._check_goal_achievement(next_state, goal):
                    achieved = True
                    reward += 10.0  # Bonus reward

                self.agent.learn(state, action, reward, next_state, done)
                state = next_state

            if achieved:
                successes += 1

        success_rate = successes / n_episodes
        self.goal_performance[str(goal)] = success_rate

        return success_rate

    def _check_goal_achievement(self, state, goal):
        """Check if goal is achieved in current state."""
        state_key = self._state_to_key(state)

        if goal["type"] == "explore":
            return state_key == goal["target_state"]
        elif goal["type"] == "improve":
            return state_key == goal["target_state"]

        return False

    def self_improve_cycle(self, n_cycles=5, episodes_per_cycle=100):
        """
        Run complete self-improvement cycle.

        Parameters:
            n_cycles (int): Number of improvement cycles
            episodes_per_cycle (int): Episodes per cycle

        Returns:
            dict: Improvement statistics
        """
        stats = {"cycles": []}

        for cycle in range(n_cycles):
            print(f"\n=== Self-Improvement Cycle {cycle + 1}/{n_cycles} ===")

            # 1. Identify weaknesses
            print("Identifying weaknesses...")
            weak_states = self.identify_weaknesses(n_episodes=50)
            print(f"Found {len(weak_states)} weak states")

            # 2. Generate goals
            print("Generating improvement goals...")
            goals = self.generate_goals(n_goals=10)
            print(f"Generated {len(goals)} goals")

            # 3. Focused training
            print("Focused training on weak areas...")
            training_stats = self.focused_training(
                n_episodes=episodes_per_cycle, focus_ratio=0.7
            )

            # 4. Goal-directed training
            print("Goal-directed training...")
            goal_success_rates = []
            for goal in goals[:3]:  # Train on subset of goals
                success_rate = self.goal_directed_training(goal, n_episodes=20)
                goal_success_rates.append(success_rate)
                print(f"  Goal {goal['type']}: {success_rate:.2%} success")

            cycle_stats = {
                "cycle": cycle,
                "n_weak_states": len(weak_states),
                "training_stats": training_stats,
                "goal_success_rates": goal_success_rates,
                "avg_goal_success": np.mean(goal_success_rates)
                if goal_success_rates
                else 0,
            }

            stats["cycles"].append(cycle_stats)

        return stats

    def save_progress(self, filepath):
        """Save self-improvement progress."""
        progress = {
            "state_performance": dict(self.state_performance),
            "weak_states": self.weak_states,
            "goals": self.goals,
            "goal_performance": self.goal_performance,
        }
        with open(filepath, "wb") as f:
            pickle.dump(progress, f)

    def load_progress(self, filepath):
        """Load self-improvement progress."""
        with open(filepath, "rb") as f:
            progress = pickle.load(f)
        self.state_performance = defaultdict(lambda: deque(maxlen=50), progress["state_performance"])
        self.weak_states = progress["weak_states"]
        self.goals = progress["goals"]
        self.goal_performance = progress["goal_performance"]
