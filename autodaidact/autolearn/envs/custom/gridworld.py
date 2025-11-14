"""
GridWorld Environment

A customizable grid-based environment for RL experiments.
"""

import numpy as np
import gym
from gym import spaces


class GridWorld(gym.Env):
    """Customizable GridWorld environment."""

    def __init__(self, grid_size=10, n_obstacles=10, sparse_reward=True):
        """
        Initialize GridWorld.

        Parameters:
            grid_size (int): Size of the grid (grid_size x grid_size)
            n_obstacles (int): Number of obstacles
            sparse_reward (bool): If True, reward only at goal
        """
        super(GridWorld, self).__init__()

        self.grid_size = grid_size
        self.n_obstacles = n_obstacles
        self.sparse_reward = sparse_reward

        # Define action and observation spaces
        self.action_space = spaces.Discrete(4)  # Up, Down, Left, Right
        self.observation_space = spaces.Box(
            low=0, high=grid_size - 1, shape=(2,), dtype=np.float32
        )

        # Initialize grid
        self.grid = np.zeros((grid_size, grid_size))
        self.agent_pos = None
        self.goal_pos = None
        self.obstacles = []

        self.reset()

    def reset(self):
        """Reset environment to initial state."""
        # Clear grid
        self.grid = np.zeros((self.grid_size, self.grid_size))

        # Place agent at random position
        self.agent_pos = [
            np.random.randint(0, self.grid_size),
            np.random.randint(0, self.grid_size),
        ]

        # Place goal
        while True:
            self.goal_pos = [
                np.random.randint(0, self.grid_size),
                np.random.randint(0, self.grid_size),
            ]
            if self.goal_pos != self.agent_pos:
                break

        # Place obstacles
        self.obstacles = []
        for _ in range(self.n_obstacles):
            while True:
                obs_pos = [
                    np.random.randint(0, self.grid_size),
                    np.random.randint(0, self.grid_size),
                ]
                if obs_pos != self.agent_pos and obs_pos != self.goal_pos:
                    self.obstacles.append(obs_pos)
                    break

        return np.array(self.agent_pos, dtype=np.float32)

    def step(self, action):
        """
        Take a step in the environment.

        Parameters:
            action (int): Action to take (0=up, 1=down, 2=left, 3=right)

        Returns:
            tuple: (observation, reward, done, info)
        """
        # Move agent
        new_pos = self.agent_pos.copy()

        if action == 0:  # Up
            new_pos[0] = max(0, new_pos[0] - 1)
        elif action == 1:  # Down
            new_pos[0] = min(self.grid_size - 1, new_pos[0] + 1)
        elif action == 2:  # Left
            new_pos[1] = max(0, new_pos[1] - 1)
        elif action == 3:  # Right
            new_pos[1] = min(self.grid_size - 1, new_pos[1] + 1)

        # Check if hit obstacle
        if new_pos in self.obstacles:
            reward = -1.0
            done = False
        elif new_pos == self.goal_pos:
            reward = 10.0
            done = True
        else:
            self.agent_pos = new_pos
            if self.sparse_reward:
                reward = 0.0
            else:
                # Dense reward: negative distance to goal
                dist = np.linalg.norm(np.array(self.agent_pos) - np.array(self.goal_pos))
                reward = -0.1 * dist
            done = False

        obs = np.array(self.agent_pos, dtype=np.float32)
        info = {"goal_pos": self.goal_pos}

        return obs, reward, done, info

    def render(self, mode="human"):
        """Render the environment."""
        grid = np.zeros((self.grid_size, self.grid_size), dtype=str)
        grid[:] = "."

        # Place obstacles
        for obs in self.obstacles:
            grid[obs[0], obs[1]] = "X"

        # Place goal
        grid[self.goal_pos[0], self.goal_pos[1]] = "G"

        # Place agent
        grid[self.agent_pos[0], self.agent_pos[1]] = "A"

        print("\n" + "\n".join([" ".join(row) for row in grid]))

    def close(self):
        """Close the environment."""
        pass


class TextWorld(gym.Env):
    """Simple text-based environment for testing LLM integration."""

    def __init__(self, scenario="treasure_hunt"):
        """
        Initialize TextWorld.

        Parameters:
            scenario (str): Scenario name
        """
        super(TextWorld, self).__init__()

        self.scenario = scenario
        self.state_descriptions = self._load_scenario(scenario)
        self.current_state = 0

        # Action space: text commands mapped to integers
        self.action_space = spaces.Discrete(4)
        self.observation_space = spaces.Box(low=0, high=len(self.state_descriptions), shape=(1,), dtype=np.int32)

    def _load_scenario(self, scenario):
        """Load scenario descriptions."""
        if scenario == "treasure_hunt":
            return {
                0: "You are in a dark forest. There are paths north and east.",
                1: "You are at a river. There is a bridge to the east.",
                2: "You are in a cave. You see a treasure chest!",
                3: "You fell into a trap! Game over.",
            }
        return {}

    def reset(self):
        """Reset environment."""
        self.current_state = 0
        return np.array([self.current_state], dtype=np.int32)

    def step(self, action):
        """Take a step."""
        # Simple state transitions
        if self.current_state == 0:
            if action == 0:  # North
                self.current_state = 1
                reward = 0
            elif action == 1:  # East
                self.current_state = 3
                reward = -10
            else:
                reward = -1
        elif self.current_state == 1:
            if action == 1:  # East
                self.current_state = 2
                reward = 10
            else:
                reward = -1
        else:
            reward = 0

        done = self.current_state in [2, 3]
        obs = np.array([self.current_state], dtype=np.int32)
        info = {"description": self.state_descriptions.get(self.current_state, "")}

        return obs, reward, done, info

    def render(self, mode="human"):
        """Render current state."""
        print(self.state_descriptions.get(self.current_state, "Unknown state"))

    def close(self):
        """Close environment."""
        pass
