"""
Multi-Agent Reinforcement Learning Framework

Support for cooperative and competitive multi-agent scenarios.
"""

import numpy as np
from collections import defaultdict


class MultiAgentEnvironment:
    """Wrapper for multi-agent environments."""

    def __init__(self, env, n_agents):
        """
        Initialize multi-agent environment.

        Parameters:
            env: Base environment
            n_agents (int): Number of agents
        """
        self.env = env
        self.n_agents = n_agents

    def reset(self):
        """Reset environment for all agents."""
        return [self.env.reset() for _ in range(self.n_agents)]

    def step(self, actions):
        """
        Take a step with all agent actions.

        Parameters:
            actions (list): List of actions for each agent

        Returns:
            tuple: (observations, rewards, dones, infos)
        """
        observations = []
        rewards = []
        dones = []
        infos = []

        for action in actions:
            obs, reward, done, info = self.env.step(action)
            observations.append(obs)
            rewards.append(reward)
            dones.append(done)
            infos.append(info)

        return observations, rewards, dones, infos


class MADDPGCoordinator:
    """
    Multi-Agent DDPG coordinator for cooperative/competitive scenarios.
    """

    def __init__(self, agents, communication=False):
        """
        Initialize MADDPG coordinator.

        Parameters:
            agents (list): List of agents
            communication (bool): Whether agents can communicate
        """
        self.agents = agents
        self.communication = communication
        self.messages = defaultdict(list) if communication else None

    def select_actions(self, observations, training=True):
        """
        Get actions from all agents.

        Parameters:
            observations (list): Observations for each agent
            training (bool): Training mode

        Returns:
            list: Actions from all agents
        """
        if self.communication:
            # Share information between agents
            for i, agent in enumerate(self.agents):
                agent_messages = [observations[j] for j in range(len(self.agents)) if j != i]
                self.messages[i] = agent_messages

        actions = []
        for i, (agent, obs) in enumerate(zip(self.agents, observations)):
            action = agent.select_action(obs, training)
            actions.append(action)

        return actions

    def learn(self, observations, actions, rewards, next_observations, dones):
        """
        Update all agents.

        Parameters:
            observations (list): Observations for each agent
            actions (list): Actions taken
            rewards (list): Rewards received
            next_observations (list): Next observations
            dones (list): Done flags
        """
        for i, agent in enumerate(self.agents):
            agent.learn(
                observations[i],
                actions[i],
                rewards[i],
                next_observations[i],
                dones[i],
            )


class CompetitiveScenario:
    """Coordinator for competitive multi-agent scenarios."""

    def __init__(self, agents):
        """
        Initialize competitive scenario.

        Parameters:
            agents (list): Competing agents
        """
        self.agents = agents
        self.scores = [0] * len(agents)

    def run_episode(self, env, max_steps=1000):
        """
        Run one episode of competition.

        Parameters:
            env: Environment
            max_steps (int): Maximum steps

        Returns:
            dict: Episode results
        """
        observations = env.reset()
        episode_rewards = [0] * len(self.agents)

        for step in range(max_steps):
            # Get actions from all agents
            actions = [
                agent.select_action(obs, training=True)
                for agent, obs in zip(self.agents, observations)
            ]

            # Step environment
            next_observations, rewards, dones, _ = env.step(actions)

            # Update agents
            for i, agent in enumerate(self.agents):
                agent.learn(
                    observations[i],
                    actions[i],
                    rewards[i],
                    next_observations[i],
                    dones[i],
                )
                episode_rewards[i] += rewards[i]

            observations = next_observations

            if all(dones):
                break

        # Update scores
        winner = np.argmax(episode_rewards)
        self.scores[winner] += 1

        return {
            "episode_rewards": episode_rewards,
            "winner": winner,
            "scores": self.scores.copy(),
        }
