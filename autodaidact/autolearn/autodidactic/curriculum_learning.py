"""
Curriculum Learning Framework

This module implements curriculum learning strategies that progressively
increase task difficulty to improve learning efficiency and final performance.

Reference: "Curriculum Learning" (Bengio et al., 2009)
"""

import numpy as np
from collections import deque
import gym


class CurriculumScheduler:
    """
    Base class for curriculum schedules that determine task difficulty progression.
    """

    def __init__(self):
        """Initialize curriculum scheduler."""
        self.current_level = 0
        self.performance_history = deque(maxlen=100)

    def should_advance(self, performance):
        """
        Determine if curriculum should advance to next level.

        Parameters:
            performance (float): Current performance metric

        Returns:
            bool: Whether to advance
        """
        raise NotImplementedError("Subclasses must implement should_advance")

    def advance(self):
        """Advance to next curriculum level."""
        self.current_level += 1

    def get_current_level(self):
        """Get current curriculum level."""
        return self.current_level

    def reset(self):
        """Reset curriculum to beginning."""
        self.current_level = 0
        self.performance_history.clear()


class ThresholdScheduler(CurriculumScheduler):
    """
    Curriculum scheduler that advances when performance exceeds a threshold.
    """

    def __init__(self, thresholds, window_size=10):
        """
        Initialize threshold-based scheduler.

        Parameters:
            thresholds (list): Performance thresholds for each level
            window_size (int): Number of episodes to average for decision
        """
        super().__init__()
        self.thresholds = thresholds
        self.window_size = window_size

    def should_advance(self, performance):
        """
        Check if performance exceeds current threshold.

        Parameters:
            performance (float): Current episode performance

        Returns:
            bool: Whether to advance
        """
        self.performance_history.append(performance)

        if len(self.performance_history) < self.window_size:
            return False

        # Check if average performance exceeds threshold
        avg_performance = np.mean(list(self.performance_history)[-self.window_size:])

        if self.current_level < len(self.thresholds):
            return avg_performance >= self.thresholds[self.current_level]

        return False


class ProgressionScheduler(CurriculumScheduler):
    """
    Curriculum scheduler that advances based on fixed episode intervals.
    """

    def __init__(self, level_episodes):
        """
        Initialize progression-based scheduler.

        Parameters:
            level_episodes (list): Number of episodes for each level
        """
        super().__init__()
        self.level_episodes = level_episodes
        self.episode_count = 0

    def should_advance(self, performance=None):
        """
        Check if enough episodes have passed.

        Parameters:
            performance: Ignored (for API consistency)

        Returns:
            bool: Whether to advance
        """
        self.episode_count += 1

        if self.current_level < len(self.level_episodes):
            if self.episode_count >= self.level_episodes[self.current_level]:
                self.episode_count = 0
                return True

        return False


class AdaptiveScheduler(CurriculumScheduler):
    """
    Adaptive curriculum scheduler that adjusts based on learning rate.

    Advances when learning plateaus (low variance in recent performance).
    """

    def __init__(self, patience=20, improvement_threshold=0.01):
        """
        Initialize adaptive scheduler.

        Parameters:
            patience (int): Episodes to wait before checking for plateau
            improvement_threshold (float): Minimum improvement rate
        """
        super().__init__()
        self.patience = patience
        self.improvement_threshold = improvement_threshold
        self.best_performance = -float("inf")
        self.episodes_since_improvement = 0

    def should_advance(self, performance):
        """
        Check if learning has plateaued.

        Parameters:
            performance (float): Current episode performance

        Returns:
            bool: Whether to advance
        """
        self.performance_history.append(performance)

        if len(self.performance_history) < self.patience:
            return False

        # Check for improvement
        recent_avg = np.mean(list(self.performance_history)[-self.patience:])

        if recent_avg > self.best_performance * (1 + self.improvement_threshold):
            self.best_performance = recent_avg
            self.episodes_since_improvement = 0
        else:
            self.episodes_since_improvement += 1

        # Advance if no improvement for patience episodes
        if self.episodes_since_improvement >= self.patience:
            self.episodes_since_improvement = 0
            self.best_performance = -float("inf")
            return True

        return False


class CurriculumEnvironment:
    """
    Wrapper for environments with curriculum learning support.

    Adjusts environment difficulty based on curriculum scheduler.
    """

    def __init__(self, env, scheduler, difficulty_params):
        """
        Initialize curriculum environment.

        Parameters:
            env: Base environment
            scheduler (CurriculumScheduler): Curriculum scheduler
            difficulty_params (list): List of difficulty parameter dicts for each level
        """
        self.env = env
        self.scheduler = scheduler
        self.difficulty_params = difficulty_params
        self.current_params = difficulty_params[0] if difficulty_params else {}

    def reset(self):
        """Reset environment with current difficulty."""
        # Update environment parameters based on curriculum level
        level = self.scheduler.get_current_level()
        if level < len(self.difficulty_params):
            self.current_params = self.difficulty_params[level]
            self._apply_difficulty(self.current_params)

        return self.env.reset()

    def step(self, action):
        """Step environment."""
        return self.env.step(action)

    def _apply_difficulty(self, params):
        """
        Apply difficulty parameters to environment.

        Parameters:
            params (dict): Difficulty parameters
        """
        # This is environment-specific
        # Example: for CartPole, could adjust pole length, gravity, etc.
        for key, value in params.items():
            if hasattr(self.env, key):
                setattr(self.env, key, value)

    def update_curriculum(self, performance):
        """
        Update curriculum based on performance.

        Parameters:
            performance (float): Episode performance

        Returns:
            bool: Whether curriculum advanced
        """
        if self.scheduler.should_advance(performance):
            self.scheduler.advance()
            print(
                f"Curriculum advanced to level {self.scheduler.get_current_level()}"
            )
            return True
        return False

    def get_current_level(self):
        """Get current curriculum level."""
        return self.scheduler.get_current_level()

    def close(self):
        """Close environment."""
        self.env.close()


class TaskCurriculum:
    """
    Curriculum over multiple different tasks.

    Trains on simpler tasks before advancing to more complex ones.
    """

    def __init__(self, tasks, scheduler):
        """
        Initialize task curriculum.

        Parameters:
            tasks (list): List of (task_name, task_constructor) tuples
            scheduler (CurriculumScheduler): Curriculum scheduler
        """
        self.tasks = tasks
        self.scheduler = scheduler
        self.current_env = None
        self._create_current_env()

    def _create_current_env(self):
        """Create environment for current task."""
        if self.current_env is not None:
            self.current_env.close()

        level = self.scheduler.get_current_level()
        if level < len(self.tasks):
            task_name, task_constructor = self.tasks[level]
            self.current_env = task_constructor()
            print(f"Switched to task: {task_name} (Level {level})")
        else:
            # Stay at last task
            task_name, task_constructor = self.tasks[-1]
            self.current_env = task_constructor()

    def reset(self):
        """Reset current task environment."""
        return self.current_env.reset()

    def step(self, action):
        """Step current task environment."""
        return self.current_env.step(action)

    def update_curriculum(self, performance):
        """
        Update curriculum based on performance.

        Parameters:
            performance (float): Episode performance

        Returns:
            bool: Whether curriculum advanced
        """
        if self.scheduler.should_advance(performance):
            self.scheduler.advance()
            self._create_current_env()
            return True
        return False

    def get_current_task(self):
        """Get current task name."""
        level = self.scheduler.get_current_level()
        if level < len(self.tasks):
            return self.tasks[level][0]
        return self.tasks[-1][0]

    def close(self):
        """Close current environment."""
        if self.current_env is not None:
            self.current_env.close()


class SelfPacedCurriculum:
    """
    Self-paced curriculum that automatically adjusts difficulty.

    Maintains a distribution over task difficulties and samples based on
    learning progress.
    """

    def __init__(self, difficulty_levels, initial_focus=0.5):
        """
        Initialize self-paced curriculum.

        Parameters:
            difficulty_levels (list): List of difficulty levels
            initial_focus (float): Initial focus on easier tasks (0-1)
        """
        self.difficulty_levels = difficulty_levels
        self.n_levels = len(difficulty_levels)

        # Initialize probabilities (favor easier tasks initially)
        self.probabilities = self._compute_initial_probs(initial_focus)

        # Track performance per level
        self.level_performance = {level: deque(maxlen=50) for level in range(self.n_levels)}

    def _compute_initial_probs(self, focus):
        """
        Compute initial probability distribution.

        Parameters:
            focus (float): Focus on easier tasks (0=uniform, 1=only easiest)

        Returns:
            np.ndarray: Probability distribution
        """
        probs = np.exp(-focus * np.arange(self.n_levels))
        return probs / probs.sum()

    def sample_difficulty(self):
        """
        Sample difficulty level based on current probabilities.

        Returns:
            int: Sampled difficulty level
        """
        return np.random.choice(self.n_levels, p=self.probabilities)

    def update(self, level, performance):
        """
        Update curriculum based on performance at a level.

        Parameters:
            level (int): Difficulty level
            performance (float): Performance achieved
        """
        self.level_performance[level].append(performance)

        # Update probabilities based on learning progress
        self._update_probabilities()

    def _update_probabilities(self):
        """Update sampling probabilities based on learning progress."""
        # Compute competence for each level
        competences = []
        for level in range(self.n_levels):
            if len(self.level_performance[level]) > 0:
                # Competence = recent average performance
                comp = np.mean(list(self.level_performance[level]))
            else:
                comp = 0.0
            competences.append(comp)

        competences = np.array(competences)

        # Focus on tasks where competence is intermediate (learning zone)
        # Use Gaussian weighting centered at current competence
        target_competence = 0.5  # Target competence level

        # Calculate distance from target
        distances = np.abs(competences - target_competence)

        # Convert to probabilities (closer to target = higher probability)
        probs = np.exp(-2 * distances)
        probs += 0.1  # Ensure minimum probability for exploration

        # Normalize
        self.probabilities = probs / probs.sum()

    def get_probabilities(self):
        """Get current sampling probabilities."""
        return self.probabilities.copy()

    def get_competences(self):
        """Get competence estimates for each level."""
        competences = []
        for level in range(self.n_levels):
            if len(self.level_performance[level]) > 0:
                comp = np.mean(list(self.level_performance[level]))
            else:
                comp = 0.0
            competences.append(comp)
        return np.array(competences)
