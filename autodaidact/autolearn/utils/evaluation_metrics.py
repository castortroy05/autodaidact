"""
Evaluation metrics for AutoDAIdact

This module provides metrics for evaluating both RL agents and ML models.
"""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    mean_squared_error,
    mean_absolute_error,
    r2_score,
)


# ============================================================================
# Reinforcement Learning Metrics
# ============================================================================


def evaluate_rl_agent(env, agent, num_episodes=100, max_steps=1000, render=False):
    """
    Evaluate an RL agent on an environment.

    Parameters:
        env: Gym environment
        agent: RL agent with select_action method
        num_episodes (int): Number of evaluation episodes
        max_steps (int): Maximum steps per episode
        render (bool): Whether to render the environment

    Returns:
        dict: Evaluation metrics including mean/std reward, success rate, etc.
    """
    episode_rewards = []
    episode_lengths = []
    successes = []

    for episode in range(num_episodes):
        state = env.reset()
        episode_reward = 0
        episode_length = 0
        done = False

        for step in range(max_steps):
            if render:
                env.render()

            action = agent.select_action(state, training=False)
            state, reward, done, info = env.step(action)

            episode_reward += reward
            episode_length += 1

            if done:
                break

        episode_rewards.append(episode_reward)
        episode_lengths.append(episode_length)

        # Check for success (environment-dependent)
        if "success" in info:
            successes.append(info["success"])

    metrics = {
        "mean_reward": np.mean(episode_rewards),
        "std_reward": np.std(episode_rewards),
        "min_reward": np.min(episode_rewards),
        "max_reward": np.max(episode_rewards),
        "median_reward": np.median(episode_rewards),
        "mean_episode_length": np.mean(episode_lengths),
        "std_episode_length": np.std(episode_lengths),
    }

    if successes:
        metrics["success_rate"] = np.mean(successes)

    return metrics, episode_rewards


def calculate_returns(rewards, gamma=0.99):
    """
    Calculate discounted returns from rewards.

    Parameters:
        rewards (list): List of rewards
        gamma (float): Discount factor

    Returns:
        list: Discounted returns
    """
    returns = []
    G = 0
    for reward in reversed(rewards):
        G = reward + gamma * G
        returns.insert(0, G)
    return returns


def calculate_advantage(rewards, values, gamma=0.99, lambda_=0.95):
    """
    Calculate Generalized Advantage Estimation (GAE).

    Parameters:
        rewards (list): Rewards
        values (list): Value estimates
        gamma (float): Discount factor
        lambda_ (float): GAE lambda parameter

    Returns:
        np.ndarray: Advantages
    """
    advantages = np.zeros_like(rewards)
    last_advantage = 0

    for t in reversed(range(len(rewards))):
        if t == len(rewards) - 1:
            next_value = 0
        else:
            next_value = values[t + 1]

        delta = rewards[t] + gamma * next_value - values[t]
        advantages[t] = last_advantage = delta + gamma * lambda_ * last_advantage

    return advantages


# ============================================================================
# Classification Metrics
# ============================================================================


def evaluate_classification(y_true, y_pred, y_prob=None, average="weighted"):
    """
    Comprehensive classification evaluation.

    Parameters:
        y_true: True labels
        y_pred: Predicted labels
        y_prob: Predicted probabilities (optional, for AUC)
        average (str): Averaging method for multi-class metrics

    Returns:
        dict: Classification metrics
    """
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average=average, zero_division=0),
        "recall": recall_score(y_true, y_pred, average=average, zero_division=0),
        "f1": f1_score(y_true, y_pred, average=average, zero_division=0),
    }

    # Add AUC if probabilities provided
    if y_prob is not None:
        try:
            if len(np.unique(y_true)) == 2:  # Binary classification
                metrics["auc"] = roc_auc_score(y_true, y_prob)
            else:  # Multi-class
                metrics["auc"] = roc_auc_score(
                    y_true, y_prob, multi_class="ovr", average=average
                )
        except ValueError:
            pass  # Skip AUC if not applicable

    # Confusion matrix
    metrics["confusion_matrix"] = confusion_matrix(y_true, y_pred)

    return metrics


def print_classification_report(metrics, title="Classification Results"):
    """
    Pretty print classification metrics.

    Parameters:
        metrics (dict): Classification metrics from evaluate_classification
        title (str): Report title
    """
    print(f"\n{'='*60}")
    print(f"{title:^60}")
    print(f"{'='*60}")
    print(f"Accuracy:  {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1 Score:  {metrics['f1']:.4f}")
    if "auc" in metrics:
        print(f"AUC:       {metrics['auc']:.4f}")

    if "confusion_matrix" in metrics:
        print(f"\nConfusion Matrix:")
        print(metrics["confusion_matrix"])
    print(f"{'='*60}\n")


# ============================================================================
# Regression Metrics
# ============================================================================


def evaluate_regression(y_true, y_pred):
    """
    Comprehensive regression evaluation.

    Parameters:
        y_true: True values
        y_pred: Predicted values

    Returns:
        dict: Regression metrics
    """
    metrics = {
        "mse": mean_squared_error(y_true, y_pred),
        "rmse": np.sqrt(mean_squared_error(y_true, y_pred)),
        "mae": mean_absolute_error(y_true, y_pred),
        "r2": r2_score(y_true, y_pred),
        "mape": mean_absolute_percentage_error(y_true, y_pred),
    }

    return metrics


def mean_absolute_percentage_error(y_true, y_pred, epsilon=1e-8):
    """
    Calculate Mean Absolute Percentage Error (MAPE).

    Parameters:
        y_true: True values
        y_pred: Predicted values
        epsilon: Small value to avoid division by zero

    Returns:
        float: MAPE value
    """
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    return np.mean(np.abs((y_true - y_pred) / (y_true + epsilon))) * 100


def print_regression_report(metrics, title="Regression Results"):
    """
    Pretty print regression metrics.

    Parameters:
        metrics (dict): Regression metrics from evaluate_regression
        title (str): Report title
    """
    print(f"\n{'='*60}")
    print(f"{title:^60}")
    print(f"{'='*60}")
    print(f"MSE:  {metrics['mse']:.4f}")
    print(f"RMSE: {metrics['rmse']:.4f}")
    print(f"MAE:  {metrics['mae']:.4f}")
    print(f"R²:   {metrics['r2']:.4f}")
    print(f"MAPE: {metrics['mape']:.2f}%")
    print(f"{'='*60}\n")


# ============================================================================
# Learning Curve Analysis
# ============================================================================


def analyze_learning_curve(rewards, window_size=100):
    """
    Analyze learning curve from training rewards.

    Parameters:
        rewards (list): Episode rewards
        window_size (int): Window for moving average

    Returns:
        dict: Learning curve statistics
    """
    rewards = np.array(rewards)

    # Calculate moving average
    if len(rewards) >= window_size:
        moving_avg = np.convolve(
            rewards, np.ones(window_size) / window_size, mode="valid"
        )
    else:
        moving_avg = rewards

    metrics = {
        "final_mean_reward": np.mean(rewards[-window_size:]),
        "final_std_reward": np.std(rewards[-window_size:]),
        "best_mean_reward": np.max(moving_avg) if len(moving_avg) > 0 else 0,
        "convergence_episode": np.argmax(moving_avg) if len(moving_avg) > 0 else 0,
        "improvement_rate": (rewards[-1] - rewards[0]) / len(rewards)
        if len(rewards) > 0
        else 0,
    }

    return metrics


def is_converged(rewards, window_size=100, threshold=0.01):
    """
    Check if training has converged based on reward stability.

    Parameters:
        rewards (list): Episode rewards
        window_size (int): Window for checking stability
        threshold (float): Maximum allowed coefficient of variation

    Returns:
        bool: True if converged
    """
    if len(rewards) < window_size:
        return False

    recent_rewards = rewards[-window_size:]
    mean_reward = np.mean(recent_rewards)
    std_reward = np.std(recent_rewards)

    # Coefficient of variation
    cv = std_reward / (abs(mean_reward) + 1e-8)

    return cv < threshold
