"""
Helper utility functions for AutoDAIdact

This module contains general helper functions used across the project.
"""

import os
import json
import pickle
import random
import numpy as np
import torch


def set_random_seed(seed=42):
    """
    Set random seeds for reproducibility.

    Parameters:
        seed (int): Random seed value
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def ensure_dir(directory):
    """
    Ensure a directory exists, create if it doesn't.

    Parameters:
        directory (str): Path to directory
    """
    if not os.path.exists(directory):
        os.makedirs(directory, exist_ok=True)


def save_json(data, filepath):
    """
    Save data to JSON file.

    Parameters:
        data: Data to save (must be JSON serializable)
        filepath (str): Path to save file
    """
    ensure_dir(os.path.dirname(filepath))
    with open(filepath, "w") as f:
        json.dump(data, f, indent=2)


def load_json(filepath):
    """
    Load data from JSON file.

    Parameters:
        filepath (str): Path to JSON file

    Returns:
        Loaded data
    """
    with open(filepath, "r") as f:
        return json.load(f)


def save_pickle(data, filepath):
    """
    Save data using pickle.

    Parameters:
        data: Data to save
        filepath (str): Path to save file
    """
    ensure_dir(os.path.dirname(filepath))
    with open(filepath, "wb") as f:
        pickle.dump(data, f)


def load_pickle(filepath):
    """
    Load data from pickle file.

    Parameters:
        filepath (str): Path to pickle file

    Returns:
        Loaded data
    """
    with open(filepath, "rb") as f:
        return pickle.load(f)


def count_parameters(model):
    """
    Count the number of trainable parameters in a PyTorch model.

    Parameters:
        model (torch.nn.Module): PyTorch model

    Returns:
        int: Number of trainable parameters
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_device(device=None):
    """
    Get the appropriate device (CPU/GPU).

    Parameters:
        device (str, optional): Specific device ('cuda', 'cpu', or None for auto)

    Returns:
        torch.device: Device object
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(device)


def moving_average(data, window_size=100):
    """
    Calculate moving average of a list.

    Parameters:
        data (list): Input data
        window_size (int): Window size for moving average

    Returns:
        list: Moving averages
    """
    if len(data) < window_size:
        return [np.mean(data[:i+1]) for i in range(len(data))]

    moving_avg = []
    for i in range(len(data)):
        if i < window_size:
            moving_avg.append(np.mean(data[:i+1]))
        else:
            moving_avg.append(np.mean(data[i-window_size+1:i+1]))
    return moving_avg


def format_time(seconds):
    """
    Format seconds into human-readable time string.

    Parameters:
        seconds (float): Time in seconds

    Returns:
        str: Formatted time string
    """
    if seconds < 60:
        return f"{seconds:.2f}s"
    elif seconds < 3600:
        minutes = seconds / 60
        return f"{minutes:.2f}m"
    else:
        hours = seconds / 3600
        return f"{hours:.2f}h"


def print_config(config, title="Configuration"):
    """
    Pretty print a configuration dictionary.

    Parameters:
        config (dict): Configuration dictionary
        title (str): Title for the printout
    """
    print(f"\n{'='*60}")
    print(f"{title:^60}")
    print(f"{'='*60}")
    for key, value in config.items():
        print(f"{key:30s}: {value}")
    print(f"{'='*60}\n")


class RunningMeanStd:
    """
    Running mean and standard deviation calculator.
    Useful for normalizing observations in RL.
    """

    def __init__(self, epsilon=1e-4, shape=()):
        """
        Initialize running statistics.

        Parameters:
            epsilon (float): Small value to avoid division by zero
            shape (tuple): Shape of the data
        """
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = epsilon

    def update(self, x):
        """
        Update running statistics with new batch of data.

        Parameters:
            x (np.ndarray): New data
        """
        batch_mean = np.mean(x, axis=0)
        batch_var = np.var(x, axis=0)
        batch_count = x.shape[0]
        self.update_from_moments(batch_mean, batch_var, batch_count)

    def update_from_moments(self, batch_mean, batch_var, batch_count):
        """
        Update from batch statistics.

        Parameters:
            batch_mean: Batch mean
            batch_var: Batch variance
            batch_count: Batch count
        """
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count

        new_mean = self.mean + delta * batch_count / tot_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        M2 = m_a + m_b + np.square(delta) * self.count * batch_count / tot_count
        new_var = M2 / tot_count

        self.mean = new_mean
        self.var = new_var
        self.count = tot_count


def normalize(x, mean, std, epsilon=1e-8):
    """
    Normalize data using mean and standard deviation.

    Parameters:
        x: Input data
        mean: Mean for normalization
        std: Standard deviation for normalization
        epsilon: Small value to avoid division by zero

    Returns:
        Normalized data
    """
    return (x - mean) / (std + epsilon)
