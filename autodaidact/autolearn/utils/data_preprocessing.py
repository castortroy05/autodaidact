"""
Data preprocessing utilities for AutoDAIdact

This module provides functions for preparing data for both ML and RL tasks.
"""

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder
from sklearn.model_selection import train_test_split


# ============================================================================
# Text Preprocessing (for LLM tasks)
# ============================================================================


def prepare_text_data(texts, labels, tokenizer, max_length=512, test_size=0.2, random_state=42):
    """
    Prepare text data for training with transformers.

    Parameters:
        texts (list): List of text strings
        labels (list): List of labels
        tokenizer: HuggingFace tokenizer
        max_length (int): Maximum sequence length
        test_size (float): Proportion of test set
        random_state (int): Random seed

    Returns:
        tuple: (train_encodings, val_encodings, train_labels, val_labels)
    """
    # Split data
    train_texts, val_texts, train_labels, val_labels = train_test_split(
        texts, labels, test_size=test_size, random_state=random_state
    )

    # Tokenize
    train_encodings = tokenizer(
        train_texts,
        truncation=True,
        padding=True,
        max_length=max_length,
        return_tensors="pt",
    )

    val_encodings = tokenizer(
        val_texts,
        truncation=True,
        padding=True,
        max_length=max_length,
        return_tensors="pt",
    )

    return train_encodings, val_encodings, train_labels, val_labels


def clean_text(text, lowercase=True, remove_special_chars=False):
    """
    Clean text data.

    Parameters:
        text (str): Input text
        lowercase (bool): Convert to lowercase
        remove_special_chars (bool): Remove special characters

    Returns:
        str: Cleaned text
    """
    if lowercase:
        text = text.lower()

    if remove_special_chars:
        import re
        text = re.sub(r"[^a-zA-Z0-9\s]", "", text)

    # Remove extra whitespace
    text = " ".join(text.split())

    return text


# ============================================================================
# Numerical Data Preprocessing
# ============================================================================


def normalize_features(X_train, X_test=None, method="standard"):
    """
    Normalize numerical features.

    Parameters:
        X_train (np.ndarray): Training features
        X_test (np.ndarray, optional): Test features
        method (str): Normalization method ('standard' or 'minmax')

    Returns:
        tuple: (normalized_train, normalized_test, scaler)
    """
    if method == "standard":
        scaler = StandardScaler()
    elif method == "minmax":
        scaler = MinMaxScaler()
    else:
        raise ValueError(f"Unknown normalization method: {method}")

    X_train_normalized = scaler.fit_transform(X_train)

    if X_test is not None:
        X_test_normalized = scaler.transform(X_test)
        return X_train_normalized, X_test_normalized, scaler
    else:
        return X_train_normalized, None, scaler


def encode_labels(y_train, y_test=None):
    """
    Encode categorical labels to integers.

    Parameters:
        y_train: Training labels
        y_test: Test labels (optional)

    Returns:
        tuple: (encoded_train, encoded_test, encoder)
    """
    encoder = LabelEncoder()
    y_train_encoded = encoder.fit_transform(y_train)

    if y_test is not None:
        y_test_encoded = encoder.transform(y_test)
        return y_train_encoded, y_test_encoded, encoder
    else:
        return y_train_encoded, None, encoder


def handle_missing_values(data, strategy="mean", fill_value=None):
    """
    Handle missing values in data.

    Parameters:
        data (np.ndarray): Input data
        strategy (str): Strategy ('mean', 'median', 'mode', 'constant')
        fill_value: Value to use if strategy is 'constant'

    Returns:
        np.ndarray: Data with missing values handled
    """
    from sklearn.impute import SimpleImputer

    if strategy == "constant":
        imputer = SimpleImputer(strategy=strategy, fill_value=fill_value)
    else:
        imputer = SimpleImputer(strategy=strategy)

    return imputer.fit_transform(data)


# ============================================================================
# RL-Specific Preprocessing
# ============================================================================


def normalize_observations(observations, running_mean=None, running_std=None, epsilon=1e-8):
    """
    Normalize RL observations using running statistics.

    Parameters:
        observations (np.ndarray): Observations to normalize
        running_mean (np.ndarray): Running mean
        running_std (np.ndarray): Running standard deviation
        epsilon (float): Small value to avoid division by zero

    Returns:
        np.ndarray: Normalized observations
    """
    if running_mean is None:
        running_mean = 0
    if running_std is None:
        running_std = 1

    return (observations - running_mean) / (running_std + epsilon)


def stack_frames(frames, stack_size=4):
    """
    Stack multiple frames for frame-based RL (e.g., Atari).

    Parameters:
        frames (list): List of frames
        stack_size (int): Number of frames to stack

    Returns:
        np.ndarray: Stacked frames
    """
    if len(frames) < stack_size:
        # Pad with first frame
        frames = [frames[0]] * (stack_size - len(frames)) + frames

    return np.concatenate(frames[-stack_size:], axis=-1)


def discount_rewards(rewards, gamma=0.99):
    """
    Calculate discounted cumulative rewards.

    Parameters:
        rewards (list): List of rewards
        gamma (float): Discount factor

    Returns:
        np.ndarray: Discounted rewards
    """
    discounted = np.zeros_like(rewards, dtype=np.float64)
    running_sum = 0

    for t in reversed(range(len(rewards))):
        running_sum = running_sum * gamma + rewards[t]
        discounted[t] = running_sum

    return discounted


# ============================================================================
# Data Augmentation
# ============================================================================


def augment_observations(observation, augmentation_type="noise", noise_scale=0.01):
    """
    Augment RL observations for data efficiency.

    Parameters:
        observation (np.ndarray): Input observation
        augmentation_type (str): Type of augmentation ('noise', 'flip')
        noise_scale (float): Scale of noise to add

    Returns:
        np.ndarray: Augmented observation
    """
    if augmentation_type == "noise":
        noise = np.random.normal(0, noise_scale, observation.shape)
        return observation + noise

    elif augmentation_type == "flip":
        # Random horizontal flip (for image observations)
        if np.random.random() > 0.5:
            return np.fliplr(observation)
        return observation

    else:
        raise ValueError(f"Unknown augmentation type: {augmentation_type}")


# ============================================================================
# Batch Processing
# ============================================================================


def create_batches(data, batch_size, shuffle=True):
    """
    Create batches from data.

    Parameters:
        data (np.ndarray or tuple): Data to batch
        batch_size (int): Batch size
        shuffle (bool): Whether to shuffle data

    Returns:
        list: List of batches
    """
    if isinstance(data, tuple):
        # Multiple arrays (e.g., states, actions, rewards)
        n_samples = len(data[0])
        indices = np.arange(n_samples)

        if shuffle:
            np.random.shuffle(indices)

        batches = []
        for start_idx in range(0, n_samples, batch_size):
            batch_indices = indices[start_idx : start_idx + batch_size]
            batch = tuple(arr[batch_indices] for arr in data)
            batches.append(batch)

        return batches

    else:
        # Single array
        n_samples = len(data)
        indices = np.arange(n_samples)

        if shuffle:
            np.random.shuffle(indices)

        batches = []
        for start_idx in range(0, n_samples, batch_size):
            batch_indices = indices[start_idx : start_idx + batch_size]
            batches.append(data[batch_indices])

        return batches


def to_tensor(data, device="cpu", dtype=torch.float32):
    """
    Convert numpy array to PyTorch tensor.

    Parameters:
        data (np.ndarray): Input data
        device (str): Device to place tensor on
        dtype: PyTorch data type

    Returns:
        torch.Tensor: PyTorch tensor
    """
    if isinstance(data, torch.Tensor):
        return data.to(device)

    return torch.tensor(data, dtype=dtype, device=device)


# ============================================================================
# Data Validation
# ============================================================================


def validate_data_shapes(X, y, task="classification"):
    """
    Validate data shapes and types.

    Parameters:
        X: Features
        y: Labels
        task (str): Task type ('classification' or 'regression')

    Returns:
        bool: True if valid

    Raises:
        ValueError: If data is invalid
    """
    if len(X) != len(y):
        raise ValueError(f"X and y must have same length. Got {len(X)} and {len(y)}")

    if len(X) == 0:
        raise ValueError("Data is empty")

    if task == "classification":
        unique_labels = np.unique(y)
        if len(unique_labels) < 2:
            raise ValueError(
                f"Classification requires at least 2 classes. Got {len(unique_labels)}"
            )

    return True


def split_sequences(sequences, n_steps_in, n_steps_out=1):
    """
    Split sequences into input/output pairs for time series prediction.

    Parameters:
        sequences (np.ndarray): Input sequences
        n_steps_in (int): Number of input time steps
        n_steps_out (int): Number of output time steps

    Returns:
        tuple: (X, y) arrays
    """
    X, y = [], []

    for i in range(len(sequences)):
        end_idx = i + n_steps_in
        out_end_idx = end_idx + n_steps_out

        if out_end_idx > len(sequences):
            break

        seq_x = sequences[i:end_idx]
        seq_y = sequences[end_idx:out_end_idx]

        X.append(seq_x)
        y.append(seq_y)

    return np.array(X), np.array(y)
