"""
Model-Agnostic Meta-Learning (MAML) Framework

This module implements MAML for fast adaptation to new tasks.

Reference: "Model-Agnostic Meta-Learning for Fast Adaptation of Deep Networks"
           (Finn et al., 2017)
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from copy import deepcopy


class MAMLAgent:
    """
    MAML agent that learns to quickly adapt to new tasks.

    MAML trains a model's initial parameters such that the model has maximal
    performance on a new task after a few gradient steps.
    """

    def __init__(
        self,
        model,
        inner_lr=0.01,
        outer_lr=0.001,
        n_inner_steps=1,
        device=None,
    ):
        """
        Initialize MAML agent.

        Parameters:
            model: Neural network model
            inner_lr (float): Learning rate for task adaptation
            outer_lr (float): Learning rate for meta-update
            n_inner_steps (int): Number of adaptation steps per task
            device: Device to use
        """
        self.model = model
        self.inner_lr = inner_lr
        self.n_inner_steps = n_inner_steps

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.model.to(self.device)
        self.meta_optimizer = optim.Adam(self.model.parameters(), lr=outer_lr)

    def adapt(self, support_data, support_labels):
        """
        Adapt model to a new task using support set.

        Parameters:
            support_data: Support set inputs
            support_labels: Support set labels

        Returns:
            Adapted model
        """
        # Create a copy of the model for adaptation
        adapted_model = deepcopy(self.model)
        adapted_model.train()

        # Inner loop: adapt to task
        optimizer = optim.SGD(adapted_model.parameters(), lr=self.inner_lr)

        for _ in range(self.n_inner_steps):
            predictions = adapted_model(support_data)
            loss = nn.functional.mse_loss(predictions, support_labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        return adapted_model

    def meta_train(self, task_batch):
        """
        Perform meta-training update across a batch of tasks.

        Parameters:
            task_batch (list): List of (support_data, support_labels, query_data, query_labels)

        Returns:
            float: Meta-training loss
        """
        self.meta_optimizer.zero_grad()
        meta_loss = 0.0

        for support_data, support_labels, query_data, query_labels in task_batch:
            # Convert to tensors
            support_data = support_data.to(self.device)
            support_labels = support_labels.to(self.device)
            query_data = query_data.to(self.device)
            query_labels = query_labels.to(self.device)

            # Adapt to task
            adapted_model = self.adapt(support_data, support_labels)

            # Compute loss on query set
            predictions = adapted_model(query_data)
            task_loss = nn.functional.mse_loss(predictions, query_labels)
            meta_loss += task_loss

        # Meta-update
        meta_loss /= len(task_batch)
        meta_loss.backward()
        self.meta_optimizer.step()

        return meta_loss.item()

    def save(self, filepath):
        """Save model."""
        torch.save(self.model.state_dict(), filepath)

    def load(self, filepath):
        """Load model."""
        self.model.load_state_dict(torch.load(filepath, map_location=self.device))
