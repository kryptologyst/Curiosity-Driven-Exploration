"""Curiosity-driven exploration models."""

from typing import Tuple, Optional, Dict, Any
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import gymnasium as gym
from gymnasium import spaces
import logging

logger = logging.getLogger(__name__)


class CuriosityModel(nn.Module):
    """Forward dynamics model for curiosity-driven exploration.
    
    This model predicts the next state given the current state and action,
    and the prediction error serves as intrinsic reward.
    """
    
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_size: int = 64,
        learning_rate: float = 1e-3,
        device: str = "cpu"
    ) -> None:
        """Initialize the curiosity model.
        
        Args:
            state_dim: Dimension of state space
            action_dim: Dimension of action space
            hidden_size: Size of hidden layers
            learning_rate: Learning rate for optimizer
            device: Device to run on
        """
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.device = device
        
        # Forward dynamics model
        self.model = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, state_dim)
        )
        
        self.optimizer = torch.optim.Adam(self.parameters(), lr=learning_rate)
        self.loss_fn = nn.MSELoss()
        
        # Move to device
        self.to(device)
        
    def forward(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """Forward pass of the curiosity model.
        
        Args:
            state: Current state (batch_size, state_dim)
            action: Action taken (batch_size, action_dim)
            
        Returns:
            Predicted next state (batch_size, state_dim)
        """
        x = torch.cat([state, action], dim=1)
        return self.model(x)
    
    def compute_intrinsic_reward(
        self,
        state: np.ndarray,
        action: np.ndarray,
        next_state: np.ndarray
    ) -> float:
        """Compute intrinsic reward based on prediction error.
        
        Args:
            state: Current state
            action: Action taken (one-hot encoded)
            next_state: Actual next state
            
        Returns:
            Intrinsic reward (prediction error)
        """
        # Convert to tensors
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        action_tensor = torch.FloatTensor(action).unsqueeze(0).to(self.device)
        next_state_tensor = torch.FloatTensor(next_state).unsqueeze(0).to(self.device)
        
        # Predict next state
        with torch.no_grad():
            predicted_next_state = self.forward(state_tensor, action_tensor)
            prediction_error = self.loss_fn(predicted_next_state, next_state_tensor)
            
        return prediction_error.item()
    
    def update(
        self,
        state: np.ndarray,
        action: np.ndarray,
        next_state: np.ndarray
    ) -> float:
        """Update the curiosity model.
        
        Args:
            state: Current state
            action: Action taken (one-hot encoded)
            next_state: Actual next state
            
        Returns:
            Training loss
        """
        # Convert to tensors
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        action_tensor = torch.FloatTensor(action).unsqueeze(0).to(self.device)
        next_state_tensor = torch.FloatTensor(next_state).unsqueeze(0).to(self.device)
        
        # Forward pass
        predicted_next_state = self.forward(state_tensor, action_tensor)
        loss = self.loss_fn(predicted_next_state, next_state_tensor)
        
        # Backward pass
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        return loss.item()


class ICMCuriosityModel(nn.Module):
    """Intrinsic Curiosity Module (ICM) implementation.
    
    This is a more sophisticated curiosity model that uses inverse dynamics
    to learn state representations and forward dynamics for prediction.
    """
    
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        feature_dim: int = 32,
        hidden_size: int = 64,
        learning_rate: float = 1e-3,
        device: str = "cpu"
    ) -> None:
        """Initialize the ICM model.
        
        Args:
            state_dim: Dimension of state space
            action_dim: Dimension of action space
            feature_dim: Dimension of learned features
            hidden_size: Size of hidden layers
            learning_rate: Learning rate for optimizer
            device: Device to run on
        """
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.feature_dim = feature_dim
        self.device = device
        
        # Feature encoder
        self.feature_encoder = nn.Sequential(
            nn.Linear(state_dim, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, feature_dim)
        )
        
        # Inverse dynamics model (predicts action from state features)
        self.inverse_model = nn.Sequential(
            nn.Linear(feature_dim * 2, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, action_dim)
        )
        
        # Forward dynamics model (predicts next state features)
        self.forward_model = nn.Sequential(
            nn.Linear(feature_dim + action_dim, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, feature_dim)
        )
        
        self.optimizer = torch.optim.Adam(self.parameters(), lr=learning_rate)
        self.loss_fn = nn.MSELoss()
        
        # Move to device
        self.to(device)
        
    def encode_state(self, state: torch.Tensor) -> torch.Tensor:
        """Encode state into features.
        
        Args:
            state: State tensor (batch_size, state_dim)
            
        Returns:
            Feature tensor (batch_size, feature_dim)
        """
        return self.feature_encoder(state)
    
    def predict_action(
        self,
        state_features: torch.Tensor,
        next_state_features: torch.Tensor
    ) -> torch.Tensor:
        """Predict action from state features.
        
        Args:
            state_features: Current state features
            next_state_features: Next state features
            
        Returns:
            Predicted action logits
        """
        combined_features = torch.cat([state_features, next_state_features], dim=1)
        return self.inverse_model(combined_features)
    
    def predict_next_state_features(
        self,
        state_features: torch.Tensor,
        action: torch.Tensor
    ) -> torch.Tensor:
        """Predict next state features.
        
        Args:
            state_features: Current state features
            action: Action tensor
            
        Returns:
            Predicted next state features
        """
        combined_input = torch.cat([state_features, action], dim=1)
        return self.forward_model(combined_input)
    
    def compute_intrinsic_reward(
        self,
        state: np.ndarray,
        action: np.ndarray,
        next_state: np.ndarray
    ) -> float:
        """Compute intrinsic reward using forward model prediction error.
        
        Args:
            state: Current state
            action: Action taken (one-hot encoded)
            next_state: Actual next state
            
        Returns:
            Intrinsic reward (forward model prediction error)
        """
        # Convert to tensors
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        action_tensor = torch.FloatTensor(action).unsqueeze(0).to(self.device)
        next_state_tensor = torch.FloatTensor(next_state).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            # Encode states
            state_features = self.encode_state(state_tensor)
            next_state_features = self.encode_state(next_state_tensor)
            
            # Predict next state features
            predicted_next_features = self.predict_next_state_features(
                state_features, action_tensor
            )
            
            # Compute prediction error
            prediction_error = self.loss_fn(predicted_next_features, next_state_features)
            
        return prediction_error.item()
    
    def update(
        self,
        state: np.ndarray,
        action: np.ndarray,
        next_state: np.ndarray
    ) -> Tuple[float, float]:
        """Update the ICM model.
        
        Args:
            state: Current state
            action: Action taken (one-hot encoded)
            next_state: Actual next state
            
        Returns:
            Tuple of (forward_loss, inverse_loss)
        """
        # Convert to tensors
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        action_tensor = torch.FloatTensor(action).unsqueeze(0).to(self.device)
        next_state_tensor = torch.FloatTensor(next_state).unsqueeze(0).to(self.device)
        
        # Encode states
        state_features = self.encode_state(state_tensor)
        next_state_features = self.encode_state(next_state_tensor)
        
        # Forward model loss
        predicted_next_features = self.predict_next_state_features(
            state_features, action_tensor
        )
        forward_loss = self.loss_fn(predicted_next_features, next_state_features)
        
        # Inverse model loss
        predicted_action = self.predict_action(state_features, next_state_features)
        action_target = torch.FloatTensor(action).unsqueeze(0).to(self.device)
        inverse_loss = self.loss_fn(predicted_action, action_target)
        
        # Total loss
        total_loss = forward_loss + inverse_loss
        
        # Backward pass
        self.optimizer.zero_grad()
        total_loss.backward()
        self.optimizer.step()
        
        return forward_loss.item(), inverse_loss.item()
