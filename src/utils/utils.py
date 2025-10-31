"""Utility functions for curiosity-driven exploration."""

from typing import Tuple, Union, Optional, Dict, Any
import numpy as np
import torch
import torch.nn as nn
import gymnasium as gym
from gymnasium import spaces
import logging

logger = logging.getLogger(__name__)


def set_seed(seed: int) -> None:
    """Set random seeds for reproducibility.
    
    Args:
        seed: Random seed value
    """
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def one_hot_encode(value: int, size: int) -> np.ndarray:
    """Create one-hot encoding of a value.
    
    Args:
        value: Value to encode
        size: Size of the one-hot vector
        
    Returns:
        One-hot encoded vector
    """
    vec = np.zeros(size)
    vec[value] = 1
    return vec


def get_space_size(space: spaces.Space) -> int:
    """Get the size of a gymnasium space.
    
    Args:
        space: Gymnasium space
        
    Returns:
        Size of the space
    """
    if isinstance(space, spaces.Discrete):
        return space.n
    elif isinstance(space, spaces.Box):
        return space.shape[0] if len(space.shape) == 1 else np.prod(space.shape)
    else:
        raise ValueError(f"Unsupported space type: {type(space)}")


def create_environment(env_name: str, **kwargs) -> gym.Env:
    """Create and return a gymnasium environment.
    
    Args:
        env_name: Name of the environment
        **kwargs: Additional environment arguments
        
    Returns:
        Gymnasium environment
    """
    try:
        env = gym.make(env_name, **kwargs)
        logger.info(f"Created environment: {env_name}")
        return env
    except Exception as e:
        logger.error(f"Failed to create environment {env_name}: {e}")
        raise


class RunningStats:
    """Running statistics calculator."""
    
    def __init__(self) -> None:
        self.n = 0
        self.mean = 0.0
        self.var = 0.0
        
    def update(self, x: float) -> None:
        """Update statistics with new value.
        
        Args:
            x: New value
        """
        self.n += 1
        delta = x - self.mean
        self.mean += delta / self.n
        delta2 = x - self.mean
        self.var += delta * delta2
        
    @property
    def std(self) -> float:
        """Get standard deviation."""
        return np.sqrt(self.var / self.n) if self.n > 1 else 0.0


def normalize_rewards(rewards: np.ndarray, running_stats: Optional[RunningStats] = None) -> np.ndarray:
    """Normalize rewards using running statistics.
    
    Args:
        rewards: Array of rewards
        running_stats: Optional running statistics object
        
    Returns:
        Normalized rewards
    """
    if running_stats is None:
        running_stats = RunningStats()
        for r in rewards:
            running_stats.update(r)
    
    if running_stats.std > 0:
        return (rewards - running_stats.mean) / running_stats.std
    else:
        return rewards - running_stats.mean


class EarlyStopping:
    """Early stopping utility for training."""
    
    def __init__(self, patience: int = 10, min_delta: float = 0.0) -> None:
        """Initialize early stopping.
        
        Args:
            patience: Number of epochs to wait before stopping
            min_delta: Minimum change to qualify as improvement
        """
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        
    def __call__(self, score: float) -> bool:
        """Check if training should stop early.
        
        Args:
            score: Current score
            
        Returns:
            True if training should stop
        """
        if self.best_score is None:
            self.best_score = score
        elif score < self.best_score + self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.counter = 0
            
        return self.early_stop
