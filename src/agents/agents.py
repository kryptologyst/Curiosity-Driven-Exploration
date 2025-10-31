"""Curiosity-driven exploration agents."""

from typing import Tuple, Optional, Dict, Any, List
import numpy as np
import torch
import gymnasium as gym
from gymnasium import spaces
import logging
from abc import ABC, abstractmethod

from .curiosity_models import CuriosityModel, ICMCuriosityModel
from ..utils.utils import one_hot_encode, get_space_size

logger = logging.getLogger(__name__)


class BaseAgent(ABC):
    """Base class for all agents."""
    
    def __init__(self, env: gym.Env, **kwargs) -> None:
        """Initialize the agent.
        
        Args:
            env: Gymnasium environment
            **kwargs: Additional arguments
        """
        self.env = env
        self.state_dim = get_space_size(env.observation_space)
        self.action_dim = get_space_size(env.action_space)
        
    @abstractmethod
    def select_action(self, state: np.ndarray, training: bool = True) -> int:
        """Select an action given a state.
        
        Args:
            state: Current state
            training: Whether in training mode
            
        Returns:
            Selected action
        """
        pass
    
    @abstractmethod
    def update(self, state: np.ndarray, action: int, reward: float, 
               next_state: np.ndarray, done: bool) -> Dict[str, float]:
        """Update the agent with new experience.
        
        Args:
            state: Current state
            action: Action taken
            reward: Reward received
            next_state: Next state
            done: Whether episode is done
            
        Returns:
            Dictionary of metrics
        """
        pass
    
    @abstractmethod
    def save(self, path: str) -> None:
        """Save the agent.
        
        Args:
            path: Path to save to
        """
        pass
    
    @abstractmethod
    def load(self, path: str) -> None:
        """Load the agent.
        
        Args:
            path: Path to load from
        """
        pass


class CuriosityQLearningAgent(BaseAgent):
    """Q-Learning agent with curiosity-driven exploration."""
    
    def __init__(
        self,
        env: gym.Env,
        alpha: float = 0.1,
        gamma: float = 0.99,
        epsilon: float = 0.1,
        epsilon_decay: float = 0.995,
        epsilon_min: float = 0.01,
        curiosity_weight: float = 1.0,
        curiosity_model_type: str = "simple",
        device: str = "cpu",
        **kwargs
    ) -> None:
        """Initialize the curiosity Q-learning agent.
        
        Args:
            env: Gymnasium environment
            alpha: Learning rate
            gamma: Discount factor
            epsilon: Exploration rate
            epsilon_decay: Epsilon decay rate
            epsilon_min: Minimum epsilon
            curiosity_weight: Weight for intrinsic reward
            curiosity_model_type: Type of curiosity model ("simple" or "icm")
            device: Device to run on
            **kwargs: Additional arguments
        """
        super().__init__(env)
        
        # Q-learning parameters
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        self.curiosity_weight = curiosity_weight
        
        # Initialize Q-table
        self.Q = np.zeros((self.state_dim, self.action_dim))
        
        # Initialize curiosity model
        if curiosity_model_type == "simple":
            self.curiosity_model = CuriosityModel(
                state_dim=self.state_dim,
                action_dim=self.action_dim,
                device=device
            )
        elif curiosity_model_type == "icm":
            self.curiosity_model = ICMCuriosityModel(
                state_dim=self.state_dim,
                action_dim=self.action_dim,
                device=device
            )
        else:
            raise ValueError(f"Unknown curiosity model type: {curiosity_model_type}")
        
        self.curiosity_model_type = curiosity_model_type
        
        # Statistics
        self.episode_rewards = []
        self.episode_intrinsic_rewards = []
        self.episode_lengths = []
        
    def select_action(self, state: np.ndarray, training: bool = True) -> int:
        """Select action using epsilon-greedy policy.
        
        Args:
            state: Current state
            training: Whether in training mode
            
        Returns:
            Selected action
        """
        if training and np.random.random() < self.epsilon:
            return self.env.action_space.sample()
        else:
            return np.argmax(self.Q[state])
    
    def update(self, state: np.ndarray, action: int, reward: float,
               next_state: np.ndarray, done: bool) -> Dict[str, float]:
        """Update Q-values and curiosity model.
        
        Args:
            state: Current state
            action: Action taken
            reward: Extrinsic reward
            next_state: Next state
            done: Whether episode is done
            
        Returns:
            Dictionary of metrics
        """
        # Convert states to one-hot if needed
        if isinstance(self.env.observation_space, spaces.Discrete):
            state_onehot = one_hot_encode(state, self.state_dim)
            next_state_onehot = one_hot_encode(next_state, self.state_dim)
        else:
            state_onehot = state
            next_state_onehot = next_state
        
        # Convert action to one-hot if needed
        if isinstance(self.env.action_space, spaces.Discrete):
            action_onehot = one_hot_encode(action, self.action_dim)
        else:
            action_onehot = np.array(action).flatten()
        
        # Compute intrinsic reward
        intrinsic_reward = self.curiosity_model.compute_intrinsic_reward(
            state_onehot, action_onehot, next_state_onehot
        )
        
        # Update curiosity model
        if self.curiosity_model_type == "simple":
            curiosity_loss = self.curiosity_model.update(
                state_onehot, action_onehot, next_state_onehot
            )
        else:  # ICM
            forward_loss, inverse_loss = self.curiosity_model.update(
                state_onehot, action_onehot, next_state_onehot
            )
            curiosity_loss = forward_loss + inverse_loss
        
        # Total reward (extrinsic + intrinsic)
        total_reward = reward + self.curiosity_weight * intrinsic_reward
        
        # Q-learning update
        if not done:
            target = total_reward + self.gamma * np.max(self.Q[next_state])
        else:
            target = total_reward
        
        self.Q[state, action] += self.alpha * (target - self.Q[state, action])
        
        # Decay epsilon
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
        
        return {
            "intrinsic_reward": intrinsic_reward,
            "total_reward": total_reward,
            "curiosity_loss": curiosity_loss,
            "epsilon": self.epsilon
        }
    
    def train_episode(self) -> Dict[str, Any]:
        """Train for one episode.
        
        Returns:
            Episode statistics
        """
        state, _ = self.env.reset()
        done = False
        episode_reward = 0
        episode_intrinsic_reward = 0
        episode_length = 0
        
        while not done:
            action = self.select_action(state, training=True)
            next_state, reward, terminated, truncated, _ = self.env.step(action)
            done = terminated or truncated
            
            metrics = self.update(state, action, reward, next_state, done)
            
            episode_reward += reward
            episode_intrinsic_reward += metrics["intrinsic_reward"]
            episode_length += 1
            
            state = next_state
        
        # Store episode statistics
        self.episode_rewards.append(episode_reward)
        self.episode_intrinsic_rewards.append(episode_intrinsic_reward)
        self.episode_lengths.append(episode_length)
        
        return {
            "episode_reward": episode_reward,
            "episode_intrinsic_reward": episode_intrinsic_reward,
            "episode_length": episode_length,
            "epsilon": self.epsilon
        }
    
    def evaluate(self, num_episodes: int = 10) -> Dict[str, float]:
        """Evaluate the agent.
        
        Args:
            num_episodes: Number of episodes to evaluate
            
        Returns:
            Evaluation metrics
        """
        episode_rewards = []
        episode_lengths = []
        
        for _ in range(num_episodes):
            state, _ = self.env.reset()
            done = False
            episode_reward = 0
            episode_length = 0
            
            while not done:
                action = self.select_action(state, training=False)
                next_state, reward, terminated, truncated, _ = self.env.step(action)
                done = terminated or truncated
                
                episode_reward += reward
                episode_length += 1
                state = next_state
            
            episode_rewards.append(episode_reward)
            episode_lengths.append(episode_length)
        
        return {
            "mean_reward": np.mean(episode_rewards),
            "std_reward": np.std(episode_rewards),
            "mean_length": np.mean(episode_lengths),
            "std_length": np.std(episode_lengths)
        }
    
    def save(self, path: str) -> None:
        """Save the agent.
        
        Args:
            path: Path to save to
        """
        save_dict = {
            "Q": self.Q,
            "epsilon": self.epsilon,
            "curiosity_model_state_dict": self.curiosity_model.state_dict(),
            "curiosity_model_type": self.curiosity_model_type,
            "state_dim": self.state_dim,
            "action_dim": self.action_dim,
            "alpha": self.alpha,
            "gamma": self.gamma,
            "epsilon_decay": self.epsilon_decay,
            "epsilon_min": self.epsilon_min,
            "curiosity_weight": self.curiosity_weight
        }
        torch.save(save_dict, path)
        logger.info(f"Agent saved to {path}")
    
    def load(self, path: str) -> None:
        """Load the agent.
        
        Args:
            path: Path to load from
        """
        save_dict = torch.load(path, map_location="cpu")
        
        self.Q = save_dict["Q"]
        self.epsilon = save_dict["epsilon"]
        self.curiosity_model.load_state_dict(save_dict["curiosity_model_state_dict"])
        self.curiosity_model_type = save_dict["curiosity_model_type"]
        
        logger.info(f"Agent loaded from {path}")


class CuriosityPPOAgent(BaseAgent):
    """PPO agent with curiosity-driven exploration using stable-baselines3."""
    
    def __init__(
        self,
        env: gym.Env,
        curiosity_weight: float = 1.0,
        learning_rate: float = 3e-4,
        device: str = "cpu",
        **kwargs
    ) -> None:
        """Initialize the curiosity PPO agent.
        
        Args:
            env: Gymnasium environment
            curiosity_weight: Weight for intrinsic reward
            learning_rate: Learning rate
            device: Device to run on
            **kwargs: Additional arguments
        """
        super().__init__(env)
        
        try:
            from stable_baselines3 import PPO
            from stable_baselines3.common.env_util import make_vec_env
        except ImportError:
            raise ImportError("stable-baselines3 is required for PPO agent")
        
        self.curiosity_weight = curiosity_weight
        
        # Create vectorized environment
        self.vec_env = make_vec_env(lambda: env, n_envs=1)
        
        # Initialize PPO
        self.agent = PPO(
            "MlpPolicy",
            self.vec_env,
            learning_rate=learning_rate,
            device=device,
            verbose=1,
            **kwargs
        )
        
        # Initialize curiosity model
        self.curiosity_model = CuriosityModel(
            state_dim=self.state_dim,
            action_dim=self.action_dim,
            device=device
        )
        
        # Statistics
        self.episode_rewards = []
        self.episode_intrinsic_rewards = []
        
    def select_action(self, state: np.ndarray, training: bool = True) -> int:
        """Select action using PPO policy.
        
        Args:
            state: Current state
            training: Whether in training mode
            
        Returns:
            Selected action
        """
        action, _ = self.agent.predict(state, deterministic=not training)
        return int(action)
    
    def update(self, state: np.ndarray, action: int, reward: float,
               next_state: np.ndarray, done: bool) -> Dict[str, float]:
        """Update PPO and curiosity model.
        
        Args:
            state: Current state
            action: Action taken
            reward: Extrinsic reward
            next_state: Next state
            done: Whether episode is done
            
        Returns:
            Dictionary of metrics
        """
        # Convert states to one-hot if needed
        if isinstance(self.env.observation_space, spaces.Discrete):
            state_onehot = one_hot_encode(state, self.state_dim)
            next_state_onehot = one_hot_encode(next_state, self.state_dim)
        else:
            state_onehot = state
            next_state_onehot = next_state
        
        # Compute intrinsic reward
        intrinsic_reward = self.curiosity_model.compute_intrinsic_reward(
            state_onehot, action, next_state_onehot
        )
        
        # Update curiosity model
        curiosity_loss = self.curiosity_model.update(
            state_onehot, action, next_state_onehot
        )
        
        return {
            "intrinsic_reward": intrinsic_reward,
            "curiosity_loss": curiosity_loss
        }
    
    def train(self, total_timesteps: int) -> None:
        """Train the PPO agent.
        
        Args:
            total_timesteps: Total timesteps to train
        """
        self.agent.learn(total_timesteps=total_timesteps)
    
    def evaluate(self, num_episodes: int = 10) -> Dict[str, float]:
        """Evaluate the agent.
        
        Args:
            num_episodes: Number of episodes to evaluate
            
        Returns:
            Evaluation metrics
        """
        episode_rewards = []
        
        for _ in range(num_episodes):
            obs = self.vec_env.reset()
            done = False
            episode_reward = 0
            
            while not done:
                action, _ = self.agent.predict(obs, deterministic=True)
                obs, reward, done, info = self.vec_env.step(action)
                episode_reward += reward[0]
            
            episode_rewards.append(episode_reward)
        
        return {
            "mean_reward": np.mean(episode_rewards),
            "std_reward": np.std(episode_rewards)
        }
    
    def save(self, path: str) -> None:
        """Save the agent.
        
        Args:
            path: Path to save to
        """
        self.agent.save(path)
        torch.save(self.curiosity_model.state_dict(), f"{path}_curiosity.pth")
        logger.info(f"Agent saved to {path}")
    
    def load(self, path: str) -> None:
        """Load the agent.
        
        Args:
            path: Path to load from
        """
        self.agent = self.agent.load(path)
        self.curiosity_model.load_state_dict(torch.load(f"{path}_curiosity.pth"))
        logger.info(f"Agent loaded from {path}")
