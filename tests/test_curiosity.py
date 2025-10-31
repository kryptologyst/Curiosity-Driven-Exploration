"""Unit tests for curiosity-driven exploration."""

import pytest
import numpy as np
import torch
import gymnasium as gym
from unittest.mock import Mock, patch

from src.agents import CuriosityQLearningAgent, CuriosityPPOAgent
from src.agents.curiosity_models import CuriosityModel, ICMCuriosityModel
from src.utils.utils import (
    set_seed, one_hot_encode, get_space_size, 
    create_environment, RunningStats, EarlyStopping
)


class TestUtils:
    """Test utility functions."""
    
    def test_set_seed(self):
        """Test seed setting."""
        set_seed(42)
        assert np.random.get_state()[1][0] == 42
        assert torch.initial_seed() == 42
    
    def test_one_hot_encode(self):
        """Test one-hot encoding."""
        encoded = one_hot_encode(2, 5)
        expected = np.array([0, 0, 1, 0, 0])
        np.testing.assert_array_equal(encoded, expected)
    
    def test_get_space_size(self):
        """Test space size calculation."""
        discrete_space = gym.spaces.Discrete(4)
        assert get_space_size(discrete_space) == 4
        
        box_space = gym.spaces.Box(low=0, high=1, shape=(3,))
        assert get_space_size(box_space) == 3
    
    def test_create_environment(self):
        """Test environment creation."""
        env = create_environment("FrozenLake-v1", is_slippery=False)
        assert isinstance(env, gym.Env)
        assert env.spec.id == "FrozenLake-v1"
    
    def test_running_stats(self):
        """Test running statistics."""
        stats = RunningStats()
        
        # Add some values
        values = [1, 2, 3, 4, 5]
        for val in values:
            stats.update(val)
        
        assert stats.n == 5
        assert stats.mean == 3.0
        assert abs(stats.std - np.std(values, ddof=1)) < 1e-10
    
    def test_early_stopping(self):
        """Test early stopping."""
        early_stop = EarlyStopping(patience=2, min_delta=0.1)
        
        # Should not stop initially
        assert not early_stop(1.0)
        assert not early_stop(1.05)  # Small improvement
        
        # Should stop after patience exceeded
        assert not early_stop(1.0)  # No improvement
        assert early_stop(1.0)  # Still no improvement, should stop


class TestCuriosityModels:
    """Test curiosity model implementations."""
    
    def test_curiosity_model_init(self):
        """Test curiosity model initialization."""
        model = CuriosityModel(state_dim=4, action_dim=4, device="cpu")
        assert model.state_dim == 4
        assert model.action_dim == 4
    
    def test_curiosity_model_forward(self):
        """Test curiosity model forward pass."""
        model = CuriosityModel(state_dim=4, action_dim=4, device="cpu")
        
        state = torch.randn(1, 4)
        action = torch.randn(1, 4)
        
        output = model(state, action)
        assert output.shape == (1, 4)
    
    def test_curiosity_model_intrinsic_reward(self):
        """Test intrinsic reward computation."""
        model = CuriosityModel(state_dim=4, action_dim=4, device="cpu")
        
        state = np.array([1, 0, 0, 0])
        action = 0
        next_state = np.array([0, 1, 0, 0])
        
        reward = model.compute_intrinsic_reward(state, action, next_state)
        assert isinstance(reward, float)
        assert reward >= 0
    
    def test_icm_model_init(self):
        """Test ICM model initialization."""
        model = ICMCuriosityModel(state_dim=4, action_dim=4, device="cpu")
        assert model.state_dim == 4
        assert model.action_dim == 4
        assert model.feature_dim == 32  # default
    
    def test_icm_model_forward(self):
        """Test ICM model forward pass."""
        model = ICMCuriosityModel(state_dim=4, action_dim=4, device="cpu")
        
        state = torch.randn(1, 4)
        action = torch.randn(1, 4)
        
        features = model.encode_state(state)
        assert features.shape == (1, 32)
        
        next_features = model.predict_next_state_features(features, action)
        assert next_features.shape == (1, 32)


class TestAgents:
    """Test agent implementations."""
    
    def setup_method(self):
        """Setup test environment."""
        self.env = gym.make("FrozenLake-v1", is_slippery=False)
    
    def test_curiosity_q_learning_agent_init(self):
        """Test curiosity Q-learning agent initialization."""
        agent = CuriosityQLearningAgent(env=self.env)
        
        assert agent.state_dim == 16  # FrozenLake has 16 states
        assert agent.action_dim == 4  # FrozenLake has 4 actions
        assert agent.Q.shape == (16, 4)
        assert agent.epsilon == 0.1  # default
    
    def test_curiosity_q_learning_action_selection(self):
        """Test action selection."""
        agent = CuriosityQLearningAgent(env=self.env, epsilon=0.0)  # No exploration
        
        state = 0
        action = agent.select_action(state, training=True)
        assert 0 <= action < 4
    
    def test_curiosity_q_learning_update(self):
        """Test Q-learning update."""
        agent = CuriosityQLearningAgent(env=self.env)
        
        state = 0
        action = 0
        reward = 0.0
        next_state = 1
        done = False
        
        metrics = agent.update(state, action, reward, next_state, done)
        
        assert "intrinsic_reward" in metrics
        assert "total_reward" in metrics
        assert "curiosity_loss" in metrics
        assert "epsilon" in metrics
    
    def test_curiosity_q_learning_train_episode(self):
        """Test episode training."""
        agent = CuriosityQLearningAgent(env=self.env)
        
        stats = agent.train_episode()
        
        assert "episode_reward" in stats
        assert "episode_intrinsic_reward" in stats
        assert "episode_length" in stats
        assert "epsilon" in stats
    
    def test_curiosity_q_learning_evaluate(self):
        """Test agent evaluation."""
        agent = CuriosityQLearningAgent(env=self.env)
        
        eval_stats = agent.evaluate(num_episodes=5)
        
        assert "mean_reward" in eval_stats
        assert "std_reward" in eval_stats
        assert "mean_length" in eval_stats
        assert "std_length" in eval_stats
    
    @patch('src.agents.agents.PPO')
    @patch('src.agents.agents.make_vec_env')
    def test_curiosity_ppo_agent_init(self, mock_make_vec_env, mock_ppo):
        """Test curiosity PPO agent initialization."""
        mock_env = Mock()
        mock_make_vec_env.return_value = mock_env
        mock_ppo_instance = Mock()
        mock_ppo.return_value = mock_ppo_instance
        
        agent = CuriosityPPOAgent(env=self.env)
        
        assert agent.env == self.env
        assert agent.curiosity_weight == 1.0  # default


class TestIntegration:
    """Integration tests."""
    
    def test_full_training_cycle(self):
        """Test a complete training cycle."""
        env = gym.make("FrozenLake-v1", is_slippery=False)
        agent = CuriosityQLearningAgent(env=env, episodes=10)
        
        # Train for a few episodes
        for _ in range(5):
            stats = agent.train_episode()
            assert isinstance(stats["episode_reward"], (int, float))
            assert isinstance(stats["episode_intrinsic_reward"], (int, float))
            assert isinstance(stats["episode_length"], int)
        
        # Evaluate
        eval_stats = agent.evaluate(num_episodes=3)
        assert isinstance(eval_stats["mean_reward"], float)
        assert isinstance(eval_stats["std_reward"], float)
    
    def test_model_save_load(self):
        """Test model saving and loading."""
        env = gym.make("FrozenLake-v1", is_slippery=False)
        agent = CuriosityQLearningAgent(env=env)
        
        # Train a bit
        for _ in range(3):
            agent.train_episode()
        
        # Save model
        import tempfile
        import os
        
        with tempfile.TemporaryDirectory() as temp_dir:
            save_path = os.path.join(temp_dir, "test_model.pth")
            agent.save(save_path)
            assert os.path.exists(save_path)
            
            # Create new agent and load
            new_agent = CuriosityQLearningAgent(env=env)
            new_agent.load(save_path)
            
            # Check that Q-table was loaded
            np.testing.assert_array_equal(agent.Q, new_agent.Q)


if __name__ == "__main__":
    pytest.main([__file__])
