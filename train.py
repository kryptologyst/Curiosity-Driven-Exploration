"""Main training script for curiosity-driven exploration."""

import argparse
import logging
import os
import sys
from typing import Dict, Any, Optional
import yaml
import numpy as np
import torch
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent))

from src.agents.agents import CuriosityQLearningAgent, CuriosityPPOAgent
from src.utils.utils import set_seed, create_environment, EarlyStopping
from src.utils.visualization import CuriosityVisualizer

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class CuriosityTrainer:
    """Main trainer class for curiosity-driven exploration."""
    
    def __init__(self, config: Dict[str, Any]) -> None:
        """Initialize the trainer.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        
        # Set random seed
        set_seed(config.get('seed', 42))
        
        # Create environment
        env_config = config['env']
        self.env = create_environment(
            env_config['name'], 
            **env_config.get('kwargs', {})
        )
        
        # Initialize agent
        agent_config = config['agent']
        agent_type = agent_config['type']
        
        if agent_type == "curiosity_q_learning":
            self.agent = CuriosityQLearningAgent(
                env=self.env,
                **agent_config.get('q_learning', {}),
                **agent_config.get('curiosity', {}),
                **agent_config.get('kwargs', {})
            )
        elif agent_type == "ppo_curiosity":
            self.agent = CuriosityPPOAgent(
                env=self.env,
                **agent_config.get('curiosity', {}),
                **agent_config.get('kwargs', {})
            )
        else:
            raise ValueError(f"Unknown agent type: {agent_type}")
        
        # Initialize visualizer
        viz_config = config.get('visualization', {})
        self.visualizer = CuriosityVisualizer(
            save_dir=viz_config.get('plot_dir', 'plots')
        )
        
        # Training parameters
        self.training_config = config['training']
        self.episodes = self.training_config['episodes']
        self.max_steps_per_episode = self.training_config.get('max_steps_per_episode', 100)
        
        # Early stopping
        early_stopping_config = self.training_config.get('early_stopping', {})
        if early_stopping_config.get('enabled', False):
            self.early_stopping = EarlyStopping(
                patience=early_stopping_config.get('patience', 100),
                min_delta=early_stopping_config.get('min_delta', 0.01)
            )
        else:
            self.early_stopping = None
        
        # Logging setup
        self.setup_logging()
        
        # Statistics
        self.training_stats = {
            'episode_rewards': [],
            'episode_intrinsic_rewards': [],
            'episode_lengths': [],
            'eval_rewards': [],
            'eval_lengths': []
        }
        
    def setup_logging(self) -> None:
        """Setup logging and monitoring."""
        log_config = self.config.get('logging', {})
        
        # TensorBoard
        if log_config.get('tensorboard', {}).get('enabled', False):
            try:
                from torch.utils.tensorboard import SummaryWriter
                log_dir = log_config['tensorboard']['log_dir']
                os.makedirs(log_dir, exist_ok=True)
                self.tb_writer = SummaryWriter(log_dir)
                logger.info(f"TensorBoard logging enabled: {log_dir}")
            except ImportError:
                logger.warning("TensorBoard not available")
                self.tb_writer = None
        else:
            self.tb_writer = None
        
        # Weights & Biases
        if log_config.get('wandb', {}).get('enabled', False):
            try:
                import wandb
                wandb_config = log_config['wandb']
                wandb.init(
                    project=wandb_config.get('project', 'curiosity-driven-exploration'),
                    entity=wandb_config.get('entity'),
                    config=self.config
                )
                self.wandb_enabled = True
                logger.info("Weights & Biases logging enabled")
            except ImportError:
                logger.warning("Weights & Biases not available")
                self.wandb_enabled = False
        else:
            self.wandb_enabled = False
    
    def train(self) -> None:
        """Main training loop."""
        logger.info(f"Starting training for {self.episodes} episodes")
        
        best_reward = float('-inf')
        
        for episode in range(self.episodes):
            # Train one episode
            if hasattr(self.agent, 'train_episode'):
                episode_stats = self.agent.train_episode()
            else:
                # For PPO and other agents that don't have train_episode
                episode_stats = self._train_episode_manual()
            
            # Store statistics
            self.training_stats['episode_rewards'].append(episode_stats['episode_reward'])
            self.training_stats['episode_intrinsic_rewards'].append(
                episode_stats.get('episode_intrinsic_reward', 0)
            )
            self.training_stats['episode_lengths'].append(episode_stats['episode_length'])
            
            # Logging
            if episode % 10 == 0:
                logger.info(
                    f"Episode {episode}: Reward={episode_stats['episode_reward']:.2f}, "
                    f"Intrinsic={episode_stats.get('episode_intrinsic_reward', 0):.4f}, "
                    f"Length={episode_stats['episode_length']}"
                )
            
            # TensorBoard logging
            if self.tb_writer:
                self.tb_writer.add_scalar('Reward/Episode', episode_stats['episode_reward'], episode)
                self.tb_writer.add_scalar('Intrinsic/Episode', 
                                         episode_stats.get('episode_intrinsic_reward', 0), episode)
                self.tb_writer.add_scalar('Length/Episode', episode_stats['episode_length'], episode)
                if 'epsilon' in episode_stats:
                    self.tb_writer.add_scalar('Epsilon', episode_stats['epsilon'], episode)
            
            # Weights & Biases logging
            if self.wandb_enabled:
                wandb.log({
                    'episode': episode,
                    'reward': episode_stats['episode_reward'],
                    'intrinsic_reward': episode_stats.get('episode_intrinsic_reward', 0),
                    'episode_length': episode_stats['episode_length']
                })
            
            # Evaluation
            eval_frequency = self.training_config.get('eval_frequency', 50)
            if episode % eval_frequency == 0 and episode > 0:
                eval_stats = self.agent.evaluate(
                    num_episodes=self.training_config.get('eval_episodes', 10)
                )
                self.training_stats['eval_rewards'].append(eval_stats['mean_reward'])
                self.training_stats['eval_lengths'].append(eval_stats['mean_length'])
                
                logger.info(f"Evaluation at episode {episode}: "
                           f"Mean Reward={eval_stats['mean_reward']:.2f} ± {eval_stats['std_reward']:.2f}")
                
                # TensorBoard evaluation logging
                if self.tb_writer:
                    self.tb_writer.add_scalar('Eval/MeanReward', eval_stats['mean_reward'], episode)
                    self.tb_writer.add_scalar('Eval/MeanLength', eval_stats['mean_length'], episode)
                
                # Weights & Biases evaluation logging
                if self.wandb_enabled:
                    wandb.log({
                        'eval_mean_reward': eval_stats['mean_reward'],
                        'eval_std_reward': eval_stats['std_reward'],
                        'eval_mean_length': eval_stats['mean_length']
                    })
                
                # Early stopping check
                if self.early_stopping and self.early_stopping(eval_stats['mean_reward']):
                    logger.info(f"Early stopping triggered at episode {episode}")
                    break
                
                # Save best model
                if eval_stats['mean_reward'] > best_reward:
                    best_reward = eval_stats['mean_reward']
                    self.save_model(f"best_model_episode_{episode}.pth")
            
            # Visualization
            viz_config = self.config.get('visualization', {})
            plot_frequency = viz_config.get('plot_frequency', 50)
            if episode % plot_frequency == 0 and episode > 0:
                self.create_plots()
        
        logger.info("Training completed!")
        
        # Final evaluation and plots
        final_eval = self.agent.evaluate(num_episodes=100)
        logger.info(f"Final evaluation: Mean Reward={final_eval['mean_reward']:.2f} ± {final_eval['std_reward']:.2f}")
        
        self.create_plots()
        self.save_model("final_model.pth")
    
    def _train_episode_manual(self) -> Dict[str, Any]:
        """Manual episode training for agents without train_episode method."""
        state, _ = self.env.reset()
        done = False
        episode_reward = 0
        episode_intrinsic_reward = 0
        episode_length = 0
        
        while not done and episode_length < self.max_steps_per_episode:
            action = self.agent.select_action(state, training=True)
            next_state, reward, terminated, truncated, _ = self.env.step(action)
            done = terminated or truncated
            
            metrics = self.agent.update(state, action, reward, next_state, done)
            
            episode_reward += reward
            episode_intrinsic_reward += metrics.get('intrinsic_reward', 0)
            episode_length += 1
            
            state = next_state
        
        return {
            'episode_reward': episode_reward,
            'episode_intrinsic_reward': episode_intrinsic_reward,
            'episode_length': episode_length
        }
    
    def create_plots(self) -> None:
        """Create and save visualization plots."""
        viz_config = self.config.get('visualization', {})
        plots_to_create = viz_config.get('plots', ['learning_curves'])
        
        if 'learning_curves' in plots_to_create:
            self.visualizer.plot_learning_curves(
                self.training_stats['episode_rewards'],
                self.training_stats['episode_intrinsic_rewards'],
                self.training_stats['episode_lengths'],
                save=viz_config.get('save_plots', True),
                show=False
            )
        
        if 'q_table_heatmap' in plots_to_create and hasattr(self.agent, 'Q'):
            self.visualizer.plot_q_table_heatmap(
                self.agent.Q,
                env_name=self.config['env']['name'],
                save=viz_config.get('save_plots', True),
                show=False
            )
        
        if 'policy_visualization' in plots_to_create and hasattr(self.agent, 'Q'):
            self.visualizer.plot_policy_visualization(
                self.agent.Q,
                env_name=self.config['env']['name'],
                save=viz_config.get('save_plots', True),
                show=False
            )
        
        # Create interactive dashboard
        if 'interactive_dashboard' in plots_to_create:
            Q = getattr(self.agent, 'Q', None)
            self.visualizer.create_interactive_dashboard(
                self.training_stats['episode_rewards'],
                self.training_stats['episode_intrinsic_rewards'],
                self.training_stats['episode_lengths'],
                Q=Q,
                save=viz_config.get('save_plots', True)
            )
    
    def save_model(self, filename: str) -> None:
        """Save the trained model.
        
        Args:
            filename: Name of the file to save
        """
        model_config = self.config.get('model', {})
        save_dir = model_config.get('save_dir', 'models')
        os.makedirs(save_dir, exist_ok=True)
        
        save_path = os.path.join(save_dir, filename)
        self.agent.save(save_path)
        logger.info(f"Model saved to {save_path}")


def load_config(config_path: str) -> Dict[str, Any]:
    """Load configuration from YAML file.
    
    Args:
        config_path: Path to configuration file
        
    Returns:
        Configuration dictionary
    """
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description='Curiosity-Driven Exploration Training')
    parser.add_argument('--config', type=str, default='configs/config.yaml',
                       help='Path to configuration file')
    parser.add_argument('--episodes', type=int, default=None,
                       help='Number of training episodes (overrides config)')
    parser.add_argument('--env', type=str, default=None,
                       help='Environment name (overrides config)')
    parser.add_argument('--agent', type=str, default=None,
                       help='Agent type (overrides config)')
    parser.add_argument('--seed', type=int, default=None,
                       help='Random seed (overrides config)')
    
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    # Override config with command line arguments
    if args.episodes is not None:
        config['training']['episodes'] = args.episodes
    if args.env is not None:
        config['env']['name'] = args.env
    if args.agent is not None:
        config['agent']['type'] = args.agent
    if args.seed is not None:
        config['seed'] = args.seed
    
    # Create trainer and start training
    trainer = CuriosityTrainer(config)
    trainer.train()


if __name__ == "__main__":
    main()
