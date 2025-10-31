"""Visualization utilities for curiosity-driven exploration."""

from typing import List, Dict, Any, Optional, Tuple
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import logging
import os

logger = logging.getLogger(__name__)


class CuriosityVisualizer:
    """Visualization class for curiosity-driven exploration results."""
    
    def __init__(self, save_dir: str = "plots", style: str = "seaborn-v0_8") -> None:
        """Initialize the visualizer.
        
        Args:
            save_dir: Directory to save plots
            style: Matplotlib style
        """
        self.save_dir = save_dir
        self.style = style
        
        # Create save directory
        os.makedirs(save_dir, exist_ok=True)
        
        # Set style
        plt.style.use(style)
        sns.set_palette("husl")
        
    def plot_learning_curves(
        self,
        episode_rewards: List[float],
        episode_intrinsic_rewards: List[float],
        episode_lengths: List[int],
        window_size: int = 50,
        save: bool = True,
        show: bool = True
    ) -> None:
        """Plot learning curves for rewards and episode lengths.
        
        Args:
            episode_rewards: List of episode rewards
            episode_intrinsic_rewards: List of intrinsic rewards
            episode_lengths: List of episode lengths
            window_size: Window size for moving average
            save: Whether to save the plot
            show: Whether to show the plot
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        episodes = range(len(episode_rewards))
        
        # Plot extrinsic rewards
        axes[0, 0].plot(episodes, episode_rewards, alpha=0.3, color='blue')
        if len(episode_rewards) >= window_size:
            moving_avg = np.convolve(episode_rewards, np.ones(window_size)/window_size, mode='valid')
            axes[0, 0].plot(range(window_size-1, len(episode_rewards)), moving_avg, 
                           color='red', linewidth=2, label=f'Moving Average ({window_size})')
        axes[0, 0].set_title('Extrinsic Rewards')
        axes[0, 0].set_xlabel('Episode')
        axes[0, 0].set_ylabel('Reward')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Plot intrinsic rewards
        axes[0, 1].plot(episodes, episode_intrinsic_rewards, alpha=0.3, color='green')
        if len(episode_intrinsic_rewards) >= window_size:
            moving_avg = np.convolve(episode_intrinsic_rewards, np.ones(window_size)/window_size, mode='valid')
            axes[0, 1].plot(range(window_size-1, len(episode_intrinsic_rewards)), moving_avg, 
                           color='red', linewidth=2, label=f'Moving Average ({window_size})')
        axes[0, 1].set_title('Intrinsic Rewards (Curiosity)')
        axes[0, 1].set_xlabel('Episode')
        axes[1, 1].set_ylabel('Intrinsic Reward')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # Plot episode lengths
        axes[1, 0].plot(episodes, episode_lengths, alpha=0.3, color='purple')
        if len(episode_lengths) >= window_size:
            moving_avg = np.convolve(episode_lengths, np.ones(window_size)/window_size, mode='valid')
            axes[1, 0].plot(range(window_size-1, len(episode_lengths)), moving_avg, 
                           color='red', linewidth=2, label=f'Moving Average ({window_size})')
        axes[1, 0].set_title('Episode Lengths')
        axes[1, 0].set_xlabel('Episode')
        axes[1, 0].set_ylabel('Steps')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # Plot total rewards (extrinsic + intrinsic)
        total_rewards = [e + i for e, i in zip(episode_rewards, episode_intrinsic_rewards)]
        axes[1, 1].plot(episodes, total_rewards, alpha=0.3, color='orange')
        if len(total_rewards) >= window_size:
            moving_avg = np.convolve(total_rewards, np.ones(window_size)/window_size, mode='valid')
            axes[1, 1].plot(range(window_size-1, len(total_rewards)), moving_avg, 
                           color='red', linewidth=2, label=f'Moving Average ({window_size})')
        axes[1, 1].set_title('Total Rewards (Extrinsic + Intrinsic)')
        axes[1, 1].set_xlabel('Episode')
        axes[1, 1].set_ylabel('Total Reward')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save:
            plt.savefig(os.path.join(self.save_dir, 'learning_curves.png'), 
                       dpi=300, bbox_inches='tight')
            logger.info(f"Learning curves saved to {self.save_dir}/learning_curves.png")
        
        if show:
            plt.show()
        else:
            plt.close()
    
    def plot_q_table_heatmap(
        self,
        Q: np.ndarray,
        env_name: str = "Environment",
        save: bool = True,
        show: bool = True
    ) -> None:
        """Plot Q-table as a heatmap.
        
        Args:
            Q: Q-table (states x actions)
            env_name: Name of the environment
            save: Whether to save the plot
            show: Whether to show the plot
        """
        fig, ax = plt.subplots(figsize=(10, 8))
        
        # Create heatmap
        sns.heatmap(Q, annot=True, fmt='.2f', cmap='viridis', ax=ax)
        
        ax.set_title(f'Q-Table Heatmap - {env_name}')
        ax.set_xlabel('Actions')
        ax.set_ylabel('States')
        
        plt.tight_layout()
        
        if save:
            plt.savefig(os.path.join(self.save_dir, 'q_table_heatmap.png'), 
                       dpi=300, bbox_inches='tight')
            logger.info(f"Q-table heatmap saved to {self.save_dir}/q_table_heatmap.png")
        
        if show:
            plt.show()
        else:
            plt.close()
    
    def plot_policy_visualization(
        self,
        Q: np.ndarray,
        env_name: str = "Environment",
        save: bool = True,
        show: bool = True
    ) -> None:
        """Visualize the learned policy.
        
        Args:
            Q: Q-table (states x actions)
            env_name: Name of the environment
            save: Whether to save the plot
            show: Whether to show the plot
        """
        fig, ax = plt.subplots(figsize=(10, 8))
        
        # Get best actions for each state
        best_actions = np.argmax(Q, axis=1)
        
        # Create policy visualization
        policy_matrix = np.zeros_like(Q)
        for state in range(Q.shape[0]):
            policy_matrix[state, best_actions[state]] = 1
        
        sns.heatmap(policy_matrix, annot=True, fmt='.0f', cmap='Set3', ax=ax)
        
        ax.set_title(f'Learned Policy - {env_name}')
        ax.set_xlabel('Actions')
        ax.set_ylabel('States')
        
        plt.tight_layout()
        
        if save:
            plt.savefig(os.path.join(self.save_dir, 'policy_visualization.png'), 
                       dpi=300, bbox_inches='tight')
            logger.info(f"Policy visualization saved to {self.save_dir}/policy_visualization.png")
        
        if show:
            plt.show()
        else:
            plt.close()
    
    def plot_exploration_heatmap(
        self,
        state_visits: np.ndarray,
        env_name: str = "Environment",
        save: bool = True,
        show: bool = True
    ) -> None:
        """Plot state visitation heatmap.
        
        Args:
            state_visits: Array of state visit counts
            env_name: Name of the environment
            save: Whether to save the plot
            show: Whether to show the plot
        """
        fig, ax = plt.subplots(figsize=(10, 8))
        
        # Reshape if needed for 2D visualization
        if len(state_visits.shape) == 1:
            # Try to reshape into a square if possible
            n_states = len(state_visits)
            side_length = int(np.sqrt(n_states))
            if side_length * side_length == n_states:
                state_visits_2d = state_visits.reshape(side_length, side_length)
            else:
                # Create a 1D visualization
                ax.bar(range(n_states), state_visits)
                ax.set_title(f'State Visitation Counts - {env_name}')
                ax.set_xlabel('State')
                ax.set_ylabel('Visit Count')
                plt.tight_layout()
                
                if save:
                    plt.savefig(os.path.join(self.save_dir, 'exploration_heatmap.png'), 
                               dpi=300, bbox_inches='tight')
                    logger.info(f"Exploration heatmap saved to {self.save_dir}/exploration_heatmap.png")
                
                if show:
                    plt.show()
                else:
                    plt.close()
                return
        
        # Create heatmap
        sns.heatmap(state_visits_2d, annot=True, fmt='d', cmap='YlOrRd', ax=ax)
        
        ax.set_title(f'State Visitation Heatmap - {env_name}')
        ax.set_xlabel('X Position')
        ax.set_ylabel('Y Position')
        
        plt.tight_layout()
        
        if save:
            plt.savefig(os.path.join(self.save_dir, 'exploration_heatmap.png'), 
                       dpi=300, bbox_inches='tight')
            logger.info(f"Exploration heatmap saved to {self.save_dir}/exploration_heatmap.png")
        
        if show:
            plt.show()
        else:
            plt.close()
    
    def create_interactive_dashboard(
        self,
        episode_rewards: List[float],
        episode_intrinsic_rewards: List[float],
        episode_lengths: List[int],
        Q: Optional[np.ndarray] = None,
        save: bool = True
    ) -> None:
        """Create an interactive dashboard using Plotly.
        
        Args:
            episode_rewards: List of episode rewards
            episode_intrinsic_rewards: List of intrinsic rewards
            episode_lengths: List of episode lengths
            Q: Optional Q-table
            save: Whether to save the dashboard
        """
        # Create subplots
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Extrinsic Rewards', 'Intrinsic Rewards', 
                          'Episode Lengths', 'Q-Table Heatmap'),
            specs=[[{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"type": "heatmap"}]]
        )
        
        episodes = list(range(len(episode_rewards)))
        
        # Extrinsic rewards
        fig.add_trace(
            go.Scatter(x=episodes, y=episode_rewards, mode='lines', 
                      name='Extrinsic Rewards', line=dict(color='blue', width=1)),
            row=1, col=1
        )
        
        # Intrinsic rewards
        fig.add_trace(
            go.Scatter(x=episodes, y=episode_intrinsic_rewards, mode='lines',
                      name='Intrinsic Rewards', line=dict(color='green', width=1)),
            row=1, col=2
        )
        
        # Episode lengths
        fig.add_trace(
            go.Scatter(x=episodes, y=episode_lengths, mode='lines',
                      name='Episode Lengths', line=dict(color='purple', width=1)),
            row=2, col=1
        )
        
        # Q-table heatmap
        if Q is not None:
            fig.add_trace(
                go.Heatmap(z=Q, colorscale='Viridis', showscale=True),
                row=2, col=2
            )
        
        # Update layout
        fig.update_layout(
            title_text="Curiosity-Driven Exploration Dashboard",
            showlegend=False,
            height=800,
            width=1200
        )
        
        if save:
            fig.write_html(os.path.join(self.save_dir, 'interactive_dashboard.html'))
            logger.info(f"Interactive dashboard saved to {self.save_dir}/interactive_dashboard.html")
    
    def plot_curiosity_comparison(
        self,
        results: Dict[str, Dict[str, List[float]]],
        save: bool = True,
        show: bool = True
    ) -> None:
        """Compare different curiosity methods.
        
        Args:
            results: Dictionary with method names as keys and metrics as values
            save: Whether to save the plot
            show: Whether to show the plot
        """
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        
        for method_name, metrics in results.items():
            episodes = range(len(metrics['rewards']))
            
            # Plot rewards
            axes[0].plot(episodes, metrics['rewards'], 
                        label=f'{method_name} - Rewards', alpha=0.7)
            axes[0].plot(episodes, metrics['intrinsic_rewards'], 
                        label=f'{method_name} - Intrinsic', alpha=0.7, linestyle='--')
        
        axes[0].set_title('Reward Comparison')
        axes[0].set_xlabel('Episode')
        axes[0].set_ylabel('Reward')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Plot episode lengths
        for method_name, metrics in results.items():
            episodes = range(len(metrics['lengths']))
            axes[1].plot(episodes, metrics['lengths'], 
                        label=f'{method_name}', alpha=0.7)
        
        axes[1].set_title('Episode Length Comparison')
        axes[1].set_xlabel('Episode')
        axes[1].set_ylabel('Episode Length')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save:
            plt.savefig(os.path.join(self.save_dir, 'curiosity_comparison.png'), 
                       dpi=300, bbox_inches='tight')
            logger.info(f"Curiosity comparison saved to {self.save_dir}/curiosity_comparison.png")
        
        if show:
            plt.show()
        else:
            plt.close()
