"""Command-line interface for curiosity-driven exploration."""

import argparse
import sys
import os
from pathlib import Path
import logging

# Add src to path
sys.path.append(str(Path(__file__).parent.parent))

from train import CuriosityTrainer, load_config
from src.agents.agents import CuriosityQLearningAgent, CuriosityPPOAgent
from src.utils.utils import create_environment
from src.utils.visualization import CuriosityVisualizer

logger = logging.getLogger(__name__)


def train_command(args):
    """Train command."""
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
    
    trainer = CuriosityTrainer(config)
    trainer.train()


def evaluate_command(args):
    """Evaluate command."""
    config = load_config(args.config)
    
    # Create environment
    env = create_environment(config['env']['name'], **config['env'].get('kwargs', {}))
    
    # Load agent
    agent_type = config['agent']['type']
    if agent_type == "curiosity_q_learning":
        agent = CuriosityQLearningAgent(env=env, **config['agent'].get('q_learning', {}))
    elif agent_type == "ppo_curiosity":
        agent = CuriosityPPOAgent(env=env, **config['agent'].get('curiosity', {}))
    else:
        raise ValueError(f"Unknown agent type: {agent_type}")
    
    # Load model
    agent.load(args.model_path)
    
    # Evaluate
    eval_stats = agent.evaluate(num_episodes=args.episodes)
    
    print(f"Evaluation Results:")
    print(f"  Mean Reward: {eval_stats['mean_reward']:.2f} ± {eval_stats['std_reward']:.2f}")
    print(f"  Mean Length: {eval_stats['mean_length']:.2f} ± {eval_stats['std_length']:.2f}")


def visualize_command(args):
    """Visualize command."""
    config = load_config(args.config)
    
    # Create environment
    env = create_environment(config['env']['name'], **config['env'].get('kwargs', {}))
    
    # Load agent
    agent_type = config['agent']['type']
    if agent_type == "curiosity_q_learning":
        agent = CuriosityQLearningAgent(env=env, **config['agent'].get('q_learning', {}))
    elif agent_type == "ppo_curiosity":
        agent = CuriosityPPOAgent(env=env, **config['agent'].get('curiosity', {}))
    else:
        raise ValueError(f"Unknown agent type: {agent_type}")
    
    # Load model
    agent.load(args.model_path)
    
    # Create visualizer
    visualizer = CuriosityVisualizer(save_dir=args.output_dir)
    
    # Create plots
    if hasattr(agent, 'Q'):
        visualizer.plot_q_table_heatmap(
            agent.Q,
            env_name=config['env']['name'],
            save=True,
            show=args.show
        )
        
        visualizer.plot_policy_visualization(
            agent.Q,
            env_name=config['env']['name'],
            save=True,
            show=args.show
        )
    
    print(f"Visualizations saved to {args.output_dir}")


def demo_command(args):
    """Demo command - run a quick demonstration."""
    print("🚀 Curiosity-Driven Exploration Demo")
    print("=" * 50)
    
    # Create a simple demo configuration
    demo_config = {
        'env': {
            'name': 'FrozenLake-v1',
            'kwargs': {'is_slippery': False}
        },
        'agent': {
            'type': 'curiosity_q_learning',
            'q_learning': {
                'alpha': 0.1,
                'gamma': 0.99,
                'epsilon': 0.1,
                'epsilon_decay': 0.995,
                'epsilon_min': 0.01
            },
            'curiosity': {
                'learning_rate': 0.001,
                'hidden_size': 32,
                'intrinsic_reward_weight': 1.0
            }
        },
        'training': {
            'episodes': args.episodes,
            'eval_frequency': 50,
            'eval_episodes': 10
        },
        'visualization': {
            'plot_frequency': 25,
            'save_plots': True,
            'plot_dir': 'demo_plots',
            'plots': ['learning_curves', 'q_table_heatmap', 'policy_visualization']
        },
        'logging': {
            'tensorboard': {'enabled': False},
            'wandb': {'enabled': False}
        },
        'seed': 42
    }
    
    print(f"Environment: {demo_config['env']['name']}")
    print(f"Agent: {demo_config['agent']['type']}")
    print(f"Episodes: {demo_config['training']['episodes']}")
    print()
    
    # Run training
    trainer = CuriosityTrainer(demo_config)
    trainer.train()
    
    print("\n✅ Demo completed!")
    print(f"Check the 'demo_plots' directory for visualizations.")


def main():
    """Main CLI function."""
    parser = argparse.ArgumentParser(
        description='Curiosity-Driven Exploration CLI',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Train with default config
  python cli.py train
  
  # Train with custom parameters
  python cli.py train --episodes 1000 --env CartPole-v1 --agent curiosity_q_learning
  
  # Run a quick demo
  python cli.py demo --episodes 200
  
  # Evaluate a trained model
  python cli.py evaluate --model-path models/best_model.pth --episodes 100
  
  # Visualize a trained model
  python cli.py visualize --model-path models/best_model.pth --output-dir plots
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # Train command
    train_parser = subparsers.add_parser('train', help='Train an agent')
    train_parser.add_argument('--config', type=str, default='configs/config.yaml',
                              help='Path to configuration file')
    train_parser.add_argument('--episodes', type=int, default=None,
                              help='Number of training episodes')
    train_parser.add_argument('--env', type=str, default=None,
                              help='Environment name')
    train_parser.add_argument('--agent', type=str, default=None,
                              help='Agent type')
    train_parser.add_argument('--seed', type=int, default=None,
                              help='Random seed')
    
    # Evaluate command
    eval_parser = subparsers.add_parser('evaluate', help='Evaluate a trained agent')
    eval_parser.add_argument('--model-path', type=str, required=True,
                            help='Path to trained model')
    eval_parser.add_argument('--config', type=str, default='configs/config.yaml',
                            help='Path to configuration file')
    eval_parser.add_argument('--episodes', type=int, default=100,
                            help='Number of evaluation episodes')
    
    # Visualize command
    viz_parser = subparsers.add_parser('visualize', help='Visualize a trained agent')
    viz_parser.add_argument('--model-path', type=str, required=True,
                           help='Path to trained model')
    viz_parser.add_argument('--config', type=str, default='configs/config.yaml',
                           help='Path to configuration file')
    viz_parser.add_argument('--output-dir', type=str, default='plots',
                           help='Output directory for plots')
    viz_parser.add_argument('--show', action='store_true',
                           help='Show plots interactively')
    
    # Demo command
    demo_parser = subparsers.add_parser('demo', help='Run a quick demonstration')
    demo_parser.add_argument('--episodes', type=int, default=500,
                            help='Number of episodes for demo')
    
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        return
    
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Execute command
    try:
        if args.command == 'train':
            train_command(args)
        elif args.command == 'evaluate':
            evaluate_command(args)
        elif args.command == 'visualize':
            visualize_command(args)
        elif args.command == 'demo':
            demo_command(args)
        else:
            parser.print_help()
    except Exception as e:
        logger.error(f"Error executing command '{args.command}': {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
