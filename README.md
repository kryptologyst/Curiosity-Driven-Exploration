# Curiosity-Driven Exploration

A comprehensive implementation of curiosity-driven exploration in reinforcement learning. This project implements various curiosity mechanisms including forward dynamics models and Intrinsic Curiosity Module (ICM) to enable agents to explore environments without external rewards.

## Features

- **Multiple Curiosity Models**: Simple forward dynamics and ICM implementations
- **Modern RL Algorithms**: Q-Learning with curiosity, PPO integration
- **Comprehensive Visualization**: Learning curves, Q-table heatmaps, policy visualization
- **Flexible Configuration**: YAML-based configuration system
- **Multiple Environments**: Support for FrozenLake, CartPole, MountainCar, and more
- **Logging & Monitoring**: TensorBoard and Weights & Biases integration
- **CLI Interface**: Easy-to-use command-line tools
- **Interactive Dashboards**: Plotly-based interactive visualizations

## Installation

1. Clone the repository:
```bash
git clone https://github.com/kryptologyst/Curiosity-Driven-Exploration.git
cd Curiosity-Driven-Exploration
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Verify installation:
```bash
python cli.py demo --episodes 10
```

## Quick Start

### Command Line Interface

Run a quick demonstration:
```bash
python cli.py demo --episodes 500
```

Train with default configuration:
```bash
python cli.py train
```

Train with custom parameters:
```bash
python cli.py train --episodes 1000 --env CartPole-v1 --agent curiosity_q_learning
```

Evaluate a trained model:
```bash
python cli.py evaluate --model-path models/best_model.pth --episodes 100
```

Visualize results:
```bash
python cli.py visualize --model-path models/best_model.pth --output-dir plots
```

### Python API

```python
from src.agents import CuriosityQLearningAgent
from src.utils import create_environment, set_seed

# Set random seed for reproducibility
set_seed(42)

# Create environment
env = create_environment("FrozenLake-v1", is_slippery=False)

# Create agent
agent = CuriosityQLearningAgent(
    env=env,
    alpha=0.1,
    gamma=0.99,
    epsilon=0.1,
    curiosity_weight=1.0
)

# Train
for episode in range(500):
    stats = agent.train_episode()
    if episode % 50 == 0:
        print(f"Episode {episode}: Reward={stats['episode_reward']:.2f}")

# Evaluate
eval_stats = agent.evaluate(num_episodes=100)
print(f"Mean reward: {eval_stats['mean_reward']:.2f}")
```

## Project Structure

```
curiosity-driven-exploration/
├── src/                          # Source code
│   ├── agents/                   # Agent implementations
│   │   ├── __init__.py
│   │   ├── agents.py            # Main agent classes
│   │   └── curiosity_models.py  # Curiosity model implementations
│   └── utils/                    # Utility functions
│       ├── __init__.py
│       ├── utils.py             # Core utilities
│       └── visualization.py     # Visualization tools
├── configs/                      # Configuration files
│   └── config.yaml              # Default configuration
├── notebooks/                    # Jupyter notebooks
├── tests/                        # Unit tests
├── logs/                         # Training logs
├── models/                       # Saved models
├── plots/                        # Generated plots
├── train.py                      # Main training script
├── cli.py                        # Command-line interface
├── requirements.txt              # Dependencies
├── .gitignore                    # Git ignore file
└── README.md                     # This file
```

## 🔧 Configuration

The project uses YAML configuration files. Key configuration options:

```yaml
# Environment settings
env:
  name: "FrozenLake-v1"
  kwargs:
    is_slippery: false

# Agent settings
agent:
  type: "curiosity_q_learning"  # or "ppo_curiosity"
  q_learning:
    alpha: 0.1
    gamma: 0.99
    epsilon: 0.1
  curiosity:
    learning_rate: 0.001
    hidden_size: 32
    intrinsic_reward_weight: 1.0

# Training settings
training:
  episodes: 1000
  eval_frequency: 50
  eval_episodes: 10

# Visualization
visualization:
  plot_frequency: 50
  save_plots: true
  plots:
    - "learning_curves"
    - "q_table_heatmap"
    - "policy_visualization"
```

## Curiosity Models

### Simple Forward Dynamics Model
Predicts the next state given current state and action. The prediction error serves as intrinsic reward.

### Intrinsic Curiosity Module (ICM)
More sophisticated model with:
- Feature encoder for state representations
- Inverse dynamics model (predicts action from state features)
- Forward dynamics model (predicts next state features)

## Supported Environments

- **FrozenLake-v1**: Grid world navigation task
- **CartPole-v1**: Balance pole on cart
- **MountainCar-v0**: Drive car up mountain
- **Acrobot-v1**: Swing up acrobot
- Custom environments via gymnasium

## Visualization

The project provides comprehensive visualization tools:

- **Learning Curves**: Episode rewards, intrinsic rewards, episode lengths
- **Q-Table Heatmaps**: Visual representation of learned Q-values
- **Policy Visualization**: Best actions for each state
- **Exploration Heatmaps**: State visitation patterns
- **Interactive Dashboards**: Plotly-based interactive plots

## Experiments

### Running Experiments

1. **Basic Q-Learning with Curiosity**:
```bash
python cli.py train --agent curiosity_q_learning --episodes 1000
```

2. **PPO with Curiosity**:
```bash
python cli.py train --agent ppo_curiosity --episodes 2000
```

3. **Compare Different Environments**:
```bash
python cli.py train --env CartPole-v1 --episodes 1000
python cli.py train --env MountainCar-v0 --episodes 1000
```

### Monitoring Training

Enable TensorBoard logging:
```yaml
logging:
  tensorboard:
    enabled: true
    log_dir: "logs/tensorboard"
```

Enable Weights & Biases:
```yaml
logging:
  wandb:
    enabled: true
    project: "curiosity-driven-exploration"
```

## Testing

Run unit tests:
```bash
pytest tests/
```

Run with coverage:
```bash
pytest tests/ --cov=src --cov-report=html
```

## Results

Typical results on FrozenLake-v1:
- **Without Curiosity**: Agent often gets stuck, poor exploration
- **With Curiosity**: Agent explores more effectively, finds goal more consistently
- **Intrinsic Rewards**: Decrease over time as agent learns environment dynamics

## Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b feature-name`
3. Make changes and add tests
4. Run tests: `pytest tests/`
5. Commit changes: `git commit -m "Add feature"`
6. Push to branch: `git push origin feature-name`
7. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- OpenAI Gym/Gymnasium for RL environments
- PyTorch for deep learning framework
- Stable-Baselines3 for PPO implementation
- The curiosity-driven exploration research community

## References

1. Pathak, D., et al. "Curiosity-driven exploration by self-supervised prediction." ICML 2017.
2. Burda, Y., et al. "Exploration by random network distillation." ICLR 2019.
3. Pathak, D., et al. "Self-supervised exploration via disagreement." ICML 2019.

## Troubleshooting

### Common Issues

1. **Import Errors**: Make sure all dependencies are installed: `pip install -r requirements.txt`
2. **CUDA Issues**: Set device to "cpu" in config if CUDA is not available
3. **Environment Issues**: Check that gymnasium environments are properly installed
4. **Memory Issues**: Reduce batch size or use smaller models for large environments

### Getting Help

- Check the issues page for common problems
- Create a new issue with detailed error messages
- Include your configuration and environment details

 
# Curiosity-Driven-Exploration
