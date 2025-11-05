# History-Based Policies for Markov Decision Processes

Repository for the paper "On using history-based policies for controlling Markov decision processes"

## Overview

This repository implements a reinforcement learning framework that learns history-based policies for controlling Markov Decision Processes (MDPs). The approach uses recurrent neural networks (GRUs) to maintain history representations and trains policies using Proximal Policy Optimization (PPO).

The key innovation is the use of **Action-Information States (AIS)** - compact representations of the relevant history that are learned end-to-end with the policy. The framework includes a Psi network that learns to predict rewards and future observations from these AIS representations, encouraging the formation of informative history encodings.

## Features

- **Recurrent Policy Architecture**: GRU-based actor-critic with history encoding
- **Action-Information State Learning**: Dedicated Psi network for learning compact history representations
- **PPO Training**: Proximal Policy Optimization with GAE (Generalized Advantage Estimation)
- **Kernel-Based Distance Metrics**: Support for Gaussian, Laplace, and Energy kernels for distribution matching
- **Flexible Action Spaces**: Works with both continuous and discrete action spaces
- **Observation Normalization**: Running mean/std normalization for stable training
- **Multiple Environment Support**: Compatible with OpenAI Gym environments
- **Partial Observability**: Optional velocity masking for creating POMDP scenarios
- **Comprehensive Logging**: TensorBoard integration for training metrics

## Requirements

- Python 3.7+
- PyTorch
- OpenAI Gym
- NumPy
- SciPy
- TensorBoard

## Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/history-based-policies.git
cd history-based-policies

# Install dependencies
pip install torch gym numpy scipy tensorboard
```

## Usage

### Basic Training

Train an agent on the Hopper environment:

```bash
python train_agent.py --ENV Hopper-v2 --name 1 --dir Results --exp_name hopper_exp
```

### Command Line Arguments

Key hyperparameters can be configured via command line:

```bash
python train_agent.py \
  --ENV Hopper-v2 \              # Environment name
  --name 1 \                      # Run identifier
  --dir Results \                 # Output directory
  --exp_name hopper_exp \         # Experiment name
  --max_iterations 1500 \         # Total training iterations
  --hidden_size 128 \             # Hidden layer size
  --batch_size 512 \              # Training batch size
  --actor_learning_rate 3.5e-4 \  # Actor learning rate
  --critic_learning_rate 1.5e-3 \ # Critic learning rate
  --kernel gaussian \             # Kernel type (gaussian/laplace/energy)
  --nlin tanh                     # Activation function
```

### Training Options

- `--ENV`: Gym environment ID (e.g., 'Hopper-v2', 'Ant-v2', 'Humanoid-v2')
- `--hidden_size`: Dimension of GRU hidden states (default: 128)
- `--batch_size`: Batch size for training (default: 512)
- `--rollout_steps`: Steps per rollout (default: 2048)
- `--parallel_rollouts`: Number of parallel environments (default: 8)
- `--ppo_epochs`: PPO update epochs per iteration (default: 13)
- `--kernel`: Kernel for distribution matching ('gaussian', 'laplace', 'energy')
- `--max_iterations`: Maximum training iterations (default: 1500)

## Project Structure

```
history-based-policies/
├── train_agent.py          # Main training script
├── agent_1.py              # Actor, Critic, and Psi network definitions
├── hyperparams.py          # Hyperparameter configuration
├── get_data.py             # Trajectory collection and data gathering
├── buffer.py               # Trajectory dataset and episode splitting
├── utils.py                # Utility functions (GAE, normalization, kernels)
├── save_load_models.py     # Checkpoint saving/loading
└── README.md               # This file
```

### Key Components

- **Actor**: GRU-based policy network that outputs action distributions conditioned on history
- **Critic**: GRU-based value network for advantage estimation
- **Psi Network**: Learns to predict rewards and next observations from AIS representations
- **Kernel Distance Functions**: Implements various kernel-based distance metrics for distribution matching

## Training Process

1. **Trajectory Collection**: Parallel rollouts in vectorized environments
2. **GAE Computation**: Calculate advantages using Generalized Advantage Estimation
3. **Policy Update**: PPO updates with clipped surrogate objective
4. **Value Update**: MSE loss on discounted returns
5. **AIS Learning**: Update Psi network to predict rewards and observations from AIS

The training loop automatically:
- Normalizes observations using running statistics
- Clips gradients for stability
- Saves checkpoints periodically
- Logs metrics to TensorBoard
- Implements early stopping based on reward plateaus

## Monitoring Training

Training metrics are logged to TensorBoard:

```bash
tensorboard --logdir=/path/to/your/results
```

Metrics include:
- Mean episode reward
- Discounted returns
- Policy entropy
- Approximate KL divergence
- Actor and critic losses
- Reward and observation prediction losses

## Checkpoints

Model checkpoints are saved periodically (configurable via `--ckpt_freq`) and include:
- Actor and Critic network parameters
- Psi network parameters
- Optimizer states
- Training iteration counter
- Best reward achieved

Resume training from a checkpoint by ensuring the checkpoint path matches your experiment configuration.

## Supported Environments

The code has been tested with:
- MuJoCo locomotion tasks: Hopper-v2, Ant-v2, Humanoid-v2, HumanoidStandup-v2
- Classic control: CartPole-v1, Pendulum-v0
- Box2D: LunarLander-v2, LunarLanderContinuous-v2

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

Copyright (c) 2024 Gandharv Patil

## Citation

If you use this code in your research, please cite:

```bibtex
@article{yourpaper,
  title={On using history-based policies for controlling Markov decision processes},
  author={Your Authors},
  journal={Your Journal},
  year={2024}
}
```

## Acknowledgments

This implementation uses:
- [PyTorch](https://pytorch.org/) for deep learning
- [OpenAI Gym](https://gym.openai.com/) for RL environments
- PPO algorithm based on [Schulman et al. (2017)](https://arxiv.org/abs/1707.06347)
