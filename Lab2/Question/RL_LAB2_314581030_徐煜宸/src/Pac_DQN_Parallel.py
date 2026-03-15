"""
DQN with Parallelized Rollout for MsPacman-v5

This script trains a DQN agent using multiple parallel environments to speed up
data collection. The key difference from standard DQN is that we use vectorized
environments to collect experiences from multiple environments simultaneously.

Key advantages of parallelized rollout:
1. Faster data collection (4x speedup with 4 parallel environments)
2. More diverse experiences in the replay buffer
3. Better GPU utilization during training

Usage:
    python Pac_DQN_Parallel.py
"""

from dqn_agent_atari_parallel import AtariDQNAgentParallel

if __name__ == '__main__':
	# Hyperparameters for DQN with Parallelized Rollout
	config = {
		"gpu": True,
		
		# Number of parallel environments
		# More environments = faster data collection but more memory usage
		# Recommended: 4-8 for Atari games
		"num_envs": 4,
		
		# Training steps (adjusted for parallelized rollout)
		# Note: With 4 parallel envs, you collect 4x more data per step
		# So you might want to reduce training_steps compared to single-env DQN
		# or keep it the same for more total training data
		"training_steps": 1e7,
		
		"gamma": 0.99,
		"batch_size": 32,
		"eps_min": 0.1,
		
		# Warmup steps: random exploration before training starts
		"warmup_steps": 20000,
		
		# Epsilon decay: how many steps to decay from 1.0 to eps_min
		"eps_decay": 1000000,
		
		"eval_epsilon": 0.01,
		"replay_buffer_capacity": 100000,
		
		# Log directory for TensorBoard
		"logdir": 'log/DQN_Parallel/MsPacman-v5-1/',
		
		# Update frequency: how often to update the behavior network
		"update_freq": 4,
		
		# Target network update frequency
		"update_target_freq": 10000,
		
		# Learning rate
		"learning_rate": 0.0000625,
		
		# Evaluation settings
		"eval_interval": 100,  # Evaluate every 100 episodes
		"eval_episode": 5,     # Number of episodes to evaluate
		
		# Environment settings
		"env_id": 'ALE/MsPacman-v5',
		"mode": 'rgb_array'
	}
	
	# Create and train the agent
	agent = AtariDQNAgentParallel(config)
	print("=" * 60)
	print("Starting DQN training with parallelized rollout")
	print(f"Number of parallel environments: {config['num_envs']}")
	print(f"Total training steps: {config['training_steps']}")
	print(f"Log directory: {config['logdir']}")
	print("=" * 60)
	agent.train()

