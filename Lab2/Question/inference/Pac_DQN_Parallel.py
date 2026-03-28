
import torch
import random
import numpy as np
from dqn_agent_atari_parallel import AtariDQNAgentParallel

if __name__ == '__main__':
	# Hyperparameters for DQN with Parallelized Rollout
	SEED = 318
	random.seed(SEED)
	np.random.seed(SEED)
	torch.manual_seed(SEED)
	torch.cuda.manual_seed_all(SEED)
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
		
		"eval_epsilon": 0,
		"replay_buffer_capacity": 100000,
		
		# Log directory for TensorBoard
		"logdir": 'log/inference/DQN_Parallel/MsPacman-v5/',
		
		# Update frequency: how often to update the behavior network
		"update_freq": 4,
		
		# Target network update frequency
		"update_target_freq": 10000,
		
		# Learning rate
		"learning_rate": 0.0000625,
		
		# Evaluation settings
		"eval_interval": 100,  # Evaluate every 100 episodes
		"eval_episode": 1,     # Number of episodes to evaluate
		
		# Environment settings
		"env_id": 'ALE/MsPacman-v5',
		"mode": 'huan'
	}
	
	# Create and train the agent
	agent = AtariDQNAgentParallel(config)
	agent.load("/home/sucryan/Desktop/RL/Lab2/Question/log/DQN_Parallel/MsPacman-v5/model_9994872_4596.pth")
	agent.env.reset(seed=SEED)
	agent.test_env.reset(seed=SEED)
	agent.evaluate()

