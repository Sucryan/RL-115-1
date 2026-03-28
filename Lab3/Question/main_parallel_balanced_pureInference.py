from ppo_agent_atari_parallel_balanced import AtariPPOAgentParallelBalanced
import torch
import random
import numpy as np


if __name__ == '__main__':
	SEED = 330
	random.seed(SEED)
	np.random.seed(SEED)
	torch.manual_seed(SEED)
	torch.cuda.manual_seed_all(SEED)

	config = {
		"gpu": True,
		"training_steps": 5e8,
		"update_sample_count": 1536,
		"discount_factor_gamma": 0.99,
		"discount_factor_lambda": 0.95,
		"clip_epsilon": 0.1,
		"max_gradient_norm": 0.5,
		"batch_size": 256,
		"logdir": 'log/Enduro_release_parallel_balanced_v2_inference/',
		"update_ppo_epoch": 4,
		"learning_rate": 5e-5,
		"value_coefficient": 1.0,
		"entropy_coefficient": 0.03,
		"horizon": 128,
		"env_id": 'ALE/Enduro-v5',
		"eval_interval": 300,
		"eval_episode": 1,
		"num_envs": 1,
		"mode": "rgb_array",
	}

	agent = AtariPPOAgentParallelBalanced(config)

	model_path = "/home/sucryan/Desktop/RL/Lab3/Question/log/Enduro_release_parallel_balanced_v2/model_489550776_2214.pth"
	print(f"Loading model from: {model_path}")
	agent.load(model_path)

	agent.test_env.reset(seed=SEED)
	agent.evaluate()

	agent.test_env.close()
