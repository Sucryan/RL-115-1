from ppo_agent_atari_parallel import AtariPPOAgentParallel

if __name__ == '__main__':

	config = {
		"gpu": True,
		"training_steps": 3e8,
		"update_sample_count": 6144, # 12 * 128 * 8，長訓建議門檻
		"discount_factor_gamma": 0.99,
		"discount_factor_lambda": 0.95,
		"clip_epsilon": 0.2,
		"max_gradient_norm": 0.5,
		"batch_size": 128,
		"logdir": 'log/Enduro_release_parallel/',
		# "logdir": 'log/MsPacman_release/',
		"update_ppo_epoch": 4,
		"learning_rate": 2.5e-4,
		"value_coefficient": 0.5,
		"entropy_coefficient": 0.01,
		"horizon": 128,
		#"env_id": 'ALE/MsPacman-v5',
		"env_id": 'ALE/Enduro-v5',
		"eval_interval": 500,
		"eval_episode": 3,
		"num_envs": 12,
	}
	agent = AtariPPOAgentParallel(config)
	agent.train()




