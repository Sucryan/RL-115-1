from ppo_agent_atari_parallel_enhanced import AtariPPOAgentParallelEnhanced

if __name__ == '__main__':

	config = {
		"gpu": True,
		"training_steps": 1e8,
		"update_sample_count": 6144, # 12 * 128 * 4
		"discount_factor_gamma": 0.99,
		"discount_factor_lambda": 0.95,
		"clip_epsilon": 0.1,  # 朋友建議：0.1 與 entropy 搭配較穩定
		"max_gradient_norm": 0.5,
		"batch_size": 256,
		"logdir": 'log/Enduro_release_parallel_enhanced_v2/',
		"update_ppo_epoch": 4,
		"learning_rate": 5e-5,
		"value_coefficient": 1.0,
		"entropy_coefficient": 0.03,  # 初始值（會動態遞減到 0.001）
		"horizon": 128,
		"env_id": 'ALE/Enduro-v5',
		"eval_interval": 300,
		"eval_episode": 3,
		"num_envs": 12,
	}
	agent = AtariPPOAgentParallelEnhanced(config)
	agent.train()



