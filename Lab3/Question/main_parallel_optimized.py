from ppo_agent_atari_parallel import AtariPPOAgentParallel

if __name__ == '__main__':

	config = {
		"gpu": True,
		"training_steps": 1e8,
		"update_sample_count": 6144, # 12 * 128 * 4，更頻繁更新有助於穩定學習
		"discount_factor_gamma": 0.99,
		"discount_factor_lambda": 0.95,
		"clip_epsilon": 0.1,  # 從 0.2 降到 0.1，減少策略變動過大
		"max_gradient_norm": 0.5,
		"batch_size": 256,  # 從 128 增到 256，更穩定的梯度估計
		"logdir": 'log/Enduro_release_parallel_opt/',
		"update_ppo_epoch": 4,  # 保持 4，充分利用資料
		"learning_rate": 5e-5,  # 進一步降低學習率，從 1e-4 -> 5e-5
		"value_coefficient": 1.0,  # 從 0.5 提高到 1.0，讓 value network 學得更好
		"entropy_coefficient": 0.02,  # 從 0.01 提高到 0.02，增加探索
		"horizon": 128,
		"env_id": 'ALE/Enduro-v5',
		"eval_interval": 300,  # 更頻繁評估以追蹤進度
		"eval_episode": 3,
		"num_envs": 12,
	}
	agent = AtariPPOAgentParallel(config)
	agent.train()



