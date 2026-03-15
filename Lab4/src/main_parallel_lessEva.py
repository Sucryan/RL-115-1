from td3_agent_CarRacing_parallel import CarRacingTD3AgentParallel
if __name__ == '__main__':
	# 平行版的超參數配置：沿用 improved 設定並新增 num_envs
	config = {
		"gpu": True,
		"training_steps": 1e8,
		"gamma": 0.99,
		"tau": 0.005,
		"total_episode": 100000,
		"eval_interval": 100,
		"eval_episode": 10,
		"logdir": 'log/CarRacing/td3_parallel/',
		"batch_size": 64,
		"warmup_steps": 5000,
		"lra": 3e-5,
		"lrc": 3e-5,
		"replay_buffer_capacity": 10000,
		"update_freq": 2,
		"policy_noise": 0.2,
		"noise_clip": 0.5,
		"use_smooth_loss": True,
		"num_envs": 4,
	}
	print("=" * 60)
	print("TD3 CarRacing Agent - Parallel Version")
	print("=" * 60)
	print("\n配置摘要：")
	print(f"  - Num Environments: {config['num_envs']}")
	print(f"  - Batch Size: {config['batch_size']}")
	print(f"  - Learning Rate (Actor/Critic): {config['lra']}")
	print(f"  - Replay Buffer: {config['replay_buffer_capacity']}")
	print(f"  - Warmup Steps: {config['warmup_steps']}")
	print(f"  - Use Smooth Loss: {config['use_smooth_loss']}")
	print("\n改進特色：")
	print("  ✓ Reward Shaping")
	print("  ✓ SmoothL1Loss")
	print("  ✓ Gradient Clipping")
	print("  ✓ 多環境並行資料蒐集")
	print("=" * 60)
	print()
	agent = CarRacingTD3AgentParallel(config)
	agent.train()