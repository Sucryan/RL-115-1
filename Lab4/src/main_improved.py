from td3_agent_CarRacing_improved import CarRacingTD3AgentImproved

if __name__ == '__main__':
	# 改進版的超參數配置
	# 基於你的建議，只調整真正必要的參數
	config = {
		# 基本設置（保持不變）
		"gpu": True,
		"training_steps": 1e8,
		"gamma": 0.99,
		"tau": 0.005,
		"total_episode": 100000,
		"eval_interval": 10,
		"eval_episode": 10,
		"logdir": 'log/CarRacing/td3_improved/',
		
		# 改進的超參數
		"batch_size": 64,           # 增大batch size提高穩定性
		"warmup_steps": 5000,       # 增加warmup步數
		"lra": 3e-5,                # 降低學習率提高穩定性
		"lrc": 3e-5,                # 降低學習率提高穩定性
		"replay_buffer_capacity": 10000,  # 增大buffer容量
		"update_freq": 2,           # 保持不變
		
		# TD3特有參數（已修復）
		"policy_noise": 0.2,        # Target policy smoothing的噪音標準差
		"noise_clip": 0.5,          # 噪音裁剪範圍
		
		# 改進選項
		"use_smooth_loss": True,    # 使用SmoothL1Loss而非MSELoss
	}
	
	print("=" * 60)
	print("TD3 CarRacing Agent - Improved Version")
	print("=" * 60)
	print("\n配置摘要：")
	print(f"  - Batch Size: {config['batch_size']} (原版: 32)")
	print(f"  - Learning Rate: {config['lra']} (原版: 4.5e-5)")
	print(f"  - Replay Buffer: {config['replay_buffer_capacity']} (原版: 5000)")
	print(f"  - Warmup Steps: {config['warmup_steps']} (原版: 1000)")
	print(f"  - Use Smooth Loss: {config['use_smooth_loss']}")
	print("\n改進特色：")
	print("  ✓ Reward Shaping（獎勵塑形）")
	print("  ✓ SmoothL1Loss（更穩定的損失函數）")
	print("  ✓ Gradient Clipping（梯度裁剪）")
	print("  ✓ 修復Missing參數（policy_noise, noise_clip）")
	print("  ✓ 更好的超參數配置")
	print("=" * 60)
	print()
	
	agent = CarRacingTD3AgentImproved(config)
	agent.train()
