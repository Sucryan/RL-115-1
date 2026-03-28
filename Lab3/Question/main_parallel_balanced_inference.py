from ppo_agent_atari_parallel_balanced import AtariPPOAgentParallelBalanced
import torch
import random
import numpy as np
import gym
import os

def evaluate_with_recording(agent, num_episodes=1):
	"""
	專門用於錄影的評估函數，不呼叫 render()
	"""
	print("==============================================")
	print("Evaluating with recording...")
	all_rewards = []
	
	for i in range(num_episodes):
		observation, info = agent.test_env.reset()
		total_reward = 0
		step_count = 0
		
		while True:
			# RecordVideo wrapper 會自動錄影，不需要手動呼叫 render()
			action, _, _ = agent.decide_agent_actions(observation, eval=True)
			next_observation, reward, terminate, truncate, info = agent.test_env.step(action[0])
			total_reward += reward
			step_count += 1
			
			if terminate or truncate:
				print(f"Episode {i+1}: reward = {total_reward}, steps = {step_count}")
				all_rewards.append(total_reward)
				break
			
			observation = next_observation
	
	avg_reward = sum(all_rewards) / num_episodes
	print(f"Average score: {avg_reward}")
	print("==============================================")
	return avg_reward

if __name__ == '__main__':
	SEED = 330
	random.seed(SEED)
	np.random.seed(SEED)
	torch.manual_seed(SEED)
	torch.cuda.manual_seed_all(SEED)
	
	config = {
		"gpu": True,
		"training_steps": 5e8,
		"update_sample_count": 1536, # 調低讓他更快接收訊號
		"discount_factor_gamma": 0.99,
		"discount_factor_lambda": 0.95,
		"clip_epsilon": 0.1,  
		"max_gradient_norm": 0.5,
		"batch_size": 256,
		"logdir": 'log/Enduro_release_parallel_balanced_v2_inference/',  # 新版本 log
		"update_ppo_epoch": 4,
		"learning_rate": 5e-5,
		"value_coefficient": 1.0,
		"entropy_coefficient": 0.03,  # 初始值（會動態遞減到 0.001）
		"horizon": 128,
		"env_id": 'ALE/Enduro-v5',
		"eval_interval": 300,
		"eval_episode": 1,  # 錄製 3 個 episodes
		"num_envs": 1,
		"mode": "rgb_array",  # 錄影模式必須使用 rgb_array
	}
	
	# 創建錄影資料夾
	video_folder = "videos/Enduro_PPO_v2_inference"
	os.makedirs(video_folder, exist_ok=True)
	
	# 創建 agent
	agent = AtariPPOAgentParallelBalanced(config)
	
	# 載入模型
	model_path = "/home/sucryan/Desktop/RL/Lab3/Question/log/Enduro_release_parallel_balanced_v2/model_489550776_2214.pth"
	print(f"Loading model from: {model_path}")
	agent.load(model_path)
	
	# 用 RecordVideo wrapper 包裝測試環境
	agent.test_env = gym.wrappers.RecordVideo(
		agent.test_env,
		video_folder=video_folder,
		episode_trigger=lambda episode_id: True,  # 錄製每一個 episode
		name_prefix=f"enduro_ppo_seed{SEED}"
	)
	
	# 重設環境
	agent.test_env.reset(seed=SEED)
	
	# 開始評估（使用自定義的錄影評估函數）
	evaluate_with_recording(agent, num_episodes=config["eval_episode"])
	
	# 關閉環境以確保影片正確儲存
	agent.test_env.close()
	
	print(f"\n✅ 影片已儲存至: {video_folder}/")
