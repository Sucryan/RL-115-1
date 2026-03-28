import torch
import torch.nn as nn
import numpy as np
import gym
from td3_agent_CarRacing import CarRacingTD3Agent
from environment_wrapper.CarRacingEnv import CarRacingEnvironment



class CarRacingTD3AgentImproved(CarRacingTD3Agent):
	"""
	改進版TD3 Agent
	主要改進：
	1. SmoothL1Loss
	2. Gradient Clipping
	3. 更好的超參數
	"""
	
	def __init__(self, config):
		# 先調用父類的初始化
		super(CarRacingTD3AgentImproved, self).__init__(config)
		
		# 改進1：使用SmoothL1Loss替代MSELoss
		self.use_smooth_loss = config.get("use_smooth_loss", True)
		
		print("=" * 50)
		print("TD3 CarRacing Agent - Improved Version")
		print("=" * 50)
		print("改進特色：")
		print("  ✓ SmoothL1Loss（更穩定的損失函數）")
		print("  ✓ Gradient Clipping（梯度裁剪）")
		print("  ✓ 更好的超參數配置")
		print("=" * 50)
	
	def update_behavior_network(self):
		"""
		重寫update_behavior_network，加入改進
		保持原有的邏輯，只改動loss function和gradient clipping
		"""
		# 從replay buffer抽樣
		state, action, reward, next_state, done = self.replay_buffer.sample(self.batch_size, self.device)

		## ========== 更新Critic ========== ##
		
		# 1. 計算當前Q值（兩個critic）
		q_value1 = self.critic_net1(state, action)
		q_value2 = self.critic_net2(state, action)
		
		# 2. 計算target Q值
		with torch.no_grad():
			# 2-1. 用target actor預測next_state的動作
			a_next = self.target_actor_net(next_state)
			
			# 2-2. [TD3特色3] Target Policy Smoothing - 加噪音
			noise = torch.randn_like(a_next) * self.policy_noise
			noise = torch.clamp(noise, -self.noise_clip, self.noise_clip)
			a_next = a_next + noise
			
			# 2-3. clip動作到有效範圍
			a_next[:, 0] = torch.clamp(a_next[:, 0], -1.0, 1.0)
			a_next[:, 1] = torch.clamp(a_next[:, 1], 0.0, 1.0)
			a_next[:, 2] = torch.clamp(a_next[:, 2], 0.0, 0.03)
			
			# 2-4. [TD3特色1] Clipped Double Q-Learning
			q_next1 = self.target_critic_net1(next_state, a_next)
			q_next2 = self.target_critic_net2(next_state, a_next)
			q_next = torch.min(q_next1, q_next2)  # 取較小的Q值
			
			# 2-5. 計算TD target
			q_target = reward + self.gamma * (1 - done) * q_next

		# 3. 計算critic loss（改進：使用SmoothL1Loss）
		if self.use_smooth_loss:
			criterion = nn.SmoothL1Loss()  # 對outlier更robust
		else:
			criterion = nn.MSELoss()
		
		critic_loss1 = criterion(q_value1, q_target)
		critic_loss2 = criterion(q_value2, q_target)
		
		# 4. 更新兩個critic（改進：加入梯度裁剪）
		self.critic_net1.zero_grad()
		critic_loss1.backward()
		# 改進：梯度裁剪，防止梯度爆炸
		torch.nn.utils.clip_grad_norm_(self.critic_net1.parameters(), max_norm=1.0)
		self.critic_opt1.step()

		self.critic_net2.zero_grad()
		critic_loss2.backward()
		torch.nn.utils.clip_grad_norm_(self.critic_net2.parameters(), max_norm=1.0)
		self.critic_opt2.step()
		
		# 記錄loss（保持原有的tensorboard記錄方式）
		if self.total_time_step % 100 == 0:
			self.writer.add_scalar('TD3/Critic1 Loss', critic_loss1.item(), self.total_time_step)
			self.writer.add_scalar('TD3/Critic2 Loss', critic_loss2.item(), self.total_time_step)

		## ========== [TD3特色2] Delayed Actor Update ========== ##
		if self.total_time_step % self.update_freq == 0:
			# 5. 用behavior actor生成新動作
			action_from_actor = self.actor_net(state)
			
			# 6. 計算actor loss（最大化Q值 = 最小化負Q值）
			actor_loss = -self.critic_net1(state, action_from_actor).mean()
			
			# 7. 更新actor（改進：加入梯度裁剪）
			self.actor_net.zero_grad()
			actor_loss.backward()
			torch.nn.utils.clip_grad_norm_(self.actor_net.parameters(), max_norm=1.0)
			self.actor_opt.step()
			
			# 記錄actor loss
			if self.total_time_step % 100 == 0:
				self.writer.add_scalar('TD3/Actor Loss', actor_loss.item(), self.total_time_step)
