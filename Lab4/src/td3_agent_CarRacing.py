import torch
import torch.nn as nn
import numpy as np
from base_agent import TD3BaseAgent
from models.CarRacing_model import ActorNetSimple, CriticNetSimple
from environment_wrapper.CarRacingEnv import CarRacingEnvironment
import random
from base_agent import OUNoiseGenerator, GaussianNoise

class CarRacingTD3Agent(TD3BaseAgent):
	def __init__(self, config):
		super(CarRacingTD3Agent, self).__init__(config)
		# initialize environment
		self.env = CarRacingEnvironment(N_frame=4, test=False)
		self.test_env = CarRacingEnvironment(N_frame=4, test=True)
		
		# behavior network
		self.actor_net = ActorNetSimple(self.env.observation_space.shape[0], self.env.action_space.shape[0], 4)
		self.critic_net1 = CriticNetSimple(self.env.observation_space.shape[0], self.env.action_space.shape[0], 4)
		self.critic_net2 = CriticNetSimple(self.env.observation_space.shape[0], self.env.action_space.shape[0], 4)
		self.actor_net.to(self.device)
		self.critic_net1.to(self.device)
		self.critic_net2.to(self.device)
		# target network
		self.target_actor_net = ActorNetSimple(self.env.observation_space.shape[0], self.env.action_space.shape[0], 4)
		self.target_critic_net1 = CriticNetSimple(self.env.observation_space.shape[0], self.env.action_space.shape[0], 4)
		self.target_critic_net2 = CriticNetSimple(self.env.observation_space.shape[0], self.env.action_space.shape[0], 4)
		self.target_actor_net.to(self.device)
		self.target_critic_net1.to(self.device)
		self.target_critic_net2.to(self.device)
		self.target_actor_net.load_state_dict(self.actor_net.state_dict())
		self.target_critic_net1.load_state_dict(self.critic_net1.state_dict())
		self.target_critic_net2.load_state_dict(self.critic_net2.state_dict())
		
		# set optimizer
		self.lra = config["lra"]
		self.lrc = config["lrc"]
		
		self.actor_opt = torch.optim.Adam(self.actor_net.parameters(), lr=self.lra)
		self.critic_opt1 = torch.optim.Adam(self.critic_net1.parameters(), lr=self.lrc)
		self.critic_opt2 = torch.optim.Adam(self.critic_net2.parameters(), lr=self.lrc)

		# TD3 target policy smoothing parameters
		self.policy_noise = config.get("policy_noise", 0.2)
		self.noise_clip = config.get("noise_clip", 0.5)

		# choose Gaussian noise or OU noise (needed for base_agent.py line 100)
		self.noise = GaussianNoise(self.env.action_space.shape[0], 0.0, 1.0)
		
		# Alternative: OU Noise (uncomment if you want to use it)
		# noise_mean = np.full(self.env.action_space.shape[0], 0.0, np.float32)
		# noise_std = np.full(self.env.action_space.shape[0], 1.0, np.float32)
		# self.noise = OUNoiseGenerator(noise_mean, noise_std)
		
	
	def decide_agent_actions(self, state, sigma=0.0, brake_rate=0.015):
		state_tensor = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)

		with torch.no_grad():
			action = self.actor_net(state_tensor, brake_rate=brake_rate).squeeze(0)

		action = action.cpu().numpy()

		if sigma > 0.0:
			action += np.random.normal(0.0, sigma, size=action.shape)

		np.clip(action, [-1.0, 0.0, 0.0], [1.0, 1.0, brake_rate * 2.0], out=action)
		return action
		

	def update_behavior_network(self):
		# sample a minibatch of transitions
		# 1. 先從buffer中sample
		state, action, reward, next_state, done = self.replay_buffer.sample(self.batch_size, self.device)
		### TODO ###
		### TD3 ###
		# 1. Clipped Double Q-Learning for Actor-Critic
		# 2. Delayed Policy Updates
		# 3. Target Policy Smoothing Regularization


		## Update Critic ##
		# critic loss
		# q_value1 = ???
		# q_value2 = ???
		# 2. 計算當前q值
		q_value1 = self.critic_net1(state, action)
		q_value2 = self.critic_net2(state, action)
		
		# with torch.no_grad():
		# 	# select action a_next from target actor network and add noise for smoothing
		# 	a_next = ??? + noise
		# 3. 計算目標Q值 -> TD3的核心概念
		with torch.no_grad(): # 目標值不需要梯度 -> why? 有梯度會怎麼樣？
			# 用target actor去預測next_state的動作 -> why? 跟DQN有關麻？
			a_next = self.target_actor_net(next_state)

			# Target Policy Smoothing -> 加入噪音
			noise = torch.randn_like(a_next) * self.policy_noise  # 生成與輸入tensor相同形狀的標準正態分佈隨機數
			noise = torch.clamp(noise, -self.noise_clip, self.noise_clip)  # 限制噪音範圍
			a_next = a_next + noise

			# 加入noise之後要把動作clip回去
			a_next[:, 0] = torch.clamp(a_next[:, 0], -1.0, 1.0) # steer, whatʼs the difference between np.clip and torch.clamp?
			a_next[:, 1] = torch.clamp(a_next[:, 1], 0.0, 1.0) # gas
			a_next[:, 2] = torch.clamp(a_next[:, 2], 0.0, 0.015*2) # brake

			# 	q_next1 = ???
			# 	q_next2 = ???
			# 	# select min q value from q_next1 and q_next2 (double Q learning)
			# 	q_target = ???
			# 把next_state和a_next傳入target_critic_net1和target_critic_net2得到預測的Q值 -> double Q learning
			q_next1 = self.target_critic_net1(next_state, a_next)
			q_next2 = self.target_critic_net2(next_state, a_next)
			
			# 選擇最小的Q值作為目標Q值
			q_next = torch.min(q_next1, q_next2)

			# 計算TD target
			q_target = reward + self.gamma * (1 - done) * q_next

		
		# critic loss function
		# criterion = nn.MSELoss()
		# critic_loss1 = criterion(q_value1, q_target)
		# critic_loss2 = criterion(q_value2, q_target)
		# 定義loss函數
		criterion = nn.MSELoss() 
		
		# 計算兩個critic的loss
		critic_loss1 = criterion(q_value1, q_target)
		critic_loss2 = criterion(q_value2, q_target)
    

		# optimize critic
		# self.critic_net1.zero_grad()
		# critic_loss1.backward()
		# self.critic_opt1.step()
		# self.critic_net2.zero_grad()
		# critic_loss2.backward()
		# self.critic_opt2.step()
		# 先把critic學穩一下，再去學actor
		self.critic_net1.zero_grad()
		critic_loss1.backward()
		self.critic_opt1.step()

		self.critic_net2.zero_grad()
		critic_loss2.backward()
		self.critic_opt2.step()

		## Delayed Actor(Policy) Updates ##
		# if self.total_time_step % self.update_freq == 0:
		# 	## update actor ##
		# 	# actor loss
		# 	# select action a from behavior actor network (a is different from sample transition's action)
		# 	# get Q from behavior critic network, mean Q value -> objective function
		# 	# maximize (objective function) = minimize -1 * (objective function)
		# 	action = ???
		# 	actor_loss = -1 * (???)
		# 	# optimize actor
		# 	self.actor_net.zero_grad()
		# 	actor_loss.backward()
		# 	self.actor_opt.step()
		if self.total_time_step % self.update_freq == 0:
			# 用behavior actor生成動作（注意：這是新的action，不是buffer裡的）
			action_from_actor = self.actor_net(state)
			
			# 用behavior critic1評估這個動作（目標：最大化Q值）
			# 為什麼用負號？因為優化器是minimize，我們要maximize Q
			actor_loss = -self.critic_net1(state, action_from_actor).mean()
			
			# 更新actor
			self.actor_net.zero_grad()
			actor_loss.backward()
			self.actor_opt.step()
