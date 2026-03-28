import torch
import torch.nn as nn
import numpy as np
from torch.utils.tensorboard import SummaryWriter
from base_agent import DQNBaseAgent
from models.atari_model import AtariNetDQN
import gym
from gym.wrappers import AtariPreprocessing, FrameStack
import random

class AtariDQNAgent(DQNBaseAgent):
	def __init__(self, config):
		super(AtariDQNAgent, self).__init__(config)
		### TODO ###
		# initialize env
		# self.env = ???
		self.env = gym.make(config["env_id"], frameskip=1, repeat_action_probability=0.25)
		self.env = gym.wrappers.AtariPreprocessing(self.env)
		self.env = gym.wrappers.FrameStack(self.env, num_stack=4)
		### TODO ###
		# initialize test_env
		# self.test_env = ???
		self.test_env = gym.make(config["env_id"], frameskip=1, render_mode=config["mode"], repeat_action_probability=0.25)
		self.test_env = gym.wrappers.AtariPreprocessing(self.test_env)
		self.test_env = gym.wrappers.FrameStack(self.test_env, num_stack=4)
		# initialize behavior network and target network
		self.behavior_net = AtariNetDQN(self.env.action_space.n)
		self.behavior_net.to(self.device)
		self.target_net = AtariNetDQN(self.env.action_space.n)
		self.target_net.to(self.device)
		self.target_net.load_state_dict(self.behavior_net.state_dict())
		# initialize optimizer
		self.lr = config["learning_rate"]
		self.optim = torch.optim.Adam(self.behavior_net.parameters(), lr=self.lr, eps=1.5e-4)
		
	def decide_agent_actions(self, observation, epsilon=0.0, action_space=None):
		### TODO ###
		# get action from behavior net, with epsilon-greedy selection
		
		# if random.random() < epsilon:
		# 	action = ???
		# else:
		# 	action = ???
		# return action

		# 如果還在探索階段，就讓他在動作裡面隨便選一個做
		if random.random() < epsilon:
			action = action_space.sample()
		# 如果不是探索？
		else:
			# 先把observation轉tensor，然後移到正確的device
			obs_tensor = torch.from_numpy(np.array(observation)).unsqueeze(0).to(self.device)
			# 關閉梯度計算，因為這裡只做forwarding
			with torch.no_grad():
				# 透過behavior_net 取得Q-Value
				q_values = self.behavior_net(obs_tensor)
			# 把我們抓出來的q_values去取max，然後做出這個action
			action = q_values.argmax().item()

		return action
	
	def update_behavior_network(self):
		# sample a minibatch of transitions
		state, action, reward, next_state, done = self.replay_buffer.sample(self.batch_size, self.device)
		
		### TODO ###
		# calculate the loss and update the behavior network
		# 1. get Q(s,a) from behavior net
		# 2. get max_a Q(s',a) from target net
		# 3. calculate Q_target = r + gamma * max_a Q(s',a)
		# 4. calculate loss between Q(s,a) and Q_target
		# 5. update behavior net

		# q_value = ???
		## 先抓出32x4的matrix
		all_q_values = self.behavior_net(state)
		## 他會抓出我們實際選了的那個動作 -> argmax!
		q_value = all_q_values.gather(1, action.long())

		# with torch.no_grad():
			# q_next = ???

			# if episode terminates at next_state, then q_target = reward
			# q_target = ???
		with torch.no_grad():
			## 先把next_state丟進target_net得到下一步的所有動作的Q-Value
			## 然後使用tensor的max(1)->去抓動作，然後他會回傳兩個，一個是最大的tensor值和位置
			## 我們只取max值
			 # 用 online/behavior 在 next_state 選 a*
			next_q_online = self.behavior_net(next_state)                  # [B, A]
			next_actions  = next_q_online.argmax(dim=1, keepdim=True)     # [B, 1]
            # 在 target 網路上估 Q(s', a*)
			next_q_target = self.target_net(next_state).gather(1, next_actions)  # [B, 1]
			q_target = reward + self.gamma * next_q_target * (1 - done)
		
		# criterion = ???
		criterion = nn.MSELoss()
		# loss = criterion(q_value, q_target)
		loss = criterion(q_value, q_target)
		# self.writer.add_scalar('DQN/Loss', loss.item(), self.total_time_step)
		self.writer.add_scalar('DQN/Loss', loss.item(), self.total_time_step)
		# self.optim.zero_grad()
		self.optim.zero_grad()
		# loss.backward()
		loss.backward()
		# self.optim.step()
		self.optim.step()
	
	