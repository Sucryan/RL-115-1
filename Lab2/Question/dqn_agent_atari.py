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
		# 0.25讓她不能保證動作一定會被執行 -> 讓她有一些處理不確定性的經驗。
		self.env = gym.make(config["env_id"], frameskip=1, repeat_action_probability=0.25)
		# 這邊是處理圖片，變成灰階，而且把圖片大小變成84x84，因為遊戲裡面還有很多顏色或者之類的東西。
		# 拿掉可以降低負擔
		self.env = gym.wrappers.AtariPreprocessing(self.env)
		# 這邊可以看成把這四張圖疊起來，變成一張圖 -> 變成4x84x84 -> 因為要判斷 ex. 鬼來的方向
		# 所以有點像是在播影片這樣
		# 而且這邊和AtariNetDQN 有關，因為cnn的第一層設定是4，也就代表4個channel，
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
	
	# 在base_agent中的train, evaluatec會call -> 屬於是這隻程式的父類別，沒額外實作覆蓋掉而已。
	# 在parallel rollout 則會覆蓋train！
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
		# 從replay buffer 抓出batch_size 個數的資料
		state, action, reward, next_state, done = self.replay_buffer.sample(self.batch_size, self.device)
		### TODO ###
		# calculate the loss and update the behavior network
		# 1. get Q(s,a) from behavior net
		# 2. get max_a Q(s',a) from target net
		# 3. calculate Q_target = r + gamma * max_a Q(s',a)
		# 4. calculate loss between Q(s,a) and Q_target
		# 5. update behavior net

		# q_value = ???
		# 先抓出32x4的matrix
		## 先抓出32x4的matrix
		all_q_values = self.behavior_net(state)
		## 他會抓出我們實際選了的那個動作 -> argmax!
		q_value = all_q_values.gather(1, action.long())

		# with torch.no_grad():
			# q_next = ???

			# if episode terminates at next_state, then q_target = reward
			# q_target = ???
		with torch.no_grad():
			'''
			先把next_state丟進target_net得到下一步的所有動作的Q-Value
			tensor的維度0是batch size, 1是action
			所以我們max(1)的意思就是在維度1去抓最大值
			然後他會回傳value 和 index, 但是這邊我們只取max value -> 也就是[0]
			q_next 的型別是[32]的tensor -> 32個最大的Q-Value
			'''
			q_next = self.target_net(next_state).max(1)[0] ## 註：target_net在base_agent每update_target_freq更新一次
			
			'''
			因為done平常是0 -> 在結束的時候才會去做
			然後unsqueeze(1) -> 把tensor的維度1擴展成2維, 變成32x1的tensor -> 這樣才符合q_target的維度
			tensor([0.1, -0.5, 2.3, ..., 1.4])  # 就是一個數字列表 
			-> tensor([[1.0],
				[0.0],
				[1.0],
				...
				[-1.0]]) # 這是一個有 32 行、1 列的矩陣
			'''
			q_target = reward + self.gamma * q_next.unsqueeze(1) * (1 - done)
		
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
	
	