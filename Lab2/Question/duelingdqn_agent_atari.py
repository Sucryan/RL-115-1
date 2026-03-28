import torch
import torch.nn as nn
import numpy as np
from torch.utils.tensorboard import SummaryWriter
from base_agent_enduro import DQNBaseAgent
from models.atari_model import AtariNetDuelingDQN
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
		self.behavior_net = AtariNetDuelingDQN(self.env.action_space.n)
		self.behavior_net.to(self.device)
		self.target_net = AtariNetDuelingDQN(self.env.action_space.n)
		self.target_net.to(self.device)
		self.target_net.load_state_dict(self.behavior_net.state_dict())
		# initialize optimizer
		self.lr = config["learning_rate"]
		self.optim = torch.optim.Adam(self.behavior_net.parameters(), lr=self.lr, eps=1.5e-4)
	
	# 決定動作的過程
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
			"""
			np.array(observation): 確保輸入是一個 NumPy 陣列。
			torch.from_numpy(...): 將 NumPy 陣列轉換為 PyTorch 張量。
			.unsqueeze(0): 這是關鍵。它在張量的最前面增加一個維度。如果 observation 的形狀是 (4, 84, 84)
				- （代表堆疊的 4 個 84x84 灰階畫面），
				- 經過 unsqueeze(0) 後會變成 (1, 4, 84, 84)。這個 1 就是批次大小 (Batch Size)。
			我們的卷積神經網路 (AtariNetDuelingDQN) 被設計來處理這種 4 維的輸入 (Batch, Channels, Height, Width)。
			.to(self.device): 將張量移動到 self.device（在您的設定中可能是 'cuda' 或 `'cpu'），以確保計算在正確的硬體上進行。
			"""
			obs_tensor = torch.from_numpy(np.array(observation)).unsqueeze(0).to(self.device)
			# 關閉梯度計算，因為這裡只做forwarding
			with torch.no_grad():
				# 透過behavior_net 取得Q-Value
				q_values = self.behavior_net(obs_tensor)
			# 把我們抓出來的q_values去取max，然後做出這個action
			action = q_values.argmax().item()

		return action
	
	# 訓練過程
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
		'''
		all_q_values (32x4): 想像這是一張有 32 道選擇題的**「AI 預測答案卡」**。
		每一題（每一列）都有 4 個選項(A, B, C, D),AI 為每個選項都估了一個分數(Q-value)。
		all_q_values = [
			[1.2, 0.3, -0.5, 4.5],  # 第 0 筆經驗的 Q-value 預測 (動作 0, 1, 2, 3)
			[-2.1, 3.3, 1.0, 0.1],  # 第 1 筆經驗的 Q-value 預測
			[0.8, -0.1, 5.4, 2.3]   # 第 2 筆經驗的 Q-value 預測
		]
		action (32x1): 這是一張**「標準答案卡」**，但它記錄的不是「正確」答案，而是我們從 Replay Buffer 中抽出的、過去實際做出的選擇。
		# action 記錄了過去在那 3 個時間點，我們實際選了哪個動作
		action = [
		[3],  # 第 0 筆經驗中，我們選了動作 3
		[1],  # 第 1 筆經驗中，我們選了動作 1
		[2]   # 第 2 筆經驗中，我們選了動作 2
		]
		q_value = all_q_values.gather(1, action.long()) 這行程式碼的意思是：
		    dim=1: 告訴 gather, 我們要沿著「維度 1」(也就是水平的、代表不同動作的欄)進行操作。
		    index=action.long(): 告訴 gather, 對於每一列(每一筆經驗)，具體要抓取哪一欄的數值，請參考 action 這張「標準答案卡」。
		'''
		# 所以也是32x1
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
	
	