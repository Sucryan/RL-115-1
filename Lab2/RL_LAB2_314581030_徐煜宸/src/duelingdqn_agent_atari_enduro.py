import torch
import torch.nn as nn
import numpy as np
from torch.utils.tensorboard import SummaryWriter
from base_agent_enduro import DQNBaseAgent
from models.atari_model import AtariNetDuelingDQN
import gym
from gym import spaces
from gym.wrappers import AtariPreprocessing, FrameStack
import random

# =================== 讓他在enduro中只挑特定動作去做 ===================
class AtariActionWrapper(gym.Wrapper):
    """
    將 Agent 的簡化動作 (0, 1, 2...) 映射到環境中有意義的真實動作。
    """
    def __init__(self, env, action_map):
        super(AtariActionWrapper, self).__init__(env)
        self.action_map = action_map
        # Agent 現在看到的動作空間只有我們定義的那麼多個
        self.action_space = spaces.Discrete(len(self.action_map))

    def step(self, action):
        # 將 Agent 傳來的簡化動作 (如 1)
        # 透過字典查到真實動作 (如 7)
        true_action = self.action_map[action]
        # 執行真實動作
        return self.env.step(true_action)
# ================================================================

class AtariDQNAgent(DQNBaseAgent):
	def __init__(self, config):
		super(AtariDQNAgent, self).__init__(config)
		### TODO ###
		# initialize env
		# self.env = ???
		# 把repeat action限制拿掉
		self.env = gym.make(config["env_id"], frameskip=1)
		# print(self.env.unwrapped.get_action_meanings()) -> 用這條指令發現只有1(fire), 7(right_fire), 8(left_fire)這三個動作是有意義的。
		acts = {
			0: 1,
			1: 7,
			2: 8
		}
		self.env = AtariActionWrapper(self.env, acts)
		self.env = AtariPreprocessing(
			self.env,
			frame_skip=4,          # 真的跳4
			screen_size=84, 
			grayscale_obs=True,
			grayscale_newaxis=False,
			terminal_on_life_loss=False,
			scale_obs=False,       # 輸出 uint8，等下我們自己/255
		)
		self.env = FrameStack(self.env, num_stack=4)
		### TODO ###
		# initialize test_env
		# self.test_env = ???
		self.test_env = gym.make(config["env_id"], frameskip=1, render_mode=config["mode"])
		self.test_env = AtariActionWrapper(self.test_env, acts)
		self.test_env = AtariPreprocessing(
			self.test_env,
			frame_skip=4,
			screen_size=84,
			grayscale_obs=True,
			grayscale_newaxis=False,
			terminal_on_life_loss=False,
			scale_obs=False,
		)
		self.test_env = FrameStack(self.test_env, num_stack=4)
		# initialize behavior network and target network
		self.behavior_net = AtariNetDuelingDQN(self.env.action_space.n)
		self.behavior_net.to(self.device)
		self.target_net = AtariNetDuelingDQN(self.env.action_space.n)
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
	
	