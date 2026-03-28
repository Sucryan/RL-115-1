import torch
import torch.nn as nn
import numpy as np
import os
import time
from collections import deque
from torch.utils.tensorboard import SummaryWriter
from replay_buffer.gae_replay_buffer import GaeSampleMemory
from base_agent import PPOBaseAgent
from models.atari_model import AtariNet
import gym
import gym.wrappers

class AtariPPOAgent(PPOBaseAgent):
	def __init__(self, config):
		super(AtariPPOAgent, self).__init__(config)
		### TODO ###
		# initialize env
		# self.env = ???
		self.env = gym.make(config["env_id"], frameskip=1)
		self.env = gym.wrappers.AtariPreprocessing(self.env)
		self.env = gym.wrappers.FrameStack(self.env, 4)
		### TODO ###
		# initialize test_env
		# self.test_env = ???
		self.test_env = gym.make(config["env_id"], frameskip=1, render_mode="rgb_array")
		self.test_env = gym.wrappers.AtariPreprocessing(self.test_env)
		self.test_env = gym.wrappers.FrameStack(self.test_env, num_stack=4)

		self.net = AtariNet(self.env.action_space.n)
		self.net.to(self.device)
		self.lr = config["learning_rate"]
		self.update_count = config["update_ppo_epoch"]
		self.optim = torch.optim.Adam(self.net.parameters(), lr=self.lr)
	
	# 不像是DQN的decide_agent_actions只回傳action, 這邊還要有log_prob, value, entropy -> 因為要給gae算advantage
	def decide_agent_actions(self, observation, eval=False):
		### TODO ###
		# add batch dimension in observation
		# get action, value, logp from net
		
		# if eval:
		# 	with torch.no_grad():
		# 		???, ???, ???, _ = self.net(observation, eval=True)
		# else:
		# 	???, ???, ???, _ = self.net(observation)

		# 這邊要先把observation轉成tensor, 並且加上batch dimension
		obs_np = np.asarray(observation, dtype=np.float32)
		if obs_np.ndim == 3 and obs_np.shape[-1] == 4 and obs_np.shape[0] != 4:
			obs_np = np.moveaxis(obs_np, -1, 0) # [H, W, 4] -> [4, H, W]
		obs_tensor = torch.from_numpy(obs_np).unsqueeze(0).to(self.device)
		
		# vs DQN, 這邊沒有epsilon greedy，因為這個在atari_model中已經實現了-> 有做過sample
		# if eval:
		# 	with torch.no_grad():
		# 		action_t, log_prob_t, value_t, _ = self.net(obs_tensor, eval=True)
				
		# 		action = action_t.cpu().numpy()
		# 		log_prob = log_prob_t.cpu().numpy()
		# 		value = value_t.cpu().numpy()
		# else:
		# 	action_t, log_prob_t, value_t, _ = self.net(obs_tensor)
			
		# 	action   = action_t.detach().cpu().numpy()
		# 	log_prob = log_prob_t.detach().cpu().numpy()
		# 	value    = value_t.detach().cpu().numpy()
        
		# 其實等價於下面這樣，因為理論上PPO是在update的時候才要back_prop，所以都應該要no_grad。
		# 因為在update的時候會在call一次forward，所以到那個時候再去看grad就好。
		with torch.no_grad():
			action_t, log_prob_t, value_t, _ = self.net(obs_tensor, eval=eval)
			action = action_t.cpu().numpy()
			log_prob = log_prob_t.cpu().numpy()
			value = value_t.cpu().numpy()
		# 因為在gae_replay_buffer中會使用到np.concatenate，所以需要把tensor轉換成numpy array。（其實應該也可以在train那邊做）

		return action, log_prob, value

	
	def update(self):
		loss_counter = 0.0001
		total_surrogate_loss = 0
		total_v_loss = 0
		total_entropy = 0
		total_loss = 0
		
		# 1. 從gae_replay_buffer中取出batch
		batches = self.gae_replay_buffer.extract_batch(self.discount_factor_gamma, self.discount_factor_lambda)
		# 2. 得到batch_size
		sample_count = len(batches["action"])
		## 隨機產生0~batch_size-1的整數，然後打亂 -> 作為之後抽樣的index
		batch_index = np.random.permutation(sample_count)
		
		# 3. 根據batch_index，把observation_batch分成batch_size個batch, 但理論上它裡面只有observation_2d。
		# fancy_indexing, 這邊它會把每個batch_index對應都一樣的對應上去，這跟gae_replay_buffer存transitions的時候有關。
		observation_batch = {}
		for key in batches["observation"]:
			observation_batch[key] = batches["observation"][key][batch_index]
		action_batch = batches["action"][batch_index]
		return_batch = batches["return"][batch_index]
		adv_batch = batches["adv"][batch_index]
		v_batch = batches["value"][batch_index]
		logp_pi_batch = batches["logp_pi"][batch_index]

		# PPO會重複使用同一批資料進行多次更新 -> update_count決定要拿這個資料訓練幾次。
		for _ in range(self.update_count):
			# 會在把replay_buffer的資料分成多個mini-batch來訓練
			for start in range(0, sample_count, self.batch_size):
				ob_train_batch = {}
				for key in observation_batch:
					ob_train_batch[key] = observation_batch[key][start:start + self.batch_size]
				ac_train_batch = action_batch[start:start + self.batch_size]
				return_train_batch = return_batch[start:start + self.batch_size]
				adv_train_batch = adv_batch[start:start + self.batch_size]
				v_train_batch = v_batch[start:start + self.batch_size]
				logp_pi_train_batch = logp_pi_batch[start:start + self.batch_size]

				ob_train_batch = torch.from_numpy(ob_train_batch["observation_2d"])
				ob_train_batch = ob_train_batch.to(self.device, dtype=torch.float32)
				ac_train_batch = torch.from_numpy(ac_train_batch)
				ac_train_batch = ac_train_batch.to(self.device, dtype=torch.long)
				adv_train_batch = torch.from_numpy(adv_train_batch)
				adv_train_batch = adv_train_batch.to(self.device, dtype=torch.float32)
				logp_pi_train_batch = torch.from_numpy(logp_pi_train_batch)
				logp_pi_train_batch = logp_pi_train_batch.to(self.device, dtype=torch.float32)
				return_train_batch = torch.from_numpy(return_train_batch)
				return_train_batch = return_train_batch.to(self.device, dtype=torch.float32)

				### TODO ###
				# calculate loss and update network
				# ???, ???, ???, ??? = self.net(...)
				# 把之前的資料丟進net，得到新的logp, value, entropy
				_, logp_new, value_new, entropy = self.net(ob_train_batch, eval=False, a=ac_train_batch)
                # 保險：把 shape 對齊成 [B]
				logp_new = logp_new.view(-1)
				value_new = value_new.view(-1)
				entropy   = entropy.view(-1)
				logp_old = logp_pi_train_batch.view(-1)
				adv = adv_train_batch.view(-1)
				ret = return_train_batch.view(-1)
				# 原本回傳的entropy是[B]因為它作為tensor會導致bach-prop死掉（使得loss變成vector而不是scalar）
				entropy_mean = entropy.mean()

				# calculate policy loss
				# ratio = ???
				ratio = torch.exp(logp_new - logp_old) # 相當於 pi(a|s) / pi_old(a|s), 因為他是取log
				# surrogate_loss = ???
				# 兩個 surrogate：未裁剪 / 裁剪後
				# 關鍵：就是那個 clip function
				surr1 = ratio * adv
				surr2 = torch.clamp(ratio, 1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon) * adv
				# 取負號，因為它要maximize。
				surrogate_loss = -torch.mean(torch.min(surr1, surr2))

				# calculate value loss
				# value_criterion = nn.MSELoss()
				# v_loss = value_criterion(...)
				#value_criterion = nn.MSELoss()
				value_criterion = nn.SmoothL1Loss()
				v_loss = value_criterion(value_new, ret)
				
				# calculate total loss
				# loss = surrogate_loss + self.value_coefficient * v_loss - self.entropy_coefficient * entropy
				loss = surrogate_loss + self.value_coefficient * v_loss - self.entropy_coefficient * entropy_mean
# 反向傳遞與更新
				# update network
				# self.optim.zero_grad()
				# loss.backward()
				# nn.utils.clip_grad_norm_(self.net.parameters(), self.max_gradient_norm)
				# self.optim.step()
				self.optim.zero_grad()
				loss.backward()
				nn.utils.clip_grad_norm_(self.net.parameters(), self.max_gradient_norm)
				self.optim.step()

				# total_surrogate_loss += surrogate_loss.item()
				# total_v_loss += v_loss.item()
				# total_entropy += entropy.item()
				# total_loss += loss.item()
				# loss_counter += 1
				total_surrogate_loss += surrogate_loss.item()
				total_v_loss += v_loss.item()
				total_entropy += entropy_mean.item()
				total_loss += loss.item()
				loss_counter += 1

		self.writer.add_scalar('PPO/Loss', total_loss / loss_counter, self.total_time_step)
		self.writer.add_scalar('PPO/Surrogate Loss', total_surrogate_loss / loss_counter, self.total_time_step)
		self.writer.add_scalar('PPO/Value Loss', total_v_loss / loss_counter, self.total_time_step)
		self.writer.add_scalar('PPO/Entropy', total_entropy / loss_counter, self.total_time_step)
		print(f"Loss: {total_loss / loss_counter}\
			\tSurrogate Loss: {total_surrogate_loss / loss_counter}\
			\tValue Loss: {total_v_loss / loss_counter}\
			\tEntropy: {total_entropy / loss_counter}\
			")
	



