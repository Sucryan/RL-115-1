import numpy as np
import torch
import gym
from gym import spaces
from gym.vector import AsyncVectorEnv
import os

from ppo_agent_atari import AtariPPOAgent
from replay_buffer.gae_replay_buffer import GaeSampleMemory


# 【註解】不調整 action space，保留完整動作空間
# class AtariActionWrapper(gym.Wrapper):
# 	"""
# 	將 Agent 的簡化動作映射到環境中有意義的真實動作
# 	Enduro 只需要 3 個動作：直行、左轉、右轉
# 	"""
# 	def __init__(self, env, action_map):
# 		super(AtariActionWrapper, self).__init__(env)
# 		self.action_map = action_map
# 		self.action_space = spaces.Discrete(len(self.action_map))
# 
# 	def step(self, action):
# 		true_action = self.action_map[action]
# 		return self.env.step(true_action)


class RewardShapingWrapper(gym.Wrapper):
	"""
	為 Enduro 添加動態 reward shaping
	前期給予額外獎勵，後期逐漸減少以接近真實 reward
	"""
	def __init__(self, env, shaping_factor=1.0):
		super(RewardShapingWrapper, self).__init__(env)
		self.shaping_factor = shaping_factor
		
	def reset(self, **kwargs):
		return self.env.reset(**kwargs)
	
	def step(self, action):
		obs, reward, terminated, truncated, info = self.env.step(action)
		
		# 動態 reward shaping：0.05 * factor（factor 從 1 遞減到 0）
		# 只在前期給予額外獎勵，避免與 eval 差距過大
		shaped_reward = reward + 0.05 * self.shaping_factor
		
		return obs, shaped_reward, terminated, truncated, info
	
	def update_shaping_factor(self, new_factor):
		"""允許外部動態更新 shaping factor"""
		self.shaping_factor = new_factor


def _make_atari_env_enhanced(env_id, seed=None, frameskip=1):
	def _thunk():
		env = gym.make(env_id, frameskip=frameskip)
		if seed is not None:
			env.reset(seed=seed)
		
		# 【註解】簡化動作空間：只保留有意義的 3 個動作
		# action_map = {0: 1, 1: 7, 2: 8}
		# env = AtariActionWrapper(env, action_map)
		
		# 添加溫和的 reward shaping（+0.05/步）
		env = RewardShapingWrapper(env)
		
		# 標準預處理
		env = gym.wrappers.AtariPreprocessing(env)
		env = gym.wrappers.FrameStack(env, 4)
		return env
	return _thunk


class AtariPPOAgentParallelEnhanced(AtariPPOAgent):
	def __init__(self, config):
		# 先初始化父類別（會建立單環境 test_env）
		super(AtariPPOAgentParallelEnhanced, self).__init__(config)
		
		# 並行環境數量
		self.num_envs = int(config.get("num_envs", 8))
		
		# 重建訓練環境為向量環境（帶溫和 reward shaping）
		seed = config.get("seed", None)
		self.envs = AsyncVectorEnv([
			_make_atari_env_enhanced(config["env_id"], None if seed is None else seed + i, frameskip=1)
			for i in range(self.num_envs)
		])
		
		# 重建測試環境（不加 reward shaping，保持完整 9 動作）
		self.test_env = gym.make(config["env_id"], frameskip=1, render_mode="rgb_array")
		# 【註解】不調整 action space
		# action_map = {0: 1, 1: 7, 2: 8}
		# self.test_env = AtariActionWrapper(self.test_env, action_map)
		self.test_env = gym.wrappers.AtariPreprocessing(self.test_env)
		self.test_env = gym.wrappers.FrameStack(self.test_env, num_stack=4)
		
		# 重建網路（保持完整 9 個動作）
		from models.atari_model import AtariNet
		self.net = AtariNet(self.envs.single_action_space.n)  # 完整 9 個動作
		self.net.to(self.device)
		self.optim = torch.optim.Adam(self.net.parameters(), lr=self.lr)
		
		# 以 num_envs 重設 buffer
		self.gae_replay_buffer = GaeSampleMemory({
			"horizon": config["horizon"],
			"use_return_as_advantage": False,
			"agent_count": self.num_envs,
		})

	def decide_agent_actions(self, observation, eval=False):
		# AsyncVectorEnv + FrameStack 回傳 [B,4,84,84] 或單環境 [4,84,84]
		obs_np = np.asarray(observation, dtype=np.float32)
		if obs_np.ndim == 3:
			obs_np = obs_np[None, ...]
		obs_tensor = torch.from_numpy(obs_np).to(self.device)
		with torch.no_grad():
			action_t, log_prob_t, value_t, _ = self.net(obs_tensor, eval=eval)
		action = action_t.cpu().numpy()
		log_prob = log_prob_t.cpu().numpy()
		value = value_t.cpu().numpy()
		return action, log_prob, value

	def update(self):
		"""
		Override 父類別的 update 方法
		改用 SmoothL1Loss 並實作動態 entropy coefficient
		"""
		import torch.nn as nn
		
		# 動態 entropy coefficient：從 0.03 線性遞減到 0.001
		progress = self.total_time_step / self.training_steps
		current_entropy_coef = 0.03 * (1 - progress) + 0.001 * progress
		
		loss_counter = 0.0001
		total_surrogate_loss = 0
		total_v_loss = 0
		total_entropy = 0
		total_loss = 0
		
		batches = self.gae_replay_buffer.extract_batch(self.discount_factor_gamma, self.discount_factor_lambda)
		sample_count = len(batches["action"])
		batch_index = np.random.permutation(sample_count)
		
		observation_batch = {}
		for key in batches["observation"]:
			observation_batch[key] = batches["observation"][key][batch_index]
		action_batch = batches["action"][batch_index]
		return_batch = batches["return"][batch_index]
		adv_batch = batches["adv"][batch_index]
		v_batch = batches["value"][batch_index]
		logp_pi_batch = batches["logp_pi"][batch_index]

		for _ in range(self.update_count):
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

				_, logp_new, value_new, entropy = self.net(ob_train_batch, eval=False, a=ac_train_batch)
				logp_new = logp_new.view(-1)
				value_new = value_new.view(-1)
				entropy = entropy.view(-1)
				logp_old = logp_pi_train_batch.view(-1)
				adv = adv_train_batch.view(-1)
				ret = return_train_batch.view(-1)
				entropy_mean = entropy.mean()

				# Policy loss (不變)
				ratio = torch.exp(logp_new - logp_old)
				surr1 = ratio * adv
				surr2 = torch.clamp(ratio, 1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon) * adv
				surrogate_loss = -torch.mean(torch.min(surr1, surr2))

				# Value loss：改用 SmoothL1Loss（更穩定）
				value_criterion = nn.SmoothL1Loss()
				v_loss = value_criterion(value_new, ret)
				
				# Total loss：使用動態 entropy coefficient
				loss = surrogate_loss + self.value_coefficient * v_loss - current_entropy_coef * entropy_mean

				self.optim.zero_grad()
				loss.backward()
				nn.utils.clip_grad_norm_(self.net.parameters(), self.max_gradient_norm)
				self.optim.step()

				total_surrogate_loss += surrogate_loss.item()
				total_v_loss += v_loss.item()
				total_entropy += entropy_mean.item()
				total_loss += loss.item()
				loss_counter += 1

		self.writer.add_scalar('PPO/Loss', total_loss / loss_counter, self.total_time_step)
		self.writer.add_scalar('PPO/Surrogate Loss', total_surrogate_loss / loss_counter, self.total_time_step)
		self.writer.add_scalar('PPO/Value Loss', total_v_loss / loss_counter, self.total_time_step)
		self.writer.add_scalar('PPO/Entropy', total_entropy / loss_counter, self.total_time_step)
		self.writer.add_scalar('PPO/Entropy Coefficient', current_entropy_coef, self.total_time_step)
		print(f"Loss: {total_loss / loss_counter:.4f}\
			\tSurrogate: {total_surrogate_loss / loss_counter:.4f}\
			\tValue: {total_v_loss / loss_counter:.4f}\
			\tEntropy: {total_entropy / loss_counter:.4f}\
			\tEntropy Coef: {current_entropy_coef:.4f}\
			")

	def train(self):
		episode_idx = 0
		episode_reward = np.zeros(self.num_envs, dtype=np.float32)
		episode_len = np.zeros(self.num_envs, dtype=np.int64)
		reset_out = self.envs.reset()
		if isinstance(reset_out, tuple):
			observation, _ = reset_out
		else:
			observation = reset_out
		
		while self.total_time_step <= self.training_steps:
			action, log_prob, value = self.decide_agent_actions(observation)
			action = action.astype(np.int64).reshape(-1)
			step_out = self.envs.step(action)
			
			if len(step_out) == 5:
				next_observation, reward, terminated, truncated, info = step_out
				done = np.logical_or(terminated, truncated)
			else:
				next_observation, reward, done, info = step_out
			
			# AsyncVectorEnv + FrameStack 回傳的觀測已經是 [B, 4, 84, 84] 格式
			for i in range(self.num_envs):
				obs_i = observation[i]
				a_i = int(action[i])
				r_i = float(reward[i])
				v_i = float(value[i])
				lp_i = float(log_prob[i])
				d_i = bool(done[i])
				self.gae_replay_buffer.append(i, {
					"observation": {"observation_2d": obs_i.astype(np.float32)},
					"action": np.asarray([a_i], dtype=np.int64),
					"reward": np.asarray([r_i], dtype=np.float32),
					"value": np.asarray([v_i], dtype=np.float32),
					"logp_pi": np.asarray([lp_i], dtype=np.float32),
					"done": np.asarray([d_i], dtype=np.bool_),
				})
			
			if len(self.gae_replay_buffer) >= self.update_sample_count:
				self.update()
				self.gae_replay_buffer.clear_buffer()
			
			episode_reward += reward.astype(np.float32)
			episode_len += 1
			
			for i in range(self.num_envs):
				if done[i]:
					episode_idx += 1
					self.writer.add_scalar('Train/Episode Reward', float(episode_reward[i]), self.total_time_step)
					self.writer.add_scalar('Train/Episode Len', int(episode_len[i]), self.total_time_step)
					print(f"[{len(self.gae_replay_buffer)}/{self.update_sample_count}][{self.total_time_step}/{self.training_steps}]  episode: {episode_idx}  episode reward: {episode_reward[i]:.1f}  episode len: {episode_len[i]}")
					episode_reward[i] = 0.0
					episode_len[i] = 0
					
					if episode_idx > 0 and self.eval_interval > 0 and episode_idx % self.eval_interval == 0:
						avg_score = self.evaluate()
						self.save(os.path.join(self.writer.log_dir, f"model_{self.total_time_step}_{int(avg_score)}.pth"))
						self.writer.add_scalar('Evaluate/Episode Reward', avg_score, self.total_time_step)
			
			self.total_time_step += self.num_envs
			observation = next_observation



