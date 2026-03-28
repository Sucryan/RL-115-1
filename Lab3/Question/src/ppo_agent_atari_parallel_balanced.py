import numpy as np
import torch
import gym
from gym import spaces
from gym.vector import AsyncVectorEnv
import os

from ppo_agent_atari import AtariPPOAgent
from replay_buffer.gae_replay_buffer import GaeSampleMemory


class AtariActionWrapper(gym.Wrapper):
	"""
	將 Agent 的簡化動作映射到環境中有意義的真實動作
	保留 6 個實戰動作：直行、微調左右、快速左右轉向、減速
	"""
	def __init__(self, env, action_map):
		super(AtariActionWrapper, self).__init__(env)
		self.action_map = action_map
		self.action_space = spaces.Discrete(len(self.action_map))

	def step(self, action):
		true_action = self.action_map[action]
		return self.env.step(true_action)


class RewardShapingWrapper(gym.Wrapper):
	"""
	為 Enduro 添加 reward shaping，鼓勵前進與超車
	"""
	def __init__(self, env):
		super(RewardShapingWrapper, self).__init__(env)
		self.prev_score = 0
		
	def reset(self, **kwargs):
		self.prev_score = 0
		return self.env.reset(**kwargs)
	
	def step(self, action):
		obs, reward, terminated, truncated, info = self.env.step(action)
		
		# 原始 reward：每超過一輛車 +1
		# Reward shaping：持續給予小獎勵鼓勵存活
		shaped_reward = reward
		
		# 存活獎勵：每步 +0.01（鼓勵不撞車）
		shaped_reward += 0.01
		
		# 放大原始獎勵（超車）
		if reward > 0:
			shaped_reward += reward * 2  # 超車獎勵從 1 變成 3
		
		return obs, shaped_reward, terminated, truncated, info


def _make_atari_env_balanced(env_id, seed=None, frameskip=1):
	def _thunk():
		env = gym.make(env_id, frameskip=frameskip)
		if seed is not None:
			env.reset(seed=seed)
		
		# 實戰動作空間：保留 6 個有用動作（移除無用的 NOOP）
		# FIRE(直行), RIGHT(微調右), LEFT(微調左), RIGHTFIRE(快速右轉), LEFTFIRE(快速左轉), DOWN(減速)
		action_map = {
			0: 1,  # FIRE - 直行加速
			1: 2,  # RIGHT - 純右轉（精密走位）
			2: 3,  # LEFT - 純左轉（精密走位）
			3: 7,  # RIGHTFIRE - 右轉+加速（快速變道）
			4: 8,  # LEFTFIRE - 左轉+加速（快速變道）
			5: 4,  # DOWN - 減速/煞車（高速閃避）
		}
		env = AtariActionWrapper(env, action_map)
		
		# 添加 reward shaping
		env = RewardShapingWrapper(env)
		
		# 標準預處理
		env = gym.wrappers.AtariPreprocessing(env)
		env = gym.wrappers.FrameStack(env, 4)
		return env
	return _thunk


class AtariPPOAgentParallelBalanced(AtariPPOAgent):
	def __init__(self, config):
		# 先初始化父類別（會建立單環境 test_env）
		super(AtariPPOAgentParallelBalanced, self).__init__(config)
		
		# 並行環境數量
		self.num_envs = int(config.get("num_envs", 8))
		
		# 重建訓練環境為向量環境（帶 action wrapper + reward shaping）
		seed = config.get("seed", None)
		self.envs = AsyncVectorEnv([
			_make_atari_env_balanced(config["env_id"], None if seed is None else seed + i, frameskip=1)
			for i in range(self.num_envs)
		])
		
		# 重建測試環境（也加上簡化 action space，但不加 reward shaping）
		self.test_env = gym.make(config["env_id"], frameskip=1, render_mode=config["mode"])
		action_map = {0: 1, 1: 2, 2: 3, 3: 7, 4: 8, 5: 4}
		self.test_env = AtariActionWrapper(self.test_env, action_map)
		self.test_env = gym.wrappers.AtariPreprocessing(self.test_env)
		self.test_env = gym.wrappers.FrameStack(self.test_env, num_stack=4)
		
		# 重建網路（動作空間從 9 變成 6）
		from models.atari_model import AtariNet
		self.net = AtariNet(self.envs.single_action_space.n)  # 現在是 6 個動作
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



