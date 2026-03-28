import numpy as np
import torch
import gym
from gym.vector import AsyncVectorEnv
import os

from ppo_agent_atari import AtariPPOAgent
from replay_buffer.gae_replay_buffer import GaeSampleMemory


def _make_atari_env(env_id, seed=None, frameskip=1):
	def _thunk():
		env = gym.make(env_id, frameskip=frameskip)
		if seed is not None:
			env.reset(seed=seed)
		env = gym.wrappers.AtariPreprocessing(env)
		env = gym.wrappers.FrameStack(env, 4)
		return env
	return _thunk


class AtariPPOAgentParallel(AtariPPOAgent):
	def __init__(self, config):
		# 初始化父類別以建立 net/optim/test_env/writer 等
		super(AtariPPOAgentParallel, self).__init__(config)
		# 並行環境數量
		self.num_envs = int(config.get("num_envs", 8))
		# 以向量環境進行資料蒐集；保留父類別的單環境與 test_env，不在平行版使用 self.env
		seed = config.get("seed", None)
		self.envs = AsyncVectorEnv([
			_make_atari_env(config["env_id"], None if seed is None else seed + i, frameskip=1)
			for i in range(self.num_envs)
		])
		# 以 num_envs 重設 buffer，確保每個子環境獨立 path
		self.gae_replay_buffer = GaeSampleMemory({
			"horizon": config["horizon"],
			"use_return_as_advantage": False,
			"agent_count": self.num_envs,
		})

	def decide_agent_actions(self, observation, eval=False):
		# AsyncVectorEnv + FrameStack 回傳 [B,4,84,84] 或單環境 [4,84,84]
		# 單環境評估時可能是 LazyFrame，需要轉成 numpy
		obs_np = np.asarray(observation, dtype=np.float32)
		# 如果是單環境 [4,84,84]，加上 batch 維度
		if obs_np.ndim == 3:
			obs_np = obs_np[None, ...]  # [4,84,84] -> [1,4,84,84]
		# 向量環境已經是 [B,4,84,84]，無需處理
		obs_tensor = torch.from_numpy(obs_np).to(self.device)
		with torch.no_grad():
			action_t, log_prob_t, value_t, _ = self.net(obs_tensor, eval=eval)
		action = action_t.cpu().numpy()
		log_prob = log_prob_t.cpu().numpy()
		value = value_t.cpu().numpy()
		return action, log_prob, value

	def train(self):
		episode_idx = 0
		# 各子環境的回合統計
		episode_reward = np.zeros(self.num_envs, dtype=np.float32)
		episode_len = np.zeros(self.num_envs, dtype=np.int64)
		# reset
		reset_out = self.envs.reset()
		if isinstance(reset_out, tuple):
			observation, _ = reset_out
		else:
			observation = reset_out
		while self.total_time_step <= self.training_steps:
			# 批次動作
			action, log_prob, value = self.decide_agent_actions(observation)
			action = action.astype(np.int64).reshape(-1)
			step_out = self.envs.step(action)
			if len(step_out) == 5:
				next_observation, reward, terminated, truncated, info = step_out
				done = np.logical_or(terminated, truncated)
			else:
				next_observation, reward, done, info = step_out
			# 向量環境在 done 時會回傳下一步可用觀測；後續直接使用 next_observation
			# AsyncVectorEnv + FrameStack 回傳的觀測已經是 [B, 4, 84, 84] 格式，無需轉換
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
			# 更新門檻
			if len(self.gae_replay_buffer) >= self.update_sample_count:
				self.update()
				self.gae_replay_buffer.clear_buffer()
			# 統計每個子環境的回合
			episode_reward += reward.astype(np.float32)
			episode_len += 1
			for i in range(self.num_envs):
				if done[i]:
					episode_idx += 1
					self.writer.add_scalar('Train/Episode Reward', float(episode_reward[i]), self.total_time_step)
					self.writer.add_scalar('Train/Episode Len', int(episode_len[i]), self.total_time_step)
					print(f"[{len(self.gae_replay_buffer)}/{self.update_sample_count}][{self.total_time_step}/{self.training_steps}]  episode: {episode_idx}  episode reward: {episode_reward[i]}  episode len: {episode_len[i]}")
					episode_reward[i] = 0.0
					episode_len[i] = 0
					# 週期性評估與存檔（僅在 episode 完成時檢查）
					if episode_idx > 0 and self.eval_interval > 0 and episode_idx % self.eval_interval == 0:
						avg_score = self.evaluate()
						self.save(os.path.join(self.writer.log_dir, f"model_{self.total_time_step}_{int(avg_score)}.pth"))
						self.writer.add_scalar('Evaluate/Episode Reward', avg_score, self.total_time_step)
			# 時間步數一次加上並行數量
			self.total_time_step += self.num_envs
			# 前進
			observation = next_observation


