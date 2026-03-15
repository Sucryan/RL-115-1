import os

import numpy as np
import torch
from typing import List

from td3_agent_CarRacing_improved import (
	CarRacingTD3AgentImproved,
)
from environment_wrapper.CarRacingEnv import CarRacingEnvironment
from base_agent import GaussianNoise, OUNoiseGenerator


class CarRacingTD3AgentParallel(CarRacingTD3AgentImproved):
	"""
	擴充版 TD3 Agent：沿用 improved 版本的所有優化，額外支援多環境並行資料蒐集。
	"""
	def __init__(self, config):
		self.num_envs = int(config.get("num_envs", 4))
		super(CarRacingTD3AgentParallel, self).__init__(config)
		# 建立多個訓練環境
		self.envs: List[CarRacingEnvironment] = [
			CarRacingEnvironment(N_frame=4, test=False)
			for _ in range(self.num_envs)
		]
		# 保留單一環境引用供父類別期望的屬性 (action_space / observation_space)
		self.env = self.envs[0]
		# 為每個環境各自建立 exploration noise 產生器
		self.exploration_noises = [self._clone_noise_generator() for _ in range(self.num_envs)]
	def _clone_noise_generator(self):
		"""
		針對目前選用的 noise 型態建立一份獨立拷貝。
		讓多環境能各自持有一個 noise 狀態 (特別對 OU noise 重要)。
		"""
		if isinstance(self.noise, GaussianNoise):
			cloned_noise = GaussianNoise(self.env.action_space.shape[0])
			# 保留原 noise 的統計參數，確保各環境探測行為一致但彼此獨立
			cloned_noise.mu = (
				self.noise.mu.copy() if hasattr(self.noise.mu, "copy") else np.array(self.noise.mu)
			)
			cloned_noise.std = (
				self.noise.std.copy() if hasattr(self.noise.std, "copy") else np.array(self.noise.std)
			)
			return cloned_noise

		if isinstance(self.noise, OUNoiseGenerator):
			return OUNoiseGenerator(
				self.noise.mean.copy(),
				self.noise.std_dev.copy(),
				theta=self.noise.theta,
				dt=self.noise.dt,
			)
		# 若使用者提供其他 noise 型態，回傳 None 以落回純決策
		return None
	@staticmethod
	def _combine_done_flags(terminates: bool, truncates: bool, info: dict) -> int:
		"""
		統一處理 done flag：凡是 episode 被終止或截斷都不再 bootstrap。
		"""
		time_limit_stop = info.get("TimeLimit.truncated", False)
		return int(terminates or truncates or time_limit_stop)
	def _decide_parallel_actions(
		self,
		states: List[np.ndarray],
		sigma: float,
		active_indices: List[int],
	) -> np.ndarray:
		"""
		根據當前 active env 的狀態批次產生動作，沿用改進版 actor 的推論與裁剪邏輯。
		"""
		if not active_indices:
			return np.zeros((0, self.env.action_space.shape[0]), dtype=np.float32)
		state_batch = torch.as_tensor(
			np.asarray([states[i] for i in active_indices]),
			dtype=torch.float32,
			device=self.device,
		)
		with torch.no_grad():
			actions_tensor = self.actor_net(state_batch)
		actions = actions_tensor.cpu().numpy()
		if sigma > 0.0:
			for offset, env_idx in enumerate(active_indices):
				noise_gen = self.exploration_noises[env_idx]
				if noise_gen is not None:
					actions[offset] += np.asarray(noise_gen.generate(), dtype=np.float32) * sigma
				else:
					actions[offset] += np.random.normal(0.0, sigma, size=actions[offset].shape)
		np.clip(actions[:, 0], -1.0, 1.0, out=actions[:, 0])
		np.clip(actions[:, 1], 0.0, 1.0, out=actions[:, 1])
		np.clip(actions[:, 2], 0.0, 0.03, out=actions[:, 2])
		return actions
	def train(self):
		"""
		多環境版訓練流程：同步蒐集 num_envs 組資料並寫入 shared replay buffer。
		保留 improved 版本的 update / 損失函式等核心優化。
		"""
		# 初始化所有環境
		states: List[np.ndarray] = []
		for idx, env in enumerate(self.envs):
			self.exploration_noises[idx].reset() if self.exploration_noises[idx] else None
			state, _ = env.reset()
			states.append(state)
		episode_rewards = np.zeros(self.num_envs, dtype=np.float32)
		episode_lengths = np.zeros(self.num_envs, dtype=np.int32)
		active_indices = list(range(self.num_envs))
		episodes_finished = 0
		while (
			self.total_time_step < self.training_steps
			and episodes_finished < self.total_episode
			and active_indices
		):
			# 決定是否探索：沿用原本基於訓練進度遞減的 sigma 策略
			progress_ratio = episodes_finished / max(self.total_episode, 1)
			sigma = 0.0
			if self.total_time_step >= self.warmup_steps:
				sigma = max(0.1 * (1 - progress_ratio), 0.01)
			# 取得當前要動作的環境索引 (尚未完成的 episode)
			active_indices = [idx for idx in range(self.num_envs) if states[idx] is not None]
			if not active_indices:
				break
			# warmup 階段：直接 random action
			if self.total_time_step < self.warmup_steps:
				actions = np.asarray(
					[self.envs[idx].action_space.sample() for idx in active_indices],
					dtype=np.float32,
				)
			else:
				actions = self._decide_parallel_actions(states, sigma, active_indices)
			# 逐一更新每個 active 環境
			for local_offset, env_idx in enumerate(active_indices):
				env = self.envs[env_idx]
				action = actions[local_offset]
				next_state, reward, terminates, truncates, info = env.step(action)
				done_flag = self._combine_done_flags(terminates, truncates, info)
				self.replay_buffer.append(
					states[env_idx],
					action,
					[reward / 10.0],
					next_state,
					[done_flag],
				)
				if self.total_time_step >= self.warmup_steps:
					self.update()
				self.total_time_step += 1
				episode_rewards[env_idx] += reward
				episode_lengths[env_idx] += 1
				states[env_idx] = next_state
				if done_flag:
					self.writer.add_scalar(
						'Train/Episode Reward',
						episode_rewards[env_idx],
						self.total_time_step,
					)
					print(
						'Step: {}\tEnv: {}\tEpisode: {}\tLength: {:3d}\tTotal reward: {:.2f}'.format(
							self.total_time_step,
							env_idx + 1,
							episodes_finished + 1,
							int(episode_lengths[env_idx]),
							episode_rewards[env_idx],
						)
					)
					episodes_finished += 1
					# 進行評估與儲存模型
					if episodes_finished % self.eval_interval == 0:
						avg_score = self.evaluate()
						self.save(
							os.path.join(
								self.writer.log_dir,
								f"model_{self.total_time_step}_{int(avg_score)}.pth",
							)
						)
						self.writer.add_scalar(
							'Evaluate/Episode Reward',
							avg_score,
							self.total_time_step,
						)
					if episodes_finished >= self.total_episode:
						states[env_idx] = None
						continue
					# 重置環境，開始新的 episode
					self.exploration_noises[env_idx].reset() if self.exploration_noises[env_idx] else None
					next_state, _ = env.reset()
					states[env_idx] = next_state
					episode_rewards[env_idx] = 0.0
					episode_lengths[env_idx] = 0
