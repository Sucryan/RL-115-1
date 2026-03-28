import torch
import torch.nn as nn
import numpy as np
from torch.utils.tensorboard import SummaryWriter
from base_agent import DQNBaseAgent
from models.atari_model import AtariNetDQN
import gym
from gym.wrappers import AtariPreprocessing, FrameStack
import random

class AtariDQNAgentParallel(DQNBaseAgent):
	"""
	DQN Agent with Parallelized Rollout for Atari environments.
	
	This agent uses vectorized environments to collect data from multiple
	parallel environments simultaneously, which speeds up data collection.
	"""
	def __init__(self, config):
		super(AtariDQNAgentParallel, self).__init__(config)
		
		# Get number of parallel environments from config
		self.num_envs = config.get("num_envs", 4)
		
		### PART 1: Environment Initialization with Vectorization ###
		# We create a function that returns a single wrapped environment
		# This function will be called num_envs times to create parallel environments
		def make_env():
			"""
			Creates a single Atari environment with all necessary wrappers.
			This function is called multiple times for vectorization.
			"""
			env = gym.make(config["env_id"], frameskip=1, repeat_action_probability=0.25)
			env = AtariPreprocessing(env)
			env = FrameStack(env, num_stack=4)
			return env
		
		
		# 利用多進程來建立環境，和for迴圈一個一個跑不一樣！
		# 直接生4個環境，而且會平行運行，然後前面先把make_env 包起來，然後在這邊就可以for 去生成4個環境
		self.env = gym.vector.AsyncVectorEnv([make_env for _ in range(self.num_envs)])
		
		# Create a single test environment (no vectorization needed for evaluation)
		self.test_env = gym.make(config["env_id"], frameskip=1, render_mode=config["mode"], repeat_action_probability=0.25)
		self.test_env = AtariPreprocessing(self.test_env)
		self.test_env = FrameStack(self.test_env, num_stack=4)
		
		# Initialize behavior network and target network
		# Note: action_space.n gives the number of actions for a single environment
		self.behavior_net = AtariNetDQN(self.env.single_action_space.n)
		self.behavior_net.to(self.device)
		self.target_net = AtariNetDQN(self.env.single_action_space.n)
		self.target_net.to(self.device)
		self.target_net.load_state_dict(self.behavior_net.state_dict())
		
		# Initialize optimizer
		self.lr = config["learning_rate"]
		self.optim = torch.optim.Adam(self.behavior_net.parameters(), lr=self.lr, eps=1.5e-4)
		
	### PART 2: Batched Action Selection ###
	### 這邊的observations是複數，因為有多個環境平行運行。
	def decide_agent_actions(self, observations, epsilon=0.0, action_space=None):
		"""
		Decide actions for a batch of observations from parallel environments.
		
		Args:
			observations: numpy array of shape (num_envs, 4, 84, 84)
			epsilon: exploration rate
			action_space: the action space (vectorized)
		
		Returns:
			actions: numpy array of shape (num_envs,) containing actions for each environment
		"""
		# 先確定batch size
		batch_size = observations.shape[0]
		
		# 先初始化actions array
		actions = np.zeros(batch_size, dtype=np.int64)
		
		# 然後random batch size 個數 -> 每個都會去跟epsilon 比, 比他小的就探索，比他大的就利用
		random_samples = np.random.random(batch_size)
		
		# 然後瞬間用剛剛的random_samples 和 epsilon 來決定哪些要探索，哪些要利用
		explore_mask = random_samples < epsilon
		
		# 然後如果有一個是探索的話，就隨便選一個動作
		if np.any(explore_mask):
			# action_space.sample() for vectorized env returns actions for all envs
			random_actions = action_space.sample()
			# key -> explore_mask 是True的就會被填入random_actions
			actions[explore_mask] = random_actions[explore_mask]
		
		# 抓出哪些是要被利用的(exploit)
		exploit_mask = ~explore_mask
		if np.any(exploit_mask):
			# 把要被利用的observations 轉成tensor -> recall dqn_agent
			# obs_tensor = torch.from_numpy(np.array(observation)).unsqueeze(0).to(self.device)
			obs_tensor = torch.from_numpy(observations[exploit_mask]).to(self.device)
			
			# Get Q-values from behavior network (no gradient needed for inference)
			with torch.no_grad():
				q_values = self.behavior_net(obs_tensor)
			
			# Get the action with highest Q-value for each environment
			greedy_actions = q_values.argmax(dim=1).cpu().numpy()
			actions[exploit_mask] = greedy_actions
		# 注意 actions 是 (num_envs,) 的array -> 因為現在是平行運行
		return actions
	
	def update_behavior_network(self):
		"""
		Sample a minibatch from replay buffer and update the behavior network.
		This is the same as the standard DQN update.
		"""
		# Sample a minibatch of transitions
		state, action, reward, next_state, done = self.replay_buffer.sample(self.batch_size, self.device)
		
		# Get Q(s,a) from behavior network
		all_q_values = self.behavior_net(state)
		q_value = all_q_values.gather(1, action.long())
		
		# Get max_a Q(s',a) from target network
		with torch.no_grad():
			q_next = self.target_net(next_state).max(1)[0]
			# Calculate target Q-value: r + gamma * max_a Q(s',a) * (1 - done)
			q_target = reward + self.gamma * q_next.unsqueeze(1) * (1 - done)
		
		# Calculate MSE loss
		criterion = nn.MSELoss()
		loss = criterion(q_value, q_target)
		
		# Log loss
		self.writer.add_scalar('DQN/Loss', loss.item(), self.total_time_step)
		
		# Update network
		self.optim.zero_grad()
		loss.backward()
		self.optim.step()
	
	### PART 3: Updated Training Loop for Vectorized Environments ###
	def train(self):
		"""
		Main training loop with parallelized rollout.
		Handles vectorized environment outputs and properly logs episodic rewards.
		
		Note: Evaluation logic follows the same pattern as base_agent.py:
		      Evaluate every eval_interval episodes, regardless of which parallel env they come from.
		"""
		episode_idx = 0
		last_eval_episode = 0  # Track the last episode count when we evaluated
		
		
		# 重置所有平行環境
		# infos 如果包含final_info，表示環境已經結束 -> 把數據傳給replay buffer 而且會把環境重置
		observations, infos = self.env.reset()
		
		# Track episode rewards and lengths for each parallel environment
		episode_rewards = np.zeros(self.num_envs)
		episode_lengths = np.zeros(self.num_envs)

		# 不再是while true 了，而是while total_time_step <= training_steps 
		while self.total_time_step <= self.training_steps:
			# 接受一批觀察，決定動作
			if self.total_time_step < self.warmup_steps:
				actions = self.decide_agent_actions(observations, 1.0, self.env.action_space)
			else:
				actions = self.decide_agent_actions(observations, self.epsilon, self.env.action_space)
				self.epsilon_decay()
			
			# 一樣是搜集一批資料，並行執行然後回傳
			next_observations, rewards, terminates, truncates, infos = self.env.step(actions)
			
			# 因為replay buffer和env應該是沒有相依性的，不如說是故意不要有相依性的 -> 打破經驗的時間相關性 
			# 所以我們可以把nums_envs的環境一個一個塞進去，然後排除開頭的nums_envs的值。
			# 只塞tensor -> state, action, reward, next_state, done 
			# -> observations[i], actions[i], rewards[i], next_observations[i], terminates[i]
			for i in range(self.num_envs):
				# 把一整批的數據儲存到replay buffer
				self.replay_buffer.append(
					observations[i],      # state: (4, 84, 84)
					[actions[i]],         # action: scalar wrapped in list
					[rewards[i]],         # reward: scalar wrapped in list
					next_observations[i], # next_state: (4, 84, 84)
					[int(terminates[i])]  # done: boolean wrapped in list
				)
			
			# Update behavior and target networks
			if self.total_time_step >= self.warmup_steps:
				self.update()
			
			# Update episode statistics for each environment
			episode_rewards += rewards
			episode_lengths += 1
			
			# Handle episode termination for each environment
			# In gym's vectorized environments, when an environment terminates,
			# it automatically resets
			dones = terminates | truncates
			
			for i in range(self.num_envs):
				if dones[i]:
					# 這邊在處理寫入tensorboard 
					self.writer.add_scalar('Train/Episode Reward', episode_rewards[i], self.total_time_step)
					self.writer.add_scalar('Train/Episode Len', episode_lengths[i], self.total_time_step)
					
					episode_idx += 1
					print(f"[{self.total_time_step}/{self.training_steps}]  "
					      f"episode: {episode_idx}  "
					      f"episode reward: {episode_rewards[i]:.2f}  "
					      f"episode len: {episode_lengths[i]:.0f}  "
					      f"epsilon: {self.epsilon:.4f}  "
					      f"env_id: {i}")
					
					# Reset episode statistics for this environment
					episode_rewards[i] = 0
					episode_lengths[i] = 0
					
					# Periodic evaluation - same logic as base_agent.py
					# Evaluate every eval_interval episodes (e.g., every 100 episodes)
					if episode_idx % self.eval_interval == 0 and episode_idx != last_eval_episode:
						last_eval_episode = episode_idx
						# Save model checkpoint
						avg_score = self.evaluate()
						self.save(f"{self.writer.log_dir}/model_{self.total_time_step}_{int(avg_score)}.pth")
						self.writer.add_scalar('Evaluate/Episode Reward', avg_score, self.total_time_step)
			
			# Move to next state
			observations = next_observations
			self.total_time_step += 1
	
	def evaluate(self):
		"""
		Evaluate the agent on the test environment.
		Uses a single environment (not vectorized) for evaluation.
		"""
		print("==============================================")
		print("Evaluating...")
		all_rewards = []
		
		for i in range(self.eval_episode):
			observation, info = self.test_env.reset()
			total_reward = 0
			
			while True:
				self.test_env.render()
				
				# Use a simpler action selection for single environment evaluation
				# Convert observation to tensor and add batch dimension
				obs_array = np.array(observation)
				if np.random.random() < self.eval_epsilon:
					action = self.test_env.action_space.sample()
				else:
					obs_tensor = torch.from_numpy(obs_array).unsqueeze(0).to(self.device)
					with torch.no_grad():
						q_values = self.behavior_net(obs_tensor)
					action = q_values.argmax(dim=1).item()
				
				next_observation, reward, terminate, truncate, info = self.test_env.step(action)
				total_reward += reward
				
				if terminate or truncate:
					print(f"episode {i+1} reward: {total_reward}")
					all_rewards.append(total_reward)
					break
				
				observation = next_observation
		
		avg = sum(all_rewards) / self.eval_episode
		print(f"average score: {avg}")
		print("==============================================")
		return avg

