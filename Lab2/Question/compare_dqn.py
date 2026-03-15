"""
Side-by-Side Comparison: Standard DQN vs. Parallel DQN

This script demonstrates the key differences between the two implementations.
It's for educational purposes to help understand the changes needed for parallelization.
"""

def show_comparison():
    print("=" * 80)
    print("COMPARISON: Standard DQN vs. Parallel DQN (with 4 parallel environments)")
    print("=" * 80)
    print()
    
    print("1. ENVIRONMENT INITIALIZATION")
    print("-" * 80)
    print("Standard DQN:")
    print("""
    self.env = gym.make('ALE/MsPacman-v5', ...)
    self.env = AtariPreprocessing(self.env)
    self.env = FrameStack(self.env, num_stack=4)
    # Result: Single environment
    """)
    
    print("Parallel DQN:")
    print("""
    def make_env():
        env = gym.make('ALE/MsPacman-v5', ...)
        env = AtariPreprocessing(env)
        env = FrameStack(env, num_stack=4)
        return env
    
    self.env = gym.vector.AsyncVectorEnv([make_env for _ in range(4)])
    # Result: 4 parallel environments running in separate processes
    """)
    print()
    
    print("2. OBSERVATION SHAPE")
    print("-" * 80)
    print("Standard DQN:")
    print("    observation.shape = (4, 84, 84)")
    print("    # 4 stacked frames, 84x84 grayscale images")
    print()
    print("Parallel DQN:")
    print("    observations.shape = (4, 4, 84, 84)")
    print("    # Batch of 4 observations, each with 4 stacked frames")
    print()
    
    print("3. ACTION SELECTION")
    print("-" * 80)
    print("Standard DQN:")
    print("""
    def decide_agent_actions(self, observation, epsilon, action_space):
        # observation: (4, 84, 84)
        if random.random() < epsilon:
            action = action_space.sample()  # Single int
        else:
            obs = torch.from_numpy(observation).unsqueeze(0)  # Add batch dim
            q_values = self.behavior_net(obs)
            action = q_values.argmax().item()  # Single int
        return action  # Returns: int (e.g., 2)
    """)
    
    print("Parallel DQN:")
    print("""
    def decide_agent_actions(self, observations, epsilon, action_space):
        # observations: (4, 4, 84, 84)
        batch_size = observations.shape[0]  # 4
        actions = np.zeros(batch_size, dtype=np.int64)
        
        # Vectorized epsilon-greedy
        explore_mask = np.random.random(batch_size) < epsilon
        actions[explore_mask] = action_space.sample()[explore_mask]
        
        # Batch forward pass
        obs = torch.from_numpy(observations[~explore_mask])
        q_values = self.behavior_net(obs)
        actions[~explore_mask] = q_values.argmax(dim=1).cpu().numpy()
        
        return actions  # Returns: array([2, 1, 3, 0])
    """)
    print()
    
    print("4. ENVIRONMENT STEP")
    print("-" * 80)
    print("Standard DQN:")
    print("""
    action = agent.decide_agent_actions(observation, epsilon, env.action_space)
    # action = 2 (single integer)
    
    next_observation, reward, terminate, truncate, info = env.step(action)
    # next_observation: (4, 84, 84)
    # reward: float (e.g., 10.0)
    # terminate: bool (e.g., False)
    # truncate: bool (e.g., False)
    # info: dict
    """)
    
    print("Parallel DQN:")
    print("""
    actions = agent.decide_agent_actions(observations, epsilon, env.action_space)
    # actions = [2, 1, 3, 0] (array of 4 integers)
    
    next_observations, rewards, terminates, truncates, infos = env.step(actions)
    # next_observations: (4, 4, 84, 84) - 4 next states
    # rewards: array([10.0, 0.0, 20.0, -10.0]) - 4 rewards
    # terminates: array([False, True, False, False]) - 4 bools
    # truncates: array([False, False, False, False]) - 4 bools
    # infos: dict with 'final_info' key for terminated episodes
    """)
    print()
    
    print("5. STORING TRANSITIONS")
    print("-" * 80)
    print("Standard DQN:")
    print("""
    # Store single transition
    replay_buffer.append(observation, [action], [reward], next_observation, [terminate])
    """)
    
    print("Parallel DQN:")
    print("""
    # Store transitions from each environment
    for i in range(num_envs):
        replay_buffer.append(
            observations[i],      # (4, 84, 84)
            [actions[i]],         # [int]
            [rewards[i]],         # [float]
            next_observations[i], # (4, 84, 84)
            [int(terminates[i])]  # [int]
        )
    """)
    print()
    
    print("6. EPISODE TERMINATION HANDLING")
    print("-" * 80)
    print("Standard DQN:")
    print("""
    episode_reward = 0
    while True:
        action = agent.decide_agent_actions(observation, epsilon, env.action_space)
        next_observation, reward, terminate, truncate, info = env.step(action)
        
        episode_reward += reward
        
        if terminate or truncate:
            writer.add_scalar('Train/Episode Reward', episode_reward, step)
            break  # End of episode
        
        observation = next_observation
    """)
    
    print("Parallel DQN:")
    print("""
    episode_rewards = np.zeros(num_envs)  # Track reward for each env
    
    while total_steps <= training_steps:
        actions = agent.decide_agent_actions(observations, epsilon, env.action_space)
        next_observations, rewards, terminates, truncates, infos = env.step(actions)
        
        episode_rewards += rewards  # Accumulate for all envs
        
        # Check each environment for termination
        dones = terminates | truncates
        for i in range(num_envs):
            if dones[i]:
                # Log episode reward for environment i
                writer.add_scalar('Train/Episode Reward', episode_rewards[i], step)
                episode_rewards[i] = 0  # Reset this environment's counter
                # Note: environment automatically resets, next_observations[i] is reset state
        
        observations = next_observations
    """)
    print()
    
    print("7. DATA COLLECTION RATE")
    print("-" * 80)
    print("Standard DQN:")
    print("    1 step = 1 transition collected")
    print("    10M steps = 10M transitions")
    print("    Time: ~X hours")
    print()
    print("Parallel DQN (4 envs):")
    print("    1 step = 4 transitions collected")
    print("    10M steps = 40M transitions")
    print("    Time: ~X hours (similar to standard DQN)")
    print("    → 4x more data in same wall-clock time!")
    print()
    
    print("8. NETWORK UPDATE")
    print("-" * 80)
    print("Both Standard and Parallel DQN:")
    print("    # Network update is IDENTICAL")
    print("    # Sample random batch from replay buffer")
    print("    state, action, reward, next_state, done = replay_buffer.sample(batch_size)")
    print("    # Update using standard DQN loss")
    print("    # Note: batch_size (e.g., 32) is independent of num_envs")
    print()
    
    print("=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print()
    print("Key Changes for Parallelization:")
    print("  1. Use gym.vector.AsyncVectorEnv to create parallel environments")
    print("  2. Handle batched observations in action selection")
    print("  3. Iterate through vectorized outputs to store individual transitions")
    print("  4. Track episode statistics separately for each environment")
    print("  5. Handle episode termination for each environment independently")
    print()
    print("Benefits:")
    print("  + ~4x faster data collection (with 4 parallel envs)")
    print("  + Better sample diversity in replay buffer")
    print("  + Better GPU utilization during action selection")
    print()
    print("Trade-offs:")
    print("  - More complex code")
    print("  - Higher memory usage")
    print("  - Slightly more difficult to debug")
    print()
    print("=" * 80)

if __name__ == '__main__':
    show_comparison()

