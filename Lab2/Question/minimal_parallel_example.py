"""
Minimal Example: Understanding Vectorized Environments

This script demonstrates the core concepts of vectorized environments
in a simple, easy-to-understand way. Run this to see how parallel
environments work before diving into the full DQN implementation.

Usage:
    python minimal_parallel_example.py
"""

import gymnasium as gym
import numpy as np

def example_1_single_environment():
    """
    Example 1: Standard (single) environment
    """
    print("=" * 70)
    print("EXAMPLE 1: Single Environment")
    print("=" * 70)
    
    # Create a single environment
    env = gym.make('CartPole-v1')
    
    print(f"Action space: {env.action_space}")
    print(f"Observation space: {env.observation_space}")
    
    # Reset environment
    observation, info = env.reset()
    print(f"\nAfter reset:")
    print(f"  observation shape: {observation.shape}")
    print(f"  observation: {observation}")
    
    # Take an action
    action = env.action_space.sample()
    print(f"\nTaking action: {action}")
    
    next_observation, reward, terminate, truncate, info = env.step(action)
    print(f"  next_observation shape: {next_observation.shape}")
    print(f"  reward: {reward}")
    print(f"  terminate: {terminate}")
    
    env.close()
    print()


def example_2_vectorized_environment():
    """
    Example 2: Vectorized environment (4 parallel environments)
    """
    print("=" * 70)
    print("EXAMPLE 2: Vectorized Environment (4 parallel)")
    print("=" * 70)
    
    # Create 4 parallel environments
    num_envs = 4
    env = gym.vector.make('CartPole-v1', num_envs=num_envs)
    
    print(f"Number of environments: {num_envs}")
    print(f"Action space: {env.single_action_space}")
    print(f"Observation space: {env.single_observation_space}")
    
    # Reset all environments
    observations, infos = env.reset()
    print(f"\nAfter reset:")
    print(f"  observations shape: {observations.shape}")
    print(f"  observations:\n{observations}")
    
    # Take actions in all environments
    actions = env.action_space.sample()
    print(f"\nTaking actions: {actions}")
    
    next_observations, rewards, terminates, truncates, infos = env.step(actions)
    print(f"  next_observations shape: {next_observations.shape}")
    print(f"  rewards: {rewards}")
    print(f"  terminates: {terminates}")
    
    env.close()
    print()


def example_3_action_selection():
    """
    Example 3: Batched action selection (simulate what agent does)
    """
    print("=" * 70)
    print("EXAMPLE 3: Batched Action Selection")
    print("=" * 70)
    
    num_envs = 4
    num_actions = 2  # CartPole has 2 actions (left/right)
    
    # Simulate observations from 4 environments
    observations = np.random.randn(num_envs, 4)  # CartPole observation dim = 4
    print(f"Observations from {num_envs} environments:")
    print(f"  shape: {observations.shape}")
    print(f"  data:\n{observations}\n")
    
    # Simulate epsilon-greedy action selection
    epsilon = 0.5
    print(f"Epsilon-greedy with epsilon={epsilon}:")
    
    # Generate random values for each environment
    random_values = np.random.random(num_envs)
    print(f"  random values: {random_values}")
    
    # Determine which environments should explore
    explore_mask = random_values < epsilon
    print(f"  explore mask: {explore_mask}")
    
    # Initialize actions
    actions = np.zeros(num_envs, dtype=np.int64)
    
    # Random actions for exploration
    random_actions = np.random.randint(0, num_actions, size=num_envs)
    actions[explore_mask] = random_actions[explore_mask]
    print(f"  random actions: {random_actions}")
    print(f"  actions after exploration: {actions}")
    
    # Greedy actions for exploitation (simulate using Q-values)
    # In real implementation, this would be: q_values = network(observations)
    q_values = np.random.randn(num_envs, num_actions)
    greedy_actions = q_values.argmax(axis=1)
    actions[~explore_mask] = greedy_actions[~explore_mask]
    print(f"  greedy actions: {greedy_actions}")
    print(f"  final actions: {actions}")
    print()


def example_4_episode_tracking():
    """
    Example 4: Tracking episodes in parallel environments
    """
    print("=" * 70)
    print("EXAMPLE 4: Episode Tracking in Parallel Environments")
    print("=" * 70)
    
    num_envs = 4
    env = gym.vector.make('CartPole-v1', num_envs=num_envs)
    
    # Initialize episode statistics
    episode_rewards = np.zeros(num_envs)
    episode_lengths = np.zeros(num_envs)
    episode_count = 0
    
    observations, infos = env.reset()
    
    print("Running 50 steps with 4 parallel environments...\n")
    
    for step in range(50):
        # Random actions
        actions = env.action_space.sample()
        
        # Step environments
        next_observations, rewards, terminates, truncates, infos = env.step(actions)
        
        # Update episode statistics
        episode_rewards += rewards
        episode_lengths += 1
        
        # Check for episode termination
        dones = terminates | truncates
        
        for i in range(num_envs):
            if dones[i]:
                episode_count += 1
                print(f"Step {step:3d} | Env {i} | Episode {episode_count:2d} completed | "
                      f"Reward: {episode_rewards[i]:6.1f} | Length: {episode_lengths[i]:4.0f}")
                
                # Reset episode statistics for this environment
                episode_rewards[i] = 0
                episode_lengths[i] = 0
                # Note: environment automatically resets
        
        observations = next_observations
    
    env.close()
    print(f"\nTotal episodes completed: {episode_count}")
    print()


def example_5_data_collection_speed():
    """
    Example 5: Compare data collection speed
    """
    print("=" * 70)
    print("EXAMPLE 5: Data Collection Speed Comparison")
    print("=" * 70)
    
    import time
    
    # Single environment
    print("Single environment:")
    env_single = gym.make('CartPole-v1')
    observations, info = env_single.reset()
    
    start_time = time.time()
    transitions = 0
    for _ in range(100):
        action = env_single.action_space.sample()
        next_observation, reward, terminate, truncate, info = env_single.step(action)
        transitions += 1
        if terminate or truncate:
            observations, info = env_single.reset()
        observations = next_observation
    single_time = time.time() - start_time
    env_single.close()
    
    print(f"  Time: {single_time:.4f} seconds")
    print(f"  Transitions: {transitions}")
    print(f"  Transitions/sec: {transitions/single_time:.2f}")
    
    # Vectorized environment (4 parallel)
    print("\nVectorized environment (4 parallel):")
    num_envs = 4
    env_vec = gym.vector.make('CartPole-v1', num_envs=num_envs)
    observations, infos = env_vec.reset()
    
    start_time = time.time()
    transitions = 0
    for _ in range(100):
        actions = env_vec.action_space.sample()
        next_observations, rewards, terminates, truncates, infos = env_vec.step(actions)
        transitions += num_envs  # We collect num_envs transitions per step
        observations = next_observations
    vec_time = time.time() - start_time
    env_vec.close()
    
    print(f"  Time: {vec_time:.4f} seconds")
    print(f"  Transitions: {transitions}")
    print(f"  Transitions/sec: {transitions/vec_time:.2f}")
    
    print(f"\nSpeedup: {(transitions/vec_time) / (transitions/single_time):.2f}x")
    print()


def main():
    """
    Run all examples
    """
    print("\n" + "=" * 70)
    print("MINIMAL PARALLEL ENVIRONMENT EXAMPLES")
    print("Understanding Vectorized Environments for DQN")
    print("=" * 70 + "\n")
    
    try:
        example_1_single_environment()
        input("Press Enter to continue to Example 2...")
        
        example_2_vectorized_environment()
        input("Press Enter to continue to Example 3...")
        
        example_3_action_selection()
        input("Press Enter to continue to Example 4...")
        
        example_4_episode_tracking()
        input("Press Enter to continue to Example 5...")
        
        example_5_data_collection_speed()
        
        print("=" * 70)
        print("All examples completed!")
        print("=" * 70)
        print("\nKey Takeaways:")
        print("1. Vectorized envs return batched outputs (observations, rewards, etc.)")
        print("2. Action selection must handle batches of observations")
        print("3. Each environment in the batch needs separate episode tracking")
        print("4. Parallel environments provide significant speedup in data collection")
        print("5. The complexity is in handling batches, not in the core RL algorithm")
        print("\nNow you're ready to understand the full DQN implementation!")
        print("=" * 70 + "\n")
        
    except KeyboardInterrupt:
        print("\n\nExamples interrupted by user.")
    except Exception as e:
        print(f"\n\nError running examples: {e}")
        print("Make sure gymnasium is installed: pip install gymnasium")


if __name__ == '__main__':
    main()

