"""
Testing Script for DQN with Parallelized Rollout

This script allows you to:
1. Test a trained parallel DQN model
2. Record videos of gameplay
3. Evaluate performance over multiple episodes

Usage:
    python test_parallel_dqn.py --model_path log/DQN_Parallel/MsPacman-v5/model_XXX.pth
"""

import torch
import numpy as np
import gym
from gym.wrappers import AtariPreprocessing, FrameStack
from models.atari_model import AtariNetDQN
import argparse
import os

class ParallelDQNTester:
    def __init__(self, model_path, env_id='ALE/MsPacman-v5', device='cuda'):
        """
        Initialize the tester.
        
        Args:
            model_path: Path to the trained model checkpoint
            env_id: Gymnasium environment ID
            device: 'cuda' or 'cpu'
        """
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        
        # Create test environment
        self.env = gym.make(env_id, frameskip=1, render_mode='human', repeat_action_probability=0.25)
        self.env = AtariPreprocessing(self.env)
        self.env = FrameStack(self.env, num_stack=4)
        
        # Load model
        self.model = AtariNetDQN(self.env.action_space.n)
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.to(self.device)
        self.model.eval()
        
        print(f"Model loaded from: {model_path}")
        print(f"Environment: {env_id}")
        print(f"Action space: {self.env.action_space.n} actions")
    
    def select_action(self, observation, epsilon=0.01):
        """
        Select action using the trained model.
        
        Args:
            observation: Environment observation
            epsilon: Exploration rate (small value for testing)
        
        Returns:
            action: Selected action
        """
        if np.random.random() < epsilon:
            return self.env.action_space.sample()
        
        # Add batch dimension and convert to tensor
        obs_tensor = torch.from_numpy(np.array(observation)).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            q_values = self.model(obs_tensor)
        
        action = q_values.argmax(dim=1).item()
        return action
    
    def test_single_episode(self, epsilon=0.01, render=True):
        """
        Test the model on a single episode.
        
        Args:
            epsilon: Exploration rate
            render: Whether to render the environment
        
        Returns:
            total_reward: Total reward obtained in the episode
            episode_length: Number of steps in the episode
        """
        observation, info = self.env.reset()
        total_reward = 0
        episode_length = 0
        
        while True:
            if render:
                self.env.render()
            
            action = self.select_action(observation, epsilon)
            next_observation, reward, terminate, truncate, info = self.env.step(action)
            
            total_reward += reward
            episode_length += 1
            
            if terminate or truncate:
                break
            
            observation = next_observation
        
        return total_reward, episode_length
    
    def test_multiple_episodes(self, num_episodes=10, epsilon=0.01):
        """
        Test the model over multiple episodes.
        
        Args:
            num_episodes: Number of episodes to test
            epsilon: Exploration rate
        
        Returns:
            results: Dictionary with test statistics
        """
        print("=" * 60)
        print(f"Testing over {num_episodes} episodes...")
        print("=" * 60)
        
        all_rewards = []
        all_lengths = []
        
        for i in range(num_episodes):
            reward, length = self.test_single_episode(epsilon=epsilon, render=True)
            all_rewards.append(reward)
            all_lengths.append(length)
            
            print(f"Episode {i+1}/{num_episodes}: Reward = {reward:.2f}, Length = {length}")
        
        results = {
            'mean_reward': np.mean(all_rewards),
            'std_reward': np.std(all_rewards),
            'min_reward': np.min(all_rewards),
            'max_reward': np.max(all_rewards),
            'mean_length': np.mean(all_lengths),
            'all_rewards': all_rewards,
            'all_lengths': all_lengths
        }
        
        print("=" * 60)
        print("Test Results:")
        print(f"  Mean Reward: {results['mean_reward']:.2f} ± {results['std_reward']:.2f}")
        print(f"  Min Reward: {results['min_reward']:.2f}")
        print(f"  Max Reward: {results['max_reward']:.2f}")
        print(f"  Mean Episode Length: {results['mean_length']:.2f}")
        print("=" * 60)
        
        return results
    
    def close(self):
        """Close the environment."""
        self.env.close()


def record_video_episodes(model_path, env_id='ALE/MsPacman-v5', num_episodes=3, 
                          output_dir='videos', epsilon=0.01, device='cuda'):
    """
    Record video of the agent playing.
    
    Note: Video recording requires gym[other] or additional video recording libraries.
    This function will attempt to use gym's video recording if available.
    
    Args:
        model_path: Path to the trained model
        env_id: Environment ID
        num_episodes: Number of episodes to record
        output_dir: Directory to save videos
        epsilon: Exploration rate
        device: Device to use
    """
    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    
    # Create environment with video recording
    os.makedirs(output_dir, exist_ok=True)
    
    env = gym.make(env_id, frameskip=1, render_mode='rgb_array', repeat_action_probability=0.25)
    
    # Try to use video recording wrapper if available
    try:
        from gym.wrappers import RecordVideo
        env = RecordVideo(env, output_dir, episode_trigger=lambda x: True)
        print("Video recording enabled")
    except ImportError:
        print("Warning: RecordVideo not available. Install gym[other] for video recording.")
        print("Continuing without video recording...")
    
    env = AtariPreprocessing(env)
    env = FrameStack(env, num_stack=4)
    
    # Load model
    model = AtariNetDQN(env.action_space.n)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    
    print(f"Running {num_episodes} episodes (saving to {output_dir} if video enabled)...")
    
    for episode in range(num_episodes):
        observation, info = env.reset()
        total_reward = 0
        steps = 0
        
        while True:
            # Select action
            if np.random.random() < epsilon:
                action = env.action_space.sample()
            else:
                obs_tensor = torch.from_numpy(np.array(observation)).unsqueeze(0).to(device)
                with torch.no_grad():
                    q_values = model(obs_tensor)
                action = q_values.argmax(dim=1).item()
            
            observation, reward, terminate, truncate, info = env.step(action)
            total_reward += reward
            steps += 1
            
            if terminate or truncate:
                print(f"Episode {episode+1}/{num_episodes}: Reward = {total_reward:.2f}, Steps = {steps}")
                break
    
    env.close()
    print(f"Done! Check {output_dir} for videos (if recording was enabled)")


def main():
    parser = argparse.ArgumentParser(description='Test DQN with Parallelized Rollout')
    parser.add_argument('--model_path', type=str, required=True,
                        help='Path to the trained model checkpoint')
    parser.add_argument('--env_id', type=str, default='ALE/MsPacman-v5',
                        help='Gymnasium environment ID')
    parser.add_argument('--num_episodes', type=int, default=10,
                        help='Number of episodes to test')
    parser.add_argument('--epsilon', type=float, default=0.01,
                        help='Exploration rate during testing')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device to use (cuda or cpu)')
    parser.add_argument('--record_video', action='store_true',
                        help='Record videos of gameplay')
    parser.add_argument('--video_dir', type=str, default='videos/parallel_dqn',
                        help='Directory to save videos')
    
    args = parser.parse_args()
    
    if args.record_video:
        # Record videos
        record_video_episodes(
            model_path=args.model_path,
            env_id=args.env_id,
            num_episodes=args.num_episodes,
            output_dir=args.video_dir,
            epsilon=args.epsilon,
            device=args.device
        )
    else:
        # Test and display results
        tester = ParallelDQNTester(
            model_path=args.model_path,
            env_id=args.env_id,
            device=args.device
        )
        
        results = tester.test_multiple_episodes(
            num_episodes=args.num_episodes,
            epsilon=args.epsilon
        )
        
        tester.close()


if __name__ == '__main__':
    main()

