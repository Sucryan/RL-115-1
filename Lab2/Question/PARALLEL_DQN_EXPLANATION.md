# DQN with Parallelized Rollout - Implementation Guide

## Overview

This document provides a detailed explanation of the DQN with parallelized rollout implementation for MsPacman-v5. The key innovation is using vectorized environments to collect data from multiple parallel environments simultaneously.

## Table of Contents

1. [Key Concepts](#key-concepts)
2. [Implementation Details](#implementation-details)
3. [Code Walkthrough](#code-walkthrough)
4. [Differences from Standard DQN](#differences-from-standard-dqn)
5. [Expected Results](#expected-results)
6. [Troubleshooting](#troubleshooting)

---

## Key Concepts

### What is Parallelized Rollout?

In standard DQN, we interact with a single environment:
```
state = env.reset()
action = agent.decide_action(state)  # Single state
next_state, reward, done, ... = env.step(action)  # Single transition
```

With parallelized rollout, we interact with multiple environments simultaneously:
```
states = vec_env.reset()  # (num_envs, ...)
actions = agent.decide_actions(states)  # Batch of states
next_states, rewards, dones, ... = vec_env.step(actions)  # Batch of transitions
```

### Advantages

1. **Faster Data Collection**: With 4 parallel environments, you collect 4x more transitions per wall-clock time
2. **Better Sample Diversity**: Multiple environments are at different states, providing more diverse experiences
3. **Improved Training Stability**: More diverse samples can lead to more stable learning
4. **GPU Utilization**: Batched action selection better utilizes GPU parallelism

### Disadvantages

1. **Memory Usage**: Running multiple environments requires more RAM
2. **Implementation Complexity**: More complex code for handling vectorized outputs
3. **Debugging Difficulty**: Parallel execution can make debugging harder

---

## Implementation Details

### Part 1: Environment Initialization

**Standard DQN** (single environment):
```python
self.env = gym.make('ALE/MsPacman-v5', ...)
self.env = AtariPreprocessing(self.env)
self.env = FrameStack(self.env, num_stack=4)
```

**Parallelized DQN** (vectorized environments):
```python
def make_env():
    env = gym.make('ALE/MsPacman-v5', ...)
    env = AtariPreprocessing(env)
    env = FrameStack(env, num_stack=4)
    return env

# Create 4 parallel environments
self.env = gym.vector.AsyncVectorEnv([make_env for _ in range(4)])
```

**Key Points**:
- `AsyncVectorEnv`: Runs each environment in a separate process (true parallelism)
- `SyncVectorEnv`: Runs environments sequentially (simpler, more stable, but slower)
- Each environment is independently wrapped with preprocessing and frame stacking
- `env.single_action_space.n` gives the number of actions (same as `action_space.n` for single env)

### Part 2: Batched Action Selection

**Standard DQN**:
```python
def decide_agent_actions(self, observation, epsilon, action_space):
    # observation shape: (4, 84, 84)
    if random.random() < epsilon:
        action = action_space.sample()  # Single action
    else:
        obs_tensor = torch.from_numpy(observation).unsqueeze(0)  # Add batch dim
        q_values = self.behavior_net(obs_tensor)
        action = q_values.argmax().item()
    return action  # Single integer
```

**Parallelized DQN**:
```python
def decide_agent_actions(self, observations, epsilon, action_space):
    # observations shape: (num_envs, 4, 84, 84)
    batch_size = observations.shape[0]
    actions = np.zeros(batch_size, dtype=np.int64)
    
    # Epsilon-greedy for each environment
    random_samples = np.random.random(batch_size)
    explore_mask = random_samples < epsilon
    
    # Random actions for exploration
    if np.any(explore_mask):
        random_actions = action_space.sample()  # Returns (num_envs,) array
        actions[explore_mask] = random_actions[explore_mask]
    
    # Greedy actions for exploitation
    exploit_mask = ~explore_mask
    if np.any(exploit_mask):
        obs_tensor = torch.from_numpy(observations[exploit_mask])  # Already batched
        with torch.no_grad():
            q_values = self.behavior_net(obs_tensor)
        greedy_actions = q_values.argmax(dim=1).cpu().numpy()
        actions[exploit_mask] = greedy_actions
    
    return actions  # Shape: (num_envs,)
```

**Key Points**:
- Input `observations` is already batched: `(num_envs, 4, 84, 84)`
- We perform epsilon-greedy selection independently for each environment
- The network processes multiple observations in one forward pass
- Output `actions` has shape `(num_envs,)` - one action per environment

### Part 3: Updated Training Loop

**Standard DQN**:
```python
observation, info = env.reset()
while True:
    action = agent.decide_agent_actions(observation, epsilon, env.action_space)
    next_observation, reward, terminate, truncate, info = env.step(action)
    
    # Store single transition
    replay_buffer.append(observation, [action], [reward], next_observation, [terminate])
    
    if terminate or truncate:
        writer.add_scalar('Train/Episode Reward', episode_reward, step)
        break
    
    observation = next_observation
```

**Parallelized DQN**:
```python
observations, infos = env.reset()  # (num_envs, 4, 84, 84)
episode_rewards = np.zeros(num_envs)
episode_lengths = np.zeros(num_envs)

while total_steps <= training_steps:
    # Get actions for all environments
    actions = agent.decide_agent_actions(observations, epsilon, env.action_space)
    
    # Step all environments (returns batched outputs)
    next_observations, rewards, terminates, truncates, infos = env.step(actions)
    
    # Store transitions for each environment
    for i in range(num_envs):
        replay_buffer.append(
            observations[i],
            [actions[i]],
            [rewards[i]],
            next_observations[i],
            [int(terminates[i])]
        )
    
    # Update episode statistics
    episode_rewards += rewards
    episode_lengths += 1
    
    # Handle episode termination for each environment
    dones = terminates | truncates
    for i in range(num_envs):
        if dones[i]:
            writer.add_scalar('Train/Episode Reward', episode_rewards[i], step)
            episode_rewards[i] = 0  # Reset for this environment
            episode_lengths[i] = 0
    
    observations = next_observations
    total_steps += 1
```

**Key Points**:
- All outputs from `env.step()` are batched arrays
- We iterate through each environment to store individual transitions
- Episode statistics are tracked separately for each environment
- When an environment terminates, it automatically resets (handled by vectorized env)
- We log each episode completion individually

### Part 4: Handling the `infos` Dictionary

Gymnasium's vectorized environments handle episode termination specially:

```python
# When an environment terminates and auto-resets, the final episode info
# is stored in infos['final_info'][i] for environment i

dones = terminates | truncates
for i in range(num_envs):
    if dones[i]:
        # The observation at this step is already the reset observation
        # The reward/done correspond to the previous episode
        # Log episode statistics
        episode_reward = episode_rewards[i]
        episode_length = episode_lengths[i]
        
        # Optional: Access final info if needed
        # if 'final_info' in infos and infos['final_info'][i] is not None:
        #     final_info = infos['final_info'][i]
        
        # Reset episode statistics for this environment
        episode_rewards[i] = 0
        episode_lengths[i] = 0
```

**Note**: In the current gymnasium version, when an environment terminates:
1. The `next_observation` is the observation from the reset environment
2. The `reward` and `terminate` flags correspond to the previous (terminated) episode
3. Episode statistics are automatically tracked by accumulating rewards until termination

---

## Code Walkthrough

### File Structure

```
Question/
├── dqn_agent_atari_parallel.py    # Parallel DQN agent implementation
├── Pac_DQN_Parallel.py             # Main training script
├── base_agent.py                   # Base agent class (unchanged)
├── models/atari_model.py          # Network architecture (unchanged)
└── replay_buffer/replay_buffer.py # Replay buffer (unchanged)
```

### Running the Code

1. **Training with Parallel DQN**:
```bash
python Pac_DQN_Parallel.py
```

2. **Monitor Training with TensorBoard**:
```bash
tensorboard --logdir=log/DQN_Parallel/MsPacman-v5/
```

3. **Key Hyperparameters to Adjust**:
```python
config = {
    "num_envs": 4,              # Number of parallel environments
    "training_steps": 1e7,      # Total training steps
    "batch_size": 32,           # Batch size for network update
    "update_freq": 4,           # Update network every N steps
    "warmup_steps": 20000,      # Random exploration before training
}
```

---

## Differences from Standard DQN

### 1. Data Collection Speed

**Standard DQN**:
- Collects 1 transition per environment step
- Wall-clock time limited by single environment

**Parallel DQN**:
- Collects N transitions per environment step (N = number of parallel envs)
- Wall-clock time for data collection is ~similar (parallel execution)
- **Result**: ~N times faster data collection

### 2. Training Steps Interpretation

**Standard DQN**:
- 10M steps = 10M transitions collected

**Parallel DQN** (with 4 envs):
- 10M steps = 40M transitions collected
- Each step processes 4 environments

**Important**: When comparing training curves:
- Plot against **total transitions** or **wall-clock time**, not just steps
- Or reduce `training_steps` by factor of N for fair comparison

### 3. Replay Buffer Content

**Standard DQN**:
- Consecutive transitions are highly correlated
- Example: transitions at time t and t+1 are from same trajectory

**Parallel DQN**:
- Transitions are more diverse
- Within a single step, we collect transitions from N different game states
- Better decorrelation of experiences

### 4. GPU Utilization

**Standard DQN**:
- Action selection: Process 1 observation at a time (inefficient)
- Training: Process batch_size observations (efficient)

**Parallel DQN**:
- Action selection: Process N observations at a time (more efficient)
- Training: Process batch_size observations (same as before)

### 5. Episode Statistics

**Standard DQN**:
- One episode completes at a time
- Episode rewards logged sequentially

**Parallel DQN**:
- Multiple episodes can complete at the same step
- Episode rewards logged for each environment independently
- More frequent episode completions in logs

---

## Expected Results

### Training Curve Comparison

When comparing standard DQN vs. parallelized DQN on TensorBoard:

1. **Episode Reward vs. Steps**:
   - Parallel DQN will show more data points (more episodes per step)
   - Should reach similar final performance

2. **Episode Reward vs. Wall-Clock Time**:
   - Parallel DQN should learn faster in real time
   - ~N times speedup in wall-clock time

3. **Sample Efficiency** (reward vs. total transitions):
   - Should be similar between standard and parallel DQN
   - Parallel DQN might be slightly better due to better sample diversity

### What to Report in Your Assignment

1. **Training Curves**:
   - Plot episode reward vs. training steps for both versions
   - Plot episode reward vs. wall-clock time (if possible)
   - Plot episode reward vs. total environment interactions

2. **Final Performance**:
   - Report average reward over last 100 episodes
   - Report best average reward achieved
   - Compare testing results between standard and parallel DQN

3. **Training Efficiency**:
   - Wall-clock time to reach certain performance threshold
   - Total environment interactions to reach threshold
   - GPU/CPU utilization (optional)

4. **Discussion Points**:
   - Speed improvement from parallelization
   - Any differences in learning stability
   - Trade-offs (memory usage, implementation complexity)
   - When parallelization is beneficial vs. not

---

## Troubleshooting

### Common Issues and Solutions

#### 1. Import Error: `gymnasium` vs `gym`

**Problem**: Code uses `gymnasium` but you have `gym` installed, or vice versa.

**Solution**: The code uses `gymnasium` (newer version). Install it:
```bash
pip install gymnasium
pip install "gymnasium[atari]"
pip install "gymnasium[accept-rom-license]"
```

If you must use old `gym`, change imports:
```python
# Change this:
import gymnasium as gym
from gymnasium.wrappers import AtariPreprocessing, FrameStack

# To this:
import gym
from gym.wrappers import AtariPreprocessing, FrameStack
```

#### 2. Shape Mismatch in `decide_agent_actions`

**Problem**: Error about tensor shapes during action selection.

**Solution**: Ensure observations are batched correctly:
```python
# observations should have shape (num_envs, 4, 84, 84)
print(f"Observations shape: {observations.shape}")  # Should print (4, 4, 84, 84)

# When calling decide_agent_actions:
actions = self.decide_agent_actions(observations, epsilon, self.env.action_space)
# actions should have shape (num_envs,)
print(f"Actions shape: {actions.shape}")  # Should print (4,)
```

#### 3. Episode Rewards Not Logging Correctly

**Problem**: Episode rewards are always 0 or incorrect.

**Solution**: Make sure to:
1. Initialize `episode_rewards` array: `episode_rewards = np.zeros(num_envs)`
2. Accumulate rewards: `episode_rewards += rewards` (rewards is a batch)
3. Log before resetting: Log `episode_rewards[i]` when `dones[i]` is True
4. Reset after logging: `episode_rewards[i] = 0`

#### 4. Memory Error with Many Parallel Environments

**Problem**: Out of memory when using many parallel environments.

**Solution**: Reduce `num_envs` or use `SyncVectorEnv` instead:
```python
# Instead of:
self.env = gym.vector.AsyncVectorEnv([make_env for _ in range(num_envs)])

# Use:
self.env = gym.vector.SyncVectorEnv([make_env for _ in range(num_envs)])
```

#### 5. Evaluation Fails with Batched Input

**Problem**: Evaluation code expects single observation but receives batch.

**Solution**: In `evaluate()`, handle single-environment properly:
```python
# Add batch dimension for action selection
observation_batch = np.expand_dims(observation, axis=0)
action = self.decide_agent_actions(observation_batch, epsilon, action_space)[0]
```

Or create a separate single-observation action selection method for evaluation.

---

## Performance Tips

1. **Number of Parallel Environments**:
   - Start with 4-8 for Atari games
   - More isn't always better (diminishing returns, more memory)
   - Balance: training speed vs. memory usage

2. **Batch Size**:
   - Can increase batch size slightly when using parallel envs
   - More data → larger batches can help
   - Try 32, 64, or 128

3. **Update Frequency**:
   - Keep `update_freq` similar to standard DQN
   - Don't update every step (too slow)
   - 4 is a good default

4. **Replay Buffer Size**:
   - Can remain the same as standard DQN
   - Fills up faster with parallel envs
   - Monitor buffer utilization

---

## Summary

**Key Takeaways**:

1. **Parallelized rollout speeds up data collection** by collecting from multiple environments simultaneously

2. **Main code changes**:
   - Use `gym.vector.AsyncVectorEnv` for environment creation
   - Modify action selection to handle batched states
   - Update training loop to iterate through vectorized outputs
   - Track episode statistics separately for each environment

3. **Benefits**: Faster training in wall-clock time, better sample diversity

4. **Trade-offs**: More complex code, higher memory usage

5. **For your assignment**: Generate training curves, compare performance and efficiency, discuss trade-offs

Good luck with your assignment! 🚀

