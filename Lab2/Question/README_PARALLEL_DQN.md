# DQN with Parallelized Rollout - Assignment Guide

This guide provides complete instructions for implementing, training, and evaluating DQN with parallelized rollout for MsPacman-v5.

## 📋 Table of Contents

- [Overview](#overview)
- [Files Created](#files-created)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Step-by-Step Guide](#step-by-step-guide)
- [Understanding the Code](#understanding-the-code)
- [Assignment Deliverables](#assignment-deliverables)
- [Troubleshooting](#troubleshooting)

---

## 🎯 Overview

This implementation demonstrates how to use **vectorized environments** to parallelize data collection in Deep Q-Network (DQN) training. Instead of collecting experiences from a single environment, we collect from multiple environments simultaneously, leading to faster training in wall-clock time.

### Key Benefits
- ⚡ **4x faster data collection** (with 4 parallel environments)
- 🎲 **Better sample diversity** in replay buffer
- 💻 **Better GPU utilization** during action selection
- 📊 **Same final performance** as standard DQN

---

## 📁 Files Created

Here are the new files created for this implementation:

1. **`dqn_agent_atari_parallel.py`** - Main implementation of parallel DQN agent
2. **`Pac_DQN_Parallel.py`** - Training script for MsPacman-v5
3. **`test_parallel_dqn.py`** - Testing and evaluation script
4. **`compare_dqn.py`** - Side-by-side comparison of standard vs. parallel DQN
5. **`PARALLEL_DQN_EXPLANATION.md`** - Detailed technical documentation
6. **`README_PARALLEL_DQN.md`** - This file

### Existing Files (No Changes Needed)
- `base_agent.py` - Base agent class
- `models/atari_model.py` - Neural network architecture
- `replay_buffer/replay_buffer.py` - Experience replay buffer

---

## 🔧 Installation

### 1. Install Required Packages

```bash
# Install gymnasium (newer version of gym)
pip install gymnasium

# Install Atari environments and accept ROM license
pip install "gymnasium[atari]"
pip install "gymnasium[accept-rom-license]"

# Install PyTorch (if not already installed)
pip install torch torchvision

# Install TensorBoard for logging
pip install tensorboard

# Install additional dependencies
pip install numpy
```

### 2. Verify Installation

```bash
python -c "import gymnasium; import torch; print('Installation successful!')"
```

---

## 🚀 Quick Start

### 1. Train Parallel DQN

```bash
# Train with default settings (4 parallel environments)
python Pac_DQN_Parallel.py
```

### 2. Monitor Training

Open a new terminal and start TensorBoard:

```bash
tensorboard --logdir=log/DQN_Parallel/MsPacman-v5/
```

Then open your browser to `http://localhost:6006`

### 3. Test Trained Model

```bash
# Test the trained model
python test_parallel_dqn.py --model_path log/DQN_Parallel/MsPacman-v5/model_XXXX.pth --num_episodes 10

# Record video of gameplay
python test_parallel_dqn.py --model_path log/DQN_Parallel/MsPacman-v5/model_XXXX.pth --record_video --num_episodes 3
```

### 4. Compare Implementations

```bash
# See side-by-side comparison
python compare_dqn.py
```

---

## 📖 Step-by-Step Guide

### Step 1: Understand the Base Implementation

First, familiarize yourself with the existing DQN implementation:

```bash
# Review the standard DQN files
cat dqn_agent_atari.py      # Standard DQN agent
cat Pac_DQN.py              # Standard DQN training script
cat base_agent.py           # Base agent class with train() loop
```

Key components:
- Environment creation with wrappers (AtariPreprocessing, FrameStack)
- Action selection with epsilon-greedy exploration
- Replay buffer for experience storage
- Q-network update using Bellman equation

### Step 2: Review the Parallel Implementation

Compare the parallel version with the standard version:

```bash
# View the comparison
python compare_dqn.py
```

This will show you the key differences:
1. **Environment initialization**: Single env → Vectorized env
2. **Action selection**: Single state → Batch of states
3. **Training loop**: Single transition → Batch of transitions
4. **Episode tracking**: One episode → Multiple episodes in parallel

### Step 3: Understand Key Code Sections

Open `dqn_agent_atari_parallel.py` and review these sections:

#### Section 1: Environment Initialization (lines 18-43)

```python
def make_env():
    env = gym.make(config["env_id"], ...)
    env = AtariPreprocessing(env)
    env = FrameStack(env, num_stack=4)
    return env

# Create 4 parallel environments
self.env = gym.vector.AsyncVectorEnv([make_env for _ in range(4)])
```

**What this does**: Creates 4 independent environments running in parallel processes.

#### Section 2: Batched Action Selection (lines 51-88)

```python
def decide_agent_actions(self, observations, epsilon, action_space):
    # observations shape: (4, 4, 84, 84)
    batch_size = observations.shape[0]
    actions = np.zeros(batch_size, dtype=np.int64)
    
    # Epsilon-greedy for each environment
    explore_mask = np.random.random(batch_size) < epsilon
    actions[explore_mask] = action_space.sample()[explore_mask]
    
    # Greedy actions using network
    if np.any(~explore_mask):
        obs_tensor = torch.from_numpy(observations[~explore_mask])
        q_values = self.behavior_net(obs_tensor)
        actions[~explore_mask] = q_values.argmax(dim=1).cpu().numpy()
    
    return actions  # shape: (4,)
```

**What this does**: Processes a batch of 4 observations and returns 4 actions.

#### Section 3: Training Loop (lines 116-180)

```python
def train(self):
    observations, infos = self.env.reset()  # (4, 4, 84, 84)
    episode_rewards = np.zeros(self.num_envs)
    
    while self.total_time_step <= self.training_steps:
        # Get actions for all environments
        actions = self.decide_agent_actions(observations, epsilon, self.env.action_space)
        
        # Step all environments
        next_observations, rewards, terminates, truncates, infos = self.env.step(actions)
        
        # Store transitions from each environment
        for i in range(self.num_envs):
            self.replay_buffer.append(
                observations[i], [actions[i]], [rewards[i]], 
                next_observations[i], [int(terminates[i])]
            )
        
        # Update episode statistics
        episode_rewards += rewards
        
        # Handle episode termination
        dones = terminates | truncates
        for i in range(self.num_envs):
            if dones[i]:
                self.writer.add_scalar('Train/Episode Reward', episode_rewards[i], step)
                episode_rewards[i] = 0  # Reset
```

**What this does**: Collects experiences from 4 environments per step, stores them individually in replay buffer, and tracks episode statistics separately.

### Step 4: Configure Hyperparameters

Edit `Pac_DQN_Parallel.py` to adjust hyperparameters:

```python
config = {
    "num_envs": 4,              # Try: 2, 4, 8
    "training_steps": 1e7,       # 10 million steps
    "batch_size": 32,            # Batch size for network updates
    "learning_rate": 0.0000625,  # Adam learning rate
    "gamma": 0.99,               # Discount factor
    "eps_min": 0.1,              # Minimum exploration rate
    "eps_decay": 1000000,        # Epsilon decay steps
    "warmup_steps": 20000,       # Random exploration steps
    "update_freq": 4,            # Update network every N steps
    "update_target_freq": 10000, # Update target network every N steps
    "replay_buffer_capacity": 100000,
}
```

### Step 5: Train the Model

```bash
# Start training
python Pac_DQN_Parallel.py
```

Expected output:
```
============================================================
Starting DQN training with parallelized rollout
Number of parallel environments: 4
Total training steps: 10000000.0
Log directory: log/DQN_Parallel/MsPacman-v5/
============================================================
[20001/10000000]  episode: 1  episode reward: 280.00  episode len: 315  epsilon: 0.9800  env_id: 0
[20002/10000000]  episode: 2  episode reward: 310.00  episode len: 298  epsilon: 0.9800  env_id: 2
...
```

### Step 6: Monitor Training with TensorBoard

```bash
# In a new terminal
tensorboard --logdir=log/DQN_Parallel/MsPacman-v5/
```

Metrics to monitor:
- **Train/Episode Reward**: Reward per episode (should increase over time)
- **Train/Episode Len**: Episode length
- **DQN/Loss**: Training loss (should decrease then stabilize)
- **Evaluate/Episode Reward**: Evaluation performance

### Step 7: Test the Trained Model

After training (or during periodic evaluations), test your model:

```bash
# Find the best model checkpoint
ls -lh log/DQN_Parallel/MsPacman-v5/

# Test the model
python test_parallel_dqn.py \
    --model_path log/DQN_Parallel/MsPacman-v5/model_5000000_450.pth \
    --num_episodes 20 \
    --epsilon 0.01
```

Expected output:
```
============================================================
Testing over 20 episodes...
============================================================
Episode 1/20: Reward = 520.00, Length = 845
Episode 2/20: Reward = 480.00, Length = 792
...
============================================================
Test Results:
  Mean Reward: 495.50 ± 85.20
  Min Reward: 320.00
  Max Reward: 680.00
  Mean Episode Length: 815.30
============================================================
```

### Step 8: Record Videos (Optional)

```bash
# Record video of gameplay
python test_parallel_dqn.py \
    --model_path log/DQN_Parallel/MsPacman-v5/model_5000000_450.pth \
    --record_video \
    --num_episodes 3 \
    --video_dir videos/parallel_dqn
```

Videos will be saved to `videos/parallel_dqn/`.

---

## 🧠 Understanding the Code

### How Vectorized Environments Work

```
Standard DQN:                     Parallel DQN (4 envs):
                                  
┌─────────┐                       ┌─────────┐ ┌─────────┐ ┌─────────┐ ┌─────────┐
│  Env 1  │                       │  Env 1  │ │  Env 2  │ │  Env 3  │ │  Env 4  │
└────┬────┘                       └────┬────┘ └────┬────┘ └────┬────┘ └────┬────┘
     │                                  │           │           │           │
     │ state                            └───────────┴───────────┴───────────┘
     │                                              │ states (batch)
     ▼                                              ▼
┌─────────┐                                    ┌─────────┐
│  Agent  │                                    │  Agent  │
└────┬────┘                                    └────┬────┘
     │                                              │ actions (batch)
     │ action                                       ▼
     │                                  ┌───────────┴───────────┬───────────┐
     ▼                                  │           │           │           │
┌─────────┐                       ┌────▼────┐ ┌────▼────┐ ┌────▼────┐ ┌────▼────┐
│  Env 1  │                       │  Env 1  │ │  Env 2  │ │  Env 3  │ │  Env 4  │
└─────────┘                       └─────────┘ └─────────┘ └─────────┘ └─────────┘

1 step = 1 transition             1 step = 4 transitions
```

### Data Flow Example

Let's trace through one step of the parallel training loop:

```python
# Step 1: We have observations from 4 environments
observations.shape = (4, 4, 84, 84)
# [env_0_observation, env_1_observation, env_2_observation, env_3_observation]

# Step 2: Agent decides actions for all 4 environments
actions = agent.decide_agent_actions(observations, epsilon=0.5, action_space)
# actions = [2, 1, 3, 0]  # One action per environment

# Step 3: Step all environments in parallel
next_observations, rewards, terminates, truncates, infos = env.step(actions)
# next_observations.shape = (4, 4, 84, 84)
# rewards = [10.0, 0.0, 20.0, -10.0]
# terminates = [False, True, False, False]  # Env 1 terminated!
# truncates = [False, False, False, False]

# Step 4: Store each transition individually
for i in range(4):
    replay_buffer.append(
        observations[i],       # (4, 84, 84)
        [actions[i]],          # [int]
        [rewards[i]],          # [float]
        next_observations[i],  # (4, 84, 84)
        [int(terminates[i])]   # [int]
    )

# Step 5: Update episode statistics
episode_rewards += rewards  # [280, 150, 310, 95] += [10, 0, 20, -10]
                            # = [290, 150, 330, 85]

# Step 6: Handle environment 1 which terminated
if terminates[1]:  # True
    print(f"Episode finished! Reward: {episode_rewards[1]}")  # 150
    episode_rewards[1] = 0  # Reset
    # Environment 1 automatically reset, next_observations[1] is the new initial state
```

### Why Does This Speed Up Training?

**Standard DQN Timeline**:
```
Time: |--Env Step--|--Env Step--|--Env Step--|--Env Step--|
Data:      1 trans      1 trans      1 trans      1 trans
```

**Parallel DQN Timeline** (4 envs):
```
Time: |--Env Step--|--Env Step--|--Env Step--|--Env Step--|
Data:    4 trans      4 trans      4 trans      4 trans
```

Same wall-clock time, 4x more data collected!

---

## 📊 Assignment Deliverables

### 1. Training Curves

Generate TensorBoard training curves showing:

```bash
# Train both versions
python Pac_DQN.py              # Standard DQN
python Pac_DQN_Parallel.py     # Parallel DQN

# View in TensorBoard
tensorboard --logdir=log/
```

**Plots to include**:
- Episode Reward vs. Training Steps
- Episode Length vs. Training Steps
- Training Loss vs. Training Steps
- Evaluation Performance

**Tips**:
- Take screenshots from TensorBoard
- Compare learning curves between standard and parallel DQN
- Note: Parallel DQN may show more frequent episode completions

### 2. Testing Results

Test both models:

```bash
# Test standard DQN
python test_parallel_dqn.py \
    --model_path log/DQN/MsPacman-v5/model_BEST.pth \
    --num_episodes 50

# Test parallel DQN
python test_parallel_dqn.py \
    --model_path log/DQN_Parallel/MsPacman-v5/model_BEST.pth \
    --num_episodes 50
```

**Report**:
- Mean reward ± standard deviation
- Min/max rewards
- Mean episode length
- Statistical comparison (t-test if needed)

### 3. Discussion Points

Address these questions in your report:

#### Q1: Data Collection Speed
*"How does parallelized rollout affect training time?"*

Expected answer:
- Parallel DQN collects N times more data per wall-clock time (where N = num_envs)
- Total training time reduced by ~N times
- Compare actual wall-clock time for both implementations

#### Q2: Sample Efficiency
*"Does parallelized rollout improve sample efficiency (data efficiency)?"*

Expected answer:
- Sample efficiency (reward vs. total environment interactions) is similar
- Parallel DQN might be slightly better due to better sample diversity
- Plot reward vs. total transitions to verify

#### Q3: Learning Stability
*"How does parallelized rollout affect learning stability?"*

Expected answer:
- More diverse samples can lead to more stable learning
- Compare variance in episode rewards
- Look at loss curve smoothness

#### Q4: Trade-offs
*"What are the trade-offs of using parallelized rollout?"*

Expected answer:
- **Pros**: Faster training, better sample diversity, better GPU utilization
- **Cons**: More memory usage, more complex code, harder to debug
- **When to use**: When wall-clock time is important and memory is available

#### Q5: Implementation Challenges
*"What were the main implementation challenges?"*

Discuss:
- Handling batched observations in action selection
- Tracking episode statistics for multiple environments
- Understanding vectorized environment API
- Debugging parallel execution

### 4. Code Submission

Submit:
- `dqn_agent_atari_parallel.py` - Your implementation
- `Pac_DQN_Parallel.py` - Training script
- `test_parallel_dqn.py` - Testing script
- Trained model checkpoints (best models)
- TensorBoard logs

---

## 🔍 Troubleshooting

### Common Issues

#### Issue 1: ImportError for gymnasium

**Error**: `ModuleNotFoundError: No module named 'gymnasium'`

**Solution**:
```bash
pip install gymnasium
pip install "gymnasium[atari]"
pip install "gymnasium[accept-rom-license]"
```

#### Issue 2: Shape mismatch in action selection

**Error**: `RuntimeError: shape mismatch`

**Solution**: Ensure observations are batched:
```python
# observations should be (num_envs, 4, 84, 84)
print(f"Observation shape: {observations.shape}")  # Check this

# In decide_agent_actions:
batch_size = observations.shape[0]  # Should equal num_envs
```

#### Issue 3: Episode rewards are incorrect

**Problem**: Episode rewards not logging correctly

**Solution**: Make sure to:
1. Initialize: `episode_rewards = np.zeros(num_envs)`
2. Accumulate: `episode_rewards += rewards` (rewards is array)
3. Log before reset: Log `episode_rewards[i]` when `dones[i]` is True
4. Reset: `episode_rewards[i] = 0` after logging

#### Issue 4: Out of memory

**Error**: `RuntimeError: CUDA out of memory`

**Solution**:
```python
# Reduce number of parallel environments
config["num_envs"] = 2  # Instead of 4

# Or use CPU
config["gpu"] = False

# Or reduce batch size
config["batch_size"] = 16  # Instead of 32
```

#### Issue 5: AsyncVectorEnv hanging

**Problem**: Training freezes or hangs

**Solution**: Use SyncVectorEnv instead:
```python
# In dqn_agent_atari_parallel.py, line 43:
# Change from:
self.env = gym.vector.AsyncVectorEnv([make_env for _ in range(self.num_envs)])

# To:
self.env = gym.vector.SyncVectorEnv([make_env for _ in range(self.num_envs)])
```

### Debugging Tips

1. **Print shapes everywhere**:
```python
print(f"observations.shape: {observations.shape}")  # (4, 4, 84, 84)
print(f"actions.shape: {actions.shape}")            # (4,)
print(f"rewards.shape: {rewards.shape}")            # (4,)
```

2. **Start small**:
```python
# Test with fewer environments first
config["num_envs"] = 2
config["training_steps"] = 100000  # Shorter training
```

3. **Compare with standard DQN**:
```python
# Make sure standard DQN works first
python Pac_DQN.py
```

4. **Check TensorBoard frequently**:
```bash
tensorboard --logdir=log/DQN_Parallel/MsPacman-v5/
```

---

## 📚 Additional Resources

### Documentation
- [Gymnasium Vectorization Guide](https://gymnasium.farama.org/api/vector/)
- [AsyncVectorEnv API](https://gymnasium.farama.org/api/vector/#gymnasium.vector.AsyncVectorEnv)
- [Atari Preprocessing](https://gymnasium.farama.org/api/wrappers/misc_wrappers/#gymnasium.wrappers.AtariPreprocessing)

### Papers
- [Human-level control through deep reinforcement learning (Mnih et al., 2015)](https://www.nature.com/articles/nature14236) - Original DQN paper
- [Asynchronous Methods for Deep Reinforcement Learning (Mnih et al., 2016)](https://arxiv.org/abs/1602.01783) - A3C paper (related parallel approach)

### Code Examples
- View `compare_dqn.py` for side-by-side comparison
- Read `PARALLEL_DQN_EXPLANATION.md` for detailed technical documentation
- Check existing logs in `log/DQN/` and `log/DDQN/` for reference

---

## ✅ Summary

You now have:
1. ✅ Complete implementation of DQN with parallelized rollout
2. ✅ Training script for MsPacman-v5
3. ✅ Testing and evaluation scripts
4. ✅ Detailed documentation and explanations
5. ✅ Comparison tools to understand differences

**Next steps**:
1. Train both standard and parallel DQN
2. Compare training curves on TensorBoard
3. Test both models and report results
4. Discuss differences and trade-offs in your report

Good luck with your assignment! 🚀

---

**Questions?** Review the detailed documentation in `PARALLEL_DQN_EXPLANATION.md` or check the troubleshooting section above.

