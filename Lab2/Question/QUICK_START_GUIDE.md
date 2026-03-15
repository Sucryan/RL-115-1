# Quick Start Guide: DQN with Parallelized Rollout

## 🎯 Goal
Implement DQN with parallelized rollout for MsPacman-v5 to speed up training by collecting data from multiple environments simultaneously.

---

## 📦 Installation (5 minutes)

```bash
# Install required packages
pip install gymnasium "gymnasium[atari]" "gymnasium[accept-rom-license]" torch tensorboard numpy
```

---

## 🚀 Quick Start (3 steps)

### 1. Understand the Concept (5 minutes)

Run the minimal example to understand vectorized environments:

```bash
python minimal_parallel_example.py
```

Read the comparison:

```bash
python compare_dqn.py
```

### 2. Train the Model (several hours)

```bash
# Start training
python Pac_DQN_Parallel.py
```

In another terminal, monitor with TensorBoard:

```bash
tensorboard --logdir=log/DQN_Parallel/MsPacman-v5/
```

### 3. Test the Model (5 minutes)

```bash
# Replace XXXX with your model number
python test_parallel_dqn.py --model_path log/DQN_Parallel/MsPacman-v5/model_XXXX.pth --num_episodes 20
```

---

## 📁 Files Overview

| File | Purpose | When to Use |
|------|---------|-------------|
| `minimal_parallel_example.py` | Learn vectorized envs | Before starting |
| `compare_dqn.py` | Compare standard vs parallel | To understand differences |
| `dqn_agent_atari_parallel.py` | Main implementation | Core code to study/modify |
| `Pac_DQN_Parallel.py` | Training script | To train the model |
| `test_parallel_dqn.py` | Testing script | After training |
| `README_PARALLEL_DQN.md` | Complete guide | Full documentation |
| `PARALLEL_DQN_EXPLANATION.md` | Technical details | Deep dive into implementation |

---

## 🔑 Key Concepts

### Standard DQN
```python
observation = env.reset()                # (4, 84, 84)
action = agent.select_action(observation) # int
next_obs, reward, done, ... = env.step(action)
# 1 step = 1 transition
```

### Parallel DQN (4 envs)
```python
observations = env.reset()                   # (4, 4, 84, 84)
actions = agent.select_actions(observations) # [int, int, int, int]
next_obs, rewards, dones, ... = env.step(actions)
# 1 step = 4 transitions → 4x speedup!
```

---

## 🎓 Three Key Changes

### Change 1: Environment Initialization

**Before:**
```python
env = gym.make('ALE/MsPacman-v5', ...)
env = AtariPreprocessing(env)
env = FrameStack(env, num_stack=4)
```

**After:**
```python
def make_env():
    env = gym.make('ALE/MsPacman-v5', ...)
    env = AtariPreprocessing(env)
    env = FrameStack(env, num_stack=4)
    return env

env = gym.vector.AsyncVectorEnv([make_env for _ in range(4)])
```

### Change 2: Action Selection

**Before:**
```python
def decide_agent_actions(self, obs, epsilon, action_space):
    if random.random() < epsilon:
        return action_space.sample()
    obs_tensor = torch.from_numpy(obs).unsqueeze(0)
    q_values = self.behavior_net(obs_tensor)
    return q_values.argmax().item()
```

**After:**
```python
def decide_agent_actions(self, observations, epsilon, action_space):
    batch_size = observations.shape[0]
    actions = np.zeros(batch_size, dtype=np.int64)
    
    # Vectorized epsilon-greedy
    explore_mask = np.random.random(batch_size) < epsilon
    actions[explore_mask] = action_space.sample()[explore_mask]
    
    exploit_mask = ~explore_mask
    if np.any(exploit_mask):
        obs_tensor = torch.from_numpy(observations[exploit_mask])
        q_values = self.behavior_net(obs_tensor)
        actions[exploit_mask] = q_values.argmax(dim=1).cpu().numpy()
    
    return actions
```

### Change 3: Training Loop

**Before:**
```python
observation, info = env.reset()
episode_reward = 0

while True:
    action = agent.decide_actions(observation, epsilon, env.action_space)
    next_obs, reward, terminate, truncate, info = env.step(action)
    
    replay_buffer.append(observation, [action], [reward], next_obs, [terminate])
    episode_reward += reward
    
    if terminate or truncate:
        writer.add_scalar('Train/Episode Reward', episode_reward, step)
        break
    
    observation = next_obs
```

**After:**
```python
observations, infos = env.reset()
episode_rewards = np.zeros(num_envs)

while step <= max_steps:
    actions = agent.decide_actions(observations, epsilon, env.action_space)
    next_obs, rewards, terminates, truncates, infos = env.step(actions)
    
    # Store each transition
    for i in range(num_envs):
        replay_buffer.append(observations[i], [actions[i]], [rewards[i]], 
                           next_obs[i], [int(terminates[i])])
    
    episode_rewards += rewards
    
    # Handle episode termination
    dones = terminates | truncates
    for i in range(num_envs):
        if dones[i]:
            writer.add_scalar('Train/Episode Reward', episode_rewards[i], step)
            episode_rewards[i] = 0
    
    observations = next_obs
    step += 1
```

---

## 📊 Expected Results

### Training Speed
- **Standard DQN**: 1M transitions in ~X hours
- **Parallel DQN (4 envs)**: 4M transitions in ~X hours
- **Speedup**: ~4x faster

### Final Performance
Both should achieve similar final performance (~400-600 average reward on MsPacman-v5)

### Training Curve
Parallel DQN may show:
- More frequent episode completions (4 envs finishing episodes)
- Similar or slightly better sample efficiency
- More stable learning (diverse samples)

---

## 🐛 Common Issues & Solutions

| Issue | Solution |
|-------|----------|
| `ImportError: gymnasium` | `pip install gymnasium` |
| Shape mismatch | Check `observations.shape == (num_envs, 4, 84, 84)` |
| Episode rewards wrong | Initialize `episode_rewards = np.zeros(num_envs)` |
| Out of memory | Reduce `num_envs` or use CPU |
| Training freezes | Use `SyncVectorEnv` instead of `AsyncVectorEnv` |

---

## 📝 Assignment Checklist

- [ ] **Understand the concept**
  - [ ] Run `minimal_parallel_example.py`
  - [ ] Read `compare_dqn.py` output
  - [ ] Review key code sections in `dqn_agent_atari_parallel.py`

- [ ] **Implementation**
  - [ ] Understand environment initialization (lines 18-43)
  - [ ] Understand batched action selection (lines 51-88)
  - [ ] Understand training loop (lines 116-180)

- [ ] **Training**
  - [ ] Train standard DQN: `python Pac_DQN.py`
  - [ ] Train parallel DQN: `python Pac_DQN_Parallel.py`
  - [ ] Monitor both on TensorBoard

- [ ] **Testing**
  - [ ] Test standard DQN (50 episodes)
  - [ ] Test parallel DQN (50 episodes)
  - [ ] Record performance statistics

- [ ] **Results**
  - [ ] Generate training curve plots
  - [ ] Calculate mean reward ± std for both
  - [ ] Compare wall-clock training time
  - [ ] Compare sample efficiency

- [ ] **Discussion**
  - [ ] Explain how parallelized rollout works
  - [ ] Discuss speed improvements
  - [ ] Discuss sample efficiency
  - [ ] Discuss trade-offs (memory, complexity)
  - [ ] When to use parallelized rollout

---

## 🎯 Core Understanding Test

Can you answer these questions?

1. **What is the shape of observations in parallel DQN with 4 environments?**
   <details><summary>Answer</summary>(4, 4, 84, 84) - [num_envs, num_frames, height, width]</details>

2. **How many transitions are collected per step with 4 parallel environments?**
   <details><summary>Answer</summary>4 transitions (one from each environment)</details>

3. **What happens when one environment terminates in a vectorized environment?**
   <details><summary>Answer</summary>It automatically resets; next_observations[i] contains the reset state</details>

4. **Why is parallelized rollout faster?**
   <details><summary>Answer</summary>Collects N times more data in the same wall-clock time (parallel execution)</details>

5. **Is the network update different in parallel DQN?**
   <details><summary>Answer</summary>No, it's identical. We still sample random batches from replay buffer.</details>

---

## 📚 Learning Path

### Beginner (2-3 hours)
1. Run `minimal_parallel_example.py` (15 min)
2. Read `compare_dqn.py` output (15 min)
3. Review `dqn_agent_atari_parallel.py` with comments (1 hour)
4. Start training (1 hour setup)

### Intermediate (5-6 hours)
1. Complete beginner steps
2. Study the three key changes in detail (1 hour)
3. Train both models (2-3 hours)
4. Compare results (1 hour)

### Advanced (10+ hours)
1. Complete intermediate steps
2. Experiment with different `num_envs` (2-3 hours)
3. Tune hyperparameters (2-3 hours)
4. Implement improvements (2-3 hours)
5. Write comprehensive report (2 hours)

---

## 💡 Tips for Success

1. **Start small**: Run examples before full training
2. **Monitor early**: Watch TensorBoard from the beginning
3. **Save checkpoints**: Models save every 100 episodes
4. **Compare fairly**: Plot against total transitions, not steps
5. **Debug systematically**: Print shapes when confused
6. **Read comments**: Code is heavily commented for learning

---

## 🆘 Need Help?

1. **Understanding concepts**: Read `PARALLEL_DQN_EXPLANATION.md`
2. **Step-by-step guide**: Read `README_PARALLEL_DQN.md`
3. **Code structure**: See comments in `dqn_agent_atari_parallel.py`
4. **Debugging**: Check Troubleshooting section in README
5. **Examples**: Run `minimal_parallel_example.py`

---

## ✅ Success Criteria

You've successfully completed the assignment when you can:

- ✅ Explain how vectorized environments work
- ✅ Describe the three key code changes
- ✅ Train both standard and parallel DQN successfully
- ✅ Generate training curves on TensorBoard
- ✅ Report testing results with statistics
- ✅ Discuss differences and trade-offs
- ✅ Demonstrate ~4x speedup in data collection

---

## 🎓 Final Notes

**Remember**:
- Parallelized rollout speeds up **data collection**, not network updates
- **Sample efficiency** (reward vs. transitions) should be similar
- **Wall-clock time** improves by ~N times (N = num_envs)
- **Memory usage** increases with more environments
- **Code complexity** is slightly higher but manageable

**Good luck with your assignment!** 🚀

---

*For detailed documentation, see `README_PARALLEL_DQN.md` and `PARALLEL_DQN_EXPLANATION.md`*

