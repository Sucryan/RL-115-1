# TD3 CarRacing 改進版說明文檔

## 📋 文件概覽

### 原始版本
- `td3_agent_CarRacing.py` - 基礎TD3實作
- `main.py` - 基礎版訓練腳本

### 改進版本
- `td3_agent_CarRacing_parallel.py` - 改進的TD3實作
- `main_parallel.py` - 改進版訓練腳本

---

## 🎯 核心問題解答

### 1. **float tensor -> for what?**

**原因：** PyTorch神經網路預設使用`float32`進行計算

```python
# 從環境來的state可能是uint8 (0-255整數)
# 需要轉成float32才能：
# 1. 與網路權重匹配（權重是float32）
# 2. 進行正確的浮點運算
# 3. 計算梯度（整數無法微分）
```

### 2. **形狀是(1, 3) -> why?**

**原因：** 神經網路都設計為處理batch

```python
# 網路設計：
# Input:  [batch_size, channels, height, width]
# Output: [batch_size, action_dim]

# 即使只有1筆資料，也要有batch維度
# [4, 96, 96] -> unsqueeze(0) -> [1, 4, 96, 96]
```

### 3. **brake_rate*2 -> why?**

**原因：** Actor網路的forward函數中已經做了映射

```python
# 在ActorNetSimple.forward中：
# h_clone[:, 2] = (h_clone[:, 2]+1) * brake_rate
#
# tanh輸出: [-1, 1]
# +1後:     [0, 2]
# *brake_rate後: [0, 2*brake_rate]
#
# 所以最終煞車範圍就是 [0, 2*brake_rate]
```

### 4. **目標值不需要梯度 -> why?**

**原因：** 避免moving target problem

```python
# TD learning: loss = (Q(s,a) - target)²
# target = r + γ * Q_target(s',a')

# 如果target有梯度：
# 第1次更新：Q變大 -> target也跟著變大
# 第2次更新：Q追上了 -> target又變更大
# -> 永遠追不上，訓練不穩定！

# 用no_grad()把target當作"固定標籤"
# -> 訓練穩定
```

### 5. **用target actor預測動作 -> why?**

**原因：** 連續動作空間無法窮舉所有動作

```python
# DQN（離散動作）：
# 可以計算所有動作的Q值，然後取max
# q_values = [Q(s,a1), Q(s,a2), ..., Q(s,an)]
# max_q = max(q_values)

# TD3（連續動作）：
# 動作有無限多個，無法窮舉！
# 解決：用actor來"猜"最好的動作
# best_action = actor(s)
# max_q ≈ Q(s, best_action)

# 為什麼用target actor？
# -> 保持target值穩定，避免moving target
```

### 6. **np.clip vs torch.clamp**

**功能完全相同，只是API不同**

| 特性 | np.clip | torch.clamp |
|------|---------|-------------|
| 輸入 | numpy array | torch tensor |
| 支援梯度 | ❌ | ✅ |
| GPU | ❌ | ✅ |

```python
# 在decide_agent_actions中（action已轉numpy）
action[0] = np.clip(action[0], -1, 1)

# 在update中（a_next還是tensor）
a_next[:, 0] = torch.clamp(a_next[:, 0], -1, 1)
```

---

## 🚀 改進版本的主要特色

### 1. **Reward Shaping（獎勵塑形）**

```python
class CarRacingRewardShapingWrapper:
    # 原始獎勵問題：
    # - 在賽道上: +1
    # - 出賽道: -0.1
    # -> 獎勵太稀疏，難以學習
    
    # 改進策略：
    # 1. 放大正獎勵（鼓勵前進）
    if reward > 0:
        shaped_reward = reward * 1.5
    
    # 2. 持續負獎勵懲罰（避免卡在草地）
    if negative_reward_counter > 25:
        shaped_reward -= 10
        terminated = True  # 提前結束
```

**為什麼需要？**
- 原始獎勵太稀疏，agent難以學到有用的策略
- 需要明確的信號告訴agent什麼是好的、什麼是壞的

### 2. **SmoothL1Loss 替代 MSELoss**

```python
# MSELoss: L = (y - ŷ)²
# 問題：對outlier敏感，梯度可能爆炸

# SmoothL1Loss: 
# L = 0.5*(y-ŷ)²    if |y-ŷ| < 1
# L = |y-ŷ| - 0.5   otherwise
# 優點：對大誤差線性增長，更穩定
```

**為什麼需要？**
- CarRacing的reward變化大，可能有極端值
- SmoothL1Loss對outlier更robust

### 3. **梯度裁剪（Gradient Clipping）**

```python
torch.nn.utils.clip_grad_norm_(self.critic_net1.parameters(), max_norm=1.0)
```

**為什麼需要？**
- 防止梯度爆炸
- 讓訓練更穩定
- 特別是在reward有劇烈變化時

### 4. **更大的Replay Buffer**

```python
# 原版: 5000
# 改進: 10000 (甚至可以更大)
```

**為什麼需要？**
- 更多樣化的經驗
- 減少過擬合到最近的經驗
- 打破經驗之間的時間相關性

### 5. **延長Warmup期**

```python
# 原版: 1000 steps
# 改進: 5000 steps
```

**為什麼需要？**
- 讓replay buffer先累積足夠多樣的經驗
- 避免初期學到的都是random policy的經驗
- 提高初期訓練的穩定性

### 6. **調整學習率**

```python
# 原版: 4.5e-5
# 改進: 3e-5
```

**為什麼需要？**
- CarRacing是複雜的連續控制任務
- 較小的學習率更穩定
- 避免policy劇烈變化導致性能崩潰

---

## 📊 兩個版本的對比

| 特性 | 基礎版 | 改進版 |
|------|--------|--------|
| Reward Shaping | ❌ | ✅ |
| Loss Function | MSELoss | SmoothL1Loss |
| Gradient Clipping | ❌ | ✅ |
| Replay Buffer | 5000 | 10000 |
| Warmup Steps | 1000 | 5000 |
| Learning Rate | 4.5e-5 | 3e-5 |
| Batch Size | 32 | 64 |
| TensorBoard記錄 | 基本 | 詳細 |

---

## 💻 如何使用

### 基礎版
```bash
cd /home/sucryan/Desktop/RL/Lab4/src
python main.py
```

### 改進版
```bash
cd /home/sucryan/Desktop/RL/Lab4/src
python main_parallel.py
```

---

## 🔧 進一步調整建議

### 1. **如果訓練太慢**
- 增加batch size (64 -> 128)
- 減少eval頻率 (eval_interval: 10 -> 20)
- 使用GPU

### 2. **如果性能不穩定**
- 降低學習率 (3e-5 -> 1e-5)
- 增加warmup (5000 -> 10000)
- 降低tau (0.005 -> 0.001)

### 3. **如果想要更激進的探索**
- 增加policy_noise (0.2 -> 0.3)
- 調整sigma decay速度
- 嘗試OU Noise

### 4. **如果reward shaping不夠**
可以在`CarRacingRewardShapingWrapper`中加入：
```python
# 速度獎勵
if speed > threshold:
    shaped_reward += speed_bonus

# 角度獎勵（鼓勵保持車身正對前方）
if abs(angle) < small_threshold:
    shaped_reward += alignment_bonus
```

---

## 📈 訓練監控

使用TensorBoard查看訓練進度：
```bash
tensorboard --logdir=log/CarRacing/
```

重要指標：
- **Train/Episode Reward**: 訓練時的總獎勵
- **Train/Episode Length**: episode長度（越長通常越好）
- **TD3/Critic1 Loss**: Critic損失
- **TD3/Actor Loss**: Actor損失
- **Evaluate/Episode Reward**: 評估獎勵（最重要！）

---

## 🎓 學習重點總結

### TD3的三大核心技術

1. **Clipped Double Q-Learning**
   - 用兩個Critic，取較小的Q值
   - 避免過度估計Q值
   
2. **Delayed Policy Updates**
   - Critic更新多次，Actor才更新一次
   - 讓Actor基於更穩定的Critic學習
   
3. **Target Policy Smoothing**
   - 計算target時給動作加噪音
   - 讓Q值估計更robust

### 與DQN/PPO的差異

| 演算法 | 動作空間 | 探索方式 | 網路架構 |
|--------|----------|----------|----------|
| DQN | 離散 | ε-greedy | Q網路 |
| PPO | 離散/連續 | 機率採樣 | Actor-Critic |
| TD3 | 連續 | 高斯噪音 | Actor + 雙Critic |

---

## 🐛 常見問題

### Q: 為什麼訓練初期reward都是負的？
A: 正常現象！CarRacing很難，agent需要時間學習。注意觀察reward是否逐漸上升。

### Q: Loss一直很大怎麼辦？
A: 可能是學習率太大，嘗試降低lra和lrc到1e-5。

### Q: Agent一直原地打轉？
A: 可能是reward shaping不夠好，或者需要調整action space。

### Q: 要訓練多久才有效果？
A: CarRacing是困難任務，可能需要數百萬步（幾小時到一天）才能看到明顯進步。

---

## 📚 參考資源

- TD3論文: [Addressing Function Approximation Error in Actor-Critic Methods](https://arxiv.org/abs/1802.09477)
- CarRacing環境: [Gym CarRacing-v2](https://www.gymlibrary.dev/environments/box2d/car_racing/)
- PyTorch文檔: [torch.nn](https://pytorch.org/docs/stable/nn.html)

---

**祝訓練順利！有問題隨時問！** 🚗💨

