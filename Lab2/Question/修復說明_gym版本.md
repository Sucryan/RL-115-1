# DQN 平行化程式碼修復說明

## 問題描述

在使用 `gym` (而非 `gymnasium`) 執行 `Pac_DQN_Parallel.py` 時遇到以下錯誤：

```
TypeError: 'int' object is not subscriptable
```

錯誤發生在 `evaluate()` 函式呼叫 `decide_agent_actions()` 時。

## 問題根源

`decide_agent_actions()` 函式被設計用來處理**批次 (batch)** 的觀測資料（來自多個平行環境），但 `evaluate()` 函式使用的是**單一**測試環境（非向量化），導致類型不匹配。

具體來說：
- **訓練時**：`decide_agent_actions` 接收形狀為 `(num_envs, 4, 84, 84)` 的批次觀測
- **評估時**：只有單一環境，觀測形狀為 `(4, 84, 84)`，`action_space.sample()` 返回單一整數

## 修復方案

採用**方案1**：為 `evaluate()` 函式建立簡化的動作選擇邏輯，不依賴批次處理函式。

### 修改內容

#### 1. `dqn_agent_atari_parallel.py`

**修改前的 `evaluate()` 函式**：
```python
# 嘗試使用批次處理函式 (會出錯)
observation_batch = np.expand_dims(observation, axis=0)
action = self.decide_agent_actions(
    observation_batch, 
    self.eval_epsilon, 
    self.test_env.action_space
)[0]
```

**修改後的 `evaluate()` 函式**：
```python
# 直接在 evaluate 中實作簡單的動作選擇
obs_array = np.array(observation)
if np.random.random() < self.eval_epsilon:
    action = self.test_env.action_space.sample()
else:
    obs_tensor = torch.from_numpy(obs_array).unsqueeze(0).to(self.device)
    with torch.no_grad():
        q_values = self.behavior_net(obs_tensor)
    action = q_values.argmax(dim=1).item()
```

**優點**：
- 簡單直接，不需要批次處理
- 避免了單一環境與批次函式之間的不匹配
- 效能相同（評估時只有一個環境）

#### 2. `test_parallel_dqn.py`

**修改內容**：
- 將 `gymnasium` 改為 `gym`
- 移除 `RecordVideo` 的強制導入，改為可選導入（嘗試導入，如果失敗則繼續）

**修改後的導入**：
```python
import gym
from gym.wrappers import AtariPreprocessing, FrameStack
# RecordVideo 在函式內部可選導入
```

**視訊錄製函式更新**：
```python
try:
    from gym.wrappers import RecordVideo
    env = RecordVideo(env, output_dir, episode_trigger=lambda x: True)
    print("Video recording enabled")
except ImportError:
    print("Warning: RecordVideo not available. Install gym[other] for video recording.")
    print("Continuing without video recording...")
```

## 修復後的檔案

✅ **已修復的檔案**：
1. `dqn_agent_atari_parallel.py` - 修復 `evaluate()` 函式
2. `test_parallel_dqn.py` - 相容 `gym` 版本

## 使用方式

### 1. 訓練模型

```bash
python Pac_DQN_Parallel.py
```

### 2. 監控訓練

在另一個終端執行：
```bash
tensorboard --logdir=log/DQN_Parallel/MsPacman-v5/
```

### 3. 測試模型

```bash
# 測試已訓練的模型
python test_parallel_dqn.py \
    --model_path log/DQN_Parallel/MsPacman-v5/model_XXXX.pth \
    --num_episodes 20
```

### 4. 錄製影片（選用）

```bash
python test_parallel_dqn.py \
    --model_path log/DQN_Parallel/MsPacman-v5/model_XXXX.pth \
    --record_video \
    --num_episodes 3
```

## 技術細節

### 為什麼不用批次維度解決？

雖然可以在 `evaluate()` 中添加批次維度：
```python
observation_batch = np.expand_dims(observation, axis=0)  # (4,84,84) -> (1,4,84,84)
```

但問題在於 `action_space.sample()` 在單一環境時返回 `int`，而在向量化環境時返回 `array`。這需要額外的邏輯處理，不如直接實作簡單的動作選擇。

### 評估函式的設計原則

1. **簡單性**：評估只需要基本的 epsilon-greedy，不需要複雜的批次處理
2. **獨立性**：評估邏輯獨立於訓練，避免相互干擾
3. **效能**：單一環境的評估不需要批次處理的開銷

## 與原始設計的差異

**原始設計**（使用 `gymnasium`）：
- `gym.vector.AsyncVectorEnv` 的 API 設計更現代
- `gymnasium` 是官方推薦的新版本

**修改後設計**（使用 `gym`）：
- 相容舊版 `gym` 環境
- 核心演算法邏輯完全相同
- 只是 API 差異，不影響訓練效果

## 確認修復成功

執行以下命令確認沒有錯誤：

```bash
# 1. 檢查語法
python -m py_compile dqn_agent_atari_parallel.py
python -m py_compile test_parallel_dqn.py

# 2. 開始訓練（會自動在第一次評估時測試）
python Pac_DQN_Parallel.py
```

如果程式能夠正常開始訓練並完成第一次評估（通常在第 100 個 episode 後），則表示修復成功！

## 後續步驟

1. ✅ 繼續訓練模型（數小時）
2. ✅ 在 TensorBoard 中監控訓練曲線
3. ✅ 定期檢查儲存的模型檢查點
4. ✅ 訓練完成後使用 `test_parallel_dqn.py` 評估最佳模型
5. ✅ 撰寫作業報告

## 聯絡與支援

如果仍有問題：
- 檢查 `README_PARALLEL_DQN.md` 的 Troubleshooting 章節
- 確認環境設定正確（PyTorch, gym, ALE 等）
- 查看錯誤訊息並參考文件

祝訓練順利！🚀

