# Lab2：Atari DQN 系列（DQN / Double DQN / Dueling DQN / Parallel Rollout）

> 本 README 由 ChatGPT（GPT-5.3-Codex）依據 `Lab2/Question` 內既有文件、程式、修復說明整理生成，供複習與 NotebookLM 使用。

## 1. Lab 核心目標

根據 `Lab2-Guide.pdf` 與 `Lab2-DQN.pdf`，Lab2 核心是：

- 在 `MsPacman-v5`（與你延伸的 `Enduro-v5`）上實作與比較 DQN 系列
- 掌握以下機制：
  - behavior / target network
  - replay buffer
  - epsilon-greedy
  - Atari preprocessing（灰階、縮放、frame stack）
- 額外延伸：**Parallelized Rollout（向量化環境）**

---

## 2. 目錄導航（建議先看 `Question/`）

你最完整的工作區在 `Lab2/Question/`：

- 主要訓練入口
  - `Pac_DQN.py`, `Pac_DQN_Parallel.py`, `Pac_DDQN.py`, `Pac_Duel.py`
  - `End_DQN.py`, `End_DDQN.py`, `End_Duel.py`
- Agent 核心
  - `dqn_agent_atari.py`
  - `ddqn_agent_atari.py`
  - `duelingdqn_agent_atari.py`
  - `dqn_agent_atari_parallel.py`
- 基底與工具
  - `base_agent.py`
  - `models/`, `replay_buffer/`
  - `test_parallel_dqn.py`, `compare_dqn.py`, `minimal_parallel_example.py`
- 說明文件（非常完整）
  - `START_HERE.md`
  - `QUICK_START_GUIDE.md`
  - `README_PARALLEL_DQN.md`
  - `PARALLEL_DQN_EXPLANATION.md`
  - `IMPLEMENTATION_SUMMARY.md`
  - `修復說明_gym版本.md`
  - `評估邏輯修復說明.md`

---

## 3. 你實作的演算法地圖

### 3.1 Standard DQN

- 代表檔案：`dqn_agent_atari.py`, `Pac_DQN.py`
- 重點：
  - epsilon-greedy 動作選擇
  - target network 定期同步
  - replay buffer 隨機採樣

### 3.2 Double DQN

- 代表檔案：`ddqn_agent_atari.py`, `Pac_DDQN.py`
- 重點：
  - online net 選 action，target net 評估 Q
  - 緩解 Q-value overestimation

### 3.3 Dueling DQN

- 代表檔案：`duelingdqn_agent_atari.py`, `Pac_Duel.py`
- 重點：
  - 分離 value stream 與 advantage stream
  - 在某些 state 中更穩定地估值

### 3.4 Parallelized Rollout DQN（Lab2 亮點）

- 代表檔案：`dqn_agent_atari_parallel.py`, `Pac_DQN_Parallel.py`
- 重點：
  - 使用 `gym.vector.AsyncVectorEnv`
  - 一次收集多個環境 transition
  - batched action selection（同時計算多個 observation）

---

## 4. Parallelized Rollout：你真正做了哪些改造

整理自 `README_PARALLEL_DQN.md`, `PARALLEL_DQN_EXPLANATION.md`, `評估邏輯修復說明.md`：

### 4.1 環境初始化由單環境改成多環境

- 舊：`env = gym.make(...)`
- 新：`AsyncVectorEnv([make_env for _ in range(num_envs)])`

### 4.2 動作決策改成批次

- 輸入：`(num_envs, 4, 84, 84)`
- 輸出：`(num_envs,)`
- 每個環境各自做 epsilon-greedy（透過 mask 實現）

### 4.3 訓練循環改成批量蒐集

- 每個 step 同時 `env.step(actions)`
- 將每個子環境 transition 個別塞入 replay buffer
- episode reward/length 以 env index 分開追蹤

### 4.4 你特別修過兩個關鍵問題

1. **evaluate 與 batch action 不相容（gym 版本差異）**
   - 問題：單環境 evaluate 呼叫批次動作函式，導致型別/索引錯誤
   - 修法：在 evaluate 直接寫單環境 epsilon-greedy

2. **平行環境下評估觸發過於頻繁**
   - 問題：`episode_idx` 在多 env 下增長快，導致過密評估
   - 修法：以 `last_eval_episode` 防止重複觸發，維持每 `eval_interval` episode 評估一次

---

## 5. 重要訓練入口與場景

### Pacman 系列

- `Pac_DQN.py`
- `Pac_DDQN.py`
- `Pac_Duel.py`
- `Pac_DQN_Parallel.py`

### Enduro 系列

- `End_DQN.py`
- `End_DDQN.py`
- `End_Duel.py`

你已經把同一個 value-based 架構，橫向套到不同 Atari 任務，這是 Lab2 很重要的工程能力展現。

---

## 6. 建議複習路徑（高效率）

### 路徑 A：先懂平行化（推薦）

1. `START_HERE.md`
2. `minimal_parallel_example.py`
3. `compare_dqn.py`
4. `dqn_agent_atari_parallel.py`
5. `評估邏輯修復說明.md`

### 路徑 B：演算法對照

1. `dqn_agent_atari.py`
2. `ddqn_agent_atari.py`
3. `duelingdqn_agent_atari.py`
4. 對照三個 `Pac_*.py` 入口參數

---

## 7. 環境與安裝

可先用：

```bash
cd Lab2/Question
pip install -r requirements_parallel.txt
```

若需手動：

```bash
pip install gymnasium "gymnasium[atari]" "gymnasium[accept-rom-license]" torch tensorboard numpy
```

---

## 8. 常用指令（複習/重跑）

```bash
cd Lab2/Question

# 觀念工具
python minimal_parallel_example.py
python compare_dqn.py

# 平行 DQN 訓練
python Pac_DQN_Parallel.py

# TensorBoard
tensorboard --logdir=log/DQN_Parallel/MsPacman-v5/

# 測試已訓練模型
python test_parallel_dqn.py --model_path log/DQN_Parallel/MsPacman-v5/model_XXXX.pth --num_episodes 20
```

---

## 9. 你在 Lab2 的「可報告化」貢獻摘要

- 完成 DQN / DDQN / Dueling DQN 多版本實作與腳本
- 額外完成 DQN parallel rollout 版本
- 補齊教學型文件鏈（快速入門、深度解說、比較、排錯）
- 處理 gym/gymnasium 相容性與 evaluate 邏輯 bug
- 建立可重現的訓練、評估、紀錄流程（含 TensorBoard 與測試腳本）

---

## 10. 複習時推薦自問問題

- 為何 parallel rollout 可以提升 wall-clock data throughput？
- 何時 DDQN 對穩定性最有幫助？
- Dueling 的優勢在什麼狀態分佈下更明顯？
- 評估頻率在多環境下如何設計才不拖慢訓練？
- gym 與 gymnasium API 差異對程式造成了什麼影響？
