# Lab3：Atari PPO（單環境到多環境，含 enhanced / balanced 版本）

> 本 README 由 ChatGPT（GPT-5.3-Codex）依據 `Lab3/Question` 程式與報告內容整理生成，供複習與 NotebookLM 使用。

## 1. Lab 目標定位

Lab3 主軸是把 PPO 從「可跑」推進到「可訓練、可擴展、可比較」：

- 基礎版 PPO（單環境）
- 並行版 PPO（AsyncVectorEnv）
- 進一步優化版（enhanced / optimized）
- 任務導向平衡版（balanced，含動作映射與 reward shaping）

你主要操作場景是 `ALE/Enduro-v5`，並在報告中回答了 PPO 理論題（on-policy、clip objective、GAE-lambda 等）。

---

## 2. 目錄重點

主要工作區在 `Lab3/Question/`：

- 入口腳本
  - `main.py`（baseline PPO）
  - `main_parallel.py`（parallel）
  - `main_parallel_optimized.py`（調參優化）
  - `main_parallel_enhanced.py`（reward + entropy 調度）
  - `main_parallel_balanced.py`（動作空間映射 + shaping）
  - `main_parallel_balanced_inference.py` / `main_parallel_balanced_pureInference.py`（推論與錄影）
- Agent 核心
  - `ppo_agent_atari.py`
  - `ppo_agent_atari_parallel.py`
  - `ppo_agent_atari_parallel_enhanced.py`
  - `ppo_agent_atari_parallel_balanced.py`
- 支援
  - `base_agent.py`
  - `models/`
  - `replay_buffer/`
- 補充
  - `RL_lab3_report.pdf`

> `Question/src/` 也有一組精簡版本，可視為整理後子集。

---

## 3. 演算法與實作骨架

### 3.1 baseline PPO（`ppo_agent_atari.py`）

重點流程：

- `decide_agent_actions()`：網路輸出 `action, log_prob, value`
- 蒐集 horizon 軌跡到 `GaeSampleMemory`
- `update()`：
  - ratio = `exp(logp_new - logp_old)`
  - clipped surrogate objective
  - value loss（你採 `SmoothL1Loss`）
  - entropy bonus
  - gradient clipping

這代表你 PPO 的核心數學與工程流程是完整串起來的。

### 3.2 parallel PPO（`ppo_agent_atari_parallel.py`）

關鍵改造：

- `AsyncVectorEnv` 建立多環境
- observation 由單筆變 batch
- replay buffer 以 `agent_count = num_envs` 分軌跡存放
- `total_time_step` 以 `num_envs` 增量前進

你已把 DQN Lab 的並行化概念，成功遷移到 on-policy PPO。

---

## 4. 版本演進（你做的優化脈絡）

### 4.1 `optimized`（參數層）

在 `main_parallel_optimized.py` 看到：

- 降 `clip_epsilon`（0.2 → 0.1）
- 增 `batch_size`
- 降 `learning_rate`
- 提升 `value_coefficient`
- 調整 `entropy_coefficient`

目標是降低策略更新震盪，提高 value 學習穩定度。

### 4.2 `enhanced`（方法層）

在 `ppo_agent_atari_parallel_enhanced.py` 你加了：

- `RewardShapingWrapper`
  - 每步小 bonus（前期引導）
- 動態 entropy coefficient（隨訓練進度遞減）
- 強調訓練環境 shaping、測試環境盡量乾淨

這是典型「訓練引導 vs 評估一致性」取捨。

### 4.3 `balanced`（任務層）

在 `ppo_agent_atari_parallel_balanced.py` 你做了兩個有辨識度的改造：

1. `AtariActionWrapper`：把策略動作映射成 Enduro 實戰動作子集
2. `RewardShapingWrapper`：強化生存與超車訊號

等於把「原始 9 動作」轉成更任務導向的控制子空間，降低探索難度。

---

## 5. Inference / 錄影流程

`main_parallel_balanced_inference.py` 與 `..._pureInference.py` 提供了：

- 固定 seed 的可重現推論
- 載入既有 checkpoint
- `RecordVideo` 錄影
- 逐回合 reward 輸出

這讓你不只可訓練，也能有 demo 與報告素材。

---

## 6. 你在報告中的理論重點（對應實作）

從 `RL_lab3_report.pdf` 可看出你理解重點：

- PPO 是 on-policy
- clip objective 控制更新幅度，避免策略一步走太遠
- GAE-lambda 在 bias-variance 間折衷
- lambda 越大越看長期回報，但訓練可能更不穩

這些都能在你的實作（ratio/clamp、GAE buffer）找到對應。

---

## 7. 典型訓練參數風格（Enduro）

你常用配置趨勢：

- `num_envs`: 12（parallel）
- `horizon`: 128
- `update_sample_count`: 與 `num_envs * horizon` 同量級
- `clip_epsilon`: 0.1~0.2
- `learning_rate`: 5e-5~2.5e-4
- `entropy_coefficient`: 0.01~0.03（部分版本動態遞減）

這些設計都指向：在 Enduro 上追求訓練穩定與可持續進步。

---

## 8. 建議複習路徑

### 路徑 A（從基礎到進階）

1. `ppo_agent_atari.py`
2. `main.py`
3. `ppo_agent_atari_parallel.py`
4. `main_parallel.py`
5. `ppo_agent_atari_parallel_enhanced.py`
6. `ppo_agent_atari_parallel_balanced.py`

### 路徑 B（結果導向）

1. 先讀 `main_parallel_balanced.py` 了解最佳化配置
2. 看 `..._inference.py` 了解 checkpoint 如何驗證
3. 再回推 `balanced/enhanced` agent 細節

---

## 9. 常用指令

```bash
cd Lab3/Question

# baseline PPO
python main.py

# parallel PPO
python main_parallel.py

# enhanced
python main_parallel_enhanced.py

# balanced
python main_parallel_balanced.py

# inference / 錄影
python main_parallel_balanced_pureInference.py
python main_parallel_balanced_inference.py
```

---

## 10. Lab3 可報告化貢獻摘要

- 完成 PPO 單環境與多環境版本
- 完成 Enduro 任務導向優化（action mapping + reward shaping）
- 完成參數與方法兩層次優化（optimized + enhanced + balanced）
- 完成推論與影片輸出流程
- 理論問答與實作流程可互相對照（on-policy、clip、GAE）

Lab3 的價值在於：你不只「實作 PPO」，而是把它做成一條可迭代實驗線。
