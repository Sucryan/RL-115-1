# RL-115-1 總覽（Lab1 ~ Lab4 + Final 專案）

> 本 README 由 ChatGPT（GPT-5.3-Codex）根據目前工作區內容整理生成，目的是讓你未來複習與 NotebookLM 匯入時可快速建立全局脈絡。

## 1. 專案整體地圖

這個工作區可分成三層：

1. **課程 Lab 主線**：`Lab1/`, `Lab2/`, `Lab3/`, `Lab4/`
2. **Final 專案與延伸實驗**：`final/`
3. **各 Lab 的提交版本/備份/額外資料**（例如 `RL_LAB*_...`、zip、log）

你在技術主線上是明確遞進的：

- Lab1：value function 近似與 TD 基礎
- Lab2：value-based deep RL（DQN family）
- Lab3：policy gradient（PPO + GAE + parallel）
- Lab4：continuous control（TD3）
- Final：racecar_gym 多版本實作（custom PPO + SB3 pipeline）

---

## 2. 各 Lab 核心成果（快速版）

### Lab1（2048 + TD(0) + n-tuple）

- 代表檔：`Lab1/2048_noAvg.cpp`, `Lab1/2048_avg.cpp`
- 核心能力：
  - before/after-state
  - TD(0) 回溯更新
  - pattern-based value approximation
- 已整理：`Lab1/README.md`

### Lab2（Atari DQN 系列 + Parallel Rollout）

- 主要工作區：`Lab2/Question/`
- 核心能力：
  - DQN / DDQN / Dueling
  - epsilon-greedy + replay + target net
  - AsyncVectorEnv 平行收集
  - 評估邏輯與 gym 相容性修復
- 已整理：`Lab2/README.md`

### Lab3（Atari PPO 系列）

- 主要工作區：`Lab3/Question/`
- 核心能力：
  - PPO clip objective
  - GAE-lambda
  - 單環境→多環境
  - enhanced / balanced 任務導向優化
  - inference + 錄影流程
- 已整理：`Lab3/README.md`

### Lab4（CarRacing TD3）

- 主要工作區：`Lab4/src/`
- 核心能力：
  - 雙 critic + delayed policy update + target smoothing
  - improved（SmoothL1、梯度裁剪、調參）
  - parallel（多環境蒐集）
  - 技術文檔化（問題解答、優化指南）
- 已整理：`Lab4/README.md`

---

## 3. Final 專案位置與角色

`final/final_project_env/` 是你將課堂能力工程化到 racecar 競賽場景的延伸：

- 保留/擴充自 Lab3 風格 PPO agent（`agent/`）
- 額外建立 SB3 pipeline（`agent_sb3/`）
- 有完整 setup、quick reference、implementation summary

此資料夾原本已存在多份 README 與說明文件，不在本次「Lab README 重整」內重寫，但建議作為課程總結的重要一章。

---

## 4. 推薦複習順序（給你自己 + NotebookLM）

### 4.1 橫向（演算法演進）

1. `Lab1/README.md`（值函數與 bootstrap 直覺）
2. `Lab2/README.md`（value-based deep RL）
3. `Lab3/README.md`（policy optimization）
4. `Lab4/README.md`（continuous control actor-critic）

### 4.2 縱向（工程能力演進）

1. 先確認 baseline correctness
2. 再做 training stability（loss、參數、更新邏輯）
3. 最後做 throughput（parallel rollout / multi-env）

這條線在 Lab2~Lab4 都看得到。

---

## 5. NotebookLM 匯入建議

建議優先匯入：

- 本檔：`README.md`
- 各 Lab：
  - `Lab1/README.md`
  - `Lab2/README.md`
  - `Lab3/README.md`
  - `Lab4/README.md`
- 額外補充（可選）：
  - `Lab2/Question/README_PARALLEL_DQN.md`
  - `Lab2/Question/PARALLEL_DQN_EXPLANATION.md`
  - `Lab4/src/ADVANCED_OPTIMIZATION_GUIDE.md`
  - `final/final_project_env/describe_md_files/*.md`

---

## 6. 本次整理輸出清單

本次新增（由 ChatGPT 生成）：

- `Lab1/README.md`
- `Lab2/README.md`
- `Lab3/README.md`
- `Lab4/README.md`
- `README.md`（本檔）

以上內容以「可讀、可追溯、可複習」為目的，盡量對齊你原始文件與註解脈絡，避免脫離實際實作。
