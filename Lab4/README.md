# Lab4：CarRacing TD3（基礎版 → Improved → Parallel）

> 本 README 由 ChatGPT（GPT-5.3-Codex）依據 `Lab4/src` 程式與既有說明文件整理生成，供複習與 NotebookLM 使用。

## 1. Lab 目標與任務定位

根據 `Lab4-Guide.pdf` 與 `Lab4-TD3.pdf`，Lab4 核心是：

- 在 `CarRacing-v2` 上完成 TD3
- 理解 DDPG 與 TD3 差異（三大技巧）
- 完成 actor-critic、target network、soft update、replay buffer 全流程

你的實作已從基礎版一路擴展到 improved 與 parallel，且留有完整中文解說文件。

---

## 2. 目錄重點

主要工作在 `Lab4/src/`：

- 基礎版
  - `td3_agent_CarRacing.py`
  - `main.py`
- 改進版
  - `td3_agent_CarRacing_improved.py`
  - `main_improved.py`
- 並行版
  - `td3_agent_CarRacing_parallel.py`
  - `main_parallel.py`
- 基底與模型
  - `base_agent.py`
  - `models/`
  - `replay_buffer/`
  - `environment_wrapper/`
- 文件（非常豐富）
  - `ANSWERS_TO_QUESTIONS.md`
  - `README_IMPROVEMENTS.md`
  - `ADVANCED_OPTIMIZATION_GUIDE.md`

---

## 3. 基礎版 TD3 實作重點

`td3_agent_CarRacing.py` 具備標準 TD3 骨架：

- 雙 critic（`critic_net1`, `critic_net2`）
- target actor/critic
- target policy smoothing（`policy_noise`, `noise_clip`）
- delayed policy update（`update_freq`）
- soft target update（`tau`）

環境包裝為 `CarRacingEnvironment(N_frame=4)`，把像素觀測堆疊後送入網路。

---

## 4. improved 版：你做的具體強化

### 4.1 損失與穩定性

在 `td3_agent_CarRacing_improved.py`：

- `MSELoss` → `SmoothL1Loss`（可切換）
- actor/critic update 加入 gradient clipping

### 4.2 訓練配置調整（`main_improved.py`）

相對基礎版，你做了典型穩定化調參：

- `batch_size` 提高
- `warmup_steps` 延長
- `learning_rate` 降低
- `replay_buffer_capacity` 擴大

### 4.3 文件化非常完整

你把為什麼這樣改寫得很清楚：

- `README_IMPROVEMENTS.md`
- `ANSWERS_TO_QUESTIONS.md`
- `ADVANCED_OPTIMIZATION_GUIDE.md`

尤其 `ANSWERS_TO_QUESTIONS.md` 對新手非常友善，從 dtype、shape、target no-grad 到 clamp/clip 都有微觀示例。

---

## 5. parallel 版：資料蒐集吞吐量升級

`td3_agent_CarRacing_parallel.py` 是在 improved 基礎上擴展：

- 多個 `CarRacingEnvironment` 同步蒐集
- 每個環境有獨立 exploration noise 狀態
- 共用 replay buffer，提升樣本多樣性與 wall-clock throughput
- 保留 improved 的更新策略（loss、裁剪等）

`main_parallel.py` 可設定 `num_envs`，並輸出配置摘要。

---

## 6. 你已建立的「版本對照」思維

這個 Lab 最大價值之一是可比較性：

- baseline：先保證標準 TD3 正確
- improved：先解穩定性
- parallel：再解效率

這種「先 correctness、再 stability、最後 throughput」的順序非常好，適合研究與專案延伸。

---

## 7. 建議執行指令

```bash
cd Lab4/src

# 基礎版
python main.py

# 改進版
python main_improved.py

# 並行版
python main_parallel.py
```

---

## 8. 複習路徑建議

### 路徑 A（概念優先）

1. `Lab4-TD3.pdf`
2. `td3_agent_CarRacing.py`
3. `ANSWERS_TO_QUESTIONS.md`
4. `td3_agent_CarRacing_improved.py`
5. `td3_agent_CarRacing_parallel.py`

### 路徑 B（工程優先）

1. 直接看 `main_improved.py` / `main_parallel.py`
2. 回頭追對應 agent 的 update 流程
3. 用 `ADVANCED_OPTIMIZATION_GUIDE.md` 校對調參理由

---

## 9. 常見排錯重點

- loss 爆炸 / NaN：
  - 降 learning rate
  - 檢查 gradient clipping 是否生效
  - 檢查 reward scaling

- 動作超界：
  - 檢查 actor 輸出後 `clip/clamp`
  - 檢查 target policy smoothing 後的範圍限制

- 訓練很慢：
  - 用 `main_parallel.py`
  - 降 eval 頻率
  - 調整 batch 與 num_envs 的平衡

---

## 10. Lab4 可報告化貢獻摘要

- 完成標準 TD3（雙 critic、delayed update、target smoothing）
- 針對 CarRacing 實作穩定化改良（SmoothL1 + grad clipping + 調參）
- 擴展到並行資料蒐集版本
- 完整產出技術文件，含「為什麼這樣改」的微觀解釋

Lab4 的成果很適合當你「連續控制 RL 工程化能力」的代表作品。
