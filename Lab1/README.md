# Lab1：2048 + Temporal Difference Learning（TD(0) + n-tuple）

> 本 README 由 ChatGPT（GPT-5.3-Codex）依據此資料夾現有程式碼、PDF 與註解整理生成，供複習與 NotebookLM 使用。

## 1. Lab 目標與任務定位

根據 `Lab1-Guide.pdf` 與 `Lab1-TD.pdf`，這個 Lab 的核心是：

- 用 **TD(0)** 學習 2048 的價值函數
- 用 **n-tuple network（pattern features + weight tables）** 近似價值
- 理解並實作：
  - before-state / after-state 差異
  - action selection（估值 + immediate reward）
  - TD target / TD error
  - 反向回溯更新（從 episode 終點往回）

你目前的程式是以 `TDL2048-Demo` 為基底做實作與改造，並保留了大量中文註解，有助於複習。

---

## 2. 目錄與版本意義

此資料夾可視為三個版本/用途：

- `2048_noAvg.cpp`：主要 TD(0) 基礎版（更新後再重新 estimate）
- `2048_avg.cpp`：更新邏輯小改版（`update` 回傳值直接作為下一步 bootstrap）
- `2048_avg` / `2048_noAvg` / `2048_sample`：編譯後執行檔或樣例程式
- `demo/`：示範內容
- `Lab1-Guide.pdf`, `Lab1-TD.pdf`：課程說明與作業規格

---

## 3. 核心實作架構（程式層）

### 3.1 主要類別職責

- `board`
  - 4x4 棋盤（以 64-bit bitboard 表示）
  - 提供 `move()`、`popup()`、`init()` 等遊戲機制

- `state`
  - 封裝單一步驟資訊：
    - before state
    - after state
    - action
    - reward
    - value estimate
  - `assign(b)` 會嘗試對 `b` 套 action，無效動作回傳 invalid

- `feature` / `pattern`
  - n-tuple network 的特徵與權重表
  - 以索引方式查表估值與更新

- `learning`
  - 聚合多個 feature
  - `estimate(board)`：加總所有 tuple 的估值
  - `select_best_move(board)`：4 動作沙盤推演取最大
  - `update_episode(path, alpha)`：TD 回溯更新
  - `make_statistic()`：每 N 場輸出平均分數與各 tile 到達率
  - `save()` / `load()`：權重二進位序列化

### 3.2 動作選擇邏輯（對應 pseudo-code）

`select_best_move()` 做法：

1. 建立 4 個候選動作（up/right/down/left）
2. 若動作合法：
   - 計算 `estimate(after_state) + reward`
3. 取 value 最大者作為 best action

這對應你註解中的「4 次 move 沙盤推演」。

### 3.3 TD(0) 更新邏輯

你的 `update_episode(path, alpha)` 都是從 episode 末端往前回推：

- 初始化 terminal bootstrap 值 `V_s_p = 0`
- 對每個 state 計算：
  - `u = reward + V_s_p - estimate(before_state)`
- 更新 `before_state` 的 value table

兩版差異：

- `2048_noAvg.cpp`：
  - `update(...)` 後，再呼叫 `estimate(...)` 取新值當 `V_s_p`
- `2048_avg.cpp`：
  - 直接用 `update(...)` 回傳值作 `V_s_p`

可把這視為你在嘗試不同 bootstrap 寫法。

---

## 4. 訓練流程（從 `main()` 讀）

每局流程：

1. `b.init()` 初始化盤面
2. 迴圈直到沒有合法動作：
   - `best = select_best_move(b)`
   - `path.push_back(best)`
   - 若合法：
     - 累計 reward
     - `b = best.after_state()`
     - `b.popup()` 隨機生新 tile
3. episode 結束後：
   - `update_episode(path, alpha)`
   - `make_statistic(...)`
   - `path.clear()`

預設訓練參數（兩版近似）：

- `alpha = 0.1`
- `total = 100000`（training episodes）

---

## 5. feature/pattern 設計重點（你做過的實驗脈絡）

程式中可看到你嘗試的 pattern 家族：

- L 形
- 方塊
- 直線（註解中有開關）
- 小型特殊 pattern（如 `{1,5,6}`、`{0,1,2,5,9}`）

代表你有在做 **feature engineering**，這也是 2048 n-tuple 是否有效的關鍵。

---

## 6. 模型儲存/載入

- `load("weight_demo_3.bin")`（`2048_avg.cpp`）
- `save("weight.bin")`（`2048_avg.cpp`）
- `save("weight_default.bin")`（`2048_noAvg.cpp`）

注意：

- 載入前要先 `add_feature(...)`，否則 feature count 對不上
- 權重檔與 pattern 定義必須一致，否則會出現不相容

---

## 7. 編譯與執行建議

可用（範例）：

```bash
cd Lab1
g++ -std=c++11 -O3 -g -o 2048_noAvg 2048_noAvg.cpp
g++ -std=c++11 -O3 -g -o 2048_avg 2048_avg.cpp

./2048_noAvg
# 或
./2048_avg
```

若編譯器版本較新，也可改 `-std=c++17`。

---

## 8. 與課程 PDF 對應的複習提綱

建議複習順序：

1. `Lab1-TD.pdf`：先建立 TD(0)、before/after-state 心智模型
2. `Lab1-Guide.pdf`：確認作業要求與評分重點
3. `2048_noAvg.cpp`：讀你最基礎且完整的版本
4. `2048_avg.cpp`：對照更新策略差異

可自問：

- 為什麼更新的是 `V(before_state)`？
- 為什麼 action selection 用 `reward + V(after_state)`？
- pattern 的選擇如何影響高 tile 到達率？

---

## 9. 常見問題與排錯

- 分數不漲 / 發散：
  - 檢查 `alpha` 是否過大
  - 檢查 update 是否誤更新到錯誤 state（before vs after）

- 讀檔失敗：
  - feature 數量或順序改過但沿用舊權重

- 統計數值怪異：
  - 檢查 episode 結束條件
  - 檢查 `path` 是否每局清空

---

## 10. 你在 Lab1 完成了什麼（可放進報告摘要）

- 完成 2048 TD(0) + n-tuple 核心流程
- 實作動作估值與最佳動作選擇
- 實作 episode 反向更新
- 實作統計輸出（mean / max / 各 tile 達成率）
- 嘗試多種 pattern 設計與更新寫法（avg / noAvg）

這份 Lab1 對後續 DQN、PPO、TD3 的共同價值是：你已經建立了「值函數估計 + bootstrap 更新」的底層直覺。
