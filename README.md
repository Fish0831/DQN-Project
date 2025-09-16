# 深度強化學習 DQN 專案 (Deep Q-Network for Pricing Game)


本專案實作 **深度強化學習 (Deep Q-Network, DQN)**，並應用於一個模擬的 **雙邊市場定價賽局 (Cournot-like Pricing Game)**(根據Analyzing the game pricing mechanism of data assets: Theoretical evidence considering market structure and competitive characteristics這篇論文)。  
Agent 透過探索與學習，嘗試在不同的市場參數下調整策略 (F, f, β1, β2, c1, c2, α, t, k)，以最大化 Reward。

---

## 📌 專案特色
- **從零開始手刻 DQN**
  - Policy Network / Target Network
  - Experience Replay Buffer
  - ε-Greedy 探索策略
- **環境建模**
  - 狀態向量 (state) = `[β1, β2, c1, c2, α, t, k, F, f]`，共 9 維  
  - 動作空間 (action space) = 3^9 = **19,683 個組合**
  - 使用 `np.clip` 限制狀態範圍，避免無效數值
- **獎勵函數 (Reward Function)**
  - 基於市場價格、成本、市佔率、平台投資與抽成比例  
  - 設計避免分母接近 0 的數值爆炸  
  - 公式如下：  

    ```
    reward = α * (p1 * x1 + p2 * x2) + 2F - (k * f^2) / 2
    ```

- **模型比較**
  - 訓練完成後，DQN 會輸出最佳參數組合  
  - 同時實作窮舉法 (brute force) 找全域最佳解，驗證 DQN 表現  

---

## ⚙️ 專案結構
