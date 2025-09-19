import numpy as np
import random
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
from itertools import product
from tqdm.auto import trange

""" 
β1, β2 : 資料利用能力（M1、M2）
c1, c2 : 成本控制能力（M1、M2）
Δc = c2 - c1 : 成本差距
Δβ = β1 - β2 : 資料能力差距
F : 資料固定收費
α : 分潤比例（供應商可抽成）
k : 資料服務成本因子
t : 消費者偏好成本
f : 資料服務強度
"""

# 固定參數（用於初始化環境）
beta1 = 0.4
beta2 = 0.3
delta_b = beta1 - beta2

c1 = 1
c2 = 2
delta_c = c2 - c1

alpha = 0.02
k = 0.2
t = 0.2

# 初始化迴圈訓練參數
n_episodes = 3000        # 總訓練回合數
batch_size = 64             # 每次訓練的樣本數
gamma = 0.99                # 折扣因子
epsilon = 1.0
target_update_freq = 100     # 每 N 回合同步 target_net
n_steps = 150

# 為每個 state 參數 設定合適的範圍(Difference)
beta1_space = np.linspace(0.2, 1.0, 17) # M₁ 的資料利用能力
beta2_space = np.linspace(0.2, 1.0, 17) # M₂ 的資料利用能力
c1_space = np.linspace(0.5, 5.0, 10)  # M₁ 的成本參數
c2_space = np.linspace(0.5, 5.0, 10)  # M₂ 的成本參數
alpha_space = np.linspace(0.01, 0.5, 50)  # 供應商抽成比例
t_space = np.linspace(0.5, 1.0, 20) # 單位營運成本
k_space = np.linspace(0.05, 1.0, 20) # 平台投資成本係數
F_init = 0.5
f_init = 0.5

#state 範圍上限與下限
state_min = np.array([0.0, 0.0, 0.0, 0.0, 0.01, 0.01, 0.01, 0.1, 0.1])
state_max = np.array([1.0, 1.0, 5.0, 5.0, 0.5, 1.0, 1.0, 3.0, 3.0])




# 為每個參數定義一個變化範圍與步距
delta_beta1_space = [-0.05, 0.0, 0.05]
delta_beta2_space = [-0.05, 0.0, 0.05]
delta_c1_space = [-0.5,  0.0, 0.5]
delta_c2_space = [-0.5,  0.0, 0.5]
delta_alpha_space = [-0.01, 0.0, 0.01]
delta_t_space = [-0.05, 0.0, 0.05]
delta_k_space = [-0.05, 0.0, 0.05]
delta_F_space = [-0.1, 0.0, 0.1]
delta_f_space = [-0.1, 0.0, 0.1]

action_space = list(product(
    delta_beta1_space,
    delta_beta2_space,
    delta_c1_space,
    delta_c2_space,
    delta_alpha_space,
    delta_t_space,
    delta_k_space,
    delta_F_space,
    delta_f_space
))


buffer_size = 10000
input_dim = 9        # state 長度(state = [beta1, beta2, c1, c2, alpha, t, k, F, f])
num_actions = len(action_space) # # 即 3^9 = 19683
learning_rate = 1e-3  # 初始學習率

"""## 即時報酬函數

### Reward Function
"""
def get_reward(F, f, beta1, beta2, c1, c2, alpha, t, k):


    # 避免 alpha 過大導致除以 0
    if abs(1 - alpha) < 1e-3:   
        return -1000

    delta_b = beta1 - beta2
    delta_c = c2 - c1
    A = 9 * k * t - 2 * alpha * (delta_b ** 2)

    # 若 A 太小，避免數值爆炸
    if abs(A) < 1e-3:
        return -1000

    # 計算價格
    p1 = t + (3 * c1 + c2) / (3 * (1 - alpha)) + (alpha * delta_c * delta_b) / (6 * (1 - alpha) * A)
    p2 = t + (c1 + 2 * c2) / (3 * (1 - alpha)) - (alpha * delta_c * delta_b) / (6 * (1 - alpha) * A)

    # clamp 價格，避免過高或為負
    p1 = max(0.0, min(p1, 100.0))
    p2 = max(0.0, min(p2, 100.0))

    # 計算市佔率
    x1 = 0.5 + delta_c / (6 * t * (1 - alpha)) + alpha * delta_c * delta_b / (12 * t * (1 - alpha) * A)
    x1 = max(0.0, min(x1, 1.0))
    x2 = 1.0 - x1

    # 計算 reward
    reward = alpha * (p1 * x1 + p2 * x2) + 2 * F - (k * f ** 2) / 2

    # 避免 reward 出現爆大數，限制範圍
    reward = max(-1000, min(reward, 1000))

    return reward


"""## 定義DQN Network"""

class DQNNet(nn.Module):
    def __init__(self, input_dim, output_dim):
      super(DQNNet, self).__init__()
      self.fc1 = nn.Linear(input_dim, 128)
      self.fc2 = nn.Linear(128,128)
      self.fc3 = nn.Linear(128, output_dim)
    def forward(self, x) :
      x = torch.relu(self.fc1(x))
      x = torch.relu(self.fc2(x))
      return self.fc3(x)

"""## 定義 Experience Replay Buffer"""

class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        return (
            np.vstack(states),
            np.array(actions),
            np.array(rewards, dtype=np.float32),
            np.vstack(next_states),
            np.array(dones, dtype=np.float32)
        )

    def __len__(self):
        return len(self.buffer)

"""##　初始化Networks 與 Optimizer"""

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


policy_net = DQNNet(input_dim, num_actions).to(device)
target_net = DQNNet(input_dim, num_actions).to(device)
target_net.load_state_dict(policy_net.state_dict())
target_net.eval()

optimizer = torch.optim.Adam(policy_net.parameters(), lr=learning_rate)


memory = ReplayBuffer(buffer_size)

"""## 主訓練迴圈"""
if __name__ == "__main__":
    for episode in trange(1, n_episodes + 1, desc="訓練中...", leave=True):

        # 初始化F, f
        F = F_init
        f = f_init

        # 初始狀態
        state = [beta1, beta2, c1, c2, alpha, t, k, F, f]
        state_np = np.array(state, dtype=np.float32)

        for t in range(n_steps):
            # epsilon greedy choose action
            if random.random() < epsilon:
                action_index = random.randrange(num_actions)
            else:
                with torch.no_grad():
                    state_tensor = torch.from_numpy(state_np).unsqueeze(0).float().to(device)
                    action_index = policy_net(state_tensor).argmax().item()

            # 根據動作計算下一個 state
            delta = np.array(action_space[action_index], dtype=np.float32)
            next_state = np.clip(state_np + delta, state_min, state_max)

            # 計算 reward
            new_beta1, new_beta2, new_c1, new_c2, new_alpha, new_t, new_k, new_F, new_f = next_state
            reward = get_reward(new_F, new_f, new_beta1, new_beta2, new_c1, new_c2, new_alpha, new_t, new_k)

            # 儲存經驗
            done = True if t == n_steps - 1 else False
            memory.push(state_np, action_index, reward, next_state, done)

            # 更新 state
            state_np = next_state.copy()

            # 訓練
            if len(memory) >= batch_size:
                batch_states, batch_actions, batch_rewards, batch_next_states, batch_dones = memory.sample(batch_size)
                states_tensor = torch.from_numpy(batch_states).to(device).float()
                action_tensors = torch.tensor(batch_actions, dtype=torch.int64).unsqueeze(1).to(device)
                rewards_tensor = torch.tensor(batch_rewards, dtype=torch.float32).unsqueeze(1).to(device)
                next_states_tensor = torch.from_numpy(batch_next_states).to(device).float()
                dones_tensor = torch.tensor(batch_dones, dtype=torch.float32).unsqueeze(1).to(device)

                q_pred = policy_net(states_tensor).gather(1, action_tensors)
                with torch.no_grad():
                    q_next = target_net(next_states_tensor).max(1)[0].unsqueeze(1)
                    q_target = rewards_tensor + gamma * q_next * (1 - dones_tensor)

                loss = nn.MSELoss()(q_pred, q_target)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        # 更新 target network
        if episode % target_update_freq == 0:
            target_net.load_state_dict(policy_net.state_dict())

        # epsilon 衰減
        epsilon = max(0.05, 1.0 - episode / (n_episodes * 0.8))


"""## 輸出結果"""

# =============================
# 🧠 1. 模型訓練完成後：DQN 推論
# =============================
print("✅ 訓練完成！正在尋找 DQN 最佳解...")

with torch.no_grad():
    # 用訓練用的初始狀態進行推論
    fixed_state = np.array([beta1, beta2, c1, c2, alpha, t, k, F_init, f_init], dtype=np.float32)
    state_tensor = torch.from_numpy(fixed_state).unsqueeze(0).float().to(device)

    best_action_index = policy_net(state_tensor).argmax().item()
    delta = np.array(action_space[best_action_index], dtype=np.float32)
    next_state = np.clip(fixed_state + delta, state_min, state_max)

    # 拆解 next_state 為完整輸入
    b1, b2, c1_, c2_, a_, t_, k_, F_, f_ = next_state
    best_q = policy_net(state_tensor)[0][best_action_index].item()
    best_reward = get_reward(F_, f_, b1, b2, c1_, c2_, a_, t_, k_)

param_names = ["β1", "β2", "c1", "c2", "α", "t", "k", "F", "f"]
print("\n🤖 DQN 學到的最佳參數組合（next_state）：")
for name, value in zip(param_names, next_state):
    print(f"{name} = {value:.4f}")
print(f"Q-value = {best_q:.4f}   （長期累積報酬估計值）")
print(f"單步 Reward = {best_reward:.4f}   （即時 payoff）")

# =============================
# 🧮 2. 模擬完整 Episode → 累積 Reward
# =============================
state = fixed_state.copy()
total_reward = 0
step_rewards = []

for step in range(n_steps):
    with torch.no_grad():
        state_tensor = torch.from_numpy(state).unsqueeze(0).float().to(device)
        action_index = policy_net(state_tensor).argmax().item()
    delta = np.array(action_space[action_index], dtype=np.float32)
    state = np.clip(state + delta, state_min, state_max)

    # 單步 reward
    r = get_reward(*state[-2:], *state[:7])
    step_rewards.append(r)
    total_reward += r

print("\n📈 DQN Episode 模擬結果：")
print(f"   ▸ Episode 累積 Reward = {total_reward:.4f}")
print(f"   ▸ 平均每步 Reward = {total_reward / n_steps:.4f}")
print(f"   ▸ 最後一步 Reward = {step_rewards[-1]:.4f}")

# =============================
# 🎲 3. Baseline 隨機策略 → 累積 Reward
# =============================
random_rewards = []
for ep in range(20):  # 測試 20 個隨機 episode
    state = fixed_state.copy()
    ep_reward = 0
    for step in range(n_steps):
        action_index = random.randrange(num_actions)  # 隨機選動作
        delta = np.array(action_space[action_index], dtype=np.float32)
        state = np.clip(state + delta, state_min, state_max)
        r = get_reward(*state[-2:], *state[:7])
        ep_reward += r
    random_rewards.append(ep_reward)

baseline_avg = np.mean(random_rewards)
print("\n🎲 Baseline 隨機策略結果：")
print(f"   ▸ 平均 Episode 累積 Reward = {baseline_avg:.4f}")

# =============================
# ✅ 4. 成功判斷
# =============================
if total_reward > baseline_avg:
    print("\n🎉 評估結果：DQN 學到的策略明顯優於隨機策略 → 訓練成功！")
else:
    print("\n⚠️ 評估結果：DQN 與隨機策略差不多 → 可能還需要調整超參數或增加訓練。")

# 儲存模型
torch.save(policy_net.state_dict(), "policy_net.pth")


