import numpy as np
import random
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
from itertools import product
from tqdm.auto import trange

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
n_episodes = 1000         # 總訓練回合數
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
learning_rate = 1e-3  # 建議初始學習率

"""## 即時報酬函數

### Reward Function
"""

def get_reward(F, f, beta1, beta2, c1, c2, alpha, t, k):

    if abs(1 - alpha) < 1e-6:
      return -9999  #  # 避免除以 0 的爆炸

    delta_b = beta1 - beta2
    delta_c = c2 - c1
    A = 9 * k * t - 2 * alpha * (delta_b ** 2)

    # 產品價格
    p1 = t + (3*c1 + c2) / (3 * (1 - alpha)) + (alpha * delta_c * delta_b) / (6 * (1 - alpha) * A)
    p2 = t + (c1 + 2*c2) / (3 * (1 - alpha)) - (alpha * delta_c * delta_b) / (6 * (1 - alpha) * A)

    # 市佔率
    x1 = 0.5 + delta_c / (6 * t * (1 - alpha)) + alpha * delta_c * delta_b / (12 * t * (1 - alpha) * A)
    x2 = 1.0 - x1

    # 強制讓市佔率為正,避免得到負數
    x1 = max(0.0, min(1.0, x1))
    x2 = 1.0 - x1  # 保險起見，也裁一下
    x2 = max(0.0, min(1.0, x2))


    # reward
    reward = alpha * (p1 * x1 + p2 * x2) + 2 * F - (k * f ** 2) / 2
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

num_trials = 5       # 重複實驗次數
n_episodes = 1000     # 每次訓練回合數

all_dqn_rewards = []  # 存每次實驗的 DQN reward
all_best_rewards = [] # 存窮舉最佳 reward

for trial in range(num_trials):
    print(f"\n==============================")
    print(f"🚀 開始第 {trial+1}/{num_trials} 次實驗")
    print(f"==============================")

    # 重新初始化網路 & optimizer
    policy_net = DQNNet(input_dim, num_actions).to(device)
    target_net = DQNNet(input_dim, num_actions).to(device)
    target_net.load_state_dict(policy_net.state_dict())
    target_net.eval()
    optimizer = torch.optim.Adam(policy_net.parameters(), lr=learning_rate)
    memory = ReplayBuffer(buffer_size)

    epsilon = 1.0

    # -----------------------------
    # 主訓練迴圈
    # -----------------------------
    for episode in trange(1, n_episodes + 1, desc=f"第 {trial+1} 次實驗訓練中...", leave=False):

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

            # 儲存經驗到 Replay Buffer
            done = (t == n_steps - 1)
            memory.push(state_np, action_index, reward, next_state, done)

            # 更新狀態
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
        epsilon = max(0.05, epsilon * 0.995)

    # -----------------------------
    # 訓練完成後 → 評估
    # -----------------------------
    with torch.no_grad():
        fixed_state = np.array([beta1, beta2, c1, c2, alpha, t, k, F_init, f_init], dtype=np.float32)
        state_tensor = torch.from_numpy(fixed_state).unsqueeze(0).float().to(device)
        best_action_index = policy_net(state_tensor).argmax().item()
        delta = np.array(action_space[best_action_index], dtype=np.float32)
        next_state = np.clip(fixed_state + delta, state_min, state_max)

        b1, b2, c1_, c2_, a_, t_, k_, F_, f_ = next_state
        dqn_reward = get_reward(F_, f_, b1, b2, c1_, c2_, a_, t_, k_)

    # 找窮舉最佳解
    best_reward = -float("inf")
    for delta in action_space:
        delta = np.array(delta, dtype=np.float32)
        next_state = np.clip(fixed_state + delta, state_min, state_max)
        b1, b2, c1_, c2_, a_, t_, k_, F_, f_ = next_state
        reward = get_reward(F_, f_, b1, b2, c1_, c2_, a_, t_, k_)
        best_reward = max(best_reward, reward)

    all_dqn_rewards.append(dqn_reward)
    all_best_rewards.append(best_reward)

    print(f"第 {trial+1} 次實驗結果：DQN Reward = {dqn_reward:.4f} | 窮舉最佳 Reward = {best_reward:.4f}")

# -----------------------------
# 最終平均結果
# -----------------------------
avg_dqn_reward = np.mean(all_dqn_rewards)
avg_best_reward = np.mean(all_best_rewards)
percentage = (avg_dqn_reward / avg_best_reward) * 100

print("\n===============================")
print(f"10 次實驗平均 DQN Reward = {avg_dqn_reward:.4f}")
print(f"10 次實驗平均最佳 Reward = {avg_best_reward:.4f}")
print(f"📈 DQN Reward 平均佔最佳解的 {percentage:.2f}%")
print("===============================")


