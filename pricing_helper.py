import torch
import numpy as np
from dqn_model import DQNNet  
from action_space_def import action_space  

# 1️⃣ 載入模型
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
policy_net = DQNNet(input_dim=9, output_dim=len(action_space)).to(device)
policy_net.load_state_dict(torch.load("policy_net.pth"))
policy_net.eval()
F_init = 0.5
f_init = 0.5

# 2️⃣ 定義小助手
def recommend_pricing(policy_net, action_space, device, 
                      beta1, beta2, c1, c2, alpha, t, k,
                      init_F=0.5, init_f=0.5):


    # 建立完整的 state 向量（長度 9）
    state = [beta1, beta2, c1, c2, alpha, t, k, init_F, init_f]
    state_np = np.array(state, dtype=np.float32)

    # 轉成 tensor
    state_tensor = torch.tensor(state_np).unsqueeze(0).float().to(device)

    # 推論最佳 action
    with torch.no_grad():
        q_values = policy_net(state_tensor)
        best_action_index = q_values.argmax().item()
        best_q_value = q_values[0][best_action_index].item()
        best_F = F_init + action_space[best_action_index][7]
        best_f = f_init + action_space[best_action_index][8]


    # 回傳結果
    print("📥 輸入市場參數：")
    print(f"β1={beta1:.2f}, β2={beta2:.2f}, c1={c1:.2f}, c2={c2:.2f}, α={alpha:.2f}, t={t:.2f}, k={k:.2f}")
    print("📤 推薦定價策略：")
    print(f"F = {best_F:.2f}, f = {best_f:.2f}")
    print(f"Q-value = {best_q_value:.4f}")
    return best_F, best_f, best_q_value


# 3️⃣ 測試使用
recommend_pricing(policy_net, action_space, device,
                  beta1=0.5, beta2=0.9, c1=1.5, c2=3,
                  alpha=0.01, t=1.0, k=0.2)
