import numpy as np
from itertools import product

# ✅ 定義 state 的上下限（for np.clip 用）
state_min = np.array([0.0, 0.0, 0.0, 0.0, 0.01, 0.01, 0.01, 0.1, 0.1], dtype=np.float32)
state_max = np.array([1.0, 1.0, 5.0, 5.0, 0.5, 1.0, 1.0, 3.0, 3.0], dtype=np.float32)

# ✅ 各參數的變化範圍（Δ）
delta_beta1_space  = [-0.05, 0.0, 0.05]
delta_beta2_space  = [-0.05, 0.0, 0.05]
delta_c1_space     = [-0.5,  0.0, 0.5]
delta_c2_space     = [-0.5,  0.0, 0.5]
delta_alpha_space  = [-0.01, 0.0, 0.01]
delta_t_space      = [-0.05, 0.0, 0.05]
delta_k_space      = [-0.05, 0.0, 0.05]
delta_F_space      = [-0.1, 0.0, 0.1]
delta_f_space      = [-0.1, 0.0, 0.1]

# ✅ 建立完整 action space（總共 3^9 = 19683 種組合）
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
