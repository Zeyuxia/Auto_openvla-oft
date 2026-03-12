"""
Adaptive Budget Strategy Module (Information-Theoretic)
基于信息论 (Information Density) 的自适应预算策略。

职责：
核心只负责计算总预算 B_total。
输入：信息密度 (NMI), 有效秩 (L) - 均为 Tensor
输出：总 Token 预算 (B_total) - Tensor

公式：
NMI_avg = (NMI_h + NMI_w) / 2
S = L / NMI_avg
B_total = B_min + (B_max - B_min) * Sigmoid((S - mu) / tau)
"""

import torch
from typing import Tuple, Dict, Any

class AdaptiveBudgetStrategy:
    def __init__(
        self,
        # Sigmoid 映射参数
        b_min: int = 96,
        b_max: int = 156,
        # [Tuned] Based on log S=3.50
        mu: float = 4,
        tau: float = 0.5,
        
        # 兼容旧参数接口
        **kwargs 
    ):
        self.b_max = b_max
        self.b_min = b_min
            
        self.mu = mu
        self.tau = tau
        
    def decide_budget(
        self, 
        metric_head: torch.Tensor, 
        metric_wrist: torch.Tensor,
        effective_rank: torch.Tensor,
        **kwargs
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """
        根据信息密度理论决策总预算。(GPU Compatible)
        Input args must be Tensors on the same device.
        """
        
        # 1. 计算信号变量 S (Signal-to-Quality Ratio)
        nmi_avg = (metric_head + metric_wrist) / 2.0 + 1e-6
        S = effective_rank / nmi_avg
        
        # 2. 计算总预算 B_total
        # exponent = -(S - self.mu) / self.tau
        # sigmoid_val = torch.sigmoid(-exponent) is standard, but here using manual exp for clamping
        
        val = (S - self.mu) / self.tau
        # Soft clamp to avoid exp overflow in extreme cases (though torch.sigmoid handles this well)
        val = torch.clamp(val, min=-20, max=20)
        
        sigmoid_val = torch.sigmoid(val)
        
        # Use simple linear interpolation
        b_range = self.b_max - self.b_min
        b_total = self.b_min + b_range * sigmoid_val
        
        # [Crucial] Do NOT cast to int here via Python int() as it triggers Sync.
        # Keep as float tensor for subsequent multiplication.
        
        # Info dict values: Keep them as Tensors if possible, consumer handles .item() if needed for logging
        # To avoid Sync, we do NOT item() here.
        info = {
            "strategy": "info_density_V2",
            # "L": effective_rank, # Storing tensors holds graph, might leak if not careful, but fine for small dict
            # "S": S,
            # "B_total": b_total
        }
        
        return b_total, info

