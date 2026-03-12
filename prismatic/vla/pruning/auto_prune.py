"""
AutoPrune integration for OpenVLA-OFT

This module integrates AutoPrune's dynamic token pruning mechanism into OpenVLA-OFT.
The pruning is applied to the LLM decoder layers during inference only.
"""

import math
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def mutual_information(attn: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """
    Calculate mutual information between visual and text tokens.

    Args:
        attn: Attention matrix of shape [num_text, num_vision]
        eps: Small value to avoid numerical issues

    Returns:
        MI: Mutual information value
    """
    num_text, num_vision = attn.shape
    # p(x) assumed uniform: 1/num_text
    px = 1.0 / num_text
    # p(x,y) = px * p(y|x) => shape: [num_text, num_vision]
    p_xy = px * attn
    # p(y) = sum over x
    p_y = p_xy.sum(dim=0, keepdim=True)  # shape: [1, num_vision]

    # I(X;Y) = sum_{x,y} p_xy log( p_xy / (px * p_y) )
    ratio = p_xy / (px * p_y + eps)
    MI = torch.sum(p_xy * torch.log2(torch.clamp(ratio, eps, None)))
    return MI


def calculate_dynamic_k(
    mutual_information: float,
    mode: str = 'linear',
    use_discrete: bool = False,
    k0: float = 0.4,
    gamma: float = 0.2
) -> float:
    """
    Calculate dynamic k value for logistic retention curve.

    Args:
        mutual_information: Mutual information value
        mode: Calculation mode, 'linear' or 'logistic'
        use_discrete: Whether to discretize the output
        k0: Base slope parameter
        gamma: Sensitivity parameter

    Returns:
        dynamic_k: Dynamic k value
    """
    if mode == 'linear':
        dynamic_k = max((mutual_information * (-gamma)) + k0, 0)
    elif mode == 'logistic':
        dynamic_k = 1.0 / (1.0 + np.exp(-1.35 * (mutual_information - 0.77)))
    else:
        raise ValueError("Invalid mode. Choose 'linear' or 'logistic'.")

    if use_discrete:
        step = 0.05
        dynamic_k = round(dynamic_k / step) * step

    return dynamic_k


def cal_sum_tokens_no_membership(
    keep_percent_list: List[float],
    v_token_num: int,
    seq_len: int,
    target_token_num: int,
    ori_token_num: int
) -> float:
    """
    Calculate total token sum for a given keep percentage list.

    Args:
        keep_percent_list: List of keep percentages for each pruning layer
        v_token_num: Number of visual tokens
        seq_len: Sequence length
        target_token_num: Target token number
        ori_token_num: Original token number

    Returns:
        token_sum: Total token sum
    """
    token_sum = 0
    used_tokens = v_token_num
    pre_pos = 0

    for i, keep_percent in enumerate(keep_percent_list):
        used_tokens = int(v_token_num * keep_percent)
        # For now, assume pruning locations are evenly distributed
        # This is a simplification - in practice, we'd track actual pruning locations
        stage_cost = used_tokens
        token_sum += stage_cost
        pre_pos += seq_len // len(keep_percent_list)

    return token_sum


def generate_keep_percent_abs(
    pruning_loc: List[int] = None,
    v_token_num: int = 144,
    mode: str = 'fixed',
    token_num_sum: int = 58,
    seq_len: int = 32,
    uniform: bool = False,
    x0: float = 14.9,
    dynamic_k: Optional[float] = None,
    logistic_config: Optional[dict] = None,
    ori_token_num: int = 576
) -> List[float]:
    """
    Generate keep percentage for each pruning location.

    Args:
        pruning_loc: List of pruning layer indices
        v_token_num: Number of visual tokens
        mode: Mode for generating keep percent
        token_num_sum: Target token sum
        seq_len: Sequence length
        uniform: Whether to use uniform scaling
        x0: Horizontal shift parameter
        dynamic_k: Dynamic slope parameter
        logistic_config: Logistic function configuration
        ori_token_num: Original token number

    Returns:
        keep_percent: List of keep percentages
    """
    if pruning_loc is None:
        pruning_loc = [1, 10, 20, 25]

    def logistic(x, A, k, x0):
        return A / (1 + np.exp(k * (x - x0)))

    keep_percent = []
    for pos_idx in pruning_loc:
        if dynamic_k is not None:
            # Use dynamic k for MI-adaptive pruning
            keep_percent.append(logistic(pos_idx, 0.75, dynamic_k, x0 + dynamic_k))
        else:
            # Use fixed parameters
            keep_percent.append(logistic(pos_idx, 0.7032, 0.3642, 14.8895))

    if token_num_sum == -1:
        return keep_percent

    token_sum = 0
    used_tokens = v_token_num
    pre_pos = 0

    for i in range(len(keep_percent)):
        used_tokens = int(v_token_num * keep_percent[i])
        stage_cost = used_tokens * (pruning_loc[i] - pre_pos)
        token_sum += stage_cost
        pre_pos = pruning_loc[i]

    token_sum += used_tokens * (seq_len - pre_pos)
    target_token_num = seq_len * token_num_sum

    if not uniform:
        return keep_percent

    if abs(token_sum - target_token_num) < 1:
        return keep_percent

    original_keep_percent = keep_percent[:]
    low, high = 0.0, 20.0
    best_scale = 1
    min_diff = float('inf')
    v_token_num = v_token_num if isinstance(v_token_num, int) else int(v_token_num)

    for _ in range(200):
        mid = (low + high) / 2
        current_sum = cal_sum_tokens_no_membership(
            [keep_percent[i] * mid for i in range(len(keep_percent))],
            v_token_num, seq_len, target_token_num, ori_token_num
        )
        diff = abs(current_sum - target_token_num)

        if diff < min_diff:
            min_diff = diff
            best_scale = mid
            if min_diff < 0.01:
                break

        if current_sum < target_token_num:
            low = mid
        else:
            high = mid

    scaled_keep_percent = []
    for p in original_keep_percent:
        val = best_scale * p
        if val > 1.0:
            val = 1.0
        scaled_keep_percent.append(val)

    return scaled_keep_percent


class AutoPruner:
    """
    AutoPrune token pruner for OpenVLA-OFT.

    This class manages the dynamic token pruning during inference.
    """

    def __init__(
        self,
        use_auto_prune: bool = False,
        target_token_num: int = 64,
        x0: float = 14.9,
        k0: float = 0.4,
        gamma: float = 0.2,
        pruning_layers: Optional[List[int]] = None,
    ):
        """
        Initialize AutoPruner.

        Args:
            use_auto_prune: Whether to enable AutoPrune
            target_token_num: Target number of tokens to keep
            x0: Horizontal shift parameter
            k0: Base slope parameter
            gamma: Sensitivity parameter
            pruning_layers: List of layers to apply pruning
        """
        self.use_auto_prune = use_auto_prune
        self.target_token_num = target_token_num
        self.x0 = x0
        self.k0 = k0
        self.gamma = gamma
        self.pruning_layers = pruning_layers or list(range(1, 32))  # Default: all layers except first
        self.keep_percent_cache = {}

    def calculate_mutual_information(
        self,
        vision_tokens: torch.Tensor,
        text_tokens: torch.Tensor,
    ) -> float:
        """
        Calculate mutual information between vision and text tokens.

        Args:
            vision_tokens: Visual tokens of shape [B, num_vision, D]
            text_tokens: Text tokens of shape [B, num_text, D]

        Returns:
            mi: Mutual information value
        """
        # Compute attention-like similarity
        B, num_vision, D = vision_tokens.shape
        _, num_text, _ = text_tokens.shape

        # Normalize tokens for cosine similarity
        vision_norm = F.normalize(vision_tokens, p=2, dim=-1)
        text_norm = F.normalize(text_tokens, p=2, dim=-1)

        # Compute similarity matrix [B, num_vision, num_text]
        sim = torch.bmm(vision_norm, text_norm.transpose(1, 2))
        attn = F.softmax(sim / math.sqrt(D), dim=-1)

        # Average across batch and heads
        attn_avg = attn.mean(dim=0)

        # Calculate mutual information
        mi = mutual_information(attn_avg)
        return mi.item()

    def get_keep_percentages(
        self,
        num_layers: int,
        v_token_num: int,
        ori_token_num: int = 576,
    ) -> List[float]:
        """
        Get keep percentages for each layer.

        Args:
            num_layers: Total number of layers
            v_token_num: Number of visual tokens
            ori_token_num: Original token number

        Returns:
            keep_percentages: List of keep percentages
        """
        if not self.use_auto_prune:
            return [1.0] * num_layers

        # Filter pruning layers within valid range
        valid_pruning_layers = [l for l in self.pruning_layers if l < num_layers]

        if not valid_pruning_layers:
            return [1.0] * num_layers

        # Generate keep percentages using AutoPrune's method
        keep_percentages = generate_keep_percent_abs(
            pruning_loc=valid_pruning_layers,
            v_token_num=v_token_num,
            token_num_sum=self.target_token_num,
            seq_len=num_layers,
            uniform=True,
            x0=self.x0,
            ori_token_num=ori_token_num,
        )

        return keep_percentages

    def apply_pruning(
        self,
        hidden_states: torch.Tensor,
        vision_start_idx: int,
        vision_end_idx: int,
        keep_ratio: float,
        layer_idx: int,
    ) -> torch.Tensor:
        """
        Apply token pruning to hidden states.

        Args:
            hidden_states: Hidden states of shape [B, seq_len, D]
            vision_start_idx: Start index of vision tokens
            vision_end_idx: End index of vision tokens
            keep_ratio: Ratio of tokens to keep
            layer_idx: Current layer index

        Returns:
            pruned_hidden_states: Pruned hidden states
        """
        if not self.use_auto_prune or keep_ratio >= 1.0:
            return hidden_states

        # Extract vision tokens
        vision_tokens = hidden_states[:, vision_start_idx:vision_end_idx, :]
        B, num_tokens, D = vision_tokens.shape

        # Calculate number of tokens to keep
        num_keep = max(1, int(num_tokens * keep_ratio))

        # Compute importance scores based on norm
        token_norms = torch.norm(vision_tokens, p=2, dim=-1)
        _, top_indices = torch.topk(token_norms, num_keep, dim=1)

        # Create mask for kept tokens
        batch_indices = torch.arange(B, device=hidden_states.device).unsqueeze(1)
        kept_mask = torch.zeros_like(token_norms, dtype=torch.bool)
        kept_mask[batch_indices, top_indices] = True

        # Apply pruning
        pruned_vision_tokens = vision_tokens[kept_mask].view(B, num_keep, D)

        # Replace vision tokens in hidden states
        result = hidden_states.clone()
        result[:, vision_start_idx:vision_end_idx, :] = 0
        result[:, vision_start_idx:vision_start_idx + num_keep, :] = pruned_vision_tokens

        return result
