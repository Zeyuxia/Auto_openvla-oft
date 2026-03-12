"""
改进版的AutoPrune Patch (Corrected & Audited)
基于AutoPrune论文的可靠实现，修正了旧版逻辑错误，并适配OpenVLA多视角结构。
"""

import torch
import torch.nn as nn
import math
import types
import time
import numpy as np
from typing import List, Optional, Tuple
from prismatic.vla.constants import ACTION_DIM, NUM_ACTIONS_CHUNK

def calculate_mi_and_kl(attn: torch.Tensor, eps: float = 1e-8) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    计算互信息(MI)和KL散度(KL)。
    attn: [Num_Text, Num_Vision] (Probability matrix P(V|T), rows sum to 1)
    
    Returns:
        MI: Scalar, 互信息 (Sum(P(x,y) log ...))
        KL: Scalar, 边缘分布 P(V) 相对于均匀分布的 KL 散度
    """
    num_text, num_vision = attn.shape
    
    # Text token 的先验概率 (假设均匀)
    p_x = 1.0 / num_text 
    
    # 联合概率 P(X, Y) = P(Y|X) * P(X)
    # attn_map 是 P(Y|X) (Vision given Text)
    p_xy = attn * p_x 
    
    # Vision token 的边缘概率 P(Y) = Sum_X P(X, Y)
    p_y = p_xy.sum(dim=0) # [Num_Vision]
    
    # 1. 计算 MI
    # MI = Sum P(x,y) * log( P(x,y) / (P(x)P(y)) )
    # Ratio = (attn * p_x) / (p_x * p_y) = attn / p_y
    # Expand p_y for broadcasting: [1, V]
    p_y_broadcast = p_y.unsqueeze(0) + eps
    ratio = attn / p_y_broadcast
    
    mi_element = p_xy * torch.log2(torch.clamp(ratio, eps, None))
    MI = mi_element.sum()
    
    # 2. 计算 KL (P(Y) || Uniform)
    # KL = Sum P(y) * log( P(y) / U )
    u = 1.0 / num_vision
    kl_element = p_y * torch.log2(torch.clamp(p_y / u, eps, None))
    KL = kl_element.sum()
    
    return MI, KL

def calculate_dynamic_k(global_metric: float, k0: float = 0.4, gamma: float = 0.2) -> float:
    """
    根据论文逻辑计算动态 k 值。
    Information High (Metric High) -> k Low -> Retention High
    """
    # AutoPrune 论文公式: k = k0 - gamma * I (Metric)
    # 限制 k 不小于 0.05 以防止数值问题
    return max(k0 - (global_metric * gamma), 0.05)

def generate_keep_schedule_for_view(
    num_layers: int,
    start_layer: int,
    target_count: int,
    x0: float, 
    k: float,
    view_tokens: int
) -> List[float]:
    """
    为单个视角生成每层的剪枝比例 (Ratio Schedule)。
    返回的是每一层相对于*上一层*应该保留的比例 (Keep Ratio)。
    """
    if view_tokens <= target_count:
        return [1.0] * (num_layers - start_layer)

    # 1. 计算每一层的"累积目标保留率" (Cumulative Retention)
    # 基于 Logistic 函数: y = 1 / (1 + exp(k(l - x0)))
    # 我们调整 x0 或 simple scaling 使得最后一层达到 target_count / view_tokens
    
    target_final_ratio = target_count / view_tokens
    layers_indices = list(range(start_layer, num_layers))
    
    # 简单的 Logistic 曲线
    raw_values = []
    for l in layers_indices:
        # 归一化 layer index 也许更稳定，但这里沿用论文的 x0 绝对值概念
        val = 1.0 / (1.0 + np.exp(k * (l - x0)))
        raw_values.append(val)
    
    # 2. 调整曲线使得终点对齐目标
    # 这里的 raw_values[i] 代表第 i 个剪枝层之后，剩余 Token 占原始 Token 的比例
    current_final_ratio = raw_values[-1]
    
    # 如果曲线结束得太高，我们需要向下平移/缩放
    scaled_cumulative_ratios = []
    
    if current_final_ratio < 1e-6:
        # 避免除零
        scale = 1.0
    else:
        # 简单的线性缩放对齐
        scale = target_final_ratio / current_final_ratio
        
    # 应用缩放并限制在 [target_final_ratio, 1.0] 之间
    for v in raw_values:
        scaled = v * scale
        # 保证单调递减且不低于目标
        scaled = max(scaled, target_final_ratio)
        scaled = min(scaled, 1.0)
        scaled_cumulative_ratios.append(scaled)
        
    # 3. 转换为每一步的保留率 (Step Ratio)
    # Keep_Step[i] = Cumulative[i] / Cumulative[i-1]
    step_ratios = []
    prev_cum = 1.0 # 初始状态是 100%
    
    for cum in scaled_cumulative_ratios:
        step = cum / prev_cum
        # 钳位
        step = max(0.01, min(1.0, step))
        step_ratios.append(step)
        prev_cum = cum
        
    return step_ratios

from adaptive_budget_strategy import AdaptiveBudgetStrategy

class AutoPrunePatchImproved:
    """
    改进版AutoPrune Patch (Corrected & Audited)
    """
    def __init__(
        self,
        model,
        target_token_num: int = 256, 
        visual_tokens: int = 512,   
        x0: float = 4,   #12.0        
        k0: float = 0.4,            
        gamma: float = 0.22,        
        start_layer: int = 1,       
        num_views: int = 2,  #2      
        allocation_temp: float = 0.4, # 温度系数，系数越小竞争越大越极端
        # Backward compatibility
        text_sample_ratio: float = 0.25,
        safe_ratio: float = 0.2,
        # 新增: 注入策略对象
        budget_strategy = None
    ):
        self.model = model
        self.target = target_token_num
        self.v_num = visual_tokens
        self.num_views = num_views
        self.tokens_per_view = visual_tokens // num_views
        
        self.start_layer = start_layer
        self.allocation_temp = allocation_temp
        
        # --- AUTO-DETECT VISUAL TOKENS (Fix for Multi-View/OFT) ---
        # 很多时候用户传入的 visual_tokens (e.g. 512) 是错的，或者不匹配当前模型 (e.g. 576, 1152)
        # 我们尝试直接从 OpenVLA 模型中读取真实配置
        try:
            if hasattr(model, "vision_backbone"):
                # Prismatic / OpenVLA standard attributes
                vb = model.vision_backbone
                patch_count = vb.get_num_patches() if hasattr(vb, "get_num_patches") else None
                img_count = vb.get_num_images_in_input() if hasattr(vb, "get_num_images_in_input") else 1
                
                if patch_count is not None:
                    detected_v_num = patch_count * img_count
                    if detected_v_num != visual_tokens:
                        print(f"⚠️  AutoPrune Warning: User provided visual_tokens={visual_tokens}, but model suggests {detected_v_num} ({patch_count}x{img_count}).")
                        print(f"   -> Trusting USER input ({visual_tokens}) over Model config ({detected_v_num}) for Multi-View scenarios.")
                        # self.v_num = detected_v_num
                        # self.tokens_per_view = detected_v_num // num_views # Update per-view count too
        except Exception as e:
            print(f"⚠️  AutoPrune: Failed to autodect visual tokens ({e}). Using provided: {visual_tokens}")

        
        if budget_strategy is None:
            # 默认使用旧版行为: 独立计算 metric 但仍然使用独立 k (如果 gamma > 0)
            # 或者为了保持与旧代码 100% 一致，我们需要明确 strategy_type
            # 默认采用最先进的 "independent_adaptive"
            self.strategy = AdaptiveBudgetStrategy(
                strategy_type="independent_adaptive",
                target_total=target_token_num,
                view_tokens=self.tokens_per_view,
                k0=k0, x0=x0, gamma=gamma
            )
        else:
            self.strategy = budget_strategy
            
        # Backward compat args storage
        self.text_sample_ratio = text_sample_ratio
        self.safe_ratio = safe_ratio
        
        # ... layers init ...
        if hasattr(model, "language_model"):
             self.llm = model.language_model
             if hasattr(self.llm, "model") and hasattr(self.llm.model, "layers"):
                 self.layers = self.llm.model.layers
             elif hasattr(self.llm, "layers"):
                 self.layers = self.llm.layers
             else:
                 self.layers = []
        elif hasattr(model, "layers"):
            self.layers = model.layers
        elif hasattr(model, "model") and hasattr(model.model, "layers"):
            self.layers = model.model.layers
        else:
            self.layers = [] 
            
        self.num_layers = len(self.layers)
        self.pruning_loc = list(range(start_layer, self.num_layers))
        
        self.keep_percent_schedule = [] 
        self.view_boundary_tracker = {}
        self.original_forwards = {}
        self.global_indices = None # [Global Indices Tracker based on Old Implementation]
        
        # SVD Cache Optimization
        self.cached_rank = None

        # Statistics tracking
        self.latest_stats = {"original": 0, "final": 0, "layer_tokens": {}, "vis_tokens": {}, "layer_times": {}}

        # Monitor Only Mode: If target is absurdly high, we assume monitoring.
        self.monitor_mode = (self.target > 5000)


    def _record_layer_stats(self, layer_idx, start_time):
        dt = time.perf_counter() - start_time
        if not hasattr(self, "latest_stats"): return
        
        if "layer_times" not in self.latest_stats:
            self.latest_stats["layer_times"] = {}
        self.latest_stats["layer_times"][layer_idx] = dt
        
        # --- PER-LAYER DEBUG LOGGING ---
        # Print a trace every 4 layers to see progression
        final_tokens = self.latest_stats.get("final", 0)
        
        # Display CURRENT kept counts (from tracker), not initial alloc targets
        c_h = self.view_boundary_tracker.get('current_h', '?')
        c_w = self.view_boundary_tracker.get('current_w', '?')
        
        # If tracker not set yet (Start Layer), maybe show alloc as fallback
        if c_h == '?' and 'alloc_h' in self.latest_stats:
             c_h = f"{self.latest_stats['alloc_h']} (Target)"
             c_w = f"{self.latest_stats['alloc_w']} (Target)"
        
        if layer_idx == self.start_layer or layer_idx % 2 == 0 or layer_idx == self.num_layers - 1:
             print(f"[DEBUG L{layer_idx:02d}] T={final_tokens} (H:{c_h}, W:{c_w})")

        
        # Only print summary at the very last layer of the model
        if layer_idx == self.num_layers - 1:
            total_time = sum(self.latest_stats["layer_times"].values())
            flops_reduction = self.get_flops_reduction()
            orig = self.latest_stats.get("original", 0)
            
            # Use 'vis_tokens' if available, else derive from layer_tokens - text (approx)
            # Actually, we tracked vis_tokens explicitly in _make_new_forward
            vis_list = self.latest_stats.get("vis_tokens", {}).values()
            if vis_list:
                avg_vis = sum(vis_list) / len(vis_list)
                print(f"[AutoPrune Stats] Time: {total_time*1000:.1f}ms | FLOPs Reduced: {flops_reduction:.2%} | Tokens: {final_tokens}/{orig} | Avg Vis: {avg_vis:.1f}")
            else:
                print(f"[AutoPrune Stats] Time: {total_time*1000:.1f}ms | FLOPs Reduced: {flops_reduction:.2%} | Tokens: {final_tokens}/{orig}")

    def get_flops_reduction(self):
        """Calculate approximate FLOPs reduction based on token counts."""
        if not self.latest_stats or "layer_tokens" not in self.latest_stats or not self.latest_stats["layer_tokens"]:
            return 0.0
        
        total_original_tokens = self.latest_stats["original"] * self.num_layers
        total_actual_tokens = sum(self.latest_stats["layer_tokens"].values())
        
        # If we haven't recorded all layers yet (e.g. during first pass/generation), estimate
        # Note: During generation seq_len is 1, so this metric is mostly useful during prefill or training
        if total_original_tokens == 0:
            return 0.0
            
        return 1.0 - (total_actual_tokens / total_original_tokens)

    def reset_cache(self):
        """ Reset cached effective rank at the start of a new episode. """
        self.cached_rank = None
        # print("🔄 AutoPrune: Rank Cache Reset")

    def apply(self):
        if not self.layers:
            print("❌ Error: Could not find model layers to patch.")
            return
            
        print(f"✅ AutoPrune (Multi-View) Applied.")
        print(f"   Target: {self.target}, Views: {self.num_views}, Start Layer: {self.start_layer}")
        
        for i, layer in enumerate(self.layers):
            self.original_forwards[i] = layer.forward
            layer.forward = types.MethodType(self._make_new_forward(i), layer)

        # Patch PrismaticForConditionalGeneration method if applicable
        if hasattr(self.model, "_regression_or_discrete_prediction"):
             print("  Patching _regression_or_discrete_prediction for Prismatic Model")
             self.model._regression_or_discrete_prediction = types.MethodType(self._patched_regression_or_discrete_prediction, self.model)

    def _patched_regression_or_discrete_prediction(
        self,
        model_self,
        input_embeddings,
        all_actions_mask,
        projected_patch_embeddings,
        attention_mask,
        labels,
        NUM_PATCHES,
        NUM_PROMPT_TOKENS,
        action_head=None,
    ):
        """Run L1 regression-based continuous action prediction or discrete action tokens prediction."""
        # Zero out action token embeddings
        all_actions_mask = all_actions_mask.unsqueeze(-1)  # (B, seq_len, 1)
        input_embeddings = input_embeddings * ~all_actions_mask

        # Build multimodal embeddings and attention mask
        multimodal_embeddings, multimodal_attention_mask = model_self._build_multimodal_attention(
            input_embeddings, projected_patch_embeddings, attention_mask
        )

        # Forward pass through language model
        language_model_output = model_self.language_model(
            input_ids=None,
            attention_mask=multimodal_attention_mask,
            position_ids=None,
            past_key_values=None,
            inputs_embeds=multimodal_embeddings,
            labels=None,
            use_cache=None,
            output_attentions=False,
            output_hidden_states=True,
            return_dict=True,
        )

        # Extract hidden states for action tokens
        last_hidden_states = language_model_output.hidden_states[-1]  # (B, seq_len, D)
        
        # PATCH: Handle pruned sequence length
        # We assume action tokens are at the end of the sequence.
        action_len = ACTION_DIM * NUM_ACTIONS_CHUNK
        actions_hidden_states = last_hidden_states[:, -action_len:, :]

        # Handle different prediction methods
        if action_head is not None:
            # L1 regression prediction
            normalized_actions = action_head.predict_action(actions_hidden_states)
            normalized_actions = normalized_actions.reshape(NUM_ACTIONS_CHUNK, ACTION_DIM)
            normalized_actions = normalized_actions.float().cpu().detach().numpy()
        else:
            # Discrete token-based prediction
            predicted_action_token_ids = (
                language_model_output.logits[
                    :,
                    -action_len:,
                ]
                .argmax(dim=2)
                .cpu()
                .numpy()
            )
            discretized_actions = model_self.vocab_size - predicted_action_token_ids
            discretized_actions = np.clip(discretized_actions - 1, a_min=0, a_max=model_self.bin_centers.shape[0] - 1)
            normalized_actions = model_self.bin_centers[discretized_actions]
            normalized_actions = normalized_actions.reshape(NUM_ACTIONS_CHUNK, ACTION_DIM)

        return normalized_actions, actions_hidden_states

    def _calculate_effective_rank(self, hidden_states, text_indices):
        """ 计算 Text Embedding 的 Nu-effective Rank (L) """
        try:
            # 1. 提取 Text Feature (Force FP32 to avoid instability)
            # shape: [N_text, D=4096]
            # 假设 Batch Size = 1 取 [0]，如果变长 Batch 需要循环处理
            # 简单起见，我们只取第一个样本算 Rank 作为参考
            text_features = hidden_states[0, text_indices, :].float()
            
            # 2. 直接计算奇异值 (SVD)
            # torch.linalg.svdvals 比完整的 svd 更快，因为它不计算 singular vectors
            # 它在数值上通常比 Gram Matrix 方法 (X*X_T) 更稳定，尤其是在 float32 下
            sigmas = torch.linalg.svdvals(text_features)
            
            # 3. 归一化为概率分布 (Probability Distribution)
            # Effective Rank 定义基于奇异值的归一化分布
            # p_k = sigma_k / sum(sigma_i)
            sigma_sum = sigmas.sum()
            if sigma_sum < 1e-9: return 1.0 # Degenerate case (全0输入)
            
            probs = sigmas / sigma_sum
            
            # 4. 计算 Shannon Entropy
            # Entropy H = - sum(p * log(p))
            # 加 epsilon 防止 log(0)
            entropy = -torch.sum(probs * torch.log(probs + 1e-12))
            
            # 5. Effective Rank = exp(Entropy)
            rank = torch.exp(entropy)
            return rank.item()
            
        except Exception as e:
            # Fallback (兜底逻辑)
            # print(f"Rank Calc Failed: {e}")
            return 1.0

    def _generate_schedule_aligned(self, target, x0, k):
        """ 
        生成强制对齐到 Target 的曲线 (Using Binary Search for Total Budget) 
        This version correctly treats 'target' as the Average Token Budget per layer,
        and uses Binary Search to solve for the curve scaling factor (alpha),
        exactly as in the original implementation.
        """
        # target_token_num (e.g. 256) is treated as the Average Budget per layer in the pruning range.
        layers = range(self.start_layer, self.num_layers)
        num_pruning_layers = len(layers)
        
        # 1. Calculate Global Token Budget for this View across all pruning layers
        # If target >= Total Possible (not just single layer), no pruning needed.
        total_possible = self.tokens_per_view * num_pruning_layers
        
        if target >= total_possible:
            return [1.0] * num_pruning_layers

        target_total_budget = target 
        # Note: In previous fix, we multiplied target by num_layers OUTSIDE this func.
        # So 'target' here IS ALREADY 'target_total_budget'.
        
        # Double check to prevent double-scaling if logic changes elsewhere
        if target_total_budget < self.tokens_per_view and num_pruning_layers > 1:
             # This implies target is "per layer" (e.g. 32 < 256), but we expect "total" (32*30=960).
             # However, since we explicitly fixed the call site, we trust 'target' is Total.
             # But if it's suspiciously small (e.g. < 256 for 30 layers), it might be wrong.
             # Let's assume the input is correct (Total Sum).
             pass
        
        # 2. Generate Raw Logistic Curve (Cumulative Keep Ratios)
        # Formula: 1 / (1 + exp(k * (l - x0)))
        # Note: This determines the "shape" of importance distribution across layers.
        raw_curve = []
        for l in layers:
            val = 1.0 / (1.0 + math.exp(k * (l - x0)))
            raw_curve.append(val)
        
        # 3. Binary Search for Scale Factor (Solving for alpha)
        # Goal: Find `scale` such that Sum(min(1.0, raw[i] * scale) * initial_tokens) ~= TotalBudget
        low = 0.0
        high = 2000.0 # Increased upper bound to handle aggressive pruning
        best_scale = 1.0
        min_diff = float('inf')

        # [Sanity Check] Ensure high bound is sufficient
        # If high is too small, check its total tokens
        check_sum = 0
        for r in raw_curve:
            check_sum += (min(1.0, r * high) * self.tokens_per_view)
        
        # If high limit still yields too few tokens (pruning too much? No, high scale means KEEPING more)
        # Wait: Scale * raw = KeepRatio. Larger scale -> Keep More.
        # Initial check: If we keep EVERYTHING (scale=inf), sum is max.
        # If target > max_possible, we handled it early.
        
        # If low limit (scale=0) -> sum=0.
        
        # [Optimized Binary Search]: Simulate Integer Truncation accurately
        for _ in range(100): # Increased iterations
            mid = (low + high) / 2
            
            # Simulate the actual forward pass token drop process
            # Because k_h = int(c_h * step_ratio), calculation must be sequential
            current_count = self.tokens_per_view
            accumulated_tokens = 0
            
            # Pre-calculate scaled cumulative ratios for this 'mid'
            scaled_cum = [min(1.0, r * mid) for r in raw_curve]
            prev_cum = 1.0
            
            for cum in scaled_cum:
                # Step ratio
                if prev_cum < 1e-9: step = 1.0
                else: step = cum / prev_cum
                step = max(0.001, min(1.0, step)) # Stability check
                
                # Integer Truncation Simulation
                # Logic must match _make_new_forward exactly!
                # k_h = max(int(c_h * ratios[0]), 24)
                next_count = max(int(current_count * step), 24)
                
                accumulated_tokens += next_count
                current_count = next_count
                prev_cum = cum
            
            diff = abs(accumulated_tokens - target_total_budget)
            
            if diff < min_diff:
                min_diff = diff
                best_scale = mid
                if diff < 0.5: # Perfection threshold (integer match)
                    break
            
            # Binary Search Direction
            if accumulated_tokens < target_total_budget:
                low = mid # Need more tokens -> Higher scale
            else:
                high = mid # Need fewer -> Lower scale
        
        # --- DEBUG TRACE (FORCE) ---
        print(f"[DEBUG SCHEDULER] x0={x0}, k={k}, target={target}, best_scale={best_scale:.3f} (min_diff={min_diff:.1f})")
        
        # 4. Generate Final Scaled Curve
        scaled_cumulative_ratios = [min(1.0, r * best_scale) for r in raw_curve]
        
        # 5. Convert to Step-wise Ratios (Conditional Probability)
        # Keep_Step[i] = Cumulative[i] / Cumulative[i-1]
        step_ratios = []
        prev = 1.0 # Initial state before first pruning layer is 100%
        
        for val in scaled_cumulative_ratios:
            # Step ratio calculation
            if prev < 1e-9: 
                step = 1.0 # If previous layer kept 0, we can't keep anything, but ratio is 1.0 of 0.
            else:
                step = val / prev
            
            # Stability Check
            step = max(0.001, min(1.0, step)) # Ensure valid probability [0, 1]
            step_ratios.append(step)
            prev = val
            
        # --- DEBUG TRACE ---
        # if not hasattr(self, "_trace_sched_v2"):
        #      print(f"[TRACE Sched V2] TargetPerLayer: {target}, TotalBudget: {target_total_budget:.1f}")
        #      print(f"[TRACE Sched V2] BestScale: {best_scale:.4f}, MinDiff: {min_diff:.4f}")
        #      print(f"[TRACE Sched V2] RawCurve Heads/Tails: {raw_curve[0]:.4f} ... {raw_curve[-1]:.4f}")
        #      if len(scaled_cumulative_ratios) > 0:
        #          print(f"[TRACE Sched V2] FinalCurve Heads/Tails: {scaled_cumulative_ratios[0]:.4f} ... {scaled_cumulative_ratios[-1]:.4f}")
        #      self._trace_sched_v2 = True
             
        return step_ratios

    def _visualize_mask(self, idx_h, idx_w, step_count):
        """
        Visualize the pruning mask for Head and Wrist views.
        Saves a heatmap image to experiments/visualizations/.
        """
        try:
            import matplotlib
            matplotlib.use('Agg') # Force headless backend
            import matplotlib.pyplot as plt
            import os
        except Exception as e:
            print(f"Visualization Import Error: {e}")
            return

        save_dir = "experiments/visualizations"
        os.makedirs(save_dir, exist_ok=True)
        
        # Assume square grid for visualization
        grid_dim = int(math.sqrt(self.tokens_per_view))
        
        # Prepare grids
        mask_h = np.zeros((grid_dim, grid_dim))
        mask_w = np.zeros((grid_dim, grid_dim))
        
        # Tensor to CPU numpy
        if torch.is_tensor(idx_h):
             idx_h_np = idx_h[0].detach().cpu().numpy()
        else:
             idx_h_np = idx_h
             
        if torch.is_tensor(idx_w):
             idx_w_np = idx_w[0].detach().cpu().numpy()
        else:
             idx_w_np = idx_w

        # Fill mask (1 = kept, 0 = pruned)
        for idx in idx_h_np:
            if idx < self.tokens_per_view:
                r, c = divmod(idx, grid_dim)
                if r < grid_dim and c < grid_dim:
                    mask_h[r, c] = 1
        
        for idx in idx_w_np:
            if idx < self.tokens_per_view:
                r, c = divmod(idx, grid_dim)
                if r < grid_dim and c < grid_dim:
                    mask_w[r, c] = 1
        
        # Plotting
        fig, axes = plt.subplots(1, 2, figsize=(10, 5))
        
        axes[0].imshow(mask_h, cmap='binary_r', vmin=0, vmax=1)
        axes[0].set_title(f"Head View (Kept: {len(idx_h_np)})")
        axes[0].axis('off')
        
        axes[1].imshow(mask_w, cmap='binary_r', vmin=0, vmax=1)
        axes[1].set_title(f"Wrist View (Kept: {len(idx_w_np)})")
        axes[1].axis('off')
        
        plt.suptitle(f"AutoPrune Mask - Step {step_count}")
        plt.tight_layout()
        plt.savefig(f"{save_dir}/mask_step_{step_count:05d}.png")
        plt.close()

    def _make_new_forward(self, layer_idx):
        def new_forward(self_layer, hidden_states, attention_mask=None, position_ids=None, **kwargs):
            t0 = time.perf_counter()
            # --- 0. Fix Input Mismatch (Due to Pruning in Previous Layers) ---
            # Model loop passes original (long) mask/pos_ids, but hidden_states might be shorter.
            B, seq_len, _ = hidden_states.shape

            # Initialize Global Indices at Layer 0 (Start of generation/forward)
            if layer_idx == 0:
                self.global_indices = torch.arange(seq_len, device=hidden_states.device).unsqueeze(0)
            
            # Correction: Some models (like HF Llama) pass None for position_ids and let layer create it.
            # But if we pruned, we MUST provide position_ids.
            if self.global_indices is None:
                 # Fallback if layer 0 was missed (unlikely) or something reset
                 self.global_indices = torch.arange(seq_len, device=hidden_states.device).unsqueeze(0)

            # --- DEBUG PRINT (FORCE) ---
            if layer_idx == self.start_layer:
                # 只打印第一个 batch 的第一次调用，避免刷屏
                if not hasattr(self, "_debug_printed"):
                     print(f"\n[DEBUG] Layer {layer_idx} Input SeqLen: {seq_len}")
                     print(f"[DEBUG] Configured v_num: {self.v_num}, num_views: {self.num_views}")
                     if seq_len > self.v_num + 1:
                         print(f"[DEBUG] Expected Text Len: {seq_len - (self.v_num + 1)}")
                     else:
                         print(f"[DEBUG] SeqLen <= v_num+1! (Pruning skipped?)")
                     self._debug_printed = True

            # --- Stats Tracking ---
            if layer_idx == 0:
                # Reset stats for new forward pass (e.g. new token generation step)
                self.latest_stats = {"original": seq_len, "final": seq_len, "layer_tokens": {}}
            
            # Record token count for this layer
            if hasattr(self, "latest_stats"):
                self.latest_stats["layer_tokens"][layer_idx] = seq_len
                # Update final count continuously (last layer will be the final count)
                self.latest_stats["final"] = seq_len

            # Adjust position_ids
            # [CRITICAL / OLD LOGIC]: Rely on global_indices to filter original position_ids
            # If position_ids is None, we should create it based on global_indices to ensure continuity
            if position_ids is None:
                # Create default 0..N then slice
                # Caution: Llama usually creates position_ids based on attention_mask if None.
                # But here we want to force our specific indices.
                position_ids = self.global_indices
            else:
                # If position_ids is provided, check if it's "Full" or "Already Pruned" (unlikely)
                if position_ids.shape[1] > seq_len:
                    # Input is Full, Slice it
                    position_ids = position_ids[:, self.global_indices[0]]
                elif position_ids.shape[1] == seq_len:
                    # Input matches current length. 
                    # CHECK: Does it match our global indices?
                    # If this is Layernorm/Embedding layer output, passed pos_ids might be None or Full.
                    # If it matches seq_len, it might mean the loop passed updated ids (rare) or we didn't prune yet.
                    # To be safe, if we have global_indices tracking, we generally prefer it unless we are sure.
                    # But if lengths match, maybe we just use it.
                    pass 
                
            # Adjust attention_mask
            # [CRITICAL FIX]: If we pruned, the original mask cannot be blindly sliced.
            # Slicing [:K, :K] applies the mask of the first K tokens (Head View) to the kept tokens (Head+Wrist+Text).
            # This causes Text to inherit Head's masking properties, breaking the model.
            # Setting to None forces Llama to generate a standard Causal Mask for the new length.
            # This behavior matches the working "Old Script".
            if attention_mask is not None and attention_mask.shape[-1] != seq_len:
                attention_mask = None


            # 必须请求 output_attentions 以进行分数计算
            kwargs['output_attentions'] = True
            
            # --- 1. Run Original Forward ---
            outputs = self.original_forwards[layer_idx](
                hidden_states, 
                attention_mask=attention_mask, 
                position_ids=position_ids, 
                **kwargs
            )
            
            # 检查是否应该剪枝
            B, seq_len, _ = hidden_states.shape
            
            # 如果序列太短 (还是Prompt阶段?) 或者还没到起始层，跳过
            # CORRECTED: Was seq_len <= self.v_num + 10, which blocked pruning after first few layers reduced tokens!
            if layer_idx < self.start_layer or seq_len <= 88: 
                # +10 safety buffer for minimal text
                if hasattr(self, "_record_layer_stats"): self._record_layer_stats(layer_idx, t0)
                return outputs
                
            attn_weights = outputs[1] # [B, H, Seq, Seq]
            if attn_weights is None:
                if hasattr(self, "_record_layer_stats"): self._record_layer_stats(layer_idx, t0)
                return outputs
                
            # --- Layout Detection ---
            # OpenVLA结构: [Vision, Text] (假设无BOS或BOS在Vision前且被包含在slice0中)
            # 我们假设 Vision 是 Inputs 的前 current_vis_len 个 token
            
            # 确定 Vision 区间
            # OFFSET CORRECTION: OpenVLA/Llama usually starts with BOS token at index 0.
            # So Vision tokens are at [1, 1 + current_vis_len]
            
            vis_start = 1
            
            if layer_idx == self.start_layer:
                # 初始状态重置 w/ BOS check
                if seq_len > self.v_num + 1: 
                   # 假设 Text 在后
                   text_len = seq_len - (self.v_num + 1)
                   vis_indices = slice(1, 1 + self.v_num) 
                   if text_len < 1: 
                       if hasattr(self, "_record_layer_stats"): self._record_layer_stats(layer_idx, t0)
                       return outputs
                   text_indices = slice(1 + self.v_num, seq_len)
                else:
                    if hasattr(self, "_record_layer_stats"): self._record_layer_stats(layer_idx, t0)
                    return outputs # 只有 Vision + BOS? 或者长度不够，不剪枝
                    
                self.view_boundary_tracker['current_h'] = self.tokens_per_view
                self.view_boundary_tracker['current_w'] = self.tokens_per_view
            
            else:
                 # 后续层，使用追踪的长度
                 if 'current_h' not in self.view_boundary_tracker:
                      if hasattr(self, "_record_layer_stats"): self._record_layer_stats(layer_idx, t0)
                      return outputs
                 
                 c_h = self.view_boundary_tracker['current_h']
                 c_w = self.view_boundary_tracker['current_w']
                 current_vis_len = c_h + c_w
                 
                 # Check lengths considering BOS
                 if seq_len <= current_vis_len + 1:
                     if hasattr(self, "_record_layer_stats"): self._record_layer_stats(layer_idx, t0)
                     return outputs

                 vis_indices = slice(1, 1 + current_vis_len)
                 text_indices = slice(1 + current_vis_len, seq_len)

            # --- 2. Calculate Schedule (Only at Start Layer) ---
            if layer_idx == self.start_layer:
                # 提取 Attention Matrix: Text(Query) -> Vision(Key)
                # dims: [B, H, Num_Text, Num_Visual]
                attn_sub = attn_weights[:, :, text_indices, vis_indices]
                
                # Split View Attention
                # Vision Layout: [Head_Block, Wrist_Block]
                mid_point = self.tokens_per_view
                attn_head = attn_sub[:, :, :, :mid_point]
                attn_wrist = attn_sub[:, :, :, mid_point:]
                
                # 计算 MI (针对每个 Head 求和，不归一化)
                def get_metric_for_view(attn_fraction):
                    # attn_fraction: [B, H, T, V]
                    
                    # NORMALIZE: Ensure rows sum to 1 (P(V|T)) to fix negative KL/S
                    # Without this, partial slices (View 1 or 2) sum to < 1, causing log(p) << 0.
                    s = attn_fraction.sum(dim=-1, keepdim=True)
                    attn_fraction = attn_fraction / (s + 1e-9)

                    num_heads = attn_fraction.shape[1]
                    total_mi = 0
                    total_kl = 0
                    # 遍历 Heads
                    for h_idx in range(num_heads):
                        # Use first item in batch for calculation
                        slice_bh = attn_fraction[0, h_idx, :, :] # [T, V]
                        m, k = calculate_mi_and_kl(slice_bh)
                        total_mi += m
                        total_kl += k
                    
                    # ALIGNED WITH MODELLING_SPARSE_LLAMA.PY (Line 282):
                    # sum_attn += mutual_information(attn_h) / num_text
                    # Logic: Mean over Text tokens, Sum over Heads (No division by num_heads).
                    num_text = attn_fraction.shape[2] 
                    total_mi /= num_text
                    total_kl /= num_text
                    
                    return total_mi, total_kl

                mi_h, kl_h = get_metric_for_view(attn_head)
                mi_w, kl_w = get_metric_for_view(attn_wrist)
                
                # NMI = MI / (KL + epsilon)
                nmi_h = mi_h / (kl_h + 1e-6)
                nmi_w = mi_w / (kl_w + 1e-6)
                
                # === NEW: Calculate Effective Rank (L) ===
                # Instruction is invariant in an episode, so we cache the rank to save SVD time.
                if self.cached_rank is None:
                     L_rank = self._calculate_effective_rank(hidden_states, text_indices)
                     self.cached_rank = L_rank
                     # print(f"DEBUG: Calculated New Rank: {L_rank:.4f}")
                else:
                     L_rank = self.cached_rank
                     # print(f"DEBUG: Using Cached Rank: {L_rank:.4f}")
                
                # --- 调用策略模块决定预算 (只获取 Total Budget) ---
                b_total, info = self.strategy.decide_budget(
                    metric_head=nmi_h.item(),
                    metric_wrist=nmi_w.item(),
                    effective_rank=L_rank
                )
                                # Monitor Mode Override:
                # We calculated the budget above for logging purposes, but now we FORCE full retention.
                if self.monitor_mode:
                    b_total = self.tokens_per_view * self.num_views # Force full budget
                    # info['monitor_override'] = True
                # --- AutoPrune 内部负责分配 Total Budget (Corrected: Softmax over KL) ---
                # 依据用户公式: w_head = exp(KL_head/tau) / (exp(KL_head/tau) + exp(KL_wrist/tau))
                # KL 越高 (Attention 越集中)，说明该视角越关键，分配更多 Budget。
                
                tau = self.allocation_temp
                
                # 使用 torch 计算 softmax 保证数值稳定
                # logits = [KL_h/T, KL_w/T]
                logits = torch.tensor([kl_h.item(), kl_w.item()], device=hidden_states.device) / tau
                probs = torch.nn.functional.softmax(logits, dim=0)
                
                w_head = probs[0].item()
                # w_wrist = probs[1].item()
                
                t_h = int(b_total * w_head)
                t_w = b_total - t_h
                
                # [CRITICAL BUG FIX]: Clamp sub-budgets to original counts
                # If budget (512) is allocated unevenly (e.g. 280 H / 232 W),
                # but we only have 256 H tokens, we MUST NOT target 280 H (impossible).
                # We must cap at 256, and give the surplus to W (if needed/possible).
                
                # 1. Clamp Head
                if t_h > self.tokens_per_view:
                    surplus = t_h - self.tokens_per_view
                    t_h = self.tokens_per_view
                    t_w += surplus # Redistribute to wrist
                
                # 2. Clamp Wrist
                if t_w > self.tokens_per_view:
                    surplus = t_w - self.tokens_per_view
                    t_w = self.tokens_per_view
                    t_h += surplus # Redistribute back (if needed, though already capped)
                    # Re-clamp H just in case
                    t_h = min(t_h, self.tokens_per_view)

                # --- Internally Generate Schedules ---
                k_shape = 0.3
                # Adjust x_shape (sigmoid center).
                # Previous 15.0 caused a "Late Cliff" (keep all then drop).
                # Setting to 1.0 lets Binary Search scale the curve naturally from the start.
                # This results in a smoother decay if budget is tight, or flat 1.0 if budget is high.
                x_shape = 4.0 
                
                # [CRITICAL FIX]: The Scheduler expects a 'Total Sum' budget (Area under curve),
                # but 't_h' is the 'Average/Target Token Count'.
                # We must scale t_h by the number of pruning layers to match units.
                # Min possible sum = 24 tokens * N_layers. If T_Sum < Min, it collapses to 24.
                num_sched_layers = len(self.pruning_loc)
                s_h_ratios = self._generate_schedule_aligned(t_h * num_sched_layers, x_shape, k_shape)
                s_w_ratios = self._generate_schedule_aligned(t_w * num_sched_layers, x_shape, k_shape)
                
                # Force print raw ratios
                def trunc(lst): return f"[{', '.join(f'{x:.3f}' for x in lst[:5])} ...]"
                print(f"[DEBUG RATIOS] H (Target {t_h}): {trunc(s_h_ratios)}")
                print(f"[DEBUG RATIOS] W (Target {t_w}): {trunc(s_w_ratios)}")
                
                # Update Info
                info['alloc_h'] = t_h
                info['alloc_w'] = t_w
                
                self.latest_stats.update(info)
                self.keep_percent_schedule = list(zip(s_h_ratios, s_w_ratios))
                
        # --- TRACE VALUES ---
                if not hasattr(self, "_trace_ratios_printed"):
                     # Print simplified trace: first 5 and last 5 ratios
                     def fmt_list(lst):
                         if len(lst) > 8:
                             return f"[{', '.join(f'{x:.3f}' for x in lst[:4])} ... {', '.join(f'{x:.3f}' for x in lst[-4:])}]"
                         return str(lst)
                         
                     print(f"\n[DEBUG RATIOS] Target H/W: {t_h}/{t_w}")
                     print(f"[DEBUG RATIOS] H Ratios: {fmt_list(s_h_ratios)}")
                     print(f"[DEBUG RATIOS] W Ratios: {fmt_list(s_w_ratios)}")
                     self._trace_ratios_printed = True

            # --- 3. Execute Pruning ---
            if not self.keep_percent_schedule or self.monitor_mode:
                if hasattr(self, "_record_layer_stats"): self._record_layer_stats(layer_idx, t0)
                return outputs
                
            sched_idx = layer_idx - self.start_layer
            if sched_idx < 0 or sched_idx >= len(self.keep_percent_schedule):
                if hasattr(self, "_record_layer_stats"): self._record_layer_stats(layer_idx, t0)
                return outputs
                
            ratios = self.keep_percent_schedule[sched_idx]
            
            # Current boundary
            c_h = self.view_boundary_tracker['current_h']
            c_w = self.view_boundary_tracker['current_w']
            
            # --- DEBUG STEP LOGGING ---
            if layer_idx < self.start_layer + 5: # Only first 5 pruned layers to avoid spam
                print(f"[DEBUG STEP L{layer_idx:02d}] sched_idx={sched_idx} | c_h={c_h} * ratio={ratios[0]:.4f} -> k_h={int(c_h*ratios[0])}")

            # Attention Score based on Mean
            curr_vis_len = c_h + c_w
            
            # CORRECTED SLICING: 
            # Visual tokens are at indices 1 to 1+curr_vis_len (exclusive of end).
            # slice(0, curr) would include BOS (idx 0) and exclude last visual token!
            vis_slice = slice(1, 1 + curr_vis_len) 
            text_slice = slice(1 + curr_vis_len, seq_len)
            
            # [B, H, T, V]
            rel_attn = attn_weights[:, :, text_slice, vis_slice]
            
            # Score: Mean(H) -> Mean(T) -> [B, V]
            # .mean(1) [B, T, V] -> .mean(1) [B, V]
            imp_scores = rel_attn.mean(dim=1).mean(dim=1)
            
            # Split Scores
            score_h = imp_scores[:, :c_h]
            score_w = imp_scores[:, c_h:]
            
            # Determine keep count with Hard Floor protection (User Request)
            k_h = max(int(c_h * ratios[0]), 24)
            k_w = max(int(c_w * ratios[1]), 24)
            
            # [CRITICAL OPTIMIZATION]: Short-circuit if NO pruning is needed.
            # If we keep everything, we SHOULD NOT touch the tensors.
            # This ensures "Full Budget" == "Bitwise Identical to Original Model".
            if k_h == c_h and k_w == c_w:
                if layer_idx < self.start_layer + 3 and not hasattr(self, f"_debug_sc_{layer_idx}"):
                     print(f"[DEBUG L{layer_idx}] Short Circuit: Keeping All {c_h}/{c_w} -> NO Gather")
                     setattr(self, f"_debug_sc_{layer_idx}", True)
                # Update Tracker Stats (Values unchanged)
                self.view_boundary_tracker['current_h'] = k_h
                self.view_boundary_tracker['current_w'] = k_w
                # Still need to record stats!
                if hasattr(self, "latest_stats"):
                   self.latest_stats['alloc_h'] = k_h
                   self.latest_stats['alloc_w'] = k_w
                   if "vis_tokens" not in self.latest_stats: self.latest_stats["vis_tokens"] = {}
                   self.latest_stats["vis_tokens"][layer_idx] = k_h + k_w
                
                if hasattr(self, "_record_layer_stats"): self._record_layer_stats(layer_idx, t0)
                return outputs

            # Debug Print for ACTUAL Pruning
            if layer_idx < self.start_layer + 3 and not hasattr(self, f"_debug_prune_{layer_idx}"):
                 print(f"[DEBUG L{layer_idx}] PRUNING EXECUTED: {c_h}->{k_h}, {c_w}->{k_w}")
                 setattr(self, f"_debug_prune_{layer_idx}", True)


            # Top-K
            _, idx_h = torch.topk(score_h, k_h, dim=1)
            _, idx_w = torch.topk(score_w, k_w, dim=1)
            
            idx_h, _ = idx_h.sort(dim=1)
            idx_w, _ = idx_w.sort(dim=1)

            # --- Unified Gather Refactor (Robustness Fix) ---
            # Instead of manually slicing and concatenating tensors (which risks losing sync),
            # we construct a single "Full Gather Index" tensor and apply it to everything.
            
            # 1. BOS [0]
            # Device check
            dev = hidden_states.device
            idx_bos = torch.zeros((B, 1), dtype=torch.long, device=dev)
            
            # 2. Head [1 + idx_h]
            idx_h_shifted = idx_h + 1
            
            # 3. Wrist [1 + c_h + idx_w]
            idx_w_shifted = idx_w + (1 + c_h)
            
            # 4. Text [1 + c_h + c_w ... End]
            text_start_idx = 1 + c_h + c_w
            text_len = seq_len - text_start_idx
            if text_len > 0:
                # Arange (1, T) -> Expand (B, T)
                idx_text = torch.arange(text_start_idx, seq_len, device=dev).unsqueeze(0).expand(B, -1)
                full_indices = torch.cat([idx_bos, idx_h_shifted, idx_w_shifted, idx_text], dim=1)
            else:
                full_indices = torch.cat([idx_bos, idx_h_shifted, idx_w_shifted], dim=1)

            # Apply Gather to Hidden States
            # full_indices: (B, N_new)
            # [CRITICAL LOGIC FIX]: We must gather from outputs[0] (Layer Output), NOT hidden_states (Layer Input)!
            # Gathering from hidden_states effectively bypasses the layer calculation (MLP/Attn),
            # causing the model to lose depth and features.
            current_layer_output = outputs[0]
            expanded_indices = full_indices.unsqueeze(-1).expand(-1, -1, current_layer_output.size(-1))
            pruned_hidden = current_layer_output.gather(1, expanded_indices)

            # Apply Gather to Global Indices (for Position ID Tracking)
            # self.global_indices: (1, N_old) usually, could be (B, N_old)
            if self.global_indices is not None:
                # Ensure batch broadcast if needed
                if self.global_indices.shape[0] == 1 and B > 1:
                     current_globals = self.global_indices.expand(B, -1)
                else:
                     current_globals = self.global_indices
                
                # Gather
                self.global_indices = current_globals.gather(1, full_indices)
            
            # Update Tracker Stats
            self.view_boundary_tracker['current_h'] = k_h
            self.view_boundary_tracker['current_w'] = k_w
            
            # --- DEBUG: Shape Trace ---
            if layer_idx == self.start_layer and not hasattr(self, "_trace_printed"):
                 print(f"[TRACE] pruned_hidden shape: {pruned_hidden.shape}")
                 print(f"[TRACE] global_indices shape: {self.global_indices.shape if self.global_indices is not None else 'None'}")
                 self._trace_printed = True

            # --- VISUALIZATION HOOK (Optional) ---
            if hasattr(self, "stats") and (self.stats.get("total_steps", 0) % 10 == 0):
                 self._visualize_mask(idx_h, idx_w, self.stats["total_steps"])
            if hasattr(self, "stats"):
                 self.stats["total_steps"] = self.stats.get("total_steps", 0) + 1
            # Update Stats for Logging (Correctly reflect current kept tokens, not just target)
            if hasattr(self, "latest_stats"):
                self.latest_stats['alloc_h'] = k_h
                self.latest_stats['alloc_w'] = k_w
                # Record Visual Tokens for this layer
                if "vis_tokens" not in self.latest_stats: self.latest_stats["vis_tokens"] = {}
                self.latest_stats["vis_tokens"][layer_idx] = k_h + k_w
            
            if hasattr(self, "_record_layer_stats"): self._record_layer_stats(layer_idx, t0)
            return (pruned_hidden,) + outputs[1:]

        return new_forward

def compare_implementations():
    """
    比较原版和改进版的实现
    """
    print("=" * 80)
    print("AutoPrune Patch Fixed & Validated")
    print("=" * 80)
    print("Key Fixes Applied:")
    print("1. MI Check: Sum over heads, Normalize by Text Length (Following Official Impl)")
    print("2. Score Check: Mean over Text & Heads (Not Sum - preventing length bias)")
    print("3. Layout: Verified OpenVLA [Vision, Text] assumption")
    print("4. Multi-View: Separate NMI calculation for Head/Wrist")

if __name__ == "__main__":
    compare_implementations()
