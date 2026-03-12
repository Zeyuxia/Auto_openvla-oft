"""
AutoPrune Patch (Optimized V3 - No Lazy)
特点：
1. 移除 Lazy Update：每步均执行策略计算，保证逻辑绝对正确。
2. 算子优化：利用 'Operator Fusion' (Mean dim=1,2) 减少 32 次 Kernel Launch。
3. 静态缓存：复用 'idx_bos'，减少 32 次 Tensor Allocation。
4. 同步合并：Strategy Metrics 使用单次 CPU Sync。
5. Bug Fix：start_layer 强制重置 view_boundary，修复 Tracker 状态污染。
"""

import torch
import torch.nn as nn
import math
import types
import time
import sys
import numpy as np
from typing import List, Optional, Tuple
from prismatic.vla.constants import ACTION_DIM, NUM_ACTIONS_CHUNK
from adaptive_budget_strategy import AdaptiveBudgetStrategy

def calculate_mi_and_kl(attn: torch.Tensor, eps: float = 1e-8) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    计算互信息(MI)和KL散度(KL)。
    attn: [..., Num_Text, Num_Vision] (Matches any batch dim)
    """
    num_text = attn.shape[-2]
    num_vision = attn.shape[-1]
    
    # Text token 的先验概率 (假设均匀)
    p_x = 1.0 / num_text 
    p_xy = attn * p_x 
    p_y = p_xy.sum(dim=-2) 
    
    # 1. 计算 MI
    p_y_broadcast = p_y.unsqueeze(-2) + eps
    ratio = attn / p_y_broadcast
    mi_element = p_xy * torch.log2(torch.clamp(ratio, eps, None))
    MI = mi_element.sum(dim=(-2, -1))
    
    # 2. 计算 KL (P(Y) || Uniform)
    u = 1.0 / num_vision
    kl_element = p_y * torch.log2(torch.clamp(p_y / u, eps, None))
    KL = kl_element.sum(dim=-1)
    
    return MI, KL

def calculate_dynamic_k(global_metric: float, k0: float = 0.4, gamma: float = 0.2) -> float:
    # AutoPrune 论文公式: k = k0 - gamma * I (Metric)
    return max(k0 - (global_metric * gamma), 0.05)

def generate_keep_schedule_for_view(
    num_layers: int,
    start_layer: int,
    target_count: int,
    x0: float, 
    k: float,
    view_tokens: int
) -> List[float]:
    if view_tokens <= target_count:
        return [1.0] * (num_layers - start_layer)

    target_final_ratio = target_count / view_tokens
    layers_indices = list(range(start_layer, num_layers))
    
    # Logistic Curve Calculation
    raw_values = []
    for l in layers_indices:
        val = 1.0 / (1.0 + np.exp(k * (l - x0)))
        raw_values.append(val)
    
    current_final_ratio = raw_values[-1]
    scaled_cumulative_ratios = []
    
    if current_final_ratio < 1e-6:
        scale = 1.0
    else:
        scale = target_final_ratio / current_final_ratio
        
    for v in raw_values:
        scaled = v * scale
        scaled = max(scaled, target_final_ratio)
        scaled = min(scaled, 1.0)
        scaled_cumulative_ratios.append(scaled)
        
    step_ratios = []
    prev_cum = 1.0 
    
    for cum in scaled_cumulative_ratios:
        step = cum / prev_cum
        step = max(0.01, min(1.0, step))
        step_ratios.append(step)
        prev_cum = cum
        
    return step_ratios

class AutoPrunePatchImproved:
    """
    AutoPrune Patch (Optimized, No Lazy)
    """
    def __init__(
        self,
        model,
        visual_tokens: int = 512,   
        x0: float = 4,   
        k0: float = 0.4,            
        gamma: float = 0.22,        
        start_layer: int = 1,       
        num_views: int = 2,  
        allocation_temp: float = 0.4, 
        update_freq: int = 1,  # Kept for compatibility but unused (Logical freq=1)
        text_sample_ratio: float = 0.25,
        safe_ratio: float = 0.4,
        budget_strategy = None
    ):
        self.model = model
        self.v_num = visual_tokens
        self.num_views = num_views
        self.tokens_per_view = visual_tokens // num_views
        self.start_layer = start_layer
        self.allocation_temp = allocation_temp
        
        # --- Auto-Detect Logic ---
        try:
            if hasattr(model, "vision_backbone"):
                vb = model.vision_backbone
                patch_count = vb.get_num_patches() if hasattr(vb, "get_num_patches") else None
                img_count = vb.get_num_images_in_input() if hasattr(vb, "get_num_images_in_input") else 1
                if patch_count is not None:
                    detected_v_num = patch_count * img_count
                    if detected_v_num != visual_tokens:
                        pass 
        except Exception:
            pass

        if budget_strategy is None:
            self.strategy = AdaptiveBudgetStrategy(
                k0=k0, x0=x0, gamma=gamma,
                mu=18.0, tau=5.0 
            )
        else:
            self.strategy = budget_strategy
            
        self.text_sample_ratio = text_sample_ratio
        self.safe_ratio = safe_ratio
        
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
        
        # State tracking (Per Episode/Step)
        # These are updated in real-time at start_layer
        self.keep_percent_schedule = [] 
        # Note: schedule stores tuples (ratio_h, ratio_w)
        
        self.view_boundary_tracker = {}
        self.original_forwards = {}
        self.global_indices = None 
        
        self.cached_rank = None # Could reuse rank if inputs don't change, but inputs do change.

        self.latest_stats = {"original": 0, "final": 0, "layer_tokens": {}, "vis_tokens": {}, "layer_times": {}}
        self.monitor_mode = False
        
        # [New] Static Tensor Cache
        self.static_cache = {
            "idx_bos": None,
            "seq_len": -1
        }

    def _calculate_effective_rank(self, hidden_states, text_indices):
        """ 计算 Text Embedding 的 Nu-effective Rank (L) """
        try:
            target_ids = text_indices[0] if text_indices.shape[0] > 0 else None
            if target_ids is None or len(target_ids) < 2:
                return 3.5 
                
            x = hidden_states[0, target_ids, :].float() 
            if x.shape[0] > 128: 
                perm = torch.randperm(x.shape[0])[:128]
                x = x[perm]
                
            s = torch.linalg.svdvals(x)
            s = s / s.sum()
            entropy = -(s * torch.log(s + 1e-6)).sum()
            return torch.exp(entropy).item()
        except Exception:
            return 3.5

    def reset_cache(self):
        self.cached_rank = None
        # No step counter to reset

    def apply(self):
        if not self.layers:
            print("❌ Error: Could not find model layers to patch.")
            return
            
        print(f"✅ AutoPrune (Optimized V3 - No Lazy) Applied.")
        
        for i, layer in enumerate(self.layers):
            self.original_forwards[i] = layer.forward
            layer.forward = types.MethodType(self._make_new_forward(i), layer)

        if hasattr(self.model, "_regression_or_discrete_prediction"):
             self.model._regression_or_discrete_prediction = types.MethodType(self._patched_regression_or_discrete_prediction, self.model)

    def _patched_regression_or_discrete_prediction(self, model_self, input_embeddings, all_actions_mask, projected_patch_embeddings, attention_mask, labels, NUM_PATCHES, NUM_PROMPT_TOKENS, action_head=None):
        all_actions_mask = all_actions_mask.unsqueeze(-1) 
        input_embeddings = input_embeddings * ~all_actions_mask

        multimodal_embeddings, multimodal_attention_mask = model_self._build_multimodal_attention(
            input_embeddings, projected_patch_embeddings, attention_mask
        )

        language_model_output = model_self.language_model(
            input_ids=None,
            attention_mask=multimodal_attention_mask,
            inputs_embeds=multimodal_embeddings,
            output_attentions=False,
            output_hidden_states=True,
            return_dict=True,
        )

        last_hidden_states = language_model_output.hidden_states[-1] 
        action_len = ACTION_DIM * NUM_ACTIONS_CHUNK
        actions_hidden_states = last_hidden_states[:, -action_len:, :]

        if action_head is not None:
            normalized_actions = action_head.predict_action(actions_hidden_states)
            normalized_actions = normalized_actions.reshape(NUM_ACTIONS_CHUNK, ACTION_DIM)
            normalized_actions = normalized_actions.float().cpu().detach().numpy()
        else:
            predicted_action_token_ids = (language_model_output.logits[:, -action_len:,].argmax(dim=2).cpu().numpy())
            discretized_actions = model_self.vocab_size - predicted_action_token_ids
            discretized_actions = np.clip(discretized_actions - 1, a_min=0, a_max=model_self.bin_centers.shape[0] - 1)
            normalized_actions = model_self.bin_centers[discretized_actions]
            normalized_actions = normalized_actions.reshape(NUM_ACTIONS_CHUNK, ACTION_DIM)

        return normalized_actions, actions_hidden_states

    def _make_new_forward(self, layer_idx):
        def new_forward(self_layer, hidden_states, attention_mask=None, position_ids=None, **kwargs):
            t0 = time.perf_counter()
            B, seq_len, _ = hidden_states.shape

            # --- INIT AND TRACKING ---
            if layer_idx == 0:
                self.global_indices = torch.arange(seq_len, device=hidden_states.device).unsqueeze(0)
                
                # --- [OPTIMIZATION 2] Static Cache Check ---
                if self.static_cache["seq_len"] != seq_len:
                    self.static_cache["seq_len"] = seq_len
                    # Reset bos cache if length changed (just in case dev/batch changed)
                    self.static_cache["idx_bos"] = None 

            if self.global_indices is None:
                 self.global_indices = torch.arange(seq_len, device=hidden_states.device).unsqueeze(0)

            if position_ids is None:
                position_ids = self.global_indices
            else:
                if position_ids.shape[1] > seq_len:
                    position_ids = position_ids[:, self.global_indices[0]]

            if attention_mask is not None and attention_mask.shape[-1] != seq_len:
                attention_mask = None

            # --- ORIGINAL FORWARD ---
            kwargs['output_attentions'] = True
            
            outputs = self.original_forwards[layer_idx](
                hidden_states, 
                attention_mask=attention_mask, 
                position_ids=position_ids, 
                **kwargs
            )

            # --- EXIT CONDITIONS ---
            if layer_idx < self.start_layer or seq_len <= 88: 
                return outputs
                
            attn_weights = outputs[1] 
            if attn_weights is None:
                return outputs

            # --- (IMPORTANT) VIEW BOUNDARY RESET & TRACKING ---
            if layer_idx == self.start_layer:
                # [BUG FIX] FORCE RESET at Start Layer
                self.view_boundary_tracker['current_h'] = self.tokens_per_view
                self.view_boundary_tracker['current_w'] = self.tokens_per_view
            else:
                 if 'current_h' not in self.view_boundary_tracker: return outputs 
                 c_h = self.view_boundary_tracker['current_h']
                 c_w = self.view_boundary_tracker['current_w']
                 if seq_len <= c_h + c_w + 1: return outputs

            # --- STRATEGY UPDATE (Run EVERY STEP at start_layer) ---
            if layer_idx == self.start_layer:
                # 1. Calculate Rank 
                text_start = 1 + self.view_boundary_tracker['current_h'] + self.view_boundary_tracker['current_w']
                text_indices = torch.arange(text_start, seq_len, device=hidden_states.device)
                
                rank_score = self._calculate_effective_rank(hidden_states, text_indices)
                # self.cached_rank = rank_score # Cache not used in No-Lazy mode
                
                # 2. Calculate MI/KL Metric
                curr_vis_len = self.view_boundary_tracker['current_h'] + self.view_boundary_tracker['current_w']
                
                # Sample text for speed
                num_txt = len(text_indices)
                if num_txt > 0:
                    sample_k = max(int(num_txt * self.text_sample_ratio), 1)
                    sample_ids = text_indices[-sample_k:]
                    # Slice Attn using relative indices
                    # Need to align text_indices to attn map coordinates [0..seq_len]
                    # But text_indices ARE absolute [text_start...]. 
                    # Attn map input is [seq_len, seq_len]
                    # But wait! text_indices are relative to CURRENT hidden_states. Perfect.
                    attn_sample = attn_weights[:, :, sample_ids, 1:1+curr_vis_len]
                else:
                    attn_sample = attn_weights[:, :, :, 1:1+curr_vis_len]

                # Split attn into Head/Wrist
                curr_c_h = self.view_boundary_tracker['current_h']
                
                # Separate compute for Head part
                attn_h = attn_sample[..., :curr_c_h]
                mi_h, _ = calculate_mi_and_kl(attn_h)
                
                # Separate compute for Wrist part
                attn_w = attn_sample[..., curr_c_h:]
                mi_w, _ = calculate_mi_and_kl(attn_w)

                # --- [OPTIMIZATION 3] Fused Sync (Lock Bundling) ---
                metrics_tensor = torch.stack([mi_h.mean(), mi_w.mean()])
                metrics_cpu = metrics_tensor.tolist() # Single synchronization point
                
                metric_h = metrics_cpu[0]
                metric_w = metrics_cpu[1]
                
                # 3. Consult Strategy (Get Budget)
                b_total, info = self.strategy.decide_budget(
                    metric_head=metric_h,
                    metric_wrist=metric_w,
                    effective_rank=rank_score
                )
                
                # 4. Allocate Budget (Head vs Wrist softmax)
                m_arr = np.array([metric_h, metric_w])
                exps = np.exp(m_arr / self.allocation_temp)
                probs = exps / exps.sum()
                
                alloc_h = int(b_total * probs[0])
                alloc_w = int(b_total * probs[1])
                
                # Safety Guards
                safe_h = int(self.tokens_per_view * self.safe_ratio)
                safe_w = int(self.tokens_per_view * self.safe_ratio)
                alloc_h = max(alloc_h, safe_h)
                alloc_w = max(alloc_w, safe_w)
                
                # 5. Generate Ratio Schedules
                k_dyn_h = calculate_dynamic_k(metric_h, self.strategy.k0 if hasattr(self.strategy, 'k0') else 0.4, self.strategy.gamma if hasattr(self.strategy, 'gamma') else 0.2)
                k_dyn_w = calculate_dynamic_k(metric_w, self.strategy.k0 if hasattr(self.strategy, 'k0') else 0.4, self.strategy.gamma if hasattr(self.strategy, 'gamma') else 0.2)
                
                x0_val = self.strategy.x0 if hasattr(self.strategy, 'x0') else 4.0
                
                sched_h = generate_keep_schedule_for_view(
                    self.num_layers, self.start_layer, alloc_h, x0_val, k_dyn_h, self.view_boundary_tracker['current_h']
                )
                sched_w = generate_keep_schedule_for_view(
                    self.num_layers, self.start_layer, alloc_w, x0_val, k_dyn_w, self.view_boundary_tracker['current_w']
                )
                
                self.keep_percent_schedule = list(zip(sched_h, sched_w))
                self.latest_stats.update(info)
                self.latest_stats['alloc_h'] = alloc_h
                self.latest_stats['alloc_w'] = alloc_w
            
            # --- PRUNING EXECUTION ---
            if not self.keep_percent_schedule: 
                return outputs 
                
            sched_idx = layer_idx - self.start_layer
            
            # Bound check
            if sched_idx >= len(self.keep_percent_schedule):
                ratio_h = 1.0
                ratio_w = 1.0
            else:
                ratio_h, ratio_w = self.keep_percent_schedule[sched_idx]
                
            c_h = self.view_boundary_tracker['current_h']
            c_w = self.view_boundary_tracker['current_w']
            
            # --- IMP SCORE CALC ---
            curr_vis_len = c_h + c_w
            vis_slice = slice(1, 1 + curr_vis_len) 
            text_slice = slice(1 + curr_vis_len, seq_len)
            
            rel_attn = attn_weights[:, :, text_slice, vis_slice]
            # --- [OPTIMIZATION 1] Fused Reduction ---
            # Mean over Heads(1) and Text(2) in ONE Kernel
            imp_scores = rel_attn.mean(dim=(1, 2))
            
            score_h = imp_scores[:, :c_h]
            score_w = imp_scores[:, c_h:]
            
            # Top-K
            k_h = min(max(int(c_h * ratio_h), 24), c_h)
            k_w = min(max(int(c_w * ratio_w), 24), c_w)
            
            if k_h == c_h and k_w == c_w:
                return outputs

            # Sort
            _, idx_h = torch.topk(score_h, k_h, dim=1)
            _, idx_w = torch.topk(score_w, k_w, dim=1)
            idx_h, _ = idx_h.sort(dim=1) 
            idx_w, _ = idx_w.sort(dim=1)
            
            # --- [OPTIMIZATION 2] Use Static Cache for BOS (Safe only) ---
            dev = hidden_states.device
            idx_bos = self.static_cache.get("idx_bos")
            if idx_bos is None or idx_bos.device != dev:
                idx_bos = torch.zeros((B, 1), dtype=torch.long, device=dev)
                self.static_cache["idx_bos"] = idx_bos
            
            # Shift indices
            idx_h_shifted = idx_h + 1
            idx_w_shifted = idx_w + (1 + c_h)
            
            # Text Indices (Dynamic arange for safety)
            text_start_idx = 1 + c_h + c_w
            idx_text = torch.arange(text_start_idx, seq_len, device=dev).unsqueeze(0).expand(B, -1)
            
            full_indices = torch.cat([idx_bos, idx_h_shifted, idx_w_shifted, idx_text], dim=1)
            
            # Gather
            current_layer_output = outputs[0]
            expanded_indices = full_indices.unsqueeze(-1).expand(-1, -1, current_layer_output.size(-1))
            pruned_hidden = current_layer_output.gather(1, expanded_indices)
            
            # Global Indices Update
            if self.global_indices is not None:
                if self.global_indices.shape[0] == 1 and B > 1:
                     current_globals = self.global_indices.expand(B, -1)
                else:
                     current_globals = self.global_indices
                self.global_indices = current_globals.gather(1, full_indices)
            
            # Update Tracker
            self.view_boundary_tracker['current_h'] = k_h
            self.view_boundary_tracker['current_w'] = k_w
            
            return (pruned_hidden,) + outputs[1:]

        return new_forward
