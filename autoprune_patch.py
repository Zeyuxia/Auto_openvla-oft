import torch
import torch.nn as nn
import math
import types
import numpy as np

# ==========================================
# Part 1: 数学工具 (保持原版逻辑)
# ==========================================

def mutual_information(attn, eps=1e-6):
    num_text, num_vision = attn.shape
    px = 1.0 / num_text
    p_xy = px * attn
    p_y = p_xy.sum(dim=0, keepdim=True)
    ratio = p_xy / (px * p_y + eps)
    MI = torch.sum(p_xy * torch.log2(torch.clamp(ratio, eps, None)))
    return MI

def calculate_dynamic_k(mi_value, mode='linear', k0=0.4, gamma=0.2):
    if mode == 'linear':
        return max((mi_value * (-gamma)) + k0, 0)
    return k0

def logistic_func(x, A, k, x0):
    return A / (1 + np.exp(k * (x - x0)))

def cal_sum_tokens_no_membership(keep_percent, token_num, seq_len, target_token_num, ori_token_num):
    token_sum_cap = min(int(target_token_num * 2.5), ori_token_num)
    base_for_keep = token_num - 1
    total = token_num 
    loop_len = min(seq_len - 1, len(keep_percent))
    for j in range(loop_len):
        keep_target = min(math.ceil(base_for_keep * keep_percent[j]), token_sum_cap)
        total += keep_target
    return total

def generate_keep_percent_abs(pruning_loc, v_token_num, seq_len, target_token_num, x0, dynamic_k, ori_token_num):
    keep_percent = []
    for pos_idx in pruning_loc:
        val = logistic_func(pos_idx, 0.75, dynamic_k, x0 + dynamic_k)
        keep_percent.append(val)

    v_token_val = v_token_num if isinstance(v_token_num, int) else v_token_num.item()
    target_total = seq_len * target_token_num
    original_keep_percent = keep_percent[:]
    
    low, high = 0.0, 20.0
    best_scale = 1.0
    min_diff = float('inf')
    
    # 二分查找最佳缩放比例
    for _ in range(30): 
        mid = (low + high) / 2
        scaled_percents = [p * mid for p in original_keep_percent]
        current_sum = cal_sum_tokens_no_membership(scaled_percents, v_token_val, seq_len, target_token_num, ori_token_num)
        
        diff = abs(current_sum - target_total)
        if diff < min_diff:
            min_diff = diff
            best_scale = mid
            if min_diff < 0.01: break
        
        if current_sum < target_total:
            low = mid 
        else:
            high = mid 

    return [p * best_scale for p in original_keep_percent]

# ==========================================
# Part 2: Monkey Patch (带安全区保护的稳健版)
# ==========================================

class AutoPrunePatch:
    def __init__(self, model, target_token_num=256, visual_tokens=512, # 修正为 512 (256*2)
                 x0=14.9, k0=0.4, gamma=0.2, start_layer=2):
        
        self.model = model
        self.target = target_token_num
        self.v_num = visual_tokens 
        self.ori_token_num = visual_tokens
        
        self.x0 = x0
        self.k0 = k0
        self.gamma = gamma
        self.start_layer = start_layer
        
        self.num_layers = len(model.layers)
        self.pruning_loc = list(range(start_layer, self.num_layers))
        
        self.keep_percent_schedule = [] 
        self.current_step_idx = 0       
        self.original_forwards = {}
        self.global_indices = None 

    def apply(self):
        print(f"✂️  AutoPrune Applied! Target: {self.target}, VisualTokens: {self.v_num}, Start: {self.start_layer}")
        for i, layer in enumerate(self.model.layers):
            self.original_forwards[i] = layer.forward
            layer.forward = types.MethodType(self._make_new_forward(i), layer)

    def _make_new_forward(self, layer_idx):
        def new_forward(layer_self, hidden_states, attention_mask=None, position_ids=None, **kwargs):
            
            B, Seq_Len, _ = hidden_states.shape

            # 0. 初始化全局索引 (第一层)
            if layer_idx == 0:
                self.global_indices = None
                self.current_step_idx = 0
            if self.global_indices is None:
                self.global_indices = torch.arange(Seq_Len, device=hidden_states.device).unsqueeze(0)

            # 1. 输入对齐：如果之前剪过，这里必须同步剪 position_ids
            # 防止索引越界
            if self.global_indices.shape[1] > Seq_Len: 
                 self.global_indices = torch.arange(Seq_Len, device=hidden_states.device).unsqueeze(0)

            # 如果 position_ids 比当前输入长，说明需要裁剪
            if position_ids is not None and position_ids.shape[1] > Seq_Len:
                position_ids = position_ids[:, self.global_indices[0]]
            
            # Mask 对齐 (简单方案：若不对齐直接设为None，Llama会自动生成)
            if attention_mask is not None and attention_mask.shape[-1] != Seq_Len:
                attention_mask = None 

            # 2. 执行原始 Forward
            kwargs['output_attentions'] = True
            outputs = self.original_forwards[layer_idx](
                hidden_states, attention_mask=attention_mask, position_ids=position_ids, **kwargs
            )
            
            current_hidden = outputs[0]
            attn_weights = outputs[1] 
            
            # =======================================================
            # 3. 剪枝逻辑
            # =======================================================
            # 条件：Prefill 阶段 (Seq > 1) + 序列足够长 + 在剪枝层
            if Seq_Len > 64 and layer_idx in self.pruning_loc:
                
                # --- 阶段 A: 计算 Schedule (仅一次) ---
                if layer_idx == self.pruning_loc[0]:
                    try:
                        # 采样计算 Text -> Image 的注意力
                        # 保守策略：只用最后 16 个 Token 作为 Text 代表
                        text_sample = 16
                        # 只有当序列包含完整的视觉部分时才计算
                        if Seq_Len > self.ori_token_num + text_sample:
                            # [B, H, Text_Sample, Visual_Tokens]
                            attn_sub = attn_weights[:, :, -text_sample:, 1:1+self.ori_token_num]
                            
                            sum_attn = 0
                            for head_idx in range(attn_sub.shape[1]):
                                sum_attn += mutual_information(attn_sub[0, head_idx, :, :])
                            
                            dynamic_k = calculate_dynamic_k(sum_attn.item(), 'linear', k0=self.k0, gamma=self.gamma)
                            
                            self.keep_percent_schedule = generate_keep_percent_abs(
                                self.pruning_loc, self.ori_token_num, self.num_layers, 
                                self.target, self.x0, dynamic_k, self.ori_token_num
                            )
                        else:
                            # 长度不够，不剪
                            self.keep_percent_schedule = [1.0] * len(self.pruning_loc)
                    except:
                        # 出错回退：轻微剪枝 (90%)
                        self.keep_percent_schedule = [0.9] * len(self.pruning_loc)
                    self.current_step_idx = 0

                # --- 阶段 B: 执行剪枝 ---
                if self.current_step_idx < len(self.keep_percent_schedule):
                    keep_p = self.keep_percent_schedule[self.current_step_idx]
                    self.current_step_idx += 1
                    
                    # 如果保留比例很高，跳过以节省计算
                    if keep_p >= 0.98: return outputs

                    target_keep = int(Seq_Len * keep_p)
                    # 保底：至少保留 Target + 64 (给文本留空间)
                    target_keep = max(self.target + 64, target_keep)

                    # 计算重要性 (Mean Attention)
                    imp_scores = attn_weights.mean(1).sum(dim=1) 
                    
                    # === [核心保护区: Safety Mask] ===
                    # 强制保护：前 10 个 (System) 和 后 48 个 (Instruction)
                    # 只有中间的 Token 允许被剪
                    safe_start = 10
                    safe_end = 48
                    
                    if Seq_Len > safe_start + safe_end:
                        # 将受保护区域的分数设为无限大
                        imp_scores[:, :safe_start] = 1e9
                        imp_scores[:, -safe_end:] = 1e9
                    
                    # Top-K 选择
                    keep_k = min(target_keep, Seq_Len)
                    _, keep_indices = torch.topk(imp_scores, keep_k, dim=1)
                    keep_indices, _ = keep_indices.sort(dim=1)
                    
                    # 更新全局索引映射
                    self.global_indices = self.global_indices[:, keep_indices[0]]
                    
                    # 执行 Gather 操作
                    if B == 1:
                        final_indices = keep_indices 
                        pruned_hidden = current_hidden.gather(1, final_indices.unsqueeze(-1).expand(-1, -1, current_hidden.size(-1)))
                        return (pruned_hidden,) + outputs[1:]

            return outputs
        return new_forward