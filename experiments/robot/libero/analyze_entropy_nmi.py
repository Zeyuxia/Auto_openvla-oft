"""
analyze_mi_trends.py

这是一个分析脚本，用于验证 OpenVLA 在执行任务过程中，不同视角（Head vs Wrist）的互信息（MI）变化趋势。
它不会对模型进行剪枝，而是作为"探针"记录 MI 值。
"""

import json
import logging
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Union, List, Dict

import numpy as np
import torch
import tqdm
import draccus

# 添加路径以导入项目模块
sys.path.append(os.getcwd())
# 假设我们在 experiments/robot/libero/ 目录下运行，或者在根目录下运行
# 尝试添加根目录
current_file_path = os.path.abspath(__file__)
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(current_file_path))))
sys.path.append(project_root)

from autoprune_patch_improved import mutual_information
from experiments.robot.libero.libero_utils import (
    get_libero_dummy_action,
    get_libero_env,
    get_libero_image,
    get_libero_wrist_image,
    quat2axisangle,
    save_rollout_video,
)
from experiments.robot.openvla_utils import (
    get_processor,
    resize_image_for_policy,
    get_action_head,
    get_noisy_action_projector,
    get_proprio_projector,
)
from experiments.robot.robot_utils import (
    get_action,
    get_image_resize_size,
    get_model,
    invert_gripper_action,
    normalize_gripper_action,
    set_seed_everywhere,
)
from experiments.robot.libero.run_libero_eval_pruned import (
    TaskSuite,
    TASK_MAX_STEPS,
    check_unnorm_key,
    load_initial_states,
)

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()],
)
logger = logging.getLogger(__name__)

@dataclass
class AnalysisConfig:
    # 模型参数
    model_family: str = "openvla"
    pretrained_checkpoint: Union[str, Path] = ""
    load_in_8bit: bool = False
    load_in_4bit: bool = False
    
    use_l1_regression: bool = True
    use_diffusion: bool = False
    
    # 任务参数
    task_suite_name: str = TaskSuite.LIBERO_SPATIAL
    task_id: int = 0
    num_episodes: int = 1  # 分析多少条轨迹
    
    # 分析参数
    layer_idx: int = 2     # 在哪一层计算 MI
    text_sample_ratio: float = 0.25
    visual_tokens_per_view: int = 256
    
    # 环境参数
    env_img_res: int = 256
    num_steps_wait: int = 10
    initial_states_path: str = "DEFAULT"
    center_crop: bool = True
    num_images_in_input: int = 2
    use_proprio: bool = True
    unnorm_key: str = ""
    use_film: bool = False

def calculate_entropy(attn: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """
    计算 Attention 分布的香农熵 (Shannon Entropy)
    H(X) = - sum(p(x) * log(p(x)))
    这里我们计算的是 Attention Map 在视觉 Token 维度上的熵。
    """
    # 1. 对 Text 维度求平均
    p_visual = attn.mean(dim=0)
    
    # 2. 归一化 (确保和为1)
    p_visual = p_visual / (p_visual.sum() + eps)
    
    # 3. 计算熵
    entropy = -torch.sum(p_visual * torch.log2(torch.clamp(p_visual, eps, None)))
    return entropy

class MIAnalyzer:
    """
    MI & Entropy 分析器：挂载到模型上，记录 MI 和 Entropy。
    """
    def __init__(self, model, layer_idx=2, text_sample_ratio=0.25, visual_tokens_per_view=256, task_id=0):
        self.model = model
        self.target_layer_idx = layer_idx
        self.text_sample_ratio = text_sample_ratio
        self.v_tokens = visual_tokens_per_view
        self.task_id = task_id
        self.logs = [] # 存储详细日志
        self.current_step = 0
        
        # 获取层对象
        if hasattr(model, "language_model"):
             self.llm = model.language_model
             self.layers = self.llm.model.layers
        elif hasattr(model, "model"):
            self.layers = model.model.layers
        else:
            self.layers = model.layers
            
        self.original_forward = None
        self.current_head_img = None
        self.current_wrist_img = None

    def update_images(self, head_img, wrist_img):
        """更新当前帧的原始图像用于可视化"""
        self.current_head_img = head_img
        self.current_wrist_img = wrist_img

    def attach(self):
        """挂载 Hook"""
        layer = self.layers[self.target_layer_idx]
        self.original_forward = layer.forward
        # 使用 types.MethodType 绑定新方法
        import types
        layer.forward = types.MethodType(self._analysis_forward, layer)
        print(f"🔍 MI Analyzer attached to Layer {self.target_layer_idx}")

    def detach(self):
        """卸载 Hook"""
        if self.original_forward:
            self.layers[self.target_layer_idx].forward = self.original_forward
            print("MI Analyzer detached.")

    def set_step(self, step):
        self.current_step = step

    def _analysis_forward(self, layer_self, hidden_states, attention_mask=None, position_ids=None, **kwargs):
        # 执行原始 Forward，必须输出 attention
        kwargs['output_attentions'] = True
        outputs = self.original_forward(hidden_states, attention_mask, position_ids, **kwargs)
        
        attn_weights = outputs[1] # (B, Heads, Seq_Len, Seq_Len)
        B, Heads, Seq_Len, _ = attn_weights.shape
        
        # 只在 Prefill 阶段 (Seq_Len > 1) 且序列足够长时计算
        # 假设结构: [BOS, View1(256), View2(256), Text...]
        total_visual = self.v_tokens * 2
        
        if Seq_Len > total_visual + 10:
            try:
                text_sample = max(8, int(Seq_Len * self.text_sample_ratio))
                
                # 提取 View 1 Attention (Head View)
                # Range: 1 to 1+256
                attn_v1 = attn_weights[:, :, -text_sample:, 1 : 1 + self.v_tokens]
                
                # 提取 View 2 Attention (Wrist View)
                # Range: 1+256 to 1+512
                attn_v2 = attn_weights[:, :, -text_sample:, 1 + self.v_tokens : 1 + 2 * self.v_tokens]
                
                # 计算 MI 和 Entropy
                mi_v1 = 0.0
                mi_v2 = 0.0
                ent_v1 = 0.0
                ent_v2 = 0.0
                
                for h in range(Heads):
                    mi_v1 += mutual_information(attn_v1[0, h]).item()
                    mi_v2 += mutual_information(attn_v2[0, h]).item()
                    ent_v1 += calculate_entropy(attn_v1[0, h]).item()
                    ent_v2 += calculate_entropy(attn_v2[0, h]).item()
                
                # Normalize by number of heads to get average per head
                mi_v1 /= Heads
                mi_v2 /= Heads
                ent_v1 /= Heads
                ent_v2 /= Heads
                
                # 计算最大熵 (对于256个Token)
                # H_max = log2(256) = 8.0
                h_max = 8.0
                
                # 计算 KL 散度 (Relative Entropy)
                # D_KL(P || U) = H_max - H(P)
                kl_v1 = h_max - ent_v1
                kl_v2 = h_max - ent_v2
                
                # 计算新的归一化指标 MI / KL
                metric_v1 = mi_v1 / (kl_v1 + 1e-6)
                metric_v2 = mi_v2 / (kl_v2 + 1e-6)

                # 记录
                self.logs.append({
                    "step": self.current_step,
                    "layer": self.target_layer_idx,
                    "view1_mi": mi_v1,
                    "view2_mi": mi_v2,
                    "view1_ent": ent_v1,
                    "view2_ent": ent_v2,
                    "view1_kl": kl_v1,
                    "view2_kl": kl_v2,
                    "view1_metric": metric_v1,
                    "view2_metric": metric_v2,
                    "seq_len": Seq_Len
                })
                
                # 保存 Attention Map 可视化 (每 30 步保存一次，保证采样约 5-8 张)
                if self.current_step == 0 or self.current_step % 30 == 0:
                    self._save_attention_map(attn_v1, attn_v2, self.current_step, self.task_id)
                
            except Exception as e:
                print(f"Analysis Error: {e}")
                
        return outputs

    def _save_attention_map(self, attn_v1, attn_v2, step, task_id):
        """保存 Attention Map 为图片"""
        try:
            import matplotlib.pyplot as plt
            import numpy as np
            
            # attn_v1 shape: (1, Heads, Text_Len, 256)
            # 我们取所有 Head 和所有 Text Token 的平均值，得到 (256,)
            # 然后 reshape 成 (16, 16)
            
            map1 = attn_v1[0].mean(dim=0).mean(dim=0).float().cpu().numpy().reshape(16, 16)
            map2 = attn_v2[0].mean(dim=0).mean(dim=0).float().cpu().numpy().reshape(16, 16)
            
            # 归一化以便可视化
            map1 = (map1 - map1.min()) / (map1.max() - map1.min() + 1e-6)
            map2 = (map2 - map2.min()) / (map2.max() - map2.min() + 1e-6)
            
            fig, axes = plt.subplots(2, 2, figsize=(10, 10))
            
            # 显示原图
            if self.current_head_img is not None:
                axes[0, 0].imshow(self.current_head_img)
                axes[0, 0].set_title("Original Head Image")
            axes[0, 0].axis('off')
            
            if self.current_wrist_img is not None:
                axes[0, 1].imshow(self.current_wrist_img)
                axes[0, 1].set_title("Original Wrist Image")
            axes[0, 1].axis('off')

            # 显示 Attention Map
            axes[1, 0].imshow(map1, cmap='viridis')
            axes[1, 0].set_title(f"View 1 Attention (MI={self.logs[-1]['view1_mi']:.2f})")
            axes[1, 0].axis('off')
            
            axes[1, 1].imshow(map2, cmap='viridis')
            axes[1, 1].set_title(f"View 2 Attention (MI={self.logs[-1]['view2_mi']:.2f})")
            axes[1, 1].axis('off')
            
            output_dir = "mi_analysis_results"
            os.makedirs(output_dir, exist_ok=True)
            save_path = os.path.join(output_dir, f"attn_map_task{task_id}_step{step}.png")
            plt.savefig(save_path)
            plt.close()
            print(f"  Saved attention map to {save_path}")
            
        except Exception as e:
            print(f"Failed to save attention map: {e}")

@draccus.wrap()
def main(cfg: AnalysisConfig):
    set_seed_everywhere(0)
    
    # 1. 加载模型
    print(f"Loading model: {cfg.pretrained_checkpoint}")
    model = get_model(cfg)
    processor = get_processor(cfg)
    
    # Load action head if needed
    action_head = None
    if cfg.use_l1_regression or cfg.use_diffusion:
        action_head = get_action_head(cfg, model.llm_dim)

    # Load noisy action projector if using diffusion
    noisy_action_projector = None
    if cfg.use_diffusion:
        noisy_action_projector = get_noisy_action_projector(cfg, model.llm_dim)

    # Load proprio projector
    proprio_projector = None
    if cfg.use_proprio:
        proprio_projector = get_proprio_projector(cfg, model.llm_dim, proprio_dim=8)
    
    # 检查 unnorm_key
    check_unnorm_key(cfg, model)
    
    # 2. 初始化 Analyzer
    analyzer = MIAnalyzer(
        model, 
        layer_idx=cfg.layer_idx,
        text_sample_ratio=cfg.text_sample_ratio,
        task_id=cfg.task_id
    )
    analyzer.attach()
    
    # 3. 准备环境
    BenchmarkClass = None
    # 简单的 Benchmark 工厂逻辑
    from libero.libero import benchmark
    BenchmarkClass = benchmark.get_benchmark(cfg.task_suite_name)
    bmk = BenchmarkClass()
    # bmk.get_task_names() 返回的是任务名称列表，bmk.get_task() 期望的是索引
    task = bmk.get_task(cfg.task_id)
    
    print(f"Analyzing Task: {task.name}")
    
    env, task_description = get_libero_env(task, cfg.model_family, resolution=cfg.env_img_res)
    
    # 4. 运行 Episode
    resize_size = get_image_resize_size(cfg)
    
    all_episode_logs = []
    
    for episode_idx in range(cfg.num_episodes):
        print(f"Running Episode {episode_idx + 1}/{cfg.num_episodes}...")
        
        # -------------------------------------------------------------------------
        # 严格对照 run_libero_eval_pruned.py 的初始化逻辑
        # -------------------------------------------------------------------------
        initial_states = load_initial_states(cfg, bmk, cfg.task_id)
        
        # Reset environment
        env.reset()
        
        # Set initial state if available
        if initial_states is not None:
            state_idx = episode_idx % len(initial_states)
            init_state = initial_states[state_idx]
            env.set_init_state(init_state)
            
        # Get first observation after setting state
        obs, _, _, _ = env.step(get_libero_dummy_action(cfg.model_family))
            
        # Wait for objects to stabilize (Warmup)
        for _ in range(cfg.num_steps_wait):
            obs, _, _, _ = env.step(get_libero_dummy_action(cfg.model_family))
            
        step_count = 0
        analyzer.logs = [] 
        rollout_frames = [] 
        
        # 获取任务指令
        instruction = task_description
        
        while step_count < TASK_MAX_STEPS[TaskSuite(cfg.task_suite_name)]:
            # 获取图像
            env_img = get_libero_image(obs)
            wrist_img = get_libero_wrist_image(obs)
            
            # 记录帧
            combined_frame = np.concatenate([env_img, wrist_img], axis=1)
            rollout_frames.append(combined_frame)

            # 预处理
            env_img_p = resize_image_for_policy(env_img, resize_size)
            wrist_img_p = resize_image_for_policy(wrist_img, resize_size)
            
            # 构造输入
            obs_dict = {
                "full_image": env_img_p,
            }
            if cfg.num_images_in_input > 1:
                obs_dict["wrist_image"] = wrist_img_p
            
            if cfg.use_proprio:
                proprio = np.concatenate(
                    (obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"])
                )
                obs_dict["state"] = proprio

            # 更新 Analyzer 的图像
            analyzer.update_images(env_img, wrist_img)
            
            # 更新 Analyzer 的 Step
            analyzer.set_step(step_count)
            
            # 推理
            with torch.no_grad():
                actions = get_action(
                    cfg=cfg,
                    model=model,
                    obs=obs_dict,
                    task_label=task_description,
                    processor=processor,
                    action_head=action_head,
                    proprio_projector=proprio_projector,
                    noisy_action_projector=noisy_action_projector,
                    use_film=cfg.use_film
                )
            
            # 执行动作 (严格对照)
            n_exec = min(len(actions), 8) 
            
            for i in range(n_exec):
                action = actions[i]
                action = normalize_gripper_action(action)
                action = invert_gripper_action(action)
                
                obs, reward, done, info = env.step(action)
                step_count += 1
                
                # 记录视频帧
                curr_env_img = get_libero_image(obs)
                curr_wrist_img = get_libero_wrist_image(obs)
                combined_frame = np.concatenate([curr_env_img, curr_wrist_img], axis=1)
                rollout_frames.append(combined_frame)
                
                if done: break
                if step_count >= TASK_MAX_STEPS[TaskSuite(cfg.task_suite_name)]: break
            
            if done: break
            
        # 保存本 Episode 数据
        all_episode_logs.append(analyzer.logs)
        print(f"Episode {episode_idx+1} finished with {len(analyzer.logs)} inference steps.")

        # 保存视频
        try:
            video_path = save_rollout_video(
                rollout_frames, 
                episode_idx, 
                success=done, 
                task_description=task_description
            )
            print(f"Saved video to {video_path}")
        except Exception as e:
            print(f"Failed to save video: {e}")

    # 5. 保存结果
    output_dir = "kl_analysis_results"
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f"kl_log_{cfg.task_suite_name}_task{cfg.task_id}.json")
    
    with open(output_path, "w") as f:
        json.dump({
            "task": task.name,
            "description": task_description,
            "episodes": all_episode_logs
        }, f, indent=2)
        
    print(f"✅ Analysis complete! Results saved to {output_path}")

    # 6. 可视化
    try:
        import matplotlib.pyplot as plt
        
        print("Generating plots...")
        for i, episode_logs in enumerate(all_episode_logs):
            if not episode_logs:
                continue
                
            steps = [log["step"] for log in episode_logs]
            mi_v1 = [log["view1_mi"] for log in episode_logs]
            mi_v2 = [log["view2_mi"] for log in episode_logs]
            kl_v1 = [log["view1_kl"] for log in episode_logs]
            kl_v2 = [log["view2_kl"] for log in episode_logs]
            metric_v1 = [log["view1_metric"] for log in episode_logs]
            metric_v2 = [log["view2_metric"] for log in episode_logs]
            
            fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 18), sharex=True)
            
            # Plot 1: Raw MI
            ax1.plot(steps, mi_v1, label="Head View (Global)", color="blue", marker='o')
            ax1.plot(steps, mi_v2, label="Wrist View (Local)", color="red", marker='s')
            ax1.set_title(f"Raw Mutual Information (MI)")
            ax1.set_ylabel("MI")
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            
            # Plot 2: KL Divergence (Attention Concentration)
            ax2.plot(steps, kl_v1, label="Head View KL (Spikiness)", color="cyan", marker='o')
            ax2.plot(steps, kl_v2, label="Wrist View KL (Spikiness)", color="magenta", marker='s')
            ax2.set_title(f"KL Divergence from Uniform (H_max - H)")
            ax2.set_ylabel("KL Divergence")
            ax2.legend()
            ax2.grid(True, alpha=0.3)
            
            # Plot 3: Normalized Metric (MI / KL)
            ax3.plot(steps, metric_v1, label="Head View Metric", color="green", marker='o')
            ax3.plot(steps, metric_v2, label="Wrist View Metric", color="orange", marker='s')
            ax3.set_title(f"Normalized Metric (MI / KL)")
            ax3.set_ylabel("MI / KL")
            ax3.set_xlabel("Time Step")
            ax3.legend()
            ax3.grid(True, alpha=0.3)
            
            plt.suptitle(f"Task: {task.name}\nInstruction: {task_description}", fontsize=12)
            plt.tight_layout()
            
            plot_path = os.path.join(output_dir, f"kl_plot_{cfg.task_suite_name}_task{cfg.task_id}_ep{i+1}.png")
            plt.savefig(plot_path, dpi=150)
            plt.close()
            print(f"  Saved plot to {plot_path}")
            
    except ImportError:
        print("⚠️ matplotlib not found. Skipping visualization.")
    except Exception as e:
        print(f"⚠️ Visualization failed: {e}")


if __name__ == "__main__":
    main()
