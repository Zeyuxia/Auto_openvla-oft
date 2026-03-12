"""
run_libero_eval_pruned.py

Evaluates a trained OpenVLA-OFT policy with AutoPrune in LIBERO simulation benchmark.
This script integrates AutoPrune's dynamic token pruning mechanism for efficiency.
"""

import json
import logging
import os
import sys
import time
import matplotlib.pyplot as plt
from collections import deque
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Optional, Union

try:
    import draccus
except ImportError:
    print("Warning: draccus not installed. Please install it with: pip install draccus==0.8.0")
    import argparse
    # Create a simple wrapper for compatibility
    class draccus:
        @staticmethod
        def wrap(cls=None):
            if cls is None:
                # Used as @draccus.wrap() without arguments
                def decorator(fn):
                    return fn
                return decorator
            else:
                # Used as @draccus.wrap(ConfigClass)
                return cls

import numpy as np
import torch
import tqdm
from libero.libero import benchmark

# Append current directory so that interpreter can find autoprune_patch_improved
sys.path.append(os.getcwd())
from autoprune_patch_improved import AutoPrunePatchImproved

# Append current directory so that interpreter can find experiments.robot
sys.path.append("../..")
from experiments.robot.libero.libero_utils import (
    get_libero_dummy_action,
    get_libero_env,
    get_libero_image,
    get_libero_wrist_image,
    quat2axisangle,
    save_rollout_video,
)
from experiments.robot.openvla_utils import (
    get_action_head,
    get_noisy_action_projector,
    get_processor,
    get_proprio_projector,
    resize_image_for_policy,
    prepare_images_for_vla,
)
from experiments.robot.robot_utils import (
    DATE_TIME,
    get_action,
    get_image_resize_size,
    get_model,
    invert_gripper_action,
    normalize_gripper_action,
    set_seed_everywhere,
    DEVICE,
)
from prismatic.vla.constants import NUM_ACTIONS_CHUNK


# Define task suite constants
class TaskSuite(str, Enum):
    LIBERO_SPATIAL = "libero_spatial"
    LIBERO_OBJECT = "libero_object"
    LIBERO_GOAL = "libero_goal"
    LIBERO_10 = "libero_10"
    LIBERO_90 = "libero_90"


# Define max steps for each task suite
TASK_MAX_STEPS = {
    TaskSuite.LIBERO_SPATIAL: 220,  # longest training demo has 193 steps
    TaskSuite.LIBERO_OBJECT: 280,  # longest training demo has 254 steps
    TaskSuite.LIBERO_GOAL: 300,  # longest training demo has 270 steps
    TaskSuite.LIBERO_10: 520,  # longest training demo has 505 steps
    TaskSuite.LIBERO_90: 400,  # longest training demo has 373 steps
}


# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()],
)
logger = logging.getLogger(__name__)


@dataclass
class GenerateConfig:
    # fmt: off

    #################################################################################################################
    # Model-specific parameters
    #################################################################################################################
    model_family: str = "openvla"                    # Model family
    pretrained_checkpoint: Union[str, Path] = ""     # Pretrained checkpoint path

    use_l1_regression: bool = True                   # If True, uses continuous action head with L1 regression objective
    use_diffusion: bool = False                      # If True, uses continuous action head with diffusion modeling objective (DDIM)
    num_diffusion_steps_train: int = 50              # (When `diffusion==True`) Number of diffusion steps used for training
    num_diffusion_steps_inference: int = 50          # (When `diffusion==True`) Number of diffusion steps used for inference
    use_film: bool = False                           # If True, uses FiLM to infuse language inputs into visual features
    num_images_in_input: int = 2                     # Number of images in the VLA input (default: 1)
    use_proprio: bool = True                         # Whether to include proprio state in input

    center_crop: bool = True                         # Center crop? (if trained w/ random crop image aug)
    num_open_loop_steps: int = 8                     # Number of actions to execute open-loop before requerying policy

    lora_rank: int = 32                              # Rank of LoRA weight matrix (MAKE SURE THIS MATCHES TRAINING!)

    unnorm_key: Union[str, Path] = ""                # Action un-normalization key

    load_in_8bit: bool = False                       # (For OpenVLA only) Load with 8-bit quantization
    load_in_4bit: bool = False                       # (For OpenVLA only) Load with 4-bit quantization

    #################################################################################################################
    # Masking parameters (NEW)
    #################################################################################################################
    mask_view: str = "none"                          # "head", "wrist", or "none"
    mask_ratio: float = 0.0                          # Ratio of patches to mask (0.0 to 1.0)
    mask_strategy: str = "random"                    # "random", "attention_high" (mask most attended), "attention_low" (mask least attended)
    mask_layer_idx: int = 14                         # Layer index to extract attention from (middle-deep layers usually best)

    #################################################################################################################
    # AutoPrune parameters (NEW)
    #################################################################################################################
    use_auto_prune: bool = False                     # Whether to enable AutoPrune token pruning
    target_token_num: int = 64                       # Target number of tokens to keep after pruning
    visual_tokens: int = 512                         # Number of visual tokens (usually 256 * num_images_in_input)
    x0: float = 14.9                                 # Horizontal shift parameter for logistic curve
    k0: float = 0.4                                  # Base slope parameter
    gamma: float = 0.2                               # Sensitivity parameter
    pruning_start_layer: int = 2                     # Layer to start applying pruning
    text_sample_ratio: float = 0.25                  # Ratio of text tokens used to estimate MI
    safe_ratio: float = 0.2                          # Ratio of tokens kept as safety window

    #################################################################################################################
    # LIBERO environment-specific parameters
    #################################################################################################################
    task_suite_name: str = TaskSuite.LIBERO_SPATIAL  # Task suite
    num_steps_wait: int = 10                         # Number of steps to wait for objects to stabilize in sim
    num_trials_per_task: int = 50                    # Number of rollouts per task
    initial_states_path: str = "DEFAULT"             # "DEFAULT", or path to initial states JSON file
    env_img_res: int = 256                           # Resolution for environment images (not policy input resolution)
    task_id: Optional[int] = None                    # If specified, only evaluate this task ID


    #################################################################################################################
    # Utils
    #################################################################################################################
    run_id_note: Optional[str] = None                # Extra note to add to end of run ID for logging
    local_log_dir: str = "./experiments/logs"        # Local directory for eval logs

    use_wandb: bool = False                          # Whether to also log results in Weights & Biases
    wandb_entity: str = "your-wandb-entity"          # Name of WandB entity
    wandb_project: str = "your-wandb-project"        # Name of WandB project

    seed: int = 7                                    # Random Seed (for reproducibility)

    # fmt: on


def validate_config(cfg: GenerateConfig) -> None:
    """Validate configuration parameters."""
    assert cfg.pretrained_checkpoint is not None, "pretrained_checkpoint must not be None!"

    if "image_aug" in str(cfg.pretrained_checkpoint):
        assert cfg.center_crop, "Expecting `center_crop==True` because model was trained with image augmentations!"

    assert not (cfg.load_in_8bit and cfg.load_in_4bit), "Cannot use both 8-bit and 4-bit quantization!"

    # Validate task suite
    assert cfg.task_suite_name in [suite.value for suite in TaskSuite], f"Invalid task suite: {cfg.task_suite_name}"

    # Validate AutoPrune parameters
    if cfg.use_auto_prune:
        assert cfg.target_token_num > 0, "target_token_num must be positive!"
        assert cfg.visual_tokens > 0, "visual_tokens must be positive!"
        assert cfg.pruning_start_layer >= 0, "pruning_start_layer must be non-negative!"
        logger.info(f"AutoPrune enabled: target_token_num={cfg.target_token_num}, visual_tokens={cfg.visual_tokens}")


def initialize_model(cfg: GenerateConfig):
    """Initialize model and associated components."""
    # Load model
    model = get_model(cfg)

    # Load proprio projector if needed
    proprio_projector = None
    if cfg.use_proprio:
        proprio_projector = get_proprio_projector(
            cfg,
            model.llm_dim,
            proprio_dim=8,  # 8-dimensional proprio for LIBERO
        )

    # Load action head if needed
    action_head = None
    if cfg.use_l1_regression or cfg.use_diffusion:
        action_head = get_action_head(cfg, model.llm_dim)

    # Load noisy action projector if using diffusion
    noisy_action_projector = None
    if cfg.use_diffusion:
        noisy_action_projector = get_noisy_action_projector(cfg, model.llm_dim)

    # Get OpenVLA processor if needed
    processor = None
    if cfg.model_family == "openvla":
        processor = get_processor(cfg)

    # Apply AutoPrune if enabled
    auto_prune_patch = None
    if cfg.use_auto_prune:
        logger.info("Applying AutoPrune patch to model...")
        auto_prune_patch = AutoPrunePatchImproved(
            model=model,
            target_token_num=cfg.target_token_num,
            visual_tokens=cfg.visual_tokens,
            x0=cfg.x0,
            k0=cfg.k0,
            gamma=cfg.gamma,
            start_layer=cfg.pruning_start_layer,
            text_sample_ratio=cfg.text_sample_ratio,
            safe_ratio=cfg.safe_ratio,
        )
        auto_prune_patch.apply()
        logger.info("AutoPrune patch applied successfully!")

    return model, action_head, proprio_projector, noisy_action_projector, processor, auto_prune_patch


def check_unnorm_key(cfg: GenerateConfig, model) -> None:
    """Check unnorm_key matches model config."""
    if cfg.unnorm_key == "":
        # Try to infer from checkpoint path
        if "libero_spatial" in str(cfg.pretrained_checkpoint):
            cfg.unnorm_key = "libero_spatial"
        elif "libero_object" in str(cfg.pretrained_checkpoint):
            cfg.unnorm_key = "libero_object"
        elif "libero_goal" in str(cfg.pretrained_checkpoint):
            cfg.unnorm_key = "libero_goal"
        elif "libero_10" in str(cfg.pretrained_checkpoint):
            cfg.unnorm_key = "libero_10"
        elif "libero_90" in str(cfg.pretrained_checkpoint):
            cfg.unnorm_key = "libero_90"
        else:
            logger.warning("Could not infer unnorm_key, using default: libero_spatial")
            cfg.unnorm_key = "libero_spatial"
    
    # Verify key exists in model stats
    if model is not None and hasattr(model, "norm_stats"):
        if cfg.unnorm_key not in model.norm_stats:
            logger.warning(f"unnorm_key '{cfg.unnorm_key}' not found in model stats!")
            # Try to find a better match (e.g. with _no_noops)
            found = False
            for key in model.norm_stats.keys():
                if cfg.unnorm_key in key:
                    logger.info(f"Switching to available key: '{key}'")
                    cfg.unnorm_key = key
                    found = True
                    break
            if not found and len(model.norm_stats) == 1:
                 key = list(model.norm_stats.keys())[0]
                 logger.info(f"Switching to single available key: '{key}'")
                 cfg.unnorm_key = key


def setup_logging(cfg: GenerateConfig):
    """Setup logging configuration."""
    if cfg.use_wandb:
        import wandb

        wandb.init(
            entity=cfg.wandb_entity,
            project=cfg.wandb_project,
            name=f"{cfg.task_suite_name}-{cfg.model_family}-{'pruned' if cfg.use_auto_prune else 'baseline'}",
            config=cfg.__dict__,
        )


def load_initial_states(cfg: GenerateConfig, task_suite, task_id: int, log_file=None):
    """Load initial states for the task."""
    if cfg.initial_states_path == "DEFAULT":
        return task_suite.get_task_init_states(task_id)

    initial_states_path = Path(cfg.initial_states_path)
    if not initial_states_path.exists():
        logger.warning(f"Initial states path {initial_states_path} does not exist!")
        return None

    try:
        with open(initial_states_path, "r") as f:
            initial_states = json.load(f)
        return initial_states[f"{task_suite.name}/{task_id}.yaml"]
    except Exception as e:
        logger.error(f"Failed to load initial states: {e}")
        return None


class AttentionCapturer:
    """Helper to capture attention weights from model."""
    def __init__(self, model, layer_idx=14):
        self.attn_weights = None
        self.layer_idx = layer_idx
        
        # Locate layer
        if hasattr(model, "language_model"):
             self.layer = model.language_model.model.layers[layer_idx]
        elif hasattr(model, "model"):
            self.layer = model.model.layers[layer_idx]
        else:
            self.layer = model.layers[layer_idx]
            
        self.hook_handle = None

    def attach(self):
        self.hook_handle = self.layer.register_forward_hook(self._hook)

    def detach(self):
        if self.hook_handle:
            self.hook_handle.remove()
            self.hook_handle = None

    def _hook(self, module, input, output):
        # output is a tuple.
        # In newer transformers, it might contain (hidden_states, cache) or (hidden_states, attentions, cache).
        # We search for the attention tensor (4D tensor).
        self.attn_weights = None
        for val in output:
            if isinstance(val, torch.Tensor) and val.ndim == 4:
                # Assumes the first 4D tensor found is the attention weights
                # Shape: [Batch, Heads, QueryLen, KeyLen]
                self.attn_weights = val.detach().cpu()
                break



def apply_patch_mask(image: np.ndarray, ratio: float, patch_size: int = 14, strategy: str = "random", importance_scores: np.ndarray = None) -> np.ndarray:
    """
    Apply patch masking to the image.
    image: (H, W, 3) numpy array
    ratio: float, 0.0 to 1.0
    patch_size: int, default 14
    strategy: "random", "attention_high", "attention_low"
    importance_scores: (Num_Patches,) score for each patch. Required if strategy is not random.
    """
    if ratio <= 0.0:
        return image
    if ratio >= 1.0:
        return np.zeros_like(image)
        
    H, W, C = image.shape
    # Calculate grid size (224 / 14 = 16)
    h_patches = H // patch_size
    w_patches = W // patch_size
    num_patches = h_patches * w_patches  # 256
    
    num_masked = int(num_patches * ratio)
    if num_masked == 0:
        return image
        
    mask_indices = []
    
    if strategy == "random":
        mask_indices = np.random.choice(num_patches, num_masked, replace=False)
    
    elif strategy in ["attention_high", "attention_low"]:
        if importance_scores is None:
            # Fallback to random if no scores provided
            mask_indices = np.random.choice(num_patches, num_masked, replace=False)
        else:
            # importance_scores shape: (256,)
            # Sort indices based on scores
            sorted_indices = np.argsort(importance_scores) # Ascending order
            
            if strategy == "attention_high":
                # Mask top scored patches (End of array)
                mask_indices = sorted_indices[-num_masked:]
            else: # attention_low
                # Mask lowest scored patches (Start of array)
                mask_indices = sorted_indices[:num_masked]

    masked_image = image.copy()
    for idx in mask_indices:
        h_idx = idx // w_patches
        w_idx = idx % w_patches
        
        y1 = h_idx * patch_size
        y2 = (h_idx + 1) * patch_size
        x1 = w_idx * patch_size
        x2 = (w_idx + 1) * patch_size
        
        masked_image[y1:y2, x1:x2, :] = 0
        
    return masked_image


def save_mask_visualization(env_img, wrist_img, env_img_masked, wrist_img_masked, step_count, save_dir, run_note=""):
    """Save visualization of masked images."""
    if step_count % 10 != 0: # Save every 10 steps for better granularity in debug
        return
        
    os.makedirs(save_dir, exist_ok=True)
    
    fig, axes = plt.subplots(2, 2, figsize=(10, 10))
    
    axes[0, 0].imshow(env_img)
    axes[0, 0].set_title("Original Head")
    axes[0, 0].axis('off')
    
    axes[0, 1].imshow(env_img_masked)
    axes[0, 1].set_title("Masked Head")
    axes[0, 1].axis('off')
    
    axes[1, 0].imshow(wrist_img)
    axes[1, 0].set_title("Original Wrist")
    axes[1, 0].axis('off')
    
    axes[1, 1].imshow(wrist_img_masked)
    axes[1, 1].set_title("Masked Wrist")
    axes[1, 1].axis('off')
    
    plt.suptitle(f"Step {step_count} - {run_note}")
    plt.tight_layout()
    timestamp = int(time.time() * 1000)
    plt.savefig(f"{save_dir}/step_{step_count}_{timestamp}.png")
    plt.close()


def run_rollout(
    cfg: GenerateConfig,
    env,
    policy,
    task,
    processor,
    model,
    action_head,
    proprio_projector,
    noisy_action_projector,
    use_diffusion: bool,
    num_open_loop_steps: int,
    unnorm_key: str,
    crop_shape: tuple,
    initial_obs=None,
    auto_prune_patch=None,
):
    """Run a single rollout."""
    # Reset environment if initial_obs is not provided
    if initial_obs is not None:
        obs = initial_obs
    else:
        obs = env.reset()

    # Wait for objects to stabilize
    for _ in range(cfg.num_steps_wait):
        obs, reward, done, info = env.step(get_libero_dummy_action(cfg.model_family))

    # Get task instruction
    instruction = task.language

    # Initialize episode data
    success = False
    frames = []
    step_count = 0

    # Get image resize size
    resize_size = get_image_resize_size(cfg)
    crop_fn = lambda x: x  # placeholder

    # Run until success or max steps
    while step_count < TASK_MAX_STEPS[TaskSuite(cfg.task_suite_name)]:
        # Get current observation
        env_img = get_libero_image(obs)
        wrist_img = get_libero_wrist_image(obs)
        
        # Preprocess images (Resize to 224x224)
        env_img_p = resize_image_for_policy(env_img, resize_size)
        wrist_img_p = resize_image_for_policy(wrist_img, resize_size)
        
        # Save originals for visualization
        env_img_vis_orig = env_img_p.copy()
        wrist_img_vis_orig = wrist_img_p.copy()

        # --- Attention-Based Masking Logic ---
        head_scores = None
        wrist_scores = None

        if cfg.mask_strategy in ["attention_high", "attention_low"] and cfg.mask_ratio > 0.0:
            try:
                # 1. Prepare temp inputs for attention extraction (unmasked)
                temp_images = [env_img_p]
                if cfg.num_images_in_input == 2:
                    temp_images.append(wrist_img_p)
                
                # Use copies to avoid modifying originals if prepare modifies them
                processed_images = prepare_images_for_vla([x.copy() for x in temp_images], cfg)
                primary_image = processed_images.pop(0)
                prompt = f"In: What action should the robot take to {instruction.lower()}?\nOut:"
                
                # Tokenize & Process
                inputs = processor(prompt, primary_image).to(DEVICE, dtype=torch.bfloat16)
                if processed_images:
                     all_wrist_inputs = [processor(prompt, img_w).to(DEVICE, dtype=torch.bfloat16) for img_w in processed_images]
                     primary_pixel = inputs["pixel_values"]
                     wrist_pixels = [w["pixel_values"] for w in all_wrist_inputs]
                     inputs["pixel_values"] = torch.cat([primary_pixel] + wrist_pixels, dim=1)

                # 2. Capture Attention
                capturer = AttentionCapturer(model, layer_idx=cfg.mask_layer_idx)
                capturer.attach()
                
                # Hack: Force output_attentions in config to ensure it propagates to LlamaDecoderLayer
                # (Some VLM implementations swallow the output_attentions kwarg)
                old_out_att = None
                config_obj = None
                if hasattr(model, "language_model") and hasattr(model.language_model, "config"):
                    config_obj = model.language_model.config
                elif hasattr(model, "config"):
                    config_obj = model.config
                
                if config_obj is not None:
                    old_out_att = getattr(config_obj, "output_attentions", False)
                    config_obj.output_attentions = True

                try:
                    with torch.no_grad():
                        # Create dummy labels to prevent model from crashing on internal mask processing
                        # -100 is the standard ignore index, so this label tensor is effectively "empty"
                        dummy_labels = torch.full_like(inputs["input_ids"], -100)
                        
                        # Forward pass only
                        model(
                            input_ids=inputs["input_ids"],
                            attention_mask=inputs["attention_mask"],
                            pixel_values=inputs["pixel_values"],
                            labels=dummy_labels,
                            output_attentions=True
                        )
                finally:
                    # Restore config
                    if config_obj is not None and old_out_att is not None:
                        config_obj.output_attentions = old_out_att
                
                # 3. Process Weights
                if capturer.attn_weights is not None:
                    # [Batch, Heads, Seq, Seq]
                    w = capturer.attn_weights
                    w_mean = w.mean(dim=1) # Average over heads -> [B, S, S]
                    
                    # Attention from Last Token (-1) to all tokens
                    last_token_attn = w_mean[0, -1, :] # [S]
                    
                    # Convert to float32 before numpy conversion to handle BFloat16
                    last_token_attn = last_token_attn.float()
                    
                    # Extract Image Attention (Assume 256 tokens per image, starting at index 0)
                    head_scores = last_token_attn[0:256].detach().cpu().numpy()
                    if cfg.num_images_in_input == 2:
                        wrist_scores = last_token_attn[256:512].detach().cpu().numpy()
                    
                    # DEBUG: Print stats occasionally
                    if step_count % 20 == 0:
                        logger.info(f"[DEBUG] Step {step_count} Attention Stats (Layer {cfg.mask_layer_idx}):")
                        logger.info(f"  Head  | Min: {head_scores.min():.5f}, Max: {head_scores.max():.5f}, Mean: {head_scores.mean():.5f}, Std: {head_scores.std():.5f}")
                        if wrist_scores is not None:
                            logger.info(f"  Wrist | Min: {wrist_scores.min():.5f}, Max: {wrist_scores.max():.5f}, Mean: {wrist_scores.mean():.5f}, Std: {wrist_scores.std():.5f}")
                        logger.info(f"  Sample Head Scores (First 5): {head_scores[:5]}")

                
                capturer.detach()
            except Exception as e:
                # Silently fail back to random or no mask if something complex breaks
                if step_count % 20 == 0:
                     logger.error(f"[DEBUG] Attention Capture Failed: {e}")
                     import traceback
                     logger.error(traceback.format_exc())
                pass

        # Apply Masking
        if cfg.mask_view == "head":
            if cfg.mask_strategy == "random":
                env_img_p = apply_patch_mask(env_img_p, cfg.mask_ratio, strategy="random")
            elif cfg.mask_strategy in ["attention_high", "attention_low"] and head_scores is not None:
                env_img_p = apply_patch_mask(env_img_p, cfg.mask_ratio, strategy=cfg.mask_strategy, importance_scores=head_scores)
            else: # Fallback
                env_img_p = apply_patch_mask(env_img_p, cfg.mask_ratio, strategy="random")
                
        elif cfg.mask_view == "wrist":
            if cfg.mask_strategy == "random":
                wrist_img_p = apply_patch_mask(wrist_img_p, cfg.mask_ratio, strategy="random")
            elif cfg.mask_strategy in ["attention_high", "attention_low"] and wrist_scores is not None:
                wrist_img_p = apply_patch_mask(wrist_img_p, cfg.mask_ratio, strategy=cfg.mask_strategy, importance_scores=wrist_scores)
            else: # Fallback
                wrist_img_p = apply_patch_mask(wrist_img_p, cfg.mask_ratio, strategy="random")
        
        # Visualization
        if True: # Always visualize
             vis_folder_name = cfg.run_id_note if cfg.run_id_note else "default_viz"
             vis_dir = os.path.join(cfg.local_log_dir, "visualizations", vis_folder_name)
             save_mask_visualization(env_img_vis_orig, wrist_img_vis_orig, env_img_p, wrist_img_p, step_count, vis_dir, vis_folder_name)
            
        images = [env_img_p]
        if cfg.num_images_in_input == 2:
            images.append(wrist_img_p)

        # Get proprio if needed
        proprio = None
        if cfg.use_proprio:
            # Construct proprioception from observation components
            # shape: (8,) -> (3 pos + 3 axis-angle + 2 gripper)
            proprio = np.concatenate(
                (obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"])
            )

        # Get action from policy
        # Construct obs dictionary for get_action
        obs_dict = {
            "full_image": images[0],
        }
        if len(images) > 1:
            obs_dict["wrist_image"] = images[1]
        
        if cfg.use_proprio:
             obs_dict["state"] = proprio

        with torch.no_grad():
            actions = get_action(
                cfg=cfg,
                model=model,
                obs=obs_dict,
                task_label=instruction,
                processor=processor,
                action_head=action_head,
                proprio_projector=proprio_projector,
                noisy_action_projector=noisy_action_projector,
                use_film=cfg.use_film,
            )
        
        # Log pruning stats if available
        if auto_prune_patch is not None and hasattr(auto_prune_patch, "latest_stats"):
            stats = auto_prune_patch.latest_stats
            if stats["original"] > 0:
                ratio = stats["final"] / stats["original"]
                flops_reduction = auto_prune_patch.get_flops_reduction()
                
                # Only print occasionally to avoid spam
                if step_count % 20 == 0:
                    logger.info(f"Step {step_count}: Context {stats['original']} -> {stats['final']} tokens. Approx FLOPs Reduction: {flops_reduction:.2%}")

        # Execute action for num_open_loop_steps
        n_exec = min(len(actions), num_open_loop_steps)
        for i in range(n_exec):
            action = actions[i]

            # Normalize and invert gripper action
            action = normalize_gripper_action(action)
            action = invert_gripper_action(action)

            # Step environment
            obs, reward, done, info = env.step(action)
            step_count += 1

            # Record frame
            frame = get_libero_image(obs)
            frames.append(frame)

            # Check success
            if done:
                success = True
                break

            if step_count >= TASK_MAX_STEPS[TaskSuite(cfg.task_suite_name)]:
                break
        
        if success:
            break

    return success, frames, step_count


@draccus.wrap()
def eval_libero(cfg: GenerateConfig) -> float:
    """Evaluate policy on LIBERO benchmark."""
    # Validate configuration
    validate_config(cfg)

    # Set random seeds
    set_seed_everywhere(cfg.seed)

    # Setup logging
    if cfg.use_wandb:
        setup_logging(cfg)

    # Initialize model
    model, action_head, proprio_projector, noisy_action_projector, processor, auto_prune_patch = initialize_model(cfg)

    # Check unnorm_key
    check_unnorm_key(cfg, model)

    # Get task suite
    BenchmarkClass = benchmark.get_benchmark(cfg.task_suite_name)
    bmk = BenchmarkClass()
    tasks = range(bmk.get_num_tasks())

    # Get crop shape
    if cfg.center_crop:
        crop_shape = (256, 256, 3)
    else:
        crop_shape = (256, 256, 3)

    # Evaluate each task
    results = []
    success_counts = {task_id: 0 for task_id in range(len(tasks))}

    # Initialize log file
    os.makedirs(cfg.local_log_dir, exist_ok=True)
    date_time = DATE_TIME
    log_file = f"{cfg.local_log_dir}/EVAL-{cfg.task_suite_name}-{cfg.model_family}-{'pruned' if cfg.use_auto_prune else 'baseline'}-{date_time}.txt"
    
    print(f"Logging results to {log_file}")
    with open(log_file, "w") as f:
        f.write(f"Evaluation Results ({'AutoPrune' if cfg.use_auto_prune else 'Baseline'}):\n")
        f.write(f"{'='*80}\n")
        f.write(f"Config:\n")
        f.write(f"  - Task Suite: {cfg.task_suite_name}\n")
        f.write(f"  - Model: {cfg.pretrained_checkpoint}\n")
        f.write(f"  - Use AutoPrune: {cfg.use_auto_prune}\n")
        if cfg.use_auto_prune:
            f.write(f"  - Target Token Num: {cfg.target_token_num}\n")
            f.write(f"  - Visual Tokens: {cfg.visual_tokens}\n")
            f.write(f"  - x0: {cfg.x0}\n")
            f.write(f"  - k0: {cfg.k0}\n")
            f.write(f"  - gamma: {cfg.gamma}\n")
        f.write(f"\nTask Results:\n")

    # Determine tasks to evaluate
    if cfg.task_id is not None:
        tasks_to_eval = [cfg.task_id]
    else:
        tasks_to_eval = range(len(tasks))

    for task_id in tqdm.tqdm(tasks_to_eval, desc="Evaluating tasks"):
        task = bmk.get_task(tasks[task_id])
        env, task_description = get_libero_env(task, cfg.model_family, resolution=cfg.env_img_res)

        # Load initial states if provided
        initial_states = load_initial_states(cfg, bmk, task_id)

        num_successes = 0
        for trial in tqdm.tqdm(range(cfg.num_trials_per_task), desc=f"Task {task_id}", leave=False):
            # Reset environment
            env.reset()

            # Set initial state if provided
            if initial_states is not None:
                initial_state = initial_states[trial % len(initial_states)]
                obs = env.set_init_state(initial_state)
            else:
                obs = env.get_observation()

            # Run rollout
            success, frames, step_count = run_rollout(
                cfg=cfg,
                env=env,
                policy=model,
                task=task,
                processor=processor,
                model=model,
                action_head=action_head,
                proprio_projector=proprio_projector,
                noisy_action_projector=noisy_action_projector,
                use_diffusion=cfg.use_diffusion,
                num_open_loop_steps=cfg.num_open_loop_steps,
                unnorm_key=cfg.unnorm_key,
                crop_shape=crop_shape,
                initial_obs=obs,
                auto_prune_patch=auto_prune_patch,
            )

            if success:
                num_successes += 1

            # Log episode result
            logger.info(f"Task {task_id} Episode {trial}: {'Success' if success else 'Failure'}")

            # Save rollout video
            save_rollout_video(
                frames,
                trial,
                success,
                task_description
            )

        success_counts[task_id] = num_successes
        task_success_rate = num_successes / cfg.num_trials_per_task
        results.append(task_success_rate)
        
        # Log task result immediately
        with open(log_file, "a") as f:
             f.write(f"  Task {task_id} ({task.name}): {task_success_rate * 100:.1f}% ({num_successes}/{cfg.num_trials_per_task})\n")

        # Clean up
        env.close()

    # Compute overall success rate
    overall_success_rate = sum(results) / len(results) * 100

    # Log results
    logger.info(f"\n{'='*80}")
    logger.info(f"Evaluation Results ({'AutoPrune' if cfg.use_auto_prune else 'Baseline'}):")
    logger.info(f"{'='*80}")
    for task_id, success_rate in enumerate(results):
        logger.info(f"Task {task_id}: {success_rate * 100:.1f}% ({success_counts[task_id]}/{cfg.num_trials_per_task})")
    logger.info(f"\nOverall Success Rate: {overall_success_rate:.1f}%")
    logger.info(f"{'='*80}\n")

    # Save final results to file
    with open(log_file, "a") as f:
        f.write(f"\nOverall Success Rate: {overall_success_rate:.1f}%\n")

    logger.info(f"Results saved to: {log_file}")

    # Log to wandb if enabled
    if cfg.use_wandb:
        import wandb

        wandb.log(
            {
                "overall_success_rate": overall_success_rate,
                "task_success_rates": results,
            }
        )

    return overall_success_rate


if __name__ == "__main__":
    # Run evaluation - draccus will automatically parse command line arguments
    eval_libero()
