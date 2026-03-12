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
from torch.profiler import profile, record_function, ProfilerActivity, tensorboard_trace_handler, schedule

import tqdm
from libero.libero import benchmark

# Append current directory so that interpreter can find autoprune_patch_improved
sys.path.append(os.getcwd())
from autoprune_patch_improved_1 import AutoPrunePatchImproved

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
)
from experiments.robot.robot_utils import (
    DATE_TIME,
    get_action,
    get_image_resize_size,
    get_model,
    invert_gripper_action,
    normalize_gripper_action,
    set_seed_everywhere,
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
# Global Latency Tracker
GLOBAL_INFERENCE_TIME = 0.0
GLOBAL_INFERENCE_COUNT = 0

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
    # AutoPrune parameters (NEW)
    #################################################################################################################
    use_auto_prune: bool = False                     # Whether to enable AutoPrune token pruning
    target_token_num: int = 64                       # Target number of tokens to keep after pruning
    use_profiler: bool = False                       # Whether to enable PyTorch Profiler for performance analysis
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

    # Resolve llm_dim
    if hasattr(model, "llm_dim"):
        llm_dim = model.llm_dim
    elif hasattr(model, "config") and hasattr(model.config, "text_config"):
        llm_dim = model.config.text_config.hidden_size
    else:
        llm_dim = 4096  

    # Load proprio projector if needed
    proprio_projector = None
    if cfg.use_proprio:
        proprio_projector = get_proprio_projector(
            cfg,
            llm_dim,
            proprio_dim=8,  # 8-dimensional proprio for LIBERO
        )

    # Load action head if needed
    action_head = None
    if cfg.use_l1_regression or cfg.use_diffusion:
        action_head = get_action_head(cfg, llm_dim)

    # Load noisy action projector if using diffusion
    noisy_action_projector = None
    if cfg.use_diffusion:
        noisy_action_projector = get_noisy_action_projector(cfg, llm_dim)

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
    else:
        # [MODIFIED] AutoPrune disabled completely for true Baseline measurement.
        # We do NOT apply the patch at all, so the model runs with its original forward pass.
        logger.info("AutoPrune disabled. Running original model without any patches.")
        auto_prune_patch = None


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
    global GLOBAL_INFERENCE_TIME, GLOBAL_INFERENCE_COUNT
    t0_episode = time.time()

    # Reset AutoPrune Cache (Effective Rank) at start of episode
    if auto_prune_patch is not None:
        auto_prune_patch.reset_cache()
        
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

    # Initialize profiler if enabled
    prof = None
    if cfg.use_profiler:
        trace_path = os.path.join(cfg.local_log_dir, "profiler_trace")
        os.makedirs(trace_path, exist_ok=True)
        
        # Custom simplified table printer
        def trace_handler(p):
            # Sort events by total self CPU time
            events = p.key_averages().table(sort_by="self_cpu_time_total", row_limit=20)
            
            output_file_txt = os.path.join(trace_path, "profiler_summary.txt")
            
            # Construct a clean, human-readable summary string
            summary = []
            summary.append("\n" + "="*60)
            summary.append("  HIGH-LEVEL LATENCY BREAKDOWN (AVG per Call)")
            summary.append("="*60)
            summary.append(f"{'Scope Name':<20} | {'Count':<6} | {'CPU Avg (ms)':<12} | {'CUDA Avg (ms)':<12}")
            summary.append("-" * 60)
            
            # Extract our custom scopes manually
            # key_averages() returns a text table, we need the object list
            event_list = p.key_averages()
            target_scopes = [
                "model_inference", "env_step",
                "vla_image_prep", "vla_tokenization", "vla_proprio", "vla_predict_action",
                "vla_nmi_calc", "vla_svd_rank", "vla_cpu_sync_alloc", "vla_cpu_alloc_sched"
            ]
            
            # Aggregate manually by name to handle shape splitting
            agg_stats = {}
            for e in event_list:
                if e.key in target_scopes:
                    if e.key not in agg_stats:
                        agg_stats[e.key] = {"count": 0, "cpu_time": 0.0, "cuda_time": 0.0}
                    
                    stats = agg_stats[e.key]
                    stats["count"] += e.count
                    stats["cpu_time"] += e.cpu_time_total
                    
                    # Cuda time handling
                    cuda_t = 0.0
                    if hasattr(e, "cuda_time_total"):
                        cuda_t = e.cuda_time_total
                    elif hasattr(e, "cuda_time"):
                        cuda_t = e.cuda_time
                    stats["cuda_time"] += cuda_t

            for key, stats in agg_stats.items():
                count = stats["count"]
                if count > 0:
                    cpu_avg = stats["cpu_time"] / count / 1000.0
                    cuda_avg = stats["cuda_time"] / count / 1000.0
                    # Handle display
                    summary.append(f"{key:<20} | {count:<6} | {cpu_avg:<12.2f} | {cuda_avg:<12.2f}")
            
            summary.append("="*60 + "\n")
            
            summary_str = "\n".join(summary)
            
            # Print to stdout
            print(summary_str)
            
            # Save to file along with the full messy table
            with open(output_file_txt, "w") as f:
                f.write(summary_str)
                f.write("\n\n" + "="*80 + "\nDETAILED PYTORCH OPS (Top 20 CPU)\n" + "="*80 + "\n")
                f.write(events) # This is the string table from torch
            
            logger.info(f"Profiler finished! Summary saved to: {output_file_txt}")
            tensorboard_trace_handler(trace_path)(p)

        logger.info(f"Starting PyTorch Profiler (wait=1, warmup=1, active=5). Trace will be saved to {trace_path}")
        
        prof = profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
            schedule=schedule(wait=1, warmup=1, active=5, repeat=1),
            on_trace_ready=trace_handler,
            record_shapes=True,
            with_stack=True,
            profile_memory=True
        )
        prof.start()

    # Run until success or max steps
    while step_count < TASK_MAX_STEPS[TaskSuite(cfg.task_suite_name)]:
        # Step profiler
        if prof is not None:
            prof.step()
            # Stop early if profiling is done (wait+warmup+active = 1+1+5 = 7 steps)
            if step_count > 10:
                prof.stop()
                prof = None
                logger.info("Profiler stopped. Exiting rollout early for analysis.")
                return False, frames, step_count

        # Get current observation
        env_img = get_libero_image(obs)
        wrist_img = get_libero_wrist_image(obs)
        images = [env_img, wrist_img] if cfg.num_images_in_input == 2 else [env_img]

        # Preprocess images
        images = [resize_image_for_policy(img, resize_size) for img in images]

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

        t_start = time.perf_counter()
        with torch.no_grad(), record_function("model_inference"):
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
        t_end = time.perf_counter()
        # Accumulate global latency stats
        # Only count if step > 0 to avoid warmup overhead
        if step_count > 0:
            GLOBAL_INFERENCE_TIME += (t_end - t_start)
            GLOBAL_INFERENCE_COUNT += 1
        
        # Log pruning stats if available
        if auto_prune_patch is not None and hasattr(auto_prune_patch, "latest_stats"):
            stats = auto_prune_patch.latest_stats
            # Check for keys (format may vary between versions)
            if stats is not None:
                if "original" in stats:
                     # Old format
                     original = stats["original"]
                     final = stats["final"]
                elif "alloc_h" in stats:
                     # New format (from strategy)
                     # We can reconstruct roughly or just log allocations
                     alloc_h = stats.get('alloc_h', 0)
                     alloc_w = stats.get('alloc_w', 0)
                     # Total budget
                     original = cfg.visual_tokens # 576 normally
                     final = alloc_h + alloc_w
                else:
                    original = 0
                    final = 0

                if original > 0:
                    flops_reduction = auto_prune_patch.get_flops_reduction() if hasattr(auto_prune_patch, "get_flops_reduction") else 0.0
                    
                    # Only print occasionally to avoid spam
                    if step_count % 20 == 0:
                        s_val = stats.get('S', 0.0)
                        l_val = stats.get('L', 0.0)
                        logger.info(f"Step {step_count}: TotalTokens {final} (Text:{final-(stats.get('alloc_h', 0)+stats.get('alloc_w', 0))} Vis:{stats.get('alloc_h', 0)}+{stats.get('alloc_w', 0)}) [S={s_val:.2f}, L={l_val:.2f}]")


        # Execute action for num_open_loop_steps
        n_exec = min(len(actions), num_open_loop_steps)
        for i in range(n_exec):
            action = actions[i]

            # Normalize and invert gripper action
            action = normalize_gripper_action(action)
            action = invert_gripper_action(action)

            # Step environment
            with record_function("env_step"):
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

    t1_episode = time.time()
    dt_episode = t1_episode - t0_episode
    print(f"\n[Episode Stats] Task: {task.language} | Success: {success} | Time: {dt_episode:.2f}s | Steps: {step_count}")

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
    if GLOBAL_INFERENCE_COUNT > 0:
        avg_lat = (GLOBAL_INFERENCE_TIME / GLOBAL_INFERENCE_COUNT) * 1000
        logger.info(f"Average Inference Latency: {avg_lat:.2f} ms/step (Count: {GLOBAL_INFERENCE_COUNT})")
        with open(log_file, "a") as f:
            f.write(f"Average Inference Latency: {avg_lat:.2f} ms/step\n")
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
