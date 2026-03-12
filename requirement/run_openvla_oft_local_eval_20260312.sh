#!/usr/bin/env bash
set -euo pipefail

# ============================================================
# OpenVLA-OFT Local Runner (Baseline / Pruned / Profiler)
# Date: 2026-03-12
# ============================================================

MODE="${1:-pruned}"           # baseline | pruned | profiler
TASK_ID="${2:-0}"
TRIALS="${3:-1}"
SUITE="${4:-libero_spatial}"

REPO_DIR="${REPO_DIR:-/home/ma-user/try/openvla-oft-local}"
WORK_DIR="${WORK_DIR:-/home/ma-user/work}"
CHECKPOINT="${CHECKPOINT:-moojink/openvla-7b-oft-finetuned-libero-spatial}"

mkdir -p "$WORK_DIR"/{hf,tmp,wandb,rollouts,logs,profiler}

export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HOME="${HF_HOME:-$WORK_DIR/hf}"
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-$HF_HOME/hub}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME/transformers}"
export TMPDIR="${TMPDIR:-$WORK_DIR/tmp}"
export WANDB_DIR="${WANDB_DIR:-$WORK_DIR/wandb}"

export MUJOCO_GL="${MUJOCO_GL:-osmesa}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-osmesa}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"

export PYTHONPATH="$REPO_DIR:$REPO_DIR/LIBERO:${PYTHONPATH:-}"

# Try to keep runtime libs resolvable in common env layouts
if [[ -d /home/ma-user/anaconda3/envs/openvla-oft/lib ]]; then
  export LD_LIBRARY_PATH="/home/ma-user/anaconda3/envs/openvla-oft/lib:${LD_LIBRARY_PATH:-}"
fi

# Pick python executable
if [[ -n "${PYTHON_BIN:-}" ]]; then
  PY="$PYTHON_BIN"
elif [[ -x /home/ma-user/anaconda3/envs/openvla-oft/bin/python ]]; then
  PY=/home/ma-user/anaconda3/envs/openvla-oft/bin/python
elif [[ -x /home/ma-user/try/.conda/envs/nora_libero/bin/python ]]; then
  PY=/home/ma-user/try/.conda/envs/nora_libero/bin/python
else
  PY=python
fi

echo "[INFO] MODE=$MODE TASK_ID=$TASK_ID TRIALS=$TRIALS SUITE=$SUITE"
echo "[INFO] PY=$PY"
echo "[INFO] REPO_DIR=$REPO_DIR"
echo "[INFO] WORK_DIR=$WORK_DIR"
echo "[INFO] CHECKPOINT=$CHECKPOINT"

cd "$REPO_DIR"

# Fast syntax guard
"$PY" -m py_compile experiments/robot/libero/run_libero_eval_pruned.py
"$PY" -m py_compile experiments/robot/libero/run_libero_eval.py

if [[ "$MODE" == "baseline" ]]; then
  "$PY" experiments/robot/libero/run_libero_eval.py \
    --pretrained_checkpoint "$CHECKPOINT" \
    --task_suite_name "$SUITE" \
    --use_auto_prune False \
    --num_trials_per_task "$TRIALS" \
    --task_id "$TASK_ID" \
    --local_log_dir "$WORK_DIR/logs"
elif [[ "$MODE" == "pruned" ]]; then
  "$PY" experiments/robot/libero/run_libero_eval_pruned.py \
    --pretrained_checkpoint "$CHECKPOINT" \
    --task_suite_name "$SUITE" \
    --use_auto_prune True \
    --target_token_num 130 \
    --visual_tokens 512 \
    --text_sample_ratio 0.1 \
    --gamma 0.5 \
    --num_trials_per_task "$TRIALS" \
    --task_id "$TASK_ID" \
    --local_log_dir "$WORK_DIR/logs"
elif [[ "$MODE" == "profiler" ]]; then
  "$PY" experiments/robot/libero/run_libero_eval_pruned.py \
    --pretrained_checkpoint "$CHECKPOINT" \
    --task_suite_name "$SUITE" \
    --use_auto_prune True \
    --use_profiler True \
    --target_token_num 130 \
    --visual_tokens 512 \
    --num_trials_per_task "$TRIALS" \
    --task_id "$TASK_ID" \
    --local_log_dir "$WORK_DIR/logs"
else
  echo "[ERROR] Unknown MODE: $MODE"
  echo "Usage: $0 [baseline|pruned|profiler] [task_id] [trials] [suite]"
  exit 1
fi

echo "[INFO] Done. Check logs under: $WORK_DIR/logs"
