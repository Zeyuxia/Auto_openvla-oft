#!/bin/bash

# Add LIBERO to PYTHONPATH
export PYTHONPATH=$PYTHONPATH:$(pwd)/LIBERO

# Log directory
LOG_DIR="./experiments/logs/full_eval_sequential"
mkdir -p $LOG_DIR

echo "Starting Sequential Evaluation for LIBERO-Spatial (Tasks 0-9)"
echo "Logs will be saved to: $LOG_DIR"

# Loop through all tasks in LIBERO-Spatial (0-9)
for task_id in {0..9}; do
    echo "================================================================================"
    echo "Starting Task $task_id at $(date)"
    echo "================================================================================"
    
    /home/ma-user/anaconda3/envs/openvla-oft/bin/python experiments/robot/libero/run_libero_eval_pruned.py \
      --pretrained_checkpoint moojink/openvla-7b-oft-finetuned-libero-spatial \
      --task_suite_name libero_spatial \
      --use_auto_prune True \
      --target_token_num 130 \
      --visual_tokens 512 \
      --text_sample_ratio 0.1 \
      --gamma 0.5 \
      --num_trials_per_task 50 \
      --task_id $task_id \
      --local_log_dir $LOG_DIR
      
    echo "Finished Task $task_id at $(date)"
    echo ""
done

echo "All tasks completed."
