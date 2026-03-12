#!/bin/bash

# Define tasks to run (0 to 9 for LIBERO-Spatial)
TASKS=(0 1 2 3 4 5 6 7 8 9)

# Define GPUs to use
GPUS=(0 1)

# Add LIBERO to PYTHONPATH
export PYTHONPATH=$PYTHONPATH:$(pwd)/LIBERO

# Calculate tasks per GPU
TASKS_PER_GPU=$(( (${#TASKS[@]} + ${#GPUS[@]} - 1) / ${#GPUS[@]} ))

# Loop over GPUs
for i in "${!GPUS[@]}"; do
    GPU_ID=${GPUS[$i]}
    
    # Calculate start and end index for tasks for this GPU
    START_IDX=$(( i * TASKS_PER_GPU ))
    END_IDX=$(( (i + 1) * TASKS_PER_GPU ))
    
    # Loop over tasks assigned to this GPU
    (
        for (( j=START_IDX; j<END_IDX; j++ )); do
            if [ $j -ge ${#TASKS[@]} ]; then
                break
            fi
            
            TASK_ID=${TASKS[$j]}
            echo "Launching Task $TASK_ID on GPU $GPU_ID"
            
            # Use the specific python executable for the environment
            CUDA_VISIBLE_DEVICES=$GPU_ID /home/ma-user/anaconda3/envs/openvla-oft/bin/python experiments/robot/libero/run_libero_eval_pruned.py \
              --pretrained_checkpoint moojink/openvla-7b-oft-finetuned-libero-spatial \
              --task_suite_name libero_spatial \
              --use_auto_prune True \
              --target_token_num 64 \
              --visual_tokens 512 \
              --gamma 0.5 \
              --num_trials_per_task 50 \
              --task_id $TASK_ID \
              --local_log_dir "./experiments/logs/parallel_eval"
              
            # Optional: Add a small delay to avoid race conditions during model loading/downloading
            sleep 10
        done
    ) &
done

echo "All evaluation jobs launched in background."
wait
echo "All evaluations completed."
