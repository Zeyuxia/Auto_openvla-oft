"""
analyze_kl_stats.py

读取 analyze_entropy_nmi.py 生成的 JSON 日志文件，计算各项指标（MI, Entropy, KL, Metric）的统计信息。
支持计算每个 Step 的均值 (Mean)、标准差 (Std)、最小值 (Min)、最大值 (Max)。
并将结果导出为 CSV 文件。

使用方法:
    python experiments/robot/libero/analyze_kl_stats.py --input_dir kl_analysis_results --output_dir kl_stats_output
    python experiments/robot/libero/analyze_kl_stats.py --input_file kl_analysis_results/kl_log_libero_10_task0.json
"""

import argparse
import json
import os
import glob
import numpy as np
import pandas as pd
from collections import defaultdict
import matplotlib.pyplot as plt

def analyze_json_file(file_path):
    print(f"Processing: {file_path}")
    try:
        with open(file_path, 'r') as f:
            data = json.load(f)
    except Exception as e:
        print(f"Error reading {file_path}: {e}")
        return None, None

    task_name = data.get("task", "unknown_task")
    episodes = data.get("episodes", [])
    
    if not episodes:
        print(f"No episodes found in {file_path}")
        return None, task_name

    # 数据结构: step -> metric_name -> list of values
    # 例如: step_data[8]['view1_mi'] = [0.002, 0.003, ...]
    step_data = defaultdict(lambda: defaultdict(list))
    
    # 定义我们要关注的指标
    metrics_of_interest = [
        'view1_mi', 'view2_mi',
        'view1_ent', 'view2_ent',
        'view1_kl', 'view2_kl',
        'view1_metric', 'view2_metric'
    ]

    for ep_idx, episode in enumerate(episodes):
        for log_entry in episode:
            step = log_entry['step']
            
            for metric in metrics_of_interest:
                if metric in log_entry:
                    val = log_entry[metric]
                    # 确保是数值类型
                    if isinstance(val, (int, float)):
                        step_data[step][metric].append(val)

    # 计算统计量
    stats_list = []
    sorted_steps = sorted(step_data.keys())

    for step in sorted_steps:
        metrics = step_data[step]
        row = {'step': step}
        
        # 记录样本数 (以 view1_mi 为准，通常所有指标样本数相同)
        n_samples = len(metrics.get('view1_mi', []))
        row['sample_count'] = n_samples
        
        if n_samples == 0:
            continue

        for metric in metrics_of_interest:
            values = np.array(metrics[metric])
            
            row[f'{metric}_mean'] = np.mean(values)
            # row[f'{metric}_std'] = np.std(values) 
            # row[f'{metric}_min'] = np.min(values)
            # row[f'{metric}_max'] = np.max(values)
            
        stats_list.append(row)

    df = pd.DataFrame(stats_list)

    # 计算 View 1 + View 2 的 Metric 总和
    if not df.empty and 'view1_metric_mean' in df.columns and 'view2_metric_mean' in df.columns:
        df['total_metric_mean'] = df['view1_metric_mean'] + df['view2_metric_mean']
        
        # 计算所有 Step 的平均值
        overall_avg = df['total_metric_mean'].mean()
        print(f"\n[Task: {task_name}]")
        print("-" * 50)
        print(f"Average Total Metric (View1 + View2) across all steps: {overall_avg:.6f}")
        print("-" * 50)

    return df, task_name

def plot_stats(df, output_path, task_name):
    """绘制带误差带的折线图"""
    if df.empty:
        return

    # 设置风格
    plt.style.use('seaborn-v0_8-whitegrid')
    
    fig, axes = plt.subplots(4, 1, figsize=(10, 20), sharex=True)
    
    steps = df['step']
    
    # 1. MI Plot
    ax1 = axes[0]
    # View 1 (Head)
    ax1.plot(steps, df['view1_mi_mean'], label='Head View (Mean MI)', color='blue', marker='o')
    # View 2 (Wrist)
    ax1.plot(steps, df['view2_mi_mean'], label='Wrist View (Mean MI)', color='red', marker='s')

    ax1.set_title(f'Mutual Information (MI) - {task_name}')
    ax1.set_ylabel('MI (bits)')
    ax1.legend()

    # 2. Entropy Plot (New)
    ax2 = axes[1]
    ax2.plot(steps, df['view1_ent_mean'], label='Head View Entropy', color='purple', marker='o')
    
    ax2.plot(steps, df['view2_ent_mean'], label='Wrist View Entropy', color='brown', marker='s')

    ax2.set_title('Attention Entropy')
    ax2.set_ylabel('Entropy (nats)')
    ax2.legend()

    # 3. KL Plot
    ax3 = axes[2]
    ax3.plot(steps, df['view1_kl_mean'], label='Head View KL', color='cyan', marker='o')
    
    ax3.plot(steps, df['view2_kl_mean'], label='Wrist View KL', color='magenta', marker='s')

    ax3.set_title('KL Divergence (Spikiness)')
    ax3.set_ylabel('KL Divergence')
    ax3.legend()

    # 4. Metric Plot (MI/KL)
    ax4 = axes[3]
    ax4.plot(steps, df['view1_metric_mean'], label='Head Metric (MI/KL)', color='green', marker='o')
    
    ax4.plot(steps, df['view2_metric_mean'], label='Wrist Metric (MI/KL)', color='orange', marker='s')

    ax4.set_title('Normalized Metric (MI / KL)')
    ax4.set_ylabel('Score')
    ax4.set_xlabel('Steps')
    ax4.legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Plot saved to {output_path}")

def main():
    parser = argparse.ArgumentParser(description="Analyze KL/MI stats from JSON logs.")
    parser.add_argument("--input_file", type=str, default=None, help="Path to a specific JSON file.")
    parser.add_argument("--input_dir", type=str, default="kl_analysis_results", help="Directory containing JSON files.")
    parser.add_argument("--output_dir", type=str, default="kl_stats_output", help="Directory to save CSV/PNG results.")
    args = parser.parse_args()

    # 确定输入文件列表
    files_to_process = []
    if args.input_file and os.path.exists(args.input_file):
        files_to_process.append(args.input_file)
    elif args.input_dir and os.path.exists(args.input_dir):
        # 查找所有 json 文件
        files_to_process = glob.glob(os.path.join(args.input_dir, "*.json"))
        # 过滤掉非日志文件（如果有的话）
        files_to_process = [f for f in files_to_process if "kl_log" in os.path.basename(f)]
    
    if not files_to_process:
        print("No input files found.")
        return

    os.makedirs(args.output_dir, exist_ok=True)

    for file_path in files_to_process:
        df, task_name = analyze_json_file(file_path)
        
        if df is not None and not df.empty:
            # 构建输出文件名
            base_name = os.path.splitext(os.path.basename(file_path))[0]
            csv_name = f"{base_name}_stats.csv"
            plot_name = f"{base_name}_stats.png"
            
            csv_path = os.path.join(args.output_dir, csv_name)
            plot_path = os.path.join(args.output_dir, plot_name)
            
            # 保存 CSV
            df.to_csv(csv_path, index=False, float_format='%.6f')
            print(f"Stats saved to {csv_path}")
            
            # 绘制统计图
            plot_stats(df, plot_path, task_name)

if __name__ == "__main__":
    main()
