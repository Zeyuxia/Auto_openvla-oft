# AutoPrune与OpenVLA-OFT集成指南

## 概述

本指南介绍如何在OpenVLA-OFT中集成AutoPrune的动态token剪枝机制，以在推理时减少计算量并提升效率。

## 架构说明

### 核心组件

1. **AutoPrune核心库** (`prismatic/vla/pruning/auto_prune.py`)
   - `mutual_information()`: 计算视觉与文本token间的互信息
   - `calculate_dynamic_k()`: 根据互信息动态调整logistic曲线斜率
   - `generate_keep_percent_abs()`: 生成各层token保留比例
   - `AutoPruner`: 管理剪枝状态的主要类

2. **改进版AutoPrunePatch** (`autoprune_patch_improved.py`)
  - 支持批量>1，去除硬编码安全区
  - 使用互信息动态调度，参数可配置（text_sample_ratio、safe_ratio）

3. **增强的评估脚本** (`experiments/robot/libero/run_libero_eval_pruned.py`)
   - 集成AutoPrune参数配置
   - 支持剪枝效果评估

## 使用方法

### 基本使用

```bash
# 启用AutoPrune剪枝进行评估（存在即启用）
python experiments/robot/libero/run_libero_eval_pruned.py \
  --pretrained_checkpoint moojink/openvla-7b-oft-finetuned-libero-spatial \
  --task_suite_name libero_spatial \
  --use_auto_prune \
  --target_token_num 64 \
  --visual_tokens 512 \
  --x0 14.9 \
  --k0 0.4 \
  --gamma 0.2 \
  --num_trials_per_task 50
```

### 参数说明

#### AutoPrune剪枝参数（改进版Patch）

- `--use_auto_prune`: 是否启用AutoPrune剪枝（默认: False，存在即启用）
- `--target_token_num`: 剪枝后保留的token数量（默认: 64）
  - 建议值: 32, 64, 128, 256
  - 越小剪枝越激进，可能影响性能
- `--visual_tokens`: 原始视觉token数量（默认: 512）
  - 计算公式: 256 * num_images_in_input
  - 例如: num_images_in_input=2时，visual_tokens=512
- `--x0`: Logistic曲线的水平偏移参数（默认: 14.9）
  - 增大x0: 延迟强剪枝到较后层，保留更多早期token
  - 减小x0: 在较早层开始剪枝
- `--k0`: Logistic曲线的基线斜率参数（默认: 0.4）
  - 增大k0: 曲线更陡峭，剪枝更激进
  - 减小k0: 曲线更平缓，剪枝更保守
- `--gamma`: 对互信息灵敏度的参数（默认: 0.2）
  - 增大gamma: 对样本复杂度更敏感
  - 减小gamma: 更不敏感，接近固定剪枝
- `--pruning_start_layer`: 开始应用剪枝的层索引（默认: 2）
  - 建议值: 1-5
  - 前几层通常保留完整以保证信息传递
- `--text_sample_ratio`: 互信息估计时采样的文本token比例（默认: 0.25）
- `--safe_ratio`: 额外保留的安全窗口比例，避免过度剪枝（默认: 0.2）

#### 标准评估参数

- `--pretrained_checkpoint`: 预训练模型路径
- `--task_suite_name`: 任务套件名称
  - `libero_spatial`: 10个空间推理任务
  - `libero_object`: 10个物体操作任务
  - `libero_goal`: 10个目标导向任务
  - `libero_10`: 10个长视野任务
  - `libero_90`: 90个混合任务
- `--num_trials_per_task`: 每个任务的评估次数（默认: 50）

## 实验指南

### 1. 基线测试（无剪枝）

首先运行无剪枝的基线测试：

```bash
# 基线测试（不加 --use_auto_prune 即为基线）
python experiments/robot/libero/run_libero_eval_pruned.py \
  --pretrained_checkpoint moojink/openvla-7b-oft-finetuned-libero-spatial \
  --task_suite_name libero_spatial \
  --num_trials_per_task 50
```

### 2. 不同剪枝强度测试

测试不同的`target_token_num`值：

```bash
# 保守剪枝（保留256个token）
python experiments/robot/libero/run_libero_eval_pruned.py \
  --pretrained_checkpoint moojink/openvla-7b-oft-finetuned-libero-spatial \
  --task_suite_name libero_spatial \
  --use_auto_prune \
  --target_token_num 256 \
  --visual_tokens 512

# 中等剪枝（保留128个token）
python experiments/robot/libero/run_libero_eval_pruned.py \
  --pretrained_checkpoint moojink/openvla-7b-oft-finetuned-libero-spatial \
  --task_suite_name libero_spatial \
  --use_auto_prune \
  --target_token_num 128 \
  --visual_tokens 512

# 激进剪枝（保留64个token）
python experiments/robot/libero/run_libero_eval_pruned.py \
  --pretrained_checkpoint moojink/openvla-7b-oft-finetuned-libero-spatial \
  --task_suite_name libero_spatial \
  --use_auto_prune \
  --target_token_num 64 \
  --visual_tokens 512

# 极激进剪枝（保留32个token）
python experiments/robot/libero/run_libero_eval_pruned.py \
  --pretrained_checkpoint moojink/openvla-7b-oft-finetuned-libero-spatial \
  --task_suite_name libero_spatial \
  --use_auto_prune \
  --target_token_num 32 \
  --visual_tokens 512
```

### 3. 参数敏感性分析

测试不同参数组合的影响：

```bash
# 测试不同x0值
python experiments/robot/libero/run_libero_eval_pruned.py \
  --pretrained_checkpoint moojink/openvla-7b-oft-finetuned-libero-spatial \
  --task_suite_name libero_spatial \
  --use_auto_prune \
  --target_token_num 64 \
  --visual_tokens 512 \
  --x0 10.0  # 更早开始剪枝

python experiments/robot/libero/run_libero_eval_pruned.py \
  --pretrained_checkpoint moojink/openvla-7b-oft-finetuned-libero-spatial \
  --task_suite_name libero_spatial \
  --use_auto_prune \
  --target_token_num 64 \
  --visual_tokens 512 \
  --x0 20.0  # 更晚开始剪枝

# 测试不同gamma值
python experiments/robot/libero/run_libero_eval_pruned.py \
  --pretrained_checkpoint moojink/openvla-7b-oft-finetuned-libero-spatial \
  --task_suite_name libero_spatial \
  --use_auto_prune \
  --target_token_num 64 \
  --visual_tokens 512 \
  --gamma 0.1  # 更不敏感

python experiments/robot/libero/run_libero_eval_pruned.py \
  --pretrained_checkpoint moojink/openvla-7b-oft-finetuned-libero-spatial \
  --task_suite_name libero_spatial \
  --use_auto_prune \
  --target_token_num 196 \
  --visual_tokens 512 \
  --gamma 0.5  # 更敏感
```

## 评估指标

### 主要指标

1. **成功率 (Success Rate)**: 任务完成百分比
2. **FLOPs减少**: 相比基线的计算量减少
3. **推理速度**: 每秒处理步数
4. **Token保留统计**: 各层实际保留的token数量

### 预期结果

根据AutoPrune论文，在LLaVA-1.5-7B上的典型结果：
- 保留64个token时: ~90%原始性能，~75% FLOPs减少
- 保留128个token时: ~95%原始性能，~50% FLOPs减少
- 保留256个token时: ~98%原始性能，~25% FLOPs减少

对于OpenVLA-OFT，预期结果可能略有不同，因为：
1. VLA任务对视觉信息依赖更强
2. 机器人控制需要精确的动作预测
3. 多模态融合策略不同

## 结果分析

### 评估日志

评估结果会自动保存到：
- 本地日志: `./experiments/logs/EVAL-{task_suite}-{model_family}-{pruned/baseline}-{datetime}.txt`
- Rollout视频: `./rollouts/{datetime}--openvla_oft_pruned--episode={idx}--success={bool}--task={name}.mp4`

### 日志内容

```txt
Evaluation Results (AutoPrune):
================================================================================
Config:
  - Task Suite: libero_spatial
  - Model: moojink/openvla-7b-oft-finetuned-libero-spatial
  - Use AutoPrune: True
  - Target Token Num: 64
  - Visual Tokens: 512
  - x0: 14.9
  - k0: 0.4
  - gamma: 0.2

Task Results:
  Task 0: 85.0% (42/50)
  Task 1: 80.0% (40/50)
  ...
  Task 9: 90.0% (45/50)

Overall Success Rate: 87.3%
```

## 故障排除

### 常见问题

1. **剪枝后性能严重下降**
   - 尝试增加`target_token_num`
   - 增大`x0`延迟剪枝
   - 减小`gamma`降低敏感性

2. **剪枝效果不明显**
   - 尝试减小`target_token_num`
   - 减小`x0`提前剪枝
   - 增大`k0`增加剪枝强度

3. **内存错误**
   - 检查`visual_tokens`是否与模型配置匹配
   - 减少`target_token_num`
   - 使用梯度检查点

### 调试技巧

1. **启用详细日志**:
   ```bash
   export PYTHONUNBUFFERED=1
   python experiments/robot/libero/run_libero_eval_pruned.py ... 2>&1 | tee eval.log
   ```

2. **检查模型配置**:
   ```bash
   python -c "from experiments.robot.openvla_utils import get_model; model = get_model({'pretrained_checkpoint': 'PATH'}); print(model)"
   ```

3. **测试单任务**:
   ```bash
   python experiments/robot/libero/run_libero_eval_pruned.py \
     --pretrained_checkpoint PATH \
     --task_suite_name libero_spatial \
     --num_trials_per_task 1
   ```

## 扩展和定制

### 添加新的剪枝策略

在`prismatic/vla/pruning/auto_prune.py`中添加新的剪枝方法：

```python
def custom_pruning_strategy(vision_tokens, text_tokens, **kwargs):
    """自定义剪枝策略"""
    # 实现自定义剪枝逻辑
    return pruned_tokens
```

### 修改剪枝应用位置

在`autoprune_patch.py`中修改剪枝应用的条件：

```python
if Seq_Len > 64 and layer_idx in self.pruning_loc and YOUR_CONDITION:
    # 应用剪枝
    ...
```

### 集成其他指标

除了互信息，还可以使用：
- 注意力分数
- Token范数
- 梯度幅度
- 激活值

## 性能优化建议

1. **批处理**: 使用更大的批处理大小提高吞吐量
2. **量化**: 结合8-bit或4-bit量化进一步减少内存
3. **缓存**: 缓存剪枝决策以避免重复计算
4. **混合精度**: 使用FP16加速推理

## 参考文献

- [AutoPrune: Each Complexity Deserves a Pruning Policy](https://arxiv.org/abs/2509.23931)
- [OpenVLA-OFT](https://github.com/TRI-ML/prismatic-vlms)
- [LIBERO Benchmark](https://github.com/Lifelong-Robot-Learning/LIBERO)

## 联系方式

如有问题或建议，请通过GitHub Issues联系。
