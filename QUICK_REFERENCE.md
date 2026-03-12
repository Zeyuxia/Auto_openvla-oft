# AutoPrune × OpenVLA-OFT 快速参考卡

## 🚀 常用命令

### 配置验证
```bash
# 快速验证参数
python test_args_parsing.py --checkpoint moojink/openvla-7b-oft-finetuned-libero-spatial --prune --target-tokens 64

# 使用Shell脚本验证
./RUN_EVAL.sh --checkpoint moojink/openvla-7b-oft-finetuned-libero-spatial --prune --target-tokens 64 --trials 5
```

### 基线评估（无剪枝）
```bash
# 完整版
python experiments/robot/libero/run_libero_eval_pruned.py \
  --pretrained_checkpoint moojink/openvla-7b-oft-finetuned-libero-spatial \
  --num_trials_per_task 50

# 简化版
python experiments/robot/libero/run_libero_eval_pruned_simple.py \
  --pretrained_checkpoint moojink/openvla-7b-oft-finetuned-libero-spatial \
  --num_trials_per_task 50

# Shell脚本
./RUN_EVAL.sh --checkpoint moojink/openvla-7b-oft-finetuned-libero-spatial --no-prune --trials 50
```

### 剪枝评估
```bash
# 目标64 tokens（平衡）
python experiments/robot/libero/run_libero_eval_pruned_simple.py \
  --pretrained_checkpoint moojink/openvla-7b-oft-finetuned-libero-spatial \
  --use_auto_prune \
  --target_token_num 64 \
  --num_trials_per_task 5

# 目标128 tokens（保守）
python experiments/robot/libero/run_libero_eval_pruned_simple.py \
  --pretrained_checkpoint moojink/openvla-7b-oft-finetuned-libero-spatial \
  --use_auto_prune \
  --target_token_num 128 \
  --num_trials_per_task 5

# 目标32 tokens（激进）
python experiments/robot/libero/run_libero_eval_pruned_simple.py \
  --pretrained_checkpoint moojink/openvla-7b-oft-finetuned-libero-spatial \
  --use_auto_prune \
  --target_token_num 32 \
  --num_trials_per_task 5

# Shell脚本
./RUN_EVAL.sh --checkpoint moojink/openvla-7b-oft-finetuned-libero-spatial --prune --target-tokens 64 --trials 50
```

### 不同任务套件
```bash
# LIBERO-SPATIAL
--task_suite_name libero_spatial

# LIBERO-OBJECT
--task_suite_name libero_object

# LIBERO-GOAL
--task_suite_name libero_goal

# LIBERO-10
--task_suite_name libero_10

# LIBERO-90
--task_suite_name libero_90
```

### 调整剪枝参数
```bash
# 调整x0参数（水平偏移）
--x0 12.0  # 更早开始剪枝
--x0 18.0  # 更晚开始剪枝

# 调整k0参数（斜率）
--k0 0.3  # 更平缓
--k0 0.5  # 更陡峭

# 调整gamma参数（灵敏度）
--gamma 0.1  # 低灵敏度
--gamma 0.3  # 高灵敏度

# 调整开始层
--pruning_start_layer 1  # 从第1层开始
--pruning_start_layer 5  # 从第5层开始
```

## 📊 参数推荐

### 保守策略（性能优先）
```bash
--target_token_num 128 \
--x0 16.0 \
--k0 0.3 \
--gamma 0.15 \
--pruning_start_layer 3
```
**预期**: 95%+ 性能保持，40-60% FLOPs减少

### 平衡策略（推荐）
```bash
--target_token_num 64 \
--x0 14.9 \
--k0 0.4 \
--gamma 0.2 \
--pruning_start_layer 2
```
**预期**: 85-95% 性能保持，50-70% FLOPs减少

### 激进策略（效率优先）
```bash
--target_token_num 32 \
--x0 12.0 \
--k0 0.5 \
--gamma 0.25 \
--pruning_start_layer 1
```
**预期**: 70-85% 性能保持，60-80% FLOPs减少

## 🔍 查看结果

### 日志文件位置
```bash
# 本地日志
./experiments/logs/EVAL-*.txt

# 滚动视频
./rollouts/*.mp4
```

### 提取成功率
```bash
# 从日志提取
grep "Overall Success Rate" experiments/logs/EVAL-*.txt

# 比较基线和剪枝
python -c "
import re
with open('baseline.log') as f:
    baseline = float(re.search(r'Overall Success Rate: ([\d.]+)%', f.read()).group(1))
with open('pruned.log') as f:
    pruned = float(re.search(r'Overall Success Rate: ([\d.]+)%', f.read()).group(1))
print(f'基线: {baseline:.1f}%')
print(f'剪枝: {pruned:.1f}%')
print(f'保持率: {pruned/baseline*100:.1f}%')
"
```

## 🛠️ 故障排除

### 依赖问题
```bash
# 安装draccus
pip install draccus==0.8.0

# 添加路径
export PYTHONPATH=$PYTHONPATH:/home/ma-user/openvla-oft-local
```

### 内存问题
```bash
# 使用8bit量化
--load_in_8bit True

# 使用4bit量化
--load_in_4bit True

# 减少试验次数
--num_trials_per_task 10
```

### 剪枝无效
```bash
# 检查参数
--target_token_num 32  # 减少目标token数
--pruning_start_layer 1  # 提前开始剪枝
```

### 性能下降严重
```bash
# 增加目标token数
--target_token_num 128

# 调整剪枝位置
--pruning_start_layer 5

# 调整曲线参数
--x0 18.0 --k0 0.3 --gamma 0.15
```

## 📝 测试清单

### 基本功能测试
- [ ] 参数解析正常
- [ ] AutoPrunePatch创建成功
- [ ] 无运行时错误
- [ ] 输出日志完整

### 性能测试
- [ ] 基线成功率记录
- [ ] 剪枝成功率记录
- [ ] 计算性能保持率
- [ ] 验证FLOPs减少

### 稳定性测试
- [ ] 多次运行结果一致
- [ ] 不同批大小正常
- [ ] 不同任务套件正常
- [ ] 长期运行稳定

## 📞 快速帮助

```bash
# 查看所有选项
python experiments/robot/libero/run_libero_eval_pruned_simple.py --help
./RUN_EVAL.sh --help

# 验证配置
python test_args_parsing.py --help
```

## 💡 提示

1. **首次运行**: 使用 `--num_trials_per_task 1` 进行快速测试
2. **参数调优**: 先测试64 tokens，再根据结果调整
3. **对比实验**: 基线和剪枝使用相同的随机种子
4. **结果记录**: 保存日志以便后续分析
5. **资源监控**: 关注GPU内存使用情况

---
**快速参考卡 v1.0** | 最后更新: 2025-12-08
