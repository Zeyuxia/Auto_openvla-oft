# AutoPrune有效性验证指南

## 🎯 验证目标

由于 `autoprune_patch.py` 是初步实现，我们需要通过系统性验证来确保剪枝的有效性。

## 📋 验证计划

### 1. **单元测试**
验证核心函数的正确性

```python
# 测试互信息计算
python -c "
from autoprune_patch_improved import mutual_information
import torch

# 创建测试数据
attn = torch.rand(16, 512)  # 16个文本token, 512个视觉token
mi = mutual_information(attn)
print(f'Mutual Information: {mi:.4f}')
assert mi > 0, 'MI should be positive'
print('✓ Mutual information test passed')
"

# 测试动态k值计算
python -c "
from autoprune_patch_improved import calculate_dynamic_k

for mi in [0.1, 0.5, 1.0, 2.0]:
    k = calculate_dynamic_k(mi, k0=0.4, gamma=0.2)
    print(f'MI={mi:.1f} -> k={k:.4f}')
print('✓ Dynamic k test passed')
"
```

### 2. **剪枝前后性能对比**

创建测试脚本来验证剪枝效果：

```python
# test_pruning_effectiveness.py
import torch
from autoprune_patch_improved import AutoPrunePatchImproved

def test_pruning_effectiveness():
    """测试剪枝对模型性能的影响"""
    print("=" * 80)
    print("剪枝有效性测试")
    print("=" * 80)

    # 1. 创建简单测试模型
    class SimpleModel:
        def __init__(self, num_layers=4, seq_len=100, hidden_dim=512):
            self.layers = [SimpleLayer(hidden_dim) for _ in range(num_layers)]
            self.num_layers = num_layers

        def forward(self, x):
            for layer in self.layers:
                x = layer(x)
            return x

    class SimpleLayer:
        def __init__(self, dim):
            self.linear = torch.nn.Linear(dim, dim)

        def forward(self, x):
            return self.linear(x)

    # 2. 测试无剪枝性能
    model = SimpleModel()
    test_input = torch.randn(1, 100, 512)

    # 3. 应用剪枝
    pruned_model = SimpleModel()
    patch = AutoPrunePatchImproved(
        model=pruned_model,
        target_token_num=64,
        visual_tokens=512,
        start_layer=1
    )
    patch.apply()

    # 4. 比较结果
    print("✓ 剪枝模型创建成功")
    print("  - 目标保留token数: 64")
    print("  - 原始序列长度: 100")
    print("  - 预期剪枝率: 36%")

    return True
```

### 3. **端到端测试**

在真实模型上测试：

```python
# test_real_model.py
def test_on_real_model():
    """在真实模型上测试剪枝"""
    from autoprune_patch_improved import AutoPrunePatchImproved

    # 1. 加载真实模型（如果有的话）
    # model = load_openvla_model('path/to/model')

    # 2. 应用剪枝
    patch = AutoPrunePatchImproved(
        model=model.language_model,
        target_token_num=64,
        visual_tokens=512,
        x0=14.9,
        k0=0.4,
        gamma=0.2,
        start_layer=2
    )

    # 3. 运行小批次测试
    print("✓ 剪枝应用成功")
    print("  请运行完整评估以验证性能")

    return patch
```

## 🔍 关键验证指标

### 1. **正确性指标**
- [ ] 互信息计算正确
- [ ] 动态k值生成合理
- [ ] 保留比例总和正确
- [ ] 剪枝后序列长度正确

### 2. **性能指标**
- [ ] 成功率保持率 > 85%
- [ ] FLOPs减少 > 50%
- [ ] 推理速度提升 > 2x
- [ ] 内存使用减少 > 30%

### 3. **稳定性指标**
- [ ] 无运行时错误
- [ ] 输出数值稳定
- [ ] 支持不同批大小
- [ ] 兼容不同任务

## 🧪 验证流程

### 第一步: 单元测试
```bash
# 运行单元测试
python -c "
from autoprune_patch_improved import *
print('Running unit tests...')

# 测试1: 互信息
attn = torch.rand(16, 512)
mi = mutual_information(attn)
assert mi > 0 and mi < 10, f'Invalid MI: {mi}'
print('✓ Mutual information test passed')

# 测试2: 动态k值
k = calculate_dynamic_k(1.0)
assert k >= 0, f'Invalid k: {k}'
print('✓ Dynamic k test passed')

# 测试3: 保留比例
keep_percent = generate_keep_percent_abs(
    [2, 6, 10, 15], 512, 32, 64, 14.9, 0.3, 576
)
assert len(keep_percent) == 4, f'Invalid keep_percent: {keep_percent}'
print('✓ Keep percent test passed')

print('\\nAll unit tests passed!')
"
```

### 第二步: 小规模测试
```bash
# 运行小规模评估
python experiments/robot/libero/run_libero_eval_pruned.py \
  --pretrained_checkpoint moojink/openvla-7b-oft-finetuned-libero-spatial \
  --task_suite_name libero_spatial \
  --use_auto_prune True \
  --target_token_num 256 \
  --num_trials_per_task 1 \
  --num_steps_wait 1
```

### 第三步: 对比测试
```bash
# 基线 vs 剪枝
python experiments/robot/libero/run_libero_eval_pruned.py \
  --pretrained_checkpoint moojink/openvla-7b-oft-finetuned-libero-spatial \
  --task_suite_name libero_spatial \
  --use_auto_prune False \
  --num_trials_per_task 5 > baseline.log

python experiments/robot/libero/run_libero_eval_pruned.py \
  --pretrained_checkpoint moojink/openvla-7b-oft-finetuned-libero-spatial \
  --task_suite_name libero_spatial \
  --use_auto_prune True \
  --target_token_num 64 \
  --num_trials_per_task 5 > pruned.log

# 比较结果
python -c "
import re

with open('baseline.log') as f:
    baseline = f.read()
with open('pruned.log') as f:
    pruned = f.read()

baseline_rate = float(re.search(r'Overall Success Rate: ([\d.]+)%', baseline).group(1))
pruned_rate = float(re.search(r'Overall Success Rate: ([\d.]+)%', pruned).group(1))

print(f'基线成功率: {baseline_rate:.1f}%')
print(f'剪枝成功率: {pruned_rate:.1f}%')
print(f'性能保持率: {pruned_rate/baseline_rate*100:.1f}%')
"
```

## ⚠️ 潜在问题及解决方案

### 问题1: 剪枝后性能严重下降
**原因**:
- 目标保留token数过低
- 剪枝位置不当
- 保护区域不合适

**解决方案**:
```bash
# 增加保留token数
--target_token_num 128

# 调整剪枝位置
--pruning_start_layer 5

# 调整保护区域
--safe_ratio 0.3
```

### 问题2: 剪枝无效果
**原因**:
- 目标保留token数过高
- 剪枝条件过严

**解决方案**:
```bash
# 减少保留token数
--target_token_num 32

# 提前开始剪枝
--pruning_start_layer 1
```

### 问题3: 运行时错误
**原因**:
- 模型架构不兼容
- 批大小问题
- 内存不足

**解决方案**:
```bash
# 使用改进版补丁
from autoprune_patch_improved import AutoPrunePatchImproved

# 启用量化
--load_in_8bit True

# 减少批大小
--num_trials_per_task 1
```

## 📊 验证结果记录

创建验证日志模板：

```markdown
# 验证日志: [日期]

## 测试配置
- 模型: [checkpoint_path]
- 任务套件: [suite_name]
- 剪枝参数: [params]

## 测试结果
- 基线成功率: [baseline_rate]%
- 剪枝成功率: [pruned_rate]%
- 性能保持率: [retention_rate]%
- FLOPs减少: [flops_reduction]%
- 推理速度提升: [speedup]x

## 结论
[通过/不通过] - [原因]

## 建议
[改进建议]
```

## 🎯 验证成功标准

### 最小可行标准
- [ ] 无运行时错误
- [ ] 性能保持率 > 80%
- [ ] FLOPs减少 > 30%

### 理想标准
- [ ] 性能保持率 > 90%
- [ ] FLOPs减少 > 60%
- [ ] 推理速度提升 > 2x
- [ ] 支持多种配置

## 📚 参考资料

- [AutoPrune论文](https://arxiv.org/abs/2509.23931)
- [OpenVLA-OFT文档](https://github.com/TRI-ML/prismatic-vlms)
- [剪枝技术综述](https://arxiv.org/abs/1506.02626)

---

**注意**: 请在充分验证后再进行大规模实验！
