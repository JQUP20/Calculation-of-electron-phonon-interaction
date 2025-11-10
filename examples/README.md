# 示例脚本

本目录包含了展示如何使用电子-声子耦合计算工具包的示例脚本。

## 示例列表

### 1. basic_dft_calculation.py
**基础DFT计算示例**

演示如何：
- 创建晶体结构
- 计算电子结构和声子谱
- 计算电子-声子耦合矩阵元
- 估算超导临界温度
- 生成可视化图表

运行：
```bash
cd examples
python basic_dft_calculation.py
```

输出：
- `epc_results.npz` - 计算结果数据
- `phonon_spectrum.png` - 声子色散关系
- `phonon_dos.png` - 声子态密度
- `band_structure.png` - 电子能带结构
- `epc_heatmap.png` - 电子-声子耦合热图
- `summary.png` - 综合总结图

### 2. ml_prediction.py
**机器学习预测示例**

演示如何：
- 生成或加载训练数据集
- 训练图神经网络模型
- 评估模型性能
- 使用模型预测新材料的耦合强度

运行：
```bash
cd examples
python ml_prediction.py
```

输出：
- `checkpoints/best_model.pth` - 训练好的模型
- `checkpoints/training_history.png` - 训练曲线
- `ml_predictions.png` - 预测结果对比图

### 3. full_workflow.py
**完整工作流程示例**

演示完整的研究流程：
1. 使用DFT计算生成训练数据
2. 训练深度学习模型
3. 预测新材料的电子-声子耦合
4. 分析结构-性能关系
5. 生成所有可视化图表

运行：
```bash
cd examples
python full_workflow.py
```

这个示例展示了如何将DFT计算和机器学习结合，实现：
- 高通量材料筛选
- 结构优化指导
- 物理规律发现

## 使用提示

### 安装依赖
在运行示例之前，请确保已安装所有依赖：
```bash
pip install -r ../requirements.txt
```

### 修改计算参数
所有示例都使用EMT计算器用于快速演示。在实际研究中，您应该使用真实的DFT计算器：

```python
# 修改前（演示用）
calc = ElectronPhononCalculator(calculator_type='emt')

# 修改后（实际使用）
calc = ElectronPhononCalculator(
    calculator_type='vasp',
    calculator_params={
        'xc': 'PBE',
        'encut': 500,
        'kpts': (12, 12, 12),
        # ... 其他参数
    }
)
```

### 真实DFT计算
对于真实的DFT计算，您需要：

1. **VASP**: 安装VASP并设置环境变量
```python
calculator_type='vasp'
calculator_params={'xc': 'PBE', 'encut': 500, ...}
```

2. **Quantum ESPRESSO**: 安装QE并准备赝势文件
```python
calculator_type='qe'
calculator_params={'ecutwfc': 60.0, 'pseudopotentials': {...}, ...}
```

3. **GPAW**: 使用GPAW的PAW方法
```python
calculator_type='gpaw'
calculator_params={'mode': 'pw', 'xc': 'PBE', ...}
```

### 数据集准备
如果您有实验或文献数据，可以创建自己的数据集：

```python
from src.ml.dataset import MaterialGraphDataset
from ase.io import read

# 加载您的结构文件
structures = [read(f'my_structures/material_{i}.cif') for i in range(100)]

# 加载对应的目标值（从实验或DFT计算）
targets = np.loadtxt('my_targets.txt')

# 创建数据集
dataset = EPCDataset(structures, targets, cutoff=5.0)

# 训练模型
# ...
```

## 高级用法

### 自定义GNN架构
修改模型架构以提高性能：

```python
from src.ml.model import EPCGNN

model = EPCGNN(
    node_features=92,
    hidden_dim=256,      # 增加隐藏层维度
    num_layers=6,        # 增加层数
    output_dim=1
)
```

### 超参数调优
使用不同的超参数训练模型：

```python
trainer.train(
    train_dataset=train_dataset,
    val_dataset=val_dataset,
    epochs=200,
    batch_size=64,
    learning_rate=5e-4,
    weight_decay=1e-4,
    early_stopping_patience=20
)
```

### 使用GPU加速
如果有GPU，模型会自动使用：

```python
import torch
print(f"使用设备: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
```

## 故障排除

### 常见问题

1. **导入错误**: 确保从examples目录运行脚本，或正确设置PYTHONPATH
2. **内存不足**: 减少batch_size或模型大小
3. **计算太慢**: 使用GPU或减少超胞尺寸
4. **VASP未安装**: 使用emt计算器用于测试

### 获取帮助

如果遇到问题：
1. 检查日志输出
2. 参考README.md中的文档
3. 在GitHub上提交issue

## 贡献

欢迎贡献新的示例！请：
1. 确保代码有良好的注释
2. 包含必要的文档说明
3. 提供预期的输出示例
