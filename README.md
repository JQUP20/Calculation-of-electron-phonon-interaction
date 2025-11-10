# Electron-Phonon Coupling Calculation

基于DFT与深度学习模型的电子-声子相互作用计算项目

## 项目简介

本项目实现了材料中电子-声子耦合效应的计算和模拟，结合了：
- **DFT (密度泛函理论)** 用于第一性原理计算
- **深度学习模型** 用于快速预测电子-声子耦合强度
- **数据分析和可视化** 用于结果展示

## 主要功能

### 1. DFT计算模块
- 电子结构计算
- 声子谱计算
- 电子-声子耦合矩阵元计算
- 与主流DFT软件的接口（支持VASP、Quantum ESPRESSO等）

### 2. 深度学习模块
- 图神经网络(GNN)模型用于预测电子-声子耦合
- 基于材料结构的特征提取
- 模型训练和推理接口
- 预训练模型库

### 3. 数据处理
- 原子结构处理
- 电子-声子耦合数据格式化
- 数据增强和预处理
- 数据集管理

### 4. 可视化工具
- 声子谱可视化
- 电子能带结构可视化
- 电子-声子耦合强度热图
- 材料结构3D展示

## 安装

### 环境要求
- Python >= 3.8
- CUDA (可选，用于GPU加速)

### 安装依赖
```bash
pip install -r requirements.txt
```

### 可选依赖（用于DFT计算）
- ASE (Atomic Simulation Environment)
- VASP / Quantum ESPRESSO

## 快速开始

### 1. DFT计算示例
```python
from src.dft.calculator import ElectronPhononCalculator
from ase.build import bulk

# 创建晶体结构（以硅为例）
atoms = bulk('Si', 'diamond', a=5.43)

# 初始化计算器
calc = ElectronPhononCalculator(calculator_type='vasp')

# 计算电子-声子耦合
results = calc.calculate_coupling(atoms)
print(f"平均耦合强度: {results['average_coupling']:.4f} eV")
```

### 2. 深度学习预测示例
```python
from src.ml.model import EPCPredictor
from ase.build import bulk

# 加载预训练模型
model = EPCPredictor.load_pretrained('models/epc_gnn_model.pth')

# 预测电子-声子耦合
atoms = bulk('Si', 'diamond', a=5.43)
coupling_strength = model.predict(atoms)
print(f"预测的耦合强度: {coupling_strength:.4f} eV")
```

### 3. 数据可视化示例
```python
from src.visualization.plotter import EPCPlotter

# 可视化声子谱和电子-声子耦合
plotter = EPCPlotter(results)
plotter.plot_phonon_spectrum(save_path='phonon_spectrum.png')
plotter.plot_epc_heatmap(save_path='epc_heatmap.png')
```

## 项目结构

```
.
├── src/
│   ├── dft/              # DFT计算模块
│   │   ├── calculator.py # 主计算接口
│   │   ├── phonon.py     # 声子计算
│   │   └── coupling.py   # 电子-声子耦合计算
│   ├── ml/               # 深度学习模块
│   │   ├── model.py      # GNN模型定义
│   │   ├── training.py   # 训练脚本
│   │   └── dataset.py    # 数据集处理
│   ├── data/             # 数据处理模块
│   │   ├── structure.py  # 结构数据处理
│   │   └── loader.py     # 数据加载器
│   ├── visualization/    # 可视化模块
│   │   └── plotter.py    # 绘图工具
│   └── utils/            # 工具函数
│       └── helpers.py
├── examples/             # 示例脚本
├── tests/                # 测试文件
├── docs/                 # 文档
└── requirements.txt      # 依赖项
```

## 理论背景

### 电子-声子耦合
电子-声子耦合描述了电子与晶格振动（声子）之间的相互作用。耦合强度通常用耦合矩阵元 g_{k,q}^{n,m,ν} 表示：

```
g_{k,q}^{n,m,ν} = ⟨ψ_{n,k+q}|∂V/∂u_{q,ν}|ψ_{m,k}⟩
```

其中：
- ψ 是电子波函数
- k, q 是电子和声子动量
- n, m 是能带指标
- ν 是声子支指标

### 深度学习方法
使用图神经网络（GNN）学习材料结构与电子-声子耦合之间的关系，可以：
- 加速大规模材料筛选
- 预测未计算材料的耦合强度
- 发现结构-性能关系

## 示例与教程

详细的示例和教程请参见：
- [examples/basic_dft_calculation.py](examples/basic_dft_calculation.py) - DFT计算基础
- [examples/ml_prediction.py](examples/ml_prediction.py) - 机器学习预测
- [examples/full_workflow.py](examples/full_workflow.py) - 完整工作流程

## 引用

如果您在研究中使用了本项目，请引用：

```bibtex
@software{electron_phonon_coupling,
  title = {Electron-Phonon Coupling Calculation},
  author = {Your Name},
  year = {2025},
  url = {https://github.com/yourusername/electron-phonon-coupling}
}
```

## 许可证

MIT License

## 贡献

欢迎贡献！请提交 Pull Request 或创建 Issue。

## 联系方式

如有问题，请通过 GitHub Issues 联系我们。
