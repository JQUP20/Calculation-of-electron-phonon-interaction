# API 文档

## DFT 模块

### ElectronPhononCalculator

主计算器类，集成了电子结构、声子和耦合计算。

```python
from src.dft.calculator import ElectronPhononCalculator

calc = ElectronPhononCalculator(
    calculator_type='vasp',  # 'vasp', 'qe', 'gpaw', 'emt'
    calculator_params={
        'xc': 'PBE',
        'encut': 500,
        # ... 其他参数
    }
)
```

#### 方法

##### calculate_electronic_structure()
```python
results = calc.calculate_electronic_structure(
    atoms,                # ASE Atoms对象
    kpts=(8, 8, 8)       # k点网格
)
```

返回：
- `total_energy`: 总能量 (eV)
- `forces`: 原子受力 (eV/Å)
- `bands`: 能带 (eV)
- `fermi_energy`: 费米能级 (eV)

##### calculate_phonon_spectrum()
```python
results = calc.calculate_phonon_spectrum(
    atoms,
    supercell=(2, 2, 2),  # 超胞尺寸
    delta=0.01            # 有限位移步长 (Å)
)
```

返回：
- `frequencies`: 声子频率 (eV)
- `q_points`: q点路径
- `dos`: 声子态密度
- `dos_energies`: 态密度能量网格

##### calculate_coupling()
```python
results = calc.calculate_coupling(
    atoms,
    q_points=None,        # 声子波矢（可选）
    supercell=(2, 2, 2)
)
```

返回：
- `coupling_matrix`: 耦合矩阵元 (eV)
- `average_coupling`: 平均耦合强度 (eV)
- `lambda`: 耦合常数
- `omega_log`: 对数平均频率 (eV)
- `mode_resolved_coupling`: 按模式分解的耦合
- `band_resolved_coupling`: 按能带分解的耦合

### PhononCalculator

声子谱计算器。

```python
from src.dft.phonon import PhononCalculator

phonon_calc = PhononCalculator(
    calculator_type='vasp',
    calculator_params={...}
)

results = phonon_calc.calculate(atoms, supercell=(2, 2, 2))
```

### CouplingCalculator

电子-声子耦合计算器。

```python
from src.dft.coupling import CouplingCalculator

coupling_calc = CouplingCalculator(...)

results = coupling_calc.calculate(
    atoms,
    electronic_results,
    phonon_results
)
```

#### 方法

##### estimate_superconducting_tc()
```python
Tc = coupling_calc.estimate_superconducting_tc(
    lambda_ep=0.5,      # 耦合常数
    omega_log=0.02,     # 对数平均频率 (eV)
    mu_star=0.1         # 库仑赝势
)
```

返回: 临界温度 (K)

## 机器学习模块

### EPCGNN

图神经网络模型。

```python
from src.ml.model import EPCGNN

model = EPCGNN(
    node_features=92,    # 节点特征维度
    hidden_dim=128,      # 隐藏层维度
    num_layers=4,        # GNN层数
    output_dim=1         # 输出维度
)
```

### EPCPredictor

预测器类，封装模型推理。

```python
from src.ml.model import EPCPredictor

# 创建新预测器
predictor = EPCPredictor(model=model)

# 或加载预训练模型
predictor = EPCPredictor.load_pretrained('model.pth')

# 预测单个结构
coupling = predictor.predict(atoms)

# 批量预测
couplings = predictor.predict([atoms1, atoms2, ...])
```

### EPCDataset

数据集类。

```python
from src.ml.dataset import EPCDataset

dataset = EPCDataset(
    structures=[atoms1, atoms2, ...],  # ASE Atoms列表
    targets=[0.05, 0.08, ...],         # 目标值 (eV)
    cutoff=5.0                         # 构建图的截断半径 (Å)
)

# 从文件加载
dataset = EPCDataset.from_files(
    structure_dir='structures/',
    target_file='targets.npy',
    cutoff=5.0
)
```

### Trainer

模型训练器。

```python
from src.ml.training import Trainer

trainer = Trainer(model, device='cuda')

history = trainer.train(
    train_dataset=train_data,
    val_dataset=val_data,
    epochs=100,
    batch_size=32,
    learning_rate=1e-3,
    weight_decay=1e-5,
    save_dir='checkpoints/',
    early_stopping_patience=10
)

# 评估
results = trainer.evaluate(test_dataset)
```

## 数据处理模块

### StructureProcessor

结构处理工具。

```python
from src.data.structure import StructureProcessor

processor = StructureProcessor()

# 加载结构
atoms = processor.load_structure('structure.cif')

# 创建超胞
supercell = processor.create_supercell(atoms, size=(2, 2, 2))

# 获取结构信息
info = processor.get_structure_info(atoms)

# 分析对称性
symmetry = processor.analyze_symmetry(atoms)

# 标准化结构
std_atoms = processor.standardize_structure(atoms)

# 获取原胞
primitive = processor.get_primitive_cell(atoms)
```

### DataLoader

数据加载器。

```python
from src.data.loader import DataLoader

# 加载计算结果
results = DataLoader.load_epc_results('results.npz')

# 保存计算结果
DataLoader.save_epc_results(results, 'output.h5')
```

## 可视化模块

### EPCPlotter

可视化工具。

```python
from src.visualization.plotter import EPCPlotter

plotter = EPCPlotter(results)

# 绘制声子谱
plotter.plot_phonon_spectrum(save_path='phonon.png')

# 绘制声子态密度
plotter.plot_phonon_dos(save_path='dos.png')

# 绘制能带结构
plotter.plot_band_structure(save_path='bands.png')

# 绘制耦合热图
plotter.plot_epc_heatmap(save_path='coupling.png')

# 绘制Eliashberg函数
plotter.plot_eliashberg_function(save_path='eliashberg.png')

# ML预测结果
plotter.plot_ml_predictions(
    predictions=pred,
    targets=true,
    save_path='ml_results.png'
)

# 综合总结图
plotter.create_summary_plot(save_path='summary.png')
```

## 工具函数

### 单位转换

```python
from src.utils.helpers import convert_units

# eV -> meV
value_meV = convert_units(value_eV, 'eV', 'meV')

# eV -> K
temp_K = convert_units(energy_eV, 'eV', 'K')
```

### 计时器

```python
from src.utils.helpers import Timer

with Timer("DFT计算"):
    # 执行计算
    results = calc.calculate_coupling(atoms)
```

### 进度记录

```python
from src.utils.helpers import ProgressLogger

progress = ProgressLogger(total=100, name="训练")
for i in range(100):
    # 执行操作
    progress.update(1)
progress.finish()
```

## 完整示例

```python
from ase.build import bulk
from src.dft.calculator import ElectronPhononCalculator
from src.visualization.plotter import EPCPlotter

# 创建结构
atoms = bulk('Si', 'diamond', a=5.43)

# 计算
calc = ElectronPhononCalculator(calculator_type='vasp')
coupling_results = calc.calculate_coupling(atoms)

# 可视化
plotter = EPCPlotter(calc.get_results())
plotter.create_summary_plot(save_path='summary.png')

# 保存
calc.save_results('results.npz')
```
