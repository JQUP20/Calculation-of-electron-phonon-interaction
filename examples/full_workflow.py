#!/usr/bin/env python3
"""
完整工作流程示例

结合DFT计算和机器学习，展示完整的研究流程
"""

import sys
sys.path.insert(0, '..')

from src.dft.calculator import ElectronPhononCalculator
from src.ml.model import EPCPredictor, EPCGNN
from src.ml.dataset import EPCDataset, MaterialGraphDataset
from src.ml.training import Trainer
from src.visualization.plotter import EPCPlotter
from src.data.structure import StructureProcessor
from ase.build import bulk
import numpy as np


def generate_training_data():
    """使用DFT计算生成训练数据"""
    print("\n步骤1: 使用DFT计算生成训练数据")
    print("-" * 60)

    # 创建多个材料结构
    materials = [
        ('Si', 'diamond', 5.43),
        ('C', 'diamond', 3.57),
        ('Ge', 'diamond', 5.66),
        ('GaAs', 'zincblende', 5.65),
    ]

    structures = []
    targets = []

    calc = ElectronPhononCalculator(calculator_type='emt')

    for name, lattice, a in materials:
        print(f"\n计算 {name}...")
        atoms = bulk(name, lattice, a=a)
        structures.append(atoms)

        # 计算电子-声子耦合
        results = calc.calculate_coupling(atoms, supercell=(2, 2, 2))
        coupling_strength = results['average_coupling']
        targets.append(coupling_strength)

        print(f"  耦合强度: {coupling_strength * 1000:.2f} meV")

    return structures, np.array(targets)


def train_ml_model(structures, targets):
    """训练机器学习模型"""
    print("\n步骤2: 训练机器学习模型")
    print("-" * 60)

    # 创建数据集
    dataset = EPCDataset(structures, targets, cutoff=5.0)

    # 分割数据集（这里数据较少，仅用于演示）
    n_train = int(0.7 * len(dataset))
    train_structures = structures[:n_train]
    train_targets = targets[:n_train]
    test_structures = structures[n_train:]
    test_targets = targets[n_train:]

    train_dataset = EPCDataset(train_structures, train_targets, cutoff=5.0)
    test_dataset = EPCDataset(test_structures, test_targets, cutoff=5.0)

    # 创建模型
    model = EPCGNN(
        node_features=92,
        hidden_dim=64,
        num_layers=3,
        output_dim=1
    )

    # 训练
    trainer = Trainer(model)
    history = trainer.train(
        train_dataset=train_dataset,
        val_dataset=None,  # 数据太少，不使用验证集
        epochs=30,
        batch_size=2,
        learning_rate=1e-3,
        save_dir='checkpoints_workflow'
    )

    # 评估
    eval_results = trainer.evaluate(test_dataset, batch_size=2)

    return trainer, eval_results


def predict_new_materials(predictor):
    """预测新材料的电子-声子耦合"""
    print("\n步骤3: 预测新材料")
    print("-" * 60)

    # 创建新的材料结构
    new_materials = [
        bulk('Si', 'diamond', a=5.50),   # 应力下的Si
        bulk('C', 'diamond', a=3.60),    # 应力下的C
        bulk('Ge', 'diamond', a=5.70),   # 应力下的Ge
    ]

    predictions = []
    for atoms in new_materials:
        coupling = predictor.predict(atoms)
        predictions.append(coupling)
        print(f"  {atoms.get_chemical_formula()} (a={atoms.cell.lengths()[0]:.2f} Å): "
              f"{coupling * 1000:.2f} meV")

    return new_materials, predictions


def analyze_structure_property_relationship(structures, couplings):
    """分析结构-性能关系"""
    print("\n步骤4: 分析结构-性能关系")
    print("-" * 60)

    processor = StructureProcessor()

    for atoms, coupling in zip(structures, couplings):
        info = processor.get_structure_info(atoms)

        print(f"\n{info['formula']}:")
        print(f"  晶格常数: {info['cell_parameters']['a']:.3f} Å")
        print(f"  体积: {info['volume']:.2f} ų")
        print(f"  密度: {info['density']:.2f} g/cm³")
        print(f"  耦合强度: {coupling * 1000:.2f} meV")


def visualize_results(dft_results, ml_results):
    """可视化所有结果"""
    print("\n步骤5: 生成可视化图表")
    print("-" * 60)

    # DFT结果可视化
    if dft_results:
        plotter_dft = EPCPlotter(dft_results)
        plotter_dft.create_summary_plot(save_path='workflow_dft_summary.png')
        print("  - DFT总结图已保存")

    # ML结果可视化
    if ml_results:
        plotter_ml = EPCPlotter()
        plotter_ml.plot_ml_predictions(
            predictions=ml_results['predictions'],
            targets=ml_results['targets'],
            save_path='workflow_ml_predictions.png'
        )
        print("  - ML预测图已保存")


def main():
    print("=" * 60)
    print("完整工作流程: DFT + 机器学习")
    print("=" * 60)

    # 步骤1: 生成训练数据
    structures, targets = generate_training_data()

    # 保存DFT结果用于可视化
    calc = ElectronPhononCalculator(calculator_type='emt')
    dft_results = calc.calculate_coupling(structures[0], supercell=(2, 2, 2))
    dft_results = calc.get_results()

    # 步骤2: 训练ML模型
    trainer, eval_results = train_ml_model(structures, targets)

    # 步骤3: 使用模型预测新材料
    predictor = EPCPredictor(model=trainer.model)
    new_materials, predictions = predict_new_materials(predictor)

    # 步骤4: 分析结构-性能关系
    analyze_structure_property_relationship(new_materials, predictions)

    # 步骤5: 可视化
    visualize_results(dft_results, eval_results)

    print("\n" + "=" * 60)
    print("完整工作流程完成！")
    print("=" * 60)
    print("\n这个工作流程展示了:")
    print("  1. 使用DFT计算生成高质量训练数据")
    print("  2. 训练深度学习模型学习结构-性能关系")
    print("  3. 使用训练好的模型快速预测新材料")
    print("  4. 分析结构参数与电子-声子耦合的关系")
    print("  5. 可视化所有结果")
    print("\n这种方法可以:")
    print("  - 加速材料筛选和发现")
    print("  - 减少昂贵的DFT计算")
    print("  - 建立物理直觉和设计规则")


if __name__ == '__main__':
    main()
