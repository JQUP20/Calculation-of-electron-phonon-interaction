#!/usr/bin/env python3
"""
机器学习预测示例

演示如何使用深度学习模型预测电子-声子耦合强度
"""

import sys
sys.path.insert(0, '..')

from src.ml.model import EPCPredictor
from src.ml.dataset import MaterialGraphDataset
from src.ml.training import Trainer
from src.visualization.plotter import EPCPlotter
from ase.build import bulk
import numpy as np


def main():
    print("=" * 60)
    print("深度学习预测电子-声子耦合示例")
    print("=" * 60)

    # 1. 生成合成数据集用于演示
    print("\n1. 生成训练数据集...")
    dataset_manager = MaterialGraphDataset('data/synthetic')
    full_dataset = dataset_manager.generate_synthetic_dataset(
        n_samples=200,
        elements=['Si', 'C', 'Ge', 'GaAs'],
        seed=42
    )

    # 2. 分割数据集
    print("\n2. 分割数据集...")
    train_dataset, val_dataset, test_dataset = dataset_manager.split_dataset(
        full_dataset,
        train_ratio=0.7,
        val_ratio=0.15,
        random_seed=42
    )

    # 3. 创建和训练模型
    print("\n3. 训练深度学习模型...")
    from src.ml.model import EPCGNN

    model = EPCGNN(
        node_features=92,
        hidden_dim=64,
        num_layers=3,
        output_dim=1
    )

    trainer = Trainer(model)

    history = trainer.train(
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        epochs=50,
        batch_size=16,
        learning_rate=1e-3,
        save_dir='checkpoints',
        early_stopping_patience=10
    )

    # 4. 评估模型
    print("\n4. 评估模型...")
    eval_results = trainer.evaluate(test_dataset, batch_size=16)

    # 5. 可视化预测结果
    print("\n5. 可视化预测结果...")
    plotter = EPCPlotter()
    plotter.plot_ml_predictions(
        predictions=eval_results['predictions'],
        targets=eval_results['targets'],
        save_path='ml_predictions.png'
    )

    # 6. 使用模型进行预测
    print("\n6. 对新结构进行预测...")
    predictor = EPCPredictor.load_pretrained('checkpoints/best_model.pth')

    # 创建几个测试结构
    test_structures = [
        bulk('Si', 'diamond', a=5.43),
        bulk('C', 'diamond', a=3.57),
        bulk('Ge', 'diamond', a=5.66),
    ]

    print("\n预测结果:")
    for atoms in test_structures:
        coupling = predictor.predict(atoms)
        print(f"   {atoms.get_chemical_formula()}: {coupling * 1000:.2f} meV")

    print("\n" + "=" * 60)
    print("机器学习流程完成！")
    print("=" * 60)
    print("\n输出文件:")
    print(f"  - 模型权重: checkpoints/best_model.pth")
    print(f"  - 训练历史: checkpoints/training_history.png")
    print(f"  - 预测结果: ml_predictions.png")


if __name__ == '__main__':
    main()
