"""
机器学习模块测试
"""

import sys
sys.path.insert(0, '..')

import pytest
import numpy as np
import torch
from ase.build import bulk
from src.ml.model import EPCGNN, EPCPredictor
from src.ml.dataset import EPCDataset


def test_gnn_model_creation():
    """测试GNN模型创建"""
    model = EPCGNN(
        node_features=92,
        hidden_dim=32,
        num_layers=2,
        output_dim=1
    )

    assert model is not None
    assert len(list(model.parameters())) > 0


def test_gnn_forward_pass():
    """测试GNN前向传播"""
    model = EPCGNN(node_features=92, hidden_dim=32, num_layers=2)

    # 创建模拟输入
    x = torch.randn(10, 92)  # 10个节点
    edge_index = torch.randint(0, 10, (2, 20))  # 20条边
    batch = torch.zeros(10, dtype=torch.long)

    data = {'x': x, 'edge_index': edge_index, 'batch': batch}

    output = model(data)

    assert output.shape == (1, 1)  # 1个图，1个输出值


def test_predictor():
    """测试预测器"""
    predictor = EPCPredictor()

    atoms = bulk('Si', 'diamond', a=5.43)
    coupling = predictor.predict(atoms)

    assert isinstance(coupling, float)


def test_dataset_creation():
    """测试数据集创建"""
    structures = [
        bulk('Si', 'diamond', a=5.43),
        bulk('C', 'diamond', a=3.57),
    ]
    targets = np.array([0.05, 0.08])

    dataset = EPCDataset(structures, targets, cutoff=5.0)

    assert len(dataset) == 2

    graph_data, target = dataset[0]
    assert 'x' in graph_data
    assert 'edge_index' in graph_data


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
