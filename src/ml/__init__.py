"""
深度学习模块

使用图神经网络预测电子-声子耦合强度
"""

from .model import EPCPredictor, EPCGNN
from .dataset import EPCDataset, MaterialGraphDataset
from .training import Trainer

__all__ = ['EPCPredictor', 'EPCGNN', 'EPCDataset', 'MaterialGraphDataset', 'Trainer']
