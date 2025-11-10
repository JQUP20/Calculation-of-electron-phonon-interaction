"""
深度学习模型定义

使用图神经网络(GNN)预测电子-声子耦合强度
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Union, Tuple
import numpy as np
from ase import Atoms
import warnings

try:
    from torch_geometric.nn import MessagePassing, global_mean_pool
    from torch_geometric.data import Data, Batch
    TORCH_GEOMETRIC_AVAILABLE = True
except ImportError:
    TORCH_GEOMETRIC_AVAILABLE = False
    warnings.warn("torch_geometric not available. Install with: pip install torch-geometric")


class EPCGNNLayer(nn.Module):
    """
    图神经网络层，用于更新节点特征

    Parameters
    ----------
    in_features : int
        输入特征维度
    out_features : int
        输出特征维度
    """

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.fc = nn.Linear(in_features * 2, out_features)
        self.bn = nn.BatchNorm1d(out_features)

    def forward(self, x, edge_index, edge_attr=None):
        """
        前向传播

        Parameters
        ----------
        x : Tensor
            节点特征 (n_nodes, in_features)
        edge_index : Tensor
            边索引 (2, n_edges)
        edge_attr : Tensor, optional
            边特征 (n_edges, edge_features)

        Returns
        -------
        Tensor
            更新后的节点特征
        """
        # 消息传递
        row, col = edge_index
        messages = []

        for i in range(x.size(0)):
            # 找到与节点i相连的邻居
            neighbors = col[row == i]

            if len(neighbors) > 0:
                # 聚合邻居信息
                neighbor_features = x[neighbors]
                aggregated = torch.mean(neighbor_features, dim=0)
            else:
                aggregated = torch.zeros_like(x[i])

            # 拼接自身特征和聚合的邻居特征
            messages.append(torch.cat([x[i], aggregated]))

        messages = torch.stack(messages)

        # 更新节点特征
        out = self.fc(messages)
        out = self.bn(out)
        out = F.relu(out)

        return out


class EPCGNN(nn.Module):
    """
    用于预测电子-声子耦合强度的图神经网络

    将材料结构编码为图，其中原子是节点，化学键是边

    Parameters
    ----------
    node_features : int
        节点特征维度
    hidden_dim : int
        隐藏层维度
    num_layers : int
        GNN层数
    output_dim : int
        输出维度（默认为1，预测单个耦合强度值）
    """

    def __init__(self,
                 node_features: int = 92,  # 元素周期表数量
                 hidden_dim: int = 128,
                 num_layers: int = 4,
                 output_dim: int = 1):
        super().__init__()

        self.node_features = node_features
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.output_dim = output_dim

        # 嵌入层
        self.embedding = nn.Linear(node_features, hidden_dim)

        # GNN层
        self.gnn_layers = nn.ModuleList([
            EPCGNNLayer(hidden_dim, hidden_dim)
            for _ in range(num_layers)
        ])

        # 读出层（图级别预测）
        self.fc_out = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim // 2, output_dim)
        )

    def forward(self, data):
        """
        前向传播

        Parameters
        ----------
        data : Data or dict
            图数据，包含x(节点特征), edge_index(边索引), batch(批次索引)

        Returns
        -------
        Tensor
            预测的耦合强度
        """
        if isinstance(data, dict):
            x = data['x']
            edge_index = data['edge_index']
            batch = data.get('batch', torch.zeros(x.size(0), dtype=torch.long))
        else:
            x = data.x
            edge_index = data.edge_index
            batch = data.batch if hasattr(data, 'batch') else torch.zeros(x.size(0), dtype=torch.long)

        # 嵌入
        x = self.embedding(x)
        x = F.relu(x)

        # GNN层
        for gnn_layer in self.gnn_layers:
            x_new = gnn_layer(x, edge_index)
            x = x + x_new  # 残差连接

        # 图级别池化
        # 按batch分组并求平均
        graph_features = self._global_mean_pool(x, batch)

        # 预测
        out = self.fc_out(graph_features)

        return out

    def _global_mean_pool(self, x, batch):
        """简单的全局平均池化"""
        num_graphs = batch.max().item() + 1
        pooled = []

        for i in range(num_graphs):
            mask = batch == i
            pooled.append(x[mask].mean(dim=0))

        return torch.stack(pooled)


class EPCPredictor:
    """
    电子-声子耦合预测器

    封装了模型的训练、预测和保存/加载功能

    Parameters
    ----------
    model : nn.Module, optional
        预训练模型
    device : str, optional
        计算设备 ('cpu' 或 'cuda')
    """

    def __init__(self,
                 model: Optional[nn.Module] = None,
                 device: Optional[str] = None):
        if device is None:
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device

        if model is None:
            self.model = EPCGNN().to(self.device)
        else:
            self.model = model.to(self.device)

    def predict(self,
                atoms: Union[Atoms, list],
                cutoff: float = 5.0) -> Union[float, np.ndarray]:
        """
        预测电子-声子耦合强度

        Parameters
        ----------
        atoms : Atoms or list of Atoms
            原子结构
        cutoff : float
            构建图时的截断半径 (Å)

        Returns
        -------
        float or ndarray
            预测的耦合强度 (eV)
        """
        self.model.eval()

        # 转换为图数据
        if isinstance(atoms, Atoms):
            graph_data = self._atoms_to_graph(atoms, cutoff)
            batch_size = 1
        else:
            graph_data = [self._atoms_to_graph(a, cutoff) for a in atoms]
            batch_size = len(atoms)

        with torch.no_grad():
            if batch_size == 1:
                x = torch.FloatTensor(graph_data['x']).to(self.device)
                edge_index = torch.LongTensor(graph_data['edge_index']).to(self.device)
                batch = torch.zeros(x.size(0), dtype=torch.long).to(self.device)

                data = {'x': x, 'edge_index': edge_index, 'batch': batch}
                prediction = self.model(data)

                return prediction.item()
            else:
                # 批量预测
                predictions = []
                for gdata in graph_data:
                    x = torch.FloatTensor(gdata['x']).to(self.device)
                    edge_index = torch.LongTensor(gdata['edge_index']).to(self.device)
                    batch = torch.zeros(x.size(0), dtype=torch.long).to(self.device)

                    data = {'x': x, 'edge_index': edge_index, 'batch': batch}
                    pred = self.model(data)
                    predictions.append(pred.item())

                return np.array(predictions)

    def _atoms_to_graph(self, atoms: Atoms, cutoff: float = 5.0) -> Dict:
        """
        将原子结构转换为图表示

        Parameters
        ----------
        atoms : Atoms
            原子结构
        cutoff : float
            截断半径 (Å)

        Returns
        -------
        dict
            包含节点特征和边索引的字典
        """
        n_atoms = len(atoms)

        # 节点特征：原子序数的one-hot编码
        atomic_numbers = atoms.get_atomic_numbers()
        max_z = 92  # 到U

        node_features = np.zeros((n_atoms, max_z))
        for i, z in enumerate(atomic_numbers):
            if z <= max_z:
                node_features[i, z - 1] = 1.0

        # 边：基于距离的邻居关系
        from ase.neighborlist import neighbor_list

        try:
            i_list, j_list, d_list = neighbor_list('ijd', atoms, cutoff)

            # 去除自环
            mask = i_list != j_list
            edge_index = np.stack([i_list[mask], j_list[mask]], axis=0)

        except Exception as e:
            warnings.warn(f"无法构建邻居列表: {str(e)}")
            # 返回全连接图
            edge_index = np.array([[i, j] for i in range(n_atoms) for j in range(n_atoms) if i != j]).T

        return {
            'x': node_features,
            'edge_index': edge_index,
            'num_nodes': n_atoms
        }

    @classmethod
    def load_pretrained(cls, model_path: str, device: Optional[str] = None):
        """
        加载预训练模型

        Parameters
        ----------
        model_path : str
            模型文件路径
        device : str, optional
            计算设备

        Returns
        -------
        EPCPredictor
            加载了预训练权重的预测器
        """
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'

        # 创建模型
        model = EPCGNN()

        try:
            # 加载权重
            state_dict = torch.load(model_path, map_location=device)
            model.load_state_dict(state_dict)
            print(f"成功加载预训练模型: {model_path}")

        except Exception as e:
            warnings.warn(f"无法加载模型: {str(e)}，使用随机初始化的模型")

        return cls(model=model, device=device)

    def save_model(self, save_path: str):
        """
        保存模型权重

        Parameters
        ----------
        save_path : str
            保存路径
        """
        torch.save(self.model.state_dict(), save_path)
        print(f"模型已保存到: {save_path}")

    def get_model_summary(self) -> str:
        """
        获取模型摘要信息

        Returns
        -------
        str
            模型结构和参数数量
        """
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)

        summary = f"""
        模型类型: {self.model.__class__.__name__}
        设备: {self.device}
        总参数量: {total_params:,}
        可训练参数: {trainable_params:,}
        """

        return summary
