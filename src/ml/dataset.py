"""
数据集处理模块

用于加载和预处理电子-声子耦合数据
"""

import torch
from torch.utils.data import Dataset
import numpy as np
from typing import List, Dict, Tuple, Optional
from ase import Atoms
from ase.io import read
import os
import json


class EPCDataset(Dataset):
    """
    电子-声子耦合数据集

    Parameters
    ----------
    structures : list of Atoms
        原子结构列表
    targets : array-like
        目标值（耦合强度）
    cutoff : float
        构建图时的截断半径
    transform : callable, optional
        数据增强函数
    """

    def __init__(self,
                 structures: List[Atoms],
                 targets: np.ndarray,
                 cutoff: float = 5.0,
                 transform=None):
        self.structures = structures
        self.targets = np.array(targets).astype(np.float32)
        self.cutoff = cutoff
        self.transform = transform

        assert len(structures) == len(targets), "结构和目标数量必须相同"

    def __len__(self):
        return len(self.structures)

    def __getitem__(self, idx):
        atoms = self.structures[idx]
        target = self.targets[idx]

        # 转换为图表示
        graph_data = self._atoms_to_graph(atoms)

        # 应用数据增强
        if self.transform:
            graph_data = self.transform(graph_data)

        return graph_data, target

    def _atoms_to_graph(self, atoms: Atoms) -> Dict:
        """将原子结构转换为图"""
        from ase.neighborlist import neighbor_list

        n_atoms = len(atoms)

        # 节点特征
        atomic_numbers = atoms.get_atomic_numbers()
        max_z = 92

        node_features = np.zeros((n_atoms, max_z))
        for i, z in enumerate(atomic_numbers):
            if z <= max_z:
                node_features[i, z - 1] = 1.0

        # 边
        try:
            i_list, j_list, d_list = neighbor_list('ijd', atoms, self.cutoff)
            mask = i_list != j_list
            edge_index = np.stack([i_list[mask], j_list[mask]], axis=0)
        except:
            # 全连接图
            edge_index = np.array([[i, j] for i in range(n_atoms) for j in range(n_atoms) if i != j]).T

        return {
            'x': torch.FloatTensor(node_features),
            'edge_index': torch.LongTensor(edge_index),
            'num_nodes': n_atoms
        }

    @classmethod
    def from_files(cls,
                   structure_dir: str,
                   target_file: str,
                   cutoff: float = 5.0):
        """
        从文件加载数据集

        Parameters
        ----------
        structure_dir : str
            包含结构文件的目录
        target_file : str
            包含目标值的文件（JSON或NPY格式）
        cutoff : float
            截断半径

        Returns
        -------
        EPCDataset
        """
        # 读取结构文件
        structures = []
        structure_files = sorted([f for f in os.listdir(structure_dir)
                                 if f.endswith(('.cif', '.vasp', '.xyz', '.pdb'))])

        for sfile in structure_files:
            path = os.path.join(structure_dir, sfile)
            atoms = read(path)
            structures.append(atoms)

        # 读取目标值
        if target_file.endswith('.json'):
            with open(target_file, 'r') as f:
                targets = json.load(f)
        elif target_file.endswith('.npy'):
            targets = np.load(target_file)
        else:
            targets = np.loadtxt(target_file)

        return cls(structures, targets, cutoff)


class MaterialGraphDataset:
    """
    材料图数据集管理器

    用于创建、保存和加载大规模材料数据集

    Parameters
    ----------
    data_dir : str
        数据目录
    """

    def __init__(self, data_dir: str):
        self.data_dir = data_dir
        os.makedirs(data_dir, exist_ok=True)

    def create_dataset(self,
                      structures: List[Atoms],
                      targets: np.ndarray,
                      metadata: Optional[Dict] = None) -> str:
        """
        创建并保存数据集

        Parameters
        ----------
        structures : list of Atoms
            原子结构列表
        targets : ndarray
            目标值
        metadata : dict, optional
            元数据

        Returns
        -------
        str
            数据集路径
        """
        # 保存结构
        structures_dir = os.path.join(self.data_dir, 'structures')
        os.makedirs(structures_dir, exist_ok=True)

        for i, atoms in enumerate(structures):
            from ase.io import write
            write(os.path.join(structures_dir, f'structure_{i:06d}.cif'), atoms)

        # 保存目标值
        targets_file = os.path.join(self.data_dir, 'targets.npy')
        np.save(targets_file, targets)

        # 保存元数据
        if metadata is not None:
            metadata_file = os.path.join(self.data_dir, 'metadata.json')
            with open(metadata_file, 'w') as f:
                json.dump(metadata, f, indent=2)

        print(f"数据集已保存到: {self.data_dir}")
        print(f"  - 结构数量: {len(structures)}")
        print(f"  - 目标值范围: [{np.min(targets):.4f}, {np.max(targets):.4f}]")

        return self.data_dir

    def load_dataset(self, cutoff: float = 5.0) -> EPCDataset:
        """
        加载数据集

        Parameters
        ----------
        cutoff : float
            截断半径

        Returns
        -------
        EPCDataset
        """
        structures_dir = os.path.join(self.data_dir, 'structures')
        targets_file = os.path.join(self.data_dir, 'targets.npy')

        return EPCDataset.from_files(structures_dir, targets_file, cutoff)

    def split_dataset(self,
                     dataset: EPCDataset,
                     train_ratio: float = 0.8,
                     val_ratio: float = 0.1,
                     random_seed: int = 42) -> Tuple[EPCDataset, EPCDataset, EPCDataset]:
        """
        分割数据集为训练集、验证集和测试集

        Parameters
        ----------
        dataset : EPCDataset
            完整数据集
        train_ratio : float
            训练集比例
        val_ratio : float
            验证集比例
        random_seed : int
            随机种子

        Returns
        -------
        train_dataset, val_dataset, test_dataset
        """
        np.random.seed(random_seed)

        n_total = len(dataset)
        indices = np.random.permutation(n_total)

        n_train = int(n_total * train_ratio)
        n_val = int(n_total * val_ratio)

        train_indices = indices[:n_train]
        val_indices = indices[n_train:n_train + n_val]
        test_indices = indices[n_train + n_val:]

        # 创建子数据集
        train_dataset = EPCDataset(
            [dataset.structures[i] for i in train_indices],
            dataset.targets[train_indices],
            dataset.cutoff
        )

        val_dataset = EPCDataset(
            [dataset.structures[i] for i in val_indices],
            dataset.targets[val_indices],
            dataset.cutoff
        )

        test_dataset = EPCDataset(
            [dataset.structures[i] for i in test_indices],
            dataset.targets[test_indices],
            dataset.cutoff
        )

        print(f"数据集分割:")
        print(f"  - 训练集: {len(train_dataset)} 样本")
        print(f"  - 验证集: {len(val_dataset)} 样本")
        print(f"  - 测试集: {len(test_dataset)} 样本")

        return train_dataset, val_dataset, test_dataset

    def generate_synthetic_dataset(self,
                                   n_samples: int = 1000,
                                   elements: List[str] = ['Si', 'C', 'Ge', 'GaN'],
                                   seed: int = 42) -> EPCDataset:
        """
        生成合成数据集用于演示和测试

        Parameters
        ----------
        n_samples : int
            样本数量
        elements : list of str
            包含的元素类型
        seed : int
            随机种子

        Returns
        -------
        EPCDataset
        """
        from ase.build import bulk
        import random

        np.random.seed(seed)
        random.seed(seed)

        structures = []
        targets = []

        lattice_types = ['diamond', 'fcc', 'bcc', 'hcp']

        for i in range(n_samples):
            # 随机选择元素和晶格类型
            element = random.choice(elements)
            lattice = random.choice(lattice_types)

            try:
                # 创建晶体结构
                a = np.random.uniform(3.0, 6.0)  # 晶格常数
                atoms = bulk(element, lattice, a=a)

                # 生成目标值（基于经验规则的模拟数据）
                # 电子-声子耦合强度与原子质量和晶格常数相关
                mass = atoms.get_masses()[0]
                coupling = 0.05 + 0.02 * np.log(mass) + 0.01 * np.random.randn()
                coupling = max(0.01, coupling)  # 确保为正

                structures.append(atoms)
                targets.append(coupling)

            except:
                continue

        targets = np.array(targets)

        print(f"生成了 {len(structures)} 个合成样本")

        return EPCDataset(structures, targets, cutoff=5.0)
