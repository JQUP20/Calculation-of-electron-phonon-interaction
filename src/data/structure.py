"""
原子结构处理模块

提供结构文件读写、转换和分析功能
"""

import numpy as np
from typing import List, Dict, Tuple, Optional
from ase import Atoms
from ase.io import read, write
import warnings


class StructureProcessor:
    """
    原子结构处理器

    提供结构分析、转换和预处理功能
    """

    @staticmethod
    def load_structure(file_path: str, format: Optional[str] = None) -> Atoms:
        """
        加载原子结构

        Parameters
        ----------
        file_path : str
            结构文件路径
        format : str, optional
            文件格式 (cif, vasp, xyz, pdb等)

        Returns
        -------
        Atoms
            原子结构对象
        """
        try:
            atoms = read(file_path, format=format)
            print(f"成功加载结构: {file_path}")
            print(f"  原子数: {len(atoms)}")
            print(f"  化学式: {atoms.get_chemical_formula()}")
            return atoms
        except Exception as e:
            raise IOError(f"无法加载结构文件 {file_path}: {str(e)}")

    @staticmethod
    def save_structure(atoms: Atoms, file_path: str, format: Optional[str] = None):
        """
        保存原子结构

        Parameters
        ----------
        atoms : Atoms
            原子结构对象
        file_path : str
            输出文件路径
        format : str, optional
            文件格式
        """
        try:
            write(file_path, atoms, format=format)
            print(f"结构已保存到: {file_path}")
        except Exception as e:
            raise IOError(f"无法保存结构文件 {file_path}: {str(e)}")

    @staticmethod
    def create_supercell(atoms: Atoms, size: Tuple[int, int, int]) -> Atoms:
        """
        创建超胞

        Parameters
        ----------
        atoms : Atoms
            原始原子结构
        size : tuple
            超胞尺寸 (nx, ny, nz)

        Returns
        -------
        Atoms
            超胞结构
        """
        supercell = atoms * size
        print(f"创建超胞: {size}")
        print(f"  原子数: {len(atoms)} -> {len(supercell)}")
        return supercell

    @staticmethod
    def get_structure_info(atoms: Atoms) -> Dict:
        """
        获取结构信息

        Parameters
        ----------
        atoms : Atoms
            原子结构

        Returns
        -------
        dict
            包含结构信息的字典
        """
        from ase.geometry import get_distances

        info = {
            'n_atoms': len(atoms),
            'formula': atoms.get_chemical_formula(),
            'composition': dict(zip(*np.unique(atoms.get_chemical_symbols(), return_counts=True))),
            'volume': atoms.get_volume(),
            'density': atoms.get_masses().sum() / atoms.get_volume() * 1.66054,  # g/cm³
            'cell_parameters': {
                'a': atoms.cell.lengths()[0],
                'b': atoms.cell.lengths()[1],
                'c': atoms.cell.lengths()[2],
                'alpha': atoms.cell.angles()[0],
                'beta': atoms.cell.angles()[1],
                'gamma': atoms.cell.angles()[2]
            }
        }

        return info

    @staticmethod
    def analyze_symmetry(atoms: Atoms) -> Dict:
        """
        分析晶体对称性

        Parameters
        ----------
        atoms : Atoms
            原子结构

        Returns
        -------
        dict
            对称性信息
        """
        try:
            import spglib

            cell = (atoms.cell, atoms.get_scaled_positions(), atoms.get_atomic_numbers())
            dataset = spglib.get_symmetry_dataset(cell, symprec=1e-5)

            symmetry_info = {
                'space_group': dataset['international'],
                'space_group_number': dataset['number'],
                'hall_symbol': dataset['hall'],
                'point_group': dataset['pointgroup'],
                'n_operations': len(dataset['rotations']),
            }

            print(f"对称性分析:")
            print(f"  空间群: {symmetry_info['space_group']} (No. {symmetry_info['space_group_number']})")
            print(f"  点群: {symmetry_info['point_group']}")

            return symmetry_info

        except ImportError:
            warnings.warn("spglib未安装，无法分析对称性")
            return {}
        except Exception as e:
            warnings.warn(f"对称性分析失败: {str(e)}")
            return {}

    @staticmethod
    def calculate_nearest_neighbor_distances(atoms: Atoms, n_neighbors: int = 3) -> Dict:
        """
        计算最近邻距离

        Parameters
        ----------
        atoms : Atoms
            原子结构
        n_neighbors : int
            考虑的最近邻数量

        Returns
        -------
        dict
            最近邻距离信息
        """
        from ase.neighborlist import neighbor_list

        # 使用较大的截断半径以确保找到足够的邻居
        cutoff = 10.0
        i_list, j_list, d_list = neighbor_list('ijd', atoms, cutoff)

        # 对每个原子找最近邻
        nn_distances = {}

        for i in range(len(atoms)):
            mask = i_list == i
            distances = d_list[mask]

            if len(distances) > 0:
                distances = np.sort(distances)[:n_neighbors]
                nn_distances[i] = distances.tolist()

        avg_nn = np.mean([d[0] for d in nn_distances.values() if len(d) > 0])

        return {
            'nearest_neighbor_distances': nn_distances,
            'average_nearest_neighbor': avg_nn
        }

    @staticmethod
    def standardize_structure(atoms: Atoms) -> Atoms:
        """
        标准化晶体结构

        将结构转换为标准的晶胞表示

        Parameters
        ----------
        atoms : Atoms
            原子结构

        Returns
        -------
        Atoms
            标准化后的结构
        """
        try:
            import spglib

            cell = (atoms.cell, atoms.get_scaled_positions(), atoms.get_atomic_numbers())
            standardized = spglib.standardize_cell(cell, to_primitive=False, symprec=1e-5)

            if standardized is not None:
                lattice, scaled_positions, numbers = standardized
                std_atoms = Atoms(
                    numbers=numbers,
                    scaled_positions=scaled_positions,
                    cell=lattice,
                    pbc=True
                )
                print("结构已标准化")
                return std_atoms
            else:
                warnings.warn("无法标准化结构，返回原始结构")
                return atoms

        except ImportError:
            warnings.warn("spglib未安装，无法标准化结构")
            return atoms

    @staticmethod
    def get_primitive_cell(atoms: Atoms) -> Atoms:
        """
        获取原胞

        Parameters
        ----------
        atoms : Atoms
            原子结构

        Returns
        -------
        Atoms
            原胞结构
        """
        try:
            import spglib

            cell = (atoms.cell, atoms.get_scaled_positions(), atoms.get_atomic_numbers())
            primitive = spglib.find_primitive(cell, symprec=1e-5)

            if primitive is not None:
                lattice, scaled_positions, numbers = primitive
                prim_atoms = Atoms(
                    numbers=numbers,
                    scaled_positions=scaled_positions,
                    cell=lattice,
                    pbc=True
                )
                print(f"原胞: {len(atoms)} -> {len(prim_atoms)} 原子")
                return prim_atoms
            else:
                warnings.warn("无法找到原胞，返回原始结构")
                return atoms

        except ImportError:
            warnings.warn("spglib未安装，无法获取原胞")
            return atoms

    @staticmethod
    def compute_structure_fingerprint(atoms: Atoms) -> np.ndarray:
        """
        计算结构指纹（用于机器学习特征）

        基于径向分布函数(RDF)和角度分布函数(ADF)

        Parameters
        ----------
        atoms : Atoms
            原子结构

        Returns
        -------
        ndarray
            结构指纹向量
        """
        # 计算径向分布函数
        rdf = StructureProcessor._compute_rdf(atoms, r_max=10.0, n_bins=100)

        # 计算元素组成特征
        elements = atoms.get_atomic_numbers()
        element_counts = np.bincount(elements, minlength=100)
        element_features = element_counts[:20] / len(atoms)  # 归一化，只取前20个元素

        # 计算晶胞参数特征
        cell_params = np.array([
            atoms.cell.lengths()[0],
            atoms.cell.lengths()[1],
            atoms.cell.lengths()[2],
            atoms.cell.angles()[0],
            atoms.cell.angles()[1],
            atoms.cell.angles()[2],
            atoms.get_volume() / len(atoms)  # 每原子体积
        ])

        # 合并所有特征
        fingerprint = np.concatenate([rdf, element_features, cell_params])

        return fingerprint

    @staticmethod
    def _compute_rdf(atoms: Atoms, r_max: float = 10.0, n_bins: int = 100) -> np.ndarray:
        """计算径向分布函数"""
        from ase.geometry import get_distances

        positions = atoms.get_positions()
        cell = atoms.get_cell()
        pbc = atoms.get_pbc()

        # 计算所有原子对之间的距离
        D, D_len = get_distances(positions, cell=cell, pbc=pbc)

        # 展平距离矩阵（不包括对角线）
        distances = D_len[np.triu_indices_from(D_len, k=1)]

        # 计算直方图
        hist, bin_edges = np.histogram(distances, bins=n_bins, range=(0, r_max))

        # 归一化
        rdf = hist / (len(atoms) * (len(atoms) - 1) / 2)

        return rdf
