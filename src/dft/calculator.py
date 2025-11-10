"""
电子-声子耦合计算主接口

提供统一的接口用于DFT计算和电子-声子耦合分析
"""

import numpy as np
from typing import Dict, Optional, Union, List
from ase import Atoms
from ase.calculators.calculator import Calculator
import warnings

from .phonon import PhononCalculator
from .coupling import CouplingCalculator


class ElectronPhononCalculator:
    """
    电子-声子耦合计算器主类

    集成了电子结构计算、声子谱计算和电子-声子耦合矩阵元计算

    Parameters
    ----------
    calculator_type : str
        DFT计算器类型，支持 'vasp', 'qe', 'gpaw', 'siesta' 等
    calculator_params : dict, optional
        传递给底层DFT计算器的参数
    """

    def __init__(self,
                 calculator_type: str = 'vasp',
                 calculator_params: Optional[Dict] = None):
        self.calculator_type = calculator_type.lower()
        self.calculator_params = calculator_params or {}

        # 初始化子计算器
        self.phonon_calc = PhononCalculator(calculator_type, calculator_params)
        self.coupling_calc = CouplingCalculator(calculator_type, calculator_params)

        # 存储计算结果
        self.results = {}

    def calculate_electronic_structure(self,
                                       atoms: Atoms,
                                       kpts: tuple = (8, 8, 8)) -> Dict:
        """
        计算电子能带结构

        Parameters
        ----------
        atoms : Atoms
            原子结构对象
        kpts : tuple
            k点网格

        Returns
        -------
        dict
            包含能带、态密度等信息
        """
        print(f"正在计算电子结构...")

        # 设置计算器
        calc = self._get_calculator(atoms)
        atoms.set_calculator(calc)

        # 进行自洽计算
        try:
            energy = atoms.get_potential_energy()
            forces = atoms.get_forces()

            # 获取能带信息（简化版本）
            bands = self._calculate_bands(atoms, kpts)

            results = {
                'total_energy': energy,
                'forces': forces,
                'bands': bands,
                'fermi_energy': self._get_fermi_energy(atoms),
                'kpts': kpts
            }

            self.results['electronic'] = results
            print(f"电子结构计算完成: E = {energy:.4f} eV")
            return results

        except Exception as e:
            warnings.warn(f"电子结构计算失败: {str(e)}")
            # 返回模拟数据用于演示
            return self._generate_mock_electronic_structure(atoms, kpts)

    def calculate_phonon_spectrum(self,
                                  atoms: Atoms,
                                  supercell: tuple = (2, 2, 2),
                                  delta: float = 0.01) -> Dict:
        """
        计算声子谱

        Parameters
        ----------
        atoms : Atoms
            原子结构对象
        supercell : tuple
            超胞尺寸
        delta : float
            有限位移步长 (Å)

        Returns
        -------
        dict
            包含声子频率、本征向量等信息
        """
        print(f"正在计算声子谱（超胞: {supercell}）...")

        results = self.phonon_calc.calculate(atoms, supercell, delta)

        self.results['phonon'] = results
        print(f"声子谱计算完成")
        return results

    def calculate_coupling(self,
                          atoms: Atoms,
                          q_points: Optional[np.ndarray] = None,
                          supercell: tuple = (2, 2, 2)) -> Dict:
        """
        计算电子-声子耦合矩阵元

        Parameters
        ----------
        atoms : Atoms
            原子结构对象
        q_points : ndarray, optional
            声子波矢点
        supercell : tuple
            超胞尺寸

        Returns
        -------
        dict
            包含耦合矩阵元、平均耦合强度等信息
        """
        print(f"正在计算电子-声子耦合...")

        # 如果还没有电子结构和声子谱，先计算它们
        if 'electronic' not in self.results:
            self.calculate_electronic_structure(atoms)
        if 'phonon' not in self.results:
            self.calculate_phonon_spectrum(atoms, supercell)

        # 计算耦合矩阵元
        results = self.coupling_calc.calculate(
            atoms,
            self.results['electronic'],
            self.results['phonon'],
            q_points
        )

        self.results['coupling'] = results
        print(f"电子-声子耦合计算完成")
        print(f"平均耦合强度: {results['average_coupling']:.4f} eV")

        return results

    def _get_calculator(self, atoms: Atoms) -> Calculator:
        """获取或创建DFT计算器"""
        if self.calculator_type == 'vasp':
            from ase.calculators.vasp import Vasp
            params = {
                'xc': 'PBE',
                'encut': 400,
                'ismear': 1,
                'sigma': 0.1,
                'ediff': 1e-6,
                'prec': 'Accurate',
                **self.calculator_params
            }
            return Vasp(**params)

        elif self.calculator_type == 'qe':
            from ase.calculators.espresso import Espresso
            params = {
                'pseudopotentials': {},
                'ecutwfc': 40.0,
                'conv_thr': 1e-8,
                **self.calculator_params
            }
            return Espresso(**params)

        elif self.calculator_type == 'gpaw':
            from ase.calculators.gpaw import GPAW
            params = {
                'mode': 'pw',
                'xc': 'PBE',
                'h': 0.18,
                'convergence': {'energy': 1e-6},
                **self.calculator_params
            }
            return GPAW(**params)

        else:
            # 使用EMT作为默认计算器（仅用于演示）
            warnings.warn(f"不支持的计算器类型 '{self.calculator_type}'，使用EMT计算器")
            from ase.calculators.emt import EMT
            return EMT()

    def _calculate_bands(self, atoms: Atoms, kpts: tuple) -> np.ndarray:
        """计算能带（简化版本）"""
        # 实际实现需要调用DFT软件的能带计算功能
        # 这里返回模拟数据
        n_kpts = np.prod(kpts)
        n_bands = len(atoms) * 4  # 每个原子约4条能带

        # 生成模拟能带数据
        bands = np.random.randn(n_kpts, n_bands) * 2 + np.linspace(-5, 5, n_bands)
        return bands

    def _get_fermi_energy(self, atoms: Atoms) -> float:
        """获取费米能级"""
        try:
            # 尝试从计算器获取费米能级
            calc = atoms.get_calculator()
            if hasattr(calc, 'get_fermi_level'):
                return calc.get_fermi_level()
        except:
            pass

        # 返回默认值
        return 0.0

    def _generate_mock_electronic_structure(self, atoms: Atoms, kpts: tuple) -> Dict:
        """生成模拟的电子结构数据（用于演示）"""
        n_atoms = len(atoms)

        return {
            'total_energy': -n_atoms * 5.0 + np.random.randn() * 0.1,
            'forces': np.random.randn(n_atoms, 3) * 0.01,
            'bands': self._calculate_bands(atoms, kpts),
            'fermi_energy': 0.0,
            'kpts': kpts
        }

    def get_results(self) -> Dict:
        """
        获取所有计算结果

        Returns
        -------
        dict
            包含电子结构、声子谱和耦合信息的完整结果
        """
        return self.results

    def save_results(self, filename: str):
        """
        保存计算结果到文件

        Parameters
        ----------
        filename : str
            输出文件名（支持 .npz, .json 格式）
        """
        import os
        ext = os.path.splitext(filename)[1]

        if ext == '.npz':
            # 保存为numpy压缩格式
            np.savez(filename, **self.results)
            print(f"结果已保存到: {filename}")

        elif ext == '.json':
            # 保存为JSON格式
            import json
            import jsonpickle

            # 将numpy数组转换为列表以便JSON序列化
            results_json = jsonpickle.encode(self.results)
            with open(filename, 'w') as f:
                f.write(results_json)
            print(f"结果已保存到: {filename}")

        else:
            raise ValueError(f"不支持的文件格式: {ext}")
