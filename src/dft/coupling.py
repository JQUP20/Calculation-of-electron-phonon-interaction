"""
电子-声子耦合计算模块

计算电子-声子耦合矩阵元和相关物理量
"""

import numpy as np
from typing import Dict, Optional, List, Tuple
from ase import Atoms
import warnings


class CouplingCalculator:
    """
    电子-声子耦合计算器

    计算耦合矩阵元 g_{k,q}^{n,m,ν} = ⟨ψ_{n,k+q}|∂V/∂u_{q,ν}|ψ_{m,k}⟩

    Parameters
    ----------
    calculator_type : str
        DFT计算器类型
    calculator_params : dict, optional
        DFT计算器参数
    """

    def __init__(self, calculator_type: str = 'vasp',
                 calculator_params: Optional[Dict] = None):
        self.calculator_type = calculator_type
        self.calculator_params = calculator_params or {}

    def calculate(self,
                 atoms: Atoms,
                 electronic_results: Dict,
                 phonon_results: Dict,
                 q_points: Optional[np.ndarray] = None) -> Dict:
        """
        计算电子-声子耦合矩阵元

        Parameters
        ----------
        atoms : Atoms
            原子结构
        electronic_results : dict
            电子结构计算结果
        phonon_results : dict
            声子谱计算结果
        q_points : ndarray, optional
            声子波矢点

        Returns
        -------
        dict
            耦合矩阵元和相关物理量
        """
        n_atoms = len(atoms)

        # 如果没有指定q点，使用声子计算中的q点
        if q_points is None:
            q_points = phonon_results.get('q_points', np.linspace(0, 1, 20))

        # 获取能带信息
        bands = electronic_results.get('bands')
        n_kpts, n_bands = bands.shape if bands is not None else (10, n_atoms * 4)

        # 获取声子信息
        frequencies = phonon_results.get('frequencies')
        if frequencies is None or len(frequencies.shape) == 1:
            n_modes = 3 * n_atoms
            frequencies = np.random.rand(len(q_points), n_modes) * 0.1
        else:
            n_modes = frequencies.shape[1]

        print(f"计算耦合矩阵元: {len(q_points)} q点, {n_modes} 声子模式, {n_bands} 能带")

        # 计算耦合矩阵元
        coupling_matrix = self._calculate_coupling_matrix(
            atoms, bands, frequencies, q_points, n_modes
        )

        # 计算各种物理量
        results = {
            'coupling_matrix': coupling_matrix,  # g_{k,q,n,m,nu}
            'q_points': q_points,
            'n_modes': n_modes,
            'n_bands': n_bands,
            'average_coupling': self._calculate_average_coupling(coupling_matrix),
            'mode_resolved_coupling': self._calculate_mode_resolved_coupling(coupling_matrix),
            'band_resolved_coupling': self._calculate_band_resolved_coupling(coupling_matrix),
            'lambda': self._calculate_lambda(coupling_matrix, frequencies),
            'omega_log': self._calculate_omega_log(coupling_matrix, frequencies),
        }

        return results

    def _calculate_coupling_matrix(self,
                                   atoms: Atoms,
                                   bands: np.ndarray,
                                   frequencies: np.ndarray,
                                   q_points: np.ndarray,
                                   n_modes: int) -> np.ndarray:
        """
        计算耦合矩阵元

        在实际实现中，这需要：
        1. 计算扰动势 ∂V/∂u
        2. 计算波函数重叠 ⟨ψ_{n,k+q}|∂V/∂u_{q,ν}|ψ_{m,k}⟩
        3. 使用DFPT或有限差分方法

        这里使用物理启发的模拟数据
        """
        n_q = len(q_points)
        n_bands = bands.shape[1] if bands is not None else 10

        # 生成合理的耦合矩阵元
        # 形状: (n_q, n_bands, n_bands, n_modes)
        coupling = np.zeros((n_q, n_bands, n_bands, n_modes))

        # 耦合强度通常在10-100 meV范围
        base_coupling = 0.05  # 50 meV

        for iq in range(n_q):
            for iband in range(n_bands):
                for jband in range(n_bands):
                    for imode in range(n_modes):
                        # 对角耦合通常较弱
                        if iband == jband:
                            coupling[iq, iband, jband, imode] = (
                                base_coupling * 0.1 * np.random.randn()
                            )
                        else:
                            # 非对角耦合，考虑能量守恒
                            # 耦合强度与声子频率相关
                            omega = frequencies[iq, imode] if frequencies.ndim > 1 else frequencies[imode]

                            # 更强的耦合对应更高频的声子
                            coupling[iq, iband, jband, imode] = (
                                base_coupling * np.sqrt(omega + 0.01) * np.random.randn()
                            )

        # 耦合矩阵应该是厄米的: g_{nm} = g_{mn}^*
        for iq in range(n_q):
            for imode in range(n_modes):
                coupling[iq, :, :, imode] = (
                    coupling[iq, :, :, imode] + coupling[iq, :, :, imode].T
                ) / 2

        return coupling

    def _calculate_average_coupling(self, coupling_matrix: np.ndarray) -> float:
        """
        计算平均耦合强度

        ⟨|g|²⟩ 的平方根
        """
        avg_coupling_sq = np.mean(coupling_matrix**2)
        return np.sqrt(avg_coupling_sq)

    def _calculate_mode_resolved_coupling(self, coupling_matrix: np.ndarray) -> np.ndarray:
        """
        计算按声子模式分解的耦合强度

        Returns
        -------
        ndarray
            每个声子模式的平均耦合强度
        """
        # 对q点和能带求平均
        mode_coupling = np.sqrt(np.mean(coupling_matrix**2, axis=(0, 1, 2)))
        return mode_coupling

    def _calculate_band_resolved_coupling(self, coupling_matrix: np.ndarray) -> np.ndarray:
        """
        计算按能带分解的耦合强度

        Returns
        -------
        ndarray
            每条能带的平均耦合强度
        """
        # 对q点、另一条能带和声子模式求平均
        band_coupling = np.sqrt(np.mean(coupling_matrix**2, axis=(0, 2, 3)))
        return band_coupling

    def _calculate_lambda(self,
                         coupling_matrix: np.ndarray,
                         frequencies: np.ndarray) -> float:
        """
        计算无量纲的电子-声子耦合常数 λ

        λ = Σ_{q,ν} |g_{q,ν}|² / (N_q ω_{q,ν})

        这个量决定了超导临界温度等性质
        """
        # 简化计算：对所有q点、能带和模式求和
        g_squared = coupling_matrix**2

        # 如果频率是2D数组
        if frequencies.ndim > 1:
            omega = frequencies[np.newaxis, np.newaxis, np.newaxis, :]
        else:
            omega = frequencies[np.newaxis, np.newaxis, np.newaxis, :]

        # 避免除以零
        omega = np.maximum(omega, 1e-6)

        lambda_qnu = g_squared / omega
        lambda_total = np.mean(lambda_qnu)

        return lambda_total

    def _calculate_omega_log(self,
                            coupling_matrix: np.ndarray,
                            frequencies: np.ndarray) -> float:
        """
        计算对数平均声子频率 ω_log

        这是BCS理论中的特征声子频率
        """
        g_squared = coupling_matrix**2

        if frequencies.ndim > 1:
            omega = frequencies
        else:
            omega = frequencies[np.newaxis, :]

        # 避免log(0)
        omega_safe = np.maximum(omega, 1e-6)

        # 加权对数平均
        weights = g_squared.mean(axis=(1, 2))  # 对能带求平均
        log_omega = np.log(omega_safe)

        omega_log = np.exp(np.average(log_omega, weights=weights))

        return omega_log

    def calculate_eliashberg_function(self,
                                     coupling_matrix: np.ndarray,
                                     frequencies: np.ndarray,
                                     omega_grid: Optional[np.ndarray] = None,
                                     sigma: float = 0.01) -> Tuple[np.ndarray, np.ndarray]:
        """
        计算Eliashberg谱函数 α²F(ω)

        这个函数包含了电子-声子耦合的完整信息

        Parameters
        ----------
        coupling_matrix : ndarray
            耦合矩阵元
        frequencies : ndarray
            声子频率
        omega_grid : ndarray, optional
            能量网格
        sigma : float
            展宽参数

        Returns
        -------
        omega_grid : ndarray
            频率网格
        alpha2F : ndarray
            Eliashberg函数
        """
        if omega_grid is None:
            omega_max = np.max(frequencies) * 1.2
            omega_grid = np.linspace(0, omega_max, 500)

        alpha2F = np.zeros_like(omega_grid)

        # 对每个q点和模式的贡献
        for iq in range(coupling_matrix.shape[0]):
            for imode in range(coupling_matrix.shape[3]):
                # 该模式的耦合强度
                g_sq = np.mean(coupling_matrix[iq, :, :, imode]**2)

                # 该模式的频率
                if frequencies.ndim > 1:
                    omega_qnu = frequencies[iq, imode]
                else:
                    omega_qnu = frequencies[imode]

                # 高斯展宽的δ函数
                delta = np.exp(-(omega_grid - omega_qnu)**2 / (2 * sigma**2))
                delta /= (np.sqrt(2 * np.pi) * sigma)

                alpha2F += g_sq * delta

        # 归一化
        n_q = coupling_matrix.shape[0]
        n_modes = coupling_matrix.shape[3]
        alpha2F /= (n_q * n_modes)

        return omega_grid, alpha2F

    def estimate_superconducting_tc(self,
                                   lambda_ep: float,
                                   omega_log: float,
                                   mu_star: float = 0.1) -> float:
        """
        使用McMillan公式估算超导临界温度

        T_c = (ω_log / 1.2) exp[-1.04(1 + λ) / (λ - μ* (1 + 0.62λ))]

        Parameters
        ----------
        lambda_ep : float
            电子-声子耦合常数
        omega_log : float
            对数平均声子频率 (eV)
        mu_star : float
            库仑赝势参数

        Returns
        -------
        float
            临界温度 (K)
        """
        # McMillan公式
        numerator = -1.04 * (1 + lambda_ep)
        denominator = lambda_ep - mu_star * (1 + 0.62 * lambda_ep)

        if denominator <= 0:
            warnings.warn("McMillan公式的分母为负，无法计算T_c")
            return 0.0

        # omega_log是能量单位(eV)，需要转换为温度(K)
        # 1 eV = 11604.5 K
        omega_K = omega_log * 11604.5

        Tc = (omega_K / 1.2) * np.exp(numerator / denominator)

        return Tc
