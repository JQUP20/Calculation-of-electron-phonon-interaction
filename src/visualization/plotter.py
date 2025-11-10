"""
可视化绘图工具

提供各种图表绘制功能
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from typing import Dict, Optional, List, Tuple
import warnings


class EPCPlotter:
    """
    电子-声子耦合可视化工具

    Parameters
    ----------
    results : dict
        计算结果字典
    style : str, optional
        绘图风格
    """

    def __init__(self, results: Optional[Dict] = None, style: str = 'seaborn-v0_8'):
        self.results = results or {}

        # 设置绘图风格
        try:
            plt.style.use(style)
        except:
            pass  # 如果风格不可用，使用默认

        # 设置中文字体
        plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False

    def plot_phonon_spectrum(self,
                            phonon_results: Optional[Dict] = None,
                            save_path: Optional[str] = None,
                            show: bool = False):
        """
        绘制声子谱

        Parameters
        ----------
        phonon_results : dict, optional
            声子计算结果，如果为None则使用初始化时的结果
        save_path : str, optional
            保存路径
        show : bool
            是否显示图形
        """
        if phonon_results is None:
            phonon_results = self.results.get('phonon', {})

        if not phonon_results:
            warnings.warn("没有可用的声子数据")
            return

        frequencies = phonon_results.get('frequencies')
        q_points = phonon_results.get('q_points')

        if frequencies is None or q_points is None:
            warnings.warn("声子数据不完整")
            return

        fig, ax = plt.subplots(figsize=(10, 6))

        # 绘制声子色散
        if frequencies.ndim == 2:
            for mode in range(frequencies.shape[1]):
                ax.plot(q_points, frequencies[:, mode] * 1000, 'b-', alpha=0.7, linewidth=1.5)
        else:
            ax.plot(q_points, frequencies * 1000, 'b-', linewidth=2)

        ax.set_xlabel('Wave vector q', fontsize=12)
        ax.set_ylabel('Frequency (meV)', fontsize=12)
        ax.set_title('Phonon Dispersion', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.axhline(y=0, color='k', linestyle='--', linewidth=0.5)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"声子谱已保存到: {save_path}")

        if show:
            plt.show()
        else:
            plt.close()

    def plot_phonon_dos(self,
                       phonon_results: Optional[Dict] = None,
                       save_path: Optional[str] = None,
                       show: bool = False):
        """
        绘制声子态密度

        Parameters
        ----------
        phonon_results : dict, optional
            声子计算结果
        save_path : str, optional
            保存路径
        show : bool
            是否显示图形
        """
        if phonon_results is None:
            phonon_results = self.results.get('phonon', {})

        dos_energies = phonon_results.get('dos_energies')
        dos = phonon_results.get('dos')

        if dos_energies is None or dos is None:
            warnings.warn("没有态密度数据")
            return

        fig, ax = plt.subplots(figsize=(8, 6))

        ax.fill_between(dos_energies * 1000, dos, alpha=0.5)
        ax.plot(dos_energies * 1000, dos, 'b-', linewidth=2)

        ax.set_xlabel('Frequency (meV)', fontsize=12)
        ax.set_ylabel('Density of States', fontsize=12)
        ax.set_title('Phonon Density of States', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"声子态密度已保存到: {save_path}")

        if show:
            plt.show()
        else:
            plt.close()

    def plot_band_structure(self,
                           electronic_results: Optional[Dict] = None,
                           save_path: Optional[str] = None,
                           show: bool = False):
        """
        绘制电子能带结构

        Parameters
        ----------
        electronic_results : dict, optional
            电子结构计算结果
        save_path : str, optional
            保存路径
        show : bool
            是否显示图形
        """
        if electronic_results is None:
            electronic_results = self.results.get('electronic', {})

        bands = electronic_results.get('bands')
        fermi_energy = electronic_results.get('fermi_energy', 0.0)

        if bands is None:
            warnings.warn("没有能带数据")
            return

        fig, ax = plt.subplots(figsize=(10, 6))

        # 绘制能带
        n_kpts, n_bands = bands.shape
        kpath = np.linspace(0, 1, n_kpts)

        for band_idx in range(n_bands):
            ax.plot(kpath, bands[:, band_idx] - fermi_energy, 'b-', alpha=0.5, linewidth=1)

        # 费米能级
        ax.axhline(y=0, color='r', linestyle='--', linewidth=2, label='Fermi Level')

        ax.set_xlabel('k-path', fontsize=12)
        ax.set_ylabel('Energy (eV)', fontsize=12)
        ax.set_title('Electronic Band Structure', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.legend()

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"能带结构已保存到: {save_path}")

        if show:
            plt.show()
        else:
            plt.close()

    def plot_epc_heatmap(self,
                        coupling_results: Optional[Dict] = None,
                        save_path: Optional[str] = None,
                        show: bool = False):
        """
        绘制电子-声子耦合强度热图

        Parameters
        ----------
        coupling_results : dict, optional
            耦合计算结果
        save_path : str, optional
            保存路径
        show : bool
            是否显示图形
        """
        if coupling_results is None:
            coupling_results = self.results.get('coupling', {})

        coupling_matrix = coupling_results.get('coupling_matrix')

        if coupling_matrix is None:
            warnings.warn("没有耦合矩阵数据")
            return

        # 计算每个模式的平均耦合强度
        if coupling_matrix.ndim == 4:
            # (n_q, n_bands, n_bands, n_modes)
            coupling_2d = np.mean(coupling_matrix**2, axis=(0, 1, 2))
            coupling_2d = np.sqrt(coupling_2d)
        else:
            coupling_2d = coupling_matrix

        fig, ax = plt.subplots(figsize=(10, 8))

        if coupling_2d.ndim == 1:
            # 1D数据，绘制柱状图
            ax.bar(range(len(coupling_2d)), coupling_2d * 1000, alpha=0.7)
            ax.set_xlabel('Phonon Mode', fontsize=12)
            ax.set_ylabel('Coupling Strength (meV)', fontsize=12)
            ax.set_title('Electron-Phonon Coupling by Mode', fontsize=14, fontweight='bold')
        else:
            # 2D数据，绘制热图
            im = ax.imshow(coupling_2d * 1000, cmap='hot', aspect='auto', origin='lower')
            cbar = plt.colorbar(im, ax=ax)
            cbar.set_label('Coupling Strength (meV)', fontsize=12)
            ax.set_xlabel('Phonon Mode', fontsize=12)
            ax.set_ylabel('q-point index', fontsize=12)
            ax.set_title('Electron-Phonon Coupling Heatmap', fontsize=14, fontweight='bold')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"耦合热图已保存到: {save_path}")

        if show:
            plt.show()
        else:
            plt.close()

    def plot_eliashberg_function(self,
                                 coupling_results: Optional[Dict] = None,
                                 save_path: Optional[str] = None,
                                 show: bool = False):
        """
        绘制Eliashberg谱函数

        Parameters
        ----------
        coupling_results : dict, optional
            耦合计算结果
        save_path : str, optional
            保存路径
        show : bool
            是否显示图形
        """
        if coupling_results is None:
            coupling_results = self.results.get('coupling', {})

        # 计算Eliashberg函数
        from ..dft.coupling import CouplingCalculator

        coupling_matrix = coupling_results.get('coupling_matrix')
        phonon_results = self.results.get('phonon', {})
        frequencies = phonon_results.get('frequencies')

        if coupling_matrix is None or frequencies is None:
            warnings.warn("数据不完整，无法计算Eliashberg函数")
            return

        calc = CouplingCalculator()
        omega_grid, alpha2F = calc.calculate_eliashberg_function(
            coupling_matrix, frequencies
        )

        fig, ax = plt.subplots(figsize=(10, 6))

        ax.fill_between(omega_grid * 1000, alpha2F, alpha=0.5, label='α²F(ω)')
        ax.plot(omega_grid * 1000, alpha2F, 'b-', linewidth=2)

        ax.set_xlabel('Frequency (meV)', fontsize=12)
        ax.set_ylabel('α²F(ω)', fontsize=12)
        ax.set_title('Eliashberg Spectral Function', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.legend()

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Eliashberg函数已保存到: {save_path}")

        if show:
            plt.show()
        else:
            plt.close()

    def plot_ml_predictions(self,
                           predictions: np.ndarray,
                           targets: np.ndarray,
                           save_path: Optional[str] = None,
                           show: bool = False):
        """
        绘制机器学习预测结果

        Parameters
        ----------
        predictions : ndarray
            预测值
        targets : ndarray
            真实值
        save_path : str, optional
            保存路径
        show : bool
            是否显示图形
        """
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        # 散点图
        axes[0].scatter(targets * 1000, predictions * 1000, alpha=0.5, s=50)
        axes[0].plot([targets.min() * 1000, targets.max() * 1000],
                     [targets.min() * 1000, targets.max() * 1000],
                     'r--', linewidth=2, label='Perfect prediction')

        axes[0].set_xlabel('True Coupling (meV)', fontsize=12)
        axes[0].set_ylabel('Predicted Coupling (meV)', fontsize=12)
        axes[0].set_title('Prediction vs Truth', fontsize=14, fontweight='bold')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # 误差分布
        errors = (predictions - targets) * 1000
        axes[1].hist(errors, bins=50, alpha=0.7, edgecolor='black')
        axes[1].axvline(x=0, color='r', linestyle='--', linewidth=2)

        axes[1].set_xlabel('Prediction Error (meV)', fontsize=12)
        axes[1].set_ylabel('Count', fontsize=12)
        axes[1].set_title('Error Distribution', fontsize=14, fontweight='bold')
        axes[1].grid(True, alpha=0.3)

        # 添加统计信息
        mae = np.mean(np.abs(errors))
        rmse = np.sqrt(np.mean(errors**2))
        axes[1].text(0.05, 0.95, f'MAE: {mae:.2f} meV\nRMSE: {rmse:.2f} meV',
                    transform=axes[1].transAxes, verticalalignment='top',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"预测结果图已保存到: {save_path}")

        if show:
            plt.show()
        else:
            plt.close()

    def create_summary_plot(self,
                           save_path: Optional[str] = None,
                           show: bool = False):
        """
        创建综合总结图

        在一个图中展示所有主要结果

        Parameters
        ----------
        save_path : str, optional
            保存路径
        show : bool
            是否显示图形
        """
        fig = plt.figure(figsize=(16, 12))
        gs = fig.add_gridspec(3, 2, hspace=0.3, wspace=0.3)

        # 1. 声子谱
        ax1 = fig.add_subplot(gs[0, 0])
        phonon_results = self.results.get('phonon', {})
        if phonon_results:
            frequencies = phonon_results.get('frequencies')
            q_points = phonon_results.get('q_points')
            if frequencies is not None and q_points is not None:
                if frequencies.ndim == 2:
                    for mode in range(frequencies.shape[1]):
                        ax1.plot(q_points, frequencies[:, mode] * 1000, 'b-', alpha=0.7, linewidth=1)
                ax1.set_xlabel('q-point')
                ax1.set_ylabel('Frequency (meV)')
                ax1.set_title('Phonon Spectrum')
                ax1.grid(True, alpha=0.3)

        # 2. 声子DOS
        ax2 = fig.add_subplot(gs[0, 1])
        if phonon_results:
            dos_energies = phonon_results.get('dos_energies')
            dos = phonon_results.get('dos')
            if dos_energies is not None and dos is not None:
                ax2.fill_between(dos_energies * 1000, dos, alpha=0.5)
                ax2.plot(dos_energies * 1000, dos, 'b-', linewidth=2)
                ax2.set_xlabel('Frequency (meV)')
                ax2.set_ylabel('DOS')
                ax2.set_title('Phonon DOS')
                ax2.grid(True, alpha=0.3)

        # 3. 能带结构
        ax3 = fig.add_subplot(gs[1, 0])
        electronic_results = self.results.get('electronic', {})
        if electronic_results:
            bands = electronic_results.get('bands')
            if bands is not None:
                n_kpts, n_bands = bands.shape
                kpath = np.linspace(0, 1, n_kpts)
                for band_idx in range(n_bands):
                    ax3.plot(kpath, bands[:, band_idx], 'b-', alpha=0.5, linewidth=1)
                ax3.axhline(y=0, color='r', linestyle='--', linewidth=2)
                ax3.set_xlabel('k-path')
                ax3.set_ylabel('Energy (eV)')
                ax3.set_title('Band Structure')
                ax3.grid(True, alpha=0.3)

        # 4. 耦合强度
        ax4 = fig.add_subplot(gs[1, 1])
        coupling_results = self.results.get('coupling', {})
        if coupling_results:
            mode_coupling = coupling_results.get('mode_resolved_coupling')
            if mode_coupling is not None:
                ax4.bar(range(len(mode_coupling)), mode_coupling * 1000, alpha=0.7)
                ax4.set_xlabel('Phonon Mode')
                ax4.set_ylabel('Coupling (meV)')
                ax4.set_title('Mode-Resolved Coupling')
                ax4.grid(True, alpha=0.3)

        # 5. 统计摘要
        ax5 = fig.add_subplot(gs[2, :])
        ax5.axis('off')

        summary_text = "Calculation Summary\n" + "="*50 + "\n\n"

        if phonon_results:
            n_modes = phonon_results.get('n_modes', 'N/A')
            summary_text += f"Phonon modes: {n_modes}\n"

        if coupling_results:
            avg_coupling = coupling_results.get('average_coupling', 0)
            lambda_ep = coupling_results.get('lambda', 0)
            omega_log = coupling_results.get('omega_log', 0)
            summary_text += f"Average coupling: {avg_coupling*1000:.2f} meV\n"
            summary_text += f"λ (coupling constant): {lambda_ep:.4f}\n"
            summary_text += f"ω_log: {omega_log*1000:.2f} meV\n"

        ax5.text(0.1, 0.5, summary_text, fontsize=12, family='monospace',
                verticalalignment='center')

        plt.suptitle('Electron-Phonon Coupling Analysis', fontsize=16, fontweight='bold')

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"总结图已保存到: {save_path}")

        if show:
            plt.show()
        else:
            plt.close()
