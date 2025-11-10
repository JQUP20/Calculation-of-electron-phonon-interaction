"""
辅助工具函数
"""

import time
from typing import Dict
import numpy as np


# 物理常数
CONSTANTS = {
    'hbar': 1.054571817e-34,  # J·s
    'kb': 8.617333262e-5,      # eV/K
    'eV_to_J': 1.602176634e-19,
    'Angstrom_to_m': 1e-10,
    'amu_to_kg': 1.66053906660e-27,
}


def convert_units(value, from_unit: str, to_unit: str):
    """
    单位转换

    Parameters
    ----------
    value : float or array
        要转换的值
    from_unit : str
        原始单位
    to_unit : str
        目标单位

    Returns
    -------
    float or array
        转换后的值
    """
    conversions = {
        ('eV', 'J'): CONSTANTS['eV_to_J'],
        ('J', 'eV'): 1 / CONSTANTS['eV_to_J'],
        ('eV', 'meV'): 1000,
        ('meV', 'eV'): 0.001,
        ('eV', 'K'): 1 / CONSTANTS['kb'],
        ('K', 'eV'): CONSTANTS['kb'],
        ('Angstrom', 'm'): CONSTANTS['Angstrom_to_m'],
        ('m', 'Angstrom'): 1 / CONSTANTS['Angstrom_to_m'],
        ('amu', 'kg'): CONSTANTS['amu_to_kg'],
        ('kg', 'amu'): 1 / CONSTANTS['amu_to_kg'],
    }

    key = (from_unit, to_unit)
    if key in conversions:
        return value * conversions[key]
    elif from_unit == to_unit:
        return value
    else:
        raise ValueError(f"不支持的单位转换: {from_unit} -> {to_unit}")


class Timer:
    """
    计时器工具

    用法:
        with Timer("操作名称"):
            # 执行操作
            pass
    """

    def __init__(self, name: str = "操作"):
        self.name = name
        self.start_time = None

    def __enter__(self):
        self.start_time = time.time()
        print(f"\n开始: {self.name}")
        return self

    def __exit__(self, *args):
        elapsed = time.time() - self.start_time
        print(f"完成: {self.name} (耗时: {elapsed:.2f}秒)")


class ProgressLogger:
    """
    进度记录器

    Parameters
    ----------
    total : int
        总步数
    name : str
        任务名称
    """

    def __init__(self, total: int, name: str = "进度"):
        self.total = total
        self.name = name
        self.current = 0
        self.start_time = time.time()

    def update(self, n: int = 1):
        """更新进度"""
        self.current += n
        percent = 100 * self.current / self.total
        elapsed = time.time() - self.start_time

        if self.current > 0:
            eta = elapsed * (self.total - self.current) / self.current
            print(f"\r{self.name}: {percent:.1f}% ({self.current}/{self.total}) "
                  f"- 已用时: {elapsed:.1f}s, 预计剩余: {eta:.1f}s", end='')
        else:
            print(f"\r{self.name}: {percent:.1f}% ({self.current}/{self.total})", end='')

        if self.current >= self.total:
            print()  # 换行

    def finish(self):
        """完成"""
        self.current = self.total
        self.update(0)


def calculate_dos_from_eigenvalues(eigenvalues: np.ndarray,
                                   energies: np.ndarray,
                                   sigma: float = 0.1) -> np.ndarray:
    """
    从本征值计算态密度

    Parameters
    ----------
    eigenvalues : ndarray
        本征值数组
    energies : ndarray
        能量网格
    sigma : float
        高斯展宽参数

    Returns
    -------
    ndarray
        态密度
    """
    dos = np.zeros_like(energies)

    for eig in eigenvalues.flatten():
        dos += np.exp(-(energies - eig)**2 / (2 * sigma**2))

    dos /= (np.sqrt(2 * np.pi) * sigma * len(eigenvalues.flatten()))

    return dos


def fermi_dirac(energy: np.ndarray, mu: float, temperature: float) -> np.ndarray:
    """
    费米-狄拉克分布

    Parameters
    ----------
    energy : ndarray
        能量 (eV)
    mu : float
        化学势 (eV)
    temperature : float
        温度 (K)

    Returns
    -------
    ndarray
        占据数
    """
    kb = CONSTANTS['kb']
    beta = 1 / (kb * temperature)

    # 避免溢出
    x = beta * (energy - mu)
    x = np.clip(x, -100, 100)

    return 1 / (1 + np.exp(x))


def bose_einstein(energy: np.ndarray, temperature: float) -> np.ndarray:
    """
    玻色-爱因斯坦分布

    Parameters
    ----------
    energy : ndarray
        能量 (eV)
    temperature : float
        温度 (K)

    Returns
    -------
    ndarray
        声子占据数
    """
    kb = CONSTANTS['kb']

    if temperature == 0:
        return np.zeros_like(energy)

    beta = 1 / (kb * temperature)

    # 避免溢出
    x = beta * energy
    x = np.clip(x, -100, 100)

    return 1 / (np.exp(x) - 1)
