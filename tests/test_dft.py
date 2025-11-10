"""
DFT模块测试
"""

import sys
sys.path.insert(0, '..')

import pytest
import numpy as np
from ase.build import bulk
from src.dft.calculator import ElectronPhononCalculator
from src.dft.phonon import PhononCalculator
from src.dft.coupling import CouplingCalculator


def test_electronic_structure_calculation():
    """测试电子结构计算"""
    atoms = bulk('Si', 'diamond', a=5.43)
    calc = ElectronPhononCalculator(calculator_type='emt')

    results = calc.calculate_electronic_structure(atoms, kpts=(2, 2, 2))

    assert 'total_energy' in results
    assert 'forces' in results
    assert 'bands' in results
    assert results['forces'].shape == (len(atoms), 3)


def test_phonon_calculation():
    """测试声子谱计算"""
    atoms = bulk('Si', 'diamond', a=5.43)
    phonon_calc = PhononCalculator(calculator_type='emt')

    results = phonon_calc.calculate(atoms, supercell=(2, 2, 2))

    assert 'frequencies' in results
    assert 'q_points' in results
    assert results['n_modes'] == 3 * len(atoms)


def test_coupling_calculation():
    """测试电子-声子耦合计算"""
    atoms = bulk('Si', 'diamond', a=5.43)
    calc = ElectronPhononCalculator(calculator_type='emt')

    coupling_results = calc.calculate_coupling(atoms, supercell=(2, 2, 2))

    assert 'coupling_matrix' in coupling_results
    assert 'average_coupling' in coupling_results
    assert 'lambda' in coupling_results
    assert coupling_results['average_coupling'] > 0


def test_superconducting_tc_estimation():
    """测试超导临界温度估算"""
    coupling_calc = CouplingCalculator()

    # 典型的弱耦合超导体参数
    lambda_ep = 0.5
    omega_log = 0.02  # eV (~200 K)

    Tc = coupling_calc.estimate_superconducting_tc(lambda_ep, omega_log)

    assert Tc > 0
    assert Tc < 300  # 合理的温度范围


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
