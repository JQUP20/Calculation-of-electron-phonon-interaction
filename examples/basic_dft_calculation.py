#!/usr/bin/env python3
"""
基础DFT计算示例

演示如何使用DFT模块计算电子-声子耦合
"""

import sys
sys.path.insert(0, '..')

from src.dft.calculator import ElectronPhononCalculator
from src.visualization.plotter import EPCPlotter
from ase.build import bulk


def main():
    print("=" * 60)
    print("电子-声子耦合计算示例")
    print("=" * 60)

    # 1. 创建晶体结构（以硅为例）
    print("\n1. 创建晶体结构...")
    atoms = bulk('Si', 'diamond', a=5.43)
    print(f"   化学式: {atoms.get_chemical_formula()}")
    print(f"   原子数: {len(atoms)}")
    print(f"   晶格常数: {atoms.cell.lengths()[0]:.3f} Å")

    # 2. 初始化计算器
    print("\n2. 初始化计算器...")
    # 使用EMT计算器用于演示（真实计算应使用'vasp'或'qe'）
    calc = ElectronPhononCalculator(calculator_type='emt')

    # 3. 计算电子结构
    print("\n3. 计算电子结构...")
    electronic_results = calc.calculate_electronic_structure(atoms, kpts=(4, 4, 4))
    print(f"   总能量: {electronic_results['total_energy']:.4f} eV")
    print(f"   费米能级: {electronic_results['fermi_energy']:.4f} eV")

    # 4. 计算声子谱
    print("\n4. 计算声子谱...")
    phonon_results = calc.calculate_phonon_spectrum(atoms, supercell=(2, 2, 2))
    print(f"   声子模式数: {phonon_results['n_modes']}")
    if 'frequencies' in phonon_results:
        max_freq = phonon_results['frequencies'].max()
        print(f"   最高频率: {max_freq * 1000:.2f} meV")

    # 5. 计算电子-声子耦合
    print("\n5. 计算电子-声子耦合...")
    coupling_results = calc.calculate_coupling(atoms)
    print(f"   平均耦合强度: {coupling_results['average_coupling'] * 1000:.2f} meV")
    print(f"   耦合常数 λ: {coupling_results['lambda']:.4f}")
    print(f"   对数平均频率 ω_log: {coupling_results['omega_log'] * 1000:.2f} meV")

    # 6. 估算超导临界温度
    from src.dft.coupling import CouplingCalculator
    coupling_calc = CouplingCalculator()
    Tc = coupling_calc.estimate_superconducting_tc(
        coupling_results['lambda'],
        coupling_results['omega_log']
    )
    print(f"   估算的超导 T_c: {Tc:.2f} K")

    # 7. 保存结果
    print("\n6. 保存结果...")
    output_file = 'epc_results.npz'
    calc.save_results(output_file)

    # 8. 可视化
    print("\n7. 生成可视化图表...")
    results = calc.get_results()
    plotter = EPCPlotter(results)

    # 绘制各种图表
    plotter.plot_phonon_spectrum(save_path='phonon_spectrum.png')
    plotter.plot_phonon_dos(save_path='phonon_dos.png')
    plotter.plot_band_structure(save_path='band_structure.png')
    plotter.plot_epc_heatmap(save_path='epc_heatmap.png')
    plotter.create_summary_plot(save_path='summary.png')

    print("\n" + "=" * 60)
    print("计算完成！")
    print("=" * 60)
    print("\n输出文件:")
    print(f"  - 计算结果: {output_file}")
    print(f"  - 声子谱: phonon_spectrum.png")
    print(f"  - 声子态密度: phonon_dos.png")
    print(f"  - 能带结构: band_structure.png")
    print(f"  - 耦合热图: epc_heatmap.png")
    print(f"  - 总结图: summary.png")


if __name__ == '__main__':
    main()
