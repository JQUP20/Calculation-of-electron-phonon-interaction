"""
数据加载模块

从各种格式加载电子-声子耦合计算数据
"""

import numpy as np
import json
import h5py
from typing import Dict, List, Optional
import os


class DataLoader:
    """
    数据加载器

    支持多种数据格式的读取和写入
    """

    @staticmethod
    def load_epc_results(file_path: str) -> Dict:
        """
        加载电子-声子耦合计算结果

        Parameters
        ----------
        file_path : str
            数据文件路径

        Returns
        -------
        dict
            计算结果
        """
        ext = os.path.splitext(file_path)[1]

        if ext == '.npz':
            return DataLoader._load_npz(file_path)
        elif ext == '.json':
            return DataLoader._load_json(file_path)
        elif ext in ['.h5', '.hdf5']:
            return DataLoader._load_hdf5(file_path)
        else:
            raise ValueError(f"不支持的文件格式: {ext}")

    @staticmethod
    def save_epc_results(results: Dict, file_path: str):
        """
        保存电子-声子耦合计算结果

        Parameters
        ----------
        results : dict
            计算结果
        file_path : str
            输出文件路径
        """
        ext = os.path.splitext(file_path)[1]

        if ext == '.npz':
            DataLoader._save_npz(results, file_path)
        elif ext == '.json':
            DataLoader._save_json(results, file_path)
        elif ext in ['.h5', '.hdf5']:
            DataLoader._save_hdf5(results, file_path)
        else:
            raise ValueError(f"不支持的文件格式: {ext}")

    @staticmethod
    def _load_npz(file_path: str) -> Dict:
        """加载NPZ格式"""
        data = np.load(file_path, allow_pickle=True)
        results = {key: data[key] for key in data.files}
        # 处理嵌套字典
        for key in results:
            if results[key].dtype == object:
                results[key] = results[key].item()
        print(f"从 {file_path} 加载数据")
        return results

    @staticmethod
    def _save_npz(results: Dict, file_path: str):
        """保存为NPZ格式"""
        np.savez(file_path, **results)
        print(f"数据已保存到 {file_path}")

    @staticmethod
    def _load_json(file_path: str) -> Dict:
        """加载JSON格式"""
        import jsonpickle

        with open(file_path, 'r') as f:
            json_str = f.read()

        results = jsonpickle.decode(json_str)
        print(f"从 {file_path} 加载数据")
        return results

    @staticmethod
    def _save_json(results: Dict, file_path: str):
        """保存为JSON格式"""
        import jsonpickle

        json_str = jsonpickle.encode(results)

        with open(file_path, 'w') as f:
            f.write(json_str)

        print(f"数据已保存到 {file_path}")

    @staticmethod
    def _load_hdf5(file_path: str) -> Dict:
        """加载HDF5格式"""
        results = {}

        with h5py.File(file_path, 'r') as f:
            def load_group(group, prefix=''):
                for key in group.keys():
                    item = group[key]
                    full_key = f"{prefix}/{key}" if prefix else key

                    if isinstance(item, h5py.Dataset):
                        results[full_key] = item[()]
                    elif isinstance(item, h5py.Group):
                        load_group(item, full_key)

            load_group(f)

        print(f"从 {file_path} 加载数据")
        return results

    @staticmethod
    def _save_hdf5(results: Dict, file_path: str):
        """保存为HDF5格式"""
        with h5py.File(file_path, 'w') as f:
            def save_dict(group, data_dict):
                for key, value in data_dict.items():
                    if isinstance(value, dict):
                        subgroup = group.create_group(key)
                        save_dict(subgroup, value)
                    elif isinstance(value, np.ndarray):
                        group.create_dataset(key, data=value)
                    elif isinstance(value, (int, float, str)):
                        group.attrs[key] = value
                    else:
                        # 尝试转换为numpy数组
                        try:
                            group.create_dataset(key, data=np.array(value))
                        except:
                            print(f"警告: 无法保存键 '{key}' 的数据")

            save_dict(f, results)

        print(f"数据已保存到 {file_path}")

    @staticmethod
    def load_phonon_data(file_path: str) -> Dict:
        """
        加载声子谱数据

        支持常见的声子计算软件输出格式

        Parameters
        ----------
        file_path : str
            声子数据文件路径

        Returns
        -------
        dict
            声子频率、本征向量等信息
        """
        # 这里可以添加对特定软件格式的支持
        # 例如: Phonopy, Quantum ESPRESSO, VASP等

        ext = os.path.splitext(file_path)[1]

        if ext in ['.yaml', '.yml']:
            return DataLoader._load_phonopy_yaml(file_path)
        else:
            # 默认使用通用加载器
            return DataLoader.load_epc_results(file_path)

    @staticmethod
    def _load_phonopy_yaml(file_path: str) -> Dict:
        """加载Phonopy YAML格式的声子数据"""
        try:
            import yaml

            with open(file_path, 'r') as f:
                data = yaml.safe_load(f)

            print(f"从 {file_path} 加载Phonopy数据")
            return data

        except ImportError:
            raise ImportError("需要安装pyyaml: pip install pyyaml")
