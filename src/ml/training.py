"""
模型训练模块

提供训练、验证和评估功能
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from typing import Dict, Optional, Callable
import os
from tqdm import tqdm
import matplotlib.pyplot as plt


class Trainer:
    """
    模型训练器

    Parameters
    ----------
    model : nn.Module
        要训练的模型
    device : str, optional
        计算设备
    """

    def __init__(self,
                 model: nn.Module,
                 device: Optional[str] = None):
        if device is None:
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device

        self.model = model.to(self.device)

        # 训练历史
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'train_mae': [],
            'val_mae': []
        }

    def train(self,
             train_dataset,
             val_dataset=None,
             epochs: int = 100,
             batch_size: int = 32,
             learning_rate: float = 1e-3,
             weight_decay: float = 1e-5,
             save_dir: str = 'checkpoints',
             early_stopping_patience: int = 10) -> Dict:
        """
        训练模型

        Parameters
        ----------
        train_dataset : Dataset
            训练数据集
        val_dataset : Dataset, optional
            验证数据集
        epochs : int
            训练轮数
        batch_size : int
            批次大小
        learning_rate : float
            学习率
        weight_decay : float
            权重衰减
        save_dir : str
            模型保存目录
        early_stopping_patience : int
            早停耐心值

        Returns
        -------
        dict
            训练历史
        """
        os.makedirs(save_dir, exist_ok=True)

        # 数据加载器
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            collate_fn=self._collate_fn
        )

        if val_dataset is not None:
            val_loader = DataLoader(
                val_dataset,
                batch_size=batch_size,
                shuffle=False,
                collate_fn=self._collate_fn
            )

        # 优化器和损失函数
        optimizer = optim.Adam(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )

        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=0.5,
            patience=5,
            verbose=True
        )

        criterion = nn.MSELoss()

        # 早停
        best_val_loss = float('inf')
        patience_counter = 0

        print(f"开始训练，共 {epochs} 轮")
        print(f"设备: {self.device}")
        print(f"训练样本: {len(train_dataset)}")
        if val_dataset:
            print(f"验证样本: {len(val_dataset)}")

        for epoch in range(epochs):
            # 训练阶段
            train_loss, train_mae = self._train_epoch(
                train_loader, optimizer, criterion
            )

            self.history['train_loss'].append(train_loss)
            self.history['train_mae'].append(train_mae)

            # 验证阶段
            if val_dataset is not None:
                val_loss, val_mae = self._validate(val_loader, criterion)
                self.history['val_loss'].append(val_loss)
                self.history['val_mae'].append(val_mae)

                # 学习率调度
                scheduler.step(val_loss)

                # 打印进度
                print(f"Epoch {epoch+1}/{epochs}")
                print(f"  Train Loss: {train_loss:.4f}, MAE: {train_mae:.4f}")
                print(f"  Val Loss: {val_loss:.4f}, MAE: {val_mae:.4f}")

                # 保存最佳模型
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                    save_path = os.path.join(save_dir, 'best_model.pth')
                    torch.save(self.model.state_dict(), save_path)
                    print(f"  保存最佳模型到 {save_path}")
                else:
                    patience_counter += 1

                # 早停
                if patience_counter >= early_stopping_patience:
                    print(f"早停: {early_stopping_patience} 轮内验证损失未改善")
                    break

            else:
                print(f"Epoch {epoch+1}/{epochs}")
                print(f"  Train Loss: {train_loss:.4f}, MAE: {train_mae:.4f}")

        # 保存最终模型
        final_save_path = os.path.join(save_dir, 'final_model.pth')
        torch.save(self.model.state_dict(), final_save_path)
        print(f"训练完成，最终模型保存到 {final_save_path}")

        # 绘制训练曲线
        self.plot_training_history(save_path=os.path.join(save_dir, 'training_history.png'))

        return self.history

    def _train_epoch(self, data_loader, optimizer, criterion):
        """训练一个epoch"""
        self.model.train()
        total_loss = 0
        total_mae = 0
        n_batches = 0

        for batch_data, batch_targets in tqdm(data_loader, desc="Training"):
            # 移动数据到设备
            batch_data = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                         for k, v in batch_data.items()}
            batch_targets = batch_targets.to(self.device)

            # 前向传播
            optimizer.zero_grad()
            predictions = self.model(batch_data).squeeze()

            # 计算损失
            loss = criterion(predictions, batch_targets)

            # 反向传播
            loss.backward()
            optimizer.step()

            # 记录
            total_loss += loss.item()
            total_mae += torch.mean(torch.abs(predictions - batch_targets)).item()
            n_batches += 1

        return total_loss / n_batches, total_mae / n_batches

    def _validate(self, data_loader, criterion):
        """验证"""
        self.model.eval()
        total_loss = 0
        total_mae = 0
        n_batches = 0

        with torch.no_grad():
            for batch_data, batch_targets in data_loader:
                batch_data = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                             for k, v in batch_data.items()}
                batch_targets = batch_targets.to(self.device)

                predictions = self.model(batch_data).squeeze()
                loss = criterion(predictions, batch_targets)

                total_loss += loss.item()
                total_mae += torch.mean(torch.abs(predictions - batch_targets)).item()
                n_batches += 1

        return total_loss / n_batches, total_mae / n_batches

    def _collate_fn(self, batch):
        """批次整理函数"""
        graphs, targets = zip(*batch)

        # 合并图数据
        all_x = []
        all_edge_index = []
        batch_indices = []
        node_offset = 0

        for i, graph in enumerate(graphs):
            all_x.append(graph['x'])

            # 调整边索引
            edge_index = graph['edge_index'] + node_offset
            all_edge_index.append(edge_index)

            # 批次索引
            batch_indices.extend([i] * graph['num_nodes'])

            node_offset += graph['num_nodes']

        batch_data = {
            'x': torch.cat(all_x, dim=0),
            'edge_index': torch.cat(all_edge_index, dim=1),
            'batch': torch.LongTensor(batch_indices)
        }

        batch_targets = torch.FloatTensor(targets)

        return batch_data, batch_targets

    def evaluate(self, test_dataset, batch_size: int = 32) -> Dict:
        """
        评估模型

        Parameters
        ----------
        test_dataset : Dataset
            测试数据集
        batch_size : int
            批次大小

        Returns
        -------
        dict
            评估指标
        """
        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=self._collate_fn
        )

        self.model.eval()
        predictions = []
        targets = []

        with torch.no_grad():
            for batch_data, batch_targets in test_loader:
                batch_data = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                             for k, v in batch_data.items()}

                preds = self.model(batch_data).squeeze()
                predictions.extend(preds.cpu().numpy())
                targets.extend(batch_targets.numpy())

        predictions = np.array(predictions)
        targets = np.array(targets)

        # 计算评估指标
        mae = np.mean(np.abs(predictions - targets))
        rmse = np.sqrt(np.mean((predictions - targets)**2))
        r2 = 1 - np.sum((predictions - targets)**2) / np.sum((targets - np.mean(targets))**2)

        results = {
            'mae': mae,
            'rmse': rmse,
            'r2': r2,
            'predictions': predictions,
            'targets': targets
        }

        print(f"\n测试集评估结果:")
        print(f"  MAE: {mae:.4f} eV")
        print(f"  RMSE: {rmse:.4f} eV")
        print(f"  R²: {r2:.4f}")

        return results

    def plot_training_history(self, save_path: Optional[str] = None):
        """绘制训练历史"""
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))

        # 损失曲线
        axes[0].plot(self.history['train_loss'], label='Train Loss')
        if self.history['val_loss']:
            axes[0].plot(self.history['val_loss'], label='Val Loss')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].set_title('Training and Validation Loss')
        axes[0].legend()
        axes[0].grid(True)

        # MAE曲线
        axes[1].plot(self.history['train_mae'], label='Train MAE')
        if self.history['val_mae']:
            axes[1].plot(self.history['val_mae'], label='Val MAE')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('MAE (eV)')
        axes[1].set_title('Mean Absolute Error')
        axes[1].legend()
        axes[1].grid(True)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"训练历史图已保存到: {save_path}")

        plt.close()
