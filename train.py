import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import os

from dataset import train_dataset, val_dataset, class_names
from model import build_model


# 训练配置
class TrainingConfig:
    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.num_epochs = 20
        self.batch_size = 32
        self.learning_rate = 0.001
        self.patience = 8  # 早停耐心值
        self.model_save_path = 'best_model.pth'
        self.history_save_path = 'train_history.pth'  # 修改为train_history.pth


# 训练器类
class MonkeyTrainer:
    def __init__(self, config):
        self.config = config
        self.model = build_model(num_classes=len(class_names)).to(self.config.device)
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.config.learning_rate)
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(self.optimizer, 'max', patience=2, factor=0.5)

        # 数据加载器
        self.train_loader = DataLoader(
            train_dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
            num_workers=4,
            pin_memory=True
        )
        self.val_loader = DataLoader(
            val_dataset,
            batch_size=self.config.batch_size,
            shuffle=False,
            num_workers=4,
            pin_memory=True
        )

        # 训练历史记录
        self.history = {
            'train_loss': [],
            'val_acc': [],
            'val_loss': [],
            'misclassified': [],
            'confusion_matrix': None,
            'classification_report_str': None,  # 改为存储字符串格式的报告
            'classification_report_dict': None  # 同时保留字典格式
        }

        # 早停相关
        self.best_acc = 0.0
        self.epochs_no_improve = 0
        self.early_stop = False

    def train_one_epoch(self, epoch):
        self.model.train()
        running_loss = 0.0
        progress_bar = tqdm(self.train_loader, desc=f'Epoch {epoch + 1}/{self.config.num_epochs} [Train]')

        for images, labels in progress_bar:
            images = images.to(self.config.device)
            labels = labels.to(self.config.device)

            # 前向传播
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)

            # 反向传播
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            # 统计信息
            running_loss += loss.item() * images.size(0)
            progress_bar.set_postfix({'loss': f"{loss.item():.4f}"})

        epoch_loss = running_loss / len(train_dataset)
        self.history['train_loss'].append(epoch_loss)
        return epoch_loss

    def validate(self, epoch):
        self.model.eval()
        running_corrects = 0
        running_loss = 0.0
        all_labels = []
        all_preds = []
        misclassified = []

        progress_bar = tqdm(self.val_loader, desc=f'Epoch {epoch + 1}/{self.config.num_epochs} [Val]')

        with torch.no_grad():
            for images, labels in progress_bar:
                images = images.to(self.config.device)
                labels = labels.to(self.config.device)

                # 前向传播
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                probs = torch.nn.functional.softmax(outputs, dim=1)
                _, preds = torch.max(outputs, 1)

                # 统计信息
                running_corrects += torch.sum(preds == labels.data)
                running_loss += loss.item() * images.size(0)

                # 记录错误分类样本
                mask = preds != labels.data
                if torch.any(mask):
                    misclassified.extend([
                        {
                            'image_path': val_dataset.samples[i][0],
                            'true': labels[i].item(),
                            'predicted': preds[i].item(),
                            'confidence': torch.max(probs[i]).item()
                        }
                        for i in torch.where(mask)[0].cpu().numpy()
                    ])

                # 收集所有预测结果
                all_labels.extend(labels.cpu().numpy())
                all_preds.extend(preds.cpu().numpy())

                progress_bar.set_postfix({'acc': f"{torch.sum(preds == labels.data).item() / len(labels):.2f}"})

        # 计算指标
        val_acc = running_corrects.double() / len(val_dataset)
        val_loss = running_loss / len(val_dataset)

        # 更新历史记录
        self.history['val_acc'].append(val_acc.item())
        self.history['val_loss'].append(val_loss)
        self.history['misclassified'] = misclassified[:20]  # 只保留前20个错误样本

        # 只在最后一个epoch计算完整评估指标
        if epoch == self.config.num_epochs - 1 or self.early_stop:
            self.history['confusion_matrix'] = confusion_matrix(all_labels, all_preds)

            # 保存两种格式的分类报告
            self.history['classification_report_str'] = classification_report(
                all_labels, all_preds,
                target_names=class_names,
                output_dict=False,
                digits=4
            )
            self.history['classification_report_dict'] = classification_report(
                all_labels, all_preds,
                target_names=class_names,
                output_dict=True,
                digits=4
            )

        # 学习率调整
        self.scheduler.step(val_acc)

        # 早停检查
        if val_acc > self.best_acc:
            self.best_acc = val_acc
            self.epochs_no_improve = 0
            torch.save(self.model.state_dict(), self.config.model_save_path)
            print(f"[INFO] Best model saved with acc: {val_acc:.4f}")
        else:
            self.epochs_no_improve += 1
            if self.epochs_no_improve >= self.config.patience:
                self.early_stop = True
                print(f"[INFO] Early stopping triggered at epoch {epoch + 1}")

        return val_acc.item()

    def train(self):
        print(f"[INFO] Training on {self.config.device}")
        print(f"[INFO] Dataset: {len(train_dataset)} train, {len(val_dataset)} val")
        print(f"[INFO] Class names: {class_names}")

        for epoch in range(self.config.num_epochs):
            train_loss = self.train_one_epoch(epoch)
            val_acc = self.validate(epoch)

            print(f"Epoch {epoch + 1}/{self.config.num_epochs} - "
                  f"Train Loss: {train_loss:.4f} - "
                  f"Val Acc: {val_acc:.4f} - "
                  f"LR: {self.optimizer.param_groups[0]['lr']:.6f}")

            if self.early_stop:
                break

        # 保存训练历史
        torch.save(self.history, self.config.history_save_path)
        print(f"[INFO] Training history saved to {self.config.history_save_path}")

        # 打印最终评估结果
        if self.history['classification_report_str']:
            print("\nClassification Report:")
            print(self.history['classification_report_str'])


# 主函数
def main():
    config = TrainingConfig()
    trainer = MonkeyTrainer(config)
    trainer.train()


if __name__ == '__main__':
    main()