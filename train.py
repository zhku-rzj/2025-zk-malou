import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import os
from collections import Counter
import json

from dataset import train_dataset, val_dataset, class_names
from model import build_model

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


class TrainingConfig:
    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.num_epochs = 20
        self.batch_size = 32
        self.learning_rate = 0.001
        self.patience = 18
        self.model_save_path = 'best_model.pth'
        self.history_save_path = 'train_history.pth'
        self.dataset_stats_path = 'dataset_stats.json'  # 新增：数据集统计保存路径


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

        # 训练历史记录（新增数据集统计）
        self.history = {
            'train_loss': [],
            'val_acc': [],
            'val_loss': [],
            'misclassified': [],
            'confusion_matrix': None,
            'classification_report_str': None,
            'classification_report_dict': None,
            'dataset_stats': self._get_dataset_stats()  # 新增数据集统计
        }

        # 早停相关
        self.best_acc = 0.0
        self.epochs_no_improve = 0
        self.early_stop = False

    def _get_dataset_stats(self):
        """收集并保存数据集统计信息"""
        # 训练集统计
        train_labels = [label for _, label in train_dataset.samples]
        train_counts = Counter(train_labels)
        train_dist = {class_names[k]: v for k, v in train_counts.items()}

        # 验证集统计
        val_labels = [label for _, label in val_dataset.samples]
        val_counts = Counter(val_labels)
        val_dist = {class_names[k]: v for k, v in val_counts.items()}

        # 可视化并保存
        self._plot_class_distribution(train_counts, val_counts)

        return {
            'train_distribution': train_dist,
            'val_distribution': val_dist,
            'class_names': class_names
        }

    def _plot_class_distribution(self, train_counts, val_counts):
        """绘制并保存类别分布图"""
        plt.figure(figsize=(12, 6))

        # 训练集分布
        plt.subplot(1, 2, 1)
        plt.bar(class_names, [train_counts[i] for i in range(len(class_names))])
        plt.title('训练集类别分布')
        plt.xticks(rotation=45)
        plt.ylabel('样本数量')

        # 验证集分布
        plt.subplot(1, 2, 2)
        plt.bar(class_names, [val_counts[i] for i in range(len(class_names))])
        plt.title('验证集类别分布')
        plt.xticks(rotation=45)
        plt.ylabel('样本数量')

        plt.tight_layout()
        plt.savefig('class_distribution.png')
        plt.close()

    def train_one_epoch(self, epoch):
        self.model.train()
        running_loss = 0.0
        progress_bar = tqdm(self.train_loader, desc=f'Epoch {epoch + 1}/{self.config.num_epochs} [Train]')

        for images, labels in progress_bar:
            images = images.to(self.config.device)
            labels = labels.to(self.config.device)

            outputs = self.model(images)
            loss = self.criterion(outputs, labels)

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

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

                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                probs = torch.nn.functional.softmax(outputs, dim=1)
                _, preds = torch.max(outputs, 1)

                running_corrects += torch.sum(preds == labels.data)
                running_loss += loss.item() * images.size(0)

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

                all_labels.extend(labels.cpu().numpy())
                all_preds.extend(preds.cpu().numpy())

        val_acc = running_corrects.double() / len(val_dataset)
        val_loss = running_loss / len(val_dataset)

        self.history['val_acc'].append(val_acc.item())
        self.history['val_loss'].append(val_loss)
        self.history['misclassified'] = misclassified[:20]

        if epoch == self.config.num_epochs - 1 or self.early_stop:
            self.history['confusion_matrix'] = confusion_matrix(all_labels, all_preds)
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

        self.scheduler.step(val_acc)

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

        # 保存数据集统计信息
        with open(self.config.dataset_stats_path, 'w') as f:
            json.dump(self.history['dataset_stats'], f, indent=4)
        print(f"[INFO] Dataset statistics saved to {self.config.dataset_stats_path}")

        for epoch in range(self.config.num_epochs):
            train_loss = self.train_one_epoch(epoch)
            val_acc = self.validate(epoch)

            print(f"Epoch {epoch + 1}/{self.config.num_epochs} - "
                  f"Train Loss: {train_loss:.4f} - "
                  f"Val Acc: {val_acc:.4f} - "
                  f"LR: {self.optimizer.param_groups[0]['lr']:.6f}")

            if self.early_stop:
                break

        torch.save(self.history, self.config.history_save_path)
        print(f"[INFO] Training history saved to {self.config.history_save_path}")

        if self.history['classification_report_str']:
            print("\nClassification Report:")
            print(self.history['classification_report_str'])


def main():
    config = TrainingConfig()
    trainer = MonkeyTrainer(config)
    trainer.train()


if __name__ == '__main__':
    main()