import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
from sklearn.metrics import classification_report
from dataset import train_dataset, val_dataset, class_names
from model import build_model


class Trainer:
    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = build_model(num_classes=len(class_names)).to(self.device)
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.Adam(self.model.parameters(), lr=0.001)
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(self.optimizer, 'max', patience=2)

        # 数据加载器
        self.train_loader = DataLoader(
            train_dataset,
            batch_size=32,
            shuffle=True,
            num_workers=4,
            pin_memory=True
        )
        self.val_loader = DataLoader(
            val_dataset,
            batch_size=32,
            shuffle=False,
            num_workers=4,
            pin_memory=True
        )

        # 训练历史
        self.history = {
            'train_loss': [],
            'val_acc': [],
            'best_acc': 0.0
        }

    def train_one_epoch(self, epoch):
        self.model.train()
        running_loss = 0.0
        progress_bar = tqdm(self.train_loader, desc=f'Epoch {epoch + 1}')

        for images, labels in progress_bar:
            images = images.to(self.device)
            labels = labels.to(self.device)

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
        all_labels = []
        all_preds = []

        with torch.no_grad():
            for images, labels in self.val_loader:
                images = images.to(self.device)
                labels = labels.to(self.device)

                outputs = self.model(images)
                _, preds = torch.max(outputs, 1)

                running_corrects += torch.sum(preds == labels.data)
                all_labels.extend(labels.cpu().numpy())
                all_preds.extend(preds.cpu().numpy())

        val_acc = running_corrects.double() / len(val_dataset)
        self.history['val_acc'].append(val_acc.item())

        # 保存最佳模型
        if val_acc > self.history['best_acc']:
            self.history['best_acc'] = val_acc.item()
            torch.save(self.model.state_dict(), 'best_model.pth')

        # 学习率调整
        self.scheduler.step(val_acc)

        # 最后一个epoch生成完整报告
        if epoch == 9:  # 假设总共10个epoch
            report = classification_report(
                all_labels, all_preds,
                target_names=class_names,
                digits=4
            )
            print("\nClassification Report:")
            print(report)

        return val_acc.item()


def main():
    torch.multiprocessing.freeze_support()
    trainer = Trainer()
    num_epochs = 10

    print(f"Training on {trainer.device}")
    print(f"Dataset sizes: Train={len(train_dataset)}, Val={len(val_dataset)}")
    print(f"Classes: {class_names}")

    for epoch in range(num_epochs):
        train_loss = trainer.train_one_epoch(epoch)
        val_acc = trainer.validate(epoch)
        print(f'Epoch {epoch + 1}/{num_epochs} - '
              f'Train Loss: {train_loss:.4f} - '
              f'Val Acc: {val_acc:.4f} - '
              f'LR: {trainer.optimizer.param_groups[0]["lr"]:.6f}')


if __name__ == '__main__':
    main()