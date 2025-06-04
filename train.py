from dataset import train_loader, val_loader, train_dataset, val_dataset, class_names
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
from model import build_model

# 初始化模型、损失函数、优化器
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = build_model(num_classes=len(class_names)).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 全局变量：记录最佳验证准确率
best_acc = 0.0


# 训练函数
def train_one_epoch(epoch):
    model.train()
    running_loss = 0.0
    for images, labels in tqdm(train_loader, desc=f'Epoch {epoch} Train'):
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * images.size(0)
    return running_loss / len(train_dataset)


# 验证函数（包含模型保存逻辑）
def validate(epoch):  # 添加 epoch 参数
    global best_acc  # 使用全局变量记录最佳准确率
    model.eval()
    running_corrects = 0
    with torch.no_grad():
        for images, labels in tqdm(val_loader, desc='Validation'):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, preds = torch.max(outputs, 1)
            running_corrects += torch.sum(preds == labels.data)

    # 计算验证集准确率
    val_acc = running_corrects.double() / len(val_dataset)

    # 保存最优模型
    if val_acc > best_acc:
        best_acc = val_acc
        torch.save(model.state_dict(), 'best_model.pth')
        print(f'[INFO] Best model saved with acc: {val_acc:.4f} at epoch {epoch}')

    return val_acc


# 如果直接运行此脚本，则执行完整训练流程
if __name__ == '__main__':
    num_epochs = 10
    for epoch in range(num_epochs):
        train_loss = train_one_epoch(epoch)
        val_acc = validate(epoch)  # 传递 epoch 参数
        print(f'Epoch {epoch}: Train Loss={train_loss:.4f}, Val Acc={val_acc:.4f}')