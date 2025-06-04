import torch

from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# 数据增强与归一化
data_transform = transforms.Compose([
    transforms.Resize((224, 224)),  # ResNet 输入要求 224x224
    transforms.RandomHorizontalFlip(),  # 数据增强：随机水平翻转
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])  # ImageNet 归一化
])

# 加载数据集（需替换为你的数据集路径）
train_dataset = datasets.ImageFolder(root='D:/pycharm/malou-recognition/monkey/training/training', transform=data_transform)
val_dataset = datasets.ImageFolder(root='D:/pycharm/malou-recognition/monkey/validation/validation', transform=data_transform)

# 构建 DataLoader
batch_size = 32
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2)

# 类别映射（与数据集文件夹名对应，可从数据集标签文件提取）
class_names = train_dataset.classes  # 自动获取类别名