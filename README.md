

# 猴子识别系统 (Malou Recognition)

基于 PyTorch 和 ResNet50 的猴子图像分类识别系统，提供训练、评估和图形界面功能。

## 项目简介

本项目是一个用于识别不同种类猴子的深度学习系统，采用 ResNet50 预训练模型进行迁移学习，可对猴子图像进行分类识别。系统包含完整的训练流程、模型评估工具以及友好的图形用户界面。

## 功能特性

- **模型架构**: 使用 ResNet50 预训练模型进行迁移学习
- **数据增强**: 支持随机翻转、旋转、颜色抖动等数据增强方式
- **训练监控**: 实时显示训练损失、准确率等指标
- **模型评估**: 生成混淆矩阵、分类报告等评估结果
- **图形界面**: 提供友好的 GUI 进行图像识别和特征可视化

## 项目结构

```
.
├── main.py           # 主程序入口，Trainer 类
├── train.py          # 训练配置和 MonkeyTrainer 类
├── model.py          # 模型构建
├── dataset.py        # 数据集处理
├── evaluate.py      # 模型评估
├── gui.py           # 图形用户界面
├── best_model.pth   # 训练好的最优模型
├── monkey/          # 训练数据集目录
│   └── monkey_labels.txt
├── testMonkey/      # 测试图像目录
└── outputs/         # 输出结果目录
```

## 环境依赖

- Python 3.8+
- PyTorch
- TorchVision
- Matplotlib
- NumPy
- Tkinter (用于 GUI)

安装依赖:

```bash
pip install torch torchvision matplotlib numpy
```

## 使用方法

### 命令行训练

```bash
python train.py
```

### 命令行评估

```bash
python evaluate.py
```

### 启动图形界面

```bash
python gui.py
```

GUI 功能:
- 选择本地图像进行识别
- 查看识别结果和置信度
- 可视化特征分布
- 显示混淆矩阵
- 查看训练历史曲线

## 数据集格式

训练数据存放在 `monkey/` 目录下，每个子目录代表一个猴子类别，目录名称为类别标签。类别标签定义在 `monkey/monkey_labels.txt` 文件中。

## 模型性能

训练完成后，最优模型保存为 `best_model.pth`，可加载进行推理预测。

## 许可证

本项目仅供学习研究使用。