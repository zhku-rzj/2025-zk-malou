import torch
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from dataset import val_dataset, data_transform  # 复用预处理

def generate_report(model, val_dataset, class_names, device):
    # 加载最优模型
    model = model.to(device)
    model.eval()

    # 提取验证集预测结果
    y_true, y_pred = [], []
    with torch.no_grad():
        for images, labels in DataLoader(val_dataset, batch_size=32, shuffle=False):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, preds = torch.max(outputs, 1)
            y_true.extend(labels.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())

    # 混淆矩阵
    conf_mat = confusion_matrix(y_true, y_pred)
    df_cm = pd.DataFrame(conf_mat, index=class_names, columns=class_names)

    # 可视化混淆矩阵
    plt.figure(figsize=(10, 8))
    sns.heatmap(df_cm, annot=True, fmt='d', cmap='Blues')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.savefig('confusion_matrix.png')

    # 分类报告（准确率、精确率、召回率等）
    print(classification_report(y_true, y_pred, target_names=class_names))