import torchvision.models as models
import torch.nn as nn

# 基于 ResNet50 微调
def build_model(num_classes):
    # 使用 weights=models.ResNet50_Weights.DEFAULT 替代 pretrained=True
    model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
    # 替换最后一层全连接
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model