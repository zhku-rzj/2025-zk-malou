import torch
from dataset import train_loader, val_loader, val_dataset, class_names
from model import build_model
from train import train_one_epoch, validate
from evaluate import generate_report

if __name__ == '__main__':
    torch.multiprocessing.freeze_support()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = build_model(num_classes=len(class_names)).to(device)
    num_epochs = 10

    # 训练循环
    for epoch in range(num_epochs):
        train_loss = train_one_epoch(epoch)
        val_acc = validate(epoch)  # 传递 epoch 参数
        print(f'Epoch {epoch}: Train Loss={train_loss:.4f}, Val Acc={val_acc:.4f}')

    # 加载最优模型并评估
    model.load_state_dict(torch.load('best_model.pth'))
    generate_report(model, val_dataset=val_dataset, class_names=class_names, device=device)