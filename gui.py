import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk
import torch
from torchvision import transforms
from model import build_model
from dataset import class_names, data_transform

# 加载模型
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = build_model(num_classes=len(class_names)).to(device)
model.load_state_dict(torch.load('best_model.pth'))
model.eval()

# 创建 GUI 窗口
root = tk.Tk()
root.title("猴子识别系统")
# 设置窗口大小，这里设置为宽度 800 像素，高度 600 像素
root.geometry("800x600")

# 创建标签用于显示图像
image_label = tk.Label(root)
image_label.pack(pady=20)

# 创建标签用于显示识别结果
result_label = tk.Label(root, text="未选择图像", font=("Arial", 16))
result_label.pack(pady=20)

# 选择图像文件并进行识别
def select_image():
    file_path = filedialog.askopenfilename()
    if file_path:
        # 显示选择的图像
        image = Image.open(file_path)
        # 调整图像大小以适应窗口
        image.thumbnail((700, 400))
        photo = ImageTk.PhotoImage(image)
        image_label.config(image=photo)
        image_label.image = photo

        # 图像预处理
        input_image = data_transform(image).unsqueeze(0).to(device)

        # 进行预测
        with torch.no_grad():
            outputs = model(input_image)
            _, preds = torch.max(outputs, 1)
            predicted_class = class_names[preds.item()]

        # 显示识别结果
        result_label.config(text=f"识别结果: {predicted_class}", font=("Arial", 16))

# 创建按钮用于选择图像
select_button = tk.Button(root, text="选择图像", command=select_image, font=("Arial", 14))
select_button.pack(pady=20)

# 运行 GUI 主循环
root.mainloop()