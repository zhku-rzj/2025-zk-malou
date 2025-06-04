import tkinter as tk
from tkinter import ttk, filedialog
from PIL import Image, ImageTk
import torch
from torchvision import transforms
from model import build_model
from dataset import class_names, data_transform
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import pandas as pd
import seaborn as sns
import numpy as np
from sklearn.metrics import classification_report

import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


class MonkeyRecognitionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("猴子识别系统 - 增强版")
        self.root.geometry("1200x800")

        # 加载模型
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = build_model(num_classes=len(class_names)).to(self.device)
        self.model.load_state_dict(torch.load('best_model.pth'))
        self.model.eval()

        # 创建主框架
        self.main_frame = ttk.Frame(root)
        self.main_frame.pack(fill=tk.BOTH, expand=True)

        # 左侧框架 - 图像识别区
        self.left_frame = ttk.Frame(self.main_frame, width=600)
        self.left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=10, pady=10)

        # 右侧框架 - 分析区
        self.right_frame = ttk.Frame(self.main_frame, width=600)
        self.right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=10, pady=10)

        # 左侧组件
        self.setup_left_panel()

        # 右侧组件
        self.setup_right_panel()

        # 初始化分析数据
        self.load_analysis_data()

    def setup_left_panel(self):
        """设置左侧图像识别面板"""
        # 图像显示区域
        self.image_label = ttk.Label(self.left_frame)
        self.image_label.pack(pady=20)

        # 识别结果
        self.result_label = ttk.Label(
            self.left_frame,
            text="未选择图像",
            font=("Arial", 16),
            wraplength=550
        )
        self.result_label.pack(pady=20)

        # 选择图像按钮
        self.select_button = ttk.Button(
            self.left_frame,
            text="选择图像",
            command=self.select_image
        )
        self.select_button.pack(pady=20)

    def setup_right_panel(self):
        """设置右侧分析面板"""
        # 创建Notebook用于多标签页
        self.analysis_notebook = ttk.Notebook(self.right_frame)
        self.analysis_notebook.pack(fill=tk.BOTH, expand=True)

        # 混淆矩阵标签页
        self.cm_frame = ttk.Frame(self.analysis_notebook)
        self.analysis_notebook.add(self.cm_frame, text="混淆矩阵")

        # 性能指标标签页
        self.metrics_frame = ttk.Frame(self.analysis_notebook)
        self.analysis_notebook.add(self.metrics_frame, text="性能指标")

        # 错误分类标签页
        self.errors_frame = ttk.Frame(self.analysis_notebook)
        self.analysis_notebook.add(self.errors_frame, text="错误分类")

        # 损失曲线标签页
        self.loss_frame = ttk.Frame(self.analysis_notebook)
        self.analysis_notebook.add(self.loss_frame, text="训练曲线")

    def load_analysis_data(self):
        """加载分析数据并更新各标签页"""
        # 这里应该是从您的评估结果中加载实际数据
        # 以下是示例数据，您需要替换为实际评估结果

        # 示例混淆矩阵数据
        self.confusion_matrix = np.random.randint(0, 50, size=(len(class_names), len(class_names)))

        # 示例分类报告
        self.classification_report = classification_report(
            np.random.randint(0, len(class_names), 100),
            np.random.randint(0, len(class_names), 100),
            target_names=class_names,
            output_dict=True
        )

        # 示例错误分类数据
        self.misclassified_samples = [
            {"image": "sample1.jpg", "true": "A", "predicted": "B", "confidence": 0.78},
            {"image": "sample2.jpg", "true": "B", "predicted": "C", "confidence": 0.65},
            {"image": "sample3.jpg", "true": "C", "predicted": "A", "confidence": 0.82}
        ]

        # 示例训练历史
        self.training_history = {
            "train_loss": [1.5, 1.2, 0.9, 0.7, 0.5, 0.4, 0.3, 0.25, 0.2, 0.18],
            "val_acc": [0.6, 0.7, 0.75, 0.78, 0.82, 0.85, 0.87, 0.88, 0.89, 0.9]
        }

        # 更新各标签页
        self.update_confusion_matrix()
        self.update_metrics()
        self.update_errors()
        self.update_loss_curve()

    def update_confusion_matrix(self):
        """更新混淆矩阵标签页"""
        # 清除旧内容
        for widget in self.cm_frame.winfo_children():
            widget.destroy()

        # 创建新图表
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(
            self.confusion_matrix,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=class_names,
            yticklabels=class_names,
            ax=ax
        )
        ax.set_xlabel("预测标签")
        ax.set_ylabel("真实标签")
        ax.set_title("混淆矩阵")

        # 将图表嵌入到Tkinter
        canvas = FigureCanvasTkAgg(fig, master=self.cm_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def update_metrics(self):
        """更新性能指标标签页"""
        for widget in self.metrics_frame.winfo_children():
            widget.destroy()

        # 创建表格显示指标
        tree = ttk.Treeview(self.metrics_frame, columns=("class", "precision", "recall", "f1", "support"),
                            show="headings")
        tree.heading("class", text="类别")
        tree.heading("precision", text="精确率")
        tree.heading("recall", text="召回率")
        tree.heading("f1", text="F1分数")
        tree.heading("support", text="样本数")

        for cls in class_names:
            tree.insert("", tk.END, values=(
                cls,
                f"{self.classification_report[cls]['precision']:.2f}",
                f"{self.classification_report[cls]['recall']:.2f}",
                f"{self.classification_report[cls]['f1-score']:.2f}",
                self.classification_report[cls]['support']
            ))

        # 添加总体指标
        tree.insert("", tk.END, values=(
            "总体",
            f"{self.classification_report['macro avg']['precision']:.2f}",
            f"{self.classification_report['macro avg']['recall']:.2f}",
            f"{self.classification_report['macro avg']['f1-score']:.2f}",
            self.classification_report['macro avg']['support']
        ))

        tree.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

    def update_errors(self):
        """更新错误分类标签页"""
        for widget in self.errors_frame.winfo_children():
            widget.destroy()

        # 创建错误分类表格
        tree = ttk.Treeview(self.errors_frame, columns=("image", "true", "predicted", "confidence"), show="headings")
        tree.heading("image", text="图像")
        tree.heading("true", text="真实标签")
        tree.heading("predicted", text="预测标签")
        tree.heading("confidence", text="置信度")

        for error in self.misclassified_samples:
            tree.insert("", tk.END, values=(
                error["image"],
                error["true"],
                error["predicted"],
                f"{error['confidence']:.2f}"
            ))

        tree.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

    def update_loss_curve(self):
        """更新训练曲线标签页"""
        for widget in self.loss_frame.winfo_children():
            widget.destroy()

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 8))

        # 训练损失曲线
        ax1.plot(self.training_history["train_loss"], label="训练损失")
        ax1.set_title("训练损失曲线")
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Loss")
        ax1.legend()

        # 验证准确率曲线
        ax2.plot(self.training_history["val_acc"], label="验证准确率", color="orange")
        ax2.set_title("验证准确率曲线")
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("Accuracy")
        ax2.legend()

        plt.tight_layout()

        canvas = FigureCanvasTkAgg(fig, master=self.loss_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def select_image(self):
        """选择图像并进行识别"""
        file_path = filedialog.askopenfilename()
        if file_path:
            # 显示图像
            image = Image.open(file_path)
            image.thumbnail((550, 400))
            photo = ImageTk.PhotoImage(image)
            self.image_label.config(image=photo)
            self.image_label.image = photo

            # 进行预测
            input_image = data_transform(image).unsqueeze(0).to(self.device)
            with torch.no_grad():
                outputs = self.model(input_image)
                probs = torch.nn.functional.softmax(outputs, dim=1)
                conf, preds = torch.max(probs, 1)
                predicted_class = class_names[preds.item()]
                confidence = conf.item()

            # 显示结果
            self.result_label.config(
                text=f"识别结果: {predicted_class}\n置信度: {confidence:.2f}"
            )


if __name__ == "__main__":
    root = tk.Tk()
    app = MonkeyRecognitionApp(root)
    root.mainloop()