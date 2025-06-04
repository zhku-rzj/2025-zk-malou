import tkinter as tk
from tkinter import ttk, filedialog
from PIL import Image, ImageTk
import torch
from torchvision import transforms
from model import build_model
from dataset import class_names, data_transform, val_dataset
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import pandas as pd
import seaborn as sns
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader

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
        """加载实际分析数据"""
        # 获取真实预测结果
        val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

        # 存储真实标签和预测标签
        all_labels = []
        all_preds = []
        misclassified_samples = []

        # 存储训练历史（实际应从训练日志中读取）
        self.training_history = {
            "train_loss": [],  # 实际应从训练日志获取
            "val_acc": []  # 实际应从训练日志获取
        }

        # 进行预测
        self.model.eval()
        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(self.device)
                labels = labels.to(self.device)

                outputs = self.model(images)
                _, preds = torch.max(outputs, 1)
                probs = torch.nn.functional.softmax(outputs, dim=1)
                confidences, _ = torch.max(probs, 1)

                # 记录错误分类样本
                for i in range(len(labels)):
                    if preds[i] != labels[i]:
                        misclassified_samples.append({
                            "image": val_dataset.samples[i][0],  # 图像路径
                            "true": class_names[labels[i].item()],
                            "predicted": class_names[preds[i].item()],
                            "confidence": confidences[i].item()
                        })

                all_labels.extend(labels.cpu().numpy())
                all_preds.extend(preds.cpu().numpy())

        # 生成混淆矩阵
        self.confusion_matrix = confusion_matrix(all_labels, all_preds)

        # 生成分类报告
        self.classification_report = classification_report(
            all_labels, all_preds,
            target_names=class_names,
            output_dict=True
        )

        # 存储错误分类样本
        self.misclassified_samples = misclassified_samples[:20]  # 只显示前20个错误样本

        # 更新各标签页
        self.update_confusion_matrix()
        self.update_metrics()
        self.update_errors()
        self.update_loss_curve()

    def update_confusion_matrix(self):
        """更新混淆矩阵标签页"""
        for widget in self.cm_frame.winfo_children():
            widget.destroy()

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

        canvas = FigureCanvasTkAgg(fig, master=self.cm_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def update_metrics(self):
        """更新性能指标标签页"""
        for widget in self.metrics_frame.winfo_children():
            widget.destroy()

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
                int(self.classification_report[cls]['support'])
            ))

        # 添加总体指标
        tree.insert("", tk.END, values=(
            "总体",
            f"{self.classification_report['macro avg']['precision']:.2f}",
            f"{self.classification_report['macro avg']['recall']:.2f}",
            f"{self.classification_report['macro avg']['f1-score']:.2f}",
            int(self.classification_report['macro avg']['support'])
        ))

        tree.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

    def update_errors(self):
        """更新错误分类标签页"""
        for widget in self.errors_frame.winfo_children():
            widget.destroy()

        tree = ttk.Treeview(self.errors_frame, columns=("image", "true", "predicted", "confidence"), show="headings")
        tree.heading("image", text="图像")
        tree.heading("true", text="真实标签")
        tree.heading("predicted", text="预测标签")
        tree.heading("confidence", text="置信度")

        for error in self.misclassified_samples:
            # 只显示文件名而非完整路径
            filename = error["image"].split("/")[-1]
            tree.insert("", tk.END, values=(
                filename,
                error["true"],
                error["predicted"],
                f"{error['confidence']:.2f}"
            ))

        tree.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

    def update_loss_curve(self):
        """更新训练曲线标签页"""
        for widget in self.loss_frame.winfo_children():
            widget.destroy()

        # 实际应用中应从训练日志读取这些数据
        if not self.training_history["train_loss"]:
            # 如果没有真实数据，显示提示信息
            label = ttk.Label(self.loss_frame, text="训练历史数据未记录", font=("Arial", 12))
            label.pack(pady=50)
            return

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