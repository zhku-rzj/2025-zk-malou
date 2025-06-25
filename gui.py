import json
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

        # 加载训练历史
        self.training_history = torch.load('training_history.pth')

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

        # 数据集分布标签页
        self.dist_frame = ttk.Frame(self.analysis_notebook)
        self.analysis_notebook.add(self.dist_frame, text="数据集分布")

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

        # 特征分布标签页
        self.feature_frame = ttk.Frame(self.analysis_notebook)
        self.analysis_notebook.add(self.feature_frame, text="特征分布")

    def extract_features(self, x):
        """从ResNet模型中提取特征"""
        # 使用模型的前几层作为特征提取器
        x = self.model.conv1(x)
        x = self.model.bn1(x)
        x = self.model.relu(x)
        x = self.model.maxpool(x)

        x = self.model.layer1(x)
        x = self.model.layer2(x)
        x = self.model.layer3(x)
        x = self.model.layer4(x)

        x = self.model.avgpool(x)
        x = torch.flatten(x, 1)
        return x

    def load_analysis_data(self):
        """加载实际分析数据"""
        # 获取真实预测结果
        val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

        # 存储真实标签和预测标签
        all_labels = []
        all_preds = []
        misclassified_samples = []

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
        self.update_dataset_distribution()
        self.update_confusion_matrix()
        self.update_metrics()
        self.update_errors()
        self.update_loss_curve()
        self.update_feature_distribution()

    def update_dataset_distribution(self):
        """更新数据集分布标签页"""
        for widget in self.dist_frame.winfo_children():
            widget.destroy()

        # 检查训练历史是否存在
        if not hasattr(self, 'training_history'):
            label = ttk.Label(self.dist_frame,
                              text="训练历史数据未加载成功",
                              font=("Arial", 12))
            label.pack(pady=50)
            return

        # 尝试从不同位置获取统计信息
        dataset_stats = None

        # 位置1：训练历史中
        if 'dataset_stats' in self.training_history:
            dataset_stats = self.training_history['dataset_stats']
        # 位置2：单独JSON文件
        else:
            try:
                with open('dataset_stats.json', 'r') as f:
                    dataset_stats = json.load(f)
            except FileNotFoundError:
                pass

        if not dataset_stats:
            label = ttk.Label(self.dist_frame,
                              text="数据集统计信息未找到\n请确保已完成训练并生成统计信息",
                              font=("Arial", 12))
            label.pack(pady=50)
            return

        # 获取统计信息
        try:
            train_dist = dataset_stats['train_distribution']
            val_dist = dataset_stats['val_distribution']
            class_names = dataset_stats['class_names']

            # 创建图表
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))

            ax1.bar(class_names, [train_dist[cls] for cls in class_names], color='skyblue')
            ax1.set_title('训练集类别分布')
            ax1.tick_params(axis='x', rotation=45)

            ax2.bar(class_names, [val_dist[cls] for cls in class_names], color='lightgreen')
            ax2.set_title('验证集类别分布')
            ax2.tick_params(axis='x', rotation=45)

            plt.tight_layout()

            canvas = FigureCanvasTkAgg(fig, master=self.dist_frame)
            canvas.draw()
            canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        except KeyError as e:
            label = ttk.Label(self.dist_frame,
                              text=f"统计信息格式错误: {str(e)}",
                              font=("Arial", 12))
            label.pack(pady=50)

    def update_feature_distribution(self):
        """更新特征分布标签页"""
        for widget in self.feature_frame.winfo_children():
            widget.destroy()

        # 随机选择一些样本提取特征
        num_samples = min(100, len(val_dataset))  # 不超过数据集大小
        indices = np.random.choice(len(val_dataset), num_samples, replace=False)
        features = []
        labels = []

        self.model.eval()
        with torch.no_grad():
            for i in indices:
                image, label = val_dataset[i]
                image = image.unsqueeze(0).to(self.device)
                feature = self.extract_features(image)  # 使用修改后的特征提取方法
                features.append(feature.cpu().numpy().flatten())
                labels.append(label)

        features = np.array(features)
        labels = np.array(labels)

        # PCA降维可视化
        from sklearn.decomposition import PCA
        pca = PCA(n_components=2)
        features_2d = pca.fit_transform(features)

        fig, ax = plt.subplots(figsize=(8, 6))
        scatter = ax.scatter(features_2d[:, 0], features_2d[:, 1], c=labels, cmap='viridis', alpha=0.6)

        # 创建图例
        legend1 = ax.legend(*scatter.legend_elements(), title="类别")
        ax.add_artist(legend1)

        ax.set_title('样本特征分布 (PCA降维)')
        ax.set_xlabel('主成分1')
        ax.set_ylabel('主成分2')
        plt.tight_layout()

        canvas = FigureCanvasTkAgg(fig, master=self.feature_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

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

        # 检查是否有训练历史数据
        if not self.training_history:
            label = ttk.Label(self.loss_frame, text="训练历史数据未找到", font=("Arial", 12))
            label.pack(pady=50)
            return

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 8))

        # 训练损失曲线 11
        ax1.plot(self.training_history['train_loss'], label="训练损失")
        ax1.set_title("训练损失曲线")
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Loss")
        ax1.legend()

        # 验证准确率曲线 11
        if 'val_acc' in self.training_history:
            ax2.plot(self.training_history['val_acc'], label="验证准确率", color="orange")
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