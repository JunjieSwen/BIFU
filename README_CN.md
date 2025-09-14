# 上海比福 - 二分类图像识别项目

一个使用ResNet50进行圣乔治检测的综合二分类图像识别项目。

## 项目概述

本项目实现了一个二分类图像识别系统，用于判断图像中是否包含圣乔治（正类）或不包含（负类）。系统使用基于ResNet50的深度学习模型，具有先进的数据增强和评估功能。

## 功能特点

- **深度学习模型**: 使用ResNet50和自定义分类头
- **数据增强**: 全面的增强管道以提高泛化能力
- **模型训练**: 具有早停、类别平衡和学习率调度的先进训练
- **模型评估**: 多种评估指标，包括准确率、精确率、召回率、F1分数、ROC AUC
- **可视化**: 全面的指标、混淆矩阵和性能图表绘制
- **预测功能**: 单张图像和批量预测功能

## 项目结构

```
Bifu/
├── src/                          # 源代码
│   ├── train.py                  # 模型训练脚本
│   ├── evaluate.py               # 基础模型评估
│   ├── enhanced_evaluate.py      # 高级评估和指标
│   └── predict.py                # 图像预测脚本
├── utils/                        # 工具脚本
│   ├── split_data.py             # 数据集分割工具
│   └── plot_metrics.py           # 指标可视化
├── data/                         # 数据目录
│   └── split_data/               # 分割后的数据集
│       ├── train/                # 训练数据
│       ├── val/                  # 验证数据
│       └── test/                 # 测试数据
├── checkpoint/                   # 模型检查点
│   ├── RESNET/                   # 模型检查点
│   ├── RESNET_02/
│   └── RESNET_03/
├── enhanced_results/             # 评估结果
├── requirements.txt              # Python依赖
└── README_CN.md                  # 本文件
```

## 安装

1. **克隆仓库**:
   ```bash
   git clone https://github.com/JunjieSwen/BIFU.git
   cd Bifu
   ```

2. **安装依赖**:
   ```bash
   pip install -r requirements.txt
   ```

3. **准备数据集**:
   - 将图像组织到两个文件夹中：`georges` 和 `non_georges`
   - 将它们放置在 `data/` 目录中

## 使用方法

### 1. 数据准备

将数据集分割为训练/验证/测试集：

```bash
python utils/split_data.py --source_dir data/raw_data --output_dir data/split_data --splits "train:0.7,val:0.2,test:0.1"
```

### 2. 模型训练

训练ResNet50模型：

```bash
python src/train.py --data_dir data/split_data --num_epochs 100 --learning_rate 0.0005 --model_save_dir checkpoint/RESNET_03
```

**训练参数**:
- `--data_dir`: 分割数据集的路径
- `--num_epochs`: 训练轮数 (默认: 100)
- `--learning_rate`: 学习率 (默认: 0.0005)
- `--batch_size`: 批次大小 (默认: 32)
- `--patience`: 早停耐心值 (默认: 8)
- `--model_save_dir`: 保存模型检查点的目录

### 3. 模型评估

#### 基础评估
```bash
python src/evaluate.py --model_path checkpoint/RESNET_03/best_model.pth --data_dir data/split_data/test --output_dir results/basic_evaluation
```

#### 增强评估
```bash
python src/enhanced_evaluate.py --model_path checkpoint/RESNET_03/best_model.pth --data_dir data/split_data/test --output_dir results/enhanced_evaluation
```

### 4. 图像预测

#### 单张图像预测
```bash
python src/predict.py --model_path checkpoint/RESNET_03/best_model.pth --image_path path/to/image.jpg --class_names_path data/split_data/class_names.json --output_dir predictions
```

#### 批量预测
```bash
python src/predict.py --model_path checkpoint/RESNET_03/best_model.pth --image_path path/to/image_folder --class_names_path data/split_data/class_names.json --output_dir predictions
```

### 5. 指标可视化

生成综合指标图表：

```bash
python utils/plot_metrics.py --data_path results/enhanced_evaluation/evaluation_data.json --output_dir metrics_plots --plot_type all
```

## 模型架构

模型使用ResNet50作为骨干网络，配合自定义分类头：

```python
model.fc = nn.Sequential(
    nn.Dropout(0.6),
    nn.Linear(model.fc.in_features, 512),
    nn.BatchNorm1d(512),
    nn.ReLU(),
    nn.Dropout(0.42),
    nn.Linear(512, 256),
    nn.BatchNorm1d(256),
    nn.ReLU(),
    nn.Dropout(0.3),
    nn.Linear(256, num_classes)
)
```

## 数据增强

训练管道包含全面的数据增强：

- 随机调整大小裁剪
- 随机水平翻转
- 随机旋转
- 颜色抖动
- 随机仿射变换
- 随机灰度化
- 随机擦除

## 评估指标

系统提供全面的评估指标：

- **准确率**: 整体分类准确率
- **精确率**: 每类和加权精确率
- **召回率**: 每类和加权召回率
- **F1分数**: 每类和加权F1分数
- **ROC AUC**: ROC曲线下面积
- **混淆矩阵**: 详细分类分解
- **Cohen's Kappa**: 预测和实际标签之间的一致性

## 输出文件

### 训练输出
- `best_model.pth`: 最佳模型检查点
- `final_model.pth`: 最终模型检查点
- `loss_curve.png`: 训练/验证损失曲线
- `accuracy_curve.png`: 训练/验证准确率曲线

### 评估输出
- `classification_report.txt`: 详细分类报告
- `evaluation_data.json`: 用于可视化的评估数据
- `confusion_matrix.png`: 混淆矩阵可视化
- `prediction_visualization.png`: 样本预测可视化

### 增强评估输出
- `metrics_report.txt`: 综合指标报告
- `metrics_report.json`: JSON格式指标
- `confusion_matrix.png`: 增强混淆矩阵
- `roc_curve.png`: ROC曲线可视化
- `precision_recall_curve.png`: 精确率-召回率曲线
- `metrics_summary.png`: 综合指标总结

## 系统要求

- Python 3.7+
- PyTorch 1.8+
- torchvision 0.9+
- scikit-learn
- matplotlib
- seaborn
- numpy
- PIL
- tqdm



