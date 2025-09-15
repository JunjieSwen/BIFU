# 基于ResNet50的圣乔治图像识别实验报告

## 1 研究目标

本实验的主要目标是：
1. 构建一个高效的二分类图像识别系统
2. 验证ResNet50在特定领域图像分类任务中的有效性
3. 探索数据增强和正则化技术对模型性能的影响
4. 建立完整的模型训练和评估流程


## 2. 实验方法

### 2.1 模型架构设计

#### 2.1.1 骨干网络选择：ResNet50

本实验选择ResNet50作为骨干网络，主要基于以下考虑：

1. **性能与效率平衡**：ResNet50在计算复杂度和分类性能之间达到了良好的平衡
2. **残差连接机制**：通过残差连接解决了深度网络训练中的梯度消失问题
3. **预训练权重可用**：ImageNet预训练权重提供了良好的特征提取基础
4. **架构成熟稳定**：ResNet架构经过大量验证，具有良好的稳定性


#### 2.1.2 分类头设计

本实验尝试了两种分类头设计：


**方案一：简化分类头**
```python
model.fc = nn.Linear(2048, 2)  # 直接线性映射
```


**方案二：多层分类头**
```python
model.fc = nn.Sequential(
    nn.Dropout(0.6),                    # 高dropout率防止过拟合
    nn.Linear(2048, 512),               # 第一层降维
    nn.BatchNorm1d(512),               # 批归一化
    nn.ReLU(),                          # 激活函数
    nn.Dropout(0.42),                  # 中等dropout率
    nn.Linear(512, 256),               # 第二层降维
    nn.BatchNorm1d(256),               # 批归一化
    nn.ReLU(),                          # 激活函数
    nn.Dropout(0.3),                   # 较低dropout率
    nn.Linear(256, 2)                  # 输出层
)
```

**设计考虑：**

- **方案一**：简化结构，减少过拟合风险，提高训练稳定性
- **方案二**：通过渐进式降维和多层正则化提高模型表达能力

基于大量实验表明，当前很多特征提取模块采用预训练的resnet模型，只需要使用线性映射到分类类别数量即可，但是对于圣乔治二分类实验表明，出现较为严重的过拟合现象（./checkpoint/RESNET_02）；于是，为了使分类模型更稳定，采取了高dropout、多层降维的方法以提高模型的稳定性.

- **最终选择**：基于实验效果选择方案二，在保证性能的同时提高稳定性

### 3.1 数据集构建

初步的数据审查发现，部分图片存在争议性，并非是georges的图片出现在georgesz中，也许可能是我对相关的文化背景不了解，无法通过主观判断是否是georges,下面列出存在争议的图片：

non_georges in the georges folder

![NO](pic\045fee4943311234603fb1b63fd2aa3d.jpg "non_georges in the georges folder")

![NO](pic\4524465973100cfc885cf072cb8a53bf.jpg "non_georges in the georges folder")

![NO](pic\9147d7ebcd30d5465f0ef6a9a278b1e0.jpg "non_georges in the georges folder")

![NO](pic\979e2b510690575ebb88e933ae9f93c5.jpg "non_georges in the georges folder")

这些图片与绝大部分图片有较大的差异性，对分类模型可能会造成严重的影响，由于不能判断是误添加还是我对该文化的了解不足，本次实验并不做任何数据筛查工作。可当其作为干扰数据条件下分类模型的测试。


#### 3.2 数据集划分

本实验采用分层随机抽样的方法将数据集划分为训练集、验证集和测试集：

**数据集统计：**
| 数据集 | 比例 | 总样本数 | georges | non_georges |
|--------|------|----------|---------|-------------|
| 训练集 | 70%  | 3,990    | 1,652   | 2,338       |
| 验证集 | 20%  | 1,139    | 472     | 667         |
| 测试集 | 10%  | 569      | 235     | 334         |
| **总计** | **100%** | **5,698** | **2,359** | **3,339** |


#### 3.3 数据增强策略

本次实验数据尺度差异变化大，图片内容差异明显，图片风格差异大（如下图），对模型的分类效果产生一定的影响。

![georges](pic\4c488ad6f010876391a7017de578a451.jpg "georges")

![georges](pic\4bd369f4ae432a689ed707516269d161.jpg "georges")

![georges](pic\7c92ce9021eabc48afddded3a10e2d96.jpg "georges")

![georges](pic\50b7a5f8967dbe1fb400ff2b6ace7ab5.jpg "georges")

![georges](pic\189fa5eb141d8af1093af426cddd6079.jpg "georges")


为了提升模型的泛化能力，本实验设计了多层次的数据增强策略：

```python
train_transforms = transforms.Compose([
    transforms.Resize((256, 256)),                    # 先放大到256×256
    transforms.RandomResizedCrop(224, scale=(0.7, 1.0), ratio=(0.8, 1.2)),  # 随机裁剪
    transforms.RandomHorizontalFlip(p=0.5),           # 随机水平翻转
    transforms.RandomRotation(20),                    # 随机旋转±20度
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),  # 颜色抖动
    transforms.RandomAffine(degrees=15, translate=(0.15, 0.15), scale=(0.85, 1.15)),  # 仿射变换
    transforms.RandomGrayscale(p=0.1),               # 随机灰度化
    transforms.ToTensor(),                           # 转换为张量
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),  # ImageNet标准化
    transforms.RandomErasing(p=0.1, scale=(0.02, 0.33), ratio=(0.3, 3.3))  # 随机擦除
])
```

**验证/测试时处理：**
```python
val_test_transforms = transforms.Compose([
    transforms.Resize((224, 224)),                   # 直接调整到224×224
    transforms.ToTensor(),                           # 转换为张量
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])  # ImageNet标准化
])
```

**数据增强技术分析：**

| 增强技术 | 参数设置 | 作用机制 | 预期效果 |
|----------|----------|----------|----------|
| 随机裁剪 | scale=(0.7,1.0), ratio=(0.8,1.2) | 随机选择图像区域 | 增强位置不变性 |
| 水平翻转 | p=0.5 | 随机镜像翻转 | 增加样本多样性 |
| 随机旋转 | ±20度 | 随机角度旋转 | 增强旋转不变性 |
| 颜色抖动 | brightness=0.3, contrast=0.3 | 随机调整颜色 | 增强光照鲁棒性 |
| 仿射变换 | degrees=15, translate=0.15 | 几何变换 | 增强几何不变性 |
| 随机擦除 | p=0.1, scale=(0.02,0.33) | 随机遮挡区域 | 模拟遮挡情况 |

### 3.4 训练策略

#### 3.4.1 损失函数设计

针对数据集存在的类别不平衡问题（georges: 2,359, non_georges: 3,339），本实验采用加权交叉熵损失函数：

```python
# 计算类别权重
class_weights = compute_class_weight('balanced', classes=np.unique(train_labels), y=train_labels)
criterion = nn.CrossEntropyLoss(weight=class_weights)
```

**损失函数特点：**
1. **自动权重计算**：sklearn自动计算平衡权重，无需手动调参
2. **类别平衡**：给予少数类（georges）更高的权重
3. **梯度稳定**：交叉熵损失具有良好的梯度特性

#### 3.4.2 优化器配置

本实验采用AdamW优化器，相比传统Adam优化器具有更好的权重衰减效果：

```python
optimizer = optim.AdamW(
    model.parameters(), 
    lr=0.0005,           # 学习率
    weight_decay=2e-3     # L2正则化
)
```

**优化器优势：**
1. **自适应学习率**：为每个参数维护独立的学习率
2. **权重衰减**：L2正则化防止过拟合
3. **梯度稳定**：相比SGD更稳定，收敛更快
4. **参数高效**：内存使用效率高

#### 3.4.3 学习率调度

采用StepLR学习率调度器，在训练过程中逐步降低学习率：

```python
scheduler = torch.optim.lr_scheduler.StepLR(
    optimizer, 
    step_size=15,    # 每15个epoch降低学习率
    gamma=0.5        # 学习率减半
)
```

**调度策略分析：**
- **阶段性衰减**：训练初期使用较大学习率快速收敛，后期使用较小学习率精细调优
- **避免震荡**：防止学习率过大导致的训练不稳定
- **参数设置**：基于实验经验设置step_size=15和gamma=0.5

#### 3.4.4 早停机制

为了防止过拟合，本实验实现了早停机制：

```python
class EarlyStopping:
    def __init__(self, patience=8, verbose=True, delta=0):
        self.patience = patience      # 容忍轮数
        self.verbose = verbose        # 是否打印信息
        self.delta = delta           # 最小改善阈值
```


## 4. 实验结果与分析

### 4.1 整体性能指标

由于前期实验结果出现过拟合，并没有保存其pth文件进行分析，只保存部分损失图像（checkpoint/RESNET_02）；本次实验报告以（./checkpont/RESNET_03）进行分析。（由于算力和时间限制，并没有进行过多的调优，更换更多的模型测试）

![accuracy curve](checkpoint\RESNET_03\accuracy_curve.png "accuracy curve")

![loss curve](checkpoint\RESNET_03\loss_curve.png "loss curve")

![resnet50](checkpoint\RESNET_03\resnet50.png "resnet50")


本实验在测试集上获得了以下性能指标：

**主要性能指标：**
| 指标 | 数值 | 说明 |
|------|------|------|
| 准确率 (Accuracy) | 84.01% | 整体分类准确率 |
| 加权精确率 (Precision) | 83.98% | 考虑类别不平衡的精确率 |
| 加权召回率 (Recall) | 84.01% | 考虑类别不平衡的召回率 |
| 加权F1分数 | 83.99% | 精确率和召回率的调和平均 |
| ROC AUC | 0.908 | ROC曲线下面积，接近0.9表示优秀分类能力 |

**各类别详细性能：**
| 类别 | 精确率 | 召回率 | F1分数 | 样本数 |
|------|--------|--------|--------|--------|
| georges | 81.03% | 80.00% | 80.51% | 235 |
| non_georges | 86.05% | 86.83% | 86.44% | 334 |

### 4.2 性能分析

**实验结果分析：**
测试的结果保存在:./enhanced_results

confusion matrix

![confusion matrix](enhanced_results\confusion_matrix.png "confusion matrix")

PR
![PR](enhanced_results\precision_recall_curve.png "PR")


ROC
![ROC](enhanced_results\roc_curve.png "ROC")



1. **整体性能优秀**：
   - 84.01%的准确率在二分类任务中表现良好
   - ROC AUC达到0.908，接近0.9的优秀水平

2. **类别性能分析**：
   - **non_georges类别**：性能更优（F1=86.44%），可能因为样本数量更多
   - **georges类别**：性能略低（F1=80.51%），但仍在可接受范围内
   - **类别平衡**：两个类别的性能差异较小，说明模型没有严重偏向

3. **模型泛化能力**：
   - 验证集和测试集性能接近，表明模型具有良好的泛化能力
   - 数据增强策略有效提升了模型的鲁棒性



### 5.讨论

本次分类任务数据差异性较大，尺度不同，目标主体不突出等因素影响模型的分类结果，为了后续优化分类模型，可以按照以下几个方向改进：
  
  1.数据筛查:筛除不符合要求的图片或者分类错误的图片，明确类别

  2.模型改进：对于多尺度问题，可以设计多尺度分类模块，例如：特征金字塔，注意力机制等模块提高对尺度不一图片的分类结果，对于目标主体不突出问题，或者单张图片出现多个物体等:可以采取使用目标检测等方法。

  由于本次实验算力、时间有限，并没有采用更多先进的模型，只是根据经验选择较优的通用分类模型。后续可以尝试vision Transformer（VIT）等其他模型或改进方法来提高模型的分类性能

  3.训练方法改进：当前模型的训练结果还存在不稳定等因素，后期可以对该训练方法进行调优，如修改损失函数，调度器，学习率等，前提是要保证数据集的准确干净

  （上述内容仅个人观点）

---

**实验环境：**
- 硬件：NVIDIA GeForce RTX 4060
- 数据集：5,698张图像（georges: 2,359, non_georges: 3,339）

