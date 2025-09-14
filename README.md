# Bifu - Binary Image Classification Project

A comprehensive binary image classification project using ResNet50 for Saint George detection.

## Project Overview

This project implements a binary image classification system to determine whether an image contains Saint George (positive class) or not (negative class). The system uses a ResNet50-based deep learning model with advanced data augmentation and evaluation capabilities.

## Features

- **Deep Learning Model**: ResNet50 with custom classification head
- **Data Augmentation**: Comprehensive augmentation pipeline for better generalization
- **Model Training**: Advanced training with early stopping, class balancing, and learning rate scheduling
- **Evaluation**: Multiple evaluation metrics including accuracy, precision, recall, F1-score, ROC AUC
- **Visualization**: Comprehensive plotting of metrics, confusion matrices, and performance charts
- **Prediction**: Single image and batch prediction capabilities

## Project Structure

```
Bifu/
├── src/                          # Source code
│   ├── train.py                  # Model training script
│   ├── evaluate.py               # Basic model evaluation
│   ├── enhanced_evaluate.py      # Advanced evaluation with metrics
│   └── predict.py                # Image prediction script
├── utils/                        # Utility scripts
│   ├── split_data.py             # Dataset splitting utility
│   └── plot_metrics.py           # Metrics visualization
├── data/                         # Data directory
│   └── split_data/               # Split dataset
│       ├── train/                # Training data
│       ├── val/                  # Validation data
│       └── test/                 # Test data
├── checkpoint/                   # Model checkpoints
│   ├── RESNET/                   # Model checkpoints
│   ├── RESNET_02/
│   └── RESNET_03/
├── enhanced_results/             # Evaluation results
├── requirements.txt              # Python dependencies
└── README.md                     # This file
```

## Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/JunjieSwen/BIFU.git
   cd Bifu
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Prepare your dataset**:
   - Organize your images into two folders: `georges` and `non_georges`
   - Place them in the `data/` directory

## Usage

### 1. Data Preparation

Split your dataset into train/validation/test sets:

```bash
python utils/split_data.py --source_dir data/raw_data --output_dir data/split_data --splits "train:0.7,val:0.2,test:0.1"
```

### 2. Model Training

Train the ResNet50 model:

```bash
python src/train.py --data_dir data/split_data --num_epochs 100 --learning_rate 0.0005 --model_save_dir checkpoint/RESNET_03
```

**Training Parameters**:
- `--data_dir`: Path to split dataset
- `--num_epochs`: Number of training epochs (default: 100)
- `--learning_rate`: Learning rate (default: 0.0005)
- `--batch_size`: Batch size (default: 32)
- `--patience`: Early stopping patience (default: 8)
- `--model_save_dir`: Directory to save model checkpoints

### 3. Model Evaluation

#### Basic Evaluation
```bash
python src/evaluate.py --model_path checkpoint/RESNET_03/best_model.pth --data_dir data/split_data/test --output_dir results/basic_evaluation
```

#### Enhanced Evaluation
```bash
python src/enhanced_evaluate.py --model_path checkpoint/RESNET_03/best_model.pth --data_dir data/split_data/test --output_dir results/enhanced_evaluation
```

### 4. Image Prediction

#### Single Image Prediction
```bash
python src/predict.py --model_path checkpoint/RESNET_03/best_model.pth --image_path path/to/image.jpg --class_names_path data/split_data/class_names.json --output_dir predictions
```

#### Batch Prediction
```bash
python src/predict.py --model_path checkpoint/RESNET_03/best_model.pth --image_path path/to/image_folder --class_names_path data/split_data/class_names.json --output_dir predictions
```

### 5. Metrics Visualization

Generate comprehensive metrics plots:

```bash
python utils/plot_metrics.py --data_path results/enhanced_evaluation/evaluation_data.json --output_dir metrics_plots --plot_type all
```

## Model Architecture

The model uses ResNet50 as the backbone with a custom classification head:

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

## Data Augmentation

The training pipeline includes comprehensive data augmentation:

- Random Resized Crop
- Random Horizontal Flip
- Random Rotation
- Color Jitter
- Random Affine
- Random Grayscale
- Random Erasing

## Evaluation Metrics

The system provides comprehensive evaluation metrics:

- **Accuracy**: Overall classification accuracy
- **Precision**: Per-class and weighted precision
- **Recall**: Per-class and weighted recall
- **F1-Score**: Per-class and weighted F1-score
- **ROC AUC**: Area under the ROC curve
- **Confusion Matrix**: Detailed classification breakdown
- **Cohen's Kappa**: Agreement between predicted and actual labels

## Output Files

### Training Outputs
- `best_model.pth`: Best model checkpoint
- `final_model.pth`: Final model checkpoint
- `loss_curve.png`: Training/validation loss curves
- `accuracy_curve.png`: Training/validation accuracy curves

### Evaluation Outputs
- `classification_report.txt`: Detailed classification report
- `evaluation_data.json`: Evaluation data for visualization
- `confusion_matrix.png`: Confusion matrix visualization
- `prediction_visualization.png`: Sample prediction visualizations

### Enhanced Evaluation Outputs
- `metrics_report.txt`: Comprehensive metrics report
- `metrics_report.json`: JSON format metrics
- `confusion_matrix.png`: Enhanced confusion matrix
- `roc_curve.png`: ROC curve visualization
- `precision_recall_curve.png`: Precision-recall curve
- `metrics_summary.png`: Comprehensive metrics summary

## Requirements

- Python 3.7+
- PyTorch 1.8+
- torchvision 0.9+
- scikit-learn
- matplotlib
- seaborn
- numpy
- PIL
- tqdm



