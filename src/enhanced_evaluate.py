#!/usr/bin/env python
# -*- coding: utf-8 -*-
# test for bifu

import os
import argparse
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, precision_recall_curve, auc,
    confusion_matrix, classification_report, cohen_kappa_score
)
from torchvision import models, transforms, datasets
from torch.utils.data import DataLoader
from tqdm import tqdm
import json
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Set English font
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

def load_model(model_path, num_classes, device):
    """Load trained model"""
    print(f"Loading model: {model_path}")
    
    # Create model architecture (consistent with training)
    model = models.resnet50(pretrained=False)
    
    # Build the same classification head as training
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
    
    # Load model weights
    model.load_state_dict(torch.load(model_path, map_location=device))
    model = model.to(device)
    model.eval()
    
    print("Model loaded successfully!")
    return model

def get_data_transforms():
    """Get data transforms"""
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

def evaluate_model_detailed(model, data_loader, device):
    """Detailed model performance evaluation"""
    model.eval()
    
    all_preds = []
    all_labels = []
    all_probabilities = []
    
    print("Evaluating model...")
    
    with torch.no_grad():
        for inputs, labels in tqdm(data_loader, desc="Evaluation progress"):
            inputs = inputs.to(device)
            labels = labels.to(device)
            
            # Get model output
            outputs = model(inputs)
            probabilities = torch.softmax(outputs, dim=1)
            _, predictions = torch.max(outputs, 1)
            
            all_preds.extend(predictions.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probabilities.extend(probabilities.cpu().numpy())
    
    # Convert to numpy arrays
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probabilities = np.array(all_probabilities)
    
    return all_labels, all_preds, all_probabilities

def calculate_metrics(y_true, y_pred, y_prob, class_names):
    """Calculate detailed evaluation metrics"""
    print("Calculating evaluation metrics...")
    
    # Basic metrics
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average='weighted')
    recall = recall_score(y_true, y_pred, average='weighted')
    f1 = f1_score(y_true, y_pred, average='weighted')
    kappa = cohen_kappa_score(y_true, y_pred)
    
    # Binary classification metrics
    if len(class_names) == 2:
        # For binary classification, use positive class (index 1) probability
        roc_auc = roc_auc_score(y_true, y_prob[:, 1])
        precision_0 = precision_score(y_true, y_pred, pos_label=0)
        recall_0 = recall_score(y_true, y_pred, pos_label=0)
        f1_0 = f1_score(y_true, y_pred, pos_label=0)
        precision_1 = precision_score(y_true, y_pred, pos_label=1)
        recall_1 = recall_score(y_true, y_pred, pos_label=1)
        f1_1 = f1_score(y_true, y_pred, pos_label=1)
        
        metrics = {
            'accuracy': accuracy,
            'precision_weighted': precision,
            'recall_weighted': recall,
            'f1_weighted': f1,
            'cohen_kappa': kappa,
            'roc_auc': roc_auc,
            'precision_0': precision_0,
            'recall_0': recall_0,
            'f1_0': f1_0,
            'precision_1': precision_1,
            'recall_1': recall_1,
            'f1_1': f1_1
        }
    else:
        # Multi-class metrics
        roc_auc = roc_auc_score(y_true, y_prob, multi_class='ovr')
        metrics = {
            'accuracy': accuracy,
            'precision_weighted': precision,
            'recall_weighted': recall,
            'f1_weighted': f1,
            'cohen_kappa': kappa,
            'roc_auc': roc_auc
        }
    
    return metrics

def plot_confusion_matrix(y_true, y_pred, class_names, save_path):
    """Plot confusion matrix"""
    print("Plotting confusion matrix...")
    
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix', fontsize=16, fontweight='bold')
    plt.xlabel('Predicted Label', fontsize=14)
    plt.ylabel('True Label', fontsize=14)
    
    # Add percentage annotations
    cm_percent = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j+0.5, i+0.7, f'({cm_percent[i,j]:.1f}%)', 
                    ha='center', va='center', fontsize=10, color='red')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Confusion matrix saved to: {save_path}")

def plot_roc_curve(y_true, y_prob, class_names, save_path):
    """Plot ROC curve"""
    print("Plotting ROC curve...")
    
    if len(class_names) == 2:
        # Binary classification ROC curve
        fpr, tpr, _ = roc_curve(y_true, y_prob[:, 1])
        roc_auc = auc(fpr, tpr)
        
        plt.figure(figsize=(10, 8))
        plt.plot(fpr, tpr, color='darkorange', lw=2, 
                label=f'ROC Curve (AUC = {roc_auc:.3f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', 
                label='Random Classifier (AUC = 0.500)')
        
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate (FPR)', fontsize=14)
        plt.ylabel('True Positive Rate (TPR)', fontsize=14)
        plt.title('ROC Curve', fontsize=16, fontweight='bold')
        plt.legend(loc="lower right", fontsize=12)
        plt.grid(True, alpha=0.3)
    else:
        # Multi-class ROC curve
        plt.figure(figsize=(10, 8))
        for i, class_name in enumerate(class_names):
            fpr, tpr, _ = roc_curve(y_true == i, y_prob[:, i])
            roc_auc = auc(fpr, tpr)
            plt.plot(fpr, tpr, lw=2, 
                    label=f'{class_name} (AUC = {roc_auc:.3f})')
        
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', 
                label='Random Classifier (AUC = 0.500)')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate (FPR)', fontsize=14)
        plt.ylabel('True Positive Rate (TPR)', fontsize=14)
        plt.title('Multi-class ROC Curve', fontsize=16, fontweight='bold')
        plt.legend(loc="lower right", fontsize=12)
        plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"ROC curve saved to: {save_path}")

def plot_precision_recall_curve(y_true, y_prob, class_names, save_path):
    """Plot precision-recall curve"""
    print("Plotting precision-recall curve...")
    
    if len(class_names) == 2:
        # Binary classification PR curve
        precision, recall, _ = precision_recall_curve(y_true, y_prob[:, 1])
        pr_auc = auc(recall, precision)
        
        plt.figure(figsize=(10, 8))
        plt.plot(recall, precision, color='darkorange', lw=2,
                label=f'PR Curve (AUC = {pr_auc:.3f})')
        
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('Recall', fontsize=14)
        plt.ylabel('Precision', fontsize=14)
        plt.title('Precision-Recall Curve', fontsize=16, fontweight='bold')
        plt.legend(loc="lower left", fontsize=12)
        plt.grid(True, alpha=0.3)
    else:
        # Multi-class PR curve
        plt.figure(figsize=(10, 8))
        for i, class_name in enumerate(class_names):
            precision, recall, _ = precision_recall_curve(y_true == i, y_prob[:, i])
            pr_auc = auc(recall, precision)
            plt.plot(recall, precision, lw=2,
                    label=f'{class_name} (AUC = {pr_auc:.3f})')
        
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('Recall', fontsize=14)
        plt.ylabel('Precision', fontsize=14)
        plt.title('Multi-class Precision-Recall Curve', fontsize=16, fontweight='bold')
        plt.legend(loc="lower left", fontsize=12)
        plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Precision-recall curve saved to: {save_path}")

def plot_metrics_summary(metrics, class_names, save_path):
    """Plot metrics summary chart"""
    print("Plotting metrics summary chart...")
    
    # Create subplots
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 1. Basic metrics bar chart
    ax1 = axes[0, 0]
    basic_metrics = ['accuracy', 'precision_weighted', 'recall_weighted', 'f1_weighted', 'cohen_kappa']
    basic_values = [metrics[m] for m in basic_metrics]
    basic_labels = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'Kappa']
    
    bars = ax1.bar(basic_labels, basic_values, color=['skyblue', 'lightcoral', 'lightgreen', 'gold', 'plum'])
    ax1.set_title('Basic Evaluation Metrics', fontsize=14, fontweight='bold')
    ax1.set_ylabel('Score', fontsize=12)
    ax1.set_ylim(0, 1)

    for bar, value in zip(bars, basic_values):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{value:.3f}', ha='center', va='bottom', fontweight='bold')

    ax1.tick_params(axis='x', rotation=45)
    
    # 2. ROC AUC
    ax2 = axes[0, 1]
    if 'roc_auc' in metrics:
        ax2.bar(['ROC AUC'], [metrics['roc_auc']], color='orange')
        ax2.set_title('ROC AUC', fontsize=14, fontweight='bold')
        ax2.set_ylabel('AUC Score', fontsize=12)
        ax2.set_ylim(0, 1)
        ax2.text(0, metrics['roc_auc'] + 0.01, f'{metrics["roc_auc"]:.3f}', 
                ha='center', va='bottom', fontweight='bold')
    
    # 3. performancer
    ax3 = axes[1, 0]
    if len(class_names) == 2 and 'precision_0' in metrics:
        class_metrics = ['precision_0', 'recall_0', 'f1_0', 'precision_1', 'recall_1', 'f1_1']
        class_values = [metrics[m] for m in class_metrics]
        class_labels = [f'{class_names[0]}\nPrecision', f'{class_names[0]}\nRecall', f'{class_names[0]}\nF1',
                       f'{class_names[1]}\nPrecision', f'{class_names[1]}\nRecall', f'{class_names[1]}\nF1']
        
        bars = ax3.bar(class_labels, class_values, 
                      color=['lightblue', 'lightblue', 'lightblue', 'lightcoral', 'lightcoral', 'lightcoral'])
        ax3.set_title('Per-Class Performance Metrics', fontsize=14, fontweight='bold')
        ax3.set_ylabel('Score', fontsize=12)
        ax3.set_ylim(0, 1)
        
        # add numeric labels
        for bar, value in zip(bars, class_values):
            ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{value:.3f}', ha='center', va='bottom', fontweight='bold', fontsize=10)
        
        ax3.tick_params(axis='x', rotation=45)
    
    # 4. radar chart
    ax4 = axes[1, 1]
    if len(class_names) == 2:

        avg_precision = (metrics.get('precision_0', 0) + metrics.get('precision_1', 0)) / 2
        avg_recall = (metrics.get('recall_0', 0) + metrics.get('recall_1', 0)) / 2
        avg_f1 = (metrics.get('f1_0', 0) + metrics.get('f1_1', 0)) / 2
        
        categories = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC AUC']
        values = [metrics['accuracy'], avg_precision, avg_recall, avg_f1, metrics.get('roc_auc', 0)]
        
        # create radar chart
        angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
        values += values[:1]
        angles += angles[:1]
        
        ax4 = plt.subplot(2, 2, 4, projection='polar')
        ax4.plot(angles, values, 'o-', linewidth=2, color='red')
        ax4.fill(angles, values, alpha=0.25, color='red')
        ax4.set_xticks(angles[:-1])
        ax4.set_xticklabels(categories)
        ax4.set_ylim(0, 1)
        ax4.set_title('Performance Radar Chart', fontsize=14, fontweight='bold', pad=20)
        ax4.grid(True)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Metrics summary chart saved to: {save_path}")


def save_metrics_report(metrics, class_names, save_path):
    """Save detailed metrics report"""
    print("Saving metrics report...")
    
    report = {
        'evaluation_time': datetime.now().isoformat(),
        'class_names': class_names,
        'metrics': metrics
    }
    
    # Save JSON format
    json_path = save_path.replace('.txt', '.json')
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=4)
    
    # Save text format
    with open(save_path, 'w', encoding='utf-8') as f:
        f.write("=" * 60 + "\n")
        f.write("Model Evaluation Report\n")
        f.write("=" * 60 + "\n\n")
        
        f.write(f"Evaluation Time: {report['evaluation_time']}\n")
        f.write(f"Classes: {', '.join(class_names)}\n\n")
        
        f.write("Performance Metrics:\n")
        f.write("-" * 40 + "\n")
        for metric, value in metrics.items():
            f.write(f"{metric}: {value:.4f}\n")
        
        f.write("\nDetailed Analysis:\n")
        f.write("-" * 40 + "\n")
        f.write(f"Overall Accuracy: {metrics['accuracy']:.4f}\n")
        f.write(f"Weighted Precision: {metrics['precision_weighted']:.4f}\n")
        f.write(f"Weighted Recall: {metrics['recall_weighted']:.4f}\n")
        f.write(f"Weighted F1-Score: {metrics['f1_weighted']:.4f}\n")
        f.write(f"Cohen's Kappa: {metrics['cohen_kappa']:.4f}\n")
        
        if 'roc_auc' in metrics:
            f.write(f"ROC AUC: {metrics['roc_auc']:.4f}\n")
        
        if len(class_names) == 2 and 'precision_0' in metrics:
            f.write(f"\n{class_names[0]}performance:\n")
            f.write(f"  Precision    : {metrics['precision_0']:.4f}\n")
            f.write(f"  Recall : {metrics['recall_0']:.4f}\n")
            f.write(f"  F1 Score: {metrics['f1_0']:.4f}\n")
            
            f.write(f"\n{class_names[1]}performance:\n")
            f.write(f"  Precision: {metrics['precision_1']:.4f}\n")
            f.write(f"  Recall: {metrics['recall_1']:.4f}\n")
            f.write(f"  F1 Score: {metrics['f1_1']:.4f}\n")
    
    print(f"Metrics report saved to: {save_path}")
    print(f"JSON report saved to: {json_path}")

def main():
    parser = argparse.ArgumentParser(description='Enhanced model evaluation program')
    parser.add_argument('--model_path', type=str, required=True, help='Model path')
    parser.add_argument('--data_dir', type=str, required=True, help='Test data directory')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--num_workers', type=int, default=0, help='Number of data loader worker threads')
    parser.add_argument('--output_dir', type=str, default='./enhanced_results', help='Output directory')
    parser.add_argument('--class_names', type=str, nargs='+', default=['non_georges', 'georges'], 
                       help='Class names')
    
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    
    # Set device
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Data transforms
    test_transforms = get_data_transforms()
    
    # Load test data
    test_dataset = datasets.ImageFolder(args.data_dir, transform=test_transforms)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, 
                           shuffle=False, num_workers=args.num_workers)
    
    print(f"Test set size: {len(test_dataset)}")
    print(f"Classes: {test_dataset.classes}")
    
    # Load model
    model = load_model(args.model_path, len(test_dataset.classes), device)
    
    # Evaluate model
    y_true, y_pred, y_prob = evaluate_model_detailed(model, test_loader, device)
    
    # Calculate metrics
    metrics = calculate_metrics(y_true, y_pred, y_prob, test_dataset.classes)
    
    # Print results
    print("\n" + "="*60)
    print("Evaluation Results")
    print("="*60)
    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")
    
    # Generate charts
    print("\nGenerating visualization charts...")
    
    # Confusion matrix
    plot_confusion_matrix(y_true, y_pred, test_dataset.classes, 
                         os.path.join(args.output_dir, 'confusion_matrix.png'))
    
    # ROC curve
    plot_roc_curve(y_true, y_prob, test_dataset.classes,
                  os.path.join(args.output_dir, 'roc_curve.png'))
    
    # PR curve
    plot_precision_recall_curve(y_true, y_prob, test_dataset.classes,
                               os.path.join(args.output_dir, 'precision_recall_curve.png'))
    
    # Metrics summary
    plot_metrics_summary(metrics, test_dataset.classes,
                        os.path.join(args.output_dir, 'metrics_summary.png'))
    
    
    # Save report
    save_metrics_report(metrics, test_dataset.classes,
                       os.path.join(args.output_dir, 'metrics_report.txt'))
    
    print(f"\nAll results saved to: {args.output_dir}")
    print("Evaluation completed!")

if __name__ == "__main__":
    main()
