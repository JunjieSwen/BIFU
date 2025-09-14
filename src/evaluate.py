import torch
import torch.nn as nn
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
import os
from tqdm import tqdm

def evaluate_model(model, data_loader, device):
    """Evaluate model performance on given data loader"""
    model.eval()
    
    all_preds = []
    all_labels = []
    all_probabilities = []
    
    # Use tqdm to show progress
    eval_bar = tqdm(data_loader, desc="Evaluating model")
    
    with torch.no_grad():
        for inputs, labels in eval_bar:
            inputs = inputs.to(device)
            labels = labels.to(device)
            
            outputs = model(inputs)
            probabilities = torch.softmax(outputs, dim=1)
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probabilities.extend(probabilities.cpu().numpy())
    
    # Calculate accuracy
    accuracy = accuracy_score(all_labels, all_preds)
    
    # Generate classification report
    target_names = data_loader.dataset.classes if hasattr(data_loader.dataset, 'classes') else None
    report = classification_report(all_labels, all_preds, target_names=target_names)
    
    return accuracy, report, all_labels, all_preds, all_probabilities

def plot_confusion_matrix(model, data_loader, device, save_path=None):
    """Plot confusion matrix"""
    model.eval()
    
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for inputs, labels in data_loader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    # Get class names
    class_names = data_loader.dataset.classes if hasattr(data_loader.dataset, 'classes') else None
    
    # Calculate confusion matrix
    cm = confusion_matrix(all_labels, all_preds)
    
    # Plot confusion matrix
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.title('Confusion Matrix')
    
    # Save image
    if save_path:
        plt.savefig(save_path)
        print(f"Confusion matrix saved to: {save_path}")
    
    plt.close()
    
    return cm

def visualize_predictions(model, data_loader, device, num_images=5, save_dir=None):
    """Visualize model prediction results"""
    # Create save directory if it doesn't exist
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
    
    # Get class names
    class_names = data_loader.dataset.classes if hasattr(data_loader.dataset, 'classes') else None
    
    # Collect all data
    all_images = []
    all_labels = []
    
    # Collect data
    with torch.no_grad():
        for images, labels in data_loader:
            all_images.append(images)
            all_labels.append(labels)
    
    # Merge all batch data
    all_images = torch.cat(all_images, dim=0)
    all_labels = torch.cat(all_labels, dim=0)
    
    # Randomly select samples
    indices = torch.randperm(len(all_images))[:num_images]
    images = all_images[indices].to(device)
    labels = all_labels[indices].to(device)
    
    # Get model predictions
    model.eval()
    with torch.no_grad():
        outputs = model(images)
        _, preds = torch.max(outputs, 1)
    
    # Denormalize images
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1).to(device)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1).to(device)
    
    images = images * std + mean
    images = images.clamp(0, 1)
    
    # Plot images and predictions
    fig = plt.figure(figsize=(15, 5 * (num_images // 3 + 1)))
    
    for i in range(num_images):
        ax = fig.add_subplot(num_images // 3 + 1, 3, i + 1)
        img = images[i].cpu().permute(1, 2, 0).numpy()
        ax.imshow(img)
        
        title_color = 'green' if preds[i] == labels[i] else 'red'
        
        if class_names:
            title = f'Pred: {class_names[preds[i]]}\nTrue: {class_names[labels[i]]}'
        else:
            title = f'Pred: {preds[i].item()}\nTrue: {labels[i].item()}'
        
        ax.set_title(title, color=title_color)
        ax.axis('off')
    
    plt.tight_layout()
    
    # Save image
    if save_dir:
        save_path = os.path.join(save_dir, 'prediction_visualization.png')
        plt.savefig(save_path)
        print(f"Prediction visualization saved to: {save_path}")
    
    plt.close()

def main():
    import argparse
    import torch
    from torchvision import models
    from torch.utils.data import DataLoader
    from torchvision import datasets, transforms
    import os
    
    parser = argparse.ArgumentParser(description='Evaluate model')
    parser.add_argument('--model_path', type=str, required=True, help='Model path')
    parser.add_argument('--data_dir', type=str, required=True, help='Test data directory')
    parser.add_argument('--batch_size', type=int, default=8, help='Batch size')
    parser.add_argument('--num_workers', type=int, default=0, help='Number of data loader worker threads')
    parser.add_argument('--output_dir', type=str, default='./results', help='Output directory')
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Check if CUDA is available
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Data transforms
    test_transforms = transforms.Compose([
        transforms.Resize((448,448)),
        # transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])
    
    # Load test dataset
    test_dataset = datasets.ImageFolder(args.data_dir, transform=test_transforms)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    
    # Get number of classes
    num_classes = len(test_dataset.classes)
    
    # Load model
    model = models.resnet50(pretrained=False)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    model.load_state_dict(torch.load(args.model_path))
    model = model.to(device)
    
    # Evaluate model
    accuracy, report, all_labels, all_preds, all_probabilities = evaluate_model(model, test_loader, device)
    print(f"Test accuracy: {accuracy:.4f}")
    print("Classification report:")
    print(report)
    
    # Save classification report
    report_path = os.path.join(args.output_dir, 'classification_report.txt')
    with open(report_path, 'w') as f:
        f.write(f"Test accuracy: {accuracy:.4f}\n")
        f.write("Classification report:\n")
        f.write(report)
    print(f"Classification report saved to: {report_path}")
    
    # Save evaluation data for subsequent plotting
    import json
    evaluation_data = {
        'y_true': all_labels,
        'y_pred': all_preds,
        'y_prob': all_probabilities,
        'class_names': test_dataset.classes,
        'accuracy': accuracy
    }
    data_path = os.path.join(args.output_dir, 'evaluation_data.json')
    with open(data_path, 'w') as f:
        json.dump(evaluation_data, f, indent=2)
    print(f"Evaluation data saved to: {data_path}")
    
    # Plot confusion matrix
    cm_path = os.path.join(args.output_dir, 'confusion_matrix.png')
    plot_confusion_matrix(model, test_loader, device, save_path=cm_path)
    
    # Visualize predictions
    visualize_predictions(model, test_loader, device, num_images=10, save_dir=args.output_dir)

if __name__ == "__main__":
    main() 