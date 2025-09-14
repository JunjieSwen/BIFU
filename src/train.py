import os
import time
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from sympy import true
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
# import timm
import matplotlib
matplotlib.use('TkAgg')
from tqdm import tqdm


def parse_args():
    parser = argparse.ArgumentParser(description='Image Classification using ResNet50')
    parser.add_argument('--data_dir', type=str, default=r'D:\2025\Project\Bifu\data\split_data', help='Dataset root directory')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--num_workers', type=int, default=0, help='Number of data loader worker threads')
    parser.add_argument('--num_epochs', type=int, default=100, help='Number of training epochs')
    parser.add_argument('--learning_rate', type=float, default=0.0005, help='Learning rate')
    parser.add_argument('--model_save_dir', type=str, default='./checkpoint/RESNET_03', help='Model save directory')
    parser.add_argument('--pretrained', action='store_true', help='Whether to use pretrained weights')
    parser.add_argument('--patience', type=int, default=8, help='Early stopping patience')
    parser.add_argument('--weight_decay', type=float, default=2e-3, help='Weight decay for regularization')
    parser.add_argument('--dropout_prob', type=float, default=0.6, help='Dropout probability')

    # device
    parser.add_argument('--use_gpu', type=bool, default=True, help='Whether to use GPU for training')
    parser.add_argument('--gpu', type=int, default=0, help='GPU device ID')
    parser.add_argument('--use_multi_gpu', type=int, default=False, help='Use multiple GPUs')
    parser.add_argument('--devices', type=str, default='0', help='Device IDs for multiple GPUs')

    return parser.parse_args()

class EarlyStopping:
    def __init__(self, patience=10, verbose=False, delta=0):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.Inf
        self.delta = delta
        self.best_model_state = None

    def __call__(self, val_loss, model):
        score = -val_loss

        if self.best_score is None:
            self.best_score = score
            self.best_model_state = model.state_dict().copy()
        elif score < self.best_score + self.delta:
            self.counter += 1
            if self.verbose:
                print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.best_model_state = model.state_dict().copy()
            self.counter = 0

    def save_checkpoint(self, val_loss, model):
        """Save best model"""
        if val_loss < self.val_loss_min:
            if self.verbose:
                print(f'Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}). Saving model ...')
            self.val_loss_min = val_loss
            return True
        return False


def get_data_transforms():
    """Define data transforms and augmentation"""
    # Enhanced data augmentation for training set (anti-overfitting)
    train_transforms = transforms.Compose([
        transforms.Resize((256, 256)),  # Resize to larger size first
        transforms.RandomResizedCrop(224, scale=(0.7, 1.0), ratio=(0.8, 1.2)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(20),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
        transforms.RandomAffine(degrees=15, translate=(0.15, 0.15), scale=(0.85, 1.15)),
        transforms.RandomGrayscale(p=0.1),  # Add grayscale variation
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=0.1, scale=(0.02, 0.33), ratio=(0.3, 3.3))  # Random erasing
    ])

    # Data transforms for validation and test sets
    val_test_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])

    return train_transforms, val_test_transforms


def load_data(data_dir, batch_size, num_workers):
    """Load dataset"""
    train_transforms, val_test_transforms = get_data_transforms()

    # Load datasets
    train_dataset = datasets.ImageFolder(os.path.join(data_dir, 'train'), transform=train_transforms)
    val_dataset = datasets.ImageFolder(os.path.join(data_dir, 'val'), transform=val_test_transforms)
    test_dataset = datasets.ImageFolder(os.path.join(data_dir, 'test'), transform=val_test_transforms)

    # Create data loaders with enhanced settings
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    # Get class names
    class_names = train_dataset.classes

    print(f"Dataset loaded successfully, number of classes: {len(class_names)}")
    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    print(f"Test samples: {len(test_dataset)}")
    print(f"Class information: {class_names}")

    return train_loader, val_loader, test_loader, class_names


def build_model(num_classes, pretrained=True, dropout_prob=0.6):
    """Build ResNet50 model with enhanced regularization"""
    model = models.resnet50(pretrained=pretrained)
    
    # Freeze early layers for better generalization
    if pretrained:
        for param in model.layer1.parameters():
            param.requires_grad = False
        for param in model.layer2.parameters():
            param.requires_grad = False
    
    # Enhanced classification head with stronger regularization
    model.fc = nn.Sequential(
        nn.Dropout(dropout_prob),
        nn.Linear(model.fc.in_features, 512),
        nn.BatchNorm1d(512),
        nn.ReLU(),
        nn.Dropout(dropout_prob * 0.7),
        nn.Linear(512, 256),
        nn.BatchNorm1d(256),
        nn.ReLU(),
        nn.Dropout(dropout_prob * 0.5),
        nn.Linear(256, num_classes)
    )
    return model


def train_model(args, model, train_loader, val_loader, criterion, optimizer, scheduler, num_epochs, device,
                model_save_dir):
    """Train the model"""
    best_acc = 0.0
    train_losses = []
    train_accs = []
    val_losses = []
    val_accs = []

    early_stopping = EarlyStopping(patience=args.patience, verbose=True, delta=0)

    for epoch in range(num_epochs):
        print(f'Epoch {epoch + 1}/{num_epochs}')
        print('-' * 30)

        # Training phase
        model.train()
        running_loss = 0.0
        running_corrects = 0

        # Use tqdm to create progress bar
        train_bar = tqdm(train_loader, desc=f"Training Epoch {epoch + 1}/{num_epochs}")

        for inputs, labels in train_bar:
            inputs = inputs.to(device)
            labels = labels.to(device)

            # Zero gradients
            optimizer.zero_grad()

            # Forward pass
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            loss = criterion(outputs, labels)

            # Backward pass and optimization
            loss.backward()
            optimizer.step()

            # Statistics
            running_loss += loss.item() * inputs.size(0)
            running_corrects += torch.sum(preds == labels.data)

            # Update progress bar
            train_bar.set_postfix(loss=loss.item(), acc=torch.sum(preds == labels.data).item() / inputs.size(0))

        # Apply learning rate scheduler
        if scheduler is not None and not isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            scheduler.step()

        epoch_loss = running_loss / len(train_loader.dataset)
        epoch_acc = running_corrects.double() / len(train_loader.dataset)

        train_losses.append(epoch_loss)
        train_accs.append(epoch_acc.item())

        print(f'Training Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}')

        # Validation phase
        model.eval()
        running_loss = 0.0
        running_corrects = 0

        # Use tqdm to create progress bar
        val_bar = tqdm(val_loader, desc=f"Validation Epoch {epoch + 1}/{num_epochs}")

        with torch.no_grad():
            for inputs, labels in val_bar:
                inputs = inputs.to(device)
                labels = labels.to(device)

                # Forward pass
                outputs = model(inputs)
                _, preds = torch.max(outputs, 1)
                loss = criterion(outputs, labels)

                # Statistics
                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)

                # Update progress bar
                val_bar.set_postfix(loss=loss.item(), acc=torch.sum(preds == labels.data).item() / inputs.size(0))

        epoch_loss = running_loss / len(val_loader.dataset)
        epoch_acc = running_corrects.double() / len(val_loader.dataset)

        val_losses.append(epoch_loss)
        val_accs.append(epoch_acc.item())

        print(f'Validation Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}')
        
        # If using ReduceLROnPlateau, call scheduler.step() here with validation loss
        if scheduler is not None and isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            scheduler.step(epoch_loss)

        # Early stopping check
        early_stopping(epoch_loss, model)
        
        # Save best model
        if early_stopping.save_checkpoint(epoch_loss, model):
            # Create directory if it doesn't exist
            os.makedirs(model_save_dir, exist_ok=True)
            model_path = os.path.join(model_save_dir, f'best_model.pth')
            torch.save(model.state_dict(), model_path)
            print(f'Best model saved: {model_path}')

        if early_stopping.early_stop:
            print("Early stopping triggered!")
            # Restore best model
            model.load_state_dict(early_stopping.best_model_state)
            break

        print()

    # Save final model
    final_model_path = os.path.join(model_save_dir, 'final_model.pth')
    torch.save(model.state_dict(), final_model_path)
    print(f'Final model saved: {final_model_path}')

    # Return training history
    history = {
        'train_loss': train_losses,
        'train_acc': train_accs,
        'val_loss': val_losses,
        'val_acc': val_accs
    }

    return history


def plot_training_history(history, save_dir):
    """Plot training history charts"""
    # Create directory for saving charts
    os.makedirs(save_dir, exist_ok=True)

    # Plot loss curves
    plt.figure(figsize=(10, 5))
    plt.plot(history['train_loss'], label='Training Loss')
    plt.plot(history['val_loss'], label='Validation Loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    loss_path = os.path.join(save_dir, 'loss_curve.png')
    plt.savefig(loss_path)
    plt.close()

    # Plot accuracy curves
    plt.figure(figsize=(10, 5))
    plt.plot(history['train_acc'], label='Training Accuracy')
    plt.plot(history['val_acc'], label='Validation Accuracy')
    plt.title('Training and Validation Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    acc_path = os.path.join(save_dir, 'accuracy_curve.png')
    plt.savefig(acc_path)
    plt.close()

    print(f"Training history charts saved to: {save_dir}")


def main():
    args = parse_args()

    # Define training device
    if torch.cuda.is_available() and args.use_gpu:
        args.device = torch.device('cuda:{}'.format(args.gpu))
    else:
        args.device = torch.device('cpu')
    print(f"Using device: {args.device}")
    
    # Multi-GPU training
    if args.use_gpu and args.use_multi_gpu:
        args.devices = args.devices.replace(' ', '')
        devices_id = args.devices.split(',')
        args.devices_ids = [int(id_) for id_ in devices_id]
        args.gpu = args.devices_ids[0]

    # Load data
    train_loader, val_loader, test_loader, class_names = load_data(args.data_dir, args.batch_size, args.num_workers)

    # Build model
    model = build_model(num_classes=len(class_names), pretrained=args.pretrained, dropout_prob=args.dropout_prob)
    model = model.to(args.device)

    # Define loss function with class weights for imbalanced data
    from sklearn.utils.class_weight import compute_class_weight
    import numpy as np
    
    # Calculate class weights for imbalanced dataset
    train_labels = []
    for _, labels in train_loader:
        train_labels.extend(labels.numpy())
    train_labels = np.array(train_labels)
    
    class_weights = compute_class_weight(
        'balanced',
        classes=np.unique(train_labels),
        y=train_labels
    )
    class_weights = torch.FloatTensor(class_weights).to(args.device)
    
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)

    # Use StepLR for more conservative and stable training
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=15, gamma=0.5
    )
    # Alternative schedulers:
    # scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2)
    # scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=args.learning_rate, epochs=args.num_epochs, steps_per_epoch=len(train_loader))
    
    # Train model
    start_time = time.time()
    history = train_model(
        args=args,
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        num_epochs=args.num_epochs,
        device=args.device,
        model_save_dir=args.model_save_dir
    )
    end_time = time.time()

    print(f"Training completed, total time: {(end_time - start_time) / 60:.2f} minutes")

    # Plot training history
    plot_training_history(history, args.model_save_dir)

    # Load best model and evaluate on test set
    best_model_path = os.path.join(args.model_save_dir, f'best_model.pth')
    model.load_state_dict(torch.load(best_model_path))

    # Evaluate model on test set
    from evaluate import evaluate_model
    test_acc, test_report = evaluate_model(model, test_loader, args.device)

    print(f"Test accuracy: {test_acc:.4f}")
    print("Classification report:")
    print(test_report)
    # Clear memory
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main() 