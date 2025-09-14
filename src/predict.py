#!/usr/bin/env python
# -*- coding: utf-8 -*-
#
# Copyright © https://github.com/JunjieSwen
# Created: 2025/9/13
# Last Modified: 2025/9/13
# Description: Bifu project file
#
import os
import argparse
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np
import json
import shutil


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='Use ResNet50 model to predict images')
    parser.add_argument('--model_path', type=str, required=True, help='Model path')
    parser.add_argument('--image_path', type=str, required=True, help='Image folder path to predict')
    parser.add_argument('--class_names_path', type=str, required=True, help='Class names JSON file path')
    parser.add_argument('--output_dir', type=str, default='./predictions', help='Output directory')
    return parser.parse_args()


def load_model(model_path, num_classes):
    """Load model with same architecture as training"""
    try:
        model = models.resnet50(pretrained=False)
        # Match the training model architecture with dropout
        model.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(model.fc.in_features, num_classes)
        )
        
        # Load model state dict
        state_dict = torch.load(model_path, map_location='cpu')
        model.load_state_dict(state_dict)
        
        # Set to evaluation mode
        model.eval()
        
        print(f"Successfully loaded model from {model_path}")
        print(f"Model architecture: ResNet50 with {num_classes} output classes")
        
        return model
    except Exception as e:
        print(f"Error loading model: {e}")
        return None


def load_class_names(class_names_path):
    """Load class names from JSON file"""
    if class_names_path and os.path.isfile(class_names_path):
        try:
            with open(class_names_path, 'r', encoding='utf-8') as f:
                class_names = json.load(f)
            print(f"Successfully loaded {len(class_names)} class names: {list(class_names.values())}")
            return class_names
        except Exception as e:
            print(f"Error loading class names: {e}")
            return None
    else:
        print(f"Class names file not found: {class_names_path}")
        return None

def preprocess_image(image_path):
    """Preprocess image to match training preprocessing"""
    # Data transforms (same as validation/test transforms in training)
    preprocess = transforms.Compose([
        transforms.Resize((224, 224)),  # Match training size
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # Open image
    image = Image.open(image_path).convert('RGB')

    # Apply preprocessing
    input_tensor = preprocess(image)
    input_batch = input_tensor.unsqueeze(0)  # Add batch dimension

    return input_batch, image


def predict_image(model, image_path, class_names, device, topk=3):
    """Predict single image"""
    # Preprocess image
    input_batch, original_image = preprocess_image(image_path)
    input_batch = input_batch.to(device)

    # Predict
    with torch.no_grad():
        output = model(input_batch)
        probabilities = torch.nn.functional.softmax(output[0], dim=0)

    # Get top k predictions
    topk_probs, topk_indices = torch.topk(probabilities, topk)

    # Convert to numpy arrays
    topk_probs = topk_probs.cpu().numpy()
    topk_indices = topk_indices.cpu().numpy()

    # Get class names (convert numpy arrays to int for dictionary keys)
    if class_names:
        topk_class_names = [class_names[str(int(idx))] for idx in topk_indices]
    else:
        topk_class_names = [f"Class {int(idx)}" for idx in topk_indices]

    return topk_probs, topk_class_names, original_image


def visualize_prediction(image, probs, classes, output_path=None):
    """Visualize prediction results"""
    # Create figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Display image
    ax1.imshow(image)
    ax1.axis('off')
    ax1.set_title('Input Image')

    # Display prediction results
    y_pos = np.arange(len(classes))
    ax2.barh(y_pos, probs * 100, align='center')
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(classes)
    ax2.set_xlabel('Probability (%)')
    ax2.set_title('Prediction Results')
    ax2.set_xlim(0, 100)

    # Adjust layout
    plt.tight_layout()

    # Save figure
    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        plt.savefig(output_path)
        print(f"Prediction result saved to: {output_path}")

    plt.close()


def process_directory(model, directory_path, class_names, device, output_dir):
    """Process all images in directory and save to corresponding class folders"""
    image_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.gif', '.tiff')

    # Get all images in directory
    try:
        image_files = [os.path.join(directory_path, f) for f in os.listdir(directory_path)
                       if os.path.isfile(os.path.join(directory_path, f)) and
                       f.lower().endswith(image_extensions)]
    except Exception as e:
        print(f"Error reading directory {directory_path}: {e}")
        return

    if not image_files:
        print(f"Warning: No image files found in directory {directory_path}")
        return

    print(f"Found {len(image_files)} images to process...")
    
    # Process each image
    for i, image_path in enumerate(image_files, 1):
        try:
            # Predict image
            input_batch, _ = preprocess_image(image_path)
            input_batch = input_batch.to(device)

            # Prediction
            with torch.no_grad():
                output = model(input_batch)
                probabilities = torch.nn.functional.softmax(output[0], dim=0)

            # Get prediction results
            top_prob, top_idx = torch.max(probabilities, 0)
            top_prob = top_prob.cpu().numpy()
            top_idx = top_idx.cpu().numpy()

            # Get class name (convert numpy array to int for dictionary key)
            predicted_class = class_names[str(int(top_idx))] if class_names else f"Class {int(top_idx)}"

            # Create class folder
            class_dir = os.path.join(output_dir, predicted_class)
            os.makedirs(class_dir, exist_ok=True)

            # Copy image to corresponding class folder
            dest_path = os.path.join(class_dir, os.path.basename(image_path))
            shutil.copy2(image_path, dest_path)

            print(f"[{i}/{len(image_files)}] {os.path.basename(image_path)} -> {predicted_class} (confidence: {top_prob * 100:.2f}%)")
            
        except Exception as e:
            print(f"Error processing {os.path.basename(image_path)}: {e}")
            continue
    
    print(f"Processing completed! Results saved to {output_dir}")


def main():
    # Parse command line arguments
    args = parse_args()

    # Create output directory
    if args.output_dir:
        os.makedirs(args.output_dir, exist_ok=True)

    # Load class names
    class_names = load_class_names(args.class_names_path)
    if not class_names:
        print("Error: Unable to load class names file")
        return

    # Determine number of classes
    num_classes = len(class_names)

    # Check CUDA availability
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load model
    model = load_model(args.model_path, num_classes)
    if model is None:
        print("Error: Failed to load model")
        return
    
    model = model.to(device)

    # Process image directory
    if os.path.isdir(args.image_path):
        process_directory(model, args.image_path, class_names, device, args.output_dir)
    else:
        print(f"Error: Input path is not a directory: {args.image_path}")


if __name__ == "__main__":
    main()