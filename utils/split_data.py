#!/usr/bin/env python
# -*- coding: utf-8 -*-
#
# Copyright © https://github.com/JunjieSwen
# Created: 2025/9/9
# Last Modified: 2025/9/9
# Description: Bifu project file
#
import os
import shutil
import argparse
import random
import json
from pathlib import Path
from tqdm import tqdm
from PIL import Image


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='Randomly split dataset by custom ratios')
    parser.add_argument('--source_dir', type=str, required=True, help='Source dataset directory')
    parser.add_argument('--output_dir', type=str, default='../data/split_data', help='Output directory')
    parser.add_argument('--splits', type=str, required=True,
                        help='Split ratios, format: "name:ratio,name:ratio", e.g., "train:0.7,val:0.2,test:0.1"')
    parser.add_argument('--img_size', type=int, default=None, help='Resize images (optional)')
    parser.add_argument('--random_seed', type=int, default=42, help='Random seed')
    parser.add_argument('--copy_mode', choices=['copy', 'move', 'symlink'], default='copy',
                        help='File processing mode: copy, move, or symlink')
    return parser.parse_args()


def is_valid_image(image_path):
    """Check if image is valid"""
    try:
        with Image.open(image_path) as img:
            img.verify()
        return True
    except Exception as e:
        print(f"Invalid image: {image_path}, error: {e}")
        return False


def parse_splits(splits_str):
    """Parse split ratio string"""
    splits = {}
    total_ratio = 0

    # Parse split ratios
    for split_pair in splits_str.split(','):
        name, ratio = split_pair.split(':')
        name = name.strip()
        ratio = float(ratio.strip())
        splits[name] = ratio
        total_ratio += ratio

    # Verify that ratio sum is close to 1
    if not (0.99 <= total_ratio <= 1.01):
        print(f"Warning: Split ratio sum is {total_ratio}, deviating from 1.0")
        # Normalize ratios
        for name in splits:
            splits[name] = splits[name] / total_ratio
        print(f"Normalized ratios: {splits}")

    return splits


def create_directory_structure(output_dir, split_names):
    """Create output directory structure"""
    # Create main directory
    os.makedirs(output_dir, exist_ok=True)

    # Create split directories
    split_dirs = {}
    for name in split_names:
        split_dir = os.path.join(output_dir, name)
        os.makedirs(split_dir, exist_ok=True)
        split_dirs[name] = split_dir

    return split_dirs


def split_dataset(source_dir, split_dirs, splits, img_size, copy_mode, random_seed=42):
    """Split dataset by ratios"""
    # Set random seed
    random.seed(random_seed)

    # Get all classes from source directory
    classes = [d for d in os.listdir(source_dir) if os.path.isdir(os.path.join(source_dir, d))]
    print(f"Found {len(classes)} classes: {classes}")

    # Create class directories
    for class_name in classes:
        for split_dir in split_dirs.values():
            os.makedirs(os.path.join(split_dir, class_name), exist_ok=True)

    # Process each class
    all_splits_count = {name: 0 for name in splits.keys()}
    class_stats = {}

    for class_name in classes:
        print(f"Processing class: {class_name}")
        class_dir = os.path.join(source_dir, class_name)

        # Get all images in this class
        image_files = [f for f in os.listdir(class_dir)
                       if os.path.isfile(os.path.join(class_dir, f)) and
                       f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif', '.tiff'))]

        # Filter invalid images
        valid_images = []
        for img_file in tqdm(image_files, desc=f"Validating images in {class_name}"):
            img_path = os.path.join(class_dir, img_file)
            if is_valid_image(img_path):
                valid_images.append(img_file)
            else:
                print(f"Skipping invalid image: {img_path}")

        print(f"Valid images in class {class_name}: {len(valid_images)}/{len(image_files)}")

        # Randomly shuffle image order
        random.shuffle(valid_images)

        # Calculate split points
        total_images = len(valid_images)
        split_points = [0]
        cumulative_ratio = 0

        for name, ratio in splits.items():
            cumulative_ratio += ratio
            split_point = int(total_images * cumulative_ratio)
            split_points.append(split_point)

        # Split dataset and record image count for each split
        split_images = {}
        class_split_stats = {}

        for i, name in enumerate(splits.keys()):
            start = split_points[i]
            end = split_points[i + 1]
            split_images[name] = valid_images[start:end]
            class_split_stats[name] = len(split_images[name])
            all_splits_count[name] += len(split_images[name])

        # Record class statistics
        class_stats[class_name] = class_split_stats

        # Output split statistics
        split_info = ", ".join([f"{name}: {len(imgs)} images" for name, imgs in split_images.items()])
        print(f"Class {class_name} split: {split_info}")

        # Process images
        for split_name, images in split_images.items():
            target_dir = split_dirs[split_name]

            for img_file in tqdm(images, desc=f"Processing {split_name}/{class_name} images"):
                src_path = os.path.join(class_dir, img_file)
                dst_path = os.path.join(target_dir, class_name, img_file)

                # Process files according to different copy modes
                if copy_mode == 'copy':
                    if img_size:
                        # Resize image if needed
                        with Image.open(src_path) as img:
                            img.thumbnail((img_size, img_size))
                            img.save(dst_path)
                    else:
                        # Direct copy
                        shutil.copy2(src_path, dst_path)

                elif copy_mode == 'move':
                    if img_size:
                        # Resize image if needed
                        with Image.open(src_path) as img:
                            img.thumbnail((img_size, img_size))
                            img.save(dst_path)
                        os.remove(src_path)
                    else:
                        # Direct move
                        shutil.move(src_path, dst_path)

                elif copy_mode == 'symlink':
                    # Create symbolic link (resizing not supported)
                    if os.path.exists(dst_path):
                        os.remove(dst_path)

                    # Get relative path
                    src_relative = os.path.relpath(src_path, os.path.dirname(dst_path))
                    try:
                        os.symlink(src_relative, dst_path)
                    except:
                        # Windows may need administrator privileges, fallback to copy if failed
                        print(f"Failed to create symbolic link, copying file instead: {dst_path}")
                        shutil.copy2(src_path, dst_path)

    return all_splits_count, class_stats


def save_stats(output_dir, all_splits_count, class_stats):
    """Save dataset statistics"""
    stats = {
        "summary": all_splits_count,
        "classes": class_stats
    }

    stats_path = os.path.join(output_dir, 'split_stats.json')
    with open(stats_path, 'w', encoding='utf-8') as f:
        json.dump(stats, f, ensure_ascii=False, indent=4)

    print(f"\nDataset statistics saved to: {stats_path}")


def main():
    """Main function"""
    args = parse_args()

    # Parse split ratios
    splits = parse_splits(args.splits)
    print(f"Dataset will be split into: {splits}")

    # Create output directory structure
    split_dirs = create_directory_structure(args.output_dir, splits.keys())

    # Split dataset
    all_splits_count, class_stats = split_dataset(
        args.source_dir,
        split_dirs,
        splits,
        args.img_size,
        args.copy_mode,
        args.random_seed
    )

    # Save statistics
    save_stats(args.output_dir, all_splits_count, class_stats)

    # Summarize split results
    print("\nDataset splitting completed!")
    total_images = sum(all_splits_count.values())

    for name, count in all_splits_count.items():
        actual_ratio = count / total_images if total_images > 0 else 0
        expected_ratio = splits[name]
        print(f"{name}: {count} images (actual ratio: {actual_ratio:.4f}, expected ratio: {expected_ratio:.4f})")

    print(f"Total: {total_images} images")
    print(f"Data has been {args.copy_mode} to {args.output_dir} directory")


if __name__ == "__main__":
    main()