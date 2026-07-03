"""
Data Augmentation Script for Mulberry Leaf Dataset

Use this script to augment your dataset if you have limited images.
Generates additional training images using various transformations.
"""

import os
from pathlib import Path
import random
import cv2
import numpy as np
from PIL import Image
import albumentations as A
from tqdm import tqdm

# Configuration
RANDOM_SEED = 42
AUGMENTATIONS_PER_IMAGE = 3  # Number of augmented images per original

BASE_DIR = Path(__file__).parent.parent
RAW_DATA_DIR = BASE_DIR / "raw_data"
AUGMENTED_DIR = BASE_DIR / "raw_data_augmented"

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


def get_augmentation_pipeline():
    """Create augmentation pipeline for leaf images."""
    return A.Compose([
        # Geometric transformations
        A.RandomRotate90(p=0.5),
        A.Flip(p=0.5),
        A.ShiftScaleRotate(
            shift_limit=0.1,
            scale_limit=0.2,
            rotate_limit=30,
            p=0.7
        ),
        
        # Color transformations
        A.OneOf([
            A.RandomBrightnessContrast(
                brightness_limit=0.2,
                contrast_limit=0.2,
                p=1
            ),
            A.HueSaturationValue(
                hue_shift_limit=10,
                sat_shift_limit=20,
                val_shift_limit=20,
                p=1
            ),
        ], p=0.8),
        
        # Noise and blur
        A.OneOf([
            A.GaussNoise(var_limit=(10, 50), p=1),
            A.GaussianBlur(blur_limit=(3, 5), p=1),
            A.MotionBlur(blur_limit=5, p=1),
        ], p=0.3),
        
        # Additional transformations
        A.OneOf([
            A.OpticalDistortion(p=1),
            A.GridDistortion(p=1),
            A.ElasticTransform(p=1),
        ], p=0.2),
        
        # Random crop and resize
        A.RandomResizedCrop(
            height=224,
            width=224,
            scale=(0.8, 1.0),
            p=0.5
        ),
    ])


def augment_directory(input_dir, output_dir, augmentations_per_image=3):
    """
    Augment all images in a directory.
    
    Args:
        input_dir: Source directory with original images
        output_dir: Destination directory for augmented images
        augmentations_per_image: Number of augmented versions per image
    """
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    
    if not input_dir.exists():
        print(f"❌ Input directory not found: {input_dir}")
        return 0
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Get image files
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
    image_files = [f for f in input_dir.iterdir() 
                   if f.is_file() and f.suffix.lower() in image_extensions]
    
    if not image_files:
        print(f"   No images found in: {input_dir}")
        return 0
    
    # Get augmentation pipeline
    transform = get_augmentation_pipeline()
    
    # Process images
    augmented_count = 0
    
    for img_path in tqdm(image_files, desc=f"Augmenting {input_dir.name}"):
        try:
            # Load image
            image = cv2.imread(str(img_path))
            if image is None:
                continue
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Copy original
            original_output = output_dir / img_path.name
            cv2.imwrite(str(original_output), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
            
            # Generate augmented versions
            for i in range(augmentations_per_image):
                augmented = transform(image=image)['image']
                
                # Create output filename
                stem = img_path.stem
                suffix = img_path.suffix
                aug_name = f"{stem}_aug{i+1}{suffix}"
                aug_path = output_dir / aug_name
                
                # Save augmented image
                cv2.imwrite(str(aug_path), cv2.cvtColor(augmented, cv2.COLOR_RGB2BGR))
                augmented_count += 1
                
        except Exception as e:
            print(f"   Error processing {img_path}: {e}")
    
    return augmented_count


def main():
    """Augment all data directories."""
    print("="*60)
    print("Data Augmentation for Mulberry Leaf Dataset")
    print("="*60)
    
    if not RAW_DATA_DIR.exists():
        print(f"\n❌ Raw data directory not found: {RAW_DATA_DIR}")
        print("   Please add your images first.")
        return
    
    total_augmented = 0
    
    # Augment healthy mulberry leaves
    healthy_in = RAW_DATA_DIR / "mulberry" / "healthy"
    healthy_out = AUGMENTED_DIR / "mulberry" / "healthy"
    print(f"\n📁 Augmenting healthy mulberry leaves...")
    count = augment_directory(healthy_in, healthy_out, AUGMENTATIONS_PER_IMAGE)
    total_augmented += count
    print(f"   Generated {count} augmented images")
    
    # Augment unhealthy mulberry leaves
    unhealthy_in = RAW_DATA_DIR / "mulberry" / "unhealthy"
    unhealthy_out = AUGMENTED_DIR / "mulberry" / "unhealthy"
    print(f"\n📁 Augmenting unhealthy mulberry leaves...")
    count = augment_directory(unhealthy_in, unhealthy_out, AUGMENTATIONS_PER_IMAGE)
    total_augmented += count
    print(f"   Generated {count} augmented images")
    
    # Augment not_mulberry leaves (if exists)
    not_mulberry_in = RAW_DATA_DIR / "not_mulberry"
    not_mulberry_out = AUGMENTED_DIR / "not_mulberry"
    if not_mulberry_in.exists():
        print(f"\n📁 Augmenting not_mulberry leaves...")
        count = augment_directory(not_mulberry_in, not_mulberry_out, AUGMENTATIONS_PER_IMAGE)
        total_augmented += count
        print(f"   Generated {count} augmented images")
    
    print("\n" + "="*60)
    print(f"✅ Augmentation complete!")
    print(f"   Total augmented images: {total_augmented}")
    print("="*60)
    print(f"\n📍 Augmented data saved to: {AUGMENTED_DIR}")
    print("\nTo use augmented data, update prepare_data.py to point to:")
    print(f"   RAW_DATA_DIR = Path('{AUGMENTED_DIR}')")


if __name__ == "__main__":
    main()




















