"""
Training Script for Health Classification Model (Task 2)
Classifies: Healthy vs Unhealthy Mulberry Leaves

Uses YOLOv11 for classification
"""

import os
from pathlib import Path
from ultralytics import YOLO

# Configuration
BASE_DIR = Path(__file__).parent.parent
DATASET_PATH = BASE_DIR / "datasets" / "health_classification"
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(exist_ok=True)

# Training Hyperparameters
EPOCHS = 10
IMAGE_SIZE = 224  # Standard size for classification
BATCH_SIZE = 16
PATIENCE = 20  # Early stopping patience

# Model selection (YOLOv11 classification models)
# Options: yolo11n-cls, yolo11s-cls, yolo11m-cls, yolo11l-cls, yolo11x-cls
MODEL_NAME = "yolo11n-cls"  # nano model - fastest, good for starting


def train_health_classification():
    """Train the health classification model."""
    
    print("="*60)
    print("Training Health Classification Model (Task 2)")
    print("="*60)
    
    # Check if dataset exists
    if not DATASET_PATH.exists():
        print(f"\n❌ Dataset not found at: {DATASET_PATH}")
        print("Please run 'python scripts/prepare_data.py' first!")
        return None
    
    # Check for training data
    train_path = DATASET_PATH / "train"
    if not train_path.exists() or not any(train_path.iterdir()):
        print(f"\n❌ No training data found at: {train_path}")
        print("Please add images and run 'python scripts/prepare_data.py'")
        return None
    
    print(f"\n📁 Dataset: {DATASET_PATH}")
    print(f"🔧 Model: {MODEL_NAME}")
    print(f"📐 Image Size: {IMAGE_SIZE}")
    print(f"📦 Batch Size: {BATCH_SIZE}")
    print(f"🔄 Epochs: {EPOCHS}")
    
    # Count images in each class
    for split in ["train", "val"]:
        split_path = DATASET_PATH / split
        if split_path.exists():
            for class_dir in split_path.iterdir():
                if class_dir.is_dir():
                    count = len(list(class_dir.glob("*")))
                    print(f"   {split}/{class_dir.name}: {count} images")
    
    # Initialize model
    print(f"\n🚀 Loading {MODEL_NAME} model...")
    model = YOLO(f"{MODEL_NAME}.pt")
    
    # Train the model
    print("\n🏋️ Starting training...")
    results = model.train(
        data=str(DATASET_PATH),
        epochs=EPOCHS,
        imgsz=IMAGE_SIZE,
        batch=BATCH_SIZE,
        patience=PATIENCE,
        save=True,
        project=str(MODELS_DIR),
        name="health_classification",
        exist_ok=True,
        pretrained=True,
        optimizer="AdamW",
        lr0=0.001,
        lrf=0.01,
        weight_decay=0.0005,
        warmup_epochs=3,
        # Data augmentation for leaf images
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=15,  # Slight rotation
        translate=0.1,
        scale=0.5,
        flipud=0.5,
        fliplr=0.5,
        mosaic=0.0,  # Disable mosaic for classification
        mixup=0.1,
        erasing=0.1,  # Random erasing augmentation
    )
    
    # Get best model path
    best_model_path = MODELS_DIR / "health_classification" / "weights" / "best.pt"
    
    print("\n" + "="*60)
    print("✅ Training Complete!")
    print("="*60)
    print(f"\n📍 Best model saved at: {best_model_path}")
    print(f"📊 Training results: {MODELS_DIR / 'health_classification'}")
    
    # Validate the model
    print("\n📈 Running validation...")
    metrics = model.val()
    print(f"   Top-1 Accuracy: {metrics.top1:.4f}")
    print(f"   Top-5 Accuracy: {metrics.top5:.4f}")
    
    return best_model_path


def test_model(model_path, test_image_path=None):
    """Test the trained model on a sample image."""
    
    if not Path(model_path).exists():
        print(f"❌ Model not found: {model_path}")
        return
    
    model = YOLO(model_path)
    
    if test_image_path:
        results = model.predict(test_image_path, save=True)
        for result in results:
            probs = result.probs
            print(f"\nPrediction for: {test_image_path}")
            print(f"   Class: {result.names[probs.top1]}")
            print(f"   Confidence: {probs.top1conf:.4f}")
    else:
        print("\n💡 To test the model, run:")
        print(f"   python scripts/train_health_classification.py --test <image_path>")


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "--test":
        if len(sys.argv) > 2:
            model_path = MODELS_DIR / "health_classification" / "weights" / "best.pt"
            test_model(model_path, sys.argv[2])
        else:
            print("Please provide an image path: --test <image_path>")
    else:
        train_health_classification()


