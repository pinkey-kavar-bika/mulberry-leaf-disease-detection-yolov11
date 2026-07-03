"""
Inference Pipeline for Mulberry Leaf Detection & Classification

This script provides a complete pipeline:
1. Input: Any leaf image
2. Step 1: Detect if it's a mulberry leaf
3. Step 2: If mulberry, classify as healthy or unhealthy
4. Output: Complete analysis result
"""

import os
from pathlib import Path
from dataclasses import dataclass
from typing import Optional, Tuple
import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO


@dataclass
class PredictionResult:
    """Container for prediction results."""
    is_mulberry: bool
    mulberry_confidence: float
    is_healthy: Optional[bool] = None
    health_confidence: Optional[float] = None
    error_message: Optional[str] = None
    
    def __str__(self):
        if self.error_message:
            return f"Error: {self.error_message}"
        
        result = []
        if self.is_mulberry:
            result.append(f"✅ Mulberry Leaf Detected (Confidence: {self.mulberry_confidence:.2%})")
            if self.is_healthy is not None:
                status = "Healthy 🌿" if self.is_healthy else "Unhealthy 🍂"
                result.append(f"   Health Status: {status} (Confidence: {self.health_confidence:.2%})")
        else:
            result.append(f"❌ Not a Mulberry Leaf (Confidence: {self.mulberry_confidence:.2%})")
        
        return "\n".join(result)
    
    def to_dict(self):
        """Convert to dictionary for JSON serialization."""
        return {
            "is_mulberry": self.is_mulberry,
            "mulberry_confidence": self.mulberry_confidence,
            "is_healthy": self.is_healthy,
            "health_confidence": self.health_confidence,
            "error_message": self.error_message
        }


class MulberryClassifier:
    """
    Two-stage classifier for mulberry leaf detection and health classification.
    
    Stage 1: Mulberry Detection (Is it a mulberry leaf?)
    Stage 2: Health Classification (Is the mulberry leaf healthy or unhealthy?)
    """
    
    def __init__(
        self,
        mulberry_detection_model: Optional[str] = None,
        health_classification_model: Optional[str] = None,
        confidence_threshold: float = 0.5
    ):
        """
        Initialize the classifier with trained models.
        
        Args:
            mulberry_detection_model: Path to mulberry detection model
            health_classification_model: Path to health classification model
            confidence_threshold: Minimum confidence for predictions
        """
        self.base_dir = Path(__file__).parent.parent
        self.models_dir = self.base_dir / "models"
        self.confidence_threshold = confidence_threshold
        
        # Default model paths
        if mulberry_detection_model is None:
            mulberry_detection_model = self.models_dir / "mulberry_detection" / "weights" / "best.pt"
        if health_classification_model is None:
            health_classification_model = self.models_dir / "health_classification" / "weights" / "best.pt"
        
        self.mulberry_model_path = Path(mulberry_detection_model)
        self.health_model_path = Path(health_classification_model)
        
        # Load models
        self.mulberry_model = None
        self.health_model = None
        self._load_models()
    
    def _load_models(self):
        """Load the trained models."""
        if self.mulberry_model_path.exists():
            print(f"Loading mulberry detection model: {self.mulberry_model_path}")
            self.mulberry_model = YOLO(str(self.mulberry_model_path))
        else:
            print(f"⚠️  Mulberry detection model not found: {self.mulberry_model_path}")
        
        if self.health_model_path.exists():
            print(f"Loading health classification model: {self.health_model_path}")
            self.health_model = YOLO(str(self.health_model_path))
        else:
            print(f"⚠️  Health classification model not found: {self.health_model_path}")
    
    def predict(self, image_input) -> PredictionResult:
        """
        Run the complete prediction pipeline.
        
        Args:
            image_input: Image path (str), PIL Image, or numpy array
            
        Returns:
            PredictionResult with detection and classification results
        """
        # Handle different input types
        if isinstance(image_input, str):
            if not Path(image_input).exists():
                return PredictionResult(
                    is_mulberry=False,
                    mulberry_confidence=0.0,
                    error_message=f"Image file not found: {image_input}"
                )
            image = Image.open(image_input)
        elif isinstance(image_input, np.ndarray):
            image = Image.fromarray(cv2.cvtColor(image_input, cv2.COLOR_BGR2RGB))
        elif isinstance(image_input, Image.Image):
            image = image_input
        else:
            return PredictionResult(
                is_mulberry=False,
                mulberry_confidence=0.0,
                error_message="Invalid image input type"
            )
        
        # Stage 1: Mulberry Detection
        if self.mulberry_model is None:
            return PredictionResult(
                is_mulberry=False,
                mulberry_confidence=0.0,
                error_message="Mulberry detection model not loaded. Please train the model first."
            )
        
        mulberry_result = self.mulberry_model.predict(image, verbose=False)[0]
        mulberry_probs = mulberry_result.probs
        
        # Get class names and find mulberry class
        class_names = mulberry_result.names
        mulberry_idx = None
        for idx, name in class_names.items():
            if name.lower() == "mulberry":
                mulberry_idx = idx
                break
        
        if mulberry_idx is None:
            # Assume class 1 is mulberry if not found by name
            mulberry_idx = 1 if len(class_names) > 1 else 0
        
        # Determine if it's mulberry
        is_mulberry = mulberry_probs.top1 == mulberry_idx
        mulberry_conf = float(mulberry_probs.data[mulberry_idx]) if mulberry_idx < len(mulberry_probs.data) else float(mulberry_probs.top1conf)
        
        if not is_mulberry:
            return PredictionResult(
                is_mulberry=False,
                mulberry_confidence=1.0 - mulberry_conf  # Confidence it's NOT mulberry
            )
        
        # Stage 2: Health Classification (only if mulberry detected)
        if self.health_model is None:
            return PredictionResult(
                is_mulberry=True,
                mulberry_confidence=mulberry_conf,
                error_message="Health classification model not loaded. Please train the model first."
            )
        
        health_result = self.health_model.predict(image, verbose=False)[0]
        health_probs = health_result.probs
        
        # Get class names and find healthy class
        health_class_names = health_result.names
        healthy_idx = None
        for idx, name in health_class_names.items():
            if name.lower() == "healthy":
                healthy_idx = idx
                break
        
        if healthy_idx is None:
            healthy_idx = 1 if len(health_class_names) > 1 else 0
        
        is_healthy = health_probs.top1 == healthy_idx
        health_conf = float(health_probs.data[healthy_idx]) if healthy_idx < len(health_probs.data) else float(health_probs.top1conf)
        
        if not is_healthy:
            health_conf = 1.0 - health_conf  # Confidence it's unhealthy
        
        return PredictionResult(
            is_mulberry=True,
            mulberry_confidence=mulberry_conf,
            is_healthy=is_healthy,
            health_confidence=health_conf if is_healthy else 1.0 - health_conf
        )
    
    def predict_batch(self, image_paths: list) -> list:
        """
        Run predictions on multiple images.
        
        Args:
            image_paths: List of image paths
            
        Returns:
            List of PredictionResult objects
        """
        results = []
        for path in image_paths:
            result = self.predict(path)
            results.append(result)
        return results


def main():
    """Command-line interface for predictions."""
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python predict.py <image_path> [image_path2 ...]")
        print("\nExample:")
        print("  python predict.py leaf1.jpg")
        print("  python predict.py images/test/*.jpg")
        return
    
    # Initialize classifier
    classifier = MulberryClassifier()
    
    # Process each image
    for image_path in sys.argv[1:]:
        print(f"\n{'='*50}")
        print(f"Analyzing: {image_path}")
        print('='*50)
        
        result = classifier.predict(image_path)
        print(result)


if __name__ == "__main__":
    main()


