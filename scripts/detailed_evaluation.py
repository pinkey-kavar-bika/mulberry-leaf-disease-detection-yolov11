"""
Detailed Evaluation Script with Complete Calculations

This script provides comprehensive evaluation with all metrics
and step-by-step calculations for transparency.
"""

import os
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report, 
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score
)
from ultralytics import YOLO
from PIL import Image
from tqdm import tqdm
import pandas as pd


BASE_DIR = Path(__file__).parent.parent
MODELS_DIR = BASE_DIR / "models"
DATASETS_DIR = BASE_DIR / "datasets"


def calculate_metrics_manual(y_true, y_pred, class_names):
    """
    Manually calculate all metrics with detailed explanations.
    
    Returns a dictionary with all calculated metrics.
    """
    n_classes = len(class_names)
    metrics = {}
    
    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred, labels=range(n_classes))
    metrics['confusion_matrix'] = cm
    
    # Calculate TP, TN, FP, FN for each class
    for class_idx, class_name in enumerate(class_names):
        tp = cm[class_idx, class_idx]
        fn = sum(cm[class_idx, :]) - tp
        fp = sum(cm[:, class_idx]) - tp
        tn = np.sum(cm) - tp - fn - fp
        
        # Precision
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        
        # Recall
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        
        # F1-Score
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        
        # Specificity
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        
        # Store metrics
        metrics[class_name] = {
            'TP': int(tp),
            'TN': int(tn),
            'FP': int(fp),
            'FN': int(fn),
            'Precision': precision,
            'Recall': recall,
            'F1-Score': f1,
            'Specificity': specificity,
            'Support': int(tp + fn)
        }
    
    # Overall Accuracy
    accuracy = accuracy_score(y_true, y_pred)
    metrics['overall_accuracy'] = accuracy
    
    # Macro Average (unweighted mean)
    macro_precision = np.mean([metrics[class_name]['Precision'] for class_name in class_names])
    macro_recall = np.mean([metrics[class_name]['Recall'] for class_name in class_names])
    macro_f1 = np.mean([metrics[class_name]['F1-Score'] for class_name in class_names])
    
    metrics['macro_avg'] = {
        'Precision': macro_precision,
        'Recall': macro_recall,
        'F1-Score': macro_f1
    }
    
    # Weighted Average (weighted by support)
    total_support = sum(metrics[class_name]['Support'] for class_name in class_names)
    weighted_precision = sum(
        metrics[class_name]['Precision'] * metrics[class_name]['Support'] 
        for class_name in class_names
    ) / total_support if total_support > 0 else 0
    
    weighted_recall = sum(
        metrics[class_name]['Recall'] * metrics[class_name]['Support'] 
        for class_name in class_names
    ) / total_support if total_support > 0 else 0
    
    weighted_f1 = sum(
        metrics[class_name]['F1-Score'] * metrics[class_name]['Support'] 
        for class_name in class_names
    ) / total_support if total_support > 0 else 0
    
    metrics['weighted_avg'] = {
        'Precision': weighted_precision,
        'Recall': weighted_recall,
        'F1-Score': weighted_f1
    }
    
    return metrics


def print_detailed_metrics(metrics, class_names, model_name):
    """Print detailed metrics with calculations."""
    
    print("\n" + "="*70)
    print(f"DETAILED EVALUATION METRICS: {model_name}")
    print("="*70)
    
    # Overall Accuracy
    print(f"\n📊 OVERALL ACCURACY")
    print(f"   Accuracy = (TP + TN) / Total")
    print(f"   Accuracy = {metrics['overall_accuracy']:.4f} ({metrics['overall_accuracy']*100:.2f}%)")
    
    # Per-class metrics
    print(f"\n📋 PER-CLASS METRICS")
    print("-"*70)
    
    for class_name in class_names:
        class_metrics = metrics[class_name]
        print(f"\n🔹 Class: {class_name.upper()}")
        print(f"   Support (Total samples): {class_metrics['Support']}")
        print(f"\n   Confusion Matrix Values:")
        print(f"      True Positives (TP):  {class_metrics['TP']}")
        print(f"      True Negatives (TN):  {class_metrics['TN']}")
        print(f"      False Positives (FP): {class_metrics['FP']}")
        print(f"      False Negatives (FN): {class_metrics['FN']}")
        
        print(f"\n   Calculations:")
        print(f"      Precision = TP / (TP + FP)")
        print(f"                = {class_metrics['TP']} / ({class_metrics['TP']} + {class_metrics['FP']})")
        print(f"                = {class_metrics['TP']} / {class_metrics['TP'] + class_metrics['FP']}")
        print(f"                = {class_metrics['Precision']:.4f} ({class_metrics['Precision']*100:.2f}%)")
        
        print(f"\n      Recall = TP / (TP + FN)")
        print(f"             = {class_metrics['TP']} / ({class_metrics['TP']} + {class_metrics['FN']})")
        print(f"             = {class_metrics['TP']} / {class_metrics['TP'] + class_metrics['FN']}")
        print(f"             = {class_metrics['Recall']:.4f} ({class_metrics['Recall']*100:.2f}%)")
        
        print(f"\n      F1-Score = 2 × (Precision × Recall) / (Precision + Recall)")
        print(f"                = 2 × ({class_metrics['Precision']:.4f} × {class_metrics['Recall']:.4f}) / ({class_metrics['Precision']:.4f} + {class_metrics['Recall']:.4f})")
        print(f"                = 2 × {class_metrics['Precision'] * class_metrics['Recall']:.4f} / {class_metrics['Precision'] + class_metrics['Recall']:.4f}")
        print(f"                = {class_metrics['F1-Score']:.4f} ({class_metrics['F1-Score']*100:.2f}%)")
        
        print(f"\n      Specificity = TN / (TN + FP)")
        print(f"                  = {class_metrics['TN']} / ({class_metrics['TN']} + {class_metrics['FP']})")
        print(f"                  = {class_metrics['TN']} / {class_metrics['TN'] + class_metrics['FP']}")
        print(f"                  = {class_metrics['Specificity']:.4f} ({class_metrics['Specificity']*100:.2f}%)")
    
    # Averages
    print(f"\n📈 AVERAGE METRICS")
    print("-"*70)
    print(f"\n   Macro Average (Unweighted mean across classes):")
    print(f"      Precision: {metrics['macro_avg']['Precision']:.4f}")
    print(f"      Recall:    {metrics['macro_avg']['Recall']:.4f}")
    print(f"      F1-Score:  {metrics['macro_avg']['F1-Score']:.4f}")
    
    print(f"\n   Weighted Average (Weighted by support):")
    print(f"      Precision: {metrics['weighted_avg']['Precision']:.4f}")
    print(f"      Recall:    {metrics['weighted_avg']['Recall']:.4f}")
    print(f"      F1-Score:  {metrics['weighted_avg']['F1-Score']:.4f}")


def evaluate_model_detailed(model_name, dataset_name):
    """
    Comprehensive evaluation with detailed calculations.
    """
    print(f"\n{'='*70}")
    print(f"EVALUATING: {model_name}")
    print(f"{'='*70}")
    
    model_path = MODELS_DIR / model_name / "weights" / "best.pt"
    dataset_path = DATASETS_DIR / dataset_name / "val"
    
    if not model_path.exists():
        print(f"❌ Model not found: {model_path}")
        print("   Please train the model first.")
        return None
    
    if not dataset_path.exists():
        print(f"❌ Validation data not found: {dataset_path}")
        return None
    
    # Load model
    print(f"\n📦 Loading model: {model_path}")
    model = YOLO(str(model_path))
    
    # Get class names
    class_names = list(model.names.values())
    print(f"   Classes: {class_names}")
    
    # Collect predictions
    y_true = []
    y_pred = []
    confidences = []
    all_probs = []
    
    print("\n🔍 Running predictions on validation set...")
    
    for class_idx, class_name in enumerate(class_names):
        class_dir = dataset_path / class_name
        if not class_dir.exists():
            continue
        
        image_files = list(class_dir.glob("*.*"))
        image_files = [f for f in image_files if f.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}]
        
        for img_path in tqdm(image_files, desc=f"Processing {class_name}"):
            try:
                results = model.predict(str(img_path), verbose=False)[0]
                pred_class = results.probs.top1
                confidence = float(results.probs.top1conf)
                probs = results.probs.data.cpu().numpy()
                
                y_true.append(class_idx)
                y_pred.append(pred_class)
                confidences.append(confidence)
                all_probs.append(probs)
            except Exception as e:
                print(f"   Error processing {img_path}: {e}")
    
    if len(y_true) == 0:
        print("❌ No images found for evaluation!")
        return None
    
    # Convert to numpy arrays
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    confidences = np.array(confidences)
    all_probs = np.array(all_probs)
    
    # Calculate detailed metrics
    metrics = calculate_metrics_manual(y_true, y_pred, class_names)
    
    # Print detailed metrics
    print_detailed_metrics(metrics, class_names, model_name)
    
    # Confidence statistics
    print(f"\n📊 CONFIDENCE STATISTICS")
    print("-"*70)
    print(f"   Mean Confidence:     {np.mean(confidences):.4f} ({np.mean(confidences)*100:.2f}%)")
    print(f"   Median Confidence:   {np.median(confidences):.4f} ({np.median(confidences)*100:.2f}%)")
    print(f"   Std Deviation:      {np.std(confidences):.4f}")
    print(f"   Min Confidence:     {np.min(confidences):.4f} ({np.min(confidences)*100:.2f}%)")
    print(f"   Max Confidence:     {np.max(confidences):.4f} ({np.max(confidences)*100:.2f}%)")
    
    # Confidence by class
    print(f"\n   Confidence by Class:")
    for class_idx, class_name in enumerate(class_names):
        class_mask = y_true == class_idx
        if np.sum(class_mask) > 0:
            class_conf = confidences[class_mask]
            print(f"      {class_name}: {np.mean(class_conf):.4f} ± {np.std(class_conf):.4f}")
    
    # Visualizations
    output_dir = MODELS_DIR / model_name
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Confusion Matrix
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        metrics['confusion_matrix'],
        annot=True,
        fmt='d',
        cmap='Greens',
        xticklabels=class_names,
        yticklabels=class_names,
        cbar_kws={'label': 'Count'}
    )
    plt.title(f'Confusion Matrix - {model_name}\nAccuracy: {metrics["overall_accuracy"]:.2%}')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.tight_layout()
    plt.savefig(output_dir / "confusion_matrix_detailed.png", dpi=150)
    print(f"\n📈 Confusion matrix saved: {output_dir / 'confusion_matrix_detailed.png'}")
    plt.close()
    
    # Confidence Distribution
    plt.figure(figsize=(12, 6))
    for class_idx, class_name in enumerate(class_names):
        class_mask = y_true == class_idx
        if np.sum(class_mask) > 0:
            class_conf = confidences[class_mask]
            plt.hist(class_conf, bins=20, alpha=0.6, label=class_name, edgecolor='black')
    
    plt.title(f'Confidence Distribution - {model_name}')
    plt.xlabel('Confidence Score')
    plt.ylabel('Frequency')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / "confidence_distribution_detailed.png", dpi=150)
    print(f"📈 Confidence distribution saved: {output_dir / 'confidence_distribution_detailed.png'}")
    plt.close()
    
    # Metrics Summary Table
    summary_data = []
    for class_name in class_names:
        class_metrics = metrics[class_name]
        summary_data.append({
            'Class': class_name,
            'Precision': f"{class_metrics['Precision']:.4f}",
            'Recall': f"{class_metrics['Recall']:.4f}",
            'F1-Score': f"{class_metrics['F1-Score']:.4f}",
            'Support': class_metrics['Support']
        })
    
    df = pd.DataFrame(summary_data)
    df.to_csv(output_dir / "metrics_summary.csv", index=False)
    print(f"📊 Metrics summary saved: {output_dir / 'metrics_summary.csv'}")
    
    return metrics


def main():
    """Run detailed evaluation for all models."""
    print("="*70)
    print("DETAILED MODEL EVALUATION WITH COMPLETE CALCULATIONS")
    print("="*70)
    
    results = {}
    
    # Evaluate mulberry detection
    print("\n" + "="*70)
    results['mulberry_detection'] = evaluate_model_detailed(
        "mulberry_detection", 
        "mulberry_detection"
    )
    
    # Evaluate health classification
    print("\n" + "="*70)
    results['health_classification'] = evaluate_model_detailed(
        "health_classification", 
        "health_classification"
    )
    
    # Summary
    print("\n" + "="*70)
    print("EVALUATION SUMMARY")
    print("="*70)
    
    if results['mulberry_detection']:
        print(f"\n✅ Mulberry Detection:")
        print(f"   Accuracy: {results['mulberry_detection']['overall_accuracy']:.2%}")
    
    if results['health_classification']:
        print(f"\n✅ Health Classification:")
        print(f"   Accuracy: {results['health_classification']['overall_accuracy']:.2%}")
    
    print("\n" + "="*70)
    print("✅ Detailed evaluation complete!")
    print("="*70)
    print("\n📁 All results and visualizations saved in models/ directory")


if __name__ == "__main__":
    main()


