# 📊 Complete Evaluation & Calculation Guide

This document explains how each part of the mulberry leaf detection and classification system is evaluated and calculated.

---

## 📋 Table of Contents

1. [Mulberry Detection Evaluation (Task 1)](#1-mulberry-detection-evaluation-task-1)
2. [Health Classification Evaluation (Task 2)](#2-health-classification-evaluation-task-2)
3. [Model Training Metrics](#3-model-training-metrics)
4. [Prediction Pipeline Calculations](#4-prediction-pipeline-calculations)
5. [Confidence Score Calculations](#5-confidence-score-calculations)
6. [Performance Metrics Explained](#6-performance-metrics-explained)

---

## 1. Mulberry Detection Evaluation (Task 1)

### 1.1 Problem Definition
- **Input**: Any leaf image
- **Output**: Binary classification (Mulberry or Not Mulberry)
- **Classes**: 
  - Class 0: `not_mulberry`
  - Class 1: `mulberry`

### 1.2 Evaluation Metrics

#### A. Accuracy
```
Accuracy = (True Positives + True Negatives) / Total Samples
         = (TP + TN) / (TP + TN + FP + FN)
```

**Example Calculation:**
- Total test images: 200
- Correctly identified as mulberry: 85
- Correctly identified as not_mulberry: 90
- Incorrectly identified as mulberry: 15
- Incorrectly identified as not_mulberry: 10

```
Accuracy = (85 + 90) / 200 = 175 / 200 = 0.875 = 87.5%
```

#### B. Precision (for Mulberry class)
```
Precision = True Positives / (True Positives + False Positives)
          = TP / (TP + FP)
```

**Example:**
```
Precision (Mulberry) = 85 / (85 + 15) = 85 / 100 = 0.85 = 85%
```

#### C. Recall (Sensitivity) (for Mulberry class)
```
Recall = True Positives / (True Positives + False Negatives)
       = TP / (TP + FN)
```

**Example:**
```
Recall (Mulberry) = 85 / (85 + 10) = 85 / 95 = 0.895 = 89.5%
```

#### D. F1-Score
```
F1-Score = 2 × (Precision × Recall) / (Precision + Recall)
         = 2 × (0.85 × 0.895) / (0.85 + 0.895)
         = 2 × 0.761 / 1.745
         = 0.872 = 87.2%
```

#### E. Confusion Matrix

|                    | Predicted: Not Mulberry | Predicted: Mulberry |
|--------------------|------------------------|---------------------|
| **Actual: Not Mulberry** | TN = 90                | FP = 15             |
| **Actual: Mulberry**     | FN = 10                | TP = 85             |

**From this matrix:**
- **True Positives (TP)**: 85 (Correctly identified as mulberry)
- **True Negatives (TN)**: 90 (Correctly identified as not_mulberry)
- **False Positives (FP)**: 15 (Incorrectly identified as mulberry)
- **False Negatives (FN)**: 10 (Incorrectly identified as not_mulberry)

---

## 2. Health Classification Evaluation (Task 2)

### 2.1 Problem Definition
- **Input**: Mulberry leaf image (only)
- **Output**: Binary classification (Healthy or Unhealthy)
- **Classes**:
  - Class 0: `unhealthy`
  - Class 1: `healthy`

### 2.2 Evaluation Metrics

#### A. Accuracy
```
Accuracy = (TP + TN) / Total Samples
```

**Example Calculation:**
- Total mulberry test images: 200
- Correctly identified as healthy: 95
- Correctly identified as unhealthy: 90
- Incorrectly identified as healthy: 10
- Incorrectly identified as unhealthy: 5

```
Accuracy = (95 + 90) / 200 = 185 / 200 = 0.925 = 92.5%
```

#### B. Precision (for Healthy class)
```
Precision (Healthy) = TP / (TP + FP)
                    = 95 / (95 + 10)
                    = 95 / 105
                    = 0.905 = 90.5%
```

#### C. Recall (for Healthy class)
```
Recall (Healthy) = TP / (TP + FN)
                 = 95 / (95 + 5)
                 = 95 / 100
                 = 0.95 = 95%
```

#### D. F1-Score (for Healthy class)
```
F1-Score (Healthy) = 2 × (Precision × Recall) / (Precision + Recall)
                   = 2 × (0.905 × 0.95) / (0.905 + 0.95)
                   = 2 × 0.860 / 1.855
                   = 0.927 = 92.7%
```

#### E. Confusion Matrix

|                    | Predicted: Unhealthy | Predicted: Healthy |
|--------------------|----------------------|--------------------|
| **Actual: Unhealthy** | TN = 90              | FP = 10            |
| **Actual: Healthy**   | FN = 5               | TP = 95            |

---

## 3. Model Training Metrics

### 3.1 Loss Functions

#### A. Cross-Entropy Loss (Classification Loss)
```
Loss = -Σ [y_true × log(y_pred) + (1 - y_true) × log(1 - y_pred)]
```

**For binary classification:**
```
Loss = -[y × log(ŷ) + (1 - y) × log(1 - ŷ)]
```

Where:
- `y` = true label (0 or 1)
- `ŷ` = predicted probability (0 to 1)

**Example:**
- True label: 1 (mulberry)
- Predicted probability: 0.85

```
Loss = -[1 × log(0.85) + 0 × log(0.15)]
     = -log(0.85)
     = -(-0.163)
     = 0.163
```

#### B. Training Loss Calculation
```
Training Loss = Average of all individual losses in a batch
              = (1/N) × Σ Loss_i
```

Where N = batch size

### 3.2 Validation Metrics During Training

#### A. Top-1 Accuracy
```
Top-1 Accuracy = (Number of correct predictions) / Total samples
```

**How it works:**
- Model outputs probabilities for each class
- Selects the class with highest probability
- Compares with true label

**Example:**
```
Predicted probabilities: [0.15, 0.85]
                        (not_mulberry, mulberry)
Predicted class: 1 (mulberry) - highest probability
True label: 1 (mulberry)
Result: Correct ✓
```

#### B. Top-5 Accuracy
```
Top-5 Accuracy = (Predictions where true class is in top 5) / Total
```

For binary classification, Top-5 = Top-1 (only 2 classes)

### 3.3 Learning Rate Schedule

```
Learning Rate at epoch t = Initial LR × (1 - t/T)^power
```

Where:
- Initial LR = 0.001
- T = total epochs
- power = decay factor

**Example (epoch 50 of 100):**
```
LR = 0.001 × (1 - 50/100)^1
  = 0.001 × 0.5
  = 0.0005
```

---

## 4. Prediction Pipeline Calculations

### 4.1 Two-Stage Pipeline

```
Input Image
    ↓
Stage 1: Mulberry Detection
    ↓
Is Mulberry? → NO → Output: "Not Mulberry"
    ↓ YES
Stage 2: Health Classification
    ↓
Output: "Healthy" or "Unhealthy"
```

### 4.2 Stage 1: Mulberry Detection

#### Step 1: Image Preprocessing
```
1. Resize to 224×224 pixels
2. Normalize pixel values: (pixel - mean) / std
   - Mean: [0.485, 0.456, 0.406] (ImageNet)
   - Std: [0.229, 0.224, 0.225] (ImageNet)
3. Convert to tensor format
```

#### Step 2: Forward Pass
```
Input: Image tensor [1, 3, 224, 224]
    ↓
YOLOv11 Model
    ↓
Output: Logits [1, 2]
    ↓
Softmax Activation
    ↓
Probabilities: [P(not_mulberry), P(mulberry)]
```

#### Step 3: Softmax Calculation
```
Softmax(x_i) = exp(x_i) / Σ exp(x_j)

Example:
Logits: [0.5, 2.3]
exp(0.5) = 1.649
exp(2.3) = 9.974
Sum = 11.623

P(not_mulberry) = 1.649 / 11.623 = 0.142
P(mulberry) = 9.974 / 11.623 = 0.858
```

#### Step 4: Prediction
```
Predicted Class = argmax(probabilities)
                = index of highest probability

Example:
Probabilities: [0.142, 0.858]
Predicted Class: 1 (mulberry)
Confidence: 0.858 (85.8%)
```

### 4.3 Stage 2: Health Classification

**Only executed if Stage 1 predicts "Mulberry"**

#### Same process as Stage 1:
```
Input: Same image
    ↓
YOLOv11 Health Model
    ↓
Output: Probabilities [P(unhealthy), P(healthy)]
    ↓
Prediction: argmax(probabilities)
```

**Example:**
```
Probabilities: [0.25, 0.75]
Predicted Class: 1 (healthy)
Confidence: 0.75 (75%)
```

---

## 5. Confidence Score Calculations

### 5.1 Confidence Score Definition

```
Confidence = Probability of predicted class
           = max(P(class_0), P(class_1), ..., P(class_n))
```

### 5.2 Confidence Interpretation

| Confidence Range | Interpretation |
|------------------|----------------|
| 0.90 - 1.00      | Very High Confidence |
| 0.70 - 0.90      | High Confidence |
| 0.50 - 0.70      | Moderate Confidence |
| 0.00 - 0.50      | Low Confidence |

### 5.3 Combined Confidence (Two-Stage)

For a complete prediction:
```
Final Confidence = Confidence_Stage1 × Confidence_Stage2
```

**Example:**
- Mulberry detection confidence: 0.90
- Health classification confidence: 0.85

```
Final Confidence = 0.90 × 0.85 = 0.765 = 76.5%
```

### 5.4 Confidence Distribution Analysis

During evaluation, we calculate:

```
Mean Confidence = (1/N) × Σ confidence_i
```

```
Standard Deviation = √[(1/N) × Σ(confidence_i - mean)²]
```

**Example:**
```
Confidences: [0.85, 0.92, 0.78, 0.88, 0.90]
Mean = (0.85 + 0.92 + 0.78 + 0.88 + 0.90) / 5 = 0.866
```

---

## 6. Performance Metrics Explained

### 6.1 Classification Report

```
              Precision    Recall    F1-Score    Support
--------------------------------------------------------
Class 0        0.90        0.85      0.87        100
Class 1        0.88        0.92      0.90        100
--------------------------------------------------------
Accuracy                           0.885         200
Macro Avg      0.89        0.885     0.885       200
Weighted Avg   0.89        0.885     0.885       200
```

**Calculation:**
- **Support**: Number of actual samples in each class
- **Macro Avg**: Average of metrics across classes (unweighted)
- **Weighted Avg**: Average weighted by support

### 6.2 ROC Curve (Receiver Operating Characteristic)

For binary classification, we can calculate:

```
True Positive Rate (TPR) = Recall = TP / (TP + FN)
False Positive Rate (FPR) = FP / (FP + TN)
```

**AUC (Area Under Curve):**
- Measures model's ability to distinguish between classes
- Range: 0.0 to 1.0
- 1.0 = Perfect classifier
- 0.5 = Random classifier

### 6.3 Training Progress Metrics

#### A. Loss Reduction
```
Loss Reduction = (Initial Loss - Final Loss) / Initial Loss × 100%
```

**Example:**
```
Initial Loss: 0.693
Final Loss: 0.150
Loss Reduction = (0.693 - 0.150) / 0.693 × 100%
               = 78.4%
```

#### B. Accuracy Improvement
```
Accuracy Improvement = Final Accuracy - Initial Accuracy
```

**Example:**
```
Initial Accuracy: 50% (random)
Final Accuracy: 92%
Improvement = 92% - 50% = 42%
```

### 6.4 Model Comparison Metrics

#### A. Inference Time
```
Inference Time = Time to process one image
               = Forward pass time + Preprocessing time
```

#### B. Model Size
```
Model Size = Number of parameters × 4 bytes (float32)
```

**Example (YOLOv11n-cls):**
```
Parameters: ~2.6 million
Model Size = 2,600,000 × 4 bytes = 10.4 MB
```

---

## 7. Complete Evaluation Workflow

### 7.1 Training Evaluation

```
For each epoch:
    1. Forward pass on training batch
    2. Calculate loss
    3. Backpropagation
    4. Update weights
    
    Every N epochs:
    5. Validate on validation set
    6. Calculate accuracy, precision, recall
    7. Save best model (if validation accuracy improved)
```

### 7.2 Final Model Evaluation

```
1. Load best model weights
2. Run inference on test set
3. Collect predictions and true labels
4. Calculate:
   - Confusion Matrix
   - Accuracy
   - Precision (per class)
   - Recall (per class)
   - F1-Score (per class)
   - Mean Confidence
   - Confidence Distribution
5. Generate visualizations
```

### 7.3 Real-Time Prediction Evaluation

```
Input Image
    ↓
Preprocess
    ↓
Stage 1 Model → Probabilities [P(not_mulberry), P(mulberry)]
    ↓
If P(mulberry) > threshold:
    ↓
    Stage 2 Model → Probabilities [P(unhealthy), P(healthy)]
    ↓
    Return: "Mulberry - Healthy/Unhealthy" + Confidence
Else:
    Return: "Not Mulberry" + Confidence
```

---

## 8. Example Complete Calculation

### Scenario: Predicting a Healthy Mulberry Leaf

**Input:** Image of healthy mulberry leaf

#### Stage 1: Mulberry Detection
```
Model Output (logits): [0.2, 3.5]
Softmax:
  P(not_mulberry) = exp(0.2) / (exp(0.2) + exp(3.5))
                  = 1.221 / (1.221 + 33.115)
                  = 0.036
  P(mulberry) = exp(3.5) / (exp(0.2) + exp(3.5))
              = 33.115 / 34.336
              = 0.964

Prediction: Mulberry (Class 1)
Confidence: 96.4%
```

#### Stage 2: Health Classification
```
Model Output (logits): [1.2, 2.8]
Softmax:
  P(unhealthy) = exp(1.2) / (exp(1.2) + exp(2.8))
               = 3.320 / (3.320 + 16.445)
               = 0.168
  P(healthy) = exp(2.8) / (exp(1.2) + exp(2.8))
             = 16.445 / 19.765
             = 0.832

Prediction: Healthy (Class 1)
Confidence: 83.2%
```

#### Final Result
```
Result: "Mulberry - Healthy"
Combined Confidence: 0.964 × 0.832 = 0.802 = 80.2%
```

---

## 9. Code Implementation Reference

### 9.1 Accuracy Calculation (Python)
```python
def calculate_accuracy(y_true, y_pred):
    correct = sum(1 for true, pred in zip(y_true, y_pred) if true == pred)
    total = len(y_true)
    accuracy = correct / total
    return accuracy
```

### 9.2 Precision Calculation
```python
def calculate_precision(y_true, y_pred, class_id):
    tp = sum(1 for true, pred in zip(y_true, y_pred) 
             if true == class_id and pred == class_id)
    fp = sum(1 for true, pred in zip(y_true, y_pred) 
             if true != class_id and pred == class_id)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    return precision
```

### 9.3 Recall Calculation
```python
def calculate_recall(y_true, y_pred, class_id):
    tp = sum(1 for true, pred in zip(y_true, y_pred) 
             if true == class_id and pred == class_id)
    fn = sum(1 for true, pred in zip(y_true, y_pred) 
             if true == class_id and pred != class_id)
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    return recall
```

### 9.4 F1-Score Calculation
```python
def calculate_f1_score(precision, recall):
    if precision + recall == 0:
        return 0
    f1 = 2 * (precision * recall) / (precision + recall)
    return f1
```

---

## 10. Summary

### Key Metrics for Each Task

| Metric | Mulberry Detection | Health Classification |
|--------|-------------------|----------------------|
| **Primary** | Accuracy | Accuracy |
| **Precision** | TP / (TP + FP) | TP / (TP + FP) |
| **Recall** | TP / (TP + FN) | TP / (TP + FN) |
| **F1-Score** | 2×P×R / (P+R) | 2×P×R / (P+R) |
| **Confidence** | P(mulberry) | P(healthy/unhealthy) |

### Expected Performance

With 500+500 images and proper training:
- **Mulberry Detection Accuracy**: 85-95%
- **Health Classification Accuracy**: 80-92%
- **Combined Pipeline Accuracy**: 75-90%

---

**This guide provides complete transparency into how every metric is calculated in the mulberry leaf detection and classification system.**


