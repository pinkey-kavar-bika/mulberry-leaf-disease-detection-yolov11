# 🔬 Algorithms Used in Mulberry Leaf Detection & Classification

This document details all algorithms, architectures, and techniques used in this project.

---

## 📋 Table of Contents

1. [Deep Learning Architecture](#1-deep-learning-architecture-yolov11)
2. [Convolutional Neural Networks (CNN)](#2-convolutional-neural-networks-cnn)
3. [Optimization Algorithms](#3-optimization-algorithms)
4. [Loss Functions](#4-loss-functions)
5. [Activation Functions](#5-activation-functions)
6. [Data Augmentation Algorithms](#6-data-augmentation-algorithms)
7. [Data Splitting Algorithms](#7-data-splitting-algorithms)
8. [Evaluation Algorithms](#8-evaluation-algorithms)
9. [Inference Algorithms](#9-inference-algorithms)

---

## 1. Deep Learning Architecture: YOLOv11

### 1.1 Overview
**YOLOv11 (You Only Look Once version 11)** is the primary deep learning architecture used for both tasks.

### 1.2 Architecture Type
- **Classification Model**: `yolo11n-cls` (nano variant)
- **Backbone**: CSPDarknet (Cross Stage Partial Darknet)
- **Neck**: PANet (Path Aggregation Network)
- **Head**: Classification head

### 1.3 Key Components

#### A. CSPDarknet Backbone
```
Input Image (224×224×3)
    ↓
Conv2D + BatchNorm + SiLU
    ↓
CSP Block 1 (32 channels)
    ↓
CSP Block 2 (64 channels)
    ↓
CSP Block 3 (128 channels)
    ↓
CSP Block 4 (256 channels)
    ↓
CSP Block 5 (512 channels)
    ↓
Global Average Pooling
    ↓
Fully Connected Layer
    ↓
Output: Class Logits
```

#### B. CSP (Cross Stage Partial) Block Algorithm
```
Input: X
    ↓
Split into two paths:
    Path 1: Conv → BatchNorm → Activation
    Path 2: Conv → BatchNorm → Activation → Conv → BatchNorm → Activation
    ↓
Concatenate paths
    ↓
Conv → BatchNorm → Activation
    ↓
Output: Y
```

**Purpose**: Reduces computational cost while maintaining accuracy.

### 1.4 Model Variants Available

| Model | Parameters | FLOPs | Speed | Use Case |
|-------|-----------|-------|-------|----------|
| `yolo11n-cls` | ~2.6M | Low | Fastest | **Used in this project** |
| `yolo11s-cls` | ~5.4M | Medium | Fast | Better accuracy |
| `yolo11m-cls` | ~12.6M | High | Medium | High accuracy |
| `yolo11l-cls` | ~25.3M | Very High | Slow | Best accuracy |
| `yolo11x-cls` | ~56.9M | Extremely High | Slowest | Maximum accuracy |

---

## 2. Convolutional Neural Networks (CNN)

### 2.1 Convolution Operation

**Mathematical Formula:**
```
Output[i,j] = Σ Σ Input[i+m, j+n] × Kernel[m, n]
              m n
```

**Purpose**: Extract spatial features from images (edges, textures, patterns).

**Example:**
```
Input: 5×5 image
Kernel: 3×3 filter
Output: 3×3 feature map
```

### 2.2 Pooling Operations

#### A. Max Pooling
```
Output[i,j] = max(Input[2i:2i+2, 2j:2j+2])
```

**Purpose**: Reduce spatial dimensions, increase receptive field.

#### B. Average Pooling (Used in YOLOv11)
```
Output[i,j] = mean(Input[2i:2i+2, 2j:2j+2])
```

**Purpose**: Reduce dimensions while preserving global information.

### 2.3 Batch Normalization

**Algorithm:**
```
1. Calculate batch mean: μ = (1/m) Σ x_i
2. Calculate batch variance: σ² = (1/m) Σ (x_i - μ)²
3. Normalize: x̂ = (x - μ) / √(σ² + ε)
4. Scale and shift: y = γx̂ + β
```

**Purpose**: 
- Stabilize training
- Allow higher learning rates
- Reduce internal covariate shift

### 2.4 Dropout (Regularization)

**Algorithm:**
```
During Training:
    Output = Input × (Mask / (1 - p))
    where Mask ~ Bernoulli(p)

During Inference:
    Output = Input
```

**Purpose**: Prevent overfitting by randomly disabling neurons.

---

## 3. Optimization Algorithms

### 3.1 AdamW Optimizer (Used in this project)

**AdamW Algorithm:**
```
Initialize: m₀ = 0, v₀ = 0

For each iteration t:
    1. Compute gradient: g_t = ∇θ L(θ_t)
    
    2. Update biased first moment:
       m_t = β₁ × m_{t-1} + (1 - β₁) × g_t
    
    3. Update biased second moment:
       v_t = β₂ × v_{t-1} + (1 - β₂) × g_t²
    
    4. Bias correction:
       m̂_t = m_t / (1 - β₁ᵗ)
       v̂_t = v_t / (1 - β₂ᵗ)
    
    5. Update parameters:
       θ_t = θ_{t-1} - α × (m̂_t / (√v̂_t + ε) + λ × θ_{t-1})
```

**Parameters Used:**
- `α (lr0)`: 0.001 (initial learning rate)
- `β₁`: 0.937 (momentum)
- `β₂`: 0.999 (variance decay)
- `λ (weight_decay)`: 0.0005
- `ε`: 1e-8

**Advantages:**
- Adaptive learning rate per parameter
- Handles sparse gradients well
- Decoupled weight decay

### 3.2 Learning Rate Scheduling

#### A. Cosine Annealing with Warmup

**Warmup Phase (first 3 epochs):**
```
lr = lr0 × (epoch / warmup_epochs)
```

**Cosine Annealing Phase:**
```
lr = lr0 × (1 + cos(π × (epoch - warmup) / (total_epochs - warmup))) / 2
```

**Final Learning Rate:**
```
lr_final = lr0 × lrf
         = 0.001 × 0.01
         = 0.00001
```

**Purpose**: Gradually reduce learning rate for fine-tuning.

---

## 4. Loss Functions

### 4.1 Cross-Entropy Loss (Used for Classification)

**Binary Cross-Entropy:**
```
L = -[y × log(ŷ) + (1 - y) × log(1 - ŷ)]
```

**Multi-Class Cross-Entropy:**
```
L = -Σ y_i × log(ŷ_i)
   i
```

**Where:**
- `y` = true label (one-hot encoded)
- `ŷ` = predicted probability
- `i` = class index

**Example Calculation:**
```
True label: [0, 1] (mulberry)
Predicted: [0.1, 0.9]

Loss = -[0 × log(0.1) + 1 × log(0.9)]
     = -log(0.9)
     = 0.105
```

**Purpose**: Measure difference between predicted and true probability distributions.

### 4.2 Loss Reduction During Training

**Algorithm:**
```
Total Loss = (1/N) × Σ L_i
           i=1 to N

where N = batch size
```

**Gradient Calculation:**
```
∂L/∂θ = (1/N) × Σ ∂L_i/∂θ
```

---

## 5. Activation Functions

### 5.1 SiLU (Sigmoid Linear Unit) - Used in YOLOv11

**Formula:**
```
SiLU(x) = x × sigmoid(x)
        = x × (1 / (1 + exp(-x)))
```

**Properties:**
- Smooth, non-monotonic
- Self-gated activation
- Better than ReLU for deep networks

**Graph:**
```
SiLU(x) ≈ x for x >> 0
SiLU(x) ≈ 0 for x << 0
SiLU(x) ≈ -0.28 for x ≈ -1.28 (minimum)
```

### 5.2 Softmax (Output Layer)

**Formula:**
```
Softmax(x_i) = exp(x_i) / Σ exp(x_j)
                        j
```

**Properties:**
- Outputs probability distribution
- Sum of outputs = 1
- Differentiable

**Example:**
```
Logits: [2.0, 1.0, 0.1]
exp(2.0) = 7.389
exp(1.0) = 2.718
exp(0.1) = 1.105
Sum = 11.212

Probabilities:
P(0) = 7.389 / 11.212 = 0.659
P(1) = 2.718 / 11.212 = 0.243
P(2) = 1.105 / 11.212 = 0.098
```

---

## 6. Data Augmentation Algorithms

### 6.1 Geometric Transformations

#### A. Random Rotation
```
θ = random(-degrees, +degrees)
Rotation Matrix:
    [cos(θ)  -sin(θ)]   [x]
    [sin(θ)   cos(θ)] × [y]
```

**Used**: ±10° for detection, ±15° for health classification

#### B. Random Flip
```
Horizontal Flip:
    x' = width - x

Vertical Flip:
    y' = height - y
```

**Probability**: 50% for each

#### C. Random Translation
```
x' = x + random(-translate×width, +translate×width)
y' = y + random(-translate×height, +translate×height)
```

**Used**: translate = 0.1 (10% shift)

#### D. Random Scaling
```
scale = random(1 - scale_limit, 1 + scale_limit)
x' = x × scale
y' = y × scale
```

**Used**: scale_limit = 0.5 (50% variation)

### 6.2 Color Transformations

#### A. HSV (Hue, Saturation, Value) Augmentation

**Hue Shift:**
```
H' = (H + random(-hsv_h, +hsv_h)) mod 360
```

**Saturation:**
```
S' = S × random(1 - hsv_s, 1 + hsv_s)
```

**Value (Brightness):**
```
V' = V × random(1 - hsv_v, 1 + hsv_v)
```

**Used Values:**
- `hsv_h`: 0.015 (hue shift)
- `hsv_s`: 0.7 (saturation variation)
- `hsv_v`: 0.4 (brightness variation)

#### B. Random Brightness/Contrast
```
Brightness:
    I' = I + random(-brightness_limit, +brightness_limit)

Contrast:
    I' = (I - mean) × random(1 - contrast_limit, 1 + contrast_limit) + mean
```

### 6.3 Advanced Augmentations

#### A. Mixup
```
λ ~ Beta(α, α) where α = 0.1
x' = λ × x₁ + (1 - λ) × x₂
y' = λ × y₁ + (1 - λ) × y₂
```

**Purpose**: Create synthetic training samples.

#### B. Random Erasing
```
Randomly select region (p × width, p × height)
Fill with random values or mean
```

**Probability**: 10%

---

## 7. Data Splitting Algorithms

### 7.1 Stratified Train-Test Split

**Algorithm:**
```python
from sklearn.model_selection import train_test_split

train_images, val_images = train_test_split(
    all_images,
    train_size=0.8,
    random_state=42,
    stratify=labels  # Maintains class distribution
)
```

**Split Ratio:**
- Training: 80%
- Validation: 20%

**Purpose**: 
- Maintain class balance
- Reproducible splits
- Prevent data leakage

### 7.2 Stratification Benefits

**Without Stratification:**
```
Train: 90% healthy, 10% unhealthy (imbalanced)
Val:   50% healthy, 50% unhealthy (balanced)
```

**With Stratification:**
```
Train: 80% healthy, 20% unhealthy (balanced)
Val:   80% healthy, 20% unhealthy (balanced)
```

---

## 8. Evaluation Algorithms

### 8.1 Confusion Matrix Construction

**Algorithm:**
```python
for each (true_label, pred_label) in predictions:
    confusion_matrix[true_label][pred_label] += 1
```

**Output:**
```
            Predicted
Actual      Class0  Class1
Class0      TN      FP
Class1      FN      TP
```

### 8.2 Metric Calculations

#### A. Accuracy
```
Accuracy = (TP + TN) / (TP + TN + FP + FN)
```

#### B. Precision
```
Precision = TP / (TP + FP)
```

#### C. Recall
```
Recall = TP / (TP + FN)
```

#### D. F1-Score
```
F1 = 2 × (Precision × Recall) / (Precision + Recall)
```

#### E. Specificity
```
Specificity = TN / (TN + FP)
```

### 8.3 Top-K Accuracy

**Algorithm:**
```python
def top_k_accuracy(y_true, y_pred_probs, k=1):
    top_k_preds = np.argsort(y_pred_probs)[-k:]
    return 1 if y_true in top_k_preds else 0
```

**For Binary Classification:**
- Top-1 = Standard accuracy
- Top-5 = Always 100% (only 2 classes)

---

## 9. Inference Algorithms

### 9.1 Forward Pass Algorithm

```
Input: Image I (H×W×3)
    ↓
1. Preprocessing:
   - Resize to 224×224
   - Normalize: (I - mean) / std
   - Convert to tensor: T (1×3×224×224)
    ↓
2. Forward Pass:
   T → Conv Layers → Feature Maps
   Feature Maps → Global Avg Pool → Vector
   Vector → FC Layer → Logits (1×2)
    ↓
3. Softmax:
   Logits → Probabilities [P(0), P(1)]
    ↓
4. Prediction:
   Predicted Class = argmax(Probabilities)
   Confidence = max(Probabilities)
    ↓
Output: Class, Confidence
```

### 9.2 Two-Stage Pipeline Algorithm

```
Algorithm: TwoStagePrediction(image)
    ↓
Stage 1: Mulberry Detection
    result1 = MulberryModel.predict(image)
    if result1.class != "mulberry":
        return "Not Mulberry", result1.confidence
    ↓
Stage 2: Health Classification
    result2 = HealthModel.predict(image)
    return "Mulberry - " + result2.class, 
           result1.confidence × result2.confidence
```

### 9.3 Batch Inference

**Algorithm:**
```python
def batch_predict(model, images, batch_size=32):
    predictions = []
    for i in range(0, len(images), batch_size):
        batch = images[i:i+batch_size]
        batch_preds = model.predict(batch)
        predictions.extend(batch_preds)
    return predictions
```

**Benefits:**
- Faster processing
- Better GPU utilization
- Memory efficient

---

## 10. Summary of Algorithms Used

| Category | Algorithm | Purpose |
|----------|-----------|---------|
| **Architecture** | YOLOv11 (CSPDarknet) | Feature extraction |
| **Optimization** | AdamW | Parameter updates |
| **Loss Function** | Cross-Entropy | Training objective |
| **Activation** | SiLU, Softmax | Non-linearity, probabilities |
| **Regularization** | BatchNorm, Dropout | Prevent overfitting |
| **Augmentation** | Rotation, Flip, HSV, Mixup | Increase dataset diversity |
| **Splitting** | Stratified Split | Balanced train/val sets |
| **Evaluation** | Confusion Matrix, F1-Score | Performance measurement |
| **Inference** | Forward Pass, Softmax | Prediction |

---

## 11. Algorithm Complexity

### 11.1 Time Complexity

| Operation | Complexity | Notes |
|-----------|-----------|-------|
| Forward Pass | O(H × W × C × K) | H×W=image size, C=channels, K=kernels |
| Training (per epoch) | O(N × Forward) | N=number of samples |
| Inference | O(Forward) | Single image |

### 11.2 Space Complexity

| Component | Memory |
|-----------|--------|
| Model Weights | ~10 MB (yolo11n-cls) |
| Input Image | ~150 KB (224×224×3) |
| Feature Maps | ~50 MB (during forward pass) |
| Gradients | ~10 MB (during backprop) |

---

## 12. Why These Algorithms?

### 12.1 YOLOv11 Choice
- ✅ State-of-the-art performance
- ✅ Fast inference
- ✅ Pre-trained weights available
- ✅ Good for classification tasks

### 12.2 AdamW Choice
- ✅ Adaptive learning rates
- ✅ Handles sparse gradients
- ✅ Better convergence than SGD
- ✅ Decoupled weight decay

### 12.3 Cross-Entropy Choice
- ✅ Standard for classification
- ✅ Probabilistic interpretation
- ✅ Good gradient properties
- ✅ Works well with softmax

---

**This document provides complete transparency into all algorithms used in the mulberry leaf detection and classification system.**

