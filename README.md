# 🌿 Mulberry Leaf Detection & Health Classification

A complete deep learning project using **YOLOv11** for detecting mulberry leaves and classifying their health status.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)
![YOLO](https://img.shields.io/badge/YOLO-v11-green.svg)

## 🎯 Project Objectives

| Objective | Input | Output |
|-----------|-------|--------|
| **1. Mulberry Detection** | Any leaf image | Is it a Mulberry leaf or Not? |
| **2. Health Classification** | Mulberry leaf image | Healthy or Unhealthy? |

---

## 🚀 Quick Start (3 Steps!)

### Step 1: Install Dependencies

```bash
# Create virtual environment (recommended)
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac

# Install dependencies
pip install -r requirements.txt
```

### Step 2: Verify Setup

```bash
python setup_check.py
```

### Step 3: Run Everything!

**Option A: One Command (Recommended)**
```bash
python run_all.py
```

**Option B: Windows Menu**
```bash
run.bat
```
Then select option 1 or 2.

**Option C: Quick Test (10 epochs)**
```bash
python run_all.py --quick
```

---

## 📊 Your Dataset

Your complete dataset is ready:

```
raw_data/
├── mulberry/
│   ├── healthy/           ← 343 healthy mulberry leaf images
│   │   └── HEALTHY_ANNOTATTED/
│   └── unhealthy/         ← 627 unhealthy mulberry leaf images
│       └── UNHEALTHY_ANNOTATED/
│           ├── Fe/
│           ├── N/
│           ├── phos/
│           └── final_annotated_dataset/
└── not_mulberry/          ← 1,214 non-mulberry images
    ├── BELL PEPPER/       ← 402 images
    ├── GRAPE/             ← 380 images
    └── tomato/            ← 432 images
```

**Total Dataset:**
- Mulberry Detection: 970 mulberry + 1,214 not_mulberry = **2,184 images**
- Health Classification: 343 healthy + 627 unhealthy = **970 images**

The system automatically finds all images in subdirectories (supports .jpg, .JPG, .png, etc.)!

---

## 📁 Project Structure

```
mulberry_project/
├── 🚀 run_all.py              # One-click runner (START HERE!)
├── 🖥️ run.bat                 # Windows menu launcher
├── 🔍 setup_check.py          # Verify your setup
├── 🌐 app.py                  # Gradio web interface
├── 📋 requirements.txt        # Dependencies
│
├── scripts/                   # Python scripts
│   ├── prepare_data.py       # Data preparation
│   ├── train_mulberry_detection.py
│   ├── train_health_classification.py
│   ├── predict.py            # Inference pipeline
│   ├── augment_data.py       # Data augmentation
│   └── evaluate.py           # Model evaluation
│
├── config/                    # Configuration files
│   ├── mulberry_detection.yaml
│   └── health_classification.yaml
│
├── raw_data/                  # Your raw images ✓
├── datasets/                  # Processed datasets (auto-generated)
└── models/                    # Trained models (auto-generated)
```

---

## 🔧 Step-by-Step Guide

### 1️⃣ Prepare Data
```bash
python scripts/prepare_data.py
```
Splits your data into training (80%) and validation (20%) sets.

### 2️⃣ Train Mulberry Detection (Task 1)
```bash
python scripts/train_mulberry_detection.py
```
Trains a model to detect if a leaf is mulberry or not.

### 3️⃣ Train Health Classification (Task 2)
```bash
python scripts/train_health_classification.py
```
Trains a model to classify mulberry leaves as healthy or unhealthy.

### 4️⃣ Launch Web Interface
```bash
python app.py
```
Open http://127.0.0.1:7860 in your browser.

---

## 🖥️ Web Interface

The Gradio web interface provides:
- 📸 **Upload** any leaf image
- 🔍 **Detect** if it's a mulberry leaf
- 🏥 **Classify** health status (if mulberry)
- 📊 **View** confidence scores

---

## ⚙️ Configuration

### Training Parameters

Edit the training scripts to adjust:

```python
EPOCHS = 100          # Number of training epochs
IMAGE_SIZE = 224      # Input image size
BATCH_SIZE = 16       # Reduce if GPU memory issues
MODEL_NAME = "yolo11n-cls"  # Model variant
```

### Model Variants

| Model | Size | Speed | Accuracy |
|-------|------|-------|----------|
| `yolo11n-cls` | Nano | ⚡ Fastest | Good |
| `yolo11s-cls` | Small | Fast | Better |
| `yolo11m-cls` | Medium | Medium | Very Good |
| `yolo11l-cls` | Large | Slow | Excellent |
| `yolo11x-cls` | XLarge | Slowest | Best |

---

## 📈 Expected Results

With your dataset:
- **Mulberry Detection**: ~90-95% accuracy
- **Health Classification**: ~85-92% accuracy

### Improve Accuracy:
1. ✅ Add more diverse training images
2. ✅ Run data augmentation: `python scripts/augment_data.py`
3. ✅ Train for more epochs
4. ✅ Use a larger model variant

---

## 🖥️ System Requirements

- **Python**: 3.8 or higher
- **GPU**: NVIDIA GPU with CUDA (recommended)
- **RAM**: 8GB minimum, 16GB recommended
- **Storage**: ~5GB for models and datasets

---

## 🐛 Troubleshooting

### "CUDA out of memory"
- Reduce `BATCH_SIZE` to 8 or 4
- Use a smaller model (`yolo11n-cls`)

### "Module not found"
```bash
pip install -r requirements.txt
```

### Low accuracy
- Add more training images
- Check image quality
- Increase epochs
- Try a larger model

### Training is slow
- Enable GPU: Install CUDA and cuDNN
- Use a smaller model
- Reduce image size

---

## 📊 Output Files

After training:

```
models/
├── mulberry_detection/
│   ├── weights/
│   │   ├── best.pt    ← Best model weights
│   │   └── last.pt    ← Final model weights
│   ├── results.csv
│   └── confusion_matrix.png
│
└── health_classification/
    ├── weights/
    │   ├── best.pt
    │   └── last.pt
    ├── results.csv
    └── confusion_matrix.png
```

---

## 📊 Evaluation & Metrics

For detailed explanation of all evaluation metrics and calculations, see:
- **[EVALUATION_GUIDE.md](EVALUATION_GUIDE.md)** - Complete guide with formulas and examples

**Quick evaluation:**
```bash
# Standard evaluation
python scripts/evaluate.py

# Detailed evaluation with step-by-step calculations
python scripts/detailed_evaluation.py
```

## 🔬 Algorithms Used

For complete details on all algorithms, architectures, and techniques:
- **[ALGORITHMS_USED.md](ALGORITHMS_USED.md)** - Comprehensive algorithm documentation

**Key Algorithms:**
- **YOLOv11** (CSPDarknet architecture) - Deep learning model
- **AdamW Optimizer** - Parameter optimization
- **Cross-Entropy Loss** - Training objective
- **Softmax** - Probability calculation
- **Data Augmentation** - Rotation, flip, HSV, mixup
- **Stratified Split** - Data splitting

## 📚 Technologies Used

- **YOLOv11**: State-of-the-art classification
- **PyTorch**: Deep learning framework
- **Gradio**: Web interface
- **OpenCV**: Image processing
- **Ultralytics**: YOLO implementation

---

## 🚀 Quick Commands Reference

| Command | Description |
|---------|-------------|
| `python run_all.py` | Run complete pipeline |
| `python run_all.py --quick` | Quick training (10 epochs) |
| `python run_all.py --prepare` | Prepare data only |
| `python run_all.py --train` | Train models only |
| `python run_all.py --app` | Launch app only |
| `python setup_check.py` | Verify setup |
| `python app.py` | Launch web interface |

---

**Happy Classifying! 🌿**
