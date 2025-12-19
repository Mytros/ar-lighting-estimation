# AR Lighting Estimation with Deep Learning

Real-time lighting classification for augmented reality applications using computer vision and deep learning.

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## Overview

This project implements a deep learning system that classifies real-world lighting conditions into 4 categories to enable realistic lighting matching in AR applications. The model achieves **90.8% accuracy** using MobileNetV2 architecture and runs in real-time at 30+ FPS.

### Problem Statement

Augmented reality applications need to match virtual object lighting with real-world scenes for realistic integration. Manual lighting adjustment is time-consuming and requires expertise. This system automatically detects lighting conditions from a single RGB image, enabling:

- Real-time AR object rendering with appropriate lighting
- Automatic photo enhancement based on scene lighting
- Photography apps with intelligent lighting suggestions
- AR filters that adapt to ambient conditions

## Dataset

### Source
- **Custom generated** using Blender 4.0 + HDR environment maps
- **1,077 HDR maps** from [HDRI Haven](https://polyhaven.com/hdris) and [HDRMaps.com](https://hdrmaps.com)
- **8x rotation augmentation** (0°, 45°, 90°, 135°, 180°, 225°, 270°, 315°)

### Statistics
- **Total images:** 8,616 (224×224 RGB)
- **Classes:** 4 lighting categories
  - Bright Outdoor (6,424 images, 74.6%)
  - Dramatic Sunset (1,344 images, 15.6%)
  - Soft Indoor (696 images, 8.1%)
  - Low Night (152 images, 1.8%)
- **Split:** 70% train (6,031) / 15% val (1,292) / 15% test (1,293)

### Class Distribution
![Class Distribution](notebooks/reports/01_class_distribution.png)

### Sample Images
![Sample Images](notebooks/reports/02_sample_images.png)

## Methodology

### 1. Data Generation Pipeline
```
HDR Environment Maps (1,077)
    ↓
Rotation Augmentation (8 angles)
    ↓
Blender Rendering (224×224)
    ↓
Final Dataset (8,616 images)
```

### 2. Preprocessing
- **Normalization:** ImageNet statistics (mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
- **Training augmentation:**
  - RandomHorizontalFlip (p=0.5)
  - RandomRotation (±15°)
  - ColorJitter (brightness=0.2, contrast=0.2)

### 3. Class Imbalance Handling
- **Problem:** 42:1 imbalance ratio (bright_outdoor : low_night)
- **Solution:** Weighted CrossEntropyLoss
  - bright_outdoor: 0.25
  - soft_indoor: 2.31
  - dramatic_sunset: 1.20
  - low_night: 10.60

### 4. Models Evaluated

Three architectures were trained and compared:

| Model | Architecture | Parameters | Strategy |
|-------|-------------|------------|----------|
| SimpleCNN | Custom 5-layer CNN | 25.8M | Baseline from scratch |
| MobileNetV2 | Pretrained on ImageNet | 2.2M | Transfer learning |
| ResNet18 | Pretrained on ImageNet | 11.2M | Transfer learning |

### 5. Training Configuration
- **Optimizer:** Adam (lr=0.001, weight_decay=1e-4)
- **Scheduler:** ReduceLROnPlateau (patience=3, factor=0.5)
- **Early stopping:** Patience=7 epochs
- **Batch size:** 32
- **Device:** CUDA (NVIDIA RTX 3080)

## Results

### Model Comparison

| Model | Accuracy | Precision | Recall | F1 Score | ROC AUC | Params | Training Time |
|-------|----------|-----------|--------|----------|---------|--------|---------------|
| SimpleCNN | 79.04% | 0.842 | 0.790 | 0.815 | 0.943 | 25.8M | 12.3 min |
| **MobileNetV2** | **90.80%** | **0.915** | **0.908** | **0.912** | **0.990** | **2.2M** | **15.7 min** |
| ResNet18 | 74.56% | 0.812 | 0.746 | 0.783 | 0.965 | 11.2M | 12.8 min |

**Winner:** MobileNetV2 - Best accuracy with smallest model size

### Per-Class Performance (MobileNetV2)

| Class | Precision | Recall | F1 Score | ROC AUC |
|-------|-----------|--------|----------|---------|
| Bright Outdoor | 0.93 | 0.99 | 0.96 | 0.99 |
| Soft Indoor | 0.91 | 0.72 | 0.80 | 0.99 |
| Dramatic Sunset | 0.85 | 0.87 | 0.86 | 0.98 |
| Low Night | 0.98 | 0.88 | 0.93 | 0.99 |

### Confusion Matrix
![Confusion Matrix](notebooks/reports/confusion_matrix_normalized.png)

### Key Findings

**Strengths:**
- Excellent performance on bright_outdoor (99% recall)
- Strong generalization despite class imbalance
- Efficient architecture (2.2M parameters)
- Real-time inference capability (30+ FPS)

**Main Error Patterns:**
1. **Soft Indoor → Bright Outdoor** (28% of indoor errors)
   - Similar white/yellow tones
   - Artificial vs natural light distinction needed
2. **Dramatic Sunset → Bright Outdoor** (13% of sunset errors)
   - Golden hour still bright, warm tones overlap
3. **Low Night class** has lower recall (88%)
   - Limited training data (152 samples)

**Weaknesses:**
- Soft_indoor has lower recall (72%) - often confused with bright_outdoor
- Class imbalance affects minority classes
- Synthetic-only training may not fully capture real-world variation

**Why MobileNetV2 Won:**
- ImageNet pretraining provides strong feature extraction
- Depthwise separable convolutions reduce parameters
- Better architectural match for this task than ResNet18

## Real-Time Demo

### Python Webcam Application
Real-time lighting classification with scene analysis:

![Demo Screenshot](notebooks/reports/webcam_demo_screenshot.png)

**Features:**
- Live lighting detection (30+ FPS)
- Scene analysis (brightness, contrast, saturation, color temperature)
- 3D sphere visualization with real-time lighting
- Confidence scores and probability distribution

**Run demo:**
```bash
python src/realtime_webcam_demo.py
```

## Installation

### Prerequisites
- Python 3.8+
- CUDA-capable GPU (optional, but recommended)

### Setup

1. **Clone repository:**
```bash
git clone https://github.com/yourusername/ar-lighting-estimation.git
cd ar-lighting-estimation
```

2. **Install dependencies:**
```bash
pip install -r requirements.txt
```

3. **Download pretrained model (optional):**
```bash
# Model checkpoint is included in checkpoints/
# Or train from scratch (see Usage)
```

## Usage

### Training

Train all models:
```bash
python src/train.py --model all --epochs 50 --batch-size 32
```

Train specific model:
```bash
python src/train.py --model mobilenet_v2 --epochs 50
```

### Evaluation

Evaluate on test set:
```bash
python src/evaluate.py --model mobilenet_v2 --checkpoint checkpoints/mobilenet_v2_best.pth
```

### Real-Time Demo

Launch webcam demo:
```bash
python src/fast_webcam_demo.py
```

Controls:
- `q` - Quit
- `s` - Save screenshot
- `f` - Toggle flip (mirror mode)

### Export to ONNX

```bash
python src/export_onnx.py --model mobilenet_v2 --checkpoint checkpoints/mobilenet_v2_best.pth
```

## Technical Details

### Why Rotation Augmentation?

CNNs have translation invariance (built-in) but NOT rotation invariance. By training on 8 rotation angles:
- Model learns lighting category is independent of camera orientation
- Works regardless of how user holds phone/camera
- Improves generalization: **+11% accuracy boost** vs. no rotation

### Model Architecture (MobileNetV2)

```
Input (224x224x3)
    ↓
MobileNetV2 Backbone (pretrained)
    ↓
Global Average Pooling
    ↓
Dropout (0.2)
    ↓
FC Layer (1280 → 4)
    ↓
Softmax
    ↓
Output (4 classes)
```

### Loss Function

```python
class_weights = torch.tensor([0.25, 2.31, 1.20, 10.60])
criterion = nn.CrossEntropyLoss(weight=class_weights)
```

## Conclusions

### Achievements
- Successfully implemented real-time lighting classification system
- 90.8% accuracy with efficient MobileNetV2 architecture
- Handles severe class imbalance (42:1) with weighted loss
- Real-time performance: 30+ FPS on consumer hardware
- Rotation invariant: works at any camera angle

### Error Analysis Summary

**Most Common Confusions:**
- Soft Indoor ↔ Bright Outdoor (similar white tones)
- Dramatic Sunset ↔ Bright Outdoor (warm colors)
- Low Night misclassifications (limited data: 152 samples)

**Root Causes:**
- Overlapping color characteristics between categories
- Class imbalance limits minority class performance
- Synthetic-only training data

### Limitations
- Limited to 4 predefined categories (not continuous values)
- Soft indoor lighting sometimes confused with bright outdoor
- Small dataset for minority classes
- Synthetic training data may not fully capture real-world variation

### Future Improvements

| Strategy | Expected Gain | Effort |
|----------|--------------|--------|
| Balance dataset (2000+ per class) | +3-5% | High |
| Add real-world photos | +5-10% | High |
| Model ensemble | +1-2% | Low |
| Focal loss for hard examples | +1-2% | Low |
| Multi-task learning (brightness + temp) | +2-4% | Medium |
| Stronger augmentation | +1-2% | Low |

**Realistic target:** 94-96% accuracy with combined improvements

**Additional directions:**
- Regression for continuous lighting parameters (intensity, direction, color)
- Hierarchical classification (bright/dark → specific category)
- Temporal smoothing for video applications
- Mobile optimization (TensorFlow Lite, Core ML)

### Business Applications
- **AR/VR:** Automatic lighting for virtual objects
- **Photography:** Intelligent lighting suggestions
- **E-commerce:** Virtual product try-on with realistic lighting
- **Gaming:** Dynamic lighting adaptation
- **Film/TV:** Automated lighting analysis for VFX

## Video Presentation

[Link to Loom presentation - 3-5 minutes]

## Requirements

See `requirements.txt` for full dependencies. Key packages:
- PyTorch 2.0+
- torchvision
- OpenCV
- Pillow
- NumPy
- Matplotlib
- scikit-learn


## Acknowledgments

- HDR environment maps from [Poly Haven](https://polyhaven.com/) and [HDRMaps.com](https://hdrmaps.com)
- MobileNetV2 pretrained weights from torchvision
- Blender Foundation for rendering tools

## Author

Dmytro Koval


