# 🩸 Blood Cell Detection using YOLOv8

Object detection system for identifying **Platelets**, **Red Blood Cells (RBC)**, and **White Blood Cells (WBC)** in blood smear microscopy images, built with [Ultralytics YOLOv8](https://docs.ultralytics.com/).

![Validation Predictions](runs/detect/yolo_training/val_batch0_pred.jpg)

---

## 📋 Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Model Architecture](#model-architecture)
- [Training Results](#training-results)
- [Setup & Usage](#setup--usage)
- [Project Structure](#project-structure)
- [License](#license)

---

## Overview

This project trains a YOLOv8-nano model on the [BCCD dataset](https://public.roboflow.ai/object-detection/bccd) to detect and classify blood cells in microscopy images. The pipeline covers data preparation, model training, evaluation, inference on new images/video, and report figure generation.

### Key Highlights

- **3 classes** - Platelets · RBC · WBC
- **364 annotated images** from the BCCD dataset (MIT license)
- **YOLOv8n** (nano) for fast training and real-time inference
- Transfer learning from COCO pre-trained weights
- Achieves **90.2% mAP\@0.5** on the validation set

---

## Dataset

| Split      | Images | Labels |
|------------|--------|--------|
| Train      | 383    | 383    |
| Validation | 37     | 37     |
| Test       | 18     | 18     |

**Source:** [Roboflow BCCD v4](https://universe.roboflow.com/roboflow-100/bccd) - originally by [cosmicad](https://github.com/cosmicad/dataset) and [akshaylambda](https://github.com/akshaylamba/all_CELL_data).

Each image is a 416×416 blood smear photograph with bounding-box annotations in YOLO format.

### Label Distribution

![Labels](runs/detect/yolo_training/labels.jpg)

---

## Model Architecture

**YOLOv8n (Nano)** - the smallest and fastest variant in the YOLOv8 family.

| Component | Detail |
|-----------|--------|
| **Backbone** | CSPDarknet - hierarchical feature extraction |
| **Neck** | PANet - multi-scale feature fusion |
| **Head** | Decoupled, anchor-free detection at 3 scales |
| **Activation** | SiLU (Swish) |
| **Parameters** | ~3.2 M |
| **Input Size** | 640 × 640 |

### Training Configuration

| Hyperparameter | Value |
|----------------|-------|
| Epochs | 50 (early-stopped at 29) |
| Batch Size | 16 |
| Optimizer | Adam |
| Learning Rate | 0.01 (initial) |
| Image Size | 640 × 640 |
| Patience | 10 epochs |
| Pre-trained | COCO weights |

---

## Training Results

### Performance Metrics (Best Epoch)

| Metric | Score |
|--------|-------|
| **Precision** | 82.6% |
| **Recall** | 84.1% |
| **mAP\@0.5** | 87.3% |
| **mAP\@0.5:0.95** | 56.4% |

> Best validation mAP\@0.5 reached **91.5%** at epoch 19.

### Training Curves

![Training Results](runs/detect/yolo_training/results.png)

### Confusion Matrix

![Confusion Matrix](runs/detect/yolo_training/confusion_matrix_normalized.png)

### Precision-Recall & F1 Curves

| PR Curve | F1 Curve |
|----------|----------|
| ![PR Curve](runs/detect/yolo_training/BoxPR_curve.png) | ![F1 Curve](runs/detect/yolo_training/BoxF1_curve.png) |

### Sample Predictions

| Validation Batch 1 | Validation Batch 2 |
|---------------------|---------------------|
| ![Val Pred 1](runs/detect/yolo_training/val_batch1_pred.jpg) | ![Val Pred 2](runs/detect/yolo_training/val_batch2_pred.jpg) |

### Training Batches

| Batch 0 | Batch 1 | Batch 2 |
|---------|---------|---------|
| ![Train 0](runs/detect/yolo_training/train_batch0.jpg) | ![Train 1](runs/detect/yolo_training/train_batch1.jpg) | ![Train 2](runs/detect/yolo_training/train_batch2.jpg) |

---

## Setup & Usage

### Prerequisites

- Python 3.8+
- 8 GB RAM (16 GB recommended)
- GPU with CUDA (optional, CPU works too)

### Installation

```bash
# Clone the repository
git clone https://github.com/<your-username>/blood-cell-detection-yolov8.git
cd blood-cell-detection-yolov8

# Create virtual environment
python -m venv venv
source venv/bin/activate   # macOS/Linux
# venv\Scripts\activate    # Windows

# Install dependencies
pip install -r requirements.txt
```

### Download Dataset

```bash
# Option 1: From Roboflow (recommended)
pip install roboflow
python -c "
from roboflow import Roboflow
rf = Roboflow(api_key='YOUR_API_KEY')
project = rf.workspace('joseph-nelson').project('bccd')
dataset = project.version(4).download('yolov5')
"

# Option 2: Use prepare_data.py helper
python prepare_data.py
```

### Train

```bash
python train_yolo.py
```

Training progress is printed to the console. Results (plots, weights, CSV) are saved to `runs/detect/yolo_training/`.

### Inference

The project features a robust Command-Line Interface (CLI) built with `argparse`.

```bash
# Test on images (default mode)
python inference_yolo.py --mode images --source test_images

# Disable automatic metric generation
python inference_yolo.py --mode images --source test_images --no-analyze

# Test on a video file
python inference_yolo.py --mode video --source test_video.mp4

# Run real-time detection on webcam
python inference_yolo.py --mode webcam
```

### Web Interface (Streamlit)

A fully functional web application is provided for interactive use.

```bash
streamlit run app.py
```

Upload a blood smear image and visualize the YOLOv8 detections drawn on the image in real-time.

![Streamlit UI Screenshot Placeholder - Please replace with real screenshot at runs/detect/yolo_training/streamlit_ui.jpg](runs/detect/yolo_training/streamlit_ui.jpg)

### Generate Report Figures

```bash
python generate_report_figures.py
```

Creates publication-ready charts in `report_figures/` using real training metrics from `results.csv`.

---

## Project Structure

```
.
├── app.py                       # Streamlit web application GUI
├── train_yolo.py                # Model training script
├── inference_yolo.py            # Inference & testing script (CLI)
├── prepare_data.py              # Dataset preparation helper
├── generate_report_figures.py   # Report visualization generator
├── data.yaml                    # Dataset configuration
├── requirements.txt             # Python dependencies
├── .gitignore
│
├── runs/detect/yolo_training/   # Training outputs
│   ├── results.csv              # Per-epoch metrics
│   ├── results.png              # Training curves
│   ├── confusion_matrix.png     # Confusion matrix
│   ├── BoxPR_curve.png          # Precision-Recall curve
│   ├── BoxF1_curve.png          # F1 curve
│   ├── labels.jpg               # Dataset label overview
│   ├── val_batch*_pred.jpg      # Validation predictions
│   └── weights/                 # Model weights (git-ignored)
│       ├── best.pt
│       └── last.pt
│
├── results/                     # Inference outputs
│   ├── sample_predictions.png
│   ├── class_distribution.png
│   └── confidence_distribution.png
│
├── report_figures/              # Generated report charts
│   ├── yolo_architecture.png
│   ├── training_summary.png
│   ├── performance_metrics.png
│   ├── workflow_diagram.png
│   └── metrics_table.png
│
├── test_images/                 # Your test images (add your own)
└── BCCD-4/                      # Dataset (git-ignored, download yourself)
    ├── train/
    ├── valid/
    └── test/
```

---

## License

This project is released under the **MIT License**.

The BCCD dataset is provided under the [MIT License](https://public.roboflow.ai/object-detection/bccd) by [cosmicad](https://github.com/cosmicad/dataset) and [akshaylambda](https://github.com/akshaylamba/all_CELL_data).

---

## References

1. Redmon, J. et al. (2016). *You Only Look Once: Unified, Real-Time Object Detection.* CVPR.
2. Ultralytics. *YOLOv8.* [github.com/ultralytics/ultralytics](https://github.com/ultralytics/ultralytics)
3. Lin, T. Y. et al. (2014). *Microsoft COCO: Common Objects in Context.* ECCV.
4. BCCD Dataset - [public.roboflow.ai/object-detection/bccd](https://public.roboflow.ai/object-detection/bccd)
