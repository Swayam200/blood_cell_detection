"""
YOLO Object Detection - Training Script
Train YOLOv8 on the BCCD (Blood Cell Count and Detection) dataset.

Usage:
    python train_yolo.py
"""

import os
from ultralytics import YOLO
import torch

# ── Configuration ────────────────────────────────────────────
MODEL_VARIANT  = "yolov8n.pt"   # Options: yolov8n / yolov8s / yolov8m / yolov8l / yolov8x
DATA_CONFIG    = "data.yaml"
EPOCHS         = 50
IMG_SIZE       = 640
BATCH_SIZE     = 16
OPTIMIZER      = "Adam"
PATIENCE       = 10              # Early-stopping patience
SAVE_PERIOD    = 10              # Checkpoint every N epochs
PROJECT_DIR    = "runs/detect"
RUN_NAME       = "yolo_training"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# ─────────────────────────────────────────────────────────────


def train_model():
    """Train YOLOv8 on the configured dataset."""
    print("=" * 50)
    print("Starting YOLO Model Training")
    print(f"  Model:   {MODEL_VARIANT}")
    print(f"  Device:  {DEVICE}")
    print(f"  Epochs:  {EPOCHS}")
    print(f"  Batch:   {BATCH_SIZE}")
    print("=" * 50)

    model = YOLO(MODEL_VARIANT)

    results = model.train(
        data=DATA_CONFIG,
        epochs=EPOCHS,
        imgsz=IMG_SIZE,
        batch=BATCH_SIZE,
        device=DEVICE,
        workers=4,
        project=PROJECT_DIR,
        name=RUN_NAME,
        exist_ok=True,
        pretrained=True,
        optimizer=OPTIMIZER,
        verbose=True,
        seed=42,
        patience=PATIENCE,
        save=True,
        save_period=SAVE_PERIOD,
        plots=True,
        val=True,
    )

    weights_dir = f"{PROJECT_DIR}/{RUN_NAME}/weights"
    print("\n" + "=" * 50)
    print("Training Completed!")
    print(f"  Best weights → {weights_dir}/best.pt")
    print(f"  Last weights → {weights_dir}/last.pt")
    print("=" * 50)
    return results


def validate_model():
    """Validate the trained model on the test split."""
    print("\n" + "=" * 50)
    print("Validating Model on Test Set")
    print("=" * 50)

    model = YOLO(f"{PROJECT_DIR}/{RUN_NAME}/weights/best.pt")

    metrics = model.val(
        data=DATA_CONFIG,
        split="test",
        imgsz=IMG_SIZE,
        batch=BATCH_SIZE,
        device=DEVICE,
        plots=True,
        save_json=True,
    )

    print("\nValidation Metrics:")
    print(f"  mAP@0.5      : {metrics.box.map50:.4f}")
    print(f"  mAP@0.5:0.95 : {metrics.box.map:.4f}")
    print(f"  Precision     : {metrics.box.mp:.4f}")
    print(f"  Recall        : {metrics.box.mr:.4f}")
    return metrics


def export_model(fmt="onnx"):
    """Export the best model to a deployable format."""
    print("\n" + "=" * 50)
    print(f"Exporting Model → {fmt.upper()}")
    print("=" * 50)

    model = YOLO(f"{PROJECT_DIR}/{RUN_NAME}/weights/best.pt")
    model.export(format=fmt)
    print(f"Model exported to {fmt.upper()} format")


if __name__ == "__main__":
    os.makedirs("runs", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    train_model()
    validate_model()
    # export_model()  # Uncomment to export after training

    print("\n" + "=" * 50)
    print("All tasks completed!")
    print("=" * 50)
    print("\nNext steps:")
    print("  1. Check 'runs/detect/yolo_training/' for training results")
    print("  2. Run 'python inference_yolo.py' to test on new images")
