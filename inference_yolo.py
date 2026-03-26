"""
YOLO Object Detection - Inference Script
Test the trained model on images, video, or webcam.

Usage:
    python inference_yolo.py
"""

import os
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from ultralytics import YOLO

# ── Configuration ────────────────────────────────────────────
DEFAULT_MODEL  = "runs/detect/yolo_training/weights/best.pt"
CONF_THRESHOLD = 0.25
IOU_THRESHOLD  = 0.45
# ─────────────────────────────────────────────────────────────


# ── Image inference ──────────────────────────────────────────

def test_on_images(model_path=DEFAULT_MODEL,
                   test_images_path="test_images",
                   output_path="results/predictions"):
    """Run inference on all images in *test_images_path*."""
    print("=" * 50)
    print("Running Inference on Test Images")
    print("=" * 50)

    model = YOLO(model_path)
    os.makedirs(output_path, exist_ok=True)

    # Collect image files
    exts = [".jpg", ".jpeg", ".png", ".bmp"]
    images = []
    src = Path(test_images_path)
    if not src.exists():
        print(f"⚠  Test images path '{test_images_path}' not found.")
        print("   Create a 'test_images/' folder and add some images.")
        return None
    for ext in exts:
        images.extend(src.glob(f"*{ext}"))
        images.extend(src.glob(f"*{ext.upper()}"))

    if not images:
        print(f"No images found in {test_images_path}")
        return None

    print(f"Found {len(images)} images")

    results = model.predict(
        source=test_images_path,
        conf=CONF_THRESHOLD,
        iou=IOU_THRESHOLD,
        save=True,
        save_txt=True,
        save_conf=True,
        project=output_path,
        name="inference",
        exist_ok=True,
        show_labels=True,
        show_conf=True,
        line_width=2,
    )

    print(f"\nPredictions saved to: {output_path}/inference")
    _display_results(results[:5])
    return results


# ── Video inference ──────────────────────────────────────────

def test_on_video(model_path=DEFAULT_MODEL,
                  video_path="test_video.mp4",
                  output_path="results/video_predictions"):
    """Run inference on a video file."""
    print("=" * 50)
    print("Running Inference on Video")
    print("=" * 50)

    if not os.path.exists(video_path):
        print(f"Video file not found: {video_path}")
        return

    model = YOLO(model_path)
    results = model.predict(
        source=video_path,
        conf=CONF_THRESHOLD,
        save=True,
        project=output_path,
        name="video_inference",
        exist_ok=True,
        stream=True,
    )

    for _ in results:
        pass  # results are saved automatically

    print(f"Video predictions saved to: {output_path}/video_inference")


# ── Webcam inference ─────────────────────────────────────────

def test_on_webcam(model_path=DEFAULT_MODEL):
    """Run real-time detection on webcam. Press 'q' to quit."""
    print("=" * 50)
    print("Running Real-time Detection on Webcam")
    print("Press 'q' to quit")
    print("=" * 50)

    model = YOLO(model_path)
    results = model.predict(
        source=0,
        conf=CONF_THRESHOLD,
        show=True,
        stream=True,
    )

    for _ in results:
        pass


# ── Analysis ─────────────────────────────────────────────────

def analyze_predictions(model_path=DEFAULT_MODEL,
                        test_images_path="test_images"):
    """Collect detection statistics and plot distributions."""
    print("=" * 50)
    print("Analyzing Predictions")
    print("=" * 50)

    if not os.path.exists(test_images_path):
        print(f"Test images path not found: {test_images_path}")
        return

    model = YOLO(model_path)
    results = model.predict(source=test_images_path, conf=CONF_THRESHOLD, verbose=False)

    total = 0
    class_counts: dict[str, int] = {}
    confidences: list[float] = []

    for result in results:
        for box in result.boxes:
            total += 1
            cls_name = result.names[int(box.cls[0])]
            conf = float(box.conf[0])
            class_counts[cls_name] = class_counts.get(cls_name, 0) + 1
            confidences.append(conf)

    print(f"\nImages processed   : {len(results)}")
    print(f"Total detections   : {total}")
    print(f"Avg per image      : {total / max(len(results), 1):.2f}")
    if confidences:
        print(f"Avg confidence     : {np.mean(confidences):.4f}")
    print("\nDetections per class:")
    for name, count in sorted(class_counts.items(), key=lambda x: x[1], reverse=True):
        print(f"  {name}: {count}")

    os.makedirs("results", exist_ok=True)

    # Class distribution bar chart
    if class_counts:
        plt.figure(figsize=(10, 6))
        plt.bar(list(class_counts.keys()), list(class_counts.values()), color="steelblue")
        plt.xlabel("Class")
        plt.ylabel("Detections")
        plt.title("Object Detection - Class Distribution")
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()
        plt.savefig("results/class_distribution.png", dpi=150)
        print("\nSaved → results/class_distribution.png")
        plt.show()

    # Confidence histogram
    if confidences:
        plt.figure(figsize=(10, 6))
        plt.hist(confidences, bins=20, color="coral", edgecolor="black")
        plt.xlabel("Confidence Score")
        plt.ylabel("Frequency")
        plt.title("Confidence Score Distribution")
        mean_c = np.mean(confidences)
        plt.axvline(mean_c, color="red", linestyle="--", label=f"Mean: {mean_c:.3f}")
        plt.legend()
        plt.tight_layout()
        plt.savefig("results/confidence_distribution.png", dpi=150)
        print("Saved → results/confidence_distribution.png")
        plt.show()


# ── Helpers ──────────────────────────────────────────────────

def _display_results(results, max_images=5):
    """Show a row of prediction images using matplotlib."""
    n = min(len(results), max_images)
    if n == 0:
        return

    fig, axes = plt.subplots(1, n, figsize=(5 * n, 5))
    if n == 1:
        axes = [axes]

    for idx, result in enumerate(results[:n]):
        img_rgb = cv2.cvtColor(result.plot(), cv2.COLOR_BGR2RGB)
        axes[idx].imshow(img_rgb)
        axes[idx].axis("off")
        axes[idx].set_title(f"Detection #{idx + 1}")

    plt.tight_layout()
    os.makedirs("results", exist_ok=True)
    plt.savefig("results/sample_predictions.png", dpi=150, bbox_inches="tight")
    print("Saved → results/sample_predictions.png")
    plt.show()


# ── CLI ──────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="YOLO Object Detection - Inference CLI")
    parser.add_argument("--mode", type=str, choices=["images", "video", "webcam"], default="images", 
                        help="Select inference mode (images, video, webcam)")
    parser.add_argument("--source", type=str, default="test_images", 
                        help="Path to input images directory or video file")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL, 
                        help="Path to YOLO model weights (.pt)")
    parser.add_argument("--no-analyze", action="store_true", 
                        help="Disable analysis statistics generation (images mode only)")
    
    args = parser.parse_args()

    print("\n" + "=" * 50)
    print(f"YOLO Object Detection - Inference [{args.mode.upper()}]")
    print("=" * 50)

    if args.mode == "images":
        # Ensure source is treated as directory if running image mode
        test_on_images(model_path=args.model, test_images_path=args.source)
        if not args.no_analyze:
            analyze_predictions(model_path=args.model, test_images_path=args.source)
    elif args.mode == "video":
        test_on_video(model_path=args.model, video_path=args.source)
    elif args.mode == "webcam":
        test_on_webcam(model_path=args.model)

    print("\n" + "=" * 50)
    print("Inference completed!")
    print("=" * 50)
