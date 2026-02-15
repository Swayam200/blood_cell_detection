"""
Generate Report Figures from Training Results
Reads actual metrics from runs/detect/yolo_training/results.csv.

Usage:
    python generate_report_figures.py
"""

import os

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# ── Configuration ────────────────────────────────────────────
RESULTS_CSV  = "runs/detect/yolo_training/results.csv"
OUTPUT_DIR   = "report_figures"

sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (12, 8)
plt.rcParams["font.size"] = 12
# ─────────────────────────────────────────────────────────────


def _load_results() -> pd.DataFrame:
    """Load and clean the training results CSV."""
    df = pd.read_csv(RESULTS_CSV)
    df.columns = df.columns.str.strip()
    return df


def create_architecture_diagram():
    """Create a visual representation of the YOLOv8 architecture."""
    fig, ax = plt.subplots(figsize=(14, 8))
    ax.axis("off")

    components = [
        {"name": "Input\nImage\n640×640",              "y": 0.90, "color": "#3498db"},
        {"name": "Backbone\n(CSPDarknet)\nFeature Extraction", "y": 0.72, "color": "#e74c3c"},
        {"name": "Neck\n(PANet)\nFeature Fusion",       "y": 0.52, "color": "#f39c12"},
        {"name": "Head\nDetection\n3 Scales",            "y": 0.32, "color": "#27ae60"},
        {"name": "Output\nBBoxes + Classes\n+ Confidence","y": 0.12, "color": "#8e44ad"},
    ]

    for comp in components:
        circle = plt.Circle((0.5, comp["y"]), 0.08, color=comp["color"], alpha=0.7)
        ax.add_patch(circle)
        ax.text(0.5, comp["y"], comp["name"],
                ha="center", va="center", fontsize=10, fontweight="bold", color="white")

    for i in range(len(components) - 1):
        start = (0.5, components[i]["y"] - 0.08)
        end   = (0.5, components[i + 1]["y"] + 0.08)
        ax.annotate("", xy=end, xytext=start,
                     arrowprops=dict(arrowstyle="->", lw=3, color="black"))

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title("YOLOv8 Architecture Overview", fontsize=16, fontweight="bold", pad=20)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/yolo_architecture.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("✓ Architecture diagram saved")


def create_training_summary():
    """Plot training curves from actual results.csv data."""
    df = _load_results()
    epochs = df["epoch"] + 1

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Box loss
    axes[0, 0].plot(epochs, df["train/box_loss"], label="Train", lw=2, color="#3498db")
    axes[0, 0].plot(epochs, df["val/box_loss"],   label="Val",   lw=2, color="#e74c3c")
    axes[0, 0].set(xlabel="Epoch", ylabel="Box Loss", title="Box Loss")
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    # Precision
    axes[0, 1].plot(epochs, df["metrics/precision(B)"], lw=2, color="#27ae60")
    axes[0, 1].set(xlabel="Epoch", ylabel="Precision", title="Precision")
    axes[0, 1].set_ylim([0, 1])
    axes[0, 1].grid(True, alpha=0.3)

    # Recall
    axes[1, 0].plot(epochs, df["metrics/recall(B)"], lw=2, color="#f39c12")
    axes[1, 0].set(xlabel="Epoch", ylabel="Recall", title="Recall")
    axes[1, 0].set_ylim([0, 1])
    axes[1, 0].grid(True, alpha=0.3)

    # mAP@0.5
    axes[1, 1].plot(epochs, df["metrics/mAP50(B)"], lw=2, color="#8e44ad")
    axes[1, 1].set(xlabel="Epoch", ylabel="mAP@0.5", title="mAP@0.5")
    axes[1, 1].set_ylim([0, 1])
    axes[1, 1].grid(True, alpha=0.3)

    plt.suptitle("Training Progress (from results.csv)", fontsize=16, fontweight="bold", y=1.00)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/training_summary.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("✓ Training summary saved (real data)")


def create_performance_comparison():
    """Bar chart of final-epoch metrics."""
    df = _load_results()
    last = df.iloc[-1]

    precision = last["metrics/precision(B)"]
    recall    = last["metrics/recall(B)"]
    f1        = 2 * precision * recall / max(precision + recall, 1e-6)
    map50     = last["metrics/mAP50(B)"]
    map5095   = last["metrics/mAP50-95(B)"]

    names  = ["Precision", "Recall", "F1-Score", "mAP@0.5", "mAP@0.5:0.95"]
    scores = [precision, recall, f1, map50, map5095]
    colors = ["#3498db", "#e74c3c", "#f39c12", "#27ae60", "#8e44ad"]

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(names, scores, color=colors, alpha=0.85, edgecolor="black")
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h,
                f"{h:.3f}", ha="center", va="bottom", fontweight="bold", fontsize=11)

    ax.set_ylabel("Score", fontweight="bold")
    ax.set_title("Model Performance Metrics", fontsize=14, fontweight="bold")
    ax.set_ylim([0, 1.05])
    ax.grid(True, axis="y", alpha=0.3)
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/performance_metrics.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("✓ Performance comparison saved (real data)")


def create_detection_grid():
    """Build a 2×3 grid of validation prediction images."""
    pred_images = sorted(
        [f for f in os.listdir("runs/detect/yolo_training")
         if f.startswith("val_batch") and f.endswith("_pred.jpg")]
    )

    if not pred_images:
        print("⚠  No validation prediction images found — skipping detection grid")
        return

    fig, axes = plt.subplots(1, len(pred_images), figsize=(6 * len(pred_images), 6))
    if len(pred_images) == 1:
        axes = [axes]

    for ax, fname in zip(axes, pred_images):
        img = cv2.imread(f"runs/detect/yolo_training/{fname}")
        if img is not None:
            ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax.axis("off")
        ax.set_title(fname.replace("_", " ").replace(".jpg", "").title())

    plt.suptitle("Validation Predictions", fontsize=16, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/detection_examples.png", dpi=200, bbox_inches="tight")
    plt.close()
    print("✓ Detection examples grid saved")


def create_workflow_diagram():
    """Create a simple pipeline workflow diagram."""
    fig, ax = plt.subplots(figsize=(16, 4))
    ax.axis("off")

    stages = ["Dataset\nPreparation", "Data\nPreprocessing", "Model\nTraining",
              "Validation", "Testing", "Inference"]
    xs = np.linspace(0.1, 0.9, len(stages))

    for i, (stage, x) in enumerate(zip(stages, xs)):
        rect = plt.Rectangle((x - 0.06, 0.4), 0.12, 0.2,
                              facecolor="lightblue", edgecolor="black", lw=2)
        ax.add_patch(rect)
        ax.text(x, 0.5, stage, ha="center", va="center", fontsize=10, fontweight="bold")
        if i < len(stages) - 1:
            ax.annotate("", xy=(xs[i + 1] - 0.06, 0.5), xytext=(x + 0.06, 0.5),
                         arrowprops=dict(arrowstyle="->", lw=2, color="black"))

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title("Object Detection — Project Workflow", fontsize=14, fontweight="bold", pad=20)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/workflow_diagram.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("✓ Workflow diagram saved")


def generate_metrics_table():
    """Render a formatted metrics table as an image."""
    df = _load_results()
    last = df.iloc[-1]

    precision = last["metrics/precision(B)"]
    recall    = last["metrics/recall(B)"]
    f1        = 2 * precision * recall / max(precision + recall, 1e-6)

    data = {
        "Metric": ["Precision", "Recall", "F1-Score", "mAP@0.5", "mAP@0.5:0.95"],
        "Value":  [f"{precision:.1%}", f"{recall:.1%}", f"{f1:.1%}",
                   f"{last['metrics/mAP50(B)']:.1%}", f"{last['metrics/mAP50-95(B)']:.1%}"],
    }
    table_df = pd.DataFrame(data)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.axis("off")
    tbl = ax.table(cellText=table_df.values, colLabels=table_df.columns,
                   cellLoc="center", loc="center", colColours=["#3498db"] * 2)
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(11)
    tbl.scale(1, 2.5)
    for i in range(len(table_df.columns)):
        tbl[(0, i)].set_text_props(weight="bold", color="white")
    for i in range(1, len(table_df) + 1):
        for j in range(len(table_df.columns)):
            if i % 2 == 0:
                tbl[(i, j)].set_facecolor("#ecf0f1")

    plt.title("Model Performance Metrics", fontsize=14, fontweight="bold", pad=20)
    plt.savefig(f"{OUTPUT_DIR}/metrics_table.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("✓ Metrics table saved (real data)")


if __name__ == "__main__":
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 60)
    print("Generating Report Figures")
    print("=" * 60)

    create_architecture_diagram()
    create_training_summary()
    create_performance_comparison()
    create_detection_grid()
    create_workflow_diagram()
    generate_metrics_table()

    print("\n" + "=" * 60)
    print("Done! Check the 'report_figures/' folder.")
    print("=" * 60)
