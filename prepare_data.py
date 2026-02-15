"""
Data Preparation Helper for YOLO
Download datasets from Roboflow, create/verify data.yaml.

Usage:
    python prepare_data.py
"""

import os
from pathlib import Path

import yaml


def download_from_roboflow():
    """Print instructions for downloading a dataset from Roboflow Universe."""
    print("=" * 50)
    print("Roboflow Dataset Setup")
    print("=" * 50)
    print("""
  1. Visit  https://universe.roboflow.com/
  2. Choose a dataset, for example:
     • Blood Cell Detection (BCCD)
       https://universe.roboflow.com/roboflow-100/bccd
     • Vehicle Detection
       https://universe.roboflow.com/roboflow-100/vehicles-q0mkq
  3. Click "Download Dataset" → select "YOLOv5 PyTorch" format
  4. Copy the download code snippet and run it:

     from roboflow import Roboflow
     rf = Roboflow(api_key="YOUR_API_KEY")
     project = rf.workspace("workspace").project("project")
     dataset = project.version(1).download("yolov5")

  5. A data.yaml file will be created automatically.
""")


def create_custom_data_yaml(dataset_path: str, class_names: list[str]):
    """Create a data.yaml for an existing YOLO-format dataset."""
    print("=" * 50)
    print("Creating data.yaml")
    print("=" * 50)

    config = {
        "path": dataset_path,
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "names": {i: name for i, name in enumerate(class_names)},
    }

    with open("data.yaml", "w") as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)

    print(f"data.yaml created at {os.path.abspath('data.yaml')}")
    print(yaml.dump(config, default_flow_style=False, sort_keys=False))


def verify_dataset_structure(dataset_path: str):
    """Check that a dataset has the expected YOLO directory layout."""
    print("=" * 50)
    print("Verifying Dataset Structure")
    print("=" * 50)

    required = ["train/images", "train/labels", "valid/images", "valid/labels"]
    all_ok = True

    for d in required:
        full = os.path.join(dataset_path, d)
        ok = os.path.exists(full)
        print(f"  {'✓' if ok else '✗'} {d}: {'Found' if ok else 'Missing'}")
        if not ok:
            all_ok = False

    if all_ok:
        for split in ("train", "valid"):
            imgs = len(list(Path(dataset_path).glob(f"{split}/images/*")))
            lbls = len(list(Path(dataset_path).glob(f"{split}/labels/*")))
            print(f"\n  {split.capitalize()}: {imgs} images, {lbls} labels", end="")
            if imgs != lbls:
                print("  ⚠ mismatch!")
            else:
                print("  ✓")
        print("\nDataset structure is valid!")
    else:
        print("\n✗ Dataset structure incomplete.")


if __name__ == "__main__":
    print("\n" + "=" * 50)
    print("YOLO Dataset Preparation")
    print("=" * 50)
    print("\n1. Roboflow setup instructions")
    print("2. Create custom data.yaml")
    print("3. Verify existing dataset structure")

    choice = input("\nChoice (1-3): ").strip()

    if choice == "1":
        download_from_roboflow()
    elif choice == "2":
        path = input("Dataset root path: ").strip()
        names = [n.strip() for n in input("Class names (comma-separated): ").split(",")]
        create_custom_data_yaml(path, names)
    elif choice == "3":
        path = input("Dataset root path: ").strip()
        verify_dataset_structure(path)
    else:
        print("Invalid choice.")

    print("\nDone! Next → python train_yolo.py")
