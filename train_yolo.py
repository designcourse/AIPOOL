"""Train YOLOv8n on synthetic pool ball data.

Usage:
    python train_yolo.py
"""

import os

from ultralytics import YOLO


DATASET_YAML = os.path.join("data", "yolo", "dataset.yaml")
MODEL_OUTPUT = os.path.join("models", "yolo_balls.pt")


def main():
    print("=== YOLOv8n Pool Ball Training ===\n")

    if not os.path.exists(DATASET_YAML):
        print(f"Error: {DATASET_YAML} not found. Run generate_yolo_data.py first.")
        return

    os.makedirs("models", exist_ok=True)

    # Load COCO-pretrained YOLOv8 nano.
    model = YOLO("yolov8n.pt")

    # Train.
    results = model.train(
        data=os.path.abspath(DATASET_YAML),
        epochs=100,
        patience=20,
        imgsz=1280,
        batch=8,
        project="runs/yolo",
        name="pool_balls",
        exist_ok=True,
        mosaic=1.0,
        verbose=True,
    )

    # Copy best weights to models/.
    best_path = os.path.join("runs", "yolo", "pool_balls", "weights", "best.pt")
    if os.path.exists(best_path):
        import shutil
        shutil.copy2(best_path, MODEL_OUTPUT)
        print(f"\nBest model saved to {MODEL_OUTPUT}")
    else:
        print(f"\nWarning: best.pt not found at {best_path}")
        print("Check runs/yolo/pool_balls/ for training output.")

    print("\nTraining complete!")


if __name__ == "__main__":
    main()
