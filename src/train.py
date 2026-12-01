from pathlib import Path

import torch
import yaml
from ultralytics import YOLO


# ================ PROJECT CONFIGURATION ================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_YAML = (
    PROJECT_ROOT / "data" / "processed"
    / "traffic-sign-yolo" / "data.yaml"
)

DATASET_ROOT = DATASET_YAML.parent
MODEL_NAME = "yolo11n.pt"
EXPECTED_CLASSES = 10

# ================ HARDWARE CONFIGURATION ================

USE_GPU = torch.cuda.is_available()

if USE_GPU:
    DEVICE = 0
    BATCH_SIZE = -1       # Automatically select GPU batch size
    WORKERS = 2
    AMP = True
    print(f"GPU detected: {torch.cuda.get_device_name(0)}")
else:
    DEVICE = "cpu"
    BATCH_SIZE = 4
    WORKERS = 0
    AMP = False
    print("GPU not available. Using CPU.")

# ================ TRAINING CONFIGURATION ================

EPOCHS = 30
IMAGE_SIZE = 640
PATIENCE = 10

OUTPUT_PROJECT = PROJECT_ROOT / "runs" / "traffic_sign"
RUN_NAME = "yolo11n_training"


# ================ DATASET VALIDATION ================

def validate_dataset():
    if not DATASET_YAML.is_file():
        raise FileNotFoundError(
            f"Dataset YAML not found: {DATASET_YAML}"
        )

    with DATASET_YAML.open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file)

    if not isinstance(data, dict):
        raise ValueError("Invalid dataset YAML structure.")

    if data.get("nc") != EXPECTED_CLASSES:
        raise ValueError(
            f"Expected {EXPECTED_CLASSES} classes, "
            f"found {data.get('nc')}"
        )

    names = data.get("names")

    if not isinstance(names, (dict, list)):
        raise ValueError("Invalid class names in data.yaml.")

    if len(names) != EXPECTED_CLASSES:
        raise ValueError("Expected exactly 10 class names.")

    for split in ("train", "val", "test"):
        if split not in data:
            raise ValueError(f"Missing '{split}' dataset path.")

        split_path = Path(data[split])

        if not split_path.is_absolute():
            split_path = DATASET_ROOT / split_path

        if not split_path.is_dir():
            raise FileNotFoundError(
                f"{split} directory not found: {split_path}"
            )

    print("\nDataset validation: PASSED")
    print(f"Number of classes: {EXPECTED_CLASSES}")
    print(f"Class names: {names}")


# ================ MODEL TRAINING ================

def main():
    print("\n========== TRAFFIC SIGN TRAINING ==========")
    print(f"Project: {PROJECT_ROOT}")
    print(f"Dataset: {DATASET_YAML}")
    print(f"Device: {DEVICE}")
    print(f"Epochs: {EPOCHS}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Image size: {IMAGE_SIZE}")

    validate_dataset()

    print("\nLoading YOLO11n pretrained model...")
    model = YOLO(MODEL_NAME)

    print("\nStarting training...")

    model.train(
        data=str(DATASET_YAML),
        epochs=EPOCHS,
        imgsz=IMAGE_SIZE,
        batch=BATCH_SIZE,
        workers=WORKERS,
        patience=PATIENCE,
        device=DEVICE,
        cache=False,
        amp=AMP,
        pretrained=True,
        project=str(OUTPUT_PROJECT),
        name=RUN_NAME,
        exist_ok=False,
        seed=42,
        plots=True,
        save=True,
        val=True,
        verbose=True
    )

    save_dir = Path(model.trainer.save_dir)
    best_model = save_dir / "weights" / "best.pt"

    print("\n========== TRAINING FINISHED ==========")

    if best_model.is_file():
        print(f"Best model verified: {best_model}")
    else:
        raise FileNotFoundError(
            f"best.pt was not found: {best_model}"
        )


if __name__ == "__main__":
    main()
