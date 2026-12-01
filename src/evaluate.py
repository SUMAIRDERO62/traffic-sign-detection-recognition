"""
Evaluate the trained YOLO11n traffic-sign detector on the independent TEST split.

This script only evaluates. It never trains, fine-tunes, or modifies the weights,
the dataset images/labels, or data.yaml.

Usage (from the project root, with the environment active):
    python src/evaluate.py

Outputs are saved to:
    runs/evaluation/test_set/
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

# --------------------------------------------------------------------------- #
# Configuration (all paths are derived from the project root)
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parent.parent
WEIGHTS_PATH = PROJECT_ROOT / "models" / "best.pt"
DATA_YAML_PATH = PROJECT_ROOT / "data" / "processed" / "traffic-sign-yolo" / "data.yaml"
OUTPUT_PROJECT = PROJECT_ROOT / "runs" / "evaluation"
OUTPUT_NAME = "test_set"

EXPECTED_NUM_CLASSES = 10
IMG_SIZE = 640
BATCH_SIZE_GPU = 16
BATCH_SIZE_CPU = 4
NUM_WORKERS = 0  # 0 = main process only; most compatible on Windows and Colab
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def _to_float(value) -> float | None:
    """Convert a value to a finite float, or return None if that is not possible."""
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if np.isfinite(result) else None


def _to_array(value) -> np.ndarray:
    """Convert a value to a flat float array; return an empty array on failure."""
    try:
        return np.asarray(value, dtype=float).ravel()
    except (TypeError, ValueError):
        return np.array([], dtype=float)


def _fmt(value: float | None) -> str:
    """Format a metric for display; None becomes 'n/a'."""
    return "n/a" if value is None else f"{value:.3f}"


def _relative(path: Path) -> str:
    """Return a path relative to the project root when possible (for portable output)."""
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path)


# --------------------------------------------------------------------------- #
# Validation of inputs
# --------------------------------------------------------------------------- #
def check_weights(weights_path: Path) -> Path:
    """Verify that the weights file exists and is not empty."""
    if not weights_path.is_file():
        raise FileNotFoundError(
            f"Model weights not found: {_relative(weights_path)}\n"
            "Place the trained 'best.pt' in the 'models/' folder."
        )
    if weights_path.stat().st_size == 0:
        raise ValueError(f"Model weights file is empty: {_relative(weights_path)}")
    return weights_path


def _normalise_names(raw_names) -> dict[int, str]:
    """Accept names as a dict or a list and return {int_id: name}."""
    if isinstance(raw_names, dict):
        try:
            return {int(k): str(v) for k, v in raw_names.items()}
        except (TypeError, ValueError) as exc:
            raise ValueError("data.yaml 'names' keys must be integers (0..9).") from exc
    if isinstance(raw_names, (list, tuple)):
        return {i: str(v) for i, v in enumerate(raw_names)}
    raise ValueError("data.yaml 'names' must be a mapping or a list of class names.")


def _resolve_dirs(value, base_dir: Path, key: str) -> list[Path]:
    """Resolve a data.yaml split entry (string or list of strings) to directories."""
    if value is None:
        raise ValueError(f"data.yaml is missing the required '{key}' entry.")
    entries = [value] if isinstance(value, str) else list(value)
    if not entries or not all(isinstance(e, str) for e in entries):
        raise ValueError(f"data.yaml '{key}' must be a path string (or list of strings).")
    resolved = []
    for entry in entries:
        path = Path(entry)
        resolved.append(path if path.is_absolute() else (base_dir / path).resolve())
    return resolved


def _count_images(directory: Path) -> int:
    return sum(1 for p in directory.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)


def load_dataset_config(yaml_path: Path) -> dict:
    """
    Read data.yaml and verify: exactly 10 classes (ids 0..9) and valid
    train / validation / test image directories that contain images.
    """
    if not yaml_path.is_file():
        raise FileNotFoundError(f"Dataset configuration not found: {_relative(yaml_path)}")

    try:
        with open(yaml_path, "r", encoding="utf-8") as handle:
            config = yaml.safe_load(handle)
    except yaml.YAMLError as exc:
        raise ValueError(f"data.yaml is not valid YAML: {exc}") from exc
    if not isinstance(config, dict):
        raise ValueError("data.yaml must contain a mapping at the top level.")

    names = _normalise_names(config.get("names"))
    if config.get("nc") != EXPECTED_NUM_CLASSES or len(names) != EXPECTED_NUM_CLASSES:
        raise ValueError(
            f"data.yaml must define exactly {EXPECTED_NUM_CLASSES} classes "
            f"(found nc={config.get('nc')}, {len(names)} names)."
        )
    if sorted(names) != list(range(EXPECTED_NUM_CLASSES)):
        raise ValueError(f"data.yaml class ids must be 0..{EXPECTED_NUM_CLASSES - 1}.")

    # Relative split paths are resolved against data.yaml's folder (or its optional 'path').
    base_dir = yaml_path.parent
    if config.get("path"):
        root_entry = Path(str(config["path"]))
        base_dir = root_entry if root_entry.is_absolute() else (yaml_path.parent / root_entry).resolve()

    split_dirs: dict[str, list[Path]] = {}
    for key in ("train", "val", "test"):
        directories = _resolve_dirs(config.get(key), base_dir, key)
        for directory in directories:
            if not directory.is_dir():
                raise FileNotFoundError(
                    f"Directory for '{key}' does not exist: {_relative(directory)}"
                )
            if _count_images(directory) == 0:
                raise ValueError(f"No images found for '{key}' in {_relative(directory)}")
        split_dirs[key] = directories

    if len(split_dirs["test"]) != 1:
        raise ValueError("data.yaml 'test' must point to exactly one image directory.")

    return {
        "names": names,
        "splits": split_dirs,
        "test_images_dir": split_dirs["test"][0],
    }


def read_test_label_stats(images_dir: Path, num_classes: int) -> dict:
    """
    Count test images and ground-truth instances directly from the label files.
    Used to cross-check and to fill the per-class table (instances / images).
    """
    labels_dir = images_dir.parent / "labels"
    if not labels_dir.is_dir():
        raise FileNotFoundError(f"Test labels directory not found: {_relative(labels_dir)}")

    images = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    instances = np.zeros(num_classes, dtype=int)
    images_with_class = np.zeros(num_classes, dtype=int)
    missing_labels: list[str] = []
    bad_lines: list[str] = []

    for image in images:
        label_file = labels_dir / f"{image.stem}.txt"
        if not label_file.is_file():
            missing_labels.append(image.name)
            continue
        seen: set[int] = set()
        for line_no, line in enumerate(label_file.read_text(encoding="utf-8").splitlines(), 1):
            parts = line.split()
            if not parts:
                continue
            try:
                class_id = int(float(parts[0]))
            except ValueError:
                bad_lines.append(f"{label_file.name}:{line_no}")
                continue
            if not 0 <= class_id < num_classes:
                bad_lines.append(f"{label_file.name}:{line_no}")
                continue
            instances[class_id] += 1
            seen.add(class_id)
        for class_id in seen:
            images_with_class[class_id] += 1

    if bad_lines:
        raise ValueError(
            f"Found {len(bad_lines)} test label line(s) with invalid class ids, e.g. {bad_lines[:3]}"
        )

    return {
        "num_images": len(images),
        "instances": instances,
        "images_with_class": images_with_class,
        "missing_labels": missing_labels,
    }


# --------------------------------------------------------------------------- #
# Device and model
# --------------------------------------------------------------------------- #
def select_device() -> tuple[int | str, int, str]:
    """Use CUDA GPU 0 when available, otherwise CPU. Returns (device, batch, label)."""
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch is not installed. Install the CPU build first, e.g.:\n"
            "  pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu"
        ) from exc

    if torch.cuda.is_available():
        return 0, BATCH_SIZE_GPU, f"GPU 0 ({torch.cuda.get_device_name(0)})"
    return "cpu", BATCH_SIZE_CPU, "CPU"


def load_model(weights_path: Path, expected_names: dict[int, str]):
    """Load best.pt with Ultralytics and verify its classes match data.yaml."""
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError(
            "Ultralytics is not installed. Run: pip install -r requirements.txt"
        ) from exc

    try:
        model = YOLO(str(weights_path))
    except Exception as exc:  # corrupt file, wrong format, incompatible version, ...
        raise RuntimeError(f"Could not load weights '{_relative(weights_path)}': {exc}") from exc

    if getattr(model, "task", "detect") != "detect":
        raise ValueError(f"Expected a detection model, but the weights are for task '{model.task}'.")

    model_names = _normalise_names(getattr(model, "names", {}))
    if model_names != expected_names:
        raise ValueError(
            "The model's class names/order do not match data.yaml.\n"
            f"  model    : {model_names}\n"
            f"  data.yaml: {expected_names}\n"
            "Evaluating with a mismatched class mapping would give wrong results."
        )
    return model


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
def run_evaluation(model, data_yaml_path: Path, device, batch: int):
    """Evaluate ONLY the test split. This calls model.val(); it never trains."""
    OUTPUT_PROJECT.mkdir(parents=True, exist_ok=True)
    return model.val(
        data=str(data_yaml_path),
        split="test",
        imgsz=IMG_SIZE,
        batch=batch,
        device=device,
        workers=NUM_WORKERS,
        plots=True,          # confusion matrices, PR/P/R/F1 curves, sample batches
        project=str(OUTPUT_PROJECT),
        name=OUTPUT_NAME,
        exist_ok=True,       # keep outputs in runs/evaluation/test_set (no test_set2, ...)
        verbose=True,
    )


def _overall_metric(results, box_attr: str, dict_key: str) -> float | None:
    """Read an overall metric from results.box, falling back to results.results_dict."""
    box = getattr(results, "box", None)
    value = _to_float(getattr(box, box_attr, None)) if box is not None else None
    if value is None:
        results_dict = getattr(results, "results_dict", None) or {}
        value = _to_float(results_dict.get(dict_key))
    return value


def extract_metrics(results, names: dict[int, str], label_stats: dict) -> dict:
    """Collect overall and per-class metrics safely from the Ultralytics results object."""
    overall = {
        "precision": _overall_metric(results, "mp", "metrics/precision(B)"),
        "recall": _overall_metric(results, "mr", "metrics/recall(B)"),
        "mAP50": _overall_metric(results, "map50", "metrics/mAP50(B)"),
        "mAP50-95": _overall_metric(results, "map", "metrics/mAP50-95(B)"),
    }

    # Per-class arrays only contain classes that have ground-truth instances in the
    # evaluated split; ap_class_index tells us which class each entry belongs to.
    box = getattr(results, "box", None)
    class_index = _to_array(getattr(box, "ap_class_index", [])).astype(int)
    arrays = {
        "precision": _to_array(getattr(box, "p", [])),
        "recall": _to_array(getattr(box, "r", [])),
        "mAP50": _to_array(getattr(box, "ap50", [])),
        "mAP50-95": _to_array(getattr(box, "ap", [])),
    }
    arrays_ok = all(len(arr) == len(class_index) for arr in arrays.values())
    if not arrays_ok:
        print("WARNING: per-class metric arrays have unexpected sizes; per-class values omitted.")
    position = {int(cid): i for i, cid in enumerate(class_index)} if arrays_ok else {}

    per_class = []
    for class_id in sorted(names):
        row = {
            "class_id": class_id,
            "class_name": names[class_id],
            "images": int(label_stats["images_with_class"][class_id]),
            "instances": int(label_stats["instances"][class_id]),
        }
        idx = position.get(class_id)
        for metric, arr in arrays.items():
            row[metric] = _to_float(arr[idx]) if idx is not None else None
        per_class.append(row)

    speed = {k: _to_float(v) for k, v in (getattr(results, "speed", None) or {}).items()}
    return {"overall": overall, "per_class": per_class, "speed_ms_per_image": speed}


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #
def print_report(metrics: dict, num_images: int, num_instances: int) -> None:
    overall = metrics["overall"]
    print("\n" + "=" * 78)
    print("TEST SET EVALUATION SUMMARY")
    print("=" * 78)
    print(f"Test images    : {num_images}")
    print(f"Test instances : {num_instances}")
    print(f"Precision      : {_fmt(overall['precision'])}")
    print(f"Recall         : {_fmt(overall['recall'])}")
    print(f"mAP@50         : {_fmt(overall['mAP50'])}")
    print(f"mAP@50-95      : {_fmt(overall['mAP50-95'])}")
    print("(Precision/Recall are class means at the confidence Ultralytics selects for best F1.)")

    print("\nPer-class metrics")
    print("-" * 78)
    print(f"{'ID':>2}  {'Class':<34}{'Imgs':>5}{'Inst':>6}{'P':>8}{'R':>8}{'mAP50':>8}{'mAP50-95':>10}")
    for row in metrics["per_class"]:
        print(
            f"{row['class_id']:>2}  {row['class_name']:<34}{row['images']:>5}{row['instances']:>6}"
            f"{_fmt(row['precision']):>8}{_fmt(row['recall']):>8}"
            f"{_fmt(row['mAP50']):>8}{_fmt(row['mAP50-95']):>10}"
        )
    missing = [r["class_name"] for r in metrics["per_class"] if r["instances"] == 0]
    if missing:
        print(f"Note: no test instances for: {', '.join(missing)} (metrics shown as n/a).")

    speed = metrics["speed_ms_per_image"]
    if speed:
        parts = ", ".join(f"{k} {_fmt(v)} ms" for k, v in speed.items())
        print(f"\nSpeed per image: {parts}")


def check_plots(output_dir: Path) -> list[str]:
    """Report which standard evaluation plots were written; return the missing ones."""
    expected = {
        "confusion matrix": "*confusion_matrix.png",
        "normalized confusion matrix": "*confusion_matrix_normalized.png",
        "precision-recall curve": "*PR_curve.png",
        "F1 curve": "*F1_curve.png",
    }
    missing = []
    print("\nSaved evaluation plots")
    print("-" * 78)
    for label, pattern in expected.items():
        found = sorted(output_dir.glob(pattern))
        if found:
            print(f"  [ok]      {label}: {found[0].name}")
        else:
            print(f"  [missing] {label}")
            missing.append(label)
    return missing


def save_summary(output_dir: Path, summary: dict) -> None:
    """Save the metrics as JSON inside the evaluation output folder."""
    target = output_dir / "metrics_summary.json"
    try:
        with open(target, "w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2)
        print(f"  [ok]      metrics summary: {target.name}")
    except OSError as exc:
        print(f"WARNING: could not write {target.name}: {exc}")


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def main() -> int:
    print("Traffic Sign Detection - test-set evaluation (no training)")
    print(f"Project root: {PROJECT_ROOT}")

    try:
        weights = check_weights(WEIGHTS_PATH)
        config = load_dataset_config(DATA_YAML_PATH)
        names = config["names"]
        label_stats = read_test_label_stats(config["test_images_dir"], EXPECTED_NUM_CLASSES)

        print(f"Weights      : {_relative(weights)} ({weights.stat().st_size / 1e6:.1f} MB)")
        print(f"Dataset YAML : {_relative(DATA_YAML_PATH)}")
        print(f"Classes      : {len(names)}")
        print(
            f"Test split   : {label_stats['num_images']} images, "
            f"{int(label_stats['instances'].sum())} labelled instances"
        )
        if label_stats["missing_labels"]:
            print(
                f"WARNING: {len(label_stats['missing_labels'])} test image(s) have no label file "
                "and will be treated as background."
            )

        device, batch, device_label = select_device()
        print(f"Device       : {device_label} | batch {batch} | imgsz {IMG_SIZE} | workers {NUM_WORKERS}")

        model = load_model(weights, names)

        output_dir = OUTPUT_PROJECT / OUTPUT_NAME
        if output_dir.exists() and any(output_dir.iterdir()):
            print(f"NOTE: previous evaluation files in {_relative(output_dir)} will be refreshed.")

        print("\nRunning evaluation on the TEST split...\n")
        results = run_evaluation(model, DATA_YAML_PATH, device, batch)

        saved_dir = Path(getattr(results, "save_dir", output_dir)).resolve()
        if saved_dir != output_dir.resolve():
            print(f"WARNING: Ultralytics saved to {saved_dir}, not the expected {output_dir}.")

        metrics = extract_metrics(results, names, label_stats)
        print_report(metrics, label_stats["num_images"], int(label_stats["instances"].sum()))
        missing_plots = check_plots(saved_dir)

        try:
            import ultralytics
            ultralytics_version = ultralytics.__version__
        except Exception:
            ultralytics_version = "unknown"
        save_summary(
            saved_dir,
            {
                "created": datetime.now().isoformat(timespec="seconds"),
                "split": "test",
                "weights": _relative(weights),
                "data_yaml": _relative(DATA_YAML_PATH),
                "device": device_label,
                "batch": batch,
                "imgsz": IMG_SIZE,
                "ultralytics_version": ultralytics_version,
                "test_images": label_stats["num_images"],
                "test_instances": int(label_stats["instances"].sum()),
                **metrics,
            },
        )

        print("\n" + "=" * 78)
        print(f"Output directory: {saved_dir}")
        if missing_plots:
            print(f"WARNING: some plots were not generated: {', '.join(missing_plots)}")
        print("Evaluation finished. Test metrics are independent of validation metrics.")
        print("=" * 78)
        return 0

    except (FileNotFoundError, NotADirectoryError, ValueError, RuntimeError) as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nEvaluation interrupted by the user.", file=sys.stderr)
        return 130
    except Exception as exc:  # unexpected failure during validation
        print(
            f"\nUNEXPECTED ERROR ({type(exc).__name__}): {exc}\n"
            "If this is a memory error, close other programs and re-run on CPU "
            "(the script already uses a small CPU batch size).",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    sys.exit(main())
