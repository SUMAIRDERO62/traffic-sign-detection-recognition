"""
Traffic Sign Detection and Recognition - command-line application (image input only).

Usage:
    python main.py path\\to\\image.jpg
    python main.py path\\to\\image.jpg --conf 0.40

The annotated image is saved under outputs/predictions/.
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

try:
    from src.detector import (
        DEFAULT_CONF,
        DetectionResult,
        DetectorError,
        TrafficSignDetector,
        load_image,
        save_image,
        validate_confidence,
    )
except (ImportError, OSError) as exc:
    print(
        f"ERROR: could not import the detector module: {exc}\n"
        "Make sure the dependencies are installed: pip install -r requirements.txt",
        file=sys.stderr,
    )
    sys.exit(1)

PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "predictions"


def _confidence_arg(value: str) -> float:
    """argparse type: a float between 0 and 1."""
    try:
        return validate_confidence(value)
    except DetectorError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Detect and recognise traffic signs in a single image.",
        epilog=(
            "examples:\n"
            "  python main.py data\\processed\\traffic-sign-yolo\\test\\images\\sample.jpg\n"
            "  python main.py my_photo.png --conf 0.40"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "image", help="path to the input image (jpg, jpeg, png, bmp, webp, tif)"
    )
    parser.add_argument(
        "--conf",
        type=_confidence_arg,
        default=DEFAULT_CONF,
        help=f"minimum confidence between 0 and 1 (default: {DEFAULT_CONF})",
    )
    return parser.parse_args(argv)


def resolve_input(path_text: str) -> Path:
    """Resolve the image path (relative to the current folder, then the project root)."""
    path = Path(path_text).expanduser()
    if not path.is_absolute() and not path.exists() and (PROJECT_ROOT / path).exists():
        path = PROJECT_ROOT / path
    return path.resolve()


def unique_output_path(input_path: Path) -> Path:
    """Build outputs/predictions/<name>_pred_<timestamp>[_n].<ext> that does not exist yet."""
    suffix = (
        input_path.suffix.lower()
        if input_path.suffix.lower() in (".jpg", ".jpeg", ".png")
        else ".png"
    )
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    candidate = OUTPUT_DIR / f"{input_path.stem}_pred_{stamp}{suffix}"
    counter = 2
    while candidate.exists() or candidate.resolve() == input_path:
        candidate = OUTPUT_DIR / f"{input_path.stem}_pred_{stamp}_{counter}{suffix}"
        counter += 1
    return candidate


def print_results(image_path: Path, result: DetectionResult, output_path: Path) -> None:
    width, height = result.image_size
    print("=" * 66)
    print("TRAFFIC SIGN DETECTION RESULT")
    print("=" * 66)
    print(f"Input image : {image_path}")
    print(f"Image size  : {width} x {height} px")
    print(f"Device      : {result.device}")
    print(
        f"Confidence  : minimum {result.conf_threshold:.2f} (image size {result.imgsz})"
    )
    print(f"Detections  : {len(result.detections)}")

    if not result.detections:
        print("\nNo traffic signs were detected above the confidence threshold.")
    for number, det in enumerate(result.detections, start=1):
        x1, y1, x2, y2 = det.bbox
        print(f"\n  #{number}  {det.class_name}")
        print(f"      Class ID   : {det.class_id}")
        print(f"      Confidence : {det.confidence * 100:.1f}%")
        print(f"      Box (x1, y1, x2, y2): ({x1}, {y1}, {x2}, {y2})")

    print("\nAnnotated image saved to:")
    print(f"  {output_path}")
    print("=" * 66)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    image_path = resolve_input(args.image)

    try:
        frame = load_image(image_path)  # fail fast, before the (slower) model loading
        detector = TrafficSignDetector(conf=args.conf)
        result = detector.detect(frame)
        output_path = save_image(result.annotated_image, unique_output_path(image_path))
    except DetectorError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nInterrupted by the user.", file=sys.stderr)
        return 130
    except Exception as exc:  # unexpected failure
        print(f"UNEXPECTED ERROR ({type(exc).__name__}): {exc}", file=sys.stderr)
        return 1

    print_results(image_path, result, output_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
