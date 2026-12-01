"""
Traffic sign detector (image input only).

Wraps the trained YOLO11n model (models/best.pt) and returns structured results
that can be used by main.py or any other module.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_WEIGHTS_PATH = PROJECT_ROOT / "models" / "best.pt"
DEFAULT_CONF = 0.25
DEFAULT_IMGSZ = 640
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")

# Fixed class mapping - must match the trained model and data.yaml.
CLASS_NAMES: dict[int, str] = {
    0: "Stop",
    1: "School",
    2: "Speed_limit_50",
    3: "Keep_right",
    4: "Keep_left",
    5: "Added_lane_from_entering_roadway",
    6: "Bicycles_and_pedestrians",
    7: "Cross_roads",
    8: "Flagger_present",
    9: "Gusty_winds_area",
}

# One BGR colour per class (used only for drawing).
_PALETTE = [
    (0, 0, 220),
    (0, 140, 255),
    (0, 190, 0),
    (200, 120, 0),
    (180, 0, 180),
    (0, 170, 170),
    (120, 120, 0),
    (0, 100, 200),
    (200, 0, 100),
    (90, 90, 90),
]
_FONT = cv2.FONT_HERSHEY_SIMPLEX


class DetectorError(Exception):
    """Raised for any expected failure (bad input, missing file, inference error)."""


@dataclass(frozen=True)
class Detection:
    """One detected traffic sign. bbox is (x1, y1, x2, y2) in pixels."""

    class_id: int
    class_name: str
    confidence: float
    bbox: tuple[int, int, int, int]


@dataclass
class DetectionResult:
    """Everything produced by one call to TrafficSignDetector.detect()."""

    image_size: tuple[int, int]  # (width, height)
    device: str
    conf_threshold: float
    imgsz: int
    detections: list[Detection]
    annotated_image: np.ndarray
    image_path: Path | None = None

    def to_dict(self) -> dict:
        """Plain-dict view (without the image array) for printing or JSON."""
        return {
            "image_path": str(self.image_path) if self.image_path else None,
            "image_size": list(self.image_size),
            "device": self.device,
            "conf_threshold": self.conf_threshold,
            "imgsz": self.imgsz,
            "detections": [
                {
                    "class_id": d.class_id,
                    "class_name": d.class_name,
                    "confidence": d.confidence,
                    "bbox": list(d.bbox),
                }
                for d in self.detections
            ],
        }


# --------------------------------------------------------------------------- #
# Image and validation helpers
# --------------------------------------------------------------------------- #
def validate_confidence(value) -> float:
    """Return value as a float in [0, 1] or raise DetectorError."""
    try:
        conf = float(value)
    except (TypeError, ValueError):
        raise DetectorError(
            "Confidence threshold must be a number between 0 and 1."
        ) from None
    if not 0.0 <= conf <= 1.0:  # also rejects NaN
        raise DetectorError(
            f"Confidence threshold must be between 0 and 1 (got {value})."
        )
    return conf


def load_image(path: str | Path) -> np.ndarray:
    """Read an image as a 3-channel BGR array. Raises DetectorError if unusable."""
    image_path = Path(path).expanduser()
    if not image_path.exists():
        raise DetectorError(f"Image not found: {image_path}")
    if not image_path.is_file():
        raise DetectorError(f"Not a file: {image_path}")
    if image_path.suffix.lower() not in IMAGE_SUFFIXES:
        raise DetectorError(
            f"Unsupported file type '{image_path.suffix}'. "
            f"Supported: {', '.join(IMAGE_SUFFIXES)}"
        )
    try:
        data = np.fromfile(
            str(image_path), dtype=np.uint8
        )  # works with non-ASCII paths
    except OSError as exc:
        raise DetectorError(f"Could not read file '{image_path}': {exc}") from exc
    if data.size == 0:
        raise DetectorError(f"Image file is empty: {image_path}")
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        raise DetectorError(f"File is not a valid, readable image: {image_path}")
    return image


def save_image(image: np.ndarray, path: str | Path) -> Path:
    """Write an image to a NEW file (never overwrites). Raises DetectorError on failure."""
    out_path = Path(path)
    suffix = out_path.suffix.lower() or ".png"
    params = [cv2.IMWRITE_JPEG_QUALITY, 95] if suffix in (".jpg", ".jpeg") else []
    ok, buffer = cv2.imencode(suffix, image, params)
    if not ok:
        raise DetectorError(f"Could not encode the output image as '{suffix}'.")
    try:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "xb") as handle:  # 'x' = fail if the file already exists
            handle.write(buffer.tobytes())
    except FileExistsError:
        raise DetectorError(
            f"Output file already exists (not overwritten): {out_path}"
        ) from None
    except OSError as exc:
        raise DetectorError(
            f"Could not save the output image '{out_path}': {exc}"
        ) from exc
    if not out_path.is_file() or out_path.stat().st_size == 0:
        raise DetectorError(f"Output image was not written correctly: {out_path}")
    return out_path


def draw_detections(image: np.ndarray, detections: list[Detection]) -> np.ndarray:
    """Return a copy of the image with boxes and 'name confidence%' labels drawn."""
    output = image.copy()
    height, width = output.shape[:2]
    longest = max(height, width)
    thickness = max(2, round(longest / 400))
    font_scale = max(0.5, longest / 1400)
    text_thickness = max(1, thickness - 1)

    for det in detections:
        color = _PALETTE[det.class_id % len(_PALETTE)]
        x1, y1, x2, y2 = det.bbox
        cv2.rectangle(output, (x1, y1), (x2, y2), color, thickness)

        label = f"{det.class_name} {det.confidence * 100:.0f}%"
        (text_w, text_h), baseline = cv2.getTextSize(
            label, _FONT, font_scale, text_thickness
        )
        box_h = text_h + baseline + 4
        top = y1 - box_h if y1 - box_h >= 0 else y1  # above the box if there is room
        left = min(x1, max(0, width - text_w - 6))  # keep the label inside the image
        cv2.rectangle(output, (left, top), (left + text_w + 6, top + box_h), color, -1)
        cv2.putText(
            output,
            label,
            (left + 3, top + text_h + 1),
            _FONT,
            font_scale,
            (255, 255, 255),
            text_thickness,
            cv2.LINE_AA,
        )
    return output


# --------------------------------------------------------------------------- #
# Detector
# --------------------------------------------------------------------------- #
class TrafficSignDetector:
    """Loads the trained YOLO11n weights and runs detection on single images."""

    def __init__(
        self,
        weights_path: str | Path | None = None,
        conf: float = DEFAULT_CONF,
        imgsz: int = DEFAULT_IMGSZ,
        device: str | int | None = None,
    ) -> None:
        self.weights_path = Path(weights_path) if weights_path else DEFAULT_WEIGHTS_PATH
        self.conf = validate_confidence(conf)
        if not isinstance(imgsz, int) or isinstance(imgsz, bool) or imgsz <= 0:
            raise DetectorError("Image size (imgsz) must be a positive integer.")
        self.imgsz = imgsz

        self._check_weights()
        self.device, self.device_label = self._select_device(device)
        self.model = self._load_model()

    # -- setup -------------------------------------------------------------- #
    def _check_weights(self) -> None:
        if not self.weights_path.is_file():
            raise DetectorError(f"Model weights not found: {self.weights_path}")
        if self.weights_path.stat().st_size == 0:
            raise DetectorError(f"Model weights file is empty: {self.weights_path}")

    @staticmethod
    def _select_device(requested: str | int | None) -> tuple[str | int, str]:
        try:
            import torch
        except (ImportError, OSError) as exc:
            raise DetectorError(
                f"PyTorch could not be imported: {exc}\n"
                "If Windows is blocking it (Application Control), run this project in "
                "Google Colab with the same models/best.pt."
            ) from exc

        cuda_ok = torch.cuda.is_available()
        if requested is None:
            requested = 0 if cuda_ok else "cpu"
        if requested == "cpu":
            return "cpu", "CPU"
        if not cuda_ok:
            raise DetectorError(
                f"Device '{requested}' requested but CUDA is not available."
            )
        return requested, f"cuda:{requested} ({torch.cuda.get_device_name(0)})"

    def _load_model(self):
        try:
            from ultralytics import YOLO
        except (ImportError, OSError) as exc:
            raise DetectorError(
                f"Ultralytics could not be imported: {exc}\n"
                "Install the dependencies with: pip install -r requirements.txt"
            ) from exc

        try:
            model = YOLO(str(self.weights_path))
        except Exception as exc:
            raise DetectorError(
                f"Could not load model '{self.weights_path}': {exc}"
            ) from exc

        if getattr(model, "task", "detect") != "detect":
            raise DetectorError(f"Expected a detection model, got task '{model.task}'.")
        try:
            model_names = {int(k): str(v) for k, v in dict(model.names).items()}
        except (TypeError, ValueError) as exc:
            raise DetectorError(f"Model class names are unreadable: {exc}") from exc
        if model_names != CLASS_NAMES:
            raise DetectorError(
                "Model classes do not match the expected 10 traffic-sign classes.\n"
                f"  model   : {model_names}\n"
                f"  expected: {CLASS_NAMES}"
            )
        return model

    # -- inference ---------------------------------------------------------- #
    def detect(
        self, image: str | Path | np.ndarray, conf: float | None = None
    ) -> DetectionResult:
        """
        Detect traffic signs in one image.

        image: a file path, or a BGR uint8 array of shape (H, W, 3) as read by OpenCV.
        conf:  optional confidence threshold overriding the detector default.
        """
        threshold = self.conf if conf is None else validate_confidence(conf)

        image_path: Path | None = None
        if isinstance(image, (str, Path)):
            image_path = Path(image)
            frame = load_image(image_path)
        elif isinstance(image, np.ndarray):
            if (
                image.ndim != 3
                or image.shape[2] != 3
                or image.dtype != np.uint8
                or image.size == 0
            ):
                raise DetectorError(
                    "Image array must be a non-empty uint8 BGR array (H, W, 3)."
                )
            frame = image
        else:
            raise DetectorError("Image must be a file path or a BGR numpy array.")

        try:
            results = self.model.predict(
                source=frame,
                imgsz=self.imgsz,
                conf=threshold,
                device=self.device,
                verbose=False,
            )
        except Exception as exc:
            raise DetectorError(f"Inference failed: {exc}") from exc

        height, width = frame.shape[:2]
        detections = self._parse(results, width, height)
        return DetectionResult(
            image_size=(width, height),
            device=self.device_label,
            conf_threshold=threshold,
            imgsz=self.imgsz,
            detections=detections,
            annotated_image=draw_detections(frame, detections),
            image_path=image_path,
        )

    @staticmethod
    def _parse(results, width: int, height: int) -> list[Detection]:
        """Convert Ultralytics output to Detection objects, highest confidence first."""
        if not results:
            return []
        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return []

        xyxy = boxes.xyxy.cpu().numpy()
        confidences = boxes.conf.cpu().numpy()
        class_ids = boxes.cls.cpu().numpy().astype(int)

        detections: list[Detection] = []
        for coords, score, class_id in zip(xyxy, confidences, class_ids):
            if int(class_id) not in CLASS_NAMES:
                continue
            x1 = int(round(min(max(coords[0], 0), width - 1)))
            y1 = int(round(min(max(coords[1], 0), height - 1)))
            x2 = int(round(min(max(coords[2], 0), width - 1)))
            y2 = int(round(min(max(coords[3], 0), height - 1)))
            detections.append(
                Detection(
                    int(class_id),
                    CLASS_NAMES[int(class_id)],
                    float(score),
                    (x1, y1, x2, y2),
                )
            )
        detections.sort(key=lambda d: d.confidence, reverse=True)
        return detections
