"""
Traffic Sign Detection and Recognition - Streamlit web application (image input only).

Run from any folder with:
    python -m streamlit run E:\\BEST\\Traffic-Sign-Detection\\app.py

All inference is done by the existing src/detector.py (TrafficSignDetector).
"""

from __future__ import annotations

import hashlib
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import streamlit as st

# Must be the first Streamlit command.
st.set_page_config(
    page_title="Traffic Sign Detection",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded",
)

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

try:
    import cv2
    import numpy as np
    import src.detector as detector_module
    from src.detector import DetectorError, TrafficSignDetector, save_image
except (ImportError, OSError) as import_error:
    st.error(
        f"Could not import the project modules: {import_error}\n\n"
        "Make sure the virtual environment is active and the dependencies are installed "
        "(pip install -r requirements.txt, pip install streamlit)."
    )
    st.stop()

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
OUTPUT_DIR = APP_DIR / "outputs" / "predictions"
ACCEPTED_TYPES = ["jpg", "jpeg", "png", "bmp", "webp", "tif", "tiff"]
MODEL_NAME = "YOLO11n"
CONF_MIN, CONF_MAX, CONF_DEFAULT, CONF_STEP = 0.10, 0.95, 0.25, 0.05
MAX_PIXELS = 50_000_000  # protects against accidentally huge images

LINKEDIN_URL = "https://www.linkedin.com/in/sumair-ahmed-dero-70ba852a0"
PORTFOLIO_URL = "https://sumair-ahmed-dero-ai-journey.vercel.app/"

CLASS_NAMES = getattr(detector_module, "CLASS_NAMES", None)  # optional, display only


# --------------------------------------------------------------------------- #
# Model loading (cached: loaded once per server process)
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Loading the YOLO11n model...")
def load_detector() -> TrafficSignDetector:
    return TrafficSignDetector()


def get_detector() -> tuple[TrafficSignDetector | None, str | None]:
    """Return (detector, None) on success or (None, error_message) on failure."""
    try:
        return load_detector(), None
    except DetectorError as exc:
        return None, str(exc)
    except Exception as exc:
        return (
            None,
            f"Unexpected error while loading the model ({type(exc).__name__}): {exc}",
        )


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def decode_upload(data: bytes, filename: str) -> "np.ndarray":
    """Decode uploaded bytes to a BGR image. Raises ValueError with a clear message."""
    if not data:
        raise ValueError(f"'{filename}' is empty.")
    array = np.frombuffer(data, dtype=np.uint8)
    image = cv2.imdecode(array, cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        raise ValueError(f"'{filename}' is not a valid or readable image.")
    height, width = image.shape[:2]
    if height * width > MAX_PIXELS:
        raise ValueError(
            f"'{filename}' is too large ({width} x {height} px). "
            f"Please use an image under {MAX_PIXELS // 1_000_000} megapixels."
        )
    return image


def build_output_path(original_name: str) -> Path:
    """outputs/predictions/<name>_pred_<timestamp>[_n].png - never an existing file."""
    stem = (
        re.sub(r"[^A-Za-z0-9_-]+", "_", Path(original_name).stem).strip("_")[:60]
        or "image"
    )
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    candidate = OUTPUT_DIR / f"{stem}_pred_{stamp}.png"
    counter = 2
    while candidate.exists():
        candidate = OUTPUT_DIR / f"{stem}_pred_{stamp}_{counter}.png"
        counter += 1
    return candidate


def to_rgb(image_bgr: "np.ndarray") -> "np.ndarray":
    """OpenCV BGR -> RGB for display in Streamlit."""
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def show_image(image_rgb: "np.ndarray", caption: str | None = None) -> None:
    """Display an image at full column width (works across Streamlit versions)."""
    for kwargs in ({"width": "stretch"}, {"use_container_width": True}, {}):
        try:
            st.image(image_rgb, caption=caption, **kwargs)
            return
        except Exception:
            continue


def run_detection(
    detector: TrafficSignDetector,
    frame: "np.ndarray",
    conf: float,
    filename: str,
    signature: str,
) -> dict:
    """Run the existing detector, save the annotated image and package everything."""
    start = time.perf_counter()
    result = detector.detect(frame, conf=conf)
    seconds = time.perf_counter() - start

    saved_path: Path | None = None
    save_error: str | None = None
    try:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        saved_path = save_image(result.annotated_image, build_output_path(filename))
    except (DetectorError, OSError) as exc:
        save_error = str(exc)

    ok, buffer = cv2.imencode(".png", result.annotated_image)
    return {
        "signature": signature,
        "filename": filename,
        "conf": conf,
        "seconds": seconds,
        "size": (frame.shape[1], frame.shape[0]),  # (width, height)
        "result": result,
        "saved_path": saved_path,
        "save_error": save_error,
        "png_bytes": buffer.tobytes() if ok else None,
    }


# --------------------------------------------------------------------------- #
# UI sections
# --------------------------------------------------------------------------- #
def render_sidebar(
    detector: TrafficSignDetector | None, load_error: str | None
) -> float:
    with st.sidebar:
        st.header("Settings")
        conf = st.slider(
            "Confidence threshold",
            min_value=CONF_MIN,
            max_value=CONF_MAX,
            value=CONF_DEFAULT,
            step=CONF_STEP,
            format="%.2f",
            help="Only detections with at least this confidence are shown. "
            "Lower = more detections (more false alarms); higher = fewer, more certain ones.",
        )

        st.subheader("Model")
        st.markdown(f"**Architecture:** {MODEL_NAME}")
        if detector is not None:
            st.markdown(f"**Device:** {getattr(detector, 'device_label', 'unknown')}")
            st.success("Model loaded")
        else:
            st.markdown("**Device:** not available")
            st.error("Model not loaded")
            if load_error:
                st.caption("See the error message on the main page.")

        if CLASS_NAMES:
            with st.expander("Recognised sign classes (10)"):
                for class_id, name in sorted(CLASS_NAMES.items()):
                    st.markdown(f"`{class_id}` {name}")

        st.divider()
        st.subheader("Developer")
        st.markdown(f"[LinkedIn]({LINKEDIN_URL})")
        st.markdown(f"[Portfolio]({PORTFOLIO_URL})")
    return round(float(conf), 2)


def render_detections(detections: list) -> None:
    """
    Show every detection as a row of native Streamlit columns.
    (Deliberately avoids st.table / st.dataframe, which import pandas.)
    """
    widths = [1, 1.5, 4, 2, 4]
    headers = [
        "#",
        "Class ID",
        "Class name",
        "Confidence",
        "Bounding box (x1, y1, x2, y2)",
    ]

    header_cols = st.columns(widths)
    for column, title in zip(header_cols, headers):
        column.markdown(f"**{title}**")
    st.divider()

    for number, det in enumerate(detections, start=1):
        row = st.columns(widths)
        row[0].write(str(number))
        row[1].write(str(det.class_id))
        row[2].markdown(f"**{det.class_name}**")
        row[3].write(f"{det.confidence * 100:.1f}%")
        row[4].markdown("`({}, {}, {}, {})`".format(*det.bbox))


def render_results(last: dict) -> None:
    result = last["result"]
    width, height = last["size"]
    detections = result.detections

    st.subheader("Detection summary")
    col_model, col_device, col_size, col_count = st.columns(4)
    col_model.metric("Model", MODEL_NAME)
    col_device.metric("Device", str(result.device))
    col_size.metric("Image size", f"{width} x {height} px")
    col_count.metric("Total detections", len(detections))
    st.caption(
        f"Confidence threshold used: {last['conf']:.2f} | Processing time: {last['seconds']:.2f} s"
    )

    if not detections:
        st.warning(
            "No traffic signs were detected at this confidence threshold. "
            "Try lowering the threshold or using a clearer image of one of the supported signs."
        )
    else:
        st.subheader("Detected signs")
        render_detections(detections)

    saved_path: Path | None = last["saved_path"]
    if saved_path is not None:
        try:
            shown = saved_path.relative_to(APP_DIR).as_posix()
        except ValueError:
            shown = str(saved_path)
        st.success(f"Annotated image saved to: {shown}")
    else:
        st.warning(
            f"The result is shown below but could not be saved to disk: {last['save_error']}"
        )

    if last["png_bytes"] is not None:
        download_name = (
            saved_path.name
            if saved_path
            else f"{Path(last['filename']).stem}_annotated.png"
        )
        st.download_button(
            "Download annotated image",
            data=last["png_bytes"],
            file_name=download_name,
            mime="image/png",
        )
    else:
        st.error("The annotated image could not be prepared for download.")


def render_footer() -> None:
    st.divider()
    st.markdown(
        "<div style='text-align:center;'>"
        "Traffic Sign Detection and Recognition &mdash; Group 05, BS Artificial Intelligence<br>"
        f"<a href='{LINKEDIN_URL}' target='_blank'>LinkedIn</a> &nbsp;|&nbsp; "
        f"<a href='{PORTFOLIO_URL}' target='_blank'>Portfolio</a>"
        "</div>",
        unsafe_allow_html=True,
    )


def render_app() -> None:
    detector, load_error = get_detector()
    conf = render_sidebar(detector, load_error)

    st.title("Traffic Sign Detection and Recognition")
    st.caption("Group 05 | BS Artificial Intelligence | Computer Vision project")
    st.write(
        "Upload a photo containing road signs. A YOLO11n deep-learning model locates each "
        "supported traffic sign, draws a bounding box, and shows its class name and confidence. "
        "The system works on single images only."
    )

    if load_error:
        st.error(f"The detection model could not be loaded.\n\n{load_error}")

    uploaded = st.file_uploader(
        "Upload an image (JPG, JPEG, PNG, BMP, WEBP, TIFF)",
        type=ACCEPTED_TYPES,
        accept_multiple_files=False,
    )
    if uploaded is None:
        st.info("Upload an image to get started.")
        return

    data = uploaded.getvalue()
    try:
        frame = decode_upload(data, uploaded.name)
    except ValueError as exc:
        st.error(f"Invalid image: {exc}")
        return
    signature = hashlib.md5(data).hexdigest()

    detect_clicked = st.button(
        "Detect Traffic Signs", type="primary", disabled=detector is None
    )
    if detect_clicked and detector is not None:
        try:
            with st.spinner("Detecting traffic signs..."):
                st.session_state["last_run"] = run_detection(
                    detector, frame, conf, uploaded.name, signature
                )
        except DetectorError as exc:
            st.session_state.pop("last_run", None)
            st.error(f"Detection failed: {exc}")
        except Exception as exc:
            st.session_state.pop("last_run", None)
            st.error(f"Unexpected error during detection ({type(exc).__name__}): {exc}")

    last = st.session_state.get("last_run")
    has_result = bool(last) and last["signature"] == signature

    left, right = st.columns(2)
    with left:
        st.subheader("Original image")
        show_image(to_rgb(frame), caption=uploaded.name)
    with right:
        st.subheader("Annotated result")
        if has_result:
            show_image(to_rgb(last["result"].annotated_image))
        else:
            st.info("Click 'Detect Traffic Signs' to analyse this image.")

    if has_result:
        render_results(last)


render_app()
render_footer()
