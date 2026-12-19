"""Local glasses detection using the bundled Framefind ONNX model."""

import math
from functools import lru_cache
from pathlib import Path

from .video_frames import sample_video
from .vision_runtime import classify_crops, create_optimized_onnx_session, read_image, resolve_model_path


class GlassesDetectionError(Exception):
    """Raised when the local glasses detector cannot evaluate a capture."""


MODEL_DIR = Path(__file__).resolve().parent / "models"
MODEL_PATH = Path(resolve_model_path(
    "GLASSES_MODEL_PATH",
    str(MODEL_DIR / "trained" / "glasses_v1.onnx"),
))
ROI_SIZE = 112
# Match the decision threshold used to evaluate glasses_v1 on its held-out set.
# The lower 0.50 cutoff was producing false positives on ordinary eye crops.
THRESHOLD = 0.60
VIDEO_DETECTION_RATIO = 0.30


@lru_cache(maxsize=1)
def _load_dependencies():
    try:
        # pyrefly: ignore[missing-import]
        import cv2
        # pyrefly: ignore[missing-import]
        import numpy as np
        # pyrefly: ignore[missing-import]
        import onnxruntime
    except ImportError as error:
        raise GlassesDetectionError("Local glasses detection dependencies are not installed.") from error
    return cv2, np, onnxruntime


@lru_cache(maxsize=1)
def _load_session():
    _load_dependencies()
    if not MODEL_PATH.is_file():
        raise GlassesDetectionError("The local glasses detection model is unavailable.")
    try:
        return create_optimized_onnx_session(str(MODEL_PATH))
    except Exception as error:
        raise GlassesDetectionError("The local glasses detection model could not be loaded.") from error


def _eye_crop(frame, cv2, face_box=None):
    """Crop the eye region relative to the detected face when available."""
    height, width = frame.shape[:2]
    if width < 32 or height < 32:
        return None

    if isinstance(face_box, dict):
        try:
            left = max(0.0, min(1.0, float(face_box["left"])))
            top = max(0.0, min(1.0, float(face_box["top"])))
            right = max(0.0, min(1.0, float(face_box["right"])))
            bottom = max(0.0, min(1.0, float(face_box["bottom"])))
            face_width = (right - left) * width
            face_height = (bottom - top) * height
        except (KeyError, TypeError, ValueError):
            face_width = face_height = 0

        if face_width >= 32 and face_height >= 32:
            side = min(
                min(width, height),
                max(32, int(round(max(face_width, face_height) * 1.2))),
            )
            center_x = (left + right) * width / 2
            center_y = (top + bottom) * height / 2
            x0 = max(0, min(width - side, int(round(center_x - side / 2))))
            y0 = max(0, min(height - side, int(round(center_y - side / 2))))
            face_crop = frame[y0:y0 + side, x0:x0 + side]
            if face_crop.size:
                frame = face_crop
                height, width = frame.shape[:2]

    base_side = min(width, height) * 0.65
    base_top = (height - base_side) / 2
    side = max(32, int(round(base_side * 0.58)))
    center_x = width / 2
    center_y = base_top + (base_side * 0.34)
    x0 = max(0, min(width - side, int(round(center_x - (side / 2)))))
    y0 = max(0, min(height - side, int(round(center_y - (side / 2)))))
    crop = frame[y0:y0 + side, x0:x0 + side]
    if crop.size == 0:
        return None
    return cv2.resize(crop, (ROI_SIZE, ROI_SIZE), interpolation=cv2.INTER_AREA)


def verify_upload(upload, asset_type, face_boxes=None, *, video_frames=None, image_frame=None):
    """Detect glasses in one image or sampled video frames."""
    cv2, np, _ = _load_dependencies()
    session = _load_session()
    if asset_type == "image":
        if image_frame is None:
            image_frame = read_image(upload, cv2, np, GlassesDetectionError,
                                     "Unable to read the captured image for glasses verification.")
        frames = [image_frame]
    else:
        frames = video_frames if video_frames is not None else sample_video(upload, cv2, GlassesDetectionError)

    boxes = face_boxes or []
    crops = (
        _eye_crop(frame, cv2, boxes[index] if index < len(boxes) else None)
        for index, frame in enumerate(frames)
    )
    try:
        outputs = classify_crops(session, crops, np, output_size=1)
        probabilities = [
            1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, float(row[0])))))
            for row in outputs
        ]
    except Exception as error:
        raise GlassesDetectionError("Unable to evaluate glasses in the captured media.") from error
    if not probabilities:
        raise GlassesDetectionError("No usable frames were found for glasses verification.")

    detected_frames = sum(value >= THRESHOLD for value in probabilities)
    required_frames = 1 if len(probabilities) == 1 else max(
        2,
        math.ceil(len(probabilities) * VIDEO_DETECTION_RATIO),
    )
    return {
        "engine": "framefind-core-onnx",
        "frames_checked": len(probabilities),
        "detected_frames": detected_frames,
        "required_frames": required_frames,
        "threshold": THRESHOLD,
        "is_glasses": detected_frames >= required_frames,
        "probability": sum(probabilities) / len(probabilities),
    }
