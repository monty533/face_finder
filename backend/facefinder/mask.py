"""Local face-mask verification using the bundled Framefind ONNX model."""

import math
from functools import lru_cache
from pathlib import Path

from .video_frames import sample_video
from .vision_runtime import classify_crops, create_optimized_onnx_session, read_image, resolve_model_path


class MaskDetectionError(Exception):
    """Raised when the local mask detector cannot evaluate a capture."""


MODEL_DIR = Path(__file__).resolve().parent / "models"
MODEL_PATH = Path(resolve_model_path(
    "MASK_MODEL_PATH",
    str(MODEL_DIR / "trained" / "mask_v1.onnx"),
))
ROI_SIZE = 112
MASK_CLASSES = ("with_mask", "without_mask", "incorrect_mask")
MASK_THRESHOLD = 0.50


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
        raise MaskDetectionError("Local face-mask detection dependencies are not installed.") from error
    return cv2, np, onnxruntime


@lru_cache(maxsize=1)
def _load_session():
    _load_dependencies()
    if not MODEL_PATH.is_file():
        raise MaskDetectionError("The local face-mask detection model is unavailable.")
    try:
        return create_optimized_onnx_session(str(MODEL_PATH))
    except Exception as error:
        raise MaskDetectionError("The local face-mask detection model could not be loaded.") from error


def _face_crop(frame, cv2, face_box=None):
    """Crop around the detected face using the same context as model training."""
    frame_height, frame_width = frame.shape[:2]
    if face_box:
        try:
            left = float(face_box["left"]) * frame_width
            right = float(face_box["right"]) * frame_width
            top = float(face_box["top"]) * frame_height
            bottom = float(face_box["bottom"]) * frame_height
            if not all(math.isfinite(value) for value in (left, right, top, bottom)):
                raise ValueError("Face box contains non-finite coordinates.")
            center_x = (left + right) / 2
            center_y = (top + bottom) / 2
            side = max(right - left, bottom - top) * 1.35
            x0 = max(0, int(round(center_x - side / 2)))
            y0 = max(0, int(round(center_y - side / 2)))
            x1 = min(frame_width, int(round(center_x + side / 2)))
            y1 = min(frame_height, int(round(center_y + side / 2)))
        except (KeyError, TypeError, ValueError):
            face_box = None

    if not face_box:
        # Compatibility fallback for callers without face-landmark metadata.
        side = max(32, int(round(min(frame_width, frame_height) * 0.75)))
        center_x = frame_width / 2
        center_y = frame_height * 0.49
        x0 = max(0, min(frame_width - side, int(round(center_x - (side / 2)))))
        y0 = max(0, min(frame_height - side, int(round(center_y - (side / 2)))))
        x1 = x0 + side
        y1 = y0 + side
    crop = frame[y0:y1, x0:x1]
    if crop.size == 0:
        return None
    return cv2.resize(crop, (ROI_SIZE, ROI_SIZE), interpolation=cv2.INTER_LINEAR)


def _softmax(values, np):
    values = np.asarray(values, dtype=np.float32)
    exponentials = np.exp(values - np.max(values))
    return exponentials / np.sum(exponentials)


def _mask_result(logits, np):
    probabilities = _softmax(logits, np)
    class_index = int(np.argmax(probabilities))
    return {
        "label": MASK_CLASSES[class_index],
        "probability": float(probabilities[class_index]),
        "probabilities": [float(value) for value in probabilities],
    }


def verify_upload(upload, asset_type, face_boxes=None, *, video_frames=None, image_frame=None):
    """Detect mask in one image or sampled video frames."""
    cv2, np, _ = _load_dependencies()
    session = _load_session()
    if asset_type == "image":
        if image_frame is None:
            image_frame = read_image(upload, cv2, np, MaskDetectionError,
                                     "Unable to read the captured image for mask verification.")
        frames = [image_frame]
    else:
        frames = video_frames if video_frames is not None else sample_video(upload, cv2, MaskDetectionError)

    boxes = face_boxes or []
    crops = (
        _face_crop(frame, cv2, boxes[index] if index < len(boxes) else None)
        for index, frame in enumerate(frames)
    )
    try:
        outputs = classify_crops(session, crops, np, output_size=len(MASK_CLASSES))
        results = [_mask_result(logits, np) for logits in outputs]
    except Exception as error:
        raise MaskDetectionError("Unable to evaluate the face mask in the captured media.") from error
    if not results:
        raise MaskDetectionError("No face was found for mask verification.")

    masked_results = [result for result in results if result["label"] in {"with_mask", "incorrect_mask"} and result["probability"] >= MASK_THRESHOLD]
    required_frames = 1 if len(results) == 1 else max(2, math.ceil(len(results) * 0.4))
    average_probabilities = [
        sum(result["probabilities"][index] for result in results) / len(results)
        for index in range(len(MASK_CLASSES))
    ]
    return {
        "engine": "framefind-core-mask-onnx",
        "frames_checked": len(results),
        "masked_frames": len(masked_results),
        "is_mask": len(masked_results) >= required_frames,
        "label": max(zip(MASK_CLASSES, average_probabilities), key=lambda item: item[1])[0],
        "probability": max(average_probabilities),
        "probabilities": average_probabilities,
    }
