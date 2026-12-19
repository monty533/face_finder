"""Local face-mask verification using the bundled Framefind ONNX model."""

import math
import os
import tempfile
from functools import lru_cache
from pathlib import Path

from .vision_runtime import create_optimized_onnx_session, resolve_model_path


class MaskDetectionError(Exception):
    """Raised when the local mask detector cannot evaluate a capture."""


MODEL_DIR = Path(__file__).resolve().parent / "models"
requested_version = os.getenv("MASK_MODEL_VERSION", "").strip().lower()
default_model_path = MODEL_DIR / "trained" / "mask_v1.onnx" if requested_version in {"1", "v1"} else MODEL_DIR / "mask.onnx"
MODEL_PATH = Path(resolve_model_path(
    "MASK_MODEL_PATH",
    str(default_model_path),
))
ROI_SIZE = 112
MASK_CLASSES = ("with_mask", "without_mask", "incorrect_mask")
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
MASK_THRESHOLD = 0.50


@lru_cache(maxsize=1)
def _load_dependencies():
    try:
        import cv2
        import numpy as np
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


def _frame_result(frame, cv2, np, session, face_box=None):
    crop = _face_crop(frame, cv2, face_box)
    if crop is None:
        return None

    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    normalized = (rgb - np.asarray(MEAN, dtype=np.float32)) / np.asarray(STD, dtype=np.float32)
    tensor = normalized.transpose(2, 0, 1)[None, ...].astype(np.float32)
    try:
        input_name = session.get_inputs()[0].name
        output_name = session.get_outputs()[0].name
        logits = session.run([output_name], {input_name: tensor})[0].reshape(-1)
    except Exception as error:
        raise MaskDetectionError("Unable to evaluate the face mask in the captured media.") from error

    probabilities = _softmax(logits, np)
    class_index = int(np.argmax(probabilities))
    return {
        "label": MASK_CLASSES[class_index],
        "probability": float(probabilities[class_index]),
        "probabilities": [float(value) for value in probabilities],
    }


def _image_frames(upload, cv2, np):
    image = cv2.imdecode(np.frombuffer(upload.read(), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise MaskDetectionError("Unable to read the captured image for mask verification.")
    return [image]


def _video_frames(upload, cv2):
    with tempfile.NamedTemporaryFile(suffix=".webm") as temporary_file:
        for chunk in upload.chunks():
            temporary_file.write(chunk)
        temporary_file.flush()

        capture = cv2.VideoCapture(temporary_file.name)
        if not capture.isOpened():
            capture.release()
            raise MaskDetectionError("Unable to read the captured video for mask verification.")

        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total_frames <= 0:
            total_frames = 8
        sample_count = min(8, max(3, total_frames))
        frame_indexes = sorted({
            min(total_frames - 1, int(round(index * (total_frames - 1) / max(1, sample_count - 1))))
            for index in range(sample_count)
        })
        frames = []
        try:
            for frame_index in frame_indexes:
                capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
                success, frame = capture.read()
                if success and frame is not None:
                    frames.append(frame)
        finally:
            capture.release()
        return frames


def verify_upload(upload, asset_type, face_boxes=None):
    """Detect a mask in one image or sampled video frames."""
    cv2, np, _ = _load_dependencies()
    session = _load_session()
    upload.seek(0)
    frames = _image_frames(upload, cv2, np) if asset_type == "image" else _video_frames(upload, cv2)
    results = []
    for index, frame in enumerate(frames):
        face_box = face_boxes[index] if face_boxes and index < len(face_boxes) else None
        result = _frame_result(frame, cv2, np, session, face_box)
        if result is not None:
            results.append(result)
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
