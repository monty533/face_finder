"""Local glasses detection using the bundled Framefind ONNX model."""

import math
import tempfile
from functools import lru_cache
from pathlib import Path

from .vision_runtime import create_optimized_onnx_session, resolve_model_path


class GlassesDetectionError(Exception):
    """Raised when the local glasses detector cannot evaluate a capture."""


MODEL_PATH = Path(resolve_model_path(
    "GLASSES_MODEL_PATH",
    str(Path(__file__).resolve().parent / "models" / "glasses.onnx"),
))
ROI_SIZE = 112
# The bundled classifier's default is 0.35, but a blank/featureless frame can
# score around 0.45. Keep the server threshold conservative so it only blocks
# on a strong glasses signal; the browser still provides the live eye ROI.
THRESHOLD = 0.60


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


def _eye_crop(frame, cv2, np):
    """Build the same approximate eye ROI used by the browser when no landmarks exist.

    The browser passes MediaPipe eye landmarks. The backend receives only the uploaded
    media, so this crop uses the centered verification frame; face-centering is already
    enforced by the credential's capture checks when that check is enabled.
    """
    height, width = frame.shape[:2]
    if width < 32 or height < 32:
        return None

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


def _frame_probability(frame, cv2, np, session):
    crop = _eye_crop(frame, cv2, np)
    if crop is None:
        return None

    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    mean = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)
    tensor = ((rgb - mean) / std).transpose(2, 0, 1)[None, ...].astype(np.float32)
    try:
        input_name = session.get_inputs()[0].name
        output_name = session.get_outputs()[0].name
        output = session.run([output_name], {input_name: tensor})[0]
        logit = float(output.reshape(-1)[0])
    except Exception as error:
        raise GlassesDetectionError("Unable to evaluate glasses in the captured media.") from error
    return 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, logit))))


def verify_upload(upload, asset_type):
    """Detect glasses in one image or sampled video frames using the local model."""
    cv2, np, _ = _load_dependencies()
    session = _load_session()
    upload.seek(0)

    if asset_type == "image":
        image = cv2.imdecode(np.frombuffer(upload.read(), dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise GlassesDetectionError("Unable to read the captured image for glasses verification.")
        probabilities = [_frame_probability(image, cv2, np, session)]
    else:
        with tempfile.NamedTemporaryFile(suffix=".webm") as temporary_file:
            for chunk in upload.chunks():
                temporary_file.write(chunk)
            temporary_file.flush()

            capture = cv2.VideoCapture(temporary_file.name)
            if not capture.isOpened():
                capture.release()
                raise GlassesDetectionError("Unable to read the captured video for glasses verification.")

            total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            if total_frames <= 0:
                total_frames = 12
            sample_count = min(8, max(3, total_frames))
            frame_indexes = sorted({
                min(total_frames - 1, int(round(index * (total_frames - 1) / max(1, sample_count - 1))))
                for index in range(sample_count)
            })
            probabilities = []
            try:
                for frame_index in frame_indexes:
                    capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
                    success, frame = capture.read()
                    if success and frame is not None:
                        probability = _frame_probability(frame, cv2, np, session)
                        if probability is not None:
                            probabilities.append(probability)
            finally:
                capture.release()

    probabilities = [value for value in probabilities if value is not None]
    if not probabilities:
        raise GlassesDetectionError("No usable frames were found for glasses verification.")

    detected_frames = sum(value >= THRESHOLD for value in probabilities)
    required_frames = 1 if len(probabilities) == 1 else max(2, math.ceil(len(probabilities) * 0.4))
    return {
        "engine": "framefind-core-onnx",
        "frames_checked": len(probabilities),
        "detected_frames": detected_frames,
        "is_glasses": detected_frames >= required_frames,
        "probability": sum(probabilities) / len(probabilities),
    }
