"""Local nakedness detection using NudeNet's bundled ONNX model."""

import math
import tempfile
from functools import lru_cache


class NakednessDetectionError(Exception):
    """Raised when the local nakedness detector cannot evaluate a capture."""


DETECTION_THRESHOLD = 0.45
EXPOSED_CLASSES = frozenset({
    "FEMALE_BREAST_EXPOSED",
    "FEMALE_GENITALIA_EXPOSED",
    "MALE_BREAST_EXPOSED",
    "MALE_GENITALIA_EXPOSED",
    "BUTTOCKS_EXPOSED",
    "ANUS_EXPOSED",
})


def _load_dependencies():
    try:
        # pyrefly: ignore[missing-import]
        import cv2
        # pyrefly: ignore[missing-import]
        import numpy as np
    except ImportError as error:
        raise NakednessDetectionError("Local nakedness detection dependencies are not installed.") from error
    try:
        # pyrefly: ignore[missing-import]
        from nudenet import NudeDetector
    except ImportError as error:
        raise NakednessDetectionError("NudeNet is not installed on the server.") from error
    return cv2, np, NudeDetector


@lru_cache(maxsize=1)
def _load_detector(NudeDetector):
    try:
        return NudeDetector()
    except Exception as error:
        raise NakednessDetectionError("The local nakedness detection model could not be loaded.") from error


def _write_upload(upload, suffix):
    temporary_file = tempfile.NamedTemporaryFile(suffix=suffix)
    try:
        if hasattr(upload, "chunks"):
            for chunk in upload.chunks():
                temporary_file.write(chunk)
        else:
            temporary_file.write(upload.read())
        temporary_file.flush()
        return temporary_file
    except Exception:
        temporary_file.close()
        raise


def _frame_detections(detector, frame):
    try:
        detections = detector.detect(frame)
    except Exception as error:
        raise NakednessDetectionError("Unable to evaluate nakedness in the captured media.") from error
    return [
        {
            "class": str(item.get("class", "")),
            "score": round(float(item.get("score", 0.0)), 4),
            "box": item.get("box"),
        }
        for item in detections
        if str(item.get("class", "")) in EXPOSED_CLASSES
        and float(item.get("score", 0.0)) >= DETECTION_THRESHOLD
    ]


def _sample_video(upload, cv2):
    temporary_file = _write_upload(upload, ".webm")
    capture = cv2.VideoCapture(temporary_file.name)
    if not capture.isOpened():
        capture.release()
        temporary_file.close()
        raise NakednessDetectionError("Unable to read the captured video for nakedness detection.")

    try:
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total_frames > 0:
            sample_count = min(8, max(3, total_frames))
            indexes = sorted({
                min(total_frames - 1, int(round(index * (total_frames - 1) / max(1, sample_count - 1))))
                for index in range(sample_count)
            })
            for frame_index in indexes:
                capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
                success, frame = capture.read()
                if success and frame is not None:
                    yield frame
        else:
            for _ in range(8):
                success, frame = capture.read()
                if not success or frame is None:
                    break
                yield frame
    finally:
        capture.release()
        temporary_file.close()


def verify_upload(upload, asset_type):
    """Detect exposed sensitive body parts in an image or sampled video."""
    cv2, np, NudeDetector = _load_dependencies()
    detector = _load_detector(NudeDetector)
    upload.seek(0)

    if asset_type == "image":
        image = cv2.imdecode(np.frombuffer(upload.read(), dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise NakednessDetectionError("The captured image could not be decoded for nakedness detection.")
        detections = _frame_detections(detector, image)
        return {
            "engine": "nudenet",
            "frames_checked": 1,
            "unsafe_frames": 1 if detections else 0,
            "is_naked": bool(detections),
            "detections": detections,
        }

    frame_results = [_frame_detections(detector, frame) for frame in _sample_video(upload, cv2)]
    if not frame_results:
        raise NakednessDetectionError("No usable video frames were found for nakedness detection.")

    unsafe_frames = sum(1 for detections in frame_results if detections)
    minimum_unsafe_frames = max(1, math.ceil(len(frame_results) * 0.25))
    all_detections = [item for detections in frame_results for item in detections]
    return {
        "engine": "nudenet",
        "frames_checked": len(frame_results),
        "unsafe_frames": unsafe_frames,
        "is_naked": unsafe_frames >= minimum_unsafe_frames,
        "detections": all_detections[:20],
    }
