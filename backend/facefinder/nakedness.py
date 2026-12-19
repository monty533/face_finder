"""Local nakedness detection using NudeNet's bundled ONNX model."""

import math
from functools import lru_cache
from itertools import islice

from .video_frames import sample_video
from .vision_runtime import read_image


class NakednessDetectionError(Exception):
    """Raised when the local nakedness detector cannot evaluate a capture."""


# NudeNet can assign moderate scores to skin-colored clothing and blankets.
# Require a stronger exposed-class prediction before rejecting a capture.
DETECTION_THRESHOLD = 0.65
VIDEO_UNSAFE_RATIO = 0.25
VIDEO_BATCH_SIZE = 4
MAX_VIDEO_DETECTIONS = 20
EXPOSED_CLASSES = frozenset({
    "FEMALE_BREAST_EXPOSED",
    "FEMALE_GENITALIA_EXPOSED",
    "MALE_BREAST_EXPOSED",
    "MALE_GENITALIA_EXPOSED",
    "BUTTOCKS_EXPOSED",
    "ANUS_EXPOSED",
})


@lru_cache(maxsize=1)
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


def _video_predictions(detector, frames):
    """Process at most one batch at a time, even when frames is a generator."""
    frames = iter(frames)
    while batch := list(islice(frames, VIDEO_BATCH_SIZE)):
        predictions = detector.detect_batch(batch, batch_size=VIDEO_BATCH_SIZE)
        if len(predictions) != len(batch):
            raise NakednessDetectionError("Nakedness detection returned incomplete video results.")
        yield from predictions


def _summarize(predictions, *, video):
    detections = []
    frames_checked = unsafe_frames = 0
    for items in predictions:
        frames_checked += 1
        unsafe = False
        for item in items:
            label = item.get("class")
            if label not in EXPOSED_CLASSES:
                continue
            score = float(item.get("score", 0.0))
            if score >= DETECTION_THRESHOLD:
                unsafe = True
                # The report is capped, but every frame still contributes a vote.
                if video and len(detections) >= MAX_VIDEO_DETECTIONS:
                    break
                detections.append({"class": label, "score": round(score, 4), "box": item.get("box")})
        if unsafe:
            unsafe_frames += 1

    if not frames_checked:
        raise NakednessDetectionError("No usable video frames were found for nakedness detection.")
    minimum_unsafe_frames = math.ceil(frames_checked * VIDEO_UNSAFE_RATIO) if video else 1
    return {
        "engine": "nudenet",
        "frames_checked": frames_checked,
        "unsafe_frames": unsafe_frames,
        "is_naked": unsafe_frames >= minimum_unsafe_frames,
        "detections": detections,
    }


def verify_upload(upload, asset_type, *, video_frames=None, image_frame=None):
    """Detect exposed sensitive body parts in an image or sampled video."""
    if asset_type not in ("image", "video"):
        raise NakednessDetectionError("Unsupported capture type for nakedness detection.")
    cv2, np, NudeDetector = _load_dependencies()
    upload.seek(0)
    try:
        if asset_type == "image":
            if image_frame is None:
                image_frame = read_image(upload, cv2, np, NakednessDetectionError,
                                         "The captured image could not be decoded for nakedness detection.")
            detector = _load_detector(NudeDetector)
            return _summarize([detector.detect(image_frame)], video=False)
        if video_frames is None:
            video_frames = sample_video(upload, cv2, NakednessDetectionError)
        detector = _load_detector(NudeDetector)
        return _summarize(_video_predictions(detector, video_frames), video=True)
    except NakednessDetectionError:
        raise
    except Exception as error:
        raise NakednessDetectionError("Unable to evaluate nakedness in the captured media.") from error
