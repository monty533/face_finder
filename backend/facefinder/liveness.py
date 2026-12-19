"""Local liveness and anti-spoofing helpers."""

import math
from functools import lru_cache

from .video_frames import sample_video
from .vision_runtime import read_image


class LivenessError(Exception):
    """Raised when local anti-spoofing cannot produce a reliable result."""


@lru_cache(maxsize=1)
def _load_dependencies():
    try:
        import cv2
        import numpy as np
    except ImportError as error:
        raise LivenessError("Local anti-spoofing dependencies are not installed.") from error
    try:
        from deepface import DeepFace
    except ImportError as error:
        raise LivenessError("DeepFace anti-spoofing is not installed on the server.") from error
    return cv2, np, DeepFace


def _frame_result(DeepFace, frame):
    try:
        faces = DeepFace.extract_faces(
            img_path=frame,
            anti_spoofing=True,
            enforce_detection=True,
        )
    except Exception as error:
        raise LivenessError("Unable to evaluate liveness for the captured face.") from error

    if not faces:
        return {"is_real": False, "score": None}

    scores = []
    for face in faces:
        if not bool(face.get("is_real")):
            return {"is_real": False, "score": face.get("antispoof_score")}
        score = face.get("antispoof_score")
        if isinstance(score, (int, float)):
            scores.append(float(score))
    return {
        "is_real": True,
        "score": sum(scores) / len(scores) if scores else None,
    }


def verify_upload(upload, asset_type, *, video_frames=None, image_frame=None):
    """Run DeepFace anti-spoofing on one image or sampled video frames."""
    cv2, np, DeepFace = _load_dependencies()
    upload.seek(0)

    if asset_type == "image":
        if image_frame is None:
            image_frame = read_image(upload, cv2, np, LivenessError,
                                     "Unable to read the captured image for liveness verification.")
        result = _frame_result(DeepFace, image_frame)
        return {
            "engine": "deepface",
            "frames_checked": 1,
            "real_frames": 1 if result["is_real"] else 0,
            "is_real": result["is_real"],
            "score": result["score"],
        }

    frames = video_frames if video_frames is not None else sample_video(upload, cv2, LivenessError)
    results = [_frame_result(DeepFace, frame) for frame in frames]
    if not results:
        raise LivenessError("No usable frames were found for liveness verification.")

    real_frames = sum(1 for result in results if result["is_real"])
    minimum_real_frames = max(1, math.ceil(len(results) * 0.75))
    scores = [result["score"] for result in results if isinstance(result["score"], (int, float))]
    return {
        "engine": "deepface",
        "frames_checked": len(results),
        "real_frames": real_frames,
        "is_real": real_frames >= minimum_real_frames,
        "score": sum(scores) / len(scores) if scores else None,
    }
