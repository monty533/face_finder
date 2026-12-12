"""Local liveness and anti-spoofing helpers."""

import math
import tempfile
from functools import lru_cache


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


def verify_upload(upload, asset_type):
    """Run DeepFace anti-spoofing on one image or sampled video frames."""
    cv2, np, DeepFace = _load_dependencies()
    upload.seek(0)

    if asset_type == "image":
        image = cv2.imdecode(np.frombuffer(upload.read(), dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise LivenessError("Unable to read the captured image for liveness verification.")
        result = _frame_result(DeepFace, image)
        return {
            "engine": "deepface",
            "frames_checked": 1,
            "real_frames": 1 if result["is_real"] else 0,
            "is_real": result["is_real"],
            "score": result["score"],
        }

    extension = ".webm" if asset_type == "video" else ".bin"
    with tempfile.NamedTemporaryFile(suffix=extension) as temporary_file:
        for chunk in upload.chunks():
            temporary_file.write(chunk)
        temporary_file.flush()

        capture = cv2.VideoCapture(temporary_file.name)
        if not capture.isOpened():
            capture.release()
            raise LivenessError("Unable to read the captured video for liveness verification.")

        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total_frames <= 0:
            total_frames = 12
        sample_count = min(8, max(3, total_frames))
        frame_indexes = sorted({
            min(total_frames - 1, int(round(index * (total_frames - 1) / max(1, sample_count - 1))))
            for index in range(sample_count)
        })
        results = []
        try:
            for frame_index in frame_indexes:
                capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
                success, frame = capture.read()
                if success and frame is not None:
                    results.append(_frame_result(DeepFace, frame))
        finally:
            capture.release()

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
