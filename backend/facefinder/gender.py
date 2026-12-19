"""Local gender check for already-captured face media.

This is an optional reporting check.  It does not decide whether a capture is
valid and it deliberately returns ``unknown`` when the model confidence is
too low.  DeepFace runs locally with its bundled gender model; no API call is
made.
"""

from functools import lru_cache

from .deepface_runtime import attribute_frames, get_deepface


class GenderCheckError(Exception):
    """Raised when the local gender model cannot process the capture."""


GENDER_CONFIDENCE_THRESHOLD = 60.0


@lru_cache(maxsize=1)
def _dependencies():
    try:
        import cv2
        import numpy as np
    except Exception as error:  # pragma: no cover - depends on optional runtime packages
        raise GenderCheckError("Local gender check dependencies are unavailable.") from error
    try:
        deepface = get_deepface("Gender")
    except Exception as error:  # pragma: no cover - depends on optional runtime packages
        raise GenderCheckError("Local gender check dependencies are unavailable.") from error
    return cv2, np, deepface


def _gender_scores(result):
    scores = result.get("gender") if isinstance(result, dict) else None
    if not isinstance(scores, dict):
        return None
    normalized = {}
    for label, value in scores.items():
        key = str(label).strip().lower()
        try:
            score = float(value)
        except (TypeError, ValueError):
            continue
        if key in {"man", "male", "m", "men"}:
            normalized["male"] = score
        elif key in {"woman", "female", "f", "women"}:
            normalized["female"] = score
    if not normalized:
        return None
    normalized.setdefault("male", 0.0)
    normalized.setdefault("female", 0.0)
    return normalized


def _largest_face_result(results):
    if isinstance(results, dict):
        results = [results]
    if not isinstance(results, (list, tuple)):
        return None
    candidates = []
    for result in results:
        scores = _gender_scores(result)
        if not scores:
            continue
        region = result.get("region") if isinstance(result, dict) else {}
        try:
            area = max(0, int(region.get("w", 0))) * max(0, int(region.get("h", 0)))
        except (AttributeError, TypeError, ValueError):
            area = 0
        candidates.append((area, result, scores))
    if not candidates:
        return None
    return max(candidates, key=lambda item: item[0])


def _analyze_frame(frame, deepface):
    try:
        results = deepface.analyze(
            img_path=frame,
            actions=("gender",),
            enforce_detection=True,
            detector_backend="opencv",
            align=True,
            silent=True,
        )
    except ValueError:
        # A video frame can legitimately contain no detectable face.  The
        # caller aggregates usable frames and only fails if none are usable.
        return None
    except Exception as error:
        raise GenderCheckError("The local gender model could not analyze the capture.") from error
    return _largest_face_result(results)


def _result_from_scores(scores, frames_checked, detected_frames):
    male = round(max(0.0, min(100.0, scores["male"] / max(detected_frames, 1))), 2)
    female = round(max(0.0, min(100.0, scores["female"] / max(detected_frames, 1))), 2)
    if male >= female:
        gender, confidence = "male", male
    else:
        gender, confidence = "female", female
    if confidence < GENDER_CONFIDENCE_THRESHOLD:
        gender = "unknown"
    return {
        "engine": "deepface-gender",
        "gender": gender,
        "confidence": confidence,
        "scores": {"male": male, "female": female},
        "frames_checked": frames_checked,
        "detected_frames": detected_frames,
    }


def verify_upload(upload, asset_type, *, image_frame=None, video_frames=None):
    """Classify the most prominent face in an image or sampled video frames."""
    try:
        cv2, np, deepface = _dependencies()
        frames = attribute_frames(
            upload, asset_type, cv2, np, GenderCheckError, "gender",
            image_frame=image_frame, video_frames=video_frames,
        )
        detected = 0
        scores = {"male": 0.0, "female": 0.0}
        for frame in frames:
            analyzed = _analyze_frame(frame, deepface)
            if analyzed:
                detected += 1
                scores["male"] += analyzed[2]["male"]
                scores["female"] += analyzed[2]["female"]
        if not detected:
            raise GenderCheckError("No face was detected for gender check.")
        return _result_from_scores(scores, len(frames), detected)
    finally:
        upload.seek(0)
