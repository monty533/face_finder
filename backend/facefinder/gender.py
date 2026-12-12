"""Local gender check for already-captured face media.

This is an optional reporting check.  It does not decide whether a capture is
valid and it deliberately returns ``unknown`` when the model confidence is
too low.  DeepFace runs locally with its bundled gender model; no API call is
made.
"""

from functools import lru_cache
import tempfile

from .deepface_runtime import get_deepface


class GenderCheckError(Exception):
    """Raised when the local gender model cannot process the capture."""


GENDER_CONFIDENCE_THRESHOLD = 60.0
MAX_VIDEO_FRAMES = 5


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


def _verify_image(upload):
    cv2, np, deepface = _dependencies()
    data = upload.read()
    image = cv2.imdecode(np.frombuffer(data, dtype="uint8"), cv2.IMREAD_COLOR)
    if image is None:
        raise GenderCheckError("The image could not be decoded for gender check.")
    analyzed = _analyze_frame(image, deepface)
    if not analyzed:
        raise GenderCheckError("No face was detected for gender check.")
    _, _, scores = analyzed
    return _result_from_scores(scores, 1, 1)


def _verify_video(upload):
    cv2, _, deepface = _dependencies()
    content_type = str(getattr(upload, "content_type", "") or "").lower()
    suffix = {
        "video/mp4": ".mp4",
        "video/quicktime": ".mov",
        "video/webm": ".webm",
    }.get(content_type, ".webm")
    with tempfile.NamedTemporaryFile(suffix=suffix) as temporary_file:
        for chunk in upload.chunks():
            temporary_file.write(chunk)
        temporary_file.flush()
        capture = cv2.VideoCapture(temporary_file.name)
        if not capture.isOpened():
            raise GenderCheckError("The video could not be opened for gender check.")
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        frame_step = max(1, total_frames // MAX_VIDEO_FRAMES) if total_frames else 1
        frame_index = 0
        checked = 0
        detected = 0
        scores = {"male": 0.0, "female": 0.0}
        while checked < MAX_VIDEO_FRAMES:
            success, frame = capture.read()
            if not success:
                break
            if frame_index % frame_step == 0:
                checked += 1
                analyzed = _analyze_frame(frame, deepface)
                if analyzed:
                    detected += 1
                    scores["male"] += analyzed[2]["male"]
                    scores["female"] += analyzed[2]["female"]
            frame_index += 1
        capture.release()
    if not detected:
        raise GenderCheckError("No face was detected for gender check.")
    return _result_from_scores(scores, checked, detected)


def verify_upload(upload, asset_type):
    """Classify the most prominent face in an image or sampled video frames."""
    try:
        if asset_type == "image":
            return _verify_image(upload)
        if asset_type == "video":
            return _verify_video(upload)
        raise GenderCheckError("Unsupported capture type for gender check.")
    finally:
        upload.seek(0)
