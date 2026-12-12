"""Local age estimation for already-captured face media.

This is an optional reporting check.  It returns an estimated age only; it
does not make an identity, eligibility, or age-of-majority decision.
"""

from functools import lru_cache
from statistics import median
import tempfile

from .deepface_runtime import get_deepface


class AgeCheckError(Exception):
    """Raised when the local age model cannot process the capture."""


MAX_VIDEO_FRAMES = 5


@lru_cache(maxsize=1)
def _dependencies():
    try:
        import cv2
        import numpy as np
    except Exception as error:  # pragma: no cover - depends on optional runtime packages
        raise AgeCheckError("Local age check dependencies are unavailable.") from error
    try:
        deepface = get_deepface("Age")
    except Exception as error:  # pragma: no cover - depends on optional runtime packages
        raise AgeCheckError("Local age check dependencies are unavailable.") from error
    return cv2, np, deepface


def _largest_face_result(results):
    if isinstance(results, dict):
        results = [results]
    if not isinstance(results, (list, tuple)):
        return None

    candidates = []
    for result in results:
        if not isinstance(result, dict):
            continue
        try:
            estimated_age = float(result.get("age"))
        except (TypeError, ValueError):
            continue
        if estimated_age < 0 or estimated_age > 120:
            continue
        region = result.get("region") or {}
        try:
            area = max(0, int(region.get("w", 0))) * max(0, int(region.get("h", 0)))
        except (AttributeError, TypeError, ValueError):
            area = 0
        candidates.append((area, estimated_age))

    return max(candidates, key=lambda item: item[0]) if candidates else None


def _analyze_frame(frame, deepface):
    try:
        results = deepface.analyze(
            img_path=frame,
            actions=("age",),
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
        raise AgeCheckError("The local age model could not analyze the capture.") from error
    return _largest_face_result(results)


def _result_from_ages(ages, frames_checked, detected_frames):
    estimated_age = round(float(median(ages)), 1)
    if estimated_age.is_integer():
        estimated_age = int(estimated_age)
    return {
        "engine": "deepface-age",
        "estimated_age": estimated_age,
        "frames_checked": frames_checked,
        "detected_frames": detected_frames,
    }


def _verify_image(upload):
    cv2, np, deepface = _dependencies()
    data = upload.read()
    image = cv2.imdecode(np.frombuffer(data, dtype="uint8"), cv2.IMREAD_COLOR)
    if image is None:
        raise AgeCheckError("The image could not be decoded for age check.")
    analyzed = _analyze_frame(image, deepface)
    if not analyzed:
        raise AgeCheckError("No face was detected for age check.")
    return _result_from_ages([analyzed[1]], 1, 1)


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
            raise AgeCheckError("The video could not be opened for age check.")

        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        frame_step = max(1, total_frames // MAX_VIDEO_FRAMES) if total_frames else 1
        frame_index = 0
        checked = 0
        ages = []
        while checked < MAX_VIDEO_FRAMES:
            success, frame = capture.read()
            if not success:
                break
            if frame_index % frame_step == 0:
                checked += 1
                analyzed = _analyze_frame(frame, deepface)
                if analyzed:
                    ages.append(analyzed[1])
            frame_index += 1
        capture.release()

    if not ages:
        raise AgeCheckError("No face was detected for age check.")
    return _result_from_ages(ages, checked, len(ages))


def verify_upload(upload, asset_type):
    """Estimate the most prominent face's age in an image or sampled video."""
    try:
        if asset_type == "image":
            return _verify_image(upload)
        if asset_type == "video":
            return _verify_video(upload)
        raise AgeCheckError("Unsupported capture type for age check.")
    finally:
        upload.seek(0)
