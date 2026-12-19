"""Local age estimation for already-captured face media.

This is an optional reporting check.  It returns an estimated age only; it
does not make an identity, eligibility, or age-of-majority decision.
"""

from functools import lru_cache
from statistics import median

from .deepface_runtime import attribute_frames, get_deepface


class AgeCheckError(Exception):
    """Raised when the local age model cannot process the capture."""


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


def verify_upload(upload, asset_type, *, image_frame=None, video_frames=None):
    """Estimate the most prominent face's age in an image or sampled video."""
    try:
        cv2, np, deepface = _dependencies()
        frames = attribute_frames(
            upload, asset_type, cv2, np, AgeCheckError, "age",
            image_frame=image_frame, video_frames=video_frames,
        )
        ages = []
        for frame in frames:
            analyzed = _analyze_frame(frame, deepface)
            if analyzed:
                ages.append(analyzed[1])
        if not ages:
            raise AgeCheckError("No face was detected for age check.")
        return _result_from_ages(ages, len(frames), len(ages))
    finally:
        upload.seek(0)
