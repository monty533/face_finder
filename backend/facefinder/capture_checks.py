"""Backend capture checks shared by image and video verification.

The browser checks are useful for immediate feedback, but they are not trusted
because the client can be modified. This module repeats the backend-enabled
face, eye, mouth and hand checks on the submitted media before it is saved or
charged. Distance, brightness and rotation checks remain frontend-only.
"""

import importlib
import importlib.util
import math
import pathlib
import sys
import types
from collections import Counter
from functools import lru_cache
from threading import Lock

from .video_frames import sample_video
from .vision_runtime import read_image


class CaptureChecksError(Exception):
    """Raised when backend capture checks cannot be evaluated."""


FAILURE_MESSAGES = {
    "no_face": "No face detected. Please ensure your face is fully visible and properly lit, then try again.",
    "multiple_faces": "Multiple faces detected. Please ensure only one face is visible.",
    "face_center": "Face not centered. Please align your face within the frame and ensure proper lighting.",
    "face_upside_down": "Face is upside down. Please turn your face upright.",
    "eyes_open_strict": "Please keep your eyes open and look directly at the camera.",
    "open_mouth": "Please keep your mouth closed.",
    "hand_on_face": "Please remove your hand from your face.",
}

FACE_LANDMARK_COUNT = 292
FACE_CENTER_TOLERANCE = 0.16
FACE_PADDING = 0.03
EYE_ASPECT_RATIO_MINIMUM = 0.16
MOUTH_ASPECT_RATIO_MAXIMUM = 0.25
VIDEO_FAILURE_RATIO = 0.25
MULTI_FACE_DETECTION_CONFIDENCE = 0.25

# Each cached MediaPipe graph owns mutable input/output state. Protect the
# individual process calls while allowing different graphs to run concurrently.
_mesh_lock = Lock()
_detector_lock = Lock()
_hands_lock = Lock()


@lru_cache(maxsize=1)
def _load_dependencies():
    try:
        import cv2
        import numpy as np
    except ImportError as error:
        raise CaptureChecksError(
            "Backend capture checks require the MediaPipe, NumPy and OpenCV dependencies."
        ) from error

    try:
        # ``import mediapipe`` eagerly imports every legacy solution and the
        # Tasks API. Load only FaceMesh, face detection and hand solutions
        # without executing the heavyweight package initializer.
        mediapipe = sys.modules.get("mediapipe")
        if mediapipe is None:
            package_spec = importlib.util.find_spec("mediapipe")
            package_locations = package_spec.submodule_search_locations if package_spec else None
            if not package_locations:
                raise ImportError("MediaPipe package path is unavailable.")
            mediapipe = types.ModuleType("mediapipe")
            mediapipe.__path__ = list(package_locations)
            mediapipe.__package__ = "mediapipe"
            sys.modules["mediapipe"] = mediapipe

        package_path = pathlib.Path(next(iter(mediapipe.__path__)))
        solutions_name = "mediapipe.python.solutions"
        solutions = sys.modules.get(solutions_name)
        if solutions is None:
            solutions = types.ModuleType(solutions_name)
            solutions.__path__ = [str(package_path / "python" / "solutions")]
            solutions.__package__ = solutions_name
            sys.modules[solutions_name] = solutions

        face_mesh = importlib.import_module("mediapipe.python.solutions.face_mesh")
        face_detection = importlib.import_module("mediapipe.python.solutions.face_detection")
        hands = importlib.import_module("mediapipe.python.solutions.hands")
    except (ImportError, AttributeError, ModuleNotFoundError) as error:
        raise CaptureChecksError(
            "Backend capture checks require the MediaPipe FaceMesh, Face Detection and Hands solutions."
        ) from error
    return cv2, face_mesh, face_detection, hands, np


@lru_cache(maxsize=1)
def _face_mesh():
    _, face_mesh, _, _, _ = _load_dependencies()
    return face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=5,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )


@lru_cache(maxsize=1)
def _face_detection():
    _, _, face_detection, _, _ = _load_dependencies()
    return face_detection.FaceDetection(
        model_selection=0,
        min_detection_confidence=MULTI_FACE_DETECTION_CONFIDENCE,
    )


@lru_cache(maxsize=1)
def _hands():
    _, _, _, hands, _ = _load_dependencies()
    return hands.Hands(
        static_image_mode=True,
        max_num_hands=2,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )


def _landmark_point(landmarks, index, width, height):
    landmark = landmarks[index]
    return (float(landmark.x * width), float(landmark.y * height))


def _distance(first, second):
    return math.hypot(first[0] - second[0], first[1] - second[1])


def _aspect_ratio(landmarks, indexes, width, height):
    points = [_landmark_point(landmarks, index, width, height) for index in indexes]
    return (_distance(points[1], points[5]) + _distance(points[2], points[4])) / max(
        2 * _distance(points[0], points[3]),
        1e-6,
    )


def _hand_touches_face(hand_result, left, right, top, bottom):
    """Return true only for a plausible hand/face overlap.

    MediaPipe can occasionally produce a partial hand landmark set on a
    background object. Treating one landmark as a hand touching the face
    creates false rejections, so require a complete hand, multiple landmarks
    in the face area, and a fingertip in that area.
    """
    fingertip_indexes = (4, 8, 12, 16, 20)
    for hand in hand_result.multi_hand_landmarks or []:
        landmarks = list(hand.landmark)
        if len(landmarks) < 21:
            continue

        def inside_face(point):
            return left <= point.x <= right and top <= point.y <= bottom

        inside_count = sum(inside_face(point) for point in landmarks[1:])
        fingertip_inside = any(inside_face(landmarks[index]) for index in fingertip_indexes)
        if inside_count >= 3 and fingertip_inside:
            return True
    return False


def _eye_ratios(landmarks, width, height):
    return (
        _aspect_ratio(landmarks, (33, 160, 158, 133, 153, 144), width, height),
        _aspect_ratio(landmarks, (263, 387, 385, 362, 380, 373), width, height),
    )


def _frame_checks(frame, policy, face_mesh, hands, cv2, face_detector=None, *, eyes_only=False):
    height, width = frame.shape[:2]
    if width <= 0 or height <= 0:
        return {"failures": ["no_face"], "face_count": 0, "metrics": {}}

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    with _mesh_lock:
        face_result = face_mesh.process(rgb_frame)
    face_landmarks = face_result.multi_face_landmarks or ()
    checks = policy.get("checks") or {}
    failures = []
    metrics = {}

    detector_faces = ()
    if checks.get("multiple_faces") and face_detector is not None:
        with _detector_lock:
            detector_result = face_detector.process(rgb_frame)
        detector_faces = detector_result.detections or ()
    face_count = max(len(face_landmarks), len(detector_faces))
    if checks.get("multiple_faces") and face_count > 1:
        return {"failures": ["multiple_faces"], "face_count": face_count, "metrics": metrics}

    if not face_landmarks:
        return {"failures": ["no_face"], "face_count": face_count, "metrics": metrics}

    landmarks = face_landmarks[0].landmark
    if len(landmarks) < FACE_LANDMARK_COUNT:
        failures.append("no_face")
        return {"failures": failures, "face_count": face_count, "metrics": metrics}

    # Intermediate video frames contribute only face/eye failures, never
    # bounding boxes or per-sample metrics.
    if eyes_only:
        if min(_eye_ratios(landmarks, width, height)) < EYE_ASPECT_RATIO_MINIMUM:
            failures.append("eyes_open_strict")
        return {"failures": failures, "face_count": face_count, "metrics": metrics}

    xs = [float(point.x) for point in landmarks]
    ys = [float(point.y) for point in landmarks]
    left = min(xs)
    right = max(xs)
    top = min(ys)
    bottom = max(ys)
    center_x = (left + right) / 2
    center_y = (top + bottom) / 2
    metrics.update({
        "center_x": round(center_x, 5),
        "center_y": round(center_y, 5),
        "face_box": {
            "left": round(left, 6),
            "top": round(top, 6),
            "right": round(right, 6),
            "bottom": round(bottom, 6),
        },
    })

    if checks.get("face_center_check") and (
        abs(center_x - 0.5) > FACE_CENTER_TOLERANCE
        or abs(center_y - 0.5) > FACE_CENTER_TOLERANCE
        or left < FACE_PADDING
        or right > 1 - FACE_PADDING
        or top < FACE_PADDING
        or bottom > 1 - FACE_PADDING
    ):
        failures.append("face_center")

    left_eye = _landmark_point(landmarks, 33, width, height)
    right_eye = _landmark_point(landmarks, 263, width, height)
    eye_midpoint = (
        (left_eye[0] + right_eye[0]) / 2,
        (left_eye[1] + right_eye[1]) / 2,
    )
    mouth_center = _landmark_point(landmarks, 13, width, height)
    chin = _landmark_point(landmarks, 152, width, height)
    metrics["upside_down"] = bool(eye_midpoint[1] > mouth_center[1] > chin[1])
    if checks.get("is_face_upside_down") and metrics["upside_down"]:
        failures.append("face_upside_down")

    if checks.get("eyes_open_strict"):
        left_eye_ratio, right_eye_ratio = _eye_ratios(landmarks, width, height)
        # Strict means both eyes must be open. Averaging allowed one closed eye
        # to be hidden by the other eye's healthy aspect ratio.
        metrics["left_eye_aspect_ratio"] = round(left_eye_ratio, 5)
        metrics["right_eye_aspect_ratio"] = round(right_eye_ratio, 5)
        metrics["eye_aspect_ratio"] = round(min(left_eye_ratio, right_eye_ratio), 5)
        if min(left_eye_ratio, right_eye_ratio) < EYE_ASPECT_RATIO_MINIMUM:
            failures.append("eyes_open_strict")

    if checks.get("open_mouth"):
        mouth_ratio = _distance(
            _landmark_point(landmarks, 13, width, height),
            _landmark_point(landmarks, 14, width, height),
        ) / max(
            _distance(
                _landmark_point(landmarks, 61, width, height),
                _landmark_point(landmarks, 291, width, height),
            ),
            1e-6,
        )
        metrics["mouth_aspect_ratio"] = round(mouth_ratio, 5)
        if mouth_ratio > MOUTH_ASPECT_RATIO_MAXIMUM:
            failures.append("open_mouth")

    if checks.get("hand_on_face"):
        with _hands_lock:
            hand_result = hands.process(rgb_frame)
        face_left = left - FACE_PADDING
        face_right = right + FACE_PADDING
        face_top = top - FACE_PADDING
        face_bottom = bottom + FACE_PADDING
        hand_detected = _hand_touches_face(
            hand_result,
            face_left,
            face_right,
            face_top,
            face_bottom,
        )
        metrics["hand_on_face"] = hand_detected
        if hand_detected:
            failures.append("hand_on_face")

    return {"failures": list(dict.fromkeys(failures)), "face_count": face_count, "metrics": metrics}


def _failure_message(failures):
    if "multiple_faces" in failures:
        return FAILURE_MESSAGES["multiple_faces"]
    return FAILURE_MESSAGES.get(failures[0], "Face verification checks did not pass.")


def verify_upload(upload, asset_type, policy, *, sampled_frames=None):
    """Run all enabled generic checks against one image or sampled video."""
    cv2, _, _, _, np = _load_dependencies()
    face_mesh = _face_mesh()
    enabled_checks = policy.get("checks") or {}
    hands = _hands() if enabled_checks.get("hand_on_face") else None
    face_detector = _face_detection() if enabled_checks.get("multiple_faces") else None
    strict_video = asset_type == "video" and enabled_checks.get("eyes_open_strict")
    extra_failures = Counter()
    extra_frames = 0

    def inspect_eyes(frame):
        nonlocal extra_frames
        result = _frame_checks(frame, policy, face_mesh, None, cv2, eyes_only=True)
        extra_frames += 1
        extra_failures.update(result["failures"])

    upload.seek(0)
    try:
        if asset_type == "image":
            frames = [read_image(upload, cv2, np, CaptureChecksError,
                                 "Unable to read the captured image for face checks.")]
        else:
            frames = sample_video(
                upload, cv2, CaptureChecksError,
                inspect_intermediate=inspect_eyes if strict_video else None,
            )
        if sampled_frames is not None:
            sampled_frames.extend(frames)

        frame_results = [
            _frame_checks(frame, policy, face_mesh, hands, cv2, face_detector)
            for frame in frames
        ]
        failures_by_code = Counter(
            failure for result in frame_results for failure in result["failures"]
        )
        failures_by_code.update(extra_failures)

        if asset_type == "image":
            failures = list(failures_by_code)
        else:
            failure_limit = max(1, math.ceil(len(frames) * VIDEO_FAILURE_RATIO))
            failures = [
                failure
                for failure, count in failures_by_code.items()
                if failure in {"no_face", "multiple_faces", "eyes_open_strict"}
                or count > failure_limit
            ]
        passed_frames = sum(not result["failures"] for result in frame_results)
        return {
            "engine": "mediapipe-python",
            "frames_checked": len(frame_results),
            "eyes_open_frames_checked": len(frame_results) + extra_frames if strict_video else 0,
            "eyes_open_failed_frames": failures_by_code["eyes_open_strict"] if strict_video else 0,
            "passed_frames": passed_frames,
            "face_counts": [result["face_count"] for result in frame_results],
            "failures": failures,
            "failed_frames": dict(failures_by_code),
            "metrics": [result["metrics"] for result in frame_results],
            "message": _failure_message(failures) if failures else "",
        }
    except CaptureChecksError:
        raise
    except Exception as error:
        raise CaptureChecksError("Unable to complete backend face checks for the captured media.") from error
    finally:
        upload.seek(0)


def verify_image_upload(upload, policy, *, sampled_frames=None):
    """Run backend capture checks for a submitted image.

    This explicit entry point keeps image-submit validation separate from the
    video path. The policy still controls which checks are enabled, including
    ``eyes_open_strict`` and ``open_mouth`` from the credential/request.
    """
    return verify_upload(upload, "image", policy, sampled_frames=sampled_frames)


def verify_video_upload(upload, policy, *, sampled_frames=None):
    """Return JSON metrics and optionally share matching frames with later checks."""
    return verify_upload(upload, "video", policy, sampled_frames=sampled_frames)
