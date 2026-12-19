"""Sequential decoding for browser recordings without a seek index."""

import shutil
import tempfile
from contextlib import contextmanager


VIDEO_SAMPLE_COUNT = 8


def sample_indices(count, limit):
    """Evenly spaced indices, including both ends when available."""
    size = min(limit, count)
    if size <= 1:
        return range(size)
    return [round(i * (count - 1) / (size - 1)) for i in range(size)]


@contextmanager
def _video_path(upload):
    """Django already spools large uploads to a local temporary file."""
    upload.seek(0)
    path = getattr(upload, "temporary_file_path", None)
    if callable(path):
        upload.flush()
        yield path()
        return

    with tempfile.NamedTemporaryFile(suffix=".webm") as temporary_file:
        try:
            shutil.copyfileobj(upload, temporary_file)
            temporary_file.flush()
        finally:
            upload.seek(0)
        yield temporary_file.name


@contextmanager
def _capture(path, cv2, error_type):
    capture = cv2.VideoCapture(path)
    try:
        if not capture.isOpened():
            raise error_type("Unable to read the captured video. Please record again.")
        yield capture
    finally:
        capture.release()


def sample_video(upload, cv2, error_type, *, inspect_intermediate=None):
    """Keep evenly spaced frames, including both ends, and stream any extra checks.

    MediaRecorder WebM can report a negative frame count and appear to seek
    successfully while returning no frames. Count actual decoded frames, then
    reopen from the start. Only the general samples are retained in memory.
    """
    with _video_path(upload) as path:
        with _capture(path, cv2, error_type) as capture:
            count = 0
            while capture.grab():
                count += 1
        if count < 2:
            raise error_type("Too few video frames to verify the recording. Please record again.")

        indexes = set(sample_indices(count, VIDEO_SAMPLE_COUNT))
        samples = []
        with _capture(path, cv2, error_type) as capture:
            for index in range(count):
                if not capture.grab():
                    raise error_type("Unable to read the full video. Please record again.")
                if index not in indexes and inspect_intermediate is None:
                    continue
                success, frame = capture.retrieve()
                if not success or frame is None:
                    raise error_type("Unable to decode a video frame. Please record again.")
                if index in indexes:
                    samples.append(frame)
                else:
                    inspect_intermediate(frame)
        return samples
