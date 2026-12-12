"""Shared, safe initialization for DeepFace attribute models.

DeepFace caches its models in ``$DEEPFACE_HOME/.deepface/weights``.  Its
download helper is not safe when several verification requests initialize the
same model at the same time, so a single request can otherwise start several
downloads of the same file.
"""

from contextlib import contextmanager
from functools import lru_cache
import logging
import os
from pathlib import Path
import threading

try:  # pragma: no cover - Windows fallback is covered by the thread lock
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None


logger = logging.getLogger(__name__)
_thread_locks = {}
_thread_locks_guard = threading.Lock()


def _thread_lock(model_name):
    with _thread_locks_guard:
        return _thread_locks.setdefault(model_name, threading.Lock())


def _weights_directory():
    deepface_home = os.getenv("DEEPFACE_HOME") or str(Path.home())
    return Path(deepface_home).expanduser() / ".deepface" / "weights"


@contextmanager
def _model_lock(model_name):
    """Serialize model downloads within a process and across worker processes."""
    with _thread_lock(model_name):
        weights_directory = _weights_directory()
        weights_directory.mkdir(parents=True, exist_ok=True)
        lock_path = weights_directory / f".{model_name.lower()}-model.lock"
        with lock_path.open("a+") as lock_file:
            if fcntl is not None:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                yield weights_directory
            finally:
                if fcntl is not None:
                    fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


@lru_cache(maxsize=None)
def get_deepface(model_name):
    """Import DeepFace and build one attribute model once per worker."""
    try:
        # pyrefly: ignore[missing-import]
        from deepface import DeepFace
    except Exception as error:  # pragma: no cover - optional runtime package
        raise ImportError("DeepFace is unavailable for local attribute checks.") from error

    with _model_lock(model_name) as weights_directory:
        logger.info(
            "deepface_attribute_model_initializing model=%s weights_directory=%s",
            model_name,
            weights_directory,
        )
        DeepFace.build_model(task="facial_attribute", model_name=model_name)
        logger.info("deepface_attribute_model_ready model=%s", model_name)
    return DeepFace
