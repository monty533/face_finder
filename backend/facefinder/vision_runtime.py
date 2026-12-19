"""Shared local inference helpers for the verification vision models."""

import logging
import os
from functools import lru_cache
from itertools import islice

from .video_frames import VIDEO_SAMPLE_COUNT


logger = logging.getLogger(__name__)


def read_image(upload, cv2, np, error_type, message):
    """Decode a BGR image and leave the upload ready for storage."""
    upload.seek(0)
    try:
        data = np.frombuffer(upload.read(), dtype=np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    except cv2.error as error:
        raise error_type(message) from error
    finally:
        upload.seek(0)
    if image is None:
        raise error_type(message)
    return image


def classify_crops(session, crops, np, *, output_size):
    """Run the v1 classifiers on bounded batches of same-size BGR crops."""
    model_input = session.get_inputs()[0]
    output_name = session.get_outputs()[0].name
    batch_size = 1 if model_input.shape[0] == 1 else VIDEO_SAMPLE_COUNT
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]
    usable = (crop for crop in crops if crop is not None)
    while batch := list(islice(usable, batch_size)):
        height, width = batch[0].shape[:2]
        tensor = np.empty((len(batch), 3, height, width), dtype=np.float32)
        for index, crop in enumerate(batch):
            tensor[index] = crop[:, :, ::-1].transpose(2, 0, 1)
        tensor /= 255.0
        tensor -= mean
        tensor /= std
        output = session.run([output_name], {model_input.name: tensor})[0]
        if output.shape[0] != len(batch) or output.size != len(batch) * output_size:
            raise ValueError("Classifier output does not match the input batch.")
        yield from output.reshape(len(batch), output_size)


def resolve_model_path(environment_name, default_path):
    """Resolve a model path from env without depending on a developer machine path."""
    configured_path = os.getenv(environment_name, "").strip()
    if not configured_path:
        return default_path
    path = os.path.expanduser(configured_path)
    if os.path.isabs(path):
        return path
    backend_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    return os.path.join(backend_root, path)


def _requested_providers(onnxruntime):
    configured = os.getenv("VISION_ORT_PROVIDERS", "CPUExecutionProvider")
    available = set(onnxruntime.get_available_providers())
    providers = [item.strip() for item in configured.split(",") if item.strip() and item.strip() in available]
    if "CPUExecutionProvider" in available and "CPUExecutionProvider" not in providers:
        providers.append("CPUExecutionProvider")
    if not providers:
        providers = ["CPUExecutionProvider"]
    return providers


@lru_cache(maxsize=8)
def create_optimized_onnx_session(model_path):
    """Create and cache one optimized ONNX session per model path."""
    try:
        # pyrefly: ignore[missing-import]
        import onnxruntime
    except ImportError as error:
        raise RuntimeError("ONNX Runtime is not installed on the server.") from error

    options = onnxruntime.SessionOptions()
    options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.execution_mode = onnxruntime.ExecutionMode.ORT_SEQUENTIAL
    try:
        configured_threads = int(os.getenv("VISION_ORT_INTRA_OP_THREADS", "0"))
    except ValueError:
        configured_threads = 0
    if configured_threads > 0:
        options.intra_op_num_threads = configured_threads
    else:
        options.intra_op_num_threads = max(1, min(4, (os.cpu_count() or 1) // 2 or 1))
    options.inter_op_num_threads = 1

    providers = _requested_providers(onnxruntime)
    session = onnxruntime.InferenceSession(
        str(model_path),
        sess_options=options,
        providers=providers,
    )
    logger.info(
        "vision_onnx_session_loaded model=%s providers=%s intra_op_threads=%s",
        model_path,
        providers,
        options.intra_op_num_threads,
    )
    return session

