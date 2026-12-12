"""Shared local inference helpers for the verification vision models."""

import logging
import os
from functools import lru_cache


logger = logging.getLogger(__name__)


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

