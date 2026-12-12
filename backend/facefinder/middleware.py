import logging
import time
import uuid
from contextvars import ContextVar


logger = logging.getLogger(__name__)
request_id_context = ContextVar("facefinder_request_id", default="-")


class RequestIDFilter(logging.Filter):
    def filter(self, record):
        record.request_id = request_id_context.get()
        return True


class RequestLoggingMiddleware:
    """Log request timing and status without logging bodies or credentials."""

    def __init__(self, get_response):
        self.get_response = get_response

    def __call__(self, request):
        request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
        request.request_id = request_id
        context_token = request_id_context.set(request_id)
        started_at = time.perf_counter()

        try:
            response = self.get_response(request)
        except Exception:
            duration_ms = (time.perf_counter() - started_at) * 1000
            logger.exception(
                "request_failed request_id=%s method=%s path=%s duration_ms=%.2f",
                request_id,
                request.method,
                request.path,
                duration_ms,
            )
            raise
        else:
            duration_ms = (time.perf_counter() - started_at) * 1000
            level = logging.INFO if response.status_code < 400 else logging.WARNING
            logger.log(
                level,
                "request_complete method=%s path=%s status=%s duration_ms=%.2f",
                request.method,
                request.path,
                response.status_code,
                duration_ms,
            )
            response["X-Request-ID"] = request_id
            return response
        finally:
            request_id_context.reset(context_token)
