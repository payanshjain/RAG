"""
rag/api/middleware.py

Request/response middleware for logging, timing, etc.
"""

import logging
import time
import uuid

from fastapi import Request
from starlette.middleware.base import BaseHTTPMiddleware

logger = logging.getLogger(__name__)


class RequestLoggingMiddleware(BaseHTTPMiddleware):
    """
    Logs every incoming request and response.
    Adds request ID to headers for traceability.
    """

    async def dispatch(self, request: Request, call_next):
        # Generate request ID
        request_id = str(uuid.uuid4())
        
        # Start timer
        start = time.perf_counter()
        
        # Log request
        logger.info(
            "Request started | method=%s path=%s request_id=%s",
            request.method,
            request.url.path,
            request_id,
        )
        
        # Add request ID to state (accessible in route handlers)
        request.state.request_id = request_id
        
        # Process request
        response = await call_next(request)
        
        # Calculate duration
        duration_ms = (time.perf_counter() - start) * 1000
        
        # Log response
        logger.info(
            "Request completed | method=%s path=%s status=%d duration=%.2fms request_id=%s",
            request.method,
            request.url.path,
            response.status_code,
            duration_ms,
            request_id,
        )
        
        # Add headers
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Response-Time"] = f"{duration_ms:.2f}ms"
        
        return response
