"""
rag/api/errors.py

HTTP error handlers and custom exceptions.
"""

from fastapi import HTTPException, Request, status
from fastapi.responses import JSONResponse


class APIError(HTTPException):
    """Base API error with structured response."""
    
    def __init__(self, detail: str, status_code: int = 500):
        super().__init__(status_code=status_code, detail=detail)


class AuthenticationError(APIError):
    """Authentication failed."""
    
    def __init__(self, detail: str = "Invalid API key"):
        super().__init__(detail=detail, status_code=status.HTTP_401_UNAUTHORIZED)


class ValidationError(APIError):
    """Request validation failed."""
    
    def __init__(self, detail: str):
        super().__init__(detail=detail, status_code=status.HTTP_400_BAD_REQUEST)


class NotFoundError(APIError):
    """Resource not found."""
    
    def __init__(self, detail: str = "Resource not found"):
        super().__init__(detail=detail, status_code=status.HTTP_404_NOT_FOUND)


class ServiceUnavailableError(APIError):
    """Backend service unavailable."""
    
    def __init__(self, detail: str = "Service temporarily unavailable"):
        super().__init__(detail=detail, status_code=status.HTTP_503_SERVICE_UNAVAILABLE)


async def api_error_handler(request: Request, exc: APIError) -> JSONResponse:
    """Global error handler for APIError exceptions."""
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": exc.detail,
            "request_id": request.headers.get("X-Request-ID", "unknown"),
        },
    )


async def general_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Catch-all for unexpected exceptions."""
    import logging
    logger = logging.getLogger(__name__)
    logger.exception("Unhandled exception in API endpoint")
    
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "error": "Internal server error",
            "detail": str(exc),
            "request_id": request.headers.get("X-Request-ID", "unknown"),
        },
    )
