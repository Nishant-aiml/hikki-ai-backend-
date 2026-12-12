"""Typed application exceptions + FastAPI exception handlers.

Routes/services raise these instead of `HTTPException` directly, so error
shape stays consistent ({"detail": ..., "code": ...}) across the whole API
and business logic doesn't need to know about HTTP status codes.
"""
import logging

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse

logger = logging.getLogger("app.errors")


class AppError(Exception):
    status_code = status.HTTP_500_INTERNAL_SERVER_ERROR
    code = "internal_error"

    def __init__(self, detail: str | None = None):
        self.detail = detail or self.code
        super().__init__(self.detail)


class NotFoundError(AppError):
    status_code = status.HTTP_404_NOT_FOUND
    code = "not_found"


class ConflictError(AppError):
    status_code = status.HTTP_409_CONFLICT
    code = "conflict"


class UnauthorizedError(AppError):
    status_code = status.HTTP_401_UNAUTHORIZED
    code = "unauthorized"


class ForbiddenError(AppError):
    status_code = status.HTTP_403_FORBIDDEN
    code = "forbidden"


class ValidationAppError(AppError):
    status_code = status.HTTP_422_UNPROCESSABLE_CONTENT
    code = "validation_error"


class FeatureDisabledError(AppError):
    """A real endpoint that exists but is deliberately gated off — see
    IMAGE_GENERATION_ENABLED in app/core/config.py. Distinct from 404 (the
    endpoint is real) and 403 (not a permissions issue) — a client should
    treat this as "not available yet," not "you did something wrong."
    """

    status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    code = "feature_disabled"


class ImageQuotaExceededError(AppError):
    """The user has no image allowance left (plan quota used up and no top-up credits)."""

    status_code = status.HTTP_402_PAYMENT_REQUIRED
    code = "image_quota_exceeded"


def register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(AppError)
    async def app_error_handler(request: Request, exc: AppError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail, "code": exc.code})

    @app.exception_handler(Exception)
    async def unhandled_error_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled exception on %s %s", request.method, request.url.path)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "Internal server error", "code": "internal_error"},
        )
