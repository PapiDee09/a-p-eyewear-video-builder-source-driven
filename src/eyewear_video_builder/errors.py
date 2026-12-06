"""Transparent, structured failure types for the Eyewear Video Builder (Section 19)."""

from __future__ import annotations

from enum import Enum
from typing import Any


class BuilderErrorCode(str, Enum):
    MISSING_PRODUCT_ASSETS = "MISSING_PRODUCT_ASSETS"
    INSUFFICIENT_SOURCE_ANGLES = "INSUFFICIENT_SOURCE_ANGLES"
    UNSUPPORTED_FOLDING_GEOMETRY = "UNSUPPORTED_FOLDING_GEOMETRY"
    UNSUPPORTED_RECONSTRUCTION_LEVEL = "UNSUPPORTED_RECONSTRUCTION_LEVEL"
    INVALID_COMPONENT_MASKS = "INVALID_COMPONENT_MASKS"
    NATIVE_RESOLUTION_EXCEEDED = "NATIVE_RESOLUTION_EXCEEDED"
    UNSUPPORTED_TRANSPARENCY_FORMAT = "UNSUPPORTED_TRANSPARENCY_FORMAT"
    UNAVAILABLE_RENDER_ENGINE = "UNAVAILABLE_RENDER_ENGINE"
    INSUFFICIENT_RESOURCES = "INSUFFICIENT_RESOURCES"
    VIDEO_ENCODING_FAILED = "VIDEO_ENCODING_FAILED"
    FIDELITY_SCREENING_FAILED = "FIDELITY_SCREENING_FAILED"
    JOB_INTERRUPTED_RECOVERABLE = "JOB_INTERRUPTED_RECOVERABLE"
    OWNERSHIP_VIOLATION = "OWNERSHIP_VIOLATION"
    UNAUTHORIZED = "UNAUTHORIZED"
    SOURCE_IMMUTABILITY_VIOLATION = "SOURCE_IMMUTABILITY_VIOLATION"
    CATALOG_UNAVAILABLE = "CATALOG_UNAVAILABLE"
    NOT_FOUND = "NOT_FOUND"
    CONFLICT = "CONFLICT"


class BuilderError(Exception):
    """Domain error carrying a machine-readable failure code and diagnostic details."""

    def __init__(
        self,
        code: BuilderErrorCode,
        message: str,
        *,
        http_status: int = 400,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.http_status = http_status
        self.details = details or {}

    def to_dict(self) -> dict[str, Any]:
        return {
            "error_code": self.code.value,
            "message": self.message,
            "details": self.details,
        }
