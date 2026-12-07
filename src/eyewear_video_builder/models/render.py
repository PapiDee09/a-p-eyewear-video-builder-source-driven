"""Rendering, output specification, and asynchronous job models (Sections 08, 11, 14)."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class ResolutionPreset(str, Enum):
    PREVIEW_720P = "720p"
    PRODUCTION_1080P = "1080p"
    PRODUCTION_4K = "4k"


class AspectRatio(str, Enum):
    SQUARE_1_1 = "1:1"
    PORTRAIT_9_16 = "9:16"
    LANDSCAPE_16_9 = "16:9"
    PRODUCT_4_5 = "4:5"


class OutputFormat(str, Enum):
    MP4_H264 = "mp4"
    WEBM_VP9_ALPHA = "webm_alpha"
    PNG_SEQUENCE = "png_sequence"
    STILL_PNG = "still_png"
    STILL_JPG = "still_jpg"


class RenderMode(str, Enum):
    PREVIEW = "preview"
    PRODUCTION = "production"


class OutputSpec(BaseModel):
    resolution: ResolutionPreset = ResolutionPreset.PRODUCTION_1080P
    aspect_ratio: AspectRatio = AspectRatio.LANDSCAPE_16_9
    fps: int = Field(default=30)
    duration_seconds: float = Field(default=4.0, ge=0.0, le=30.0)
    format: OutputFormat = OutputFormat.MP4_H264
    mode: RenderMode = RenderMode.PRODUCTION
    still_progress: float = Field(default=0.5, ge=0.0, le=1.0)

    def is_still_image(self) -> bool:
        return self.format in (OutputFormat.STILL_PNG, OutputFormat.STILL_JPG)

    def target_dimensions(self) -> tuple[int, int]:
        """Compute even pixel dimensions for resolution tier + aspect ratio."""
        base_long = {
            ResolutionPreset.PREVIEW_720P: 1280,
            ResolutionPreset.PRODUCTION_1080P: 1920,
            ResolutionPreset.PRODUCTION_4K: 3840,
        }[self.resolution]
        if self.aspect_ratio == AspectRatio.LANDSCAPE_16_9:
            w, h = base_long, int(round(base_long * 9 / 16))
        elif self.aspect_ratio == AspectRatio.PORTRAIT_9_16:
            h, w = base_long, int(round(base_long * 9 / 16))
        elif self.aspect_ratio == AspectRatio.SQUARE_1_1:
            side = {
                ResolutionPreset.PREVIEW_720P: 720,
                ResolutionPreset.PRODUCTION_1080P: 1080,
                ResolutionPreset.PRODUCTION_4K: 2160,
            }[self.resolution]
            w, h = side, side
        else:  # 4:5 product page
            h = {
                ResolutionPreset.PREVIEW_720P: 900,
                ResolutionPreset.PRODUCTION_1080P: 1350,
                ResolutionPreset.PRODUCTION_4K: 2700,
            }[self.resolution]
            w = int(round(h * 4 / 5))
        # Ensure H.264/VP9-compatible even dimensions
        return (w - (w % 2), h - (h % 2))


class RenderJobStatus(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    SCREENING = "screening"
    AWAITING_REVIEW = "awaiting_review"
    FAILED = "failed"
    CANCELLED = "cancelled"
    INTERRUPTED = "interrupted"


class RenderedMediaMetadata(BaseModel):
    output_path: str
    format: OutputFormat
    codec: str
    width: int
    height: int
    fps: float
    frame_count: int
    duration_seconds: float
    file_size_bytes: int
    sha256: str
    has_alpha: bool = False
    native_resolution_verified: bool = True
    source_max_width: int = 0
    source_max_height: int = 0
    usable_source_width: int = 0
    usable_source_height: int = 0
    reconstruction_level: str = ""
    mechanical_motion_mode: str = ""
    rendering_limitations: list[str] = Field(default_factory=list)
    render_duration_seconds: float = 0.0
    peak_rss_mb: float = 0.0
    preview_frames_dir: str | None = None


class RenderJob(BaseModel):
    job_id: str
    idempotency_key: str | None = None
    collection_id: str
    product_id: str
    variant_id: str
    draft_id: str
    draft_version: int
    operator_id: str
    signed_claim: str
    mode: RenderMode = RenderMode.PRODUCTION
    status: RenderJobStatus = RenderJobStatus.QUEUED
    progress_pct: float = 0.0
    current_stage: str = "queued"
    frames_rendered: int = 0
    total_frames: int = 0
    cancel_requested: bool = False
    retry_count: int = 0
    output: RenderedMediaMetadata | None = None
    error_code: str | None = None
    error_message: str | None = None
    error_details: dict[str, Any] = Field(default_factory=dict)
    screening_report_id: str | None = None
    review_status: str = "pending"  # pending | approved | rejected | revision_requested
    eligible_for_storefront: bool = False
    created_at: str
    updated_at: str
    completed_at: str | None = None
