"""Non-destructive frame, temple, lens, studio, and draft configuration models (Sections 06, 09)."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, field_validator


HEX_PATTERN = r"^#[0-9A-Fa-f]{6}$"


class TempleMaterialMode(str, Enum):
    AUTO = "auto"
    GLOSSY_ACETATE = "glossy_acetate"
    MATTE_ACETATE = "matte_acetate"
    POLISHED_METAL = "polished_metal"
    BRUSHED_METAL = "brushed_metal"


class SingleTempleColor(BaseModel):
    enabled: bool = False  # False => preserve original component pixels untouched
    hex_code: str | None = Field(default=None, pattern=HEX_PATTERN)
    approved_color_id: str | None = None
    material_mode: TempleMaterialMode = TempleMaterialMode.AUTO
    specular_preservation: float = Field(default=0.88, ge=0.0, le=1.0)
    texture_preservation: float = Field(default=0.85, ge=0.0, le=1.0)


class FrameColorConfig(BaseModel):
    """Material-preserving editing for front frame, bridge, and temple tips (independent or linked)."""

    front_frame: SingleTempleColor = Field(default_factory=SingleTempleColor)
    bridge_linked_to_frame: bool = True
    bridge: SingleTempleColor = Field(default_factory=SingleTempleColor)
    temple_tips_linked_to_temples: bool = False
    temple_tips: SingleTempleColor = Field(default_factory=SingleTempleColor)

    def effective_bridge(self) -> SingleTempleColor:
        return self.front_frame if self.bridge_linked_to_frame else self.bridge


class TempleColorConfig(BaseModel):
    linked: bool = True  # Edit both simultaneously when True
    left: SingleTempleColor = Field(default_factory=SingleTempleColor)
    right: SingleTempleColor = Field(default_factory=SingleTempleColor)

    def effective_left(self) -> SingleTempleColor:
        return self.left

    def effective_right(self) -> SingleTempleColor:
        return self.left if self.linked else self.right


class LensPreset(str, Enum):
    ORIGINAL = "original"
    CLEAR = "clear"
    SMOKE_GREY = "smoke_grey"
    BLACK_TINTED = "black_tinted"
    BROWN_TINTED = "brown_tinted"
    BLUE_TINTED = "blue_tinted"
    GREEN_TINTED = "green_tinted"
    CUSTOM = "custom"


LENS_PRESET_DEFAULTS: dict[LensPreset, tuple[str | None, float, float]] = {
    # preset: (hex_code, default_tint_intensity, default_light_transmission)
    LensPreset.ORIGINAL: (None, 0.0, 0.85),
    LensPreset.CLEAR: ("#F4F7FA", 0.06, 0.95),
    LensPreset.SMOKE_GREY: ("#595D62", 0.58, 0.35),
    LensPreset.BLACK_TINTED: ("#1C1E21", 0.82, 0.14),
    LensPreset.BROWN_TINTED: ("#6B472B", 0.62, 0.30),
    LensPreset.BLUE_TINTED: ("#2D5F8B", 0.56, 0.38),
    LensPreset.GREEN_TINTED: ("#2F5943", 0.60, 0.32),
    LensPreset.CUSTOM: ("#4A5568", 0.55, 0.35),
}


class SingleLensColor(BaseModel):
    preset: LensPreset = LensPreset.ORIGINAL
    hex_code: str | None = Field(default=None, pattern=HEX_PATTERN)
    tint_intensity: float = Field(default=0.0, ge=0.0, le=1.0)
    light_transmission: float = Field(default=0.85, ge=0.05, le=0.98)
    gradient_enabled: bool = False
    gradient_bottom_hex: str | None = Field(default=None, pattern=HEX_PATTERN)
    gradient_bottom_transmission: float = Field(default=0.85, ge=0.05, le=0.98)
    gradient_split: float = Field(default=0.55, ge=0.1, le=0.9)
    reflection_preservation: float = Field(default=0.92, ge=0.0, le=1.0)

    def resolved_hex(self) -> str | None:
        if self.preset == LensPreset.ORIGINAL:
            return None
        if self.hex_code:
            return self.hex_code
        return LENS_PRESET_DEFAULTS[self.preset][0]


class LensColorConfig(BaseModel):
    linked: bool = True
    left: SingleLensColor = Field(default_factory=SingleLensColor)
    right: SingleLensColor = Field(default_factory=SingleLensColor)

    def effective_left(self) -> SingleLensColor:
        return self.left

    def effective_right(self) -> SingleLensColor:
        return self.left if self.linked else self.right


class StudioBackgroundMode(str, Enum):
    PURE_WHITE = "pure_white"  # Default: #FFFFFF
    PURE_BLACK = "pure_black"  # #000000
    NEUTRAL_GREY = "neutral_grey"  # #E5E5E7
    TRANSPARENT = "transparent"
    CUSTOM = "custom"


class LightingMode(str, Enum):
    SOFT_STUDIO = "soft_studio"
    DIRECTIONAL = "directional"


class StudioEnvironmentConfig(BaseModel):
    background_mode: StudioBackgroundMode = StudioBackgroundMode.PURE_WHITE
    custom_background_hex: str = Field(default="#FFFFFF", pattern=HEX_PATTERN)
    lighting_mode: LightingMode = LightingMode.SOFT_STUDIO
    lighting_angle_deg: float = Field(default=35.0, ge=-180.0, le=180.0)
    lighting_intensity: float = Field(default=0.15, ge=0.0, le=1.0)
    contact_shadow_intensity: float = Field(default=0.28, ge=0.0, le=1.0)
    floating_shadow_intensity: float = Field(default=0.22, ge=0.0, le=1.0)
    reflection_intensity: float = Field(default=0.14, ge=0.0, le=1.0)
    camera_distance: float = Field(default=1.0, ge=0.5, le=2.2)
    camera_focal_length_mm: float = Field(default=85.0, ge=35.0, le=135.0)
    product_offset_x: float = Field(default=0.0, ge=-0.35, le=0.35)
    product_offset_y: float = Field(default=0.0, ge=-0.35, le=0.35)
    product_scale: float = Field(default=0.82, ge=0.35, le=1.25)

    def resolved_background_hex(self) -> str | None:
        if self.background_mode == StudioBackgroundMode.PURE_WHITE:
            return "#FFFFFF"
        if self.background_mode == StudioBackgroundMode.PURE_BLACK:
            return "#000000"
        if self.background_mode == StudioBackgroundMode.NEUTRAL_GREY:
            return "#E5E5E7"
        if self.background_mode == StudioBackgroundMode.TRANSPARENT:
            return None
        return self.custom_background_hex

    @field_validator("custom_background_hex")
    @classmethod
    def _normalize_hex(cls, value: str) -> str:
        return value.upper()


class DraftStatus(str, Enum):
    DRAFT = "draft"
    ARCHIVED = "archived"


class DraftConfiguration(BaseModel):
    draft_id: str
    name: str
    collection_id: str
    product_id: str
    variant_id: str
    source_asset_ids: list[str]
    source_asset_hashes: dict[str, str] = Field(default_factory=dict)
    mask_bundle_ids: dict[str, str] = Field(default_factory=dict)
    frame_colors: FrameColorConfig = Field(default_factory=FrameColorConfig)
    temple_colors: TempleColorConfig = Field(default_factory=TempleColorConfig)
    lens_colors: LensColorConfig = Field(default_factory=LensColorConfig)
    studio: StudioEnvironmentConfig = Field(default_factory=StudioEnvironmentConfig)
    motion_profile: str = "straight_front_reveal"
    motion_params: dict[str, Any] = Field(default_factory=dict)
    output_config: dict[str, Any] = Field(default_factory=dict)
    reconstruction_level: str = "level_a_photographic"
    engine_version: str = "2.0.0"
    version: int = 1
    status: DraftStatus = DraftStatus.DRAFT
    created_by: str = "operator"
    created_at: str
    updated_at: str
