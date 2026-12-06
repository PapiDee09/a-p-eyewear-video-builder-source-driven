"""Component-aware eyewear segmentation and protection models (Section 05)."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class EyewearComponent(str, Enum):
    FRONT_FRAME = "front_frame"
    LEFT_LENS = "left_lens"
    RIGHT_LENS = "right_lens"
    BRIDGE = "bridge"
    LEFT_TEMPLE = "left_temple"
    RIGHT_TEMPLE = "right_temple"
    TEMPLE_TIPS = "temple_tips"
    HINGES = "hinges"
    FOLDING_JOINTS = "folding_joints"
    NOSE_PADS = "nose_pads"
    DECORATIVE_HARDWARE = "decorative_hardware"
    LOGOS_INSCRIPTIONS = "logos_inscriptions"


PROTECTED_COMPONENTS: frozenset[EyewearComponent] = frozenset(
    {
        EyewearComponent.HINGES,
        EyewearComponent.FOLDING_JOINTS,
        EyewearComponent.NOSE_PADS,
        EyewearComponent.DECORATIVE_HARDWARE,
        EyewearComponent.LOGOS_INSCRIPTIONS,
    }
)


class MaterialSurfaceType(str, Enum):
    GLOSSY_ACETATE = "glossy_acetate"
    MATTE_ACETATE = "matte_acetate"
    POLISHED_METAL = "polished_metal"
    BRUSHED_METAL = "brushed_metal"
    OPTICAL_GLASS = "optical_glass"
    POLYCARBONATE = "polycarbonate"
    UNKNOWN = "unknown"


class ComponentRegionInfo(BaseModel):
    component: EyewearComponent
    present: bool = False
    pixel_count: int = 0
    coverage_ratio: float = 0.0
    bbox: tuple[int, int, int, int] | None = None  # x, y, w, h
    material: MaterialSurfaceType = MaterialSurfaceType.UNKNOWN
    protected: bool = False
    mask_path: str | None = None
    manually_refined: bool = False


class ComponentMaskBundle(BaseModel):
    bundle_id: str
    product_id: str
    variant_id: str
    source_asset_id: str
    source_sha256: str
    image_width: int
    image_height: int
    verified: bool = False
    segmentation_method: str = "opencv_component_v1"
    regions: dict[EyewearComponent, ComponentRegionInfo] = Field(default_factory=dict)
    created_at: str
    updated_at: str
    notes: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)
