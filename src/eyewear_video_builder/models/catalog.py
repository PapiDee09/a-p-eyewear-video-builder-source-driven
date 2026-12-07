"""Dynamic, brand-agnostic catalog models for Collections, Products, Variants, and Source Assets."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class ViewAngle(str, Enum):
    FRONT = "front"
    LEFT_THREE_QUARTER = "left_three_quarter"
    RIGHT_THREE_QUARTER = "right_three_quarter"
    LEFT_SIDE = "left_side"
    RIGHT_SIDE = "right_side"
    TOP = "top"
    BACK = "back"
    FOLDED = "folded"
    SEMI_FOLDED = "semi_folded"
    DETAIL_HINGE = "detail_hinge"
    DETAIL_LENS = "detail_lens"
    DETAIL_TEMPLE = "detail_temple"
    TURNTABLE_FRAME = "turntable_frame"


class AssetMediaType(str, Enum):
    IMAGE = "image"
    VIDEO = "video"
    MODEL_3D = "model_3d"


class FoldState(str, Enum):
    UNFOLDED = "unfolded"
    SEMI_FOLDED = "semi_folded"
    FOLDED = "folded"
    UNKNOWN = "unknown"


class ApprovedColorSwatch(BaseModel):
    color_id: str
    name: str
    hex_code: str = Field(pattern=r"^#[0-9A-Fa-f]{6}$")
    material_hint: str | None = None


class SourceAsset(BaseModel):
    asset_id: str
    product_id: str
    variant_id: str
    media_type: AssetMediaType
    view_angle: ViewAngle
    fold_state: FoldState = FoldState.UNFOLDED
    path_or_url: str
    width: int | None = None
    height: int | None = None
    usable_foreground_width: int | None = None
    usable_foreground_height: int | None = None
    sha256: str | None = None
    turntable_angle_deg: float | None = None
    # Legacy flag retained for schema compatibility ONLY; NEVER independently unlocks Level C
    verified_3d_projection: bool = False
    provenance: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)


class Collection(BaseModel):
    collection_id: str
    name: str
    slug: str
    brand_name: str = ""
    description: str = ""
    is_foldable_collection: bool = False


class ProductVariant(BaseModel):
    variant_id: str
    product_id: str
    collection_id: str
    sku: str
    name: str
    original_frame_color_name: str | None = None
    original_frame_hex: str | None = None
    original_temple_color_name: str | None = None
    original_temple_hex: str | None = None
    original_lens_color_name: str | None = None
    original_lens_hex: str | None = None
    approved_frame_colors: list[ApprovedColorSwatch] = Field(default_factory=list)
    approved_temple_colors: list[ApprovedColorSwatch] = Field(default_factory=list)
    approved_lens_colors: list[ApprovedColorSwatch] = Field(default_factory=list)
    assets: list[SourceAsset] = Field(default_factory=list)
    validation_status: str = "unvalidated"
    is_synthetic_fixture: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)


class Product(BaseModel):
    product_id: str
    collection_id: str
    name: str
    brand_name: str = ""
    sku_prefix: str = ""
    frame_material: str = "acetate"
    lens_material: str = "optical_glass"
    physical_dimensions_mm: dict[str, float] = Field(default_factory=dict)
    is_foldable: bool = False
    has_folding_kinematics: bool = False
    kinematics_spec: dict[str, Any] | None = None
    is_synthetic_fixture: bool = False
    package_version: str = "2.0"
    variants: list[ProductVariant] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
