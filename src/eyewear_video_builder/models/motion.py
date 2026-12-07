"""Motion profiles, reconstruction levels, and Foldables mechanical kinematics models (Sections 04, 05)."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class ReconstructionLevel(str, Enum):
    INSUFFICIENT = "insufficient"
    LEVEL_A_PHOTOGRAPHIC = "level_a_photographic"
    LEVEL_B_MULTIVIEW = "level_b_multiview"
    LEVEL_C_VERIFIED_3D = "level_c_verified_3d"


class MechanicalMotionMode(str, Enum):
    """Explicitly differentiates 2D photographic folding approximation from verified 3D rigid-body folding."""

    UNSUPPORTED = "unsupported"
    PHOTOGRAPHIC_APPROXIMATION = "photographic_approximation"
    VERIFIED_3D_RIGID_BODY = "verified_3d_rigid_body"


class MotionProfile(str, Enum):
    STRAIGHT_FRONT_REVEAL = "straight_front_reveal"
    LEFT_THREE_QUARTER_REVEAL = "left_three_quarter_reveal"
    RIGHT_THREE_QUARTER_REVEAL = "right_three_quarter_reveal"
    CONTROLLED_HORIZONTAL_ROTATION = "controlled_horizontal_rotation"
    FULL_360_ROTATION = "full_360_rotation"
    SIDE_PROFILE_REVEAL = "side_profile_reveal"
    LENS_CLOSEUP = "lens_closeup"
    TEMPLE_CLOSEUP = "temple_closeup"
    HINGE_CLOSEUP = "hinge_closeup"
    FOLDED_PRODUCT_REVEAL = "folded_product_reveal"
    FOLDING_DEMONSTRATION = "folding_demonstration"
    UNFOLDING_DEMONSTRATION = "unfolding_demonstration"
    CINEMATIC_MACRO_MOVEMENT = "cinematic_macro_movement"
    FLOATING_PRODUCT_PRESENTATION = "floating_product_presentation"
    STATIC_CAMERA_MOVEMENT = "static_camera_movement"


class HingeJointSpec(BaseModel):
    joint_id: str
    pivot_norm_x: float = Field(ge=0.0, le=1.0)
    pivot_norm_y: float = Field(ge=0.0, le=1.0)
    pivot_3d_xyz: tuple[float, float, float] | None = None
    axis: str = Field(default="vertical_inward")  # vertical_inward | bridge_vertical | temple_mid_hinge
    axis_3d_xyz: tuple[float, float, float] | None = None
    min_angle_deg: float = Field(default=0.0, ge=0.0, le=180.0)
    max_angle_deg: float = Field(default=90.0, ge=5.0, le=180.0)
    fold_direction: str = Field(default="inward")  # inward | downward
    fold_order: int = Field(default=1, ge=1, le=6)
    side: str = Field(default="center")  # left | right | center


class FoldablesKinematicsSpec(BaseModel):
    """Per-product verified mechanical folding kinematics (Section 05)."""

    product_id: str
    mechanism_type: str  # e.g. "classic_temple_fold", "bridge_and_temple_compact_fold", "mid_temple_fold"
    verified: bool = False
    verified_by: str | None = None
    unfolded_asset_id: str | None = None
    folded_asset_id: str | None = None
    semi_folded_asset_ids: list[str] = Field(default_factory=list)
    left_hinge: HingeJointSpec | None = None
    right_hinge: HingeJointSpec | None = None
    bridge_joint: HingeJointSpec | None = None
    temple_mid_joints: list[HingeJointSpec] = Field(default_factory=list)
    notes: str = ""

    def is_executable(self) -> tuple[bool, list[str]]:
        missing: list[str] = []
        if not self.verified:
            missing.append("kinematics_not_verified")
        if not self.unfolded_asset_id:
            missing.append("unfolded_asset_id")
        if not self.folded_asset_id:
            missing.append("folded_asset_id")
        if self.left_hinge is None:
            missing.append("left_hinge")
        if self.right_hinge is None:
            missing.append("right_hinge")
        return (len(missing) == 0, missing)


class MotionEligibility(BaseModel):
    profile: MotionProfile
    supported: bool
    required_level: ReconstructionLevel
    reason: str = ""
    missing_requirements: list[str] = Field(default_factory=list)
    motion_mode_disclosure: str = ""


class ReadinessReport(BaseModel):
    product_id: str
    variant_id: str
    supported_level: ReconstructionLevel
    available_views: list[str] = Field(default_factory=list)
    missing_recommended_views: list[str] = Field(default_factory=list)
    max_native_width: int = 0
    max_native_height: int = 0
    usable_native_width: int = 0
    usable_native_height: int = 0
    supports_4k_native: bool = False
    folding_kinematics_verified: bool = False
    mechanical_motion_mode: MechanicalMotionMode = MechanicalMotionMode.UNSUPPORTED
    folding_missing_requirements: list[str] = Field(default_factory=list)
    motion_eligibility: list[MotionEligibility] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    evidence: dict[str, Any] = Field(default_factory=dict)
