"""Reusable Production Presets — portable across products & brands (Section 10).

Presets store ONLY portable production parameters (studio environment, camera movement,
motion profile, output defaults). They NEVER transfer product-specific geometry,
component masks, or per-product mechanical hinge parameters.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, Field

from eyewear_video_builder.models.customization import (
    LightingMode,
    StudioBackgroundMode,
    StudioEnvironmentConfig,
)
from eyewear_video_builder.models.motion import MotionProfile, ReadinessReport
from eyewear_video_builder.models.render import (
    AspectRatio,
    OutputFormat,
    OutputSpec,
    RenderMode,
    ResolutionPreset,
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class ProductionPreset(BaseModel):
    """Portable, reusable eyewear production preset (product-agnostic)."""

    preset_id: str
    name: str
    description: str = ""
    category: str = "studio"  # studio | reveal | detail | mechanical | rotation | custom
    builtin: bool = False
    motion_profile: MotionProfile
    studio: StudioEnvironmentConfig = Field(default_factory=StudioEnvironmentConfig)
    output_spec: OutputSpec = Field(default_factory=OutputSpec)
    camera_trajectory: dict[str, Any] = Field(default_factory=dict)
    tags: list[str] = Field(default_factory=list)
    created_at: str = Field(default_factory=_utc_now)
    updated_at: str = Field(default_factory=_utc_now)


class EvaluatedPreset(BaseModel):
    """Production preset paired with live readiness eligibility for the selected variant."""

    preset: ProductionPreset
    supported: bool
    reason: str
    missing_requirements: list[str] = Field(default_factory=list)


def get_builtin_production_presets() -> list[ProductionPreset]:
    """Return the 14 configurable studio & motion production presets (Section 10)."""
    ts = "2026-01-01T00:00:00+00:00"
    return [
        ProductionPreset(
            preset_id="preset_pure_white_studio",
            name="Pure White Studio (#FFFFFF)",
            description="Commercial e-commerce pure white studio sweep with subtle contact shadow and controlled camera push.",
            category="studio",
            builtin=True,
            motion_profile=MotionProfile.STATIC_CAMERA_MOVEMENT,
            studio=StudioEnvironmentConfig(
                background_mode=StudioBackgroundMode.PURE_WHITE,
                lighting_mode=LightingMode.SOFT_STUDIO,
                contact_shadow_intensity=0.28,
                reflection_intensity=0.14,
            ),
            output_spec=OutputSpec(resolution=ResolutionPreset.PRODUCTION_1080P, aspect_ratio=AspectRatio.LANDSCAPE_16_9, fps=30, duration_seconds=4.0, format=OutputFormat.MP4_H264, mode=RenderMode.PRODUCTION),
            tags=["studio", "white", "ecommerce"],
            created_at=ts,
            updated_at=ts,
        ),
        ProductionPreset(
            preset_id="preset_pure_black_studio",
            name="Pure Black Studio",
            description="High-contrast luxury pure black (#000000) studio lighting presentation.",
            category="studio",
            builtin=True,
            motion_profile=MotionProfile.STRAIGHT_FRONT_REVEAL,
            studio=StudioEnvironmentConfig(
                background_mode=StudioBackgroundMode.PURE_BLACK,
                lighting_mode=LightingMode.DIRECTIONAL,
                lighting_angle_deg=35.0,
                lighting_intensity=0.25,
                contact_shadow_intensity=0.0,
                reflection_intensity=0.0,
            ),
            output_spec=OutputSpec(resolution=ResolutionPreset.PRODUCTION_1080P, aspect_ratio=AspectRatio.LANDSCAPE_16_9, fps=30, duration_seconds=4.0, format=OutputFormat.MP4_H264, mode=RenderMode.PRODUCTION),
            tags=["studio", "black", "luxury"],
            created_at=ts,
            updated_at=ts,
        ),
        ProductionPreset(
            preset_id="preset_transparent_product",
            name="Transparent Product Presentation",
            description="Alpha-channel transparent WebM/VP9 product presentation for storefront overlays.",
            category="studio",
            builtin=True,
            motion_profile=MotionProfile.STRAIGHT_FRONT_REVEAL,
            studio=StudioEnvironmentConfig(
                background_mode=StudioBackgroundMode.TRANSPARENT,
                contact_shadow_intensity=0.0,
                reflection_intensity=0.0,
            ),
            output_spec=OutputSpec(resolution=ResolutionPreset.PRODUCTION_1080P, aspect_ratio=AspectRatio.SQUARE_1_1, fps=30, duration_seconds=3.0, format=OutputFormat.WEBM_VP9_ALPHA, mode=RenderMode.PRODUCTION),
            tags=["transparent", "alpha", "overlay"],
            created_at=ts,
            updated_at=ts,
        ),
        ProductionPreset(
            preset_id="preset_floating_eyewear",
            name="Floating Eyewear Presentation",
            description="Zero-gravity floating hover with soft elevation-coupled studio shadow.",
            category="studio",
            builtin=True,
            motion_profile=MotionProfile.FLOATING_PRODUCT_PRESENTATION,
            studio=StudioEnvironmentConfig(
                background_mode=StudioBackgroundMode.PURE_WHITE,
                floating_shadow_intensity=0.26,
                reflection_intensity=0.0,
            ),
            output_spec=OutputSpec(resolution=ResolutionPreset.PRODUCTION_1080P, aspect_ratio=AspectRatio.PRODUCT_4_5, fps=30, duration_seconds=4.0, format=OutputFormat.MP4_H264, mode=RenderMode.PRODUCTION),
            tags=["floating", "hover", "pdp"],
            created_at=ts,
            updated_at=ts,
        ),
        ProductionPreset(
            preset_id="preset_front_reveal",
            name="Front Reveal",
            description="Clean straight-front studio reveal preserving silhouette and branding.",
            category="reveal",
            builtin=True,
            motion_profile=MotionProfile.STRAIGHT_FRONT_REVEAL,
            studio=StudioEnvironmentConfig(background_mode=StudioBackgroundMode.PURE_WHITE),
            output_spec=OutputSpec(resolution=ResolutionPreset.PRODUCTION_1080P, aspect_ratio=AspectRatio.LANDSCAPE_16_9, fps=30, duration_seconds=3.5, format=OutputFormat.MP4_H264, mode=RenderMode.PRODUCTION),
            tags=["front", "reveal"],
            created_at=ts,
            updated_at=ts,
        ),
        ProductionPreset(
            preset_id="preset_three_quarter_reveal",
            name="Three-Quarter Reveal",
            description="Left three-quarter studio reveal highlighting front rim and temple junction.",
            category="reveal",
            builtin=True,
            motion_profile=MotionProfile.LEFT_THREE_QUARTER_REVEAL,
            studio=StudioEnvironmentConfig(background_mode=StudioBackgroundMode.PURE_WHITE),
            output_spec=OutputSpec(resolution=ResolutionPreset.PRODUCTION_1080P, aspect_ratio=AspectRatio.PRODUCT_4_5, fps=30, duration_seconds=3.5, format=OutputFormat.MP4_H264, mode=RenderMode.PRODUCTION),
            tags=["three-quarter", "reveal"],
            created_at=ts,
            updated_at=ts,
        ),
        ProductionPreset(
            preset_id="preset_side_profile",
            name="Side Profile",
            description="Side profile camera showcase emphasizing temple line, logo, and tip curvature.",
            category="reveal",
            builtin=True,
            motion_profile=MotionProfile.SIDE_PROFILE_REVEAL,
            studio=StudioEnvironmentConfig(background_mode=StudioBackgroundMode.PURE_WHITE),
            output_spec=OutputSpec(resolution=ResolutionPreset.PRODUCTION_1080P, aspect_ratio=AspectRatio.LANDSCAPE_16_9, fps=30, duration_seconds=3.5, format=OutputFormat.MP4_H264, mode=RenderMode.PRODUCTION),
            tags=["side", "temple"],
            created_at=ts,
            updated_at=ts,
        ),
        ProductionPreset(
            preset_id="preset_macro_detailing",
            name="Macro Detailing",
            description="Controlled macro pan & push across frame bevels, hardware, and material grain.",
            category="detail",
            builtin=True,
            motion_profile=MotionProfile.CINEMATIC_MACRO_MOVEMENT,
            studio=StudioEnvironmentConfig(background_mode=StudioBackgroundMode.PURE_WHITE, camera_focal_length_mm=105.0),
            output_spec=OutputSpec(resolution=ResolutionPreset.PRODUCTION_1080P, aspect_ratio=AspectRatio.LANDSCAPE_16_9, fps=30, duration_seconds=4.0, format=OutputFormat.MP4_H264, mode=RenderMode.PRODUCTION),
            tags=["macro", "detail"],
            created_at=ts,
            updated_at=ts,
        ),
        ProductionPreset(
            preset_id="preset_lens_presentation",
            name="Lens Presentation",
            description="Focused optical lens close-up showcasing tint, gradient, and specular reflections.",
            category="detail",
            builtin=True,
            motion_profile=MotionProfile.LENS_CLOSEUP,
            studio=StudioEnvironmentConfig(background_mode=StudioBackgroundMode.PURE_WHITE, camera_focal_length_mm=100.0),
            output_spec=OutputSpec(resolution=ResolutionPreset.PRODUCTION_1080P, aspect_ratio=AspectRatio.SQUARE_1_1, fps=30, duration_seconds=3.5, format=OutputFormat.MP4_H264, mode=RenderMode.PRODUCTION),
            tags=["lens", "optical", "closeup"],
            created_at=ts,
            updated_at=ts,
        ),
        ProductionPreset(
            preset_id="preset_temple_presentation",
            name="Temple Presentation",
            description="Component-focused temple close-up highlighting material texture and protected logo.",
            category="detail",
            builtin=True,
            motion_profile=MotionProfile.TEMPLE_CLOSEUP,
            studio=StudioEnvironmentConfig(background_mode=StudioBackgroundMode.PURE_WHITE, camera_focal_length_mm=100.0),
            output_spec=OutputSpec(resolution=ResolutionPreset.PRODUCTION_1080P, aspect_ratio=AspectRatio.LANDSCAPE_16_9, fps=30, duration_seconds=3.5, format=OutputFormat.MP4_H264, mode=RenderMode.PRODUCTION),
            tags=["temple", "closeup"],
            created_at=ts,
            updated_at=ts,
        ),
        ProductionPreset(
            preset_id="preset_folding_demo",
            name="Folding Demonstration",
            description="Ordered mechanical folding sequence (requires verified per-product folding kinematics).",
            category="mechanical",
            builtin=True,
            motion_profile=MotionProfile.FOLDING_DEMONSTRATION,
            studio=StudioEnvironmentConfig(background_mode=StudioBackgroundMode.PURE_WHITE),
            output_spec=OutputSpec(resolution=ResolutionPreset.PRODUCTION_1080P, aspect_ratio=AspectRatio.SQUARE_1_1, fps=30, duration_seconds=4.0, format=OutputFormat.MP4_H264, mode=RenderMode.PRODUCTION),
            tags=["folding", "mechanical", "foldables"],
            created_at=ts,
            updated_at=ts,
        ),
        ProductionPreset(
            preset_id="preset_unfolding_demo",
            name="Unfolding Demonstration",
            description="Ordered mechanical unfolding sequence from folded state to full wearable geometry.",
            category="mechanical",
            builtin=True,
            motion_profile=MotionProfile.UNFOLDING_DEMONSTRATION,
            studio=StudioEnvironmentConfig(background_mode=StudioBackgroundMode.PURE_WHITE),
            output_spec=OutputSpec(resolution=ResolutionPreset.PRODUCTION_1080P, aspect_ratio=AspectRatio.SQUARE_1_1, fps=30, duration_seconds=4.0, format=OutputFormat.MP4_H264, mode=RenderMode.PRODUCTION),
            tags=["unfolding", "mechanical", "foldables"],
            created_at=ts,
            updated_at=ts,
        ),
        ProductionPreset(
            preset_id="preset_verified_turntable",
            name="Verified Turntable",
            description="Full 360-degree studio turntable (strictly requires verified 3D model or complete 360° multi-angle turntable).",
            category="rotation",
            builtin=True,
            motion_profile=MotionProfile.FULL_360_ROTATION,
            studio=StudioEnvironmentConfig(background_mode=StudioBackgroundMode.PURE_WHITE),
            output_spec=OutputSpec(resolution=ResolutionPreset.PRODUCTION_1080P, aspect_ratio=AspectRatio.SQUARE_1_1, fps=30, duration_seconds=6.0, format=OutputFormat.MP4_H264, mode=RenderMode.PRODUCTION),
            tags=["turntable", "360", "level_c"],
            created_at=ts,
            updated_at=ts,
        ),
        ProductionPreset(
            preset_id="preset_cinematic_rotation",
            name="Cinematic Product Rotation",
            description="Controlled multi-view horizontal camera arc across verified viewing angles.",
            category="rotation",
            builtin=True,
            motion_profile=MotionProfile.CONTROLLED_HORIZONTAL_ROTATION,
            studio=StudioEnvironmentConfig(background_mode=StudioBackgroundMode.PURE_WHITE, lighting_mode=LightingMode.DIRECTIONAL),
            output_spec=OutputSpec(resolution=ResolutionPreset.PRODUCTION_1080P, aspect_ratio=AspectRatio.LANDSCAPE_16_9, fps=30, duration_seconds=5.0, format=OutputFormat.MP4_H264, mode=RenderMode.PRODUCTION),
            tags=["rotation", "multiview", "level_b"],
            created_at=ts,
            updated_at=ts,
        ),
    ]


def evaluate_preset_against_readiness(preset: ProductionPreset, readiness: ReadinessReport) -> EvaluatedPreset:
    """Evaluate whether a portable preset is supported for the active product variant."""
    elig = next((m for m in readiness.motion_eligibility if m.profile == preset.motion_profile), None)
    if elig is None:
        return EvaluatedPreset(
            preset=preset,
            supported=False,
            reason=f"Motion profile '{preset.motion_profile.value}' is unavailable for this variant.",
            missing_requirements=[f"motion:{preset.motion_profile.value}"],
        )
    missing = list(elig.missing_requirements)
    reasons: list[str] = []
    supported = elig.supported

    if not supported:
        reasons.append(elig.reason)

    # Check output compatibility (transparent background requires alpha format, native 4K requires native resolution)
    if preset.studio.background_mode == StudioBackgroundMode.TRANSPARENT and preset.output_spec.format == OutputFormat.MP4_H264:
        supported = False
        reasons.append("Transparent preset requires WebM Alpha, PNG Sequence, or Still PNG format.")
        missing.append("alpha_capable_format")

    if preset.output_spec.resolution == ResolutionPreset.PRODUCTION_4K and not readiness.supports_4k_native:
        supported = False
        reasons.append("Preset targets native 4K UHD, which exceeds this variant's usable native source resolution.")
        missing.append("native_4k_source")

    return EvaluatedPreset(
        preset=preset,
        supported=supported,
        reason="; ".join(reasons) if reasons else elig.reason,
        missing_requirements=missing,
    )
