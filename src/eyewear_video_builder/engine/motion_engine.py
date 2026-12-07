"""Product Video Motion Engine — all 15 source-driven & verified-3D profiles (Sections 04, 05, 10)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from eyewear_video_builder.catalog.readiness import assert_motion_supported, parse_kinematics
from eyewear_video_builder.engine.foldables_kinematics import (
    FoldablesMechanicalEngine,
    MechanicalFrameTelemetry,
)
from eyewear_video_builder.engine.multiview import align_multiview_rgba
from eyewear_video_builder.engine.renderer_3d import (
    Eyewear3DRenderer,
    Eyewear3DScene,
    Pose3D,
    SoftwareMesh3DRenderer,
)
from eyewear_video_builder.engine.studio import composite_in_studio
from eyewear_video_builder.errors import BuilderError, BuilderErrorCode
from eyewear_video_builder.models.catalog import Product, SourceAsset, ViewAngle
from eyewear_video_builder.models.components import EyewearComponent
from eyewear_video_builder.models.customization import (
    FrameColorConfig,
    LensColorConfig,
    StudioEnvironmentConfig,
    TempleColorConfig,
)
from eyewear_video_builder.models.motion import (
    MechanicalMotionMode,
    MotionProfile,
    ReadinessReport,
    ReconstructionLevel,
)


def _smoothstep(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def _ease_in_out_sine(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 0.5 - 0.5 * math.cos(math.pi * t)


@dataclass
class PreparedViewAsset:
    asset: SourceAsset
    original_rgba: np.ndarray
    customized_rgba: np.ndarray
    masks: dict[EyewearComponent, np.ndarray]


@dataclass
class MotionFrameResult:
    frame_index: int
    frame_rgba: np.ndarray
    primary_asset_id: str
    view_angle: str
    verifiable_against_source: bool
    mechanical_telemetry: MechanicalFrameTelemetry | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def required_view_angles_for_profile(profile: MotionProfile) -> set[ViewAngle] | None:
    """Return subset of ViewAngles needed by a profile so single-view renders stay bounded in memory.

    Returns None when multi-view/all views are required.
    """
    if profile == MotionProfile.STRAIGHT_FRONT_REVEAL:
        return {ViewAngle.FRONT}
    if profile == MotionProfile.LEFT_THREE_QUARTER_REVEAL:
        return {ViewAngle.LEFT_THREE_QUARTER}
    if profile == MotionProfile.RIGHT_THREE_QUARTER_REVEAL:
        return {ViewAngle.RIGHT_THREE_QUARTER}
    if profile == MotionProfile.SIDE_PROFILE_REVEAL:
        return {ViewAngle.LEFT_SIDE, ViewAngle.RIGHT_SIDE}
    if profile == MotionProfile.FOLDED_PRODUCT_REVEAL:
        return {ViewAngle.FOLDED}
    if profile in (MotionProfile.CONTROLLED_HORIZONTAL_ROTATION, MotionProfile.FULL_360_ROTATION):
        return None
    if profile in (MotionProfile.FOLDING_DEMONSTRATION, MotionProfile.UNFOLDING_DEMONSTRATION):
        return {ViewAngle.FRONT, ViewAngle.FOLDED, ViewAngle.SEMI_FOLDED}
    return None


def max_zoom_for_profile(profile: MotionProfile) -> float:
    """Return peak camera zoom factor for native-resolution validation."""
    zoom_map = {
        MotionProfile.STRAIGHT_FRONT_REVEAL: 1.04,
        MotionProfile.LEFT_THREE_QUARTER_REVEAL: 1.05,
        MotionProfile.RIGHT_THREE_QUARTER_REVEAL: 1.05,
        MotionProfile.SIDE_PROFILE_REVEAL: 1.06,
        MotionProfile.FOLDED_PRODUCT_REVEAL: 1.06,
        MotionProfile.LENS_CLOSEUP: 1.53,
        MotionProfile.TEMPLE_CLOSEUP: 1.50,
        MotionProfile.HINGE_CLOSEUP: 1.60,
        MotionProfile.CINEMATIC_MACRO_MOVEMENT: 1.44,
        MotionProfile.FLOATING_PRODUCT_PRESENTATION: 1.0,
        MotionProfile.STATIC_CAMERA_MOVEMENT: 1.05,
    }
    return zoom_map.get(profile, 1.0)


def _pick_view(
    prepared: dict[str, PreparedViewAsset],
    preferred_angles: tuple[ViewAngle, ...],
) -> PreparedViewAsset:
    for angle in preferred_angles:
        for item in prepared.values():
            if item.asset.view_angle == angle:
                return item
    raise BuilderError(
        BuilderErrorCode.INSUFFICIENT_SOURCE_ANGLES,
        f"None of the required views {[v.value for v in preferred_angles]} are available.",
        http_status=422,
    )


def _component_focus_pan(
    masks: dict[EyewearComponent, np.ndarray],
    components: tuple[EyewearComponent, ...],
    img_w: int,
    img_h: int,
) -> tuple[float, float]:
    """Compute normalized pan offset to center a close-up camera onto the actual component mask."""
    combined = np.zeros((img_h, img_w), dtype=np.uint8)
    for comp in components:
        if comp in masks:
            combined = cv2.bitwise_or(combined, masks[comp])
    ys, xs = np.where(combined > 127)
    if ys.size == 0:
        return (0.0, 0.0)
    cx = float(xs.mean()) / max(1, img_w)
    cy = float(ys.mean()) / max(1, img_h)
    return (float(np.clip((0.5 - cx) * 0.55, -0.28, 0.28)), float(np.clip((0.5 - cy) * 0.55, -0.25, 0.25)))


def _ordered_multiview_sequence(prepared: dict[str, PreparedViewAsset]) -> list[PreparedViewAsset]:
    """Order verified multi-angle photographs along a consistent horizontal camera arc."""
    turntable = sorted(
        [p for p in prepared.values() if p.asset.view_angle == ViewAngle.TURNTABLE_FRAME and p.asset.turntable_angle_deg is not None],
        key=lambda p: p.asset.turntable_angle_deg or 0.0,
    )
    if len(turntable) >= 6:
        return turntable

    arc_order = (
        ViewAngle.LEFT_SIDE,
        ViewAngle.LEFT_THREE_QUARTER,
        ViewAngle.FRONT,
        ViewAngle.RIGHT_THREE_QUARTER,
        ViewAngle.RIGHT_SIDE,
    )
    seq: list[PreparedViewAsset] = []
    for angle in arc_order:
        for item in prepared.values():
            if item.asset.view_angle == angle:
                seq.append(item)
                break
    return seq


def render_motion_frame(
    *,
    profile: MotionProfile,
    frame_index: int,
    total_frames: int,
    canvas_w: int,
    canvas_h: int,
    product: Product,
    readiness: ReadinessReport,
    prepared_assets: dict[str, PreparedViewAsset],
    studio: StudioEnvironmentConfig,
    verified_3d_scene: Eyewear3DScene | None = None,
    renderer_3d: Eyewear3DRenderer | None = None,
    temple_colors: TempleColorConfig | None = None,
    lens_colors: LensColorConfig | None = None,
    frame_colors: FrameColorConfig | None = None,
) -> MotionFrameResult:
    """Dynamically synthesize frame `frame_index` for `profile` from verified source assets or verified 3D."""
    assert_motion_supported(readiness, profile)
    t = frame_index / float(max(1, total_frames - 1)) if total_frames > 1 else 0.0
    eased = _ease_in_out_sine(t)
    frame_hex = (
        frame_colors.front_frame.hex_code
        if (frame_colors is not None and frame_colors.front_frame.enabled and frame_colors.front_frame.hex_code)
        else None
    )
    use_3d = (
        readiness.supported_level == ReconstructionLevel.LEVEL_C_VERIFIED_3D
        and verified_3d_scene is not None
    )
    active_3d_renderer = renderer_3d or SoftwareMesh3DRenderer()
    verified_3d_asset_id = str(readiness.evidence.get("verified_3d_asset_id") or "verified_3d")

    if profile == MotionProfile.STRAIGHT_FRONT_REVEAL:
        view = _pick_view(prepared_assets, (ViewAngle.FRONT,))
        zoom = 0.90 + 0.14 * eased
        pan_y = (1.0 - eased) * 0.045
        opacity = min(1.0, 0.35 + 0.65 * _smoothstep(t * 2.2))
        frame = composite_in_studio(
            view.customized_rgba,
            canvas_w,
            canvas_h,
            studio,
            zoom=zoom,
            pan_norm_y=pan_y,
            product_opacity=opacity,
        )
        return MotionFrameResult(frame_index, frame, view.asset.asset_id, view.asset.view_angle.value, True)

    if profile == MotionProfile.LEFT_THREE_QUARTER_REVEAL:
        view = _pick_view(prepared_assets, (ViewAngle.LEFT_THREE_QUARTER,))
        zoom = 0.92 + 0.13 * eased
        pan_x = -0.05 * (1.0 - eased)
        frame = composite_in_studio(view.customized_rgba, canvas_w, canvas_h, studio, zoom=zoom, pan_norm_x=pan_x)
        return MotionFrameResult(frame_index, frame, view.asset.asset_id, view.asset.view_angle.value, True)

    if profile == MotionProfile.RIGHT_THREE_QUARTER_REVEAL:
        view = _pick_view(prepared_assets, (ViewAngle.RIGHT_THREE_QUARTER,))
        zoom = 0.92 + 0.13 * eased
        pan_x = 0.05 * (1.0 - eased)
        frame = composite_in_studio(view.customized_rgba, canvas_w, canvas_h, studio, zoom=zoom, pan_norm_x=pan_x)
        return MotionFrameResult(frame_index, frame, view.asset.asset_id, view.asset.view_angle.value, True)

    if profile == MotionProfile.SIDE_PROFILE_REVEAL:
        view = _pick_view(prepared_assets, (ViewAngle.LEFT_SIDE, ViewAngle.RIGHT_SIDE))
        zoom = 0.94 + 0.12 * eased
        pan_x = (0.04 if view.asset.view_angle == ViewAngle.LEFT_SIDE else -0.04) * (1.0 - eased)
        frame = composite_in_studio(view.customized_rgba, canvas_w, canvas_h, studio, zoom=zoom, pan_norm_x=pan_x)
        return MotionFrameResult(frame_index, frame, view.asset.asset_id, view.asset.view_angle.value, True)

    if profile == MotionProfile.FOLDED_PRODUCT_REVEAL:
        view = _pick_view(prepared_assets, (ViewAngle.FOLDED,))
        zoom = 0.92 + 0.14 * eased
        pan_y = 0.04 * (1.0 - eased)
        frame = composite_in_studio(view.customized_rgba, canvas_w, canvas_h, studio, zoom=zoom, pan_norm_y=pan_y)
        return MotionFrameResult(frame_index, frame, view.asset.asset_id, view.asset.view_angle.value, True)

    if profile in (MotionProfile.CONTROLLED_HORIZONTAL_ROTATION, MotionProfile.FULL_360_ROTATION):
        # Level C genuine 3D orbital camera rotation when evidence-verified 3D scene is present
        if use_3d and verified_3d_scene is not None:
            yaw = (t * 360.0) if profile == MotionProfile.FULL_360_ROTATION else (-55.0 + 110.0 * eased)
            res3d = active_3d_renderer.render_scene(
                verified_3d_scene,
                width=canvas_w,
                height=canvas_h,
                pose=Pose3D(yaw_deg=yaw, pitch_deg=6.0),
                studio=studio,
                temple_colors=temple_colors,
                lens_colors=lens_colors,
                frame_hex=frame_hex,
            )
            frame = composite_in_studio(res3d.frame_rgba, canvas_w, canvas_h, studio, zoom=1.0)
            return MotionFrameResult(
                frame_index,
                frame,
                verified_3d_asset_id,
                f"3d_yaw_{round(yaw, 1)}",
                verifiable_against_source=True,
                metadata={
                    "reconstruction_level": ReconstructionLevel.LEVEL_C_VERIFIED_3D.value,
                    "renderer_backend": res3d.renderer_backend,
                    "yaw_deg": round(yaw, 2),
                },
            )

        seq = _ordered_multiview_sequence(prepared_assets)
        if len(seq) < 2:
            raise BuilderError(
                BuilderErrorCode.INSUFFICIENT_SOURCE_ANGLES,
                "Horizontal rotation requires at least 2 verified multi-view photographs.",
                http_status=422,
            )
        if profile == MotionProfile.FULL_360_ROTATION:
            pos = t * len(seq)
            idx0 = int(math.floor(pos)) % len(seq)
            idx1 = (idx0 + 1) % len(seq)
            frac = _smoothstep(pos - math.floor(pos))
        else:
            pos = eased * (len(seq) - 1)
            idx0 = min(len(seq) - 1, int(math.floor(pos)))
            idx1 = min(len(seq) - 1, idx0 + 1)
            frac = _smoothstep(pos - idx0)

        v0, v1 = seq[idx0], seq[idx1]
        # Register multi-view frames to consistent scale & vertical alignment before studio compositing
        v0_aligned = align_multiview_rgba(v0.customized_rgba, canvas_size=(canvas_w, canvas_h))
        f0 = composite_in_studio(v0_aligned, canvas_w, canvas_h, studio, zoom=1.0)
        if idx0 == idx1 or frac < 0.02:
            return MotionFrameResult(frame_index, f0, v0.asset.asset_id, v0.asset.view_angle.value, True)
        v1_aligned = align_multiview_rgba(v1.customized_rgba, canvas_size=(canvas_w, canvas_h))
        f1 = composite_in_studio(v1_aligned, canvas_w, canvas_h, studio, zoom=1.0)
        blended = np.clip(
            f0.astype(np.float32) * (1.0 - frac) + f1.astype(np.float32) * frac + 0.5,
            0,
            255,
        ).astype(np.uint8)
        exact_view = frac < 0.12 or frac > 0.88
        chosen = v0 if frac <= 0.5 else v1
        return MotionFrameResult(
            frame_index,
            blended,
            chosen.asset.asset_id,
            chosen.asset.view_angle.value,
            verifiable_against_source=exact_view,
            metadata={"blend_between": [v0.asset.asset_id, v1.asset.asset_id], "blend_weight": round(frac, 3)},
        )

    if profile == MotionProfile.LENS_CLOSEUP:
        view = _pick_view(
            prepared_assets,
            (ViewAngle.DETAIL_LENS, ViewAngle.FRONT, ViewAngle.LEFT_THREE_QUARTER, ViewAngle.RIGHT_THREE_QUARTER),
        )
        ih, iw = view.customized_rgba.shape[:2]
        tx, ty = _component_focus_pan(view.masks, (EyewearComponent.LEFT_LENS, EyewearComponent.RIGHT_LENS), iw, ih)
        zoom = 1.05 + 0.48 * eased
        frame = composite_in_studio(
            view.customized_rgba,
            canvas_w,
            canvas_h,
            studio,
            zoom=zoom,
            pan_norm_x=tx * eased,
            pan_norm_y=ty * eased,
        )
        return MotionFrameResult(frame_index, frame, view.asset.asset_id, view.asset.view_angle.value, True)

    if profile == MotionProfile.TEMPLE_CLOSEUP:
        view = _pick_view(
            prepared_assets,
            (ViewAngle.DETAIL_TEMPLE, ViewAngle.LEFT_SIDE, ViewAngle.RIGHT_SIDE, ViewAngle.LEFT_THREE_QUARTER, ViewAngle.RIGHT_THREE_QUARTER),
        )
        ih, iw = view.customized_rgba.shape[:2]
        tx, ty = _component_focus_pan(view.masks, (EyewearComponent.LEFT_TEMPLE, EyewearComponent.RIGHT_TEMPLE), iw, ih)
        zoom = 1.05 + 0.45 * eased
        frame = composite_in_studio(
            view.customized_rgba,
            canvas_w,
            canvas_h,
            studio,
            zoom=zoom,
            pan_norm_x=tx * eased,
            pan_norm_y=ty * eased,
        )
        return MotionFrameResult(frame_index, frame, view.asset.asset_id, view.asset.view_angle.value, True)

    if profile == MotionProfile.HINGE_CLOSEUP:
        view = _pick_view(
            prepared_assets,
            (ViewAngle.DETAIL_HINGE, ViewAngle.LEFT_THREE_QUARTER, ViewAngle.RIGHT_THREE_QUARTER, ViewAngle.LEFT_SIDE, ViewAngle.RIGHT_SIDE, ViewAngle.FRONT),
        )
        ih, iw = view.customized_rgba.shape[:2]
        tx, ty = _component_focus_pan(view.masks, (EyewearComponent.HINGES, EyewearComponent.FOLDING_JOINTS), iw, ih)
        zoom = 1.08 + 0.52 * eased
        frame = composite_in_studio(
            view.customized_rgba,
            canvas_w,
            canvas_h,
            studio,
            zoom=zoom,
            pan_norm_x=tx * eased,
            pan_norm_y=ty * eased,
        )
        return MotionFrameResult(frame_index, frame, view.asset.asset_id, view.asset.view_angle.value, True)

    if profile in (MotionProfile.FOLDING_DEMONSTRATION, MotionProfile.UNFOLDING_DEMONSTRATION):
        spec = parse_kinematics(product)
        if spec is None:
            raise BuilderError(
                BuilderErrorCode.UNSUPPORTED_FOLDING_GEOMETRY,
                "Product does not have a verified Foldables kinematics specification.",
                http_status=422,
            )
        mech = FoldablesMechanicalEngine(spec)
        reverse_unfold = profile == MotionProfile.UNFOLDING_DEMONSTRATION

        # Mode 1: Genuine Verified 3D Rigid-Body Mechanical Folding (Level C)
        if use_3d and verified_3d_scene is not None and readiness.mechanical_motion_mode == MechanicalMotionMode.VERIFIED_3D_RIGID_BODY:
            synth_rgba, telemetry = mech.synthesize_3d_fold_frame(
                scene=verified_3d_scene,
                renderer=active_3d_renderer,
                width=canvas_w,
                height=canvas_h,
                progress=t,
                studio=studio,
                temple_colors=temple_colors,
                lens_colors=lens_colors,
                frame_hex=frame_hex,
                reverse_unfold=reverse_unfold,
            )
            frame = composite_in_studio(synth_rgba, canvas_w, canvas_h, studio, zoom=1.0)
            return MotionFrameResult(
                frame_index,
                frame,
                verified_3d_asset_id,
                "verified_3d_mechanical_fold",
                verifiable_against_source=True,
                mechanical_telemetry=telemetry,
                metadata={
                    "mechanical_motion_mode": MechanicalMotionMode.VERIFIED_3D_RIGID_BODY.value,
                    "renderer_backend": active_3d_renderer.backend_name,
                },
            )

        # Mode 2: Source-Driven Photographic Folding Approximation (Explicitly disclosed)
        unfolded_view = prepared_assets.get(spec.unfolded_asset_id or "")
        folded_view = prepared_assets.get(spec.folded_asset_id or "")
        if unfolded_view is None or folded_view is None:
            raise BuilderError(
                BuilderErrorCode.UNSUPPORTED_FOLDING_GEOMETRY,
                "Required unfolded and folded source assets could not be loaded for this variant.",
                http_status=422,
            )
        synth_rgba, telemetry = mech.synthesize_fold_frame(
            unfolded_view.customized_rgba,
            unfolded_view.masks,
            folded_view.customized_rgba,
            progress=t,
            reverse_unfold=reverse_unfold,
        )
        frame = composite_in_studio(synth_rgba, canvas_w, canvas_h, studio, zoom=1.0)
        # Only terminal frames correspond directly to verified unfolded/folded photographs;
        # intermediate approximation frames remain transparently flagged for human review.
        verifiable = telemetry.progress <= 0.05 or telemetry.progress >= 0.95
        ref_id = unfolded_view.asset.asset_id if telemetry.progress < 0.5 else folded_view.asset.asset_id
        ref_angle = unfolded_view.asset.view_angle.value if telemetry.progress < 0.5 else folded_view.asset.view_angle.value
        return MotionFrameResult(
            frame_index,
            frame,
            ref_id,
            ref_angle,
            verifiable_against_source=verifiable,
            mechanical_telemetry=telemetry,
            metadata={"mechanical_motion_mode": MechanicalMotionMode.PHOTOGRAPHIC_APPROXIMATION.value},
        )

    if profile == MotionProfile.CINEMATIC_MACRO_MOVEMENT:
        view = _pick_view(
            prepared_assets,
            (ViewAngle.FRONT, ViewAngle.LEFT_THREE_QUARTER, ViewAngle.RIGHT_THREE_QUARTER, ViewAngle.LEFT_SIDE, ViewAngle.RIGHT_SIDE),
        )
        zoom = 1.28 + 0.16 * math.sin(math.pi * t)
        pan_x = -0.11 + 0.22 * eased
        pan_y = 0.02 * math.sin(2.0 * math.pi * t)
        frame = composite_in_studio(
            view.customized_rgba,
            canvas_w,
            canvas_h,
            studio,
            zoom=zoom,
            pan_norm_x=pan_x,
            pan_norm_y=pan_y,
        )
        return MotionFrameResult(frame_index, frame, view.asset.asset_id, view.asset.view_angle.value, True)

    if profile == MotionProfile.FLOATING_PRODUCT_PRESENTATION:
        view = _pick_view(
            prepared_assets,
            (ViewAngle.FRONT, ViewAngle.LEFT_THREE_QUARTER, ViewAngle.RIGHT_THREE_QUARTER, ViewAngle.LEFT_SIDE),
        )
        elevation = 0.35 + 0.28 * math.sin(2.0 * math.pi * t)
        tilt = 1.6 * math.sin(2.0 * math.pi * t)
        frame = composite_in_studio(
            view.customized_rgba,
            canvas_w,
            canvas_h,
            studio,
            zoom=0.98,
            rotation_deg=tilt,
            floating_elevation=elevation,
            is_floating=True,
        )
        return MotionFrameResult(frame_index, frame, view.asset.asset_id, view.asset.view_angle.value, True)

    # Default: STATIC_CAMERA_MOVEMENT
    view = _pick_view(
        prepared_assets,
        (ViewAngle.FRONT, ViewAngle.LEFT_THREE_QUARTER, ViewAngle.RIGHT_THREE_QUARTER, ViewAngle.LEFT_SIDE, ViewAngle.FOLDED),
    )
    zoom = 0.96 + 0.09 * eased
    frame = composite_in_studio(view.customized_rgba, canvas_w, canvas_h, studio, zoom=zoom)
    return MotionFrameResult(frame_index, frame, view.asset.asset_id, view.asset.view_angle.value, True)
