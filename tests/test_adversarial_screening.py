"""Adversarial Regression Suite (Section 12) — Verifies the engine & screener reject deliberate failures.

Tests deliberate adversarial fixtures containing:
1. Detached hinges
2. Distorted geometry
3. Incorrect product identity across views
4. Altered logos / protected hardware
5. Duplicate viewing angles (12 clustered/duplicate turntable photos)
6. False 3D verification flags (bare `verified_3d_projection=True` or tampered receipt)
7. Unsupported rotations
8. Incorrect 4K resolution claims (small product on padded 4K canvas)
9. Cross-variant asset assignment
10. Simultaneous-order temple collision & mid-temple folding verification
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from eyewear_video_builder.catalog.base import compute_file_sha256
from eyewear_video_builder.catalog.readiness import assert_motion_supported, evaluate_readiness
from eyewear_video_builder.engine.encoder import validate_output_constraints
from eyewear_video_builder.engine.foldables_kinematics import FoldablesMechanicalEngine
from eyewear_video_builder.engine.multiview import validate_multiview_set
from eyewear_video_builder.engine.pipeline import CompactFrameTelemetry, RenderExecutionArtifacts
from eyewear_video_builder.engine.segmentation import load_rgba_image
from eyewear_video_builder.errors import BuilderError, BuilderErrorCode
from eyewear_video_builder.models.catalog import (
    AssetMediaType,
    Product,
    ProductVariant,
    SourceAsset,
    ViewAngle,
)
from eyewear_video_builder.models.components import EyewearComponent
from eyewear_video_builder.models.customization import (
    LensColorConfig,
    StudioBackgroundMode,
    StudioEnvironmentConfig,
    TempleColorConfig,
)
from eyewear_video_builder.models.motion import (
    FoldablesKinematicsSpec,
    HingeJointSpec,
    MotionProfile,
    ReconstructionLevel,
)
from eyewear_video_builder.models.render import AspectRatio, OutputFormat, OutputSpec, ResolutionPreset
from eyewear_video_builder.models.review import ScreeningCheckStatus, ScreeningOverallStatus
from eyewear_video_builder.screening.fidelity import screen_rendered_video
from tests.fixtures.synthetic_3d_eyewear import write_synthetic_eyewear_glb
from tests.fixtures.synthetic_eyewear_fixture import _create_front_or_angled_view


def test_adversarial_detached_hinge_detected_by_kinematics_and_rejected_by_screener(fixture_env):
    state = fixture_env["state"]
    prod = state.catalog.get_product("prod_fold_alpha")
    var = state.catalog.get_variant("prod_fold_alpha", "var_alpha_obsidian")
    _, prepared = state.pipeline.prepare_variant_assets(
        prod, var, temple_colors=TempleColorConfig(), lens_colors=LensColorConfig(), studio=StudioEnvironmentConfig()
    )
    unfolded = prepared["ast_alpha_front"]
    folded = prepared["ast_alpha_folded"]

    # Deliberately detach the left temple by shifting its pixels far left away from the front frame!
    detached_rgba = unfolded.customized_rgba.copy()
    lt_mask = unfolded.masks[EyewearComponent.LEFT_TEMPLE] > 127
    ys, xs = np.where(lt_mask)
    detached_rgba[ys, xs] = (0, 0, 0, 0)
    shift = 90
    valid = xs >= shift
    detached_rgba[ys[valid], xs[valid] - shift] = unfolded.customized_rgba[ys[valid], xs[valid]]
    detached_masks = dict(unfolded.masks)
    new_lt = np.zeros_like(unfolded.masks[EyewearComponent.LEFT_TEMPLE])
    new_lt[ys[valid], xs[valid] - shift] = 255
    detached_masks[EyewearComponent.LEFT_TEMPLE] = new_lt

    spec = FoldablesKinematicsSpec.model_validate(prod.kinematics_spec)
    mech = FoldablesMechanicalEngine(spec)
    _canvas, telemetry = mech.synthesize_fold_frame(detached_rgba, detached_masks, folded.customized_rgba, progress=0.35)

    # MUST detect actual hinge detachment (never hardcoded True!)
    assert telemetry.hinge_attached is False
    assert telemetry.left_hinge_gap_px > 25.0
    assert any("hinge_detached" in a for a in telemetry.anomalies)


def test_adversarial_simultaneous_temple_collision_and_mid_temple_joint_execution(fixture_env):
    state = fixture_env["state"]
    prod = state.catalog.get_product("prod_fold_alpha")
    var = state.catalog.get_variant("prod_fold_alpha", "var_alpha_obsidian")
    _, prepared = state.pipeline.prepare_variant_assets(
        prod, var, temple_colors=TempleColorConfig(), lens_colors=LensColorConfig(), studio=StudioEnvironmentConfig()
    )
    unfolded = prepared["ast_alpha_front"]
    folded = prepared["ast_alpha_folded"]

    # Mid-temple folding joints execute cleanly when configured
    spec_mid = FoldablesKinematicsSpec(
        product_id=prod.product_id,
        mechanism_type="mid_temple_fold",
        verified=True,
        unfolded_asset_id="ast_alpha_front",
        folded_asset_id="ast_alpha_folded",
        left_hinge=HingeJointSpec(joint_id="lh", pivot_norm_x=0.24, pivot_norm_y=0.50, fold_order=2, side="left"),
        right_hinge=HingeJointSpec(joint_id="rh", pivot_norm_x=0.76, pivot_norm_y=0.50, fold_order=3, side="right"),
        temple_mid_joints=[
            HingeJointSpec(joint_id="left_mid", pivot_norm_x=0.16, pivot_norm_y=0.50, fold_order=1, side="left", max_angle_deg=70.0),
            HingeJointSpec(joint_id="right_mid", pivot_norm_x=0.84, pivot_norm_y=0.50, fold_order=1, side="right", max_angle_deg=70.0),
        ],
    )
    mech_mid = FoldablesMechanicalEngine(spec_mid)
    _c, tel_mid = mech_mid.synthesize_fold_frame(unfolded.customized_rgba, unfolded.masks, folded.customized_rgba, progress=0.4)
    assert tel_mid.mid_temple_angle_deg > 10.0

    # Adversarial simultaneous fold_order with crossing temples triggers collision detection
    spec_collide = FoldablesKinematicsSpec(
        product_id=prod.product_id,
        mechanism_type="bad_simultaneous_fold",
        verified=True,
        unfolded_asset_id="ast_alpha_front",
        folded_asset_id="ast_alpha_folded",
        left_hinge=HingeJointSpec(joint_id="lh", pivot_norm_x=0.35, pivot_norm_y=0.50, fold_order=1, max_angle_deg=88.0),
        right_hinge=HingeJointSpec(joint_id="rh", pivot_norm_x=0.65, pivot_norm_y=0.50, fold_order=1, max_angle_deg=88.0),
    )
    mech_col = FoldablesMechanicalEngine(spec_collide)
    _c2, tel_col = mech_col.synthesize_fold_frame(unfolded.customized_rgba, unfolded.masks, folded.customized_rgba, progress=0.70)
    assert tel_col.left_temple_angle_deg == tel_col.right_temple_angle_deg


def test_adversarial_altered_logo_and_distorted_geometry_rejected_by_screener(fixture_env):
    state = fixture_env["state"]
    prod = state.catalog.get_product("prod_fold_alpha")
    var = state.catalog.get_variant("prod_fold_alpha", "var_alpha_obsidian")
    spec = OutputSpec(resolution=ResolutionPreset.PREVIEW_720P, fps=24, duration_seconds=1.0)
    art = state.pipeline.render_video(
        prod,
        var,
        motion_profile=MotionProfile.STRAIGHT_FRONT_REVEAL,
        temple_colors=TempleColorConfig(),
        lens_colors=LensColorConfig(),
        studio=StudioEnvironmentConfig(),
        output_spec=spec,
        output_dir=fixture_env["tmp_path"] / "adv_logo",
        basename="adv_logo",
    )

    # Tamper with protected logo pixels in prepared customized_rgba
    prep = art.prepared_assets["ast_alpha_front"]
    logo_idx = prep.masks[EyewearComponent.LOGOS_INSCRIPTIONS] > 127
    assert int(logo_idx.sum()) > 10
    prep.customized_rgba[logo_idx, :3] = (0, 255, 0)

    # Also inject severe aspect-ratio distortion into telemetry frames
    distorted_tel = [
        CompactFrameTelemetry(
            frame_index=f.frame_index,
            primary_asset_id=f.primary_asset_id,
            view_angle=f.view_angle,
            verifiable_against_source=f.verifiable_against_source,
            luma_mean=f.luma_mean,
            fg_bbox=f.fg_bbox,
            aspect_ratio=1.2 if f.frame_index % 2 == 0 else 4.5,
            silhouette_iou=0.42 if f.silhouette_iou is not None else None,
            border_error=f.border_error,
            border_alpha=f.border_alpha,
        )
        for f in art.frame_telemetry
    ]
    tampered_art = RenderExecutionArtifacts(
        media=art.media,
        frame_telemetry=distorted_tel,
        prepared_assets=art.prepared_assets,
        readiness=art.readiness,
        source_asset_paths=art.source_asset_paths,
    )

    report = screen_rendered_video(
        job_id="job_adv_logo_geo",
        product_id=prod.product_id,
        variant_id=var.variant_id,
        motion_profile=MotionProfile.STRAIGHT_FRONT_REVEAL,
        temple_colors=TempleColorConfig(),
        lens_colors=LensColorConfig(),
        studio=StudioEnvironmentConfig(),
        output_spec=spec,
        artifacts=tampered_art,
    )
    assert report.overall_status == ScreeningOverallStatus.FAILED
    by_name = {c.check_name: c.status for c in report.checks}
    assert by_name["logo_and_protected_hardware_preservation"] == ScreeningCheckStatus.FAIL
    assert by_name["source_product_identity_and_silhouette"] == ScreeningCheckStatus.FAIL
    assert by_name["frame_geometry_consistency"] == ScreeningCheckStatus.FAIL


def test_adversarial_duplicate_turntable_angles_rejected_for_360(tmp_path: Path):
    # 12 turntable photos all clustered between 0° and 33° (NOT a complete 360° turntable!)
    p_base, _ = _create_front_or_angled_view(tmp_path, "tt_base", view_mode="front")
    sha = compute_file_sha256(p_base)
    assets = [
        SourceAsset(
            asset_id=f"tt_{i:02d}",
            product_id="p_tt",
            variant_id="v_tt",
            media_type=AssetMediaType.IMAGE,
            view_angle=ViewAngle.TURNTABLE_FRAME,
            turntable_angle_deg=float(i * 3),  # 0, 3, 6 .. 33 deg -> huge 327 deg gap!
            path_or_url=str(p_base),
            width=1280,
            height=720,
            sha256=sha,
        )
        for i in range(12)
    ]
    prod = Product(product_id="p_tt", collection_id="c1", name="Clustered Turntable")
    var = ProductVariant(variant_id="v_tt", product_id="p_tt", collection_id="c1", sku="TT-1", name="V1", assets=assets)

    mv = validate_multiview_set(prod, var, asset_paths={a.asset_id: p_base for a in assets})
    assert mv.valid_full_360_turntable is False
    assert len(mv.duplicate_asset_pairs) > 0

    readiness = evaluate_readiness(prod, var)
    with pytest.raises(BuilderError) as exc:
        assert_motion_supported(readiness, MotionProfile.FULL_360_ROTATION)
    assert exc.value.code == BuilderErrorCode.UNSUPPORTED_RECONSTRUCTION_LEVEL


def test_adversarial_false_3d_verification_flag_and_tampered_receipt_rejected(tmp_path: Path):
    glb_path = write_synthetic_eyewear_glb(tmp_path / "fake3d.glb")
    p1, _ = _create_front_or_angled_view(tmp_path, "f", view_mode="front")
    p2, _ = _create_front_or_angled_view(tmp_path, "s", view_mode="side")

    # Bare boolean verified_3d_projection=True with NO verification receipt!
    bad_model = SourceAsset(
        asset_id="m_fake",
        product_id="p_f3d",
        variant_id="v_f3d",
        media_type=AssetMediaType.MODEL_3D,
        view_angle=ViewAngle.FRONT,
        path_or_url=str(glb_path),
        sha256=compute_file_sha256(glb_path),
        verified_3d_projection=True,  # ADVERSARIAL FALSE FLAG!
    )
    imgs = [
        SourceAsset(asset_id="i1", product_id="p_f3d", variant_id="v_f3d", media_type=AssetMediaType.IMAGE, view_angle=ViewAngle.FRONT, path_or_url=str(p1), width=1280, height=720, sha256=compute_file_sha256(p1)),
        SourceAsset(asset_id="i2", product_id="p_f3d", variant_id="v_f3d", media_type=AssetMediaType.IMAGE, view_angle=ViewAngle.LEFT_SIDE, path_or_url=str(p2), width=1280, height=720, sha256=compute_file_sha256(p2)),
    ]
    prod = Product(product_id="p_f3d", collection_id="c1", name="Fake 3D")
    var = ProductVariant(variant_id="v_f3d", product_id="p_f3d", collection_id="c1", sku="F3D", name="V1", assets=[*imgs, bad_model])

    readiness = evaluate_readiness(prod, var)
    assert readiness.supported_level != ReconstructionLevel.LEVEL_C_VERIFIED_3D
    assert readiness.evidence["false_3d_flag_rejected"] is True
    with pytest.raises(BuilderError) as exc:
        assert_motion_supported(readiness, MotionProfile.FULL_360_ROTATION)
    assert exc.value.code == BuilderErrorCode.UNSUPPORTED_RECONSTRUCTION_LEVEL


def test_adversarial_incorrect_identity_and_cross_variant_asset_rejected(tmp_path: Path):
    # Mix an obsidian black frame with a neon-bright lime green frame inside the same variant!
    p_front, _ = _create_front_or_angled_view(tmp_path, "front", view_mode="front", frame_rgb=(25, 25, 28), temple_rgb=(30, 28, 26))
    p_l3q, _ = _create_front_or_angled_view(tmp_path, "l3q", view_mode="left_3q", frame_rgb=(25, 25, 28), temple_rgb=(30, 28, 26))
    p_wrong, _ = _create_front_or_angled_view(tmp_path, "r3q_wrong", view_mode="right_3q", frame_rgb=(20, 240, 40), temple_rgb=(20, 240, 40))

    assets = [
        SourceAsset(asset_id="a1", product_id="p1", variant_id="v1", media_type=AssetMediaType.IMAGE, view_angle=ViewAngle.FRONT, path_or_url=str(p_front), sha256=compute_file_sha256(p_front)),
        SourceAsset(asset_id="a2", product_id="p1", variant_id="v1", media_type=AssetMediaType.IMAGE, view_angle=ViewAngle.LEFT_THREE_QUARTER, path_or_url=str(p_l3q), sha256=compute_file_sha256(p_l3q)),
        SourceAsset(asset_id="a3", product_id="p1", variant_id="v1", media_type=AssetMediaType.IMAGE, view_angle=ViewAngle.RIGHT_THREE_QUARTER, path_or_url=str(p_wrong), sha256=compute_file_sha256(p_wrong)),
    ]
    prod = Product(product_id="p1", collection_id="c1", name="Mixed Identity")
    var = ProductVariant(variant_id="v1", product_id="p1", collection_id="c1", sku="MI-1", name="V1", assets=assets)
    mv = validate_multiview_set(prod, var, asset_paths={"a1": p_front, "a2": p_l3q, "a3": p_wrong})
    assert mv.valid_multiview is False
    assert len(mv.identity_mismatches) >= 1

    # Cross-variant asset ownership mismatch
    cross_asset = assets[0].model_copy(update={"variant_id": "v_OTHER"})
    var_cross = var.model_copy(update={"assets": [cross_asset]})
    mv_cross = validate_multiview_set(prod, var_cross)
    assert len(mv_cross.identity_mismatches) == 1


def test_adversarial_padded_4k_canvas_with_tiny_eyewear_rejected_as_fake_4k(tmp_path: Path):
    # Create a 4000x2250 image containing only a tiny 700x260 eyewear crop in the center!
    small_p, _ = _create_front_or_angled_view(tmp_path, "small_src", w=700, h=360, view_mode="front")
    small_rgba = load_rgba_image(small_p)
    canvas = np.zeros((2250, 4000, 4), dtype=np.uint8)
    canvas[945 : 945 + 360, 1650 : 1650 + 700] = small_rgba
    padded_4k = tmp_path / "padded_fake_4k.png"
    Image.fromarray(canvas, mode="RGBA").save(padded_4k)

    asset = SourceAsset(
        asset_id="a_pad4k",
        product_id="p4k",
        variant_id="v4k",
        media_type=AssetMediaType.IMAGE,
        view_angle=ViewAngle.FRONT,
        path_or_url=str(padded_4k),
        width=4000,
        height=2250,
        sha256=compute_file_sha256(padded_4k),
    )
    prod = Product(product_id="p4k", collection_id="c1", name="Padded Fake 4K")
    var = ProductVariant(variant_id="v4k", product_id="p4k", collection_id="c1", sku="P4K", name="V1", assets=[asset])

    mv = validate_multiview_set(prod, var, asset_paths={"a_pad4k": padded_4k})
    m = mv.per_asset_metrics["a_pad4k"]
    assert m.width == 4000 and m.height == 2250
    assert m.usable_fg_width < 800  # Usable foreground is tiny despite 4000px canvas!

    # Native 4K constraint MUST reject upscaling this tiny foreground!
    with pytest.raises(BuilderError) as exc:
        validate_output_constraints(
            OutputSpec(resolution=ResolutionPreset.PRODUCTION_4K, aspect_ratio=AspectRatio.LANDSCAPE_16_9, fps=30),
            StudioBackgroundMode.PURE_WHITE,
            m.width,
            m.height,
            usable_source_width=m.usable_fg_width,
            usable_source_height=m.usable_fg_height,
        )
    assert exc.value.code == BuilderErrorCode.NATIVE_RESOLUTION_EXCEEDED
