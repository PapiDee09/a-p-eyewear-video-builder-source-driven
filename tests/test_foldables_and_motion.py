"""Acceptance Tests #6, #7, #8: Motion consistency and Foldables rigid mechanical kinematics."""

from __future__ import annotations

import pytest

from eyewear_video_builder.engine.motion_engine import render_motion_frame
from eyewear_video_builder.models.customization import StudioEnvironmentConfig, TempleColorConfig, LensColorConfig
from eyewear_video_builder.models.motion import MotionProfile


def test_foldables_folding_and_unfolding_reproduce_ordered_rigid_kinematics(fixture_env):
    state = fixture_env["state"]
    product = state.catalog.get_product("prod_fold_alpha")
    variant = state.catalog.get_variant("prod_fold_alpha", "var_alpha_obsidian")
    studio = StudioEnvironmentConfig()

    readiness, prepared = state.pipeline.prepare_variant_assets(
        product,
        variant,
        temple_colors=TempleColorConfig(),
        lens_colors=LensColorConfig(),
        studio=studio,
    )

    fold_telemetries = []
    for idx in range(10):
        res = render_motion_frame(
            profile=MotionProfile.FOLDING_DEMONSTRATION,
            frame_index=idx,
            total_frames=10,
            canvas_w=640,
            canvas_h=360,
            product=product,
            readiness=readiness,
            prepared_assets=prepared,
            studio=studio,
        )
        assert res.frame_rgba.shape == (360, 640, 4)
        assert res.mechanical_telemetry is not None
        fold_telemetries.append(res.mechanical_telemetry)

    # Start unfolded (0 deg) -> End folded (~88 deg), left temple folds ahead of right temple (fold_order 1 vs 2)
    assert fold_telemetries[0].left_temple_angle_deg == 0.0
    assert fold_telemetries[-1].left_temple_angle_deg >= 85.0
    assert fold_telemetries[-1].right_temple_angle_deg >= 85.0
    assert fold_telemetries[3].left_temple_angle_deg > fold_telemetries[3].right_temple_angle_deg
    # Rigid front-frame invariant held across every frame (no impossible stretching)
    assert all(0.95 <= t.front_area_ratio <= 1.05 for t in fold_telemetries)
    assert all(t.hinge_attached for t in fold_telemetries)

    # Unfolding reverses mechanical trajectory cleanly
    unfold_start = render_motion_frame(
        profile=MotionProfile.UNFOLDING_DEMONSTRATION,
        frame_index=0,
        total_frames=10,
        canvas_w=640,
        canvas_h=360,
        product=product,
        readiness=readiness,
        prepared_assets=prepared,
        studio=studio,
    )
    unfold_end = render_motion_frame(
        profile=MotionProfile.UNFOLDING_DEMONSTRATION,
        frame_index=9,
        total_frames=10,
        canvas_w=640,
        canvas_h=360,
        product=product,
        readiness=readiness,
        prepared_assets=prepared,
        studio=studio,
    )
    assert unfold_start.mechanical_telemetry.progress == 1.0
    assert unfold_end.mechanical_telemetry.progress == 0.0


@pytest.mark.parametrize(
    "profile",
    [
        MotionProfile.STRAIGHT_FRONT_REVEAL,
        MotionProfile.LEFT_THREE_QUARTER_REVEAL,
        MotionProfile.RIGHT_THREE_QUARTER_REVEAL,
        MotionProfile.CONTROLLED_HORIZONTAL_ROTATION,
        MotionProfile.SIDE_PROFILE_REVEAL,
        MotionProfile.LENS_CLOSEUP,
        MotionProfile.TEMPLE_CLOSEUP,
        MotionProfile.HINGE_CLOSEUP,
        MotionProfile.FOLDED_PRODUCT_REVEAL,
        MotionProfile.CINEMATIC_MACRO_MOVEMENT,
        MotionProfile.FLOATING_PRODUCT_PRESENTATION,
        MotionProfile.STATIC_CAMERA_MOVEMENT,
    ],
)
def test_all_supported_motion_profiles_synthesize_valid_frames(fixture_env, profile: MotionProfile):
    state = fixture_env["state"]
    product = state.catalog.get_product("prod_fold_alpha")
    variant = state.catalog.get_variant("prod_fold_alpha", "var_alpha_obsidian")
    studio = StudioEnvironmentConfig()
    readiness, prepared = state.pipeline.prepare_variant_assets(
        product,
        variant,
        temple_colors=TempleColorConfig(),
        lens_colors=LensColorConfig(),
        studio=studio,
    )
    res = render_motion_frame(
        profile=profile,
        frame_index=2,
        total_frames=6,
        canvas_w=640,
        canvas_h=360,
        product=product,
        readiness=readiness,
        prepared_assets=prepared,
        studio=studio,
    )
    assert res.frame_rgba.shape == (360, 640, 4)
    # Pure white background #FFFFFF present in corners
    assert tuple(res.frame_rgba[0, 0, :3].tolist()) == (255, 255, 255)
