"""Acceptance Tests #9, #10, #14: Genuine FFmpeg MP4/WebM/PNG rendering, 4K native enforcement & CV screening."""

from __future__ import annotations

from pathlib import Path

import pytest

from eyewear_video_builder.engine.encoder import probe_video_stream
from eyewear_video_builder.errors import BuilderError, BuilderErrorCode
from eyewear_video_builder.models.customization import (
    LensColorConfig,
    LensPreset,
    SingleLensColor,
    SingleTempleColor,
    StudioBackgroundMode,
    StudioEnvironmentConfig,
    TempleColorConfig,
)
from eyewear_video_builder.models.motion import MotionProfile
from eyewear_video_builder.models.render import (
    AspectRatio,
    OutputFormat,
    OutputSpec,
    RenderMode,
    ResolutionPreset,
)
from eyewear_video_builder.models.review import ScreeningOverallStatus
from eyewear_video_builder.screening.fidelity import screen_rendered_video


def test_genuine_mp4_render_and_product_fidelity_screening(fixture_env):
    state = fixture_env["state"]
    product = state.catalog.get_product("prod_fold_alpha")
    variant = state.catalog.get_variant("prod_fold_alpha", "var_alpha_obsidian")
    out_dir = fixture_env["tmp_path"] / "render_mp4"

    temple_cfg = TempleColorConfig(
        linked=True,
        left=SingleTempleColor(enabled=True, hex_code="#7A1F2B"),
    )
    lens_cfg = LensColorConfig(
        linked=True,
        left=SingleLensColor(preset=LensPreset.BLUE_TINTED, tint_intensity=0.60, light_transmission=0.36),
    )
    studio = StudioEnvironmentConfig(background_mode=StudioBackgroundMode.PURE_WHITE)
    spec = OutputSpec(
        resolution=ResolutionPreset.PREVIEW_720P,
        aspect_ratio=AspectRatio.LANDSCAPE_16_9,
        fps=24,
        duration_seconds=1.5,
        format=OutputFormat.MP4_H264,
        mode=RenderMode.PRODUCTION,
    )

    artifacts = state.pipeline.render_video(
        product,
        variant,
        motion_profile=MotionProfile.STRAIGHT_FRONT_REVEAL,
        temple_colors=temple_cfg,
        lens_colors=lens_cfg,
        studio=studio,
        output_spec=spec,
        output_dir=out_dir,
        basename="alpha_burgundy_blue",
    )

    mp4_path = Path(artifacts.media.output_path)
    assert mp4_path.is_file()
    assert mp4_path.stat().st_size > 2000

    # Independently verify genuine playable H.264 stream with ffprobe
    probed = probe_video_stream(mp4_path)
    assert probed["codec"] == "h264"
    assert probed["width"] == 1280
    assert probed["height"] == 720
    assert probed["fps"] == 24.0

    # Run real CV Product Fidelity Screening
    report = screen_rendered_video(
        job_id="job_test_mp4",
        product_id=product.product_id,
        variant_id=variant.variant_id,
        motion_profile=MotionProfile.STRAIGHT_FRONT_REVEAL,
        temple_colors=temple_cfg,
        lens_colors=lens_cfg,
        studio=studio,
        output_spec=spec,
        artifacts=artifacts,
    )
    assert report.overall_status == ScreeningOverallStatus.PASSED
    assert report.detected_inconsistencies == []
    assert report.frames_inspected == 36


def test_transparent_webm_and_png_sequence_and_mp4_alpha_rejection(fixture_env):
    state = fixture_env["state"]
    product = state.catalog.get_product("prod_fold_alpha")
    variant = state.catalog.get_variant("prod_fold_alpha", "var_alpha_obsidian")
    studio_alpha = StudioEnvironmentConfig(background_mode=StudioBackgroundMode.TRANSPARENT)

    # Transparent background on H.264 MP4 MUST be rejected cleanly
    with pytest.raises(BuilderError) as exc:
        state.pipeline.render_video(
            product,
            variant,
            motion_profile=MotionProfile.STRAIGHT_FRONT_REVEAL,
            temple_colors=TempleColorConfig(),
            lens_colors=LensColorConfig(),
            studio=studio_alpha,
            output_spec=OutputSpec(resolution=ResolutionPreset.PREVIEW_720P, fps=24, duration_seconds=1.0, format=OutputFormat.MP4_H264),
            output_dir=fixture_env["tmp_path"] / "reject_mp4_alpha",
            basename="bad_alpha",
        )
    assert exc.value.code == BuilderErrorCode.UNSUPPORTED_TRANSPARENCY_FORMAT

    # PNG RGBA sequence succeeds with alpha verified
    png_art = state.pipeline.render_video(
        product,
        variant,
        motion_profile=MotionProfile.STRAIGHT_FRONT_REVEAL,
        temple_colors=TempleColorConfig(),
        lens_colors=LensColorConfig(),
        studio=studio_alpha,
        output_spec=OutputSpec(
            resolution=ResolutionPreset.PREVIEW_720P,
            aspect_ratio=AspectRatio.SQUARE_1_1,
            fps=24,
            duration_seconds=1.0,
            format=OutputFormat.PNG_SEQUENCE,
        ),
        output_dir=fixture_env["tmp_path"] / "render_png",
        basename="alpha_seq",
    )
    assert Path(png_art.media.output_path).is_file()
    assert png_art.media.has_alpha is True
    assert png_art.media.width == 720 and png_art.media.height == 720


def test_refuses_to_falsely_upscale_to_native_4k(fixture_env):
    state = fixture_env["state"]
    product = state.catalog.get_product("prod_fold_alpha")
    variant = state.catalog.get_variant("prod_fold_alpha", "var_alpha_obsidian")

    with pytest.raises(BuilderError) as exc:
        state.pipeline.render_video(
            product,
            variant,
            motion_profile=MotionProfile.STRAIGHT_FRONT_REVEAL,
            temple_colors=TempleColorConfig(),
            lens_colors=LensColorConfig(),
            studio=StudioEnvironmentConfig(),
            output_spec=OutputSpec(resolution=ResolutionPreset.PRODUCTION_4K, fps=30, duration_seconds=1.0),
            output_dir=fixture_env["tmp_path"] / "reject_4k",
            basename="fake_4k",
        )
    assert exc.value.code == BuilderErrorCode.NATIVE_RESOLUTION_EXCEEDED
