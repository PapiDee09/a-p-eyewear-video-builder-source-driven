"""Generate and verify real rendered sample outputs from isolated test fixtures.

Produces verifiable local MP4 and transparent WebM renders in a temporary or specified output
directory and prints genuine ffprobe stream metadata + CV Product Fidelity Screening reports.
NOTE: Uses isolated test fixtures (`tests/fixtures/`), NOT authentic A&P Foldables photography.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from eyewear_video_builder.catalog.filesystem_adapter import FilesystemCatalogAdapter
from eyewear_video_builder.engine.encoder import probe_video_stream
from eyewear_video_builder.engine.pipeline import EyewearRenderPipeline
from eyewear_video_builder.engine.segmentation import ComponentMaskManager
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
from eyewear_video_builder.screening.fidelity import screen_rendered_video
from tests.fixtures.synthetic_eyewear_fixture import build_test_catalog


def run_verification(out_root: Path) -> dict:
    catalog_root = out_root / "fixture_catalog"
    masks_root = out_root / "masks"
    renders_root = out_root / "renders"
    build_test_catalog(catalog_root)

    catalog = FilesystemCatalogAdapter(catalog_root)
    mask_mgr = ComponentMaskManager(masks_root)
    pipeline = EyewearRenderPipeline(catalog, mask_mgr)
    product = catalog.get_product("prod_fold_alpha")
    variant = catalog.get_variant("prod_fold_alpha", "var_alpha_obsidian")

    scenarios = [
        (
            "sample_01_front_reveal_oxblood_temples_blue_gradient_lens",
            MotionProfile.STRAIGHT_FRONT_REVEAL,
            TempleColorConfig(linked=True, left=SingleTempleColor(enabled=True, hex_code="#7A1F2B")),
            LensColorConfig(
                linked=True,
                left=SingleLensColor(
                    preset=LensPreset.BLUE_TINTED,
                    tint_intensity=0.65,
                    light_transmission=0.32,
                    gradient_enabled=True,
                    gradient_bottom_transmission=0.86,
                ),
            ),
            StudioEnvironmentConfig(background_mode=StudioBackgroundMode.PURE_WHITE),
            OutputSpec(
                resolution=ResolutionPreset.PREVIEW_720P,
                aspect_ratio=AspectRatio.LANDSCAPE_16_9,
                fps=24,
                duration_seconds=2.0,
                format=OutputFormat.MP4_H264,
                mode=RenderMode.PRODUCTION,
            ),
        ),
        (
            "sample_02_foldables_mechanical_folding_split_temples",
            MotionProfile.FOLDING_DEMONSTRATION,
            TempleColorConfig(
                linked=False,
                left=SingleTempleColor(enabled=True, hex_code="#1E4B7A"),
                right=SingleTempleColor(enabled=True, hex_code="#365336"),
            ),
            LensColorConfig(
                linked=True,
                left=SingleLensColor(preset=LensPreset.SMOKE_GREY, tint_intensity=0.55, light_transmission=0.38),
            ),
            StudioEnvironmentConfig(background_mode=StudioBackgroundMode.PURE_WHITE),
            OutputSpec(
                resolution=ResolutionPreset.PREVIEW_720P,
                aspect_ratio=AspectRatio.SQUARE_1_1,
                fps=24,
                duration_seconds=2.0,
                format=OutputFormat.MP4_H264,
                mode=RenderMode.PRODUCTION,
            ),
        ),
        (
            "sample_03_transparent_webm_floating_presentation",
            MotionProfile.FLOATING_PRODUCT_PRESENTATION,
            TempleColorConfig(),
            LensColorConfig(
                linked=True,
                left=SingleLensColor(preset=LensPreset.BROWN_TINTED, tint_intensity=0.58, light_transmission=0.32),
            ),
            StudioEnvironmentConfig(background_mode=StudioBackgroundMode.TRANSPARENT),
            OutputSpec(
                resolution=ResolutionPreset.PREVIEW_720P,
                aspect_ratio=AspectRatio.LANDSCAPE_16_9,
                fps=24,
                duration_seconds=1.5,
                format=OutputFormat.WEBM_VP9_ALPHA,
                mode=RenderMode.PRODUCTION,
            ),
        ),
    ]

    summary = []
    for name, profile, t_cfg, l_cfg, studio, spec in scenarios:
        art = pipeline.render_video(
            product,
            variant,
            motion_profile=profile,
            temple_colors=t_cfg,
            lens_colors=l_cfg,
            studio=studio,
            output_spec=spec,
            output_dir=renders_root / name,
            basename=name,
        )
        probed = probe_video_stream(Path(art.media.output_path))
        report = screen_rendered_video(
            job_id=f"verify_{name}",
            product_id=product.product_id,
            variant_id=variant.variant_id,
            motion_profile=profile,
            temple_colors=t_cfg,
            lens_colors=l_cfg,
            studio=studio,
            output_spec=spec,
            artifacts=art,
        )
        summary.append(
            {
                "scenario": name,
                "output_path": art.media.output_path,
                "ffprobe": probed,
                "sha256": art.media.sha256,
                "screening_status": report.overall_status.value,
                "inconsistencies": report.detected_inconsistencies,
                "unverifiable_views": report.unverifiable_views,
                "checks": [
                    {"name": c.check_name, "status": c.status.value, "measured": c.measured_value}
                    for c in report.checks
                ],
            }
        )
    return {"samples": summary}


if __name__ == "__main__":
    target = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(tempfile.mkdtemp(prefix="eyb_samples_"))
    res = run_verification(target)
    print(json.dumps(res, indent=2))
