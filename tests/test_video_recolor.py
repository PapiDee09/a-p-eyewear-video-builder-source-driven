"""Automated tests for Source-Video Recolouring & Shadow-Preserving Studio Engine (Option 3).

Uses purely synthetic programmatic MP4 fixtures created in tmp_path — never private product assets.
"""

from __future__ import annotations

import base64
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from eyewear_video_builder.api.app import create_app
from eyewear_video_builder.config import BuilderSettings
from eyewear_video_builder.engine.encoder import encode_frames
from eyewear_video_builder.engine.video_recolor import (
    VideoRecolorConfig,
    calibrate_source_video,
    preview_recolored_video_frame,
    render_recolored_source_video,
)
from eyewear_video_builder.errors import BuilderError, BuilderErrorCode
from eyewear_video_builder.models.customization import LensPreset, StudioBackgroundMode
from eyewear_video_builder.models.render import OutputFormat, OutputSpec, ResolutionPreset


def _create_synthetic_folding_video(out_dir: Path, name: str = "synthetic_fold_test") -> Path:
    """Create a 12-frame synthetic studio folding eyewear MP4 (cyclorama + frame + lenses + silver hinges + floor shadow)."""
    w, h = 480, 360
    frames: list[np.ndarray] = []

    yy = np.linspace(102.0, 134.0, h, dtype=np.float32)[:, None]
    bg = np.repeat(yy[:, :, None], w, axis=1)
    bg_rgb = np.concatenate([bg, bg, bg - 2.0], axis=2)

    for i in range(12):
        t = i / 11.0
        canvas = bg_rgb.copy()

        # Soft floor contact shadow directly beneath bottom rims
        sh_layer = np.zeros((h, w), dtype=np.float32)
        cv2.ellipse(sh_layer, (240, 232), (118, 22), 0, 0, 360, 0.34, -1)
        sh_layer = cv2.GaussianBlur(sh_layer, (25, 25), 8.0)
        canvas *= (1.0 - sh_layer[:, :, None])

        rgb = np.clip(canvas, 0, 255).astype(np.uint8)

        # Animated temple folding inward
        fold_dx = int(round(36 * t))
        cv2.line(rgb, (132, 178), (94 + fold_dx, 146), (16, 16, 18), 11, cv2.LINE_AA)
        cv2.line(rgb, (348, 178), (386 - fold_dx, 146), (16, 16, 18), 11, cv2.LINE_AA)

        # Solid glossy black eyewear front frame + bridge + specular rim highlight
        cv2.ellipse(rgb, (186, 188), (54, 34), 0, 0, 360, (14, 14, 16), -1, cv2.LINE_AA)
        cv2.ellipse(rgb, (294, 188), (54, 34), 0, 0, 360, (14, 14, 16), -1, cv2.LINE_AA)
        cv2.rectangle(rgb, (226, 174), (254, 190), (14, 14, 16), -1)

        # Smooth dark-smoke optical lenses inside rims
        cv2.ellipse(rgb, (186, 188), (40, 23), 0, 0, 360, (44, 45, 48), -1, cv2.LINE_AA)
        cv2.ellipse(rgb, (294, 188), (40, 23), 0, 0, 360, (44, 45, 48), -1, cv2.LINE_AA)

        # Crisp white specular highlight along upper rim bevel
        cv2.ellipse(rgb, (186, 184), (48, 28), 0, 210, 320, (118, 118, 122), 2, cv2.LINE_AA)
        cv2.ellipse(rgb, (294, 184), (48, 28), 0, 220, 330, (118, 118, 122), 2, cv2.LINE_AA)

        # Protected metallic silver hinge plates on left & right temples
        cv2.rectangle(rgb, (130, 172), (140, 184), (236, 236, 238), -1)
        cv2.rectangle(rgb, (340, 172), (350, 184), (236, 236, 238), -1)

        rgba = np.dstack([rgb, np.full((h, w), 255, dtype=np.uint8)])
        frames.append(rgba)

    spec = OutputSpec(
        resolution=ResolutionPreset.PREVIEW_720P,
        fps=24,
        duration_seconds=0.5,
        format=OutputFormat.MP4_H264,
    )
    meta = encode_frames(
        frames,
        output_dir=out_dir,
        basename=name,
        width=w,
        height=h,
        output_spec=spec,
        source_max_width=w,
        source_max_height=h,
        usable_source_width=w,
        usable_source_height=h,
    )
    return Path(meta.output_path)


def test_video_calibration_and_single_frame_preview(tmp_path: Path) -> None:
    vid = _create_synthetic_folding_video(tmp_path / "src")
    calib = calibrate_source_video(vid, sample_count=4)
    assert calib.width == 480
    assert calib.height == 360
    assert calib.frame_count == 12
    assert 95.0 <= calib.bg_luma_mean <= 140.0

    cfg = VideoRecolorConfig(
        frame_enabled=True,
        frame_hex="#7A1F2B",
        protect_metallic_hardware=True,
        lens_preset=LensPreset.BLUE_TINTED,
        lens_tint_intensity=0.65,
        lens_light_transmission=0.35,
        keep_original_background=True,
    )
    rec, orig, overlay, stats = preview_recolored_video_frame(vid, cfg, progress=0.25, max_width=480)
    assert rec.shape == (360, 480, 4)
    assert orig.shape == (360, 480, 4)
    assert overlay.shape == (360, 480, 4)
    assert stats["protected_pixels"] > 20
    assert stats["protected_mean_delta"] == 0.0
    assert stats["frame_mean_shift"] > 8.0
    assert stats["lens_pixels"] > 800
    assert stats["lens_mean_shift"] > 4.0


def test_render_recolored_source_video_pure_white_preserves_shadow_and_hardware(tmp_path: Path) -> None:
    vid = _create_synthetic_folding_video(tmp_path / "src")
    cfg = VideoRecolorConfig(
        frame_enabled=True,
        frame_hex="#1E6B4F",
        protect_metallic_hardware=True,
        lens_preset=LensPreset.BROWN_TINTED,
        keep_original_background=False,
        background_mode=StudioBackgroundMode.PURE_WHITE,
        preserve_floor_shadow=0.85,
    )
    result = render_recolored_source_video(
        video_path=vid,
        config=cfg,
        output_dir=tmp_path / "out",
        basename="recolored_white_studio",
        output_format=OutputFormat.MP4_H264,
    )
    out_mp4 = Path(result.media.output_path)
    assert out_mp4.is_file()
    assert result.media.frame_count == 12
    assert result.media.width == 480
    assert result.media.height == 360
    assert result.protected_mean_delta == 0.0
    assert result.frame_mean_shift > 8.0

    # Verify decoded first frame has spotless pure-white top studio background & preserved floor shadow beneath rims
    cap = cv2.VideoCapture(str(out_mp4))
    ok, bgr = cap.read()
    cap.release()
    assert ok and bgr is not None
    top_bg_mean = float(bgr[10:40, 20:460].mean())
    assert top_bg_mean >= 248.0, f"Expected pure white top background, got {top_bg_mean:.1f}"
    shadow_patch_mean = float(bgr[226:240, 200:280].mean())
    assert shadow_patch_mean < 245.0, f"Expected preserved floor contact shadow below rims, got {shadow_patch_mean:.1f}"


def test_transparent_webm_rejected_on_mp4_output(tmp_path: Path) -> None:
    vid = _create_synthetic_folding_video(tmp_path / "src")
    cfg = VideoRecolorConfig(
        frame_enabled=True,
        frame_hex="#7A1F2B",
        keep_original_background=False,
        background_mode=StudioBackgroundMode.TRANSPARENT,
    )
    with pytest.raises(BuilderError) as exc_info:
        render_recolored_source_video(
            video_path=vid,
            config=cfg,
            output_dir=tmp_path / "out",
            basename="invalid_alpha_mp4",
            output_format=OutputFormat.MP4_H264,
        )
    assert exc_info.value.code == BuilderErrorCode.UNSUPPORTED_TRANSPARENCY_FORMAT


def test_api_video_import_preview_render_and_mandatory_human_review(tmp_path: Path) -> None:
    vid = _create_synthetic_folding_video(tmp_path / "src")
    settings = BuilderSettings(
        data_dir=tmp_path / "data",
        output_dir=tmp_path / "outputs",
        catalog_mode="filesystem",
        catalog_root=tmp_path / "catalog",
        ap_backend_url=None,
        ap_backend_token=None,
        db_path=tmp_path / "data" / "builder.db",
        operator_api_token="test-op-token",
        job_signing_secret="test-video-recolor-secret",
        ffmpeg_bin="ffmpeg",
        ffprobe_bin="ffprobe",
        max_workers=1,
    )
    app = create_app(settings=settings)
    client = TestClient(app)
    headers = {"Authorization": "Bearer test-op-token"}

    try:
        # 1. Single-file authentic source video import
        with vid.open("rb") as fh:
            imp_res = client.post(
                "/api/catalog/import/video",
                headers=headers,
                files={"file": ("foldable_master.mp4", fh, "video/mp4")},
                data={
                    "brand_name": "TestBrand",
                    "collection_name": "Foldables",
                    "product_name": "Synthetic Fold Frame",
                    "variant_name": "Glossy Black",
                    "is_foldable": "true",
                },
            )
        assert imp_res.status_code == 200, imp_res.text
        imp_body = imp_res.json()
        assert imp_body["readiness"]["evidence"]["supports_source_video_recolor"] is True
        prod_id = imp_body["package"]["product"]["product_id"]
        var = imp_body["package"]["product"]["variants"][0]
        var_id = var["variant_id"]
        vid_asset_id = var["assets"][0]["asset_id"]

        # 1b. Re-importing the exact same video & metadata must deduplicate idempotently (no duplicate package!)
        with vid.open("rb") as fh:
            dup_res = client.post(
                "/api/catalog/import/video",
                headers=headers,
                files={"file": ("foldable_master.mp4", fh, "video/mp4")},
                data={
                    "brand_name": "TestBrand",
                    "collection_name": "Foldables",
                    "product_name": "Synthetic Fold Frame",
                    "variant_name": "Glossy Black",
                    "is_foldable": "true",
                },
            )
        assert dup_res.status_code == 200, dup_res.text
        assert dup_res.json()["package"]["package_id"] == imp_body["package"]["package_id"]
        assert len(list((tmp_path / "catalog" / "packages").glob("*/product_package.json"))) == 1

        # 2. Live source-video preview at mid-fold
        prev_res = client.post(
            f"/api/products/{prod_id}/variants/{var_id}/assets/{vid_asset_id}/video/preview",
            headers=headers,
            json={
                "progress": 0.5,
                "max_width": 480,
                "config": {
                    "frame_enabled": True,
                    "frame_hex": "#7A1F2B",
                    "lens_preset": "blue_tinted",
                    "keep_original_background": False,
                    "background_mode": "pure_white",
                    "preserve_floor_shadow": 0.85,
                },
            },
        )
        assert prev_res.status_code == 200, prev_res.text
        prev_body = prev_res.json()
        assert prev_body["stats"]["protected_mean_delta"] == 0.0
        assert len(base64.b64decode(prev_body["customized_png_base64"])) > 500
        assert len(base64.b64decode(prev_body["mask_overlay_png_base64"])) > 500

        # 3. Asynchronous source-video render -> screening -> mandatory human review queue
        ren_res = client.post(
            f"/api/products/{prod_id}/variants/{var_id}/assets/{vid_asset_id}/video/render",
            headers=headers,
            json={
                "mode": "preview",
                "output_format": "mp4",
                "config": {
                    "frame_enabled": True,
                    "frame_hex": "#1E6B4F",
                    "lens_preset": "brown_tinted",
                    "keep_original_background": True,
                },
            },
        )
        assert ren_res.status_code == 200, ren_res.text
        job_id = ren_res.json()["job_id"]

        final_job = None
        for _ in range(90):
            j_res = client.get(f"/api/jobs/{job_id}", headers=headers)
            assert j_res.status_code == 200
            final_job = j_res.json()
            if final_job["status"] in ("awaiting_review", "failed", "cancelled"):
                break
            time.sleep(0.2)

        assert final_job is not None
        assert final_job["status"] == "awaiting_review", final_job
        assert final_job["review_status"] == "pending"
        assert final_job["eligible_for_storefront"] is False

        scr_res = client.get(f"/api/jobs/{job_id}/screening", headers=headers)
        assert scr_res.status_code == 200
        assert scr_res.json()["overall_status"] == "needs_human_review"

        media_res = client.get(f"/api/jobs/{job_id}/media?download=1", headers=headers)
        assert media_res.status_code == 200
        assert "attachment" in media_res.headers.get("content-disposition", "").lower()
        assert len(media_res.content) > 1000

        # Explicit operator approval unlocks storefront eligibility
        rev_res = client.post(
            f"/api/jobs/{job_id}/review",
            headers=headers,
            json={
                "action": "approve",
                "reviewer_id": "founder-qa",
                "notes": "Verified folding continuity and silver hinge fidelity.",
                "expected_product_id": prod_id,
                "expected_variant_id": var_id,
            },
        )
        assert rev_res.status_code == 200
        assert rev_res.json()["job"]["eligible_for_storefront"] is True
    finally:
        app.state.builder.job_manager.shutdown(wait=True)
