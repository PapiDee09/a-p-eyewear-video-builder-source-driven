"""Acceptance Tests #2, #3, #4, #5: Non-destructive editing, independent temple/lens recolouring & protected masks."""

from __future__ import annotations

import numpy as np

from eyewear_video_builder.catalog.base import compute_file_sha256
from eyewear_video_builder.engine.lens_recolor import apply_lens_recoloring
from eyewear_video_builder.engine.segmentation import load_rgba_image
from eyewear_video_builder.engine.temple_recolor import apply_temple_recoloring
from eyewear_video_builder.models.components import PROTECTED_COMPONENTS, EyewearComponent
from eyewear_video_builder.models.customization import (
    LensColorConfig,
    LensPreset,
    SingleLensColor,
    SingleTempleColor,
    TempleColorConfig,
)


def test_independent_temple_recoloring_preserves_protected_logos_hinges_and_specular(fixture_env):
    state = fixture_env["state"]
    variant = state.catalog.get_variant("prod_fold_alpha", "var_alpha_obsidian")
    front_asset = next(a for a in variant.assets if a.asset_id == "ast_alpha_front")
    asset_path = state.catalog.resolve_asset_local_path(front_asset)
    sha_before = compute_file_sha256(asset_path)

    bundle, masks = state.mask_manager.create_or_extract_bundle(front_asset, asset_path)
    orig = load_rgba_image(asset_path)

    # Recolour ONLY the left temple to oxblood red (#8B1E2D); leave right temple untouched!
    cfg = TempleColorConfig(
        linked=False,
        left=SingleTempleColor(enabled=True, hex_code="#8B1E2D"),
        right=SingleTempleColor(enabled=False),
    )
    out = apply_temple_recoloring(orig, masks, cfg)

    # 1. Source asset file on disk is strictly unchanged
    assert compute_file_sha256(asset_path) == sha_before

    # 2. Left temple pixels changed toward red (R > B substantially)
    lt_idx = masks[EyewearComponent.LEFT_TEMPLE] > 127
    assert int(lt_idx.sum()) > 100
    lt_out_rgb = out[:, :, :3][lt_idx].astype(np.float32)
    assert float(lt_out_rgb[:, 0].mean()) > float(lt_out_rgb[:, 2].mean()) + 20.0

    # 3. Glossy acetate specular highlight dynamic range preserved (not a flat uniform colour!)
    assert float(lt_out_rgb.std()) > 12.0

    # 4. Right temple, front frame, lenses, hinges, folding joints, and logos are 100% UNCHANGED
    for untouched in (
        EyewearComponent.RIGHT_TEMPLE,
        EyewearComponent.FRONT_FRAME,
        EyewearComponent.LEFT_LENS,
        EyewearComponent.RIGHT_LENS,
        *PROTECTED_COMPONENTS,
    ):
        idx = masks[untouched] > 127
        if int(idx.sum()) == 0:
            continue
        max_diff = float(np.abs(orig[:, :, :3][idx].astype(np.float32) - out[:, :, :3][idx].astype(np.float32)).max())
        assert max_diff == 0.0, f"Component {untouched.value} was unexpectedly modified (max_diff={max_diff})"


def test_independent_lens_recoloring_optical_gradient_and_frame_isolation(fixture_env):
    state = fixture_env["state"]
    variant = state.catalog.get_variant("prod_fold_alpha", "var_alpha_obsidian")
    front_asset = next(a for a in variant.assets if a.asset_id == "ast_alpha_front")
    asset_path = state.catalog.resolve_asset_local_path(front_asset)
    _, masks = state.mask_manager.create_or_extract_bundle(front_asset, asset_path)
    orig = load_rgba_image(asset_path)

    # Left lens: blue gradient tint; Right lens: green solid tint
    lens_cfg = LensColorConfig(
        linked=False,
        left=SingleLensColor(
            preset=LensPreset.BLUE_TINTED,
            tint_intensity=0.72,
            light_transmission=0.28,
            gradient_enabled=True,
            gradient_bottom_transmission=0.88,
        ),
        right=SingleLensColor(
            preset=LensPreset.GREEN_TINTED,
            tint_intensity=0.68,
            light_transmission=0.30,
        ),
    )
    out = apply_lens_recoloring(orig, masks, lens_cfg, studio_bg_rgb=(255, 255, 255))

    ll_idx = masks[EyewearComponent.LEFT_LENS] > 127
    rl_idx = masks[EyewearComponent.RIGHT_LENS] > 127
    ll_rgb = out[:, :, :3][ll_idx].astype(np.float32)
    rl_rgb = out[:, :, :3][rl_idx].astype(np.float32)

    # Left lens has blue bias (B > R), Right lens has green bias (G > R)
    assert float(ll_rgb[:, 2].mean()) > float(ll_rgb[:, 0].mean()) + 10.0
    assert float(rl_rgb[:, 1].mean()) > float(rl_rgb[:, 0].mean()) + 8.0

    # Optical reflections & gradient remain non-flat (bright highlights preserved)
    assert float(ll_rgb.max()) > float(ll_rgb.mean()) + 35.0
    # Top of gradient lens is darker than bottom of gradient lens
    ys, _ = np.where(ll_idx)
    y_mid = int((ys.min() + ys.max()) // 2)
    top_luma = float(out[:y_mid, :, :3][masks[EyewearComponent.LEFT_LENS][:y_mid] > 127].mean())
    bot_luma = float(out[y_mid:, :, :3][masks[EyewearComponent.LEFT_LENS][y_mid:] > 127].mean())
    assert bot_luma > top_luma + 5.0

    # Frame, bridge, temples, logos & hinges are 100% untouched by lens recolouring
    for untouched in (
        EyewearComponent.FRONT_FRAME,
        EyewearComponent.BRIDGE,
        EyewearComponent.LEFT_TEMPLE,
        EyewearComponent.RIGHT_TEMPLE,
        *PROTECTED_COMPONENTS,
    ):
        idx = masks[untouched] > 127
        if int(idx.sum()) == 0:
            continue
        max_diff = float(np.abs(orig[:, :, :3][idx].astype(np.float32) - out[:, :, :3][idx].astype(np.float32)).max())
        assert max_diff == 0.0, f"Lens tint bled into {untouched.value} (max_diff={max_diff})"


def test_automatic_segmentation_and_manual_mask_refinement_persistence(fixture_env):
    state = fixture_env["state"]
    # Minimal product has NO sidecar masks -> exercises automatic OpenCV segmentation
    variant = state.catalog.get_variant("prod_fold_minimal", "var_min_single")
    asset = variant.assets[0]
    asset_path = state.catalog.resolve_asset_local_path(asset)

    bundle, masks = state.mask_manager.create_or_extract_bundle(asset, asset_path)
    assert bundle.regions[EyewearComponent.LEFT_LENS].present is True
    assert bundle.regions[EyewearComponent.RIGHT_LENS].present is True
    assert bundle.regions[EyewearComponent.FRONT_FRAME].present is True

    # Manually refine left temple polygon & verify persistence
    poly = [[0.06, 0.45], [0.20, 0.45], [0.20, 0.55], [0.06, 0.55]]
    refined, refined_masks = state.mask_manager.refine_component_mask(
        bundle,
        asset_path,
        EyewearComponent.LEFT_TEMPLE,
        polygons=[poly],
        mode="replace",
        mark_verified=True,
    )
    assert refined.verified is True
    assert refined.regions[EyewearComponent.LEFT_TEMPLE].manually_refined is True
    assert int((refined_masks[EyewearComponent.LEFT_TEMPLE] > 127).sum()) > 200
    state.repo.save_mask_bundle(refined)
    reloaded = state.repo.get_latest_mask_bundle("prod_fold_minimal", "var_min_single", asset.asset_id)
    assert reloaded is not None and reloaded.verified is True
