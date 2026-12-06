"""TEST FIXTURE ONLY — Generates multi-view eyewear raster fixtures for automated regression tests.

IMPORTANT:
- Isolated strictly under `tests/fixtures/` for unit/integration testing.
- NEVER imported by production code (`src/eyewear_video_builder/`).
- Does NOT represent authentic A&P Foldables product photographs; real Foldables assets
  must be supplied dynamically via the configured A&P catalog adapter.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image


def _save_png(arr: np.ndarray, path: Path, mode: str = "RGBA") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, mode=mode).save(path)


def _draw_glossy_bar(
    rgba: np.ndarray,
    mask: np.ndarray,
    base_rgb: tuple[int, int, int],
    *,
    y_center: int,
    half_h: int,
) -> None:
    """Paint shaded glossy acetate with bevel darkening and specular highlight streak."""
    ys, xs = np.where(mask > 127)
    if ys.size == 0:
        return
    dy = (ys - y_center) / float(max(1, half_h))
    # Cylindrical bevel shading + glossy specular stripe near upper third
    shade = np.clip(1.0 - 0.30 * (dy * dy), 0.55, 1.05)
    spec = np.exp(-((dy + 0.35) / 0.16) ** 2)
    r = np.clip(base_rgb[0] * shade + 185.0 * spec, 0, 255)
    g = np.clip(base_rgb[1] * shade + 185.0 * spec, 0, 255)
    b = np.clip(base_rgb[2] * shade + 185.0 * spec, 0, 255)
    rgba[ys, xs, 0] = r.astype(np.uint8)
    rgba[ys, xs, 1] = g.astype(np.uint8)
    rgba[ys, xs, 2] = b.astype(np.uint8)
    rgba[ys, xs, 3] = 255


def _draw_optical_lens(rgba: np.ndarray, mask: np.ndarray, base_rgb: tuple[int, int, int]) -> None:
    ys, xs = np.where(mask > 127)
    if ys.size == 0:
        return
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    nx = (xs - x0) / float(max(1, x1 - x0))
    ny = (ys - y0) / float(max(1, y1 - y0))
    # Subtle curvature shading + crisp diagonal studio reflection streak
    curv = 0.88 + 0.16 * (1.0 - ((nx - 0.5) ** 2 + (ny - 0.5) ** 2))
    diag = np.abs((nx * 0.85 - ny * 0.75) - 0.12)
    refl = np.exp(-(diag / 0.065) ** 2) * 145.0
    rgba[ys, xs, 0] = np.clip(base_rgb[0] * curv + refl, 0, 255).astype(np.uint8)
    rgba[ys, xs, 1] = np.clip(base_rgb[1] * curv + refl, 0, 255).astype(np.uint8)
    rgba[ys, xs, 2] = np.clip(base_rgb[2] * curv + refl, 0, 255).astype(np.uint8)
    # Semi-transparent glass alpha with opaque reflection
    rgba[ys, xs, 3] = np.clip(145 + refl * 0.7, 130, 245).astype(np.uint8)


def _create_front_or_angled_view(
    out_dir: Path,
    name: str,
    *,
    w: int = 1280,
    h: int = 720,
    view_mode: str = "front",  # front | left_3q | right_3q | side | folded
    frame_rgb: tuple[int, int, int] = (34, 32, 30),
    temple_rgb: tuple[int, int, int] = (46, 36, 28),
    lens_rgb: tuple[int, int, int] = (175, 185, 195),
) -> tuple[Path, dict[str, str]]:
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    masks: dict[str, np.ndarray] = {
        k: np.zeros((h, w), dtype=np.uint8)
        for k in (
            "front_frame",
            "left_lens",
            "right_lens",
            "bridge",
            "left_temple",
            "right_temple",
            "temple_tips",
            "hinges",
            "folding_joints",
            "nose_pads",
            "decorative_hardware",
            "logos_inscriptions",
        )
    }

    cy = h // 2
    cx = w // 2

    if view_mode in ("front", "left_3q", "right_3q"):
        skew = 0 if view_mode == "front" else (-65 if view_mode == "left_3q" else 65)
        lw = int(w * (0.20 if view_mode == "front" else 0.17))
        lh = int(h * 0.25)
        gap = int(w * 0.055)

        left_cx = cx - gap - lw // 2 + skew // 3
        right_cx = cx + gap + lw // 2 + skew // 3

        # Outer frame rims
        outer_rim = np.zeros((h, w), dtype=np.uint8)
        cv2.ellipse(outer_rim, (left_cx, cy), (lw // 2 + 18, lh // 2 + 18), 0, 0, 360, 255, -1)
        cv2.ellipse(outer_rim, (right_cx, cy), (lw // 2 + 18, lh // 2 + 18), 0, 0, 360, 255, -1)

        # Lenses (inner apertures)
        cv2.ellipse(masks["left_lens"], (left_cx, cy), (lw // 2, lh // 2), 0, 0, 360, 255, -1)
        cv2.ellipse(masks["right_lens"], (right_cx, cy), (lw // 2, lh // 2), 0, 0, 360, 255, -1)

        # Bridge connecting left and right rims
        cv2.rectangle(masks["bridge"], (left_cx + lw // 2, cy - 20), (right_cx - lw // 2, cy + 10), 255, -1)
        # Nose pads
        cv2.ellipse(masks["nose_pads"], (left_cx + lw // 2 + 12, cy + 28), (10, 16), 15, 0, 360, 255, -1)
        cv2.ellipse(masks["nose_pads"], (right_cx - lw // 2 - 12, cy + 28), (10, 16), -15, 0, 360, 255, -1)

        # Left and right temples extending outward from hinges
        lt_x1 = left_cx - lw // 2 - 14
        lt_x0 = max(30, lt_x1 - (155 if view_mode != "right_3q" else 235))
        rt_x0 = right_cx + lw // 2 + 14
        rt_x1 = min(w - 30, rt_x0 + (155 if view_mode != "left_3q" else 235))

        cv2.rectangle(masks["left_temple"], (lt_x0, cy - 22), (lt_x1, cy + 14), 255, -1)
        cv2.rectangle(masks["right_temple"], (rt_x0, cy - 22), (rt_x1, cy + 14), 255, -1)

        # Metallic hinges (protected)
        cv2.rectangle(masks["hinges"], (lt_x1 - 12, cy - 18), (lt_x1 + 10, cy + 10), 255, -1)
        cv2.rectangle(masks["hinges"], (rt_x0 - 10, cy - 18), (rt_x0 + 12, cy + 10), 255, -1)

        # Folding joint pin on bridge (protected)
        cv2.rectangle(masks["folding_joints"], (cx - 7, cy - 18), (cx + 7, cy + 8), 255, -1)

        # Gold A&P temple logo inscription (protected!)
        cv2.rectangle(masks["logos_inscriptions"], (lt_x1 - 58, cy - 10), (lt_x1 - 24, cy + 4), 255, -1)
        cv2.rectangle(masks["logos_inscriptions"], (rt_x0 + 24, cy - 10), (rt_x0 + 58, cy + 4), 255, -1)

        # Front frame = outer rim minus lenses & hinges
        masks["front_frame"] = cv2.bitwise_and(
            outer_rim,
            cv2.bitwise_not(cv2.bitwise_or(masks["left_lens"], masks["right_lens"])),
        )

        # Paint components with distinct shading & material realism
        _draw_glossy_bar(rgba, masks["left_temple"], temple_rgb, y_center=cy - 4, half_h=18)
        _draw_glossy_bar(rgba, masks["right_temple"], temple_rgb, y_center=cy - 4, half_h=18)
        _draw_glossy_bar(rgba, masks["front_frame"], frame_rgb, y_center=cy, half_h=lh // 2 + 18)
        _draw_glossy_bar(rgba, masks["bridge"], frame_rgb, y_center=cy - 5, half_h=15)
        _draw_optical_lens(rgba, masks["left_lens"], lens_rgb)
        _draw_optical_lens(rgba, masks["right_lens"], lens_rgb)

        # Paint silver metallic hinges & folding joint
        for comp in ("hinges", "folding_joints"):
            idx = masks[comp] > 127
            rgba[idx] = (205, 208, 214, 255)
        # Paint translucent nose pads
        rgba[masks["nose_pads"] > 127] = (220, 224, 228, 190)
        # Paint gold A&P brand inscription
        rgba[masks["logos_inscriptions"] > 127] = (218, 182, 92, 255)

    elif view_mode == "side":
        # Full side profile: front rim on left, long acetate temple + tip + metallic hinge + gold logo
        cv2.ellipse(masks["front_frame"], (int(w * 0.20), cy), (42, int(h * 0.22)), 0, 0, 360, 255, -1)
        cv2.rectangle(masks["left_temple"], (int(w * 0.22), cy - 26), (int(w * 0.78), cy + 16), 255, -1)
        # Curved ear temple tip
        pts = np.array(
            [
                [int(w * 0.77), cy - 24],
                [int(w * 0.88), cy - 12],
                [int(w * 0.90), cy + 75],
                [int(w * 0.85), cy + 82],
                [int(w * 0.82), cy + 14],
                [int(w * 0.77), cy + 16],
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(masks["temple_tips"], [pts], 255)
        cv2.rectangle(masks["hinges"], (int(w * 0.21), cy - 20), (int(w * 0.26), cy + 12), 255, -1)
        cv2.rectangle(masks["logos_inscriptions"], (int(w * 0.30), cy - 11), (int(w * 0.39), cy + 5), 255, -1)

        _draw_glossy_bar(rgba, masks["front_frame"], frame_rgb, y_center=cy, half_h=int(h * 0.22))
        _draw_glossy_bar(rgba, masks["left_temple"], temple_rgb, y_center=cy - 5, half_h=21)
        _draw_glossy_bar(rgba, masks["temple_tips"], temple_rgb, y_center=cy + 20, half_h=45)
        rgba[masks["hinges"] > 127] = (205, 208, 214, 255)
        rgba[masks["logos_inscriptions"] > 127] = (218, 182, 92, 255)

    else:  # folded
        # Compact folded configuration: front rims visible with folded temples tucked cleanly behind
        lw, lh = int(w * 0.20), int(h * 0.25)
        gap = int(w * 0.055)
        left_cx = cx - gap - lw // 2
        right_cx = cx + gap + lw // 2

        # Folded temples tucked horizontally behind top rim
        cv2.rectangle(masks["left_temple"], (left_cx - lw // 2 - 12, cy - 32), (right_cx + lw // 3, cy - 2), 255, -1)
        cv2.rectangle(masks["right_temple"], (left_cx - lw // 3, cy - 10), (right_cx + lw // 2 + 12, cy + 20), 255, -1)
        outer_rim = np.zeros((h, w), dtype=np.uint8)
        cv2.ellipse(outer_rim, (left_cx, cy), (lw // 2 + 18, lh // 2 + 18), 0, 0, 360, 255, -1)
        cv2.ellipse(outer_rim, (right_cx, cy), (lw // 2 + 18, lh // 2 + 18), 0, 0, 360, 255, -1)
        cv2.ellipse(masks["left_lens"], (left_cx, cy), (lw // 2, lh // 2), 0, 0, 360, 255, -1)
        cv2.ellipse(masks["right_lens"], (right_cx, cy), (lw // 2, lh // 2), 0, 0, 360, 255, -1)
        cv2.rectangle(masks["bridge"], (left_cx + lw // 2, cy - 20), (right_cx - lw // 2, cy + 10), 255, -1)
        masks["front_frame"] = cv2.bitwise_and(
            outer_rim,
            cv2.bitwise_not(cv2.bitwise_or(masks["left_lens"], masks["right_lens"])),
        )
        _draw_glossy_bar(rgba, masks["left_temple"], temple_rgb, y_center=cy - 17, half_h=15)
        _draw_glossy_bar(rgba, masks["right_temple"], temple_rgb, y_center=cy + 5, half_h=15)
        _draw_glossy_bar(rgba, masks["front_frame"], frame_rgb, y_center=cy, half_h=lh // 2 + 18)
        _draw_glossy_bar(rgba, masks["bridge"], frame_rgb, y_center=cy - 5, half_h=15)
        _draw_optical_lens(rgba, masks["left_lens"], lens_rgb)
        _draw_optical_lens(rgba, masks["right_lens"], lens_rgb)

    img_path = out_dir / f"{name}.png"
    _save_png(rgba, img_path, mode="RGBA")
    sidecar_rel: dict[str, str] = {}
    masks_dir = out_dir / f"{name}_masks"
    for comp, arr in masks.items():
        if int((arr > 127).sum()) > 0:
            mp = masks_dir / f"{comp}.png"
            _save_png(arr, mp, mode="L")
            sidecar_rel[comp] = str(mp.relative_to(out_dir))
    return img_path, sidecar_rel


def build_test_catalog(catalog_root: Path) -> dict[str, Any]:
    """Build an isolated multi-product Foldables test catalog inside `catalog_root`."""
    catalog_root.mkdir(parents=True, exist_ok=True)
    p1_dir = catalog_root / "assets" / "fixture_foldable_alpha" / "var_obsidian"
    p2_dir = catalog_root / "assets" / "fixture_foldable_minimal" / "var_single"

    front_p, front_m = _create_front_or_angled_view(p1_dir, "front", view_mode="front")
    l3q_p, l3q_m = _create_front_or_angled_view(p1_dir, "left_3q", view_mode="left_3q")
    r3q_p, r3q_m = _create_front_or_angled_view(p1_dir, "right_3q", view_mode="right_3q")
    side_p, side_m = _create_front_or_angled_view(p1_dir, "left_side", view_mode="side")
    folded_p, folded_m = _create_front_or_angled_view(p1_dir, "folded", view_mode="folded")

    # Second variant under Product 1 (for ownership isolation tests)
    p1_v2_dir = catalog_root / "assets" / "fixture_foldable_alpha" / "var_tortoise"
    v2_front_p, v2_front_m = _create_front_or_angled_view(
        p1_v2_dir,
        "front",
        view_mode="front",
        frame_rgb=(82, 52, 28),
        temple_rgb=(96, 62, 34),
    )

    # Second product with ONLY a single front photo and NO kinematics (tests strict blocking)
    min_front_p, _ = _create_front_or_angled_view(p2_dir, "front", w=1280, h=720, view_mode="front")

    def rel(p: Path) -> str:
        return str(p.relative_to(catalog_root))

    manifest = {
        "collections": [
            {
                "collection_id": "col_foldables_fixture",
                "name": "Foldables (Test Fixture Collection)",
                "slug": "foldables-fixture",
                "description": "Isolated automated test fixture collection — not production A&P assets.",
                "is_foldable_collection": True,
            }
        ],
        "products": [
            {
                "product_id": "prod_fold_alpha",
                "collection_id": "col_foldables_fixture",
                "name": "Fixture Foldable Alpha",
                "sku_prefix": "FIX-FA",
                "is_foldable": True,
                "has_folding_kinematics": True,
                "kinematics_spec": {
                    "product_id": "prod_fold_alpha",
                    "mechanism_type": "classic_temple_fold",
                    "verified": True,
                    "verified_by": "fixture_calibration",
                    "unfolded_asset_id": "ast_alpha_front",
                    "folded_asset_id": "ast_alpha_folded",
                    "left_hinge": {
                        "joint_id": "left_temple_hinge",
                        "pivot_norm_x": 0.24,
                        "pivot_norm_y": 0.50,
                        "axis": "vertical_inward",
                        "min_angle_deg": 0.0,
                        "max_angle_deg": 88.0,
                        "fold_direction": "inward",
                        "fold_order": 1,
                    },
                    "right_hinge": {
                        "joint_id": "right_temple_hinge",
                        "pivot_norm_x": 0.76,
                        "pivot_norm_y": 0.50,
                        "axis": "vertical_inward",
                        "min_angle_deg": 0.0,
                        "max_angle_deg": 88.0,
                        "fold_direction": "inward",
                        "fold_order": 2,
                    },
                },
                "variants": [
                    {
                        "variant_id": "var_alpha_obsidian",
                        "product_id": "prod_fold_alpha",
                        "collection_id": "col_foldables_fixture",
                        "sku": "FIX-FA-OBS",
                        "name": "Obsidian Acetate",
                        "original_temple_color_name": "Obsidian",
                        "original_temple_hex": "#2E241C",
                        "original_lens_color_name": "Neutral Smoke",
                        "original_lens_hex": "#AFB9C3",
                        "approved_temple_colors": [
                            {"color_id": "clr_burgundy", "name": "Oxblood Burgundy", "hex_code": "#7A1F2B"},
                            {"color_id": "clr_cobalt", "name": "Cobalt Slate", "hex_code": "#1E4B7A"},
                            {"color_id": "clr_olive", "name": "Forest Olive", "hex_code": "#365336"},
                        ],
                        "assets": [
                            {
                                "asset_id": "ast_alpha_front",
                                "product_id": "prod_fold_alpha",
                                "variant_id": "var_alpha_obsidian",
                                "media_type": "image",
                                "view_angle": "front",
                                "fold_state": "unfolded",
                                "path_or_url": rel(front_p),
                                "metadata": {"component_masks": front_m},
                            },
                            {
                                "asset_id": "ast_alpha_l3q",
                                "product_id": "prod_fold_alpha",
                                "variant_id": "var_alpha_obsidian",
                                "media_type": "image",
                                "view_angle": "left_three_quarter",
                                "fold_state": "unfolded",
                                "path_or_url": rel(l3q_p),
                                "metadata": {"component_masks": l3q_m},
                            },
                            {
                                "asset_id": "ast_alpha_r3q",
                                "product_id": "prod_fold_alpha",
                                "variant_id": "var_alpha_obsidian",
                                "media_type": "image",
                                "view_angle": "right_three_quarter",
                                "fold_state": "unfolded",
                                "path_or_url": rel(r3q_p),
                                "metadata": {"component_masks": r3q_m},
                            },
                            {
                                "asset_id": "ast_alpha_side",
                                "product_id": "prod_fold_alpha",
                                "variant_id": "var_alpha_obsidian",
                                "media_type": "image",
                                "view_angle": "left_side",
                                "fold_state": "unfolded",
                                "path_or_url": rel(side_p),
                                "metadata": {"component_masks": side_m},
                            },
                            {
                                "asset_id": "ast_alpha_folded",
                                "product_id": "prod_fold_alpha",
                                "variant_id": "var_alpha_obsidian",
                                "media_type": "image",
                                "view_angle": "folded",
                                "fold_state": "folded",
                                "path_or_url": rel(folded_p),
                                "metadata": {"component_masks": folded_m},
                            },
                        ],
                    },
                    {
                        "variant_id": "var_alpha_tortoise",
                        "product_id": "prod_fold_alpha",
                        "collection_id": "col_foldables_fixture",
                        "sku": "FIX-FA-TRT",
                        "name": "Havana Tortoise",
                        "assets": [
                            {
                                "asset_id": "ast_alpha_v2_front",
                                "product_id": "prod_fold_alpha",
                                "variant_id": "var_alpha_tortoise",
                                "media_type": "image",
                                "view_angle": "front",
                                "fold_state": "unfolded",
                                "path_or_url": rel(v2_front_p),
                                "metadata": {"component_masks": v2_front_m},
                            }
                        ],
                    },
                ],
            },
            {
                "product_id": "prod_fold_minimal",
                "collection_id": "col_foldables_fixture",
                "name": "Fixture Single-View Eyewear",
                "sku_prefix": "FIX-MIN",
                "is_foldable": True,
                "has_folding_kinematics": False,
                "kinematics_spec": None,
                "variants": [
                    {
                        "variant_id": "var_min_single",
                        "product_id": "prod_fold_minimal",
                        "collection_id": "col_foldables_fixture",
                        "sku": "FIX-MIN-01",
                        "name": "Single Photo Only",
                        "assets": [
                            {
                                "asset_id": "ast_min_front",
                                "product_id": "prod_fold_minimal",
                                "variant_id": "var_min_single",
                                "media_type": "image",
                                "view_angle": "front",
                                "fold_state": "unfolded",
                                "path_or_url": rel(min_front_p),
                            }
                        ],
                    }
                ],
            },
        ],
    }

    (catalog_root / "catalog.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
