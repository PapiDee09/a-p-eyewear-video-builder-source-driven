"""Source-Video Recolouring & Shadow-Preserving Studio Engine (Option 3).

Accepts authentic eyewear product videos (including 5-joint foldable CGI/studio videos)
and performs bounded-memory, frame-by-frame streaming recolouring with:
- 2D bilinear studio cyclorama background modeling (cancels both vertical gradients & horizontal vignetting)
- Crisp separation of solid eyewear silhouette vs. soft ray-traced floor shadows
- Automatic protection of metallic silver/gold hinges, mid-temple bands, rivets, and brand logos
- Accurate lens aperture isolation (clear enclosed lenses, dark lenses in light frames, tinted lenses in dark frames)
- Global video-locked luminance calibration (zero colour breathing/flicker during folding)
- Specular-preserving diffuse albedo lifting (black -> burgundy/emerald/cobalt/havana, white -> black/navy/olive)
- Optional studio background replacement preserving authentic ray-traced contact shadows
"""

from __future__ import annotations

import gc
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
from pydantic import BaseModel, Field

from eyewear_video_builder.engine.encoder import encode_frames
from eyewear_video_builder.engine.pipeline import CompactFrameTelemetry, _current_peak_rss_mb
from eyewear_video_builder.engine.temple_recolor import hex_to_rgb
from eyewear_video_builder.errors import BuilderError, BuilderErrorCode
from eyewear_video_builder.models.customization import (
    HEX_PATTERN,
    LENS_PRESET_DEFAULTS,
    LensPreset,
    StudioBackgroundMode,
)
from eyewear_video_builder.models.render import (
    OutputFormat,
    OutputSpec,
    RenderedMediaMetadata,
    RenderMode,
    ResolutionPreset,
)


class VideoRecolorConfig(BaseModel):
    """Non-destructive colour & studio customization config for an imported source video."""

    frame_enabled: bool = False
    frame_hex: str | None = Field(default=None, pattern=HEX_PATTERN)
    frame_specular_preservation: float = Field(default=0.90, ge=0.0, le=1.0)
    frame_texture_preservation: float = Field(default=0.80, ge=0.0, le=1.0)
    protect_metallic_hardware: bool = True

    lens_preset: LensPreset = LensPreset.ORIGINAL
    lens_hex: str | None = Field(default=None, pattern=HEX_PATTERN)
    lens_tint_intensity: float = Field(default=0.62, ge=0.0, le=1.0)
    lens_light_transmission: float = Field(default=0.32, ge=0.05, le=0.98)
    lens_reflection_preservation: float = Field(default=0.90, ge=0.0, le=1.0)

    keep_original_background: bool = True
    background_mode: StudioBackgroundMode = StudioBackgroundMode.PURE_WHITE
    custom_background_hex: str = Field(default="#FFFFFF", pattern=HEX_PATTERN)
    preserve_floor_shadow: float = Field(default=0.85, ge=0.0, le=1.0)

    def resolved_lens_hex(self) -> str | None:
        if self.lens_preset == LensPreset.ORIGINAL:
            return None
        if self.lens_hex:
            return self.lens_hex
        return LENS_PRESET_DEFAULTS[self.lens_preset][0]

    def resolved_background_hex(self) -> str | None:
        if self.keep_original_background:
            return None
        if self.background_mode == StudioBackgroundMode.PURE_WHITE:
            return "#FFFFFF"
        if self.background_mode == StudioBackgroundMode.PURE_BLACK:
            return "#000000"
        if self.background_mode == StudioBackgroundMode.NEUTRAL_GREY:
            return "#E5E5E7"
        if self.background_mode == StudioBackgroundMode.TRANSPARENT:
            return None
        return self.custom_background_hex


@dataclass
class VideoCalibrationProfile:
    """Global video-wide studio & material reference stats locked across all frames to prevent flicker."""

    width: int
    height: int
    fps: float
    frame_count: int
    bg_surface_small: np.ndarray  # (sh, sw, 3) float32 2D cyclorama background model
    bg_luma_mean: float
    frame_is_light_body: bool
    frame_l_p08: float
    frame_l_p55: float
    frame_l_p92: float
    frame_l_p99: float
    frame_sat_median: float
    has_distinct_dark_lenses: bool
    has_translucent_clear_lenses: bool


@dataclass
class VideoFrameMasks:
    product: np.ndarray  # uint8 [0..255]
    frame: np.ndarray  # uint8 [0..255]
    lenses: np.ndarray  # uint8 [0..255]
    protected_hardware: np.ndarray  # uint8 [0..255]
    floor_shadow: np.ndarray  # float32 [0..1] shadow strength


@dataclass
class VideoRecolorExecutionResult:
    media: RenderedMediaMetadata
    calibration: dict[str, Any]
    frame_telemetry: list[CompactFrameTelemetry] = field(default_factory=list)
    protected_mean_delta: float = 0.0
    frame_mean_shift: float = 0.0
    lens_mean_shift: float = 0.0
    warnings: list[str] = field(default_factory=list)


_CALIBRATION_CACHE: dict[tuple[str, int, int], VideoCalibrationProfile] = {}


def _fit_2d_cyclorama_background(rgb: np.ndarray, grid_size: tuple[int, int] = (48, 64)) -> np.ndarray:
    """Fit a smooth 2D studio background surface (linear + quadratic) from all 4 border margins.

    Accurately models both vertical cyclorama gradients AND horizontal lighting falloff/vignetting.
    """
    h, w = rgb.shape[:2]
    m_x = max(8, min(20, w // 24))
    m_y = max(8, min(20, h // 24))

    # Sample border pixels with normalized (x, y) coordinates in [-1, 1]
    ys_top = np.linspace(-1.0, -1.0 + 2.0 * m_y / h, 4)
    xs_all = np.linspace(-1.0, 1.0, 24)
    pts_xy: list[tuple[float, float]] = []
    pts_rgb: list[np.ndarray] = []

    def _sample_grid(y_coords: np.ndarray, x_coords: np.ndarray) -> None:
        for yn in y_coords:
            yi = int(np.clip(round((yn + 1.0) * 0.5 * (h - 1)), 0, h - 1))
            for xn in x_coords:
                xi = int(np.clip(round((xn + 1.0) * 0.5 * (w - 1)), 0, w - 1))
                pts_xy.append((float(xn), float(yn)))
                pts_rgb.append(rgb[yi, xi].astype(np.float32))

    _sample_grid(ys_top, xs_all)
    _sample_grid(np.linspace(1.0 - 2.0 * m_y / h, 1.0, 4), xs_all)
    ys_mid = np.linspace(-0.9, 0.9, 24)
    _sample_grid(ys_mid, np.linspace(-1.0, -1.0 + 2.0 * m_x / w, 3))
    _sample_grid(ys_mid, np.linspace(1.0 - 2.0 * m_x / w, 1.0, 3))

    xy = np.array(pts_xy, dtype=np.float32)
    vals = np.array(pts_rgb, dtype=np.float32)  # (N, 3)
    # Design matrix [1, x, y, x^2, x*y, y^2]
    A = np.column_stack([np.ones(xy.shape[0]), xy[:, 0], xy[:, 1], xy[:, 0] ** 2, xy[:, 0] * xy[:, 1], xy[:, 1] ** 2])
    # Robust 2-pass least squares (rejects any stray edge outlier)
    coeffs, _, _, _ = np.linalg.lstsq(A, vals, rcond=None)
    pred = A @ coeffs
    err = np.linalg.norm(vals - pred, axis=1)
    inliers = err <= max(6.0, float(np.percentile(err, 85)))
    if int(inliers.sum()) >= 12:
        coeffs, _, _, _ = np.linalg.lstsq(A[inliers], vals[inliers], rcond=None)

    gw, gh = grid_size
    gx = np.linspace(-1.0, 1.0, gw, dtype=np.float32)
    gy = np.linspace(-1.0, 1.0, gh, dtype=np.float32)
    xx, yy = np.meshgrid(gx, gy)
    G = np.column_stack([np.ones(xx.size), xx.ravel(), yy.ravel(), (xx ** 2).ravel(), (xx * yy).ravel(), (yy ** 2).ravel()])
    surf = (G @ coeffs).reshape(gh, gw, 3).astype(np.float32)
    return np.clip(surf, 0.0, 255.0)


def _segment_video_frame(
    rgb: np.ndarray,
    bg_surface_small: np.ndarray,
    *,
    protect_hardware: bool = True,
    calib: VideoCalibrationProfile | None = None,
) -> VideoFrameMasks:
    """Fast multi-scale ROI segmentation of eyewear foreground, lenses, protected hardware & floor shadow."""
    orig_h, orig_w = rgb.shape[:2]
    scale = min(1.0, 560.0 / float(max(orig_w, 1)))
    if scale < 0.99:
        w = max(64, int(round(orig_w * scale)))
        h = max(64, int(round(orig_h * scale)))
        rgb_s = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
    else:
        w, h = orig_w, orig_h
        rgb_s = rgb

    bg_f = cv2.resize(bg_surface_small, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    rgb_f = rgb_s.astype(np.float32)

    diff_vec = rgb_f - bg_f
    rgb_dist = np.linalg.norm(diff_vec, axis=2)

    luma = 0.299 * rgb_f[:, :, 0] + 0.587 * rgb_f[:, :, 1] + 0.114 * rgb_f[:, :, 2]
    bg_luma = 0.299 * bg_f[:, :, 0] + 0.587 * bg_f[:, :, 1] + 0.114 * bg_f[:, :, 2]
    luma_ratio = luma / np.maximum(15.0, bg_luma)

    norm_rgb = rgb_f / np.maximum(12.0, luma[:, :, None])
    norm_bg = bg_f / np.maximum(12.0, bg_luma[:, :, None])
    chroma_dev = np.linalg.norm(norm_rgb - norm_bg, axis=2) * 100.0

    gray = cv2.cvtColor(rgb_s, cv2.COLOR_RGB2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = cv2.magnitude(gx, gy)

    bg_mean_luma = float(bg_luma.mean())
    is_light_bg = bg_mean_luma > 165.0

    if is_light_bg:
        # Light studio cyclorama (IMG_1324 white wrap, IMG_1397 translucent pink):
        # 2D background surface cancels studio vignetting so white frames sit cleanly above bg_luma + 5.0
        bright_white_frame = (luma > bg_luma + 5.0)
        dark_solid = (luma_ratio < 0.68) | ((luma_ratio < 0.88) & (grad_mag > 13.0))
        tinted_body = (chroma_dev > 7.5) & (rgb_dist > 7.0)
        crisp_edge = (grad_mag > 18.0) & (rgb_dist > 6.5)
        core = bright_white_frame | dark_solid | tinted_body | crisp_edge
    else:
        # Medium/dark studio cyclorama (3D_foldable_black_2, brown-test-h264):
        # Strictly exclude soft floor contact shadow & ambient-occlusion lips beneath rims
        dark_solid = (luma_ratio < 0.25) | ((luma_ratio < 0.56) & (grad_mag > 17.0))
        bright_spec_or_metal = (luma > bg_luma + 16.0)
        tinted_body = (chroma_dev > 12.5) & (rgb_dist > 12.0)
        crisp_edge = (grad_mag > 24.0) & (rgb_dist > 12.0)
        core = dark_solid | bright_spec_or_metal | tinted_body | crisp_edge

    # Exclude 4px outer frame border to prevent border compression artifacts
    core[:4, :] = False
    core[-4:, :] = False
    core[:, :4] = False
    core[:, -4:] = False

    core_u8 = core.astype(np.uint8) * 255
    k3 = np.ones((3, 3), np.uint8)
    k5 = np.ones((5, 5), np.uint8)
    core_u8 = cv2.morphologyEx(core_u8, cv2.MORPH_OPEN, k3)
    # On white-frame-on-light-bg videos, bridge the narrow luminance crossover band along shaded temple sides
    has_bright_white = is_light_bg and int((luma > bg_luma + 6.0).sum()) > int(h * w * 0.004)
    if has_bright_white:
        k_bridge = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        core_u8 = cv2.morphologyEx(core_u8, cv2.MORPH_CLOSE, k_bridge)
    else:
        core_u8 = cv2.morphologyEx(core_u8, cv2.MORPH_CLOSE, k5)

    # Keep central studio foreground components (reject any stray corner/edge noise)
    min_comp_area = max(35, int(h * w * 0.0003))
    n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(core_u8, connectivity=8)
    product_u8 = np.zeros((h, w), dtype=np.uint8)
    for i in range(1, n_cc):
        area = int(stats[i, cv2.CC_STAT_AREA])
        bx = int(stats[i, cv2.CC_STAT_LEFT])
        by = int(stats[i, cv2.CC_STAT_TOP])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        touches_border = (bx <= 5 or by <= 5 or (bx + bw) >= w - 5 or (by + bh) >= h - 5)
        if area >= min_comp_area and not (touches_border and area < int(h * w * 0.08)):
            product_u8[labels == i] = 255

    # Inspect enclosed holes carefully: NEVER blindly fill empty background gaps behind temples!
    inv = cv2.bitwise_not(product_u8)
    flood = inv.copy()
    ff_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
    for sx, sy in [(0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)]:
        cv2.floodFill(flood, ff_mask, (sx, sy), 128)
    raw_holes = (flood == 255).astype(np.uint8) * 255

    # Classify enclosed holes: only keep genuine lens interior holes (NOT open empty background between temple & rim!)
    # On dark-lens videos, actual lenses are ALREADY inside product_u8 (or darker than bg_luma * 0.85).
    # On light-bg clear-lens videos (IMG_1397), genuine clear lens panes sit lower/compact inside rims & have
    # slightly different tone/reflection or compact oval circularity, whereas the temple-to-rim gap is open bg.
    valid_lens_holes = np.zeros((h, w), dtype=np.uint8)
    small_pinholes = np.zeros((h, w), dtype=np.uint8)
    prod_area_raw = max(1, int((product_u8 > 127).sum()))
    n_h, lh, sh, ch_cent = cv2.connectedComponentsWithStats(raw_holes, connectivity=8)

    # Bounding box of product to distinguish front-rim lens ovals from upper rear-temple loops
    pys, pxs = np.where(product_u8 > 127)
    prod_y0 = int(pys.min()) if pys.size else 0
    prod_y1 = int(pys.max()) if pys.size else h - 1
    prod_h = max(1, prod_y1 - prod_y0)

    clear_hole_candidates: list[tuple[float, int]] = []
    for i in range(1, n_h):
        area = int(sh[i, cv2.CC_STAT_AREA])
        if area < max(25, int(prod_area_raw * 0.008)):
            # Tiny 1-20px interior reflection pinholes inside frame/lenses -> fill seamlessly
            small_pinholes[lh == i] = 255
            continue
        hole_idx = lh == i
        hole_dist = float(rgb_dist[hole_idx].mean())
        hole_luma_ratio = float(luma_ratio[hole_idx].mean())
        # If the enclosed region is clearly darker than the background (e.g. tinted lens center missed by dark_solid) -> fill!
        if hole_luma_ratio < 0.85 and hole_dist > 14.0:
            valid_lens_holes[hole_idx] = 255
            continue
        # On light-background clear-lens glasses (IMG_1397), consider compact oval holes NOT sitting high in the temple loop
        if is_light_bg and (calib is None or calib.has_translucent_clear_lenses):
            bw = int(sh[i, cv2.CC_STAT_WIDTH])
            bh = int(sh[i, cv2.CC_STAT_HEIGHT])
            fill_r = area / float(max(1, bw * bh))
            cy_rel = (float(ch_cent[i][1]) - prod_y0) / float(prod_h)
            # Clear lenses in eyewear sit in the front oval apertures (high ovality fill_r >= 0.56, cy_rel >= 0.16)
            if fill_r >= 0.56 and cy_rel >= 0.16 and area <= int(prod_area_raw * 0.40):
                clear_hole_candidates.append((fill_r * area, i))

    # At most 2 clear lens apertures (left + right lens); prevents temple-gap triangles from being treated as a 3rd lens!
    clear_hole_candidates.sort(reverse=True)
    for _, idx_h in clear_hole_candidates[:2]:
        valid_lens_holes[lh == idx_h] = 255

    product_filled = cv2.bitwise_or(cv2.bitwise_or(product_u8, small_pinholes), valid_lens_holes)

    # Smooth floor shadow map strictly outside the solid product silhouette AND within proximity of the product base
    # (prevents distant cyclorama cove curvature bends from showing as grey smudges on pure white backgrounds)
    luma_drop = bg_luma - luma
    shadow_gate = np.clip((luma_drop - 7.5) / 10.0, 0.0, 1.0)
    shadow_raw = np.clip((1.0 - luma_ratio) * 1.25, 0.0, 0.90) * shadow_gate
    shadow_raw = np.where(product_filled > 127, 0.0, shadow_raw).astype(np.float32)
    # Build soft floor-proximity mask around/below the product silhouette
    if pys.size > 0:
        prox_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(19, (w // 12) | 1), max(19, (h // 14) | 1)))
        prox_zone = cv2.dilate(product_filled, prox_k, iterations=2).astype(np.float32) * (1.0 / 255.0)
        # Taper shadow cleanly above the upper third of the glasses so studio cove horizon stays spotless
        yy_grid = np.linspace(0, h - 1, h, dtype=np.float32)[:, None]
        y_gate = np.clip((yy_grid - (prod_y0 + 0.12 * prod_h)) / max(12.0, 0.18 * prod_h), 0.0, 1.0)
        prox_zone = cv2.GaussianBlur(prox_zone * y_gate, (21, 21), 6.0)
        shadow_raw *= prox_zone
    floor_shadow_s = cv2.GaussianBlur(shadow_raw, (7, 7), 1.5)

    hsv = cv2.cvtColor(rgb_s, cv2.COLOR_RGB2HSV)
    prod_bool = product_filled > 127
    prod_area = max(1, int(prod_bool.sum()))

    # 1. Protected metallic hardware (silver hinges, mid-temple bands, 3 rivets, white logos, gold hinges)
    protected_u8 = np.zeros((h, w), dtype=np.uint8)
    if protect_hardware and prod_area > 80:
        is_light_frame = calib.frame_is_light_body if calib is not None else (float(np.median(hsv[:, :, 2][prod_bool])) > 160.0)
        if not is_light_frame:
            bright_metal = prod_bool & (hsv[:, :, 2] > 148) & (hsv[:, :, 1] < 65) & (luma > bg_luma + 18.0)
            bm_u8 = cv2.dilate(bright_metal.astype(np.uint8) * 255, k3, iterations=1)
            n_m, lm, sm, _ = cv2.connectedComponentsWithStats(bm_u8, connectivity=8)
            for i in range(1, n_m):
                area = int(sm[i, cv2.CC_STAT_AREA])
                if 3 <= area <= int(prod_area * 0.035):
                    protected_u8[lm == i] = 255
        gold_metal = (
            prod_bool
            & (hsv[:, :, 0] >= 12)
            & (hsv[:, :, 0] <= 34)
            & (hsv[:, :, 1] >= 75)
            & (hsv[:, :, 2] >= 135)
        )
        gm_u8 = gold_metal.astype(np.uint8) * 255
        n_g, lg, sg, _ = cv2.connectedComponentsWithStats(gm_u8, connectivity=8)
        for i in range(1, n_g):
            area = int(sg[i, cv2.CC_STAT_AREA])
            if 4 <= area <= int(prod_area * 0.03):
                protected_u8[lg == i] = 255

    # 2. Optical lens aperture detection
    lens_u8 = valid_lens_holes.copy()

    # 2b. Bimodal dark sunglasses lenses inside light/white frames (IMG_1324)
    has_dark_lenses = calib.has_distinct_dark_lenses if calib is not None else False
    if has_dark_lenses and int((lens_u8 > 127).sum()) < int(prod_area * 0.03):
        dark_cand = (prod_bool & (hsv[:, :, 2] < 110) & (protected_u8 == 0)).astype(np.uint8) * 255
        dark_cand = cv2.morphologyEx(dark_cand, cv2.MORPH_OPEN, k3)
        n_d, ld, sd, cd_cent = cv2.connectedComponentsWithStats(dark_cand, connectivity=8)
        dark_lens_cands: list[tuple[int, int]] = []
        for i in range(1, n_d):
            area = int(sd[i, cv2.CC_STAT_AREA])
            bw = int(sd[i, cv2.CC_STAT_WIDTH])
            bh = int(sd[i, cv2.CC_STAT_HEIGHT])
            fill_ratio = area / float(max(1, bw * bh))
            aspect = bw / float(max(1, bh))
            cy_rel = (float(cd_cent[i][1]) - prod_y0) / float(prod_h)
            # Exclude elongated black rubber temple tips (aspect > 2.4 or high up at rear cy_rel < 0.25)
            if area >= max(80, int(prod_area * 0.03)) and fill_ratio >= 0.45 and 0.45 <= aspect <= 2.35 and cy_rel >= 0.22:
                dark_lens_cands.append((area, i))
        dark_lens_cands.sort(reverse=True)
        for _, idx_d in dark_lens_cands[:2]:
            lens_u8[ld == idx_d] = 255

    # 2c. Smooth translucent/dark lenses inside dark frames (3D_foldable_black_2, brown-test-h264)
    # Run BOTH when lens_u8 is empty AND to expand partial dark-lens holes into their full smooth glass pane!
    if not is_light_bg and not has_dark_lenses:
        smooth_int = (prod_bool & (grad_mag < 15.0) & (protected_u8 == 0)).astype(np.uint8) * 255
        # Remove tiny 1px speckles and find thick oval lens panes inside rim contours
        ek_sz = max(7, (w // 48) | 1)
        erode_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ek_sz, ek_sz))
        seeds = cv2.erode(smooth_int, erode_k, iterations=1)
        # Union with any already-detected valid dark lens holes so top+bottom halves merge seamlessly
        combined_seeds = cv2.bitwise_or(seeds, valid_lens_holes)
        n_s, ls, ss, cs_cent = cv2.connectedComponentsWithStats(combined_seeds, connectivity=8)
        candidates: list[tuple[int, int]] = []
        for i in range(1, n_s):
            area = int(ss[i, cv2.CC_STAT_AREA])
            bw = int(ss[i, cv2.CC_STAT_WIDTH])
            bh = int(ss[i, cv2.CC_STAT_HEIGHT])
            aspect = bw / float(max(1, bh))
            if area >= max(50, int(prod_area * 0.015)) and 0.40 <= aspect <= 2.5:
                candidates.append((area, i))
        candidates.sort(reverse=True)
        # Geodesic expansion inside smooth_int bounded by the crisp rim gradient wall
        n_sm, l_sm, _, _ = cv2.connectedComponentsWithStats(smooth_int, connectivity=8)
        for _, idx_s in candidates[:2]:
            seed_mask = (ls == idx_s).astype(np.uint8) * 255
            # Grow seed within smooth_int up to rim boundary (2 gentle dilations inside smooth_int)
            grown = seed_mask.copy()
            for _ in range(3):
                grown = cv2.bitwise_and(cv2.dilate(grown, k5, iterations=1), smooth_int)
            grown = cv2.bitwise_or(grown, seed_mask)
            # Also capture any adjacent smooth_int component overlapped strongly by this seed if compact
            overlap_labels = np.unique(l_sm[seed_mask > 127])
            for ol in overlap_labels:
                if ol == 0:
                    continue
                comp_m = (l_sm == ol).astype(np.uint8) * 255
                comp_area = int((comp_m > 127).sum())
                if comp_area <= int(prod_area * 0.32):
                    grown = cv2.bitwise_or(grown, comp_m)
            lens_u8 = cv2.bitwise_or(lens_u8, grown)

    excl = cv2.bitwise_or(lens_u8, protected_u8)
    frame_u8 = cv2.bitwise_and(product_filled, cv2.bitwise_not(excl))

    if (w, h) != (orig_w, orig_h):
        product_filled = cv2.resize(product_filled, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        frame_u8 = cv2.resize(frame_u8, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        lens_u8 = cv2.resize(lens_u8, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        protected_u8 = cv2.resize(protected_u8, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
        floor_shadow = cv2.resize(floor_shadow_s, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
    else:
        floor_shadow = floor_shadow_s

    return VideoFrameMasks(
        product=product_filled,
        frame=frame_u8,
        lenses=lens_u8,
        protected_hardware=protected_u8,
        floor_shadow=floor_shadow,
    )


def calibrate_source_video(video_path: Path, sample_count: int = 5) -> VideoCalibrationProfile:
    """Inspect sampled frames across the video to lock 2D background & material luminance stats (cached)."""
    if not video_path.is_file():
        raise BuilderError(
            BuilderErrorCode.MISSING_PRODUCT_ASSETS,
            f"Source video file not found: {video_path}",
            http_status=404,
        )
    st = video_path.stat()
    cache_key = (str(video_path.resolve()), st.st_mtime_ns, st.st_size)
    if cache_key in _CALIBRATION_CACHE:
        return _CALIBRATION_CACHE[cache_key]

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise BuilderError(
            BuilderErrorCode.MISSING_PRODUCT_ASSETS,
            f"Failed to open source video: {video_path}",
            http_status=422,
        )
    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
        frame_count = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        indices = sorted({int(round(i * (frame_count - 1) / max(1, sample_count - 1))) for i in range(sample_count)})

        bg_samples: list[np.ndarray] = []
        frame_l_vals: list[np.ndarray] = []
        frame_s_vals: list[np.ndarray] = []
        prod_v_vals: list[np.ndarray] = []

        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, bgr = cap.read()
            if not ok or bgr is None:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            bg_surf = _fit_2d_cyclorama_background(rgb)
            bg_samples.append(bg_surf)
            masks = _segment_video_frame(rgb, bg_surf, protect_hardware=True, calib=None)
            prod_idx = masks.product > 127
            frame_idx = masks.frame > 127
            if int(prod_idx.sum()) > 50:
                hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
                prod_v_vals.append(hsv[:, :, 2][prod_idx][::6])
            if int(frame_idx.sum()) > 50:
                lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
                hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
                frame_l_vals.append(lab[:, :, 0][frame_idx][::6])
                frame_s_vals.append(hsv[:, :, 1][frame_idx][::6])
    finally:
        cap.release()

    if not bg_samples:
        raise BuilderError(
            BuilderErrorCode.MISSING_PRODUCT_ASSETS,
            f"Source video '{video_path.name}' yielded zero readable frames.",
            http_status=422,
        )

    bg_median = np.median(np.stack(bg_samples, axis=0), axis=0).astype(np.float32)
    bg_luma_mean = float((0.299 * bg_median[:, :, 0] + 0.587 * bg_median[:, :, 1] + 0.114 * bg_median[:, :, 2]).mean())

    if frame_l_vals:
        all_l = np.concatenate(frame_l_vals).astype(np.float32)
        all_s = np.concatenate(frame_s_vals).astype(np.float32)
        p08, p55, p92, p99 = [float(x) for x in np.percentile(all_l, [8, 55, 92, 99])]
        sat_med = float(np.median(all_s))
    else:
        p08, p55, p92, p99, sat_med = 20.0, 90.0, 190.0, 235.0, 20.0

    has_dark_lenses = False
    if prod_v_vals:
        all_v = np.concatenate(prod_v_vals).astype(np.float32)
        light_frac = float((all_v > 180).mean())
        dark_frac = float((all_v < 105).mean())
        has_dark_lenses = light_frac > 0.28 and dark_frac > 0.14

    has_clear_lenses = (bg_luma_mean > 165.0) and (not has_dark_lenses) and (sat_med > 16.0)

    prof = VideoCalibrationProfile(
        width=width,
        height=height,
        fps=round(fps, 3),
        frame_count=frame_count,
        bg_surface_small=bg_median,
        bg_luma_mean=round(bg_luma_mean, 2),
        frame_is_light_body=(p55 > 165.0),
        frame_l_p08=round(p08, 2),
        frame_l_p55=round(p55, 2),
        frame_l_p92=round(p92, 2),
        frame_l_p99=round(p99, 2),
        frame_sat_median=round(sat_med, 2),
        has_distinct_dark_lenses=has_dark_lenses,
        has_translucent_clear_lenses=has_clear_lenses,
    )
    if len(_CALIBRATION_CACHE) > 24:
        _CALIBRATION_CACHE.clear()
    _CALIBRATION_CACHE[cache_key] = prof
    return prof


def _apply_video_frame_recolor(
    rgb: np.ndarray,
    masks: VideoFrameMasks,
    cfg: VideoRecolorConfig,
    calib: VideoCalibrationProfile,
) -> tuple[np.ndarray, float, float, float]:
    """Apply specular-preserving albedo lifting + optical lens tint + shadow-preserving studio background."""
    h, w = rgb.shape[:2]
    out_rgb = rgb.astype(np.float32).copy()
    orig_f = rgb.astype(np.float32)

    # 1. Material-preserving Frame & Temple recolouring
    frame_shift = 0.0
    if cfg.frame_enabled and cfg.frame_hex:
        clean_frame = cv2.bitwise_and(masks.frame, cv2.bitwise_not(masks.protected_hardware))
        ys, xs = np.where(clean_frame > 10)
        if ys.size > 0:
            pad = 6
            x0, x1 = max(0, int(xs.min()) - pad), min(w, int(xs.max()) + 1 + pad)
            y0, y1 = max(0, int(ys.min()) - pad), min(h, int(ys.max()) + 1 + pad)

            roi_rgb = rgb[y0:y1, x0:x1]
            roi_mask = clean_frame[y0:y1, x0:x1]
            roi_prot = masks.protected_hardware[y0:y1, x0:x1]

            soft_a = cv2.GaussianBlur(roi_mask.astype(np.float32) * (1.0 / 255.0), (3, 3), 0.6)
            soft_a = np.where(roi_prot > 10, 0.0, soft_a)

            lab = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
            l_chan = lab[:, :, 0]
            l_smooth = cv2.GaussianBlur(l_chan, (7, 7), 1.5)
            micro_tex = (l_chan - l_smooth) * cfg.frame_texture_preservation

            t_rgb = hex_to_rgb(cfg.frame_hex)
            t_lab = cv2.cvtColor(np.array([[[*t_rgb]]], dtype=np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)[0, 0]

            l_lo = calib.frame_l_p08
            l_hi = max(l_lo + 22.0, calib.frame_l_p92)
            l_pk = max(l_hi + 10.0, calib.frame_l_p99)

            diffuse_norm = np.clip((l_smooth - l_lo) / max(18.0, l_hi - l_lo), 0.0, 1.25)
            spec_w = np.clip((l_chan - l_hi) / max(12.0, l_pk - l_hi + 8.0), 0.0, 1.0) * cfg.frame_specular_preservation

            target_l = float(t_lab[0])
            new_l = target_l * (0.34 + 0.80 * (diffuse_norm ** 0.85)) + micro_tex
            spec_target_l = np.maximum(l_chan, 225.0)
            new_l = new_l * (1.0 - spec_w) + spec_target_l * spec_w
            new_l = np.clip(new_l, 0.0, 255.0)

            chroma_gain = (1.0 - spec_w * 0.88) * np.clip(0.32 + 0.68 * diffuse_norm, 0.25, 1.0)
            new_a = 128.0 + (float(t_lab[1]) - 128.0) * chroma_gain
            new_b = 128.0 + (float(t_lab[2]) - 128.0) * chroma_gain

            rec_lab = np.stack([new_l, new_a, new_b], axis=2).astype(np.uint8)
            rec_rgb = cv2.cvtColor(rec_lab, cv2.COLOR_LAB2RGB).astype(np.float32)

            a3 = soft_a[:, :, None]
            blended = out_rgb[y0:y1, x0:x1] * (1.0 - a3) + rec_rgb * a3
            out_rgb[y0:y1, x0:x1] = blended

            active = roi_mask > 127
            if np.any(active):
                frame_shift = float(np.abs(blended[active] - roi_rgb.astype(np.float32)[active]).mean())

    # 2. Optical Lens Tinting
    lens_shift = 0.0
    lens_hex = cfg.resolved_lens_hex()
    if cfg.lens_preset != LensPreset.ORIGINAL and lens_hex:
        clean_lens = cv2.bitwise_and(masks.lenses, cv2.bitwise_not(masks.protected_hardware))
        ys, xs = np.where(clean_lens > 10)
        if ys.size > 0:
            pad = 4
            x0, x1 = max(0, int(xs.min()) - pad), min(w, int(xs.max()) + 1 + pad)
            y0, y1 = max(0, int(ys.min()) - pad), min(h, int(ys.max()) + 1 + pad)

            roi_src = out_rgb[y0:y1, x0:x1] / 255.0
            roi_m = clean_lens[y0:y1, x0:x1]
            soft_a = cv2.GaussianBlur(roi_m.astype(np.float32) * (1.0 / 255.0), (3, 3), 0.5)
            soft_a = np.where(masks.protected_hardware[y0:y1, x0:x1] > 10, 0.0, soft_a)

            src_lum = 0.299 * roi_src[:, :, 0] + 0.587 * roi_src[:, :, 1] + 0.114 * roi_src[:, :, 2]
            smooth_lum = cv2.GaussianBlur(src_lum, (15, 15), 4.0)
            refl_excess = np.clip((src_lum - smooth_lum) * 2.5, 0.0, 1.0)
            refl_layer = np.clip(roi_src * refl_excess[:, :, None], 0.0, 1.0) * cfg.lens_reflection_preservation

            tint_rgb = np.array(hex_to_rgb(lens_hex), dtype=np.float32) / 255.0
            vlt = float(np.clip(cfg.lens_light_transmission, 0.05, 0.98))
            intensity = float(cfg.lens_tint_intensity)

            bg_ref = np.array([0.85, 0.85, 0.85], dtype=np.float32) if not cfg.keep_original_background else (calib.bg_surface_small.mean(axis=(0, 1)) / 255.0)
            behind = np.maximum(roi_src, bg_ref[None, None, :] * 0.42)
            optical_density = (1.0 - vlt) * (0.55 + 0.75 * intensity)
            absorb = np.clip(1.0 - (0.35 + 0.65 * tint_rgb), 0.05, 0.98)
            trans = np.exp(-optical_density * (0.85 + 2.4 * absorb))
            opt_rgb = behind * trans[None, None, :]
            opt_rgb = opt_rgb * (1.0 - 0.30 * intensity) + tint_rgb[None, None, :] * (0.32 * intensity + 0.22 * vlt)
            opt_rgb = np.clip(opt_rgb + refl_layer, 0.0, 1.0) * 255.0

            a3 = soft_a[:, :, None]
            blended_l = out_rgb[y0:y1, x0:x1] * (1.0 - a3) + opt_rgb * a3
            out_rgb[y0:y1, x0:x1] = blended_l
            active = roi_m > 127
            if np.any(active):
                lens_shift = float(np.abs(blended_l[active] - orig_f[y0:y1, x0:x1][active]).mean())

    # 3. Studio Background Replacement (preserving real ray-traced contact shadow!)
    out_alpha = np.full((h, w), 255, dtype=np.uint8)
    if not cfg.keep_original_background:
        prod_soft = cv2.GaussianBlur(masks.product.astype(np.float32) * (1.0 / 255.0), (3, 3), 0.6)
        if cfg.background_mode == StudioBackgroundMode.TRANSPARENT:
            sh_a = masks.floor_shadow * cfg.preserve_floor_shadow * 0.45
            comb_a = np.clip(prod_soft + sh_a * (1.0 - prod_soft), 0.0, 1.0)
            shadow_col = np.array([22.0, 22.0, 24.0], dtype=np.float32)[None, None, :]
            out_rgb = out_rgb * prod_soft[:, :, None] + shadow_col * (1.0 - prod_soft[:, :, None])
            out_alpha = np.clip(comb_a * 255.0 + 0.5, 0, 255).astype(np.uint8)
        else:
            bg_hex = cfg.resolved_background_hex() or "#FFFFFF"
            bg_c = np.array(hex_to_rgb(bg_hex), dtype=np.float32)[None, None, :]
            shadow_atten = 1.0 - (masks.floor_shadow * cfg.preserve_floor_shadow)
            bg_layer = np.clip(bg_c * shadow_atten[:, :, None], 0.0, 255.0)
            out_rgb = out_rgb * prod_soft[:, :, None] + bg_layer * (1.0 - prod_soft[:, :, None])

    # Strictly restore protected metallic hardware pixels (guarantee 0.0 delta)
    prot_idx = masks.protected_hardware > 127
    if np.any(prot_idx):
        out_rgb[prot_idx] = orig_f[prot_idx]
        prot_delta = float(np.abs(out_rgb[prot_idx] - orig_f[prot_idx]).mean())
    else:
        prot_delta = 0.0

    out_rgba = np.empty((h, w, 4), dtype=np.uint8)
    out_rgba[:, :, :3] = np.clip(out_rgb + 0.5, 0, 255).astype(np.uint8)
    out_rgba[:, :, 3] = out_alpha
    return out_rgba, prot_delta, frame_shift, lens_shift


def render_video_mask_overlay(rgb: np.ndarray, masks: VideoFrameMasks) -> np.ndarray:
    """Create visual diagnostic overlay showing frame (blue), lenses (emerald), protected hardware (gold), shadow (amber)."""
    overlay = rgb.astype(np.float32).copy()
    palette = [
        (masks.frame > 127, np.array([59.0, 130.0, 246.0], dtype=np.float32), 0.50),
        (masks.lenses > 127, np.array([16.0, 185.0, 129.0], dtype=np.float32), 0.55),
        (masks.protected_hardware > 127, np.array([250.0, 204.0, 21.0], dtype=np.float32), 0.78),
        (masks.floor_shadow > 0.08, np.array([245.0, 158.0, 11.0], dtype=np.float32), 0.30),
    ]
    for cond, col, alpha in palette:
        if np.any(cond):
            overlay[cond] = overlay[cond] * (1.0 - alpha) + col * alpha
    rgba = np.empty((rgb.shape[0], rgb.shape[1], 4), dtype=np.uint8)
    rgba[:, :, :3] = np.clip(overlay + 0.5, 0, 255).astype(np.uint8)
    rgba[:, :, 3] = 255
    return rgba


def preview_recolored_video_frame(
    video_path: Path,
    config: VideoRecolorConfig,
    *,
    progress: float = 0.0,
    max_width: int = 960,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Fast single-frame Before/After + Component Mask preview at any video timestamp progress in [0, 1]."""
    calib = calibrate_source_video(video_path, sample_count=5)
    target_idx = int(round(max(0.0, min(1.0, progress)) * max(0, calib.frame_count - 1)))

    cap = cv2.VideoCapture(str(video_path))
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)
        ok, bgr = cap.read()
        if not ok or bgr is None:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, bgr = cap.read()
        if not ok or bgr is None:
            raise BuilderError(BuilderErrorCode.MISSING_PRODUCT_ASSETS, "Could not decode preview frame from video.", http_status=422)
    finally:
        cap.release()

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    masks = _segment_video_frame(rgb, calib.bg_surface_small, protect_hardware=config.protect_metallic_hardware, calib=calib)
    recolored_rgba, prot_delta, frame_shift, lens_shift = _apply_video_frame_recolor(rgb, masks, config, calib)
    orig_rgba = np.dstack([rgb, np.full(rgb.shape[:2], 255, dtype=np.uint8)])
    mask_overlay_rgba = render_video_mask_overlay(rgb, masks)

    h, w = rgb.shape[:2]
    if w > max_width:
        scale = max_width / float(w)
        nw = max_width - (max_width % 2)
        nh = max(2, int(round(h * scale)))
        nh -= nh % 2
        recolored_rgba = cv2.resize(recolored_rgba, (nw, nh), interpolation=cv2.INTER_AREA)
        orig_rgba = cv2.resize(orig_rgba, (nw, nh), interpolation=cv2.INTER_AREA)
        mask_overlay_rgba = cv2.resize(mask_overlay_rgba, (nw, nh), interpolation=cv2.INTER_AREA)

    stats = {
        "frame_index": target_idx,
        "total_frames": calib.frame_count,
        "source_width": calib.width,
        "source_height": calib.height,
        "fps": calib.fps,
        "protected_pixels": int((masks.protected_hardware > 127).sum()),
        "lens_pixels": int((masks.lenses > 127).sum()),
        "frame_pixels": int((masks.frame > 127).sum()),
        "protected_mean_delta": round(prot_delta, 4),
        "frame_mean_shift": round(frame_shift, 2),
        "lens_mean_shift": round(lens_shift, 2),
    }
    return recolored_rgba, orig_rgba, mask_overlay_rgba, stats


def render_recolored_source_video(
    *,
    video_path: Path,
    config: VideoRecolorConfig,
    output_dir: Path,
    basename: str,
    output_format: OutputFormat = OutputFormat.MP4_H264,
    max_output_long_side: int | None = None,
    ffmpeg_bin: str = "ffmpeg",
    ffprobe_bin: str = "ffprobe",
    review_frame_max_width: int = 640,
    on_progress: Callable[[int, int, str], None] | None = None,
    is_cancelled: Callable[[], bool] | None = None,
) -> VideoRecolorExecutionResult:
    """Bounded-memory streaming recolour & optional studio-background replacement on an authentic source video."""
    t_start = time.monotonic()
    if not config.keep_original_background and config.background_mode == StudioBackgroundMode.TRANSPARENT and output_format == OutputFormat.MP4_H264:
        raise BuilderError(
            BuilderErrorCode.UNSUPPORTED_TRANSPARENCY_FORMAT,
            "Transparent background requires 'webm_alpha' or 'png_sequence', not H.264 MP4.",
            http_status=422,
        )

    calib = calibrate_source_video(video_path, sample_count=5)
    out_w, out_h = calib.width, calib.height
    if max_output_long_side and max(out_w, out_h) > max_output_long_side:
        scale = max_output_long_side / float(max(out_w, out_h))
        out_w = max(2, int(round(out_w * scale)))
        out_h = max(2, int(round(out_h * scale)))
    out_w -= out_w % 2
    out_h -= out_h % 2

    fps_int = 24 if abs(calib.fps - 24.0) < 2.0 else (60 if calib.fps > 45.0 else 30)
    review_dir = output_dir / f"{basename}_review_frames"
    telemetry: list[CompactFrameTelemetry] = []
    prot_deltas: list[float] = []
    frame_shifts: list[float] = []
    lens_shifts: list[float] = []

    def _stream_frames():
        cap = cv2.VideoCapture(str(video_path))
        idx = 0
        try:
            while True:
                if is_cancelled is not None and is_cancelled():
                    raise RuntimeError("Video recolour render cancelled by operator.")
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    break
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                masks = _segment_video_frame(
                    rgb,
                    calib.bg_surface_small,
                    protect_hardware=config.protect_metallic_hardware,
                    calib=calib,
                )
                recolored_rgba, p_delta, f_shift, l_shift = _apply_video_frame_recolor(rgb, masks, config, calib)
                prot_deltas.append(p_delta)
                frame_shifts.append(f_shift)
                lens_shifts.append(l_shift)

                if (recolored_rgba.shape[1], recolored_rgba.shape[0]) != (out_w, out_h):
                    recolored_rgba = cv2.resize(recolored_rgba, (out_w, out_h), interpolation=cv2.INTER_AREA)

                luma_mean = float(
                    0.299 * recolored_rgba[:, :, 0].mean()
                    + 0.587 * recolored_rgba[:, :, 1].mean()
                    + 0.114 * recolored_rgba[:, :, 2].mean()
                )
                telemetry.append(
                    CompactFrameTelemetry(
                        frame_index=idx,
                        primary_asset_id=video_path.stem,
                        view_angle="source_video_frame",
                        verifiable_against_source=True,
                        luma_mean=round(luma_mean, 4),
                        fg_bbox=None,
                        aspect_ratio=None,
                    )
                )
                idx += 1
                if on_progress is not None:
                    on_progress(idx, calib.frame_count, "recoloring_source_video")
                yield recolored_rgba
                del rgb, bgr, masks, recolored_rgba
        finally:
            cap.release()

    output_spec = OutputSpec(
        resolution=ResolutionPreset.PRODUCTION_1080P,
        fps=fps_int,
        duration_seconds=round(calib.frame_count / float(max(1.0, calib.fps)), 2),
        format=output_format,
        mode=RenderMode.PRODUCTION,
    )

    try:
        media = encode_frames(
            _stream_frames(),
            output_dir=output_dir,
            basename=basename,
            width=out_w,
            height=out_h,
            output_spec=output_spec,
            source_max_width=calib.width,
            source_max_height=calib.height,
            usable_source_width=calib.width,
            usable_source_height=calib.height,
            ffmpeg_bin=ffmpeg_bin,
            ffprobe_bin=ffprobe_bin,
            save_review_frames_dir=review_dir,
            review_frame_max_width=review_frame_max_width,
        )
    finally:
        gc.collect()

    limitations = [
        "Source-video recolouring mode: camera trajectory, 3D geometry, and lighting angle are inherited directly from the original video.",
    ]
    if not config.keep_original_background:
        limitations.append("Studio background replaced while transferring original floor shadow attenuation; inspect edge transitions before commercial approval.")

    media = media.model_copy(
        update={
            "reconstruction_level": "source_video_recolor",
            "mechanical_motion_mode": "authentic_source_video_preserved",
            "rendering_limitations": limitations,
            "render_duration_seconds": round(time.monotonic() - t_start, 3),
            "peak_rss_mb": _current_peak_rss_mb(),
        }
    )

    return VideoRecolorExecutionResult(
        media=media,
        calibration={
            "source_width": calib.width,
            "source_height": calib.height,
            "source_fps": calib.fps,
            "source_frames": calib.frame_count,
            "bg_luma_mean": calib.bg_luma_mean,
            "frame_is_light_body": calib.frame_is_light_body,
            "has_distinct_dark_lenses": calib.has_distinct_dark_lenses,
            "has_translucent_clear_lenses": calib.has_translucent_clear_lenses,
        },
        frame_telemetry=telemetry,
        protected_mean_delta=round(float(np.mean(prot_deltas)) if prot_deltas else 0.0, 4),
        frame_mean_shift=round(float(np.mean(frame_shifts)) if frame_shifts else 0.0, 2),
        lens_mean_shift=round(float(np.mean(lens_shifts)) if lens_shifts else 0.0, 2),
        warnings=limitations,
    )
