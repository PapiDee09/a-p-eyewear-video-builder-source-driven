"""Studio Environment Compositor — bounded-memory ROI compositing, shadows & lighting (Sections 08, 12)."""

from __future__ import annotations

import math

import cv2
import numpy as np

from eyewear_video_builder.engine.temple_recolor import hex_to_rgb
from eyewear_video_builder.models.customization import (
    LightingMode,
    StudioEnvironmentConfig,
)


def _alpha_composite_roi(
    dst_rgba: np.ndarray,
    src_rgba: np.ndarray,
    dst_x: int,
    dst_y: int,
) -> None:
    """In-place Porter-Duff source-over compositing restricted strictly to the overlapping ROI.

    Avoids allocating full-canvas float32 buffers (critical for 4K / 8 GB RAM hardware).
    """
    dh, dw = dst_rgba.shape[:2]
    sh, sw = src_rgba.shape[:2]
    sx0 = max(0, -dst_x)
    sy0 = max(0, -dst_y)
    dx0 = max(0, dst_x)
    dy0 = max(0, dst_y)
    cw = min(sw - sx0, dw - dx0)
    ch = min(sh - sy0, dh - dy0)
    if cw <= 0 or ch <= 0:
        return

    src = src_rgba[sy0 : sy0 + ch, sx0 : sx0 + cw]
    dst = dst_rgba[dy0 : dy0 + ch, dx0 : dx0 + cw]

    sa = src[:, :, 3:4].astype(np.float32) * (1.0 / 255.0)
    inv_sa = 1.0 - sa
    da = dst[:, :, 3:4].astype(np.float32) * (1.0 / 255.0)
    out_a = sa + da * inv_sa

    # Fast path when destination is fully opaque (all non-transparent studio backgrounds)
    if int(dst[:, :, 3].min()) == 255:
        out_rgb = src[:, :, :3].astype(np.float32) * sa + dst[:, :, :3].astype(np.float32) * inv_sa
        dst[:, :, :3] = np.clip(out_rgb + 0.5, 0, 255).astype(np.uint8)
        return

    safe_a = np.maximum(out_a, 1e-6)
    out_rgb = (
        src[:, :, :3].astype(np.float32) * sa
        + dst[:, :, :3].astype(np.float32) * (da * inv_sa)
    ) / safe_a
    dst[:, :, :3] = np.clip(out_rgb + 0.5, 0, 255).astype(np.uint8)
    dst[:, :, 3:4] = np.clip(out_a * 255.0 + 0.5, 0, 255).astype(np.uint8)


def _apply_studio_lighting(fg_rgba: np.ndarray, studio: StudioEnvironmentConfig) -> np.ndarray:
    """Subtle physically grounded studio lighting using separable 1D broadcasts (low memory)."""
    if studio.lighting_intensity <= 0.001:
        return fg_rgba

    h, w = fg_rgba.shape[:2]
    if not np.any(fg_rgba[:, :, 3] > 15):
        return fg_rgba

    nx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    ny = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]

    if studio.lighting_mode == LightingMode.DIRECTIONAL:
        rad = math.radians(studio.lighting_angle_deg)
        grad = nx * math.cos(rad) + ny * math.sin(rad)
        gain = 1.0 + grad * (0.08 * studio.lighting_intensity)
    else:
        r2 = (nx * nx) * 0.45 + ((ny + 0.15) ** 2) * 0.55
        gain = 1.0 + (0.05 - 0.07 * np.clip(r2, 0.0, 1.5)) * studio.lighting_intensity

    out = fg_rgba.copy()
    rgb = fg_rgba[:, :, :3].astype(np.float32) * gain[:, :, None]
    out[:, :, :3] = np.clip(rgb + 0.5, 0, 255).astype(np.uint8)
    return out


def _composite_shadow_roi(
    canvas: np.ndarray,
    fg_bbox: tuple[int, int, int, int],
    intensity: float,
    *,
    floating_elevation: float = 0.0,
    is_dark_bg: bool = False,
) -> None:
    """Render soft studio contact/floating shadow via downscaled ROI blur (16x faster, tiny RAM)."""
    if intensity <= 0.005 or is_dark_bg:
        return

    canvas_h, canvas_w = canvas.shape[:2]
    x0, y0, bw, bh = fg_bbox
    cx = int(x0 + bw * 0.5)
    base_y = int(min(canvas_h - 4, y0 + bh + max(4, int(bh * (0.04 + floating_elevation * 0.16)))))
    rx = max(12, int(bw * (0.44 + floating_elevation * 0.08)))
    ry = max(4, int(bh * (0.055 + floating_elevation * 0.035)))
    sigma_x = max(3.0, bw * (0.045 + floating_elevation * 0.045))
    sigma_y = max(2.0, sigma_x * 0.4)

    pad_x = int(math.ceil(rx + sigma_x * 3.0))
    pad_y = int(math.ceil(ry + sigma_y * 3.0))
    roi_x0 = max(0, cx - pad_x)
    roi_x1 = min(canvas_w, cx + pad_x)
    roi_y0 = max(0, base_y - pad_y)
    roi_y1 = min(canvas_h, base_y + pad_y)
    rw = roi_x1 - roi_x0
    rh = roi_y1 - roi_y0
    if rw < 4 or rh < 4:
        return

    # Compute Gaussian shadow at 1/4 resolution inside tight ROI, then upsample smoothly
    ds = 4 if max(rw, rh) >= 240 else (2 if max(rw, rh) >= 120 else 1)
    sw = max(4, rw // ds)
    sh = max(4, rh // ds)
    mask_s = np.zeros((sh, sw), dtype=np.float32)
    scx = int(round((cx - roi_x0) / float(ds)))
    scy = int(round((base_y - roi_y0) / float(ds)))
    srx = max(1, int(round(rx / float(ds))))
    sry = max(1, int(round(ry / float(ds))))
    cv2.ellipse(mask_s, (scx, scy), (srx, sry), 0, 0, 360, 1.0, -1)
    mask_s = cv2.GaussianBlur(mask_s, (0, 0), sigmaX=max(1.0, sigma_x / ds), sigmaY=max(1.0, sigma_y / ds))
    max_val = float(mask_s.max())
    if max_val <= 1e-6:
        return
    mask_s *= 1.0 / max_val
    mask = cv2.resize(mask_s, (rw, rh), interpolation=cv2.INTER_LINEAR) if ds > 1 else mask_s

    eff = intensity * (1.0 - min(0.55, floating_elevation * 0.45)) * 0.45
    sa = np.clip(mask * eff, 0.0, 1.0)[:, :, None]
    dst = canvas[roi_y0:roi_y1, roi_x0:roi_x1]
    shadow_rgb = np.array([20.0, 22.0, 26.0], dtype=np.float32)[None, None, :]
    out_rgb = shadow_rgb * sa + dst[:, :, :3].astype(np.float32) * (1.0 - sa)
    dst[:, :, :3] = np.clip(out_rgb + 0.5, 0, 255).astype(np.uint8)


def _composite_tabletop_reflection_roi(
    canvas: np.ndarray,
    resized_fg: np.ndarray,
    paste_x: int,
    paste_y: int,
    fg_bbox: tuple[int, int, int, int],
    reflection_intensity: float,
) -> None:
    """Render subtle studio surface reflection strictly within its tight ROI below the eyewear."""
    if reflection_intensity <= 0.01:
        return

    canvas_h, canvas_w = canvas.shape[:2]
    x0, y0, bw, bh = fg_bbox
    bottom_y = y0 + bh
    refl_h = min(int(bh * 0.28), max(0, canvas_h - bottom_y - 2))
    if refl_h < 6:
        return

    # Extract bottom slice directly from resized_fg coordinates
    src_y1 = bottom_y - paste_y
    src_y0 = max(0, src_y1 - refl_h)
    src_x0 = max(0, x0 - paste_x)
    src_x1 = min(resized_fg.shape[1], x0 + bw - paste_x)
    src_y1 = min(resized_fg.shape[0], src_y1)
    if src_y1 <= src_y0 or src_x1 <= src_x0:
        return

    crop = resized_fg[src_y0:src_y1, src_x0:src_x1].copy()
    flipped = cv2.flip(crop, 0)
    fade = (np.linspace(1.0, 0.0, flipped.shape[0], dtype=np.float32) ** 1.8) * (reflection_intensity * 0.35)
    flipped[:, :, 3] = np.clip(flipped[:, :, 3].astype(np.float32) * fade[:, None] + 0.5, 0, 255).astype(np.uint8)
    flipped = cv2.GaussianBlur(flipped, (5, 5), 1.2)
    _alpha_composite_roi(canvas, flipped, paste_x + src_x0, bottom_y)


def composite_in_studio(
    product_rgba: np.ndarray,
    canvas_w: int,
    canvas_h: int,
    studio: StudioEnvironmentConfig,
    *,
    zoom: float = 1.0,
    pan_norm_x: float = 0.0,
    pan_norm_y: float = 0.0,
    rotation_deg: float = 0.0,
    floating_elevation: float = 0.0,
    product_opacity: float = 1.0,
    is_floating: bool = False,
) -> np.ndarray:
    """Place a source-preserved eyewear RGBA image cleanly into the studio environment."""
    alpha = product_rgba[:, :, 3]
    ys, xs = np.where(alpha > 16)
    bg_hex = studio.resolved_background_hex()
    is_transparent = bg_hex is None
    canvas = np.zeros((canvas_h, canvas_w, 4), dtype=np.uint8)
    is_dark_bg = False
    if bg_hex is not None:
        r, g, b = hex_to_rgb(bg_hex)
        canvas[:, :, 0] = r
        canvas[:, :, 1] = g
        canvas[:, :, 2] = b
        canvas[:, :, 3] = 255
        is_dark_bg = (0.299 * r + 0.587 * g + 0.114 * b) < 40.0

    if ys.size == 0:
        return canvas

    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    pad = 8
    x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
    x1, y1 = min(product_rgba.shape[1], x1 + pad), min(product_rgba.shape[0], y1 + pad)
    cropped = product_rgba[y0:y1, x0:x1]

    focal_scale = 1.0 + (studio.camera_focal_length_mm - 85.0) / 400.0
    effective_scale = (studio.product_scale * zoom * focal_scale) / max(0.5, studio.camera_distance)

    ch, cw = cropped.shape[:2]
    fit_ratio = min((canvas_w * 0.86) / max(1, cw), (canvas_h * 0.72) / max(1, ch))
    scale = max(0.05, fit_ratio * effective_scale)

    new_w = max(2, int(round(cw * scale)))
    new_h = max(2, int(round(ch * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LANCZOS4
    resized = cv2.resize(cropped, (new_w, new_h), interpolation=interp)

    if abs(rotation_deg) > 0.02:
        center = (new_w / 2.0, new_h / 2.0)
        rot_m = cv2.getRotationMatrix2D(center, rotation_deg, 1.0)
        cos_a, sin_a = abs(rot_m[0, 0]), abs(rot_m[0, 1])
        bound_w = int(round(new_h * sin_a + new_w * cos_a))
        bound_h = int(round(new_h * cos_a + new_w * sin_a))
        rot_m[0, 2] += (bound_w / 2.0) - center[0]
        rot_m[1, 2] += (bound_h / 2.0) - center[1]
        resized = cv2.warpAffine(
            resized,
            rot_m,
            (bound_w, bound_h),
            flags=cv2.INTER_LANCZOS4,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0, 0),
        )
        new_h, new_w = resized.shape[:2]

    resized = _apply_studio_lighting(resized, studio)
    if product_opacity < 0.999:
        resized = resized.copy()
        resized[:, :, 3] = np.clip(resized[:, :, 3].astype(np.float32) * product_opacity + 0.5, 0, 255).astype(
            np.uint8
        )

    center_x = int(round(canvas_w * (0.5 + studio.product_offset_x + pan_norm_x)))
    center_y = int(round(canvas_h * (0.5 + studio.product_offset_y + pan_norm_y - floating_elevation * 0.08)))
    paste_x = center_x - new_w // 2
    paste_y = center_y - new_h // 2

    # Compute placed foreground bbox directly from resized alpha without allocating a full canvas copy!
    rys, rxs = np.where(resized[:, :, 3] > 20)
    if rys.size > 0 and not is_transparent:
        fx0 = max(0, min(canvas_w - 1, paste_x + int(rxs.min())))
        fy0 = max(0, min(canvas_h - 1, paste_y + int(rys.min())))
        fx1 = max(fx0 + 1, min(canvas_w, paste_x + int(rxs.max()) + 1))
        fy1 = max(fy0 + 1, min(canvas_h, paste_y + int(rys.max()) + 1))
        fg_bbox = (fx0, fy0, fx1 - fx0, fy1 - fy0)
        shadow_int = studio.floating_shadow_intensity if is_floating else studio.contact_shadow_intensity
        _composite_shadow_roi(
            canvas,
            fg_bbox,
            shadow_int * product_opacity,
            floating_elevation=floating_elevation if is_floating else 0.0,
            is_dark_bg=is_dark_bg,
        )
        if not is_floating and studio.reflection_intensity > 0.01 and not is_dark_bg:
            _composite_tabletop_reflection_roi(
                canvas,
                resized,
                paste_x,
                paste_y,
                fg_bbox,
                studio.reflection_intensity * product_opacity,
            )

    _alpha_composite_roi(canvas, resized, paste_x, paste_y)
    return canvas
