"""Studio Environment Compositor — backgrounds, shadows, lighting & framing (Section 12)."""

from __future__ import annotations

import math

import cv2
import numpy as np

from eyewear_video_builder.engine.temple_recolor import hex_to_rgb
from eyewear_video_builder.models.customization import (
    LightingMode,
    StudioBackgroundMode,
    StudioEnvironmentConfig,
)


def _alpha_composite(dst_rgba: np.ndarray, src_rgba: np.ndarray) -> np.ndarray:
    """Porter-Duff source-over compositing on uint8 RGBA arrays of identical size."""
    sa = src_rgba[:, :, 3:4].astype(np.float32) / 255.0
    da = dst_rgba[:, :, 3:4].astype(np.float32) / 255.0
    out_a = sa + da * (1.0 - sa)
    safe_a = np.maximum(out_a, 1e-6)
    s_rgb = src_rgba[:, :, :3].astype(np.float32)
    d_rgb = dst_rgba[:, :, :3].astype(np.float32)
    out_rgb = (s_rgb * sa + d_rgb * da * (1.0 - sa)) / safe_a
    out = np.empty_like(dst_rgba)
    out[:, :, :3] = np.clip(np.round(out_rgb), 0, 255).astype(np.uint8)
    out[:, :, 3:4] = np.clip(np.round(out_a * 255.0), 0, 255).astype(np.uint8)
    return out


def _apply_studio_lighting(fg_rgba: np.ndarray, studio: StudioEnvironmentConfig) -> np.ndarray:
    """Subtle physically grounded studio lighting without shifting true product colour."""
    if studio.lighting_intensity <= 0.001:
        return fg_rgba

    h, w = fg_rgba.shape[:2]
    alpha = fg_rgba[:, :, 3]
    if int((alpha > 15).sum()) == 0:
        return fg_rgba

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = (xx / max(1.0, w - 1.0)) * 2.0 - 1.0
    ny = (yy / max(1.0, h - 1.0)) * 2.0 - 1.0

    if studio.lighting_mode == LightingMode.DIRECTIONAL:
        rad = math.radians(studio.lighting_angle_deg)
        grad = nx * math.cos(rad) + ny * math.sin(rad)
        # Keep true colour accurate: subtle luminance falloff +-8% max
        gain = 1.0 + grad * (0.08 * studio.lighting_intensity)
    else:
        # Soft overhead studio softbox: gentle center lift, minimal edge falloff
        r2 = nx * nx * 0.45 + (ny + 0.15) ** 2 * 0.55
        gain = 1.0 + (0.05 - 0.07 * np.clip(r2, 0.0, 1.5)) * studio.lighting_intensity

    out = fg_rgba.copy()
    rgb = fg_rgba[:, :, :3].astype(np.float32) * gain[:, :, None]
    out[:, :, :3] = np.clip(np.round(rgb), 0, 255).astype(np.uint8)
    return out


def _render_shadow_layer(
    canvas_w: int,
    canvas_h: int,
    fg_bbox: tuple[int, int, int, int],
    intensity: float,
    *,
    floating_elevation: float = 0.0,
    is_dark_bg: bool = False,
) -> np.ndarray:
    """Generate soft studio contact or floating product shadow strictly beneath the eyewear."""
    layer = np.zeros((canvas_h, canvas_w, 4), dtype=np.uint8)
    if intensity <= 0.005 or is_dark_bg:
        return layer

    x0, y0, bw, bh = fg_bbox
    cx = int(x0 + bw * 0.5)
    base_y = int(min(canvas_h - 4, y0 + bh + max(4, int(bh * (0.04 + floating_elevation * 0.16)))))
    rx = max(12, int(bw * (0.44 + floating_elevation * 0.08)))
    ry = max(4, int(bh * (0.055 + floating_elevation * 0.035)))

    mask = np.zeros((canvas_h, canvas_w), dtype=np.float32)
    cv2.ellipse(mask, (cx, base_y), (rx, ry), 0, 0, 360, 1.0, -1)
    sigma = max(3.0, bw * (0.045 + floating_elevation * 0.045))
    mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=sigma, sigmaY=max(2.0, sigma * 0.4))
    max_val = float(mask.max())
    if max_val > 1e-6:
        mask = mask / max_val

    # Neutral dark grey studio shadow, attenuated gracefully as floating height rises
    eff = intensity * (1.0 - min(0.55, floating_elevation * 0.45)) * 0.45
    layer[:, :, 0] = 20
    layer[:, :, 1] = 22
    layer[:, :, 2] = 26
    layer[:, :, 3] = np.clip(np.round(mask * eff * 255.0), 0, 255).astype(np.uint8)
    return layer


def _render_tabletop_reflection(
    placed_fg: np.ndarray,
    fg_bbox: tuple[int, int, int, int],
    reflection_intensity: float,
) -> np.ndarray:
    """Create a subtle studio surface reflection directly below the eyewear."""
    h, w = placed_fg.shape[:2]
    layer = np.zeros((h, w, 4), dtype=np.uint8)
    if reflection_intensity <= 0.01:
        return layer

    x0, y0, bw, bh = fg_bbox
    bottom_y = y0 + bh
    refl_h = min(int(bh * 0.28), max(0, h - bottom_y - 2))
    if refl_h < 6:
        return layer

    crop = placed_fg[max(0, bottom_y - refl_h) : bottom_y, x0 : x0 + bw].copy()
    flipped = cv2.flip(crop, 0)
    # Soft vertical fade-out
    fade = np.linspace(1.0, 0.0, flipped.shape[0], dtype=np.float32) ** 1.8
    fade *= reflection_intensity * 0.35
    flipped[:, :, 3] = np.clip(
        np.round(flipped[:, :, 3].astype(np.float32) * fade[:, None]),
        0,
        255,
    ).astype(np.uint8)
    flipped = cv2.GaussianBlur(flipped, (5, 5), 1.2)
    dest_y1 = min(h, bottom_y + flipped.shape[0])
    layer[bottom_y:dest_y1, x0 : x0 + bw] = flipped[: dest_y1 - bottom_y]
    return layer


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
    # Crop tightly around foreground to maintain consistent framing & scale
    alpha = product_rgba[:, :, 3]
    ys, xs = np.where(alpha > 16)
    if ys.size == 0:
        bg_hex = studio.resolved_background_hex()
        canvas = np.zeros((canvas_h, canvas_w, 4), dtype=np.uint8)
        if bg_hex is not None:
            r, g, b = hex_to_rgb(bg_hex)
            canvas[:, :, :3] = (r, g, b)
            canvas[:, :, 3] = 255
        return canvas

    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    pad = 8
    x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
    x1, y1 = min(product_rgba.shape[1], x1 + pad), min(product_rgba.shape[0], y1 + pad)
    cropped = product_rgba[y0:y1, x0:x1]

    # Focal length subtly influences apparent scale relative to 85mm studio portrait lens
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
        resized[:, :, 3] = np.clip(np.round(resized[:, :, 3].astype(np.float32) * product_opacity), 0, 255).astype(
            np.uint8
        )

    # Create studio background
    canvas = np.zeros((canvas_h, canvas_w, 4), dtype=np.uint8)
    bg_hex = studio.resolved_background_hex()
    is_transparent = bg_hex is None
    is_dark_bg = False
    if bg_hex is not None:
        r, g, b = hex_to_rgb(bg_hex)
        canvas[:, :, 0] = r
        canvas[:, :, 1] = g
        canvas[:, :, 2] = b
        canvas[:, :, 3] = 255
        is_dark_bg = (0.299 * r + 0.587 * g + 0.114 * b) < 40.0

    # Place product on canvas with pan & studio offsets
    center_x = int(round(canvas_w * (0.5 + studio.product_offset_x + pan_norm_x)))
    center_y = int(round(canvas_h * (0.5 + studio.product_offset_y + pan_norm_y - floating_elevation * 0.08)))
    paste_x = center_x - new_w // 2
    paste_y = center_y - new_h // 2

    placed_fg = np.zeros((canvas_h, canvas_w, 4), dtype=np.uint8)
    src_x0 = max(0, -paste_x)
    src_y0 = max(0, -paste_y)
    dst_x0 = max(0, paste_x)
    dst_y0 = max(0, paste_y)
    copy_w = min(new_w - src_x0, canvas_w - dst_x0)
    copy_h = min(new_h - src_y0, canvas_h - dst_y0)
    if copy_w > 0 and copy_h > 0:
        placed_fg[dst_y0 : dst_y0 + copy_h, dst_x0 : dst_x0 + copy_w] = resized[
            src_y0 : src_y0 + copy_h, src_x0 : src_x0 + copy_w
        ]

    fg_ys, fg_xs = np.where(placed_fg[:, :, 3] > 20)
    if fg_ys.size > 0 and not is_transparent:
        fg_bbox = (
            int(fg_xs.min()),
            int(fg_ys.min()),
            int(fg_xs.max() - fg_xs.min() + 1),
            int(fg_ys.max() - fg_ys.min() + 1),
        )
        shadow_int = studio.floating_shadow_intensity if is_floating else studio.contact_shadow_intensity
        shadow = _render_shadow_layer(
            canvas_w,
            canvas_h,
            fg_bbox,
            shadow_int * product_opacity,
            floating_elevation=floating_elevation if is_floating else 0.0,
            is_dark_bg=is_dark_bg,
        )
        canvas = _alpha_composite(canvas, shadow)
        if not is_floating and studio.reflection_intensity > 0.01 and not is_dark_bg:
            refl = _render_tabletop_reflection(placed_fg, fg_bbox, studio.reflection_intensity * product_opacity)
            canvas = _alpha_composite(canvas, refl)

    canvas = _alpha_composite(canvas, placed_fg)
    return canvas
