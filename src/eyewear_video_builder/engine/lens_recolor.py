"""Physically-informed Optical Lens Colour Customisation Engine (Section 08)."""

from __future__ import annotations

import cv2
import numpy as np

from eyewear_video_builder.engine.temple_recolor import hex_to_rgb
from eyewear_video_builder.models.components import PROTECTED_COMPONENTS, EyewearComponent
from eyewear_video_builder.models.customization import (
    LENS_PRESET_DEFAULTS,
    LensColorConfig,
    LensPreset,
    SingleLensColor,
)


def _apply_optical_lens_tint(
    rgba: np.ndarray,
    lens_mask: np.ndarray,
    exclusion_mask: np.ndarray,
    spec: SingleLensColor,
    studio_bg_rgb: tuple[int, int, int],
) -> np.ndarray:
    """Apply Beer-Lambert optical transmission + specular reflection preservation to one lens."""
    if spec.preset == LensPreset.ORIGINAL:
        return rgba

    target_hex = spec.resolved_hex()
    if not target_hex:
        return rgba

    clean_mask = cv2.bitwise_and(lens_mask, cv2.bitwise_not(exclusion_mask))
    if int((clean_mask > 10).sum()) == 0:
        return rgba

    # Respect exact frame boundary with tight anti-aliased edge
    soft_alpha = cv2.GaussianBlur(clean_mask.astype(np.float32) / 255.0, (3, 3), 0.5)
    soft_alpha = np.where(exclusion_mask > 10, 0.0, soft_alpha)
    ys, xs = np.where(soft_alpha > 0.05)
    if ys.size == 0:
        return rgba

    h, w = rgba.shape[:2]
    y_min, y_max = int(ys.min()), int(ys.max())
    lens_h = max(1, y_max - y_min)

    # Resolve defaults when preset selected with zero tint_intensity explicitly untouched
    _, default_intensity, default_vlt = LENS_PRESET_DEFAULTS[spec.preset]
    intensity = spec.tint_intensity if spec.tint_intensity > 0.0 else default_intensity
    vlt_top = float(np.clip(spec.light_transmission, 0.05, 0.98))

    # Vertical coordinate [0..1] inside this lens for optional optical gradient
    y_grid = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    y_norm = np.clip((y_grid - (y_min / float(h))) / max(1e-4, lens_h / float(h)), 0.0, 1.0)

    top_rgb = np.array(hex_to_rgb(target_hex), dtype=np.float32) / 255.0
    if spec.gradient_enabled:
        bottom_hex = spec.gradient_bottom_hex or "#F7F9FB"
        bottom_rgb = np.array(hex_to_rgb(bottom_hex), dtype=np.float32) / 255.0
        vlt_bot = float(np.clip(spec.gradient_bottom_transmission, 0.05, 0.98))
        # Smooth optical gradient transition centered on gradient_split
        g = np.clip((y_norm - (spec.gradient_split - 0.25)) / 0.55, 0.0, 1.0)
        g = g * g * (3.0 - 2.0 * g)  # smoothstep
        tint_rgb_map = top_rgb[None, None, :] * (1.0 - g[:, :, None]) + bottom_rgb[None, None, :] * g[:, :, None]
        vlt_map = vlt_top * (1.0 - g) + vlt_bot * g
        intensity_map = intensity * (1.0 - 0.65 * g)
    else:
        tint_rgb_map = np.broadcast_to(top_rgb[None, None, :], (h, 1, 3))
        vlt_map = np.full((h, 1), vlt_top, dtype=np.float32)
        intensity_map = np.full((h, 1), intensity, dtype=np.float32)

    src_rgb = rgba[:, :, :3].astype(np.float32) / 255.0
    src_alpha = rgba[:, :, 3].astype(np.float32) / 255.0

    # Extract environmental reflection layer from original lens (bright local highlights above lens curvature base)
    src_lum = 0.299 * src_rgb[:, :, 0] + 0.587 * src_rgb[:, :, 1] + 0.114 * src_rgb[:, :, 2]
    local_smooth = cv2.GaussianBlur(src_lum, (21, 21), 6.0)
    lens_vals = src_lum[soft_alpha > 0.2]
    p85 = float(np.percentile(lens_vals, 85)) if lens_vals.size > 0 else 0.78
    refl_excess = np.clip((src_lum - np.maximum(local_smooth, p85 * 0.92)) * 2.4, 0.0, 1.0)
    reflection_layer = np.clip(src_rgb * refl_excess[:, :, None], 0.0, 1.0) * spec.reflection_preservation

    # Preserve subtle curvature shading from original lens surface
    curv_mean = max(0.15, float(np.median(lens_vals))) if lens_vals.size > 0 else 0.6
    curvature_factor = np.clip(local_smooth / curv_mean, 0.78, 1.18)[:, :, None]

    # Beer-Lambert optical absorption model:
    # Transmitted light = bg_or_behind * exp(-absorption_coeff * optical_density)
    # Optical density increases with (1 - VLT) and tint_intensity.
    optical_density = np.clip((1.0 - vlt_map) * (0.55 + 0.75 * intensity_map), 0.02, 1.6)[:, :, None]
    # Colour absorption vector (high transmittance at tint wavelengths, higher absorption at complementary wavelengths)
    absorb_vec = np.clip(1.0 - (0.35 + 0.65 * tint_rgb_map), 0.05, 0.98)
    transmittance_rgb = np.exp(-optical_density * (0.9 + 2.6 * absorb_vec))

    # Behind-lens transmitted light blends original source transmission with current studio background
    bg_norm = np.array(studio_bg_rgb, dtype=np.float32) / 255.0
    behind_light = src_rgb * 0.55 + bg_norm[None, None, :] * 0.45

    # Optically filtered colour + Fresnel environmental reflection
    optical_rgb = behind_light * transmittance_rgb * curvature_factor
    # Subtle glass tint body scatter for coloured tints
    optical_rgb = optical_rgb * (1.0 - 0.18 * intensity_map[:, :, None]) + (
        tint_rgb_map * vlt_map[:, :, None] * 0.28 * intensity_map[:, :, None]
    )
    optical_rgb = np.clip(optical_rgb + reflection_layer, 0.0, 1.0)

    # Update lens opacity physically: clearer lenses are more transparent (lower alpha when composited onto studio bg)
    # Preserve full alpha on specular reflections so reflections remain crisp even on clear lenses!
    phys_opacity = np.clip(1.0 - (vlt_map * 0.62) + refl_excess * 0.55, 0.24, 0.98)

    out = rgba.copy()
    m3 = soft_alpha[:, :, None]
    blended_rgb = src_rgb * (1.0 - m3) + optical_rgb * m3
    blended_alpha = src_alpha * (1.0 - soft_alpha) + np.maximum(src_alpha * 0.25, phys_opacity) * soft_alpha

    out[:, :, :3] = np.clip(np.round(blended_rgb * 255.0), 0, 255).astype(np.uint8)
    out[:, :, 3] = np.clip(np.round(blended_alpha * 255.0), 0, 255).astype(np.uint8)
    return out


def apply_lens_recoloring(
    rgba: np.ndarray,
    masks: dict[EyewearComponent, np.ndarray],
    config: LensColorConfig,
    *,
    studio_bg_rgb: tuple[int, int, int] = (255, 255, 255),
) -> np.ndarray:
    """Non-destructively apply optical lens customisation without touching frame, temples, or markings."""
    left_spec = config.effective_left()
    right_spec = config.effective_right()
    if left_spec.preset == LensPreset.ORIGINAL and right_spec.preset == LensPreset.ORIGINAL:
        return rgba.copy()

    h, w = rgba.shape[:2]
    exclusion = np.zeros((h, w), dtype=np.uint8)
    never_touch = set(PROTECTED_COMPONENTS) | {
        EyewearComponent.FRONT_FRAME,
        EyewearComponent.BRIDGE,
        EyewearComponent.LEFT_TEMPLE,
        EyewearComponent.RIGHT_TEMPLE,
        EyewearComponent.TEMPLE_TIPS,
    }
    for comp in never_touch:
        if comp in masks:
            exclusion = cv2.bitwise_or(exclusion, masks[comp])

    out = rgba.copy()
    if left_spec.preset != LensPreset.ORIGINAL:
        left_mask = masks.get(EyewearComponent.LEFT_LENS, np.zeros((h, w), dtype=np.uint8))
        out = _apply_optical_lens_tint(out, left_mask, exclusion, left_spec, studio_bg_rgb)

    if right_spec.preset != LensPreset.ORIGINAL:
        right_mask = masks.get(EyewearComponent.RIGHT_LENS, np.zeros((h, w), dtype=np.uint8))
        out = _apply_optical_lens_tint(out, right_mask, exclusion, right_spec, studio_bg_rgb)

    return out
