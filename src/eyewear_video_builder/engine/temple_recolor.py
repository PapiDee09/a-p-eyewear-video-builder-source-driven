"""Material-preserving Frame, Bridge, Temple & Temple-Tip Colour Customisation Engine (Section 06)."""

from __future__ import annotations

import cv2
import numpy as np

from eyewear_video_builder.models.components import (
    PROTECTED_COMPONENTS,
    EyewearComponent,
    MaterialSurfaceType,
)
from eyewear_video_builder.models.customization import (
    FrameColorConfig,
    SingleTempleColor,
    TempleColorConfig,
    TempleMaterialMode,
)


def hex_to_rgb(hex_code: str) -> tuple[int, int, int]:
    s = hex_code.lstrip("#")
    return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))


def _rgb_to_lab_pixel(rgb: tuple[int, int, int]) -> np.ndarray:
    px = np.array([[[rgb[0], rgb[1], rgb[2]]]], dtype=np.uint8)
    return cv2.cvtColor(px, cv2.COLOR_RGB2LAB).astype(np.float32)[0, 0]


def _resolve_material_params(
    mode: TempleMaterialMode,
    detected: MaterialSurfaceType,
    specular_preservation: float,
    texture_preservation: float,
) -> tuple[float, float, float]:
    """Return (specular_weight, luminance_blend, micro_texture_weight) preserving material physics."""
    effective = mode.value if mode != TempleMaterialMode.AUTO else detected.value
    if effective == "polished_metal":
        return (min(1.0, specular_preservation * 1.05), 0.55, min(1.0, texture_preservation * 0.95))
    if effective == "brushed_metal":
        return (min(1.0, specular_preservation * 0.92), 0.62, min(1.0, texture_preservation * 1.05))
    if effective == "matte_acetate":
        return (specular_preservation * 0.65, 0.78, min(1.0, texture_preservation * 0.95))
    # glossy_acetate / default
    return (min(1.0, specular_preservation * 1.0), 0.74, texture_preservation)


def _recolor_single_region(
    rgba: np.ndarray,
    region_mask: np.ndarray,
    exclusion_mask: np.ndarray,
    spec: SingleTempleColor,
    detected_material: MaterialSurfaceType,
) -> np.ndarray:
    if not spec.enabled or not spec.hex_code:
        return rgba

    # Strictly remove excluded & protected regions
    clean_mask = cv2.bitwise_and(region_mask, cv2.bitwise_not(exclusion_mask))
    ys, xs = np.where(clean_mask > 10)
    if ys.size == 0:
        return rgba

    # Operate inside tight bounding-box ROI for speed and bounded memory
    h, w = rgba.shape[:2]
    pad = 8
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(w, int(xs.max()) + 1 + pad)
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(h, int(ys.max()) + 1 + pad)

    roi_rgba = rgba[y0:y1, x0:x1]
    roi_clean = clean_mask[y0:y1, x0:x1]
    roi_excl = exclusion_mask[y0:y1, x0:x1]

    soft_alpha = cv2.GaussianBlur(roi_clean.astype(np.float32) * (1.0 / 255.0), (3, 3), 0.6)
    soft_alpha = np.where(roi_excl > 10, 0.0, soft_alpha)
    soft_alpha = np.where(roi_rgba[:, :, 3] < 10, 0.0, soft_alpha)

    active = soft_alpha > 0.01
    if not np.any(active):
        return rgba

    rgb = roi_rgba[:, :, :3]
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    l_chan = lab[:, :, 0]

    target_rgb = hex_to_rgb(spec.hex_code)
    target_lab = _rgb_to_lab_pixel(target_rgb)

    spec_w, lum_blend, tex_w = _resolve_material_params(
        spec.material_mode,
        detected_material,
        spec.specular_preservation,
        spec.texture_preservation,
    )

    active_l = l_chan[active]
    l_median = float(np.median(active_l))
    l_p92 = float(np.percentile(active_l, 92))
    l_p98 = float(np.percentile(active_l, 98))

    l_smooth = cv2.GaussianBlur(l_chan, (7, 7), 1.6)
    micro_detail = (l_chan - l_smooth) * tex_w

    spec_thresh = max(175.0, l_p92)
    spec_denom = max(12.0, min(255.0, l_p98) - spec_thresh + 10.0)
    spec_strength = np.clip((l_chan - spec_thresh) / spec_denom, 0.0, 1.0) * spec_w

    denom = max(20.0, l_median)
    shading_ratio = np.clip(l_smooth / denom, 0.25, 2.2)

    blended_base_l = l_median * (1.0 - lum_blend) + target_lab[0] * lum_blend
    new_l = blended_base_l * shading_ratio + micro_detail
    new_l = new_l * (1.0 - spec_strength) + l_chan * spec_strength
    new_l = np.clip(new_l, 0.0, 255.0)

    chroma_damp = 1.0 - (spec_strength * 0.85)
    new_a = 128.0 + (target_lab[1] - 128.0) * chroma_damp
    new_b = 128.0 + (target_lab[2] - 128.0) * chroma_damp

    recolored_lab = np.stack([new_l, new_a, new_b], axis=2).astype(np.uint8)
    recolored_rgb = cv2.cvtColor(recolored_lab, cv2.COLOR_LAB2RGB).astype(np.float32)

    out = rgba.copy()
    alpha3 = soft_alpha[:, :, None]
    blended = rgb.astype(np.float32) * (1.0 - alpha3) + recolored_rgb * alpha3
    out[y0:y1, x0:x1, :3] = np.clip(np.round(blended), 0, 255).astype(np.uint8)
    return out


def apply_frame_recoloring(
    rgba: np.ndarray,
    masks: dict[EyewearComponent, np.ndarray],
    config: FrameColorConfig,
    *,
    frame_material: MaterialSurfaceType = MaterialSurfaceType.GLOSSY_ACETATE,
    bridge_material: MaterialSurfaceType = MaterialSurfaceType.GLOSSY_ACETATE,
    tips_material: MaterialSurfaceType = MaterialSurfaceType.GLOSSY_ACETATE,
) -> np.ndarray:
    """Non-destructively recolour front frame, bridge, and/or temple tips without touching other components."""
    front_spec = config.front_frame
    bridge_spec = config.effective_bridge()
    tips_spec = config.temple_tips
    if not (front_spec.enabled or bridge_spec.enabled or tips_spec.enabled):
        return rgba.copy()

    h, w = rgba.shape[:2]
    base_protected = np.zeros((h, w), dtype=np.uint8)
    for comp in set(PROTECTED_COMPONENTS) | {EyewearComponent.LEFT_LENS, EyewearComponent.RIGHT_LENS}:
        if comp in masks:
            base_protected = cv2.bitwise_or(base_protected, masks[comp])

    out = rgba.copy()

    if front_spec.enabled and front_spec.hex_code:
        excl = base_protected.copy()
        for other in (
            EyewearComponent.BRIDGE,
            EyewearComponent.LEFT_TEMPLE,
            EyewearComponent.RIGHT_TEMPLE,
            EyewearComponent.TEMPLE_TIPS,
        ):
            if other in masks:
                excl = cv2.bitwise_or(excl, masks[other])
        front_mask = masks.get(EyewearComponent.FRONT_FRAME, np.zeros((h, w), dtype=np.uint8))
        out = _recolor_single_region(out, front_mask, excl, front_spec, frame_material)

    if bridge_spec.enabled and bridge_spec.hex_code:
        excl = base_protected.copy()
        for other in (
            EyewearComponent.FRONT_FRAME,
            EyewearComponent.LEFT_TEMPLE,
            EyewearComponent.RIGHT_TEMPLE,
            EyewearComponent.TEMPLE_TIPS,
        ):
            if other in masks:
                excl = cv2.bitwise_or(excl, masks[other])
        bridge_mask = masks.get(EyewearComponent.BRIDGE, np.zeros((h, w), dtype=np.uint8))
        out = _recolor_single_region(out, bridge_mask, excl, bridge_spec, bridge_material)

    if tips_spec.enabled and tips_spec.hex_code:
        excl = base_protected.copy()
        for other in (
            EyewearComponent.FRONT_FRAME,
            EyewearComponent.BRIDGE,
            EyewearComponent.LEFT_TEMPLE,
            EyewearComponent.RIGHT_TEMPLE,
        ):
            if other in masks:
                excl = cv2.bitwise_or(excl, masks[other])
        tips_mask = masks.get(EyewearComponent.TEMPLE_TIPS, np.zeros((h, w), dtype=np.uint8))
        out = _recolor_single_region(out, tips_mask, excl, tips_spec, tips_material)

    return out


def apply_temple_recoloring(
    rgba: np.ndarray,
    masks: dict[EyewearComponent, np.ndarray],
    config: TempleColorConfig,
    *,
    left_material: MaterialSurfaceType = MaterialSurfaceType.GLOSSY_ACETATE,
    right_material: MaterialSurfaceType = MaterialSurfaceType.GLOSSY_ACETATE,
) -> np.ndarray:
    """Non-destructively recolour left and/or right temples while protecting hinges, logos, and frames."""
    left_spec = config.effective_left()
    right_spec = config.effective_right()
    if not left_spec.enabled and not right_spec.enabled:
        return rgba.copy()

    h, w = rgba.shape[:2]
    # Build strict exclusion mask covering every protected component + front frame + lenses + bridge
    exclusion = np.zeros((h, w), dtype=np.uint8)
    never_touch = set(PROTECTED_COMPONENTS) | {
        EyewearComponent.FRONT_FRAME,
        EyewearComponent.BRIDGE,
        EyewearComponent.LEFT_LENS,
        EyewearComponent.RIGHT_LENS,
    }
    for comp in never_touch:
        if comp in masks:
            exclusion = cv2.bitwise_or(exclusion, masks[comp])

    out = rgba.copy()
    if left_spec.enabled and left_spec.hex_code:
        left_excl = cv2.bitwise_or(exclusion, masks.get(EyewearComponent.RIGHT_TEMPLE, np.zeros((h, w), dtype=np.uint8)))
        left_mask = masks.get(EyewearComponent.LEFT_TEMPLE, np.zeros((h, w), dtype=np.uint8))
        out = _recolor_single_region(out, left_mask, left_excl, left_spec, left_material)

    if right_spec.enabled and right_spec.hex_code:
        right_excl = cv2.bitwise_or(exclusion, masks.get(EyewearComponent.LEFT_TEMPLE, np.zeros((h, w), dtype=np.uint8)))
        right_mask = masks.get(EyewearComponent.RIGHT_TEMPLE, np.zeros((h, w), dtype=np.uint8))
        out = _recolor_single_region(out, right_mask, right_excl, right_spec, right_material)

    return out
