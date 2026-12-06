"""Material-preserving Temple Colour Customisation Engine (Section 07)."""

from __future__ import annotations

import cv2
import numpy as np

from eyewear_video_builder.models.components import (
    PROTECTED_COMPONENTS,
    EyewearComponent,
    MaterialSurfaceType,
)
from eyewear_video_builder.models.customization import (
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
        # Metallic surfaces keep broad Fresnel highlight ramps and high dynamic contrast
        return (min(1.0, specular_preservation * 1.05), 0.55, min(1.0, texture_preservation * 0.95))
    if effective == "brushed_metal":
        return (min(1.0, specular_preservation * 0.92), 0.62, min(1.0, texture_preservation * 1.05))
    if effective == "matte_acetate":
        return (specular_preservation * 0.65, 0.78, min(1.0, texture_preservation * 0.95))
    # glossy_acetate / default: preserve crisp white specular glare + bevel shading while honoring target diffuse tone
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

    # Strictly remove protected regions (hinges, logos, engravings, lenses, front frame)
    clean_mask = cv2.bitwise_and(region_mask, cv2.bitwise_not(exclusion_mask))
    if int((clean_mask > 10).sum()) == 0:
        return rgba

    # Anti-aliased soft alpha strictly inside clean mask boundaries
    soft_alpha = cv2.GaussianBlur(clean_mask.astype(np.float32) / 255.0, (3, 3), 0.6)
    soft_alpha = np.where(exclusion_mask > 10, 0.0, soft_alpha)
    soft_alpha = np.where(rgba[:, :, 3] < 10, 0.0, soft_alpha)

    active = soft_alpha > 0.01
    if not np.any(active):
        return rgba

    rgb = rgba[:, :, :3]
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    l_chan = lab[:, :, 0]
    a_chan = lab[:, :, 1]
    b_chan = lab[:, :, 2]

    target_rgb = hex_to_rgb(spec.hex_code)
    target_lab = _rgb_to_lab_pixel(target_rgb)

    spec_w, lum_blend, tex_w = _resolve_material_params(
        spec.material_mode,
        detected_material,
        spec.specular_preservation,
        spec.texture_preservation,
    )

    # Decompose original luminance into low-frequency 3D shading + high-frequency micro-texture + specular glare
    active_l = l_chan[active]
    l_median = float(np.median(active_l))
    l_p92 = float(np.percentile(active_l, 92))
    l_p98 = float(np.percentile(active_l, 98))

    # Micro-texture / grain signal
    l_smooth = cv2.GaussianBlur(l_chan, (7, 7), 1.6)
    micro_detail = (l_chan - l_smooth) * tex_w

    # Specular highlight mask (bright glossy reflections stay neutral/white rather than muddy tinted)
    spec_thresh = max(175.0, l_p92)
    spec_denom = max(12.0, min(255.0, l_p98) - spec_thresh + 10.0)
    spec_strength = np.clip((l_chan - spec_thresh) / spec_denom, 0.0, 1.0) * spec_w

    # Relative shading ratio preserves bevel curvature, contact occlusion, and directional studio lighting
    denom = max(20.0, l_median)
    shading_ratio = np.clip(l_smooth / denom, 0.25, 2.2)

    # Shift base diffuse luminance toward target L while keeping original shading geometry & dynamic range
    blended_base_l = l_median * (1.0 - lum_blend) + target_lab[0] * lum_blend
    new_l = blended_base_l * shading_ratio + micro_detail
    # Re-inject specular highlight luminance so glossy acetate/metal keeps realistic specular gleam
    new_l = new_l * (1.0 - spec_strength) + l_chan * spec_strength
    new_l = np.clip(new_l, 0.0, 255.0)

    # Chromaticity: apply target a*, b* attenuated on pure specular highlights (physical Fresnel reflection)
    chroma_damp = 1.0 - (spec_strength * 0.85)
    new_a = 128.0 + (target_lab[1] - 128.0) * chroma_damp
    new_b = 128.0 + (target_lab[2] - 128.0) * chroma_damp

    recolored_lab = np.stack([new_l, new_a, new_b], axis=2).astype(np.uint8)
    recolored_rgb = cv2.cvtColor(recolored_lab, cv2.COLOR_LAB2RGB).astype(np.float32)

    out = rgba.copy()
    alpha3 = soft_alpha[:, :, None]
    blended = rgb.astype(np.float32) * (1.0 - alpha3) + recolored_rgb * alpha3
    out[:, :, :3] = np.clip(np.round(blended), 0, 255).astype(np.uint8)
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
        left_mask = masks.get(EyewearComponent.LEFT_TEMPLE, np.zeros((h, w), dtype=np.uint8))
        out = _recolor_single_region(out, left_mask, exclusion, left_spec, left_material)

    if right_spec.enabled and right_spec.hex_code:
        right_mask = masks.get(EyewearComponent.RIGHT_TEMPLE, np.zeros((h, w), dtype=np.uint8))
        out = _recolor_single_region(out, right_mask, exclusion, right_spec, right_material)

    return out
