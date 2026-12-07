"""Eyewear Component Intelligence — segmentation, masking, material estimation & refinement (Section 05)."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from eyewear_video_builder.errors import BuilderError, BuilderErrorCode
from eyewear_video_builder.models.catalog import SourceAsset, ViewAngle
from eyewear_video_builder.models.components import (
    PROTECTED_COMPONENTS,
    ComponentMaskBundle,
    ComponentRegionInfo,
    EyewearComponent,
    MaterialSurfaceType,
)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_rgba_image(path: Path) -> np.ndarray:
    """Load an image as uint8 RGBA (H, W, 4). Extracts clean foreground alpha if opaque studio shot."""
    with Image.open(path) as img:
        rgba = np.array(img.convert("RGBA"), dtype=np.uint8)
    alpha = rgba[:, :, 3]
    # If image has meaningful transparency already, preserve it as authoritative
    if int(np.min(alpha)) < 245 and int(np.max(alpha)) > 10:
        return rgba

    # Otherwise extract foreground mask against uniform studio border colour
    rgb = rgba[:, :, :3].astype(np.float32)
    h, w = rgb.shape[:2]
    border = np.concatenate(
        [rgb[0, :, :], rgb[-1, :, :], rgb[:, 0, :], rgb[:, -1, :]],
        axis=0,
    )
    bg_color = np.median(border, axis=0)
    dist = np.linalg.norm(rgb - bg_color[None, None, :], axis=2)

    # Flood-fill connected background from all 4 corners to avoid punching out clear/white lenses
    bg_candidate = (dist < 18.0).astype(np.uint8)
    flood = bg_candidate.copy()
    ff_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
    for sx, sy in [(0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)]:
        if flood[sy, sx] == 1:
            cv2.floodFill(flood, ff_mask, (sx, sy), 2)
    is_bg = flood == 2
    fg_alpha = np.where(is_bg, 0, 255).astype(np.uint8)
    # Soft anti-aliased transition strictly on 1px boundary
    fg_alpha = cv2.GaussianBlur(fg_alpha, (3, 3), 0.5)
    rgba[:, :, 3] = fg_alpha
    return rgba


def _bbox_from_mask(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    ys, xs = np.where(mask > 127)
    if ys.size == 0:
        return None
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    return (x0, y0, x1 - x0 + 1, y1 - y0 + 1)


def _estimate_material(rgba: np.ndarray, mask: np.ndarray, component: EyewearComponent) -> MaterialSurfaceType:
    if component in (EyewearComponent.LEFT_LENS, EyewearComponent.RIGHT_LENS):
        return MaterialSurfaceType.OPTICAL_GLASS
    idx = mask > 127
    if int(idx.sum()) < 25:
        return MaterialSurfaceType.UNKNOWN
    rgb = rgba[:, :, :3][idx].astype(np.float32)
    hsv = cv2.cvtColor(rgb.reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_RGB2HSV).reshape(-1, 3)
    sat_mean = float(hsv[:, 1].mean())
    val = hsv[:, 2].astype(np.float32)
    val_std = float(val.std())
    hi_spec_ratio = float((val > 220).mean())
    if sat_mean < 45 and val_std > 42 and hi_spec_ratio > 0.08:
        return MaterialSurfaceType.POLISHED_METAL
    if sat_mean < 50 and val_std > 25:
        return MaterialSurfaceType.BRUSHED_METAL
    if hi_spec_ratio > 0.03 or val_std > 28:
        return MaterialSurfaceType.GLOSSY_ACETATE
    return MaterialSurfaceType.MATTE_ACETATE


def _load_sidecar_masks(asset: SourceAsset, asset_path: Path, h: int, w: int) -> dict[EyewearComponent, np.ndarray]:
    """Load pre-annotated or verified component PNG masks referenced in asset metadata, if present."""
    masks: dict[EyewearComponent, np.ndarray] = {}
    sidecar_map: dict[str, str] = asset.metadata.get("component_masks", {})
    if not isinstance(sidecar_map, dict):
        return masks
    for comp in EyewearComponent:
        rel = sidecar_map.get(comp.value)
        if not rel:
            continue
        p = Path(rel)
        if not p.is_absolute():
            p = (asset_path.parent / p).resolve()
        if p.is_file():
            with Image.open(p) as im:
                arr = np.array(im.convert("L"), dtype=np.uint8)
            if arr.shape != (h, w):
                raise BuilderError(
                    BuilderErrorCode.INVALID_COMPONENT_MASKS,
                    f"Component mask '{comp.value}' dimensions {arr.shape} do not match source asset {(h, w)}",
                    http_status=422,
                )
            masks[comp] = arr
    return masks


def segment_eyewear_components(
    rgba: np.ndarray,
    view_angle: ViewAngle,
    *,
    existing_masks: dict[EyewearComponent, np.ndarray] | None = None,
) -> dict[EyewearComponent, np.ndarray]:
    """Produce independent uint8 [0..255] masks for all 12 eyewear regions.

    Uses foreground silhouette geometry, optical aperture detection, symmetry analysis,
    and specular/contrast feature isolation while respecting any pre-verified or manually refined masks.
    """
    h, w = rgba.shape[:2]
    masks: dict[EyewearComponent, np.ndarray] = {
        comp: np.zeros((h, w), dtype=np.uint8) for comp in EyewearComponent
    }
    if existing_masks:
        for comp, arr in existing_masks.items():
            if arr.shape == (h, w):
                masks[comp] = arr.astype(np.uint8).copy()

    alpha = rgba[:, :, 3]
    fg = (alpha > 32).astype(np.uint8) * 255
    bbox = _bbox_from_mask(fg)
    if bbox is None:
        return masks

    x0, y0, bw, bh = bbox
    cx = x0 + bw / 2.0
    cy = y0 + bh / 2.0

    # If caller already supplied a complete set of key masks (e.g. manually refined or calibrated),
    # respect them directly and only enforce protected-region separation.
    has_key_supplied = (
        existing_masks is not None
        and any(
            int((existing_masks.get(c, np.zeros((1, 1))) > 127).sum()) > 0
            for c in (EyewearComponent.FRONT_FRAME, EyewearComponent.LEFT_TEMPLE, EyewearComponent.LEFT_LENS)
        )
    )
    if has_key_supplied:
        return enforce_mask_boundaries(masks)

    # Automatic geometry & colour/luminance-informed segmentation by view angle
    rgb = rgba[:, :, :3]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)

    # Detect semi-transparent or smooth interior regions as lens candidates
    # In front / 3/4 views, lenses sit inside the left & right halves of the front frame.
    if view_angle in (ViewAngle.FRONT, ViewAngle.LEFT_THREE_QUARTER, ViewAngle.RIGHT_THREE_QUARTER, ViewAngle.DETAIL_LENS):
        # Identify lens apertures via either lower alpha (semi-transparent lens) OR distinct interior smooth regions
        semi_alpha = ((alpha > 32) & (alpha < 240)).astype(np.uint8) * 255
        if int((semi_alpha > 0).sum()) > int(bw * bh * 0.04):
            lens_cand = semi_alpha
        else:
            # Find interior regions with lower edge density and brightness distinct from dark/opaque frame
            edges = cv2.Canny(gray, 50, 140)
            frame_edges = cv2.dilate(edges, np.ones((5, 5), np.uint8), iterations=1)
            smooth_interior = ((fg > 0) & (frame_edges == 0)).astype(np.uint8) * 255
            # Keep components inside central 80% horizontally and 85% vertically
            zone = np.zeros((h, w), dtype=np.uint8)
            zone[
                int(y0 + bh * 0.12) : int(y0 + bh * 0.88),
                int(x0 + bw * 0.08) : int(x0 + bw * 0.92),
            ] = 255
            lens_cand = cv2.bitwise_and(smooth_interior, zone)

        # Split lens candidates into left and right lens by center x
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(lens_cand, connectivity=8)
        left_lens = np.zeros((h, w), dtype=np.uint8)
        right_lens = np.zeros((h, w), dtype=np.uint8)
        min_lens_area = max(40, int(bw * bh * 0.015))
        for i in range(1, num_labels):
            area = int(stats[i, cv2.CC_STAT_AREA])
            if area < min_lens_area:
                continue
            comp_cx = float(centroids[i][0])
            if comp_cx < cx:
                left_lens[labels == i] = 255
            else:
                right_lens[labels == i] = 255

        masks[EyewearComponent.LEFT_LENS] = left_lens
        masks[EyewearComponent.RIGHT_LENS] = right_lens

        # Bridge: foreground region horizontally between left and right lens bounding boxes
        ll_box = _bbox_from_mask(left_lens)
        rl_box = _bbox_from_mask(right_lens)
        bridge = np.zeros((h, w), dtype=np.uint8)
        if ll_box and rl_box:
            bx0 = ll_box[0] + ll_box[2]
            bx1 = rl_box[0]
            if bx1 > bx0:
                by0 = min(ll_box[1], rl_box[1])
                by1 = max(ll_box[1] + ll_box[3], rl_box[1] + rl_box[3])
                bridge[by0:by1, bx0:bx1] = fg[by0:by1, bx0:bx1]
                # Nose pads: lower inner corners near bridge
                np_mask = np.zeros((h, w), dtype=np.uint8)
                ny0 = int(by0 + (by1 - by0) * 0.45)
                ny1 = int(by0 + (by1 - by0) * 0.82)
                np_mask[ny0:ny1, max(0, bx0 - 6) : min(w, bx1 + 6)] = fg[ny0:ny1, max(0, bx0 - 6) : min(w, bx1 + 6)]
                masks[EyewearComponent.NOSE_PADS] = cv2.bitwise_and(np_mask, cv2.bitwise_not(cv2.bitwise_or(left_lens, right_lens)))
        masks[EyewearComponent.BRIDGE] = bridge

        # Temples in front/3-quarter view: outer wings beyond frame endpieces
        left_temple = np.zeros((h, w), dtype=np.uint8)
        right_temple = np.zeros((h, w), dtype=np.uint8)
        if view_angle == ViewAngle.FRONT:
            lt_end = int(x0 + bw * 0.10)
            rt_start = int(x0 + bw * 0.90)
            left_temple[:, x0:lt_end] = fg[:, x0:lt_end]
            right_temple[:, rt_start : x0 + bw] = fg[:, rt_start : x0 + bw]
        elif view_angle == ViewAngle.LEFT_THREE_QUARTER:
            split_x = int(x0 + bw * 0.58)
            right_temple[:, split_x : x0 + bw] = fg[:, split_x : x0 + bw]
            left_temple[:, x0 : int(x0 + bw * 0.08)] = fg[:, x0 : int(x0 + bw * 0.08)]
        elif view_angle == ViewAngle.RIGHT_THREE_QUARTER:
            split_x = int(x0 + bw * 0.42)
            left_temple[:, x0:split_x] = fg[:, x0:split_x]
            right_temple[:, int(x0 + bw * 0.92) : x0 + bw] = fg[:, int(x0 + bw * 0.92) : x0 + bw]

        masks[EyewearComponent.LEFT_TEMPLE] = left_temple
        masks[EyewearComponent.RIGHT_TEMPLE] = right_temple

        # Hinges: compact metallic/high-contrast clusters at temple-front junction
        hinges = np.zeros((h, w), dtype=np.uint8)
        hinge_w = max(6, int(bw * 0.035))
        hinge_y0 = int(y0 + bh * 0.15)
        hinge_y1 = int(y0 + bh * 0.55)
        for hx in (int(x0 + bw * 0.10), int(x0 + bw * 0.90)):
            hx0, hx1 = max(0, hx - hinge_w), min(w, hx + hinge_w)
            patch_v = hsv[hinge_y0:hinge_y1, hx0:hx1, 2]
            patch_s = hsv[hinge_y0:hinge_y1, hx0:hx1, 1]
            metallic = ((patch_v > 180) & (patch_s < 70)).astype(np.uint8) * 255
            hinges[hinge_y0:hinge_y1, hx0:hx1] = cv2.bitwise_and(metallic, fg[hinge_y0:hinge_y1, hx0:hx1])
        masks[EyewearComponent.HINGES] = hinges

        # Front frame = remaining foreground excluding lenses, bridge, temples, hinges
        occupied = np.zeros((h, w), dtype=np.uint8)
        for comp in (
            EyewearComponent.LEFT_LENS,
            EyewearComponent.RIGHT_LENS,
            EyewearComponent.BRIDGE,
            EyewearComponent.LEFT_TEMPLE,
            EyewearComponent.RIGHT_TEMPLE,
            EyewearComponent.HINGES,
            EyewearComponent.NOSE_PADS,
        ):
            occupied = cv2.bitwise_or(occupied, masks[comp])
        masks[EyewearComponent.FRONT_FRAME] = cv2.bitwise_and(fg, cv2.bitwise_not(occupied))

    elif view_angle in (ViewAngle.LEFT_SIDE, ViewAngle.RIGHT_SIDE, ViewAngle.DETAIL_TEMPLE):
        # Side view: front rim occupies leading ~18%, temple spans middle ~65%, temple tip trailing ~17%
        is_left = view_angle == ViewAngle.LEFT_SIDE
        temple_comp = EyewearComponent.LEFT_TEMPLE if is_left else EyewearComponent.RIGHT_TEMPLE
        if is_left:
            front_x1 = int(x0 + bw * 0.18)
            tip_x0 = int(x0 + bw * 0.82)
            masks[EyewearComponent.FRONT_FRAME][:, x0:front_x1] = fg[:, x0:front_x1]
            masks[temple_comp][:, front_x1:tip_x0] = fg[:, front_x1:tip_x0]
            masks[EyewearComponent.TEMPLE_TIPS][:, tip_x0 : x0 + bw] = fg[:, tip_x0 : x0 + bw]
            hx0, hx1 = max(0, front_x1 - 8), min(w, front_x1 + 14)
        else:
            front_x0 = int(x0 + bw * 0.82)
            tip_x1 = int(x0 + bw * 0.18)
            masks[EyewearComponent.FRONT_FRAME][:, front_x0 : x0 + bw] = fg[:, front_x0 : x0 + bw]
            masks[temple_comp][:, tip_x1:front_x0] = fg[:, tip_x1:front_x0]
            masks[EyewearComponent.TEMPLE_TIPS][:, x0:tip_x1] = fg[:, x0:tip_x1]
            hx0, hx1 = max(0, front_x0 - 14), min(w, front_x0 + 8)
        masks[EyewearComponent.HINGES][:, hx0:hx1] = fg[:, hx0:hx1]
    else:
        # Folded, top, back, detail_hinge, turntable: conservative front_frame ownership until refined
        masks[EyewearComponent.FRONT_FRAME] = fg.copy()

    # Detect high-contrast bright metallic logos/engravings on temples so they are automatically protected
    temple_union = cv2.bitwise_or(masks[EyewearComponent.LEFT_TEMPLE], masks[EyewearComponent.RIGHT_TEMPLE])
    if int((temple_union > 127).sum()) > 50:
        lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
        high_detail = (np.abs(lap) > 55.0).astype(np.uint8) * 255
        bright_mark = ((hsv[:, :, 2] > 195) & (hsv[:, :, 1] < 95)).astype(np.uint8) * 255
        logo_cand = cv2.bitwise_and(cv2.bitwise_and(high_detail, bright_mark), temple_union)
        # Keep only compact clusters (avoid stealing entire glossy highlight strips)
        n_l, l_map, l_stats, _ = cv2.connectedComponentsWithStats(logo_cand, connectivity=8)
        logos = np.zeros((h, w), dtype=np.uint8)
        for i in range(1, n_l):
            area = int(l_stats[i, cv2.CC_STAT_AREA])
            if 6 <= area <= int(bw * bh * 0.015):
                logos[l_map == i] = 255
        if int((logos > 0).sum()) > 0:
            masks[EyewearComponent.LOGOS_INSCRIPTIONS] = cv2.dilate(logos, np.ones((3, 3), np.uint8), iterations=1)

    return enforce_mask_boundaries(masks)


def enforce_mask_boundaries(masks: dict[EyewearComponent, np.ndarray]) -> dict[EyewearComponent, np.ndarray]:
    """Maintain independent component boundaries; protected components always take precedence."""
    result = {comp: arr.astype(np.uint8).copy() for comp, arr in masks.items()}
    sample = next(iter(result.values()))
    h, w = sample.shape[:2]

    protected_union = np.zeros((h, w), dtype=np.uint8)
    for comp in PROTECTED_COMPONENTS:
        if comp in result:
            protected_union = cv2.bitwise_or(protected_union, result[comp])

    # Protected regions must never be overwritten by editable temple or lens masks
    editable = (
        EyewearComponent.LEFT_TEMPLE,
        EyewearComponent.RIGHT_TEMPLE,
        EyewearComponent.TEMPLE_TIPS,
        EyewearComponent.LEFT_LENS,
        EyewearComponent.RIGHT_LENS,
        EyewearComponent.FRONT_FRAME,
        EyewearComponent.BRIDGE,
    )
    inv_protected = cv2.bitwise_not(protected_union)
    for comp in editable:
        if comp in result:
            result[comp] = cv2.bitwise_and(result[comp], inv_protected)

    # Lenses must not overlap frame or temples
    lens_union = cv2.bitwise_or(result[EyewearComponent.LEFT_LENS], result[EyewearComponent.RIGHT_LENS])
    inv_lens = cv2.bitwise_not(lens_union)
    for comp in (
        EyewearComponent.FRONT_FRAME,
        EyewearComponent.BRIDGE,
        EyewearComponent.LEFT_TEMPLE,
        EyewearComponent.RIGHT_TEMPLE,
    ):
        result[comp] = cv2.bitwise_and(result[comp], inv_lens)

    # Front frame & bridge take precedence over tucked/overlapping temples
    front_union = cv2.bitwise_or(result[EyewearComponent.FRONT_FRAME], result[EyewearComponent.BRIDGE])
    inv_front = cv2.bitwise_not(front_union)
    for comp in (EyewearComponent.LEFT_TEMPLE, EyewearComponent.RIGHT_TEMPLE):
        result[comp] = cv2.bitwise_and(result[comp], inv_front)

    # Left and right temples must remain disjoint
    result[EyewearComponent.RIGHT_TEMPLE] = cv2.bitwise_and(
        result[EyewearComponent.RIGHT_TEMPLE],
        cv2.bitwise_not(result[EyewearComponent.LEFT_TEMPLE]),
    )
    return result


class ComponentMaskManager:
    """Computes, persists, loads, and refines component masks bound to source asset & variant."""

    def __init__(self, masks_root: Path) -> None:
        self._root = masks_root.resolve()
        self._root.mkdir(parents=True, exist_ok=True)

    def _bundle_dir(self, product_id: str, variant_id: str, asset_id: str, bundle_id: str) -> Path:
        d = self._root / product_id / variant_id / asset_id / bundle_id
        d.mkdir(parents=True, exist_ok=True)
        return d

    def create_or_extract_bundle(
        self,
        asset: SourceAsset,
        asset_path: Path,
        *,
        verified: bool = False,
        notes: str = "",
    ) -> tuple[ComponentMaskBundle, dict[EyewearComponent, np.ndarray]]:
        rgba = load_rgba_image(asset_path)
        h, w = rgba.shape[:2]
        sidecar = _load_sidecar_masks(asset, asset_path, h, w)
        masks = segment_eyewear_components(rgba, asset.view_angle, existing_masks=sidecar or None)
        bundle_id = f"mb_{uuid.uuid4().hex[:12]}"
        out_dir = self._bundle_dir(asset.product_id, asset.variant_id, asset.asset_id, bundle_id)
        now = utc_now_iso()
        total_px = max(1, h * w)
        regions: dict[EyewearComponent, ComponentRegionInfo] = {}
        for comp, mask in masks.items():
            px = int((mask > 127).sum())
            mask_file = out_dir / f"{comp.value}.png"
            cv2.imwrite(str(mask_file), mask, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            regions[comp] = ComponentRegionInfo(
                component=comp,
                present=px > 0,
                pixel_count=px,
                coverage_ratio=round(px / total_px, 6),
                bbox=_bbox_from_mask(mask),
                material=_estimate_material(rgba, mask, comp),
                protected=comp in PROTECTED_COMPONENTS,
                mask_path=str(mask_file),
                manually_refined=comp in sidecar,
            )

        bundle = ComponentMaskBundle(
            bundle_id=bundle_id,
            product_id=asset.product_id,
            variant_id=asset.variant_id,
            source_asset_id=asset.asset_id,
            source_sha256=asset.sha256 or "",
            image_width=w,
            image_height=h,
            verified=verified or bool(sidecar),
            segmentation_method="sidecar_verified_v1" if sidecar else "opencv_component_v1",
            regions=regions,
            created_at=now,
            updated_at=now,
            notes=notes,
        )
        return bundle, masks

    def load_masks(self, bundle: ComponentMaskBundle) -> dict[EyewearComponent, np.ndarray]:
        masks: dict[EyewearComponent, np.ndarray] = {}
        for comp in EyewearComponent:
            info = bundle.regions.get(comp)
            if info and info.mask_path and Path(info.mask_path).is_file():
                with Image.open(info.mask_path) as im:
                    arr = np.array(im.convert("L"), dtype=np.uint8)
                if arr.shape != (bundle.image_height, bundle.image_width):
                    raise BuilderError(
                        BuilderErrorCode.INVALID_COMPONENT_MASKS,
                        f"Persisted mask for '{comp.value}' has invalid shape {arr.shape}",
                        http_status=422,
                    )
                masks[comp] = arr
            else:
                masks[comp] = np.zeros((bundle.image_height, bundle.image_width), dtype=np.uint8)
        return masks

    def refine_component_mask(
        self,
        bundle: ComponentMaskBundle,
        asset_path: Path,
        component: EyewearComponent,
        *,
        polygons: list[list[list[float]]] | None = None,
        mode: str = "replace",  # replace | add | subtract
        raw_mask: np.ndarray | None = None,
        mark_verified: bool = True,
    ) -> tuple[ComponentMaskBundle, dict[EyewearComponent, np.ndarray]]:
        """Manual mask refinement interface (Section 05) preserving boundary separation."""
        masks = self.load_masks(bundle)
        h, w = bundle.image_height, bundle.image_width
        if raw_mask is not None:
            if raw_mask.shape != (h, w):
                raise BuilderError(
                    BuilderErrorCode.INVALID_COMPONENT_MASKS,
                    f"Refined mask shape {raw_mask.shape} != expected {(h, w)}",
                    http_status=422,
                )
            delta = raw_mask.astype(np.uint8)
        elif polygons is not None:
            delta = np.zeros((h, w), dtype=np.uint8)
            for poly in polygons:
                if len(poly) < 3:
                    continue
                pts = np.array([[int(round(p[0] * w if p[0] <= 1.0 else p[0])), int(round(p[1] * h if p[1] <= 1.0 else p[1]))] for p in poly], dtype=np.int32)
                cv2.fillPoly(delta, [pts], 255)
        else:
            raise BuilderError(
                BuilderErrorCode.INVALID_COMPONENT_MASKS,
                "Refinement requires either 'polygons' or 'raw_mask'.",
                http_status=400,
            )

        current = masks[component]
        if mode == "add":
            masks[component] = cv2.bitwise_or(current, delta)
        elif mode == "subtract":
            masks[component] = cv2.bitwise_and(current, cv2.bitwise_not(delta))
        else:
            masks[component] = delta

        masks = enforce_mask_boundaries(masks)
        rgba = load_rgba_image(asset_path)
        total_px = max(1, h * w)
        updated_regions: dict[EyewearComponent, ComponentRegionInfo] = {}
        out_dir = self._bundle_dir(bundle.product_id, bundle.variant_id, bundle.source_asset_id, bundle.bundle_id)
        for comp, arr in masks.items():
            mask_file = out_dir / f"{comp.value}.png"
            cv2.imwrite(str(mask_file), arr, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            prev = bundle.regions.get(comp)
            px = int((arr > 127).sum())
            updated_regions[comp] = ComponentRegionInfo(
                component=comp,
                present=px > 0,
                pixel_count=px,
                coverage_ratio=round(px / total_px, 6),
                bbox=_bbox_from_mask(arr),
                material=_estimate_material(rgba, arr, comp),
                protected=comp in PROTECTED_COMPONENTS,
                mask_path=str(mask_file),
                manually_refined=(comp == component) or (prev.manually_refined if prev else False),
            )

        updated_bundle = bundle.model_copy(
            update={
                "regions": updated_regions,
                "verified": mark_verified or bundle.verified,
                "updated_at": utc_now_iso(),
            }
        )
        return updated_bundle, masks
