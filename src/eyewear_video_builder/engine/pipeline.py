"""End-to-end Bounded-Memory Source-Driven Reconstruction, Customisation & Render Pipeline (Sections 04-08, 11)."""

from __future__ import annotations

import gc
import resource
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from eyewear_video_builder.catalog.base import CatalogAdapter
from eyewear_video_builder.catalog.readiness import assert_motion_supported, evaluate_readiness
from eyewear_video_builder.engine.encoder import encode_frames, validate_output_constraints
from eyewear_video_builder.engine.foldables_kinematics import MechanicalFrameTelemetry
from eyewear_video_builder.engine.lens_recolor import apply_lens_recoloring
from eyewear_video_builder.engine.motion_engine import (
    PreparedViewAsset,
    max_zoom_for_profile,
    render_motion_frame,
    required_view_angles_for_profile,
)
from eyewear_video_builder.engine.renderer_3d import (
    Eyewear3DRenderer,
    Eyewear3DScene,
    get_preferred_3d_renderer,
    load_eyewear_3d_scene,
)
from eyewear_video_builder.engine.segmentation import ComponentMaskManager, load_rgba_image
from eyewear_video_builder.engine.studio import composite_in_studio
from eyewear_video_builder.engine.temple_recolor import (
    apply_frame_recoloring,
    apply_temple_recoloring,
    hex_to_rgb,
)
from eyewear_video_builder.errors import BuilderError, BuilderErrorCode
from eyewear_video_builder.models.catalog import AssetMediaType, Product, ProductVariant, ViewAngle
from eyewear_video_builder.models.components import (
    ComponentMaskBundle,
    EyewearComponent,
    MaterialSurfaceType,
)
from eyewear_video_builder.models.customization import (
    FrameColorConfig,
    LensColorConfig,
    StudioBackgroundMode,
    StudioEnvironmentConfig,
    TempleColorConfig,
)
from eyewear_video_builder.models.motion import (
    MechanicalMotionMode,
    MotionProfile,
    ReadinessReport,
    ReconstructionLevel,
)
from eyewear_video_builder.models.render import OutputSpec, RenderedMediaMetadata, RenderMode


class RenderCancelledError(Exception):
    """Raised cleanly when an operator cancels an active render job."""


def _current_peak_rss_mb() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports ru_maxrss in bytes; Linux reports kilobytes
    if sys.platform == "darwin":
        return round(usage / float(1024 * 1024), 2)
    return round(usage / 1024.0, 2)


@dataclass
class CompactFrameTelemetry:
    """Bounded-memory per-frame telemetry (~1 KB/frame instead of ~33 MB/frame at 4K RGBA)."""

    frame_index: int
    primary_asset_id: str
    view_angle: str
    verifiable_against_source: bool
    luma_mean: float
    fg_bbox: tuple[int, int, int, int] | None
    aspect_ratio: float | None
    silhouette_iou: float | None = None
    border_error: float = 0.0
    border_alpha: float = 255.0
    mechanical_telemetry: MechanicalFrameTelemetry | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class RenderExecutionArtifacts:
    media: RenderedMediaMetadata
    frame_telemetry: list[CompactFrameTelemetry] = field(default_factory=list)
    prepared_assets: dict[str, PreparedViewAsset] = field(default_factory=dict)
    readiness: ReadinessReport | None = None
    source_asset_paths: dict[str, str] = field(default_factory=dict)


def _quick_fg_mask(frame_rgba: np.ndarray, bg_rgb: tuple[int, int, int] | None) -> tuple[tuple[int, int, int, int] | None, np.ndarray]:
    if bg_rgb is None:
        mask = (frame_rgba[:, :, 3] > 40).astype(np.uint8) * 255
    else:
        diff = np.linalg.norm(
            frame_rgba[:, :, :3].astype(np.float32) - np.array(bg_rgb, dtype=np.float32)[None, None, :],
            axis=2,
        )
        mask = (diff > 68.0).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    ys, xs = np.where(mask > 0)
    if ys.size == 0:
        return None, mask
    return (int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)), mask


def _quick_silhouette_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    ya, xa = np.where(mask_a > 127)
    yb, xb = np.where(mask_b > 127)
    if ya.size == 0 or yb.size == 0:
        return 0.0
    ca = mask_a[int(ya.min()) : int(ya.max()) + 1, int(xa.min()) : int(xa.max()) + 1]
    cb = mask_b[int(yb.min()) : int(yb.max()) + 1, int(xb.min()) : int(xb.max()) + 1]
    ra = cv2.resize(ca, (256, 128), interpolation=cv2.INTER_NEAREST) > 127
    rb = cv2.resize(cb, (256, 128), interpolation=cv2.INTER_NEAREST) > 127
    inter = int(np.logical_and(ra, rb).sum())
    union = int(np.logical_or(ra, rb).sum())
    return inter / float(max(1, union))


class EyewearRenderPipeline:
    """Coordinates read-only source ingestion, component customisation, bounded-memory streaming & encoding."""

    def __init__(
        self,
        catalog: CatalogAdapter,
        mask_manager: ComponentMaskManager,
        *,
        ffmpeg_bin: str = "ffmpeg",
        ffprobe_bin: str = "ffprobe",
        blender_bin: str = "blender",
        review_frame_max_width: int = 640,
        renderer_3d: Eyewear3DRenderer | None = None,
    ) -> None:
        self.catalog = catalog
        self.mask_manager = mask_manager
        self.ffmpeg_bin = ffmpeg_bin
        self.ffprobe_bin = ffprobe_bin
        self.blender_bin = blender_bin
        self.review_frame_max_width = review_frame_max_width
        self.renderer_3d = renderer_3d

    def _load_verified_3d_scene(
        self,
        variant: ProductVariant,
        readiness: ReadinessReport,
    ) -> Eyewear3DScene | None:
        if readiness.supported_level != ReconstructionLevel.LEVEL_C_VERIFIED_3D:
            return None
        asset_id = readiness.evidence.get("verified_3d_asset_id")
        if not asset_id:
            return None
        model_asset = next((a for a in variant.assets if a.asset_id == asset_id), None)
        if model_asset is None:
            return None
        model_path = self.catalog.resolve_asset_local_path(model_asset)
        return load_eyewear_3d_scene(model_path)

    def prepare_variant_assets(
        self,
        product: Product,
        variant: ProductVariant,
        *,
        temple_colors: TempleColorConfig,
        lens_colors: LensColorConfig,
        studio: StudioEnvironmentConfig,
        frame_colors: FrameColorConfig | None = None,
        required_views: set[ViewAngle] | None = None,
        persisted_bundles: dict[str, ComponentMaskBundle] | None = None,
        on_new_bundle: Callable[[ComponentMaskBundle], None] | None = None,
    ) -> tuple[ReadinessReport, dict[str, PreparedViewAsset]]:
        """Load ONLY required source photos read-only, extract/load masks, and apply non-destructive recolouring."""
        readiness = evaluate_readiness(product, variant, catalog=self.catalog)
        image_assets = [a for a in variant.assets if a.media_type == AssetMediaType.IMAGE]
        if not image_assets:
            raise BuilderError(
                BuilderErrorCode.MISSING_PRODUCT_ASSETS,
                f"Variant '{variant.variant_id}' has no verified source photographs.",
                http_status=422,
                details={"product_id": product.product_id, "variant_id": variant.variant_id},
            )

        # Bounded memory: filter to required views when specified (fallback to all if none matched)
        selected_assets = image_assets
        if required_views:
            filtered = [a for a in image_assets if a.view_angle in required_views]
            if filtered:
                selected_assets = filtered

        bg_hex = studio.resolved_background_hex() or "#FFFFFF"
        studio_bg_rgb = hex_to_rgb(bg_hex)
        prepared: dict[str, PreparedViewAsset] = {}
        persisted_bundles = persisted_bundles or {}
        effective_frame_colors = frame_colors or FrameColorConfig()

        for asset in selected_assets:
            asset_path = self.catalog.resolve_asset_local_path(asset)
            original_rgba = load_rgba_image(asset_path)
            bundle = persisted_bundles.get(asset.asset_id)
            if bundle is not None and (not asset.sha256 or bundle.source_sha256 == asset.sha256):
                masks = self.mask_manager.load_masks(bundle)
            else:
                bundle, masks = self.mask_manager.create_or_extract_bundle(asset, asset_path)
                if on_new_bundle is not None:
                    on_new_bundle(bundle)

            def _mat(comp: EyewearComponent) -> MaterialSurfaceType:
                return bundle.regions[comp].material if comp in bundle.regions else MaterialSurfaceType.GLOSSY_ACETATE

            customized = apply_frame_recoloring(
                original_rgba,
                masks,
                effective_frame_colors,
                frame_material=_mat(EyewearComponent.FRONT_FRAME),
                bridge_material=_mat(EyewearComponent.BRIDGE),
                tips_material=_mat(EyewearComponent.TEMPLE_TIPS),
            )
            customized = apply_temple_recoloring(
                customized,
                masks,
                temple_colors,
                left_material=_mat(EyewearComponent.LEFT_TEMPLE),
                right_material=_mat(EyewearComponent.RIGHT_TEMPLE),
            )
            customized = apply_lens_recoloring(
                customized,
                masks,
                lens_colors,
                studio_bg_rgb=studio_bg_rgb,
            )
            prepared[asset.asset_id] = PreparedViewAsset(
                asset=asset,
                original_rgba=original_rgba,
                customized_rgba=customized,
                masks=masks,
            )

        return readiness, prepared

    def render_interactive_preview_frame(
        self,
        product: Product,
        variant: ProductVariant,
        *,
        temple_colors: TempleColorConfig,
        lens_colors: LensColorConfig,
        studio: StudioEnvironmentConfig,
        frame_colors: FrameColorConfig | None = None,
        motion_profile: MotionProfile | None = None,
        view_angle: ViewAngle | None = None,
        progress: float = 0.5,
        width: int = 960,
        height: int = 540,
        persisted_bundles: dict[str, ComponentMaskBundle] | None = None,
        on_new_bundle: Callable[[ComponentMaskBundle], None] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, str, dict[EyewearComponent, np.ndarray]]:
        """Fast interactive preview returning (customized_frame, original_frame, asset_id, masks)."""
        req_views = (
            required_view_angles_for_profile(motion_profile)
            if motion_profile is not None
            else ({view_angle} if view_angle is not None else None)
        )
        readiness, prepared = self.prepare_variant_assets(
            product,
            variant,
            temple_colors=temple_colors,
            lens_colors=lens_colors,
            studio=studio,
            frame_colors=frame_colors,
            required_views=req_views,
            persisted_bundles=persisted_bundles,
            on_new_bundle=on_new_bundle,
        )
        scene_3d = self._load_verified_3d_scene(variant, readiness)
        r3d = self.renderer_3d or (get_preferred_3d_renderer(prefer_blender=False, blender_bin=self.blender_bin) if scene_3d else None)

        if motion_profile is not None:
            assert_motion_supported(readiness, motion_profile)
            total_steps = 30
            idx = int(round(max(0.0, min(1.0, progress)) * (total_steps - 1)))
            cust_res = render_motion_frame(
                profile=motion_profile,
                frame_index=idx,
                total_frames=total_steps,
                canvas_w=width,
                canvas_h=height,
                product=product,
                readiness=readiness,
                prepared_assets=prepared,
                studio=studio,
                verified_3d_scene=scene_3d,
                renderer_3d=r3d,
                temple_colors=temple_colors,
                lens_colors=lens_colors,
                frame_colors=frame_colors,
            )
            orig_prepared = {
                aid: PreparedViewAsset(
                    asset=p.asset,
                    original_rgba=p.original_rgba,
                    customized_rgba=p.original_rgba,
                    masks=p.masks,
                )
                for aid, p in prepared.items()
            }
            orig_res = render_motion_frame(
                profile=motion_profile,
                frame_index=idx,
                total_frames=total_steps,
                canvas_w=width,
                canvas_h=height,
                product=product,
                readiness=readiness,
                prepared_assets=orig_prepared,
                studio=studio,
                verified_3d_scene=scene_3d,
                renderer_3d=r3d,
                temple_colors=TempleColorConfig(),
                lens_colors=LensColorConfig(),
                frame_colors=FrameColorConfig(),
            )
            chosen = prepared.get(cust_res.primary_asset_id) or next(iter(prepared.values()))
            return cust_res.frame_rgba, orig_res.frame_rgba, chosen.asset.asset_id, chosen.masks

        chosen_view: PreparedViewAsset | None = None
        if view_angle is not None:
            for item in prepared.values():
                if item.asset.view_angle == view_angle:
                    chosen_view = item
                    break
        if chosen_view is None:
            for preferred in (ViewAngle.FRONT, ViewAngle.LEFT_THREE_QUARTER, ViewAngle.RIGHT_THREE_QUARTER, ViewAngle.LEFT_SIDE):
                for item in prepared.values():
                    if item.asset.view_angle == preferred:
                        chosen_view = item
                        break
                if chosen_view is not None:
                    break
        if chosen_view is None:
            chosen_view = next(iter(prepared.values()))

        cust_frame = composite_in_studio(chosen_view.customized_rgba, width, height, studio)
        orig_frame = composite_in_studio(chosen_view.original_rgba, width, height, studio)
        return cust_frame, orig_frame, chosen_view.asset.asset_id, chosen_view.masks

    def render_video(
        self,
        product: Product,
        variant: ProductVariant,
        *,
        motion_profile: MotionProfile,
        temple_colors: TempleColorConfig,
        lens_colors: LensColorConfig,
        studio: StudioEnvironmentConfig,
        output_spec: OutputSpec,
        output_dir: Path,
        basename: str,
        frame_colors: FrameColorConfig | None = None,
        persisted_bundles: dict[str, ComponentMaskBundle] | None = None,
        on_new_bundle: Callable[[ComponentMaskBundle], None] | None = None,
        on_progress: Callable[[int, int, str], None] | None = None,
        is_cancelled: Callable[[], bool] | None = None,
    ) -> RenderExecutionArtifacts:
        """Execute a bounded-memory streaming preview, production video, or still-image render."""
        t_start = time.monotonic()
        self.catalog.verify_source_immutability(output_dir)

        req_views = required_view_angles_for_profile(motion_profile)
        readiness, prepared = self.prepare_variant_assets(
            product,
            variant,
            temple_colors=temple_colors,
            lens_colors=lens_colors,
            studio=studio,
            frame_colors=frame_colors,
            required_views=req_views,
            persisted_bundles=persisted_bundles,
            on_new_bundle=on_new_bundle,
        )
        assert_motion_supported(readiness, motion_profile)

        effective_spec = output_spec
        if output_spec.mode == RenderMode.PREVIEW and not output_spec.is_still_image() and output_spec.resolution.value != "720p":
            effective_spec = output_spec.model_copy(update={"resolution": "720p"})

        target_w, target_h = validate_output_constraints(
            effective_spec,
            studio.background_mode,
            readiness.max_native_width,
            readiness.max_native_height,
            usable_source_width=readiness.usable_native_width,
            usable_source_height=readiness.usable_native_height,
            max_zoom_factor=max_zoom_for_profile(motion_profile),
        )

        scene_3d = self._load_verified_3d_scene(variant, readiness)
        r3d = self.renderer_3d or (get_preferred_3d_renderer(prefer_blender=False, blender_bin=self.blender_bin) if scene_3d else None)

        is_still = effective_spec.is_still_image()
        total_frames = 1 if is_still else max(2, int(round(max(0.5, effective_spec.duration_seconds) * effective_spec.fps)))
        review_frames_dir = output_dir / f"{basename}_review_frames"

        bg_hex = studio.resolved_background_hex()
        bg_rgb = hex_to_rgb(bg_hex) if bg_hex is not None else None

        # Precompute compact reference silhouette masks for on-the-fly streaming IoU checks
        ref_masks: dict[str, np.ndarray] = {}
        for aid, prep in prepared.items():
            if bg_rgb is None:
                ref_masks[aid] = (prep.customized_rgba[:, :, 3] > 40).astype(np.uint8) * 255
            else:
                ra = prep.customized_rgba[:, :, 3:4].astype(np.float32) * (1.0 / 255.0)
                ref_comp = (
                    prep.customized_rgba[:, :, :3].astype(np.float32) * ra
                    + np.array(bg_rgb, dtype=np.float32)[None, None, :] * (1.0 - ra)
                )
                ref_bg = np.dstack(
                    [np.clip(ref_comp + 0.5, 0, 255).astype(np.uint8), np.full(prep.customized_rgba.shape[:2], 255, dtype=np.uint8)]
                )
                _, rm = _quick_fg_mask(ref_bg, bg_rgb)
                ref_masks[aid] = rm

        sample_step = max(1, total_frames // 16)
        frame_telemetry: list[CompactFrameTelemetry] = []
        source_paths: dict[str, str] = {}
        for aid, prep in prepared.items():
            try:
                source_paths[aid] = str(self.catalog.resolve_asset_local_path(prep.asset))
            except Exception:
                pass

        def _frame_generator():
            for idx in range(total_frames):
                if is_cancelled is not None and is_cancelled():
                    raise RenderCancelledError("Render job cancelled by operator.")
                if is_still:
                    # Render single frame at requested still_progress
                    virtual_total = 30
                    virtual_idx = int(round(effective_spec.still_progress * (virtual_total - 1)))
                else:
                    virtual_total = total_frames
                    virtual_idx = idx

                res = render_motion_frame(
                    profile=motion_profile,
                    frame_index=virtual_idx,
                    total_frames=virtual_total,
                    canvas_w=target_w,
                    canvas_h=target_h,
                    product=product,
                    readiness=readiness,
                    prepared_assets=prepared,
                    studio=studio,
                    verified_3d_scene=scene_3d,
                    renderer_3d=r3d,
                    temple_colors=temple_colors,
                    lens_colors=lens_colors,
                    frame_colors=frame_colors,
                )
                fr = res.frame_rgba

                # Compute compact telemetry on the fly without retaining full RGBA frames in RAM!
                luma_mean = float(
                    0.299 * fr[:, :, 0].mean() + 0.587 * fr[:, :, 1].mean() + 0.114 * fr[:, :, 2].mean()
                )
                border_strip = np.concatenate([fr[:6, :, :].reshape(-1, 4), fr[-6:, :, :].reshape(-1, 4)], axis=0)
                border_alpha = float(border_strip[:, 3].mean())
                if bg_rgb is not None:
                    border_err = float(
                        np.linalg.norm(
                            border_strip[:, :3].astype(np.float32) - np.array(bg_rgb, dtype=np.float32),
                            axis=1,
                        ).mean()
                    )
                else:
                    border_err = 0.0

                bbox: tuple[int, int, int, int] | None = None
                ar: float | None = None
                sil_iou: float | None = None
                if idx % sample_step == 0 or idx == total_frames - 1:
                    bbox, fg_mask = _quick_fg_mask(fr, bg_rgb)
                    if bbox is not None:
                        ar = round(bbox[2] / float(max(1, bbox[3])), 4)
                        if res.verifiable_against_source and res.primary_asset_id in ref_masks:
                            skip_fade = (
                                motion_profile == MotionProfile.STRAIGHT_FRONT_REVEAL
                                and idx < max(1, int(total_frames * 0.25))
                                and not is_still
                            )
                            if not skip_fade:
                                sil_iou = round(_quick_silhouette_iou(ref_masks[res.primary_asset_id], fg_mask), 4)

                frame_telemetry.append(
                    CompactFrameTelemetry(
                        frame_index=idx,
                        primary_asset_id=res.primary_asset_id,
                        view_angle=res.view_angle,
                        verifiable_against_source=res.verifiable_against_source,
                        luma_mean=round(luma_mean, 4),
                        fg_bbox=bbox,
                        aspect_ratio=ar,
                        silhouette_iou=sil_iou,
                        border_error=round(border_err, 3),
                        border_alpha=round(border_alpha, 3),
                        mechanical_telemetry=res.mechanical_telemetry,
                        metadata=dict(res.metadata),
                    )
                )
                if on_progress is not None:
                    on_progress(idx + 1, total_frames, "rendering_frames")
                yield fr
                del fr, res

        try:
            media = encode_frames(
                _frame_generator(),
                output_dir=output_dir,
                basename=basename,
                width=target_w,
                height=target_h,
                output_spec=effective_spec,
                source_max_width=readiness.max_native_width,
                source_max_height=readiness.max_native_height,
                usable_source_width=readiness.usable_native_width,
                usable_source_height=readiness.usable_native_height,
                ffmpeg_bin=self.ffmpeg_bin,
                ffprobe_bin=self.ffprobe_bin,
                save_review_frames_dir=review_frames_dir,
                review_frame_max_width=self.review_frame_max_width,
            )
        finally:
            gc.collect()

        limitations: list[str] = list(readiness.warnings)
        if motion_profile in (MotionProfile.FOLDING_DEMONSTRATION, MotionProfile.UNFOLDING_DEMONSTRATION):
            if readiness.mechanical_motion_mode == MechanicalMotionMode.PHOTOGRAPHIC_APPROXIMATION:
                limitations.append("Photographic folding approximation (2D projective warp + terminal alignment); not verified 3D rigid-body motion.")
        if product.is_synthetic_fixture or variant.is_synthetic_fixture:
            limitations.append("Rendered from synthetic test fixture assets — does not represent authentic commercial product photography.")

        media = media.model_copy(
            update={
                "reconstruction_level": readiness.supported_level.value,
                "mechanical_motion_mode": readiness.mechanical_motion_mode.value,
                "rendering_limitations": limitations,
                "render_duration_seconds": round(time.monotonic() - t_start, 3),
                "peak_rss_mb": _current_peak_rss_mb(),
            }
        )

        return RenderExecutionArtifacts(
            media=media,
            frame_telemetry=frame_telemetry,
            prepared_assets=prepared,
            readiness=readiness,
            source_asset_paths=source_paths,
        )
