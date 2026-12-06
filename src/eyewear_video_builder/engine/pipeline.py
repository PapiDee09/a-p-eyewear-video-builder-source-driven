"""End-to-end Source-Driven Reconstruction, Customisation, Preview & Render Pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from eyewear_video_builder.catalog.base import CatalogAdapter
from eyewear_video_builder.catalog.readiness import assert_motion_supported, evaluate_readiness
from eyewear_video_builder.engine.encoder import encode_frames, validate_output_constraints
from eyewear_video_builder.engine.lens_recolor import apply_lens_recoloring
from eyewear_video_builder.engine.motion_engine import (
    MotionFrameResult,
    PreparedViewAsset,
    render_motion_frame,
)
from eyewear_video_builder.engine.segmentation import ComponentMaskManager, load_rgba_image
from eyewear_video_builder.engine.studio import composite_in_studio
from eyewear_video_builder.engine.temple_recolor import apply_temple_recoloring, hex_to_rgb
from eyewear_video_builder.errors import BuilderError, BuilderErrorCode
from eyewear_video_builder.models.catalog import AssetMediaType, Product, ProductVariant, ViewAngle
from eyewear_video_builder.models.components import (
    ComponentMaskBundle,
    EyewearComponent,
    MaterialSurfaceType,
)
from eyewear_video_builder.models.customization import (
    LensColorConfig,
    StudioEnvironmentConfig,
    TempleColorConfig,
)
from eyewear_video_builder.models.motion import MotionProfile, ReadinessReport
from eyewear_video_builder.models.render import OutputSpec, RenderedMediaMetadata, RenderMode


class RenderCancelledError(Exception):
    """Raised cleanly when an operator cancels an active render job."""


@dataclass
class RenderExecutionArtifacts:
    media: RenderedMediaMetadata
    frame_results: list[MotionFrameResult] = field(default_factory=list)
    prepared_assets: dict[str, PreparedViewAsset] = field(default_factory=dict)
    readiness: ReadinessReport | None = None


class EyewearRenderPipeline:
    """Coordinates read-only source ingestion, component customisation, motion synthesis, and encoding."""

    def __init__(
        self,
        catalog: CatalogAdapter,
        mask_manager: ComponentMaskManager,
        *,
        ffmpeg_bin: str = "ffmpeg",
        ffprobe_bin: str = "ffprobe",
    ) -> None:
        self.catalog = catalog
        self.mask_manager = mask_manager
        self.ffmpeg_bin = ffmpeg_bin
        self.ffprobe_bin = ffprobe_bin

    def prepare_variant_assets(
        self,
        product: Product,
        variant: ProductVariant,
        *,
        temple_colors: TempleColorConfig,
        lens_colors: LensColorConfig,
        studio: StudioEnvironmentConfig,
        persisted_bundles: dict[str, ComponentMaskBundle] | None = None,
        on_new_bundle: Callable[[ComponentMaskBundle], None] | None = None,
    ) -> tuple[ReadinessReport, dict[str, PreparedViewAsset]]:
        """Load source photos read-only, load/extract component masks, and apply non-destructive recolouring."""
        readiness = evaluate_readiness(product, variant)
        image_assets = [a for a in variant.assets if a.media_type == AssetMediaType.IMAGE]
        if not image_assets:
            raise BuilderError(
                BuilderErrorCode.MISSING_PRODUCT_ASSETS,
                f"Variant '{variant.variant_id}' has no verified source photographs.",
                http_status=422,
                details={"product_id": product.product_id, "variant_id": variant.variant_id},
            )

        bg_hex = studio.resolved_background_hex() or "#FFFFFF"
        studio_bg_rgb = hex_to_rgb(bg_hex)
        prepared: dict[str, PreparedViewAsset] = {}
        persisted_bundles = persisted_bundles or {}

        for asset in image_assets:
            asset_path = self.catalog.resolve_asset_local_path(asset)
            original_rgba = load_rgba_image(asset_path)
            bundle = persisted_bundles.get(asset.asset_id)
            if bundle is not None and (not asset.sha256 or bundle.source_sha256 == asset.sha256):
                masks = self.mask_manager.load_masks(bundle)
            else:
                bundle, masks = self.mask_manager.create_or_extract_bundle(asset, asset_path)
                if on_new_bundle is not None:
                    on_new_bundle(bundle)

            left_mat = (
                bundle.regions[EyewearComponent.LEFT_TEMPLE].material
                if EyewearComponent.LEFT_TEMPLE in bundle.regions
                else MaterialSurfaceType.GLOSSY_ACETATE
            )
            right_mat = (
                bundle.regions[EyewearComponent.RIGHT_TEMPLE].material
                if EyewearComponent.RIGHT_TEMPLE in bundle.regions
                else MaterialSurfaceType.GLOSSY_ACETATE
            )

            customized = apply_temple_recoloring(
                original_rgba,
                masks,
                temple_colors,
                left_material=left_mat,
                right_material=right_mat,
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
        motion_profile: MotionProfile | None = None,
        view_angle: ViewAngle | None = None,
        progress: float = 0.5,
        width: int = 960,
        height: int = 540,
        persisted_bundles: dict[str, ComponentMaskBundle] | None = None,
        on_new_bundle: Callable[[ComponentMaskBundle], None] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, str, dict[EyewearComponent, np.ndarray]]:
        """Fast interactive preview returning (customized_frame, original_frame, asset_id, masks)."""
        readiness, prepared = self.prepare_variant_assets(
            product,
            variant,
            temple_colors=temple_colors,
            lens_colors=lens_colors,
            studio=studio,
            persisted_bundles=persisted_bundles,
            on_new_bundle=on_new_bundle,
        )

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
            )
            # Before-comparison frame uses original untouched pixels under identical motion & studio framing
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
            )
            chosen = prepared[cust_res.primary_asset_id]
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
        persisted_bundles: dict[str, ComponentMaskBundle] | None = None,
        on_new_bundle: Callable[[ComponentMaskBundle], None] | None = None,
        on_progress: Callable[[int, int, str], None] | None = None,
        is_cancelled: Callable[[], bool] | None = None,
    ) -> RenderExecutionArtifacts:
        """Execute a full genuine preview or production render and verify output with ffprobe."""
        # Protect authoritative source directory against accidental overwrites
        self.catalog.verify_source_immutability(output_dir)

        readiness, prepared = self.prepare_variant_assets(
            product,
            variant,
            temple_colors=temple_colors,
            lens_colors=lens_colors,
            studio=studio,
            persisted_bundles=persisted_bundles,
            on_new_bundle=on_new_bundle,
        )
        assert_motion_supported(readiness, motion_profile)

        # In preview mode cap to 720p for fast interactive turnaround while keeping full fidelity in production
        effective_spec = output_spec
        if output_spec.mode == RenderMode.PREVIEW and output_spec.resolution.value != "720p":
            effective_spec = output_spec.model_copy(update={"resolution": "720p"})

        target_w, target_h = validate_output_constraints(
            effective_spec,
            studio.background_mode,
            readiness.max_native_width,
            readiness.max_native_height,
        )
        total_frames = max(2, int(round(effective_spec.duration_seconds * effective_spec.fps)))
        review_frames_dir = output_dir / f"{basename}_review_frames"
        frame_results: list[MotionFrameResult] = []

        def _frame_generator():
            for idx in range(total_frames):
                if is_cancelled is not None and is_cancelled():
                    raise RenderCancelledError("Render job cancelled by operator.")
                res = render_motion_frame(
                    profile=motion_profile,
                    frame_index=idx,
                    total_frames=total_frames,
                    canvas_w=target_w,
                    canvas_h=target_h,
                    product=product,
                    readiness=readiness,
                    prepared_assets=prepared,
                    studio=studio,
                )
                frame_results.append(res)
                if on_progress is not None:
                    on_progress(idx + 1, total_frames, "rendering_frames")
                yield res.frame_rgba

        media = encode_frames(
            _frame_generator(),
            output_dir=output_dir,
            basename=basename,
            width=target_w,
            height=target_h,
            output_spec=effective_spec,
            source_max_width=readiness.max_native_width,
            source_max_height=readiness.max_native_height,
            ffmpeg_bin=self.ffmpeg_bin,
            ffprobe_bin=self.ffprobe_bin,
            save_review_frames_dir=review_frames_dir,
        )
        return RenderExecutionArtifacts(
            media=media,
            frame_results=frame_results,
            prepared_assets=prepared,
            readiness=readiness,
        )
