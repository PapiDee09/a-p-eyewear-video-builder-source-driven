"""FastAPI Backend for the Eyewear Video Builder — Production Workspace, Package Import & Presets."""

from __future__ import annotations

import base64
import io
import json
import os
import platform
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import Depends, FastAPI, File, Form, Header, Query, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel, Field

from eyewear_video_builder import ENGINE_VERSION
from eyewear_video_builder.catalog.base import CatalogAdapter
from eyewear_video_builder.catalog.filesystem_adapter import FilesystemCatalogAdapter
from eyewear_video_builder.catalog.http_adapter import HttpCatalogAdapter
from eyewear_video_builder.catalog.package_importer import (
    MINIMUM_ASSET_REQUIREMENTS,
    export_product_package_zip,
    import_local_folder,
    import_product_package_zip,
)
from eyewear_video_builder.catalog.readiness import evaluate_readiness
from eyewear_video_builder.config import BuilderSettings, detect_system_memory_gb, recommended_max_workers
from eyewear_video_builder.engine.encoder import check_ffmpeg_available
from eyewear_video_builder.engine.pipeline import EyewearRenderPipeline, _current_peak_rss_mb
from eyewear_video_builder.engine.renderer_3d import (
    SoftwareMesh3DRenderer,
    diagnose_3d_renderers,
    verify_3d_model_against_photos,
)
from eyewear_video_builder.engine.segmentation import ComponentMaskManager, load_rgba_image
from eyewear_video_builder.engine.video_recolor import (
    VideoRecolorConfig,
    preview_recolored_video_frame,
)
from eyewear_video_builder.errors import BuilderError, BuilderErrorCode
from eyewear_video_builder.jobs.worker import RenderJobManager
from eyewear_video_builder.models.catalog import AssetMediaType, ViewAngle
from eyewear_video_builder.models.components import EyewearComponent
from eyewear_video_builder.models.customization import (
    DraftConfiguration,
    FrameColorConfig,
    LensColorConfig,
    StudioEnvironmentConfig,
    TempleColorConfig,
)
from eyewear_video_builder.models.motion import MotionProfile
from eyewear_video_builder.models.presets import (
    ProductionPreset,
    evaluate_preset_against_readiness,
)
from eyewear_video_builder.models.render import OutputFormat, OutputSpec, RenderMode
from eyewear_video_builder.models.review import ReviewAction, ReviewDecisionRequest
from eyewear_video_builder.security.auth import verify_operator_token
from eyewear_video_builder.storage.repository import BuilderRepository, utc_now

COMPONENT_PALETTE: dict[EyewearComponent, tuple[int, int, int]] = {
    EyewearComponent.FRONT_FRAME: (59, 130, 246),
    EyewearComponent.LEFT_LENS: (16, 185, 129),
    EyewearComponent.RIGHT_LENS: (6, 182, 212),
    EyewearComponent.BRIDGE: (139, 92, 246),
    EyewearComponent.LEFT_TEMPLE: (245, 158, 11),
    EyewearComponent.RIGHT_TEMPLE: (239, 68, 68),
    EyewearComponent.TEMPLE_TIPS: (234, 88, 12),
    EyewearComponent.HINGES: (236, 72, 153),
    EyewearComponent.FOLDING_JOINTS: (168, 85, 247),
    EyewearComponent.NOSE_PADS: (100, 116, 139),
    EyewearComponent.DECORATIVE_HARDWARE: (244, 63, 94),
    EyewearComponent.LOGOS_INSCRIPTIONS: (250, 204, 21),
}


def _png_bytes(rgba: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgba, mode="RGBA").save(buf, format="PNG", compress_level=1)
    return buf.getvalue()


class PreviewFrameRequest(BaseModel):
    product_id: str
    variant_id: str
    frame_colors: FrameColorConfig = Field(default_factory=FrameColorConfig)
    temple_colors: TempleColorConfig = Field(default_factory=TempleColorConfig)
    lens_colors: LensColorConfig = Field(default_factory=LensColorConfig)
    studio: StudioEnvironmentConfig = Field(default_factory=StudioEnvironmentConfig)
    motion_profile: MotionProfile | None = None
    view_angle: ViewAngle | None = None
    progress: float = Field(default=0.5, ge=0.0, le=1.0)
    width: int = Field(default=960, ge=320, le=1920)
    height: int = Field(default=540, ge=240, le=1080)


class MaskRefineRequest(BaseModel):
    polygons: list[list[list[float]]]
    mode: str = Field(default="replace", pattern=r"^(replace|add|subtract)$")
    mark_verified: bool = True


class DraftCreateRequest(BaseModel):
    name: str
    collection_id: str
    product_id: str
    variant_id: str
    frame_colors: FrameColorConfig = Field(default_factory=FrameColorConfig)
    temple_colors: TempleColorConfig = Field(default_factory=TempleColorConfig)
    lens_colors: LensColorConfig = Field(default_factory=LensColorConfig)
    studio: StudioEnvironmentConfig = Field(default_factory=StudioEnvironmentConfig)
    motion_profile: MotionProfile = MotionProfile.STRAIGHT_FRONT_REVEAL
    motion_params: dict[str, Any] = Field(default_factory=dict)
    output_config: OutputSpec = Field(default_factory=OutputSpec)


class DraftUpdateRequest(BaseModel):
    name: str | None = None
    frame_colors: FrameColorConfig | None = None
    temple_colors: TempleColorConfig | None = None
    lens_colors: LensColorConfig | None = None
    studio: StudioEnvironmentConfig | None = None
    motion_profile: MotionProfile | None = None
    motion_params: dict[str, Any] | None = None
    output_config: OutputSpec | None = None


class JobSubmitRequest(BaseModel):
    draft_id: str
    mode: RenderMode = RenderMode.PRODUCTION
    idempotency_key: str | None = None
    output_override: OutputSpec | None = None


class FolderImportRequest(BaseModel):
    source_folder: str
    brand_name: str = ""
    collection_name: str = "Imported Eyewear"
    product_name: str | None = None
    variant_name: str = "Default Variant"
    sku: str | None = None
    is_foldable: bool = False
    frame_material: str = "acetate"
    lens_material: str = "optical_glass"
    physical_dimensions_mm: dict[str, float] = Field(default_factory=dict)
    is_synthetic_fixture: bool = False
    provenance_note: str = ""


class PresetCreateRequest(BaseModel):
    name: str
    description: str = ""
    category: str = "custom"
    motion_profile: MotionProfile
    studio: StudioEnvironmentConfig = Field(default_factory=StudioEnvironmentConfig)
    output_spec: OutputSpec = Field(default_factory=OutputSpec)
    camera_trajectory: dict[str, Any] = Field(default_factory=dict)
    tags: list[str] = Field(default_factory=list)


class VideoPreviewRequest(BaseModel):
    config: VideoRecolorConfig = Field(default_factory=VideoRecolorConfig)
    progress: float = Field(default=0.0, ge=0.0, le=1.0)
    max_width: int = Field(default=720, ge=240, le=1280)


class VideoRenderRequest(BaseModel):
    config: VideoRecolorConfig = Field(default_factory=VideoRecolorConfig)
    mode: RenderMode = RenderMode.PRODUCTION
    output_format: OutputFormat = OutputFormat.MP4_H264
    max_output_long_side: int | None = Field(default=None, ge=320, le=3840)
    idempotency_key: str | None = None


class BuilderAppState:
    def __init__(
        self,
        *,
        settings: BuilderSettings,
        catalog: CatalogAdapter,
        repo: BuilderRepository,
        mask_manager: ComponentMaskManager,
        pipeline: EyewearRenderPipeline,
        job_manager: RenderJobManager,
    ) -> None:
        self.settings = settings
        self.catalog = catalog
        self.repo = repo
        self.mask_manager = mask_manager
        self.pipeline = pipeline
        self.job_manager = job_manager


def create_app(
    *,
    settings: BuilderSettings | None = None,
    catalog: CatalogAdapter | None = None,
) -> FastAPI:
    cfg = settings or BuilderSettings.from_env()
    cfg.data_dir.mkdir(parents=True, exist_ok=True)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    if cfg.catalog_root is not None:
        cfg.catalog_root.mkdir(parents=True, exist_ok=True)

    if catalog is None:
        if cfg.catalog_mode == "http" and cfg.ap_backend_url:
            catalog = HttpCatalogAdapter(
                cfg.ap_backend_url,
                cfg.data_dir / "source_cache",
                auth_token=cfg.ap_backend_token,
            )
        else:
            catalog = FilesystemCatalogAdapter(cfg.catalog_root)

    repo = BuilderRepository(cfg.db_path)
    mask_manager = ComponentMaskManager(cfg.data_dir / "masks")
    pipeline = EyewearRenderPipeline(
        catalog,
        mask_manager,
        ffmpeg_bin=cfg.ffmpeg_bin,
        ffprobe_bin=cfg.ffprobe_bin,
        blender_bin=cfg.blender_bin,
        review_frame_max_width=cfg.review_frame_max_width,
    )
    job_manager = RenderJobManager(
        catalog=catalog,
        pipeline=pipeline,
        repo=repo,
        output_root=cfg.output_dir,
        signing_secret=cfg.job_signing_secret,
        max_workers=cfg.max_workers,
    )
    state = BuilderAppState(
        settings=cfg,
        catalog=catalog,
        repo=repo,
        mask_manager=mask_manager,
        pipeline=pipeline,
        job_manager=job_manager,
    )

    app = FastAPI(title="Eyewear Video Builder", version=ENGINE_VERSION)
    app.state.builder = state

    @app.exception_handler(BuilderError)
    async def _builder_error_handler(_req: Request, exc: BuilderError) -> JSONResponse:
        return JSONResponse(status_code=exc.http_status, content=exc.to_dict())

    def require_operator(authorization: str | None = Header(default=None)) -> str:
        return verify_operator_token(state.settings.operator_api_token, authorization)

    def _require_writable_catalog_root() -> Path:
        root = state.catalog.source_root_path() or state.settings.catalog_root
        if root is None:
            raise BuilderError(
                BuilderErrorCode.CATALOG_UNAVAILABLE,
                "Local catalog root is not configured for product import.",
                http_status=400,
            )
        root.mkdir(parents=True, exist_ok=True)
        return root

    # --- Health & Diagnostics ---
    @app.get("/api/health")
    def health() -> dict[str, Any]:
        ffmpeg_ok = True
        ffmpeg_err = None
        try:
            check_ffmpeg_available(cfg.ffmpeg_bin, cfg.ffprobe_bin)
        except BuilderError as exc:
            ffmpeg_ok = False
            ffmpeg_err = exc.message
        return {
            "status": "ok" if ffmpeg_ok else "degraded",
            "engine_version": ENGINE_VERSION,
            "catalog_mode": cfg.catalog_mode,
            "ffmpeg_available": ffmpeg_ok,
            "ffmpeg_error": ffmpeg_err,
            "max_workers": cfg.max_workers,
            "recovered_interrupted_jobs": [j.job_id for j in state.job_manager.recovered_jobs],
        }

    @app.get("/api/diagnostics")
    def diagnostics(_op: str = Depends(require_operator)) -> dict[str, Any]:
        ffmpeg_ok = True
        ffmpeg_err = None
        try:
            check_ffmpeg_available(cfg.ffmpeg_bin, cfg.ffprobe_bin)
        except BuilderError as exc:
            ffmpeg_ok = False
            ffmpeg_err = exc.message
        return {
            "engine_version": ENGINE_VERSION,
            "platform": platform.platform(),
            "python_version": sys.version.split()[0],
            "cpu_count": os.cpu_count() or 1,
            "system_memory_gb": round(detect_system_memory_gb(), 2),
            "peak_rss_mb": _current_peak_rss_mb(),
            "recommended_max_workers": recommended_max_workers(),
            "configured_max_workers": cfg.max_workers,
            "catalog_mode": cfg.catalog_mode,
            "catalog_root": str(cfg.catalog_root) if cfg.catalog_root else None,
            "ffmpeg_available": ffmpeg_ok,
            "ffmpeg_error": ffmpeg_err,
            "renderers_3d": diagnose_3d_renderers(cfg.blender_bin),
            "minimum_asset_requirements": MINIMUM_ASSET_REQUIREMENTS,
        }

    # --- Dynamic Catalog & Reusable Product Import ---
    @app.get("/api/catalog/minimum-requirements")
    def get_minimum_asset_requirements(_op: str = Depends(require_operator)) -> dict[str, Any]:
        return {"requirements": MINIMUM_ASSET_REQUIREMENTS}

    @app.post("/api/catalog/import/folder")
    def import_from_folder(req: FolderImportRequest, _op: str = Depends(require_operator)) -> dict[str, Any]:
        root = _require_writable_catalog_root()
        manifest = import_local_folder(
            source_folder=Path(req.source_folder),
            catalog_root=root,
            brand_name=req.brand_name,
            collection_name=req.collection_name,
            product_name=req.product_name,
            variant_name=req.variant_name,
            sku=req.sku,
            is_foldable=req.is_foldable,
            frame_material=req.frame_material,
            lens_material=req.lens_material,
            physical_dimensions_mm=req.physical_dimensions_mm,
            is_synthetic_fixture=req.is_synthetic_fixture,
            provenance_note=req.provenance_note,
        )
        prod = state.catalog.get_product(manifest.product.product_id)
        var = prod.variants[0]
        readiness = evaluate_readiness(prod, var, catalog=state.catalog)
        return {"package": manifest.model_dump(), "readiness": readiness.model_dump()}

    @app.post("/api/catalog/import/package")
    async def import_from_package_zip(
        file: UploadFile = File(...),
        _op: str = Depends(require_operator),
    ) -> dict[str, Any]:
        root = _require_writable_catalog_root()
        if not file.filename or not file.filename.lower().endswith(".zip"):
            raise BuilderError(
                BuilderErrorCode.MISSING_PRODUCT_ASSETS,
                "Product package upload must be a .zip archive.",
                http_status=400,
            )
        with tempfile.TemporaryDirectory(prefix="eyb_upload_") as td:
            tmp_zip = Path(td) / Path(file.filename).name
            with tmp_zip.open("wb") as out_fh:
                while chunk := await file.read(1024 * 1024):
                    out_fh.write(chunk)
            manifest = import_product_package_zip(tmp_zip, root)
        prod = state.catalog.get_product(manifest.product.product_id)
        var = prod.variants[0]
        readiness = evaluate_readiness(prod, var, catalog=state.catalog)
        return {"package": manifest.model_dump(), "readiness": readiness.model_dump()}

    @app.post("/api/catalog/import/video")
    async def import_single_source_video(
        file: UploadFile = File(...),
        brand_name: str = Form(default=""),
        collection_name: str = Form(default="Source Video Studio"),
        product_name: str = Form(default=""),
        variant_name: str = Form(default="Master Source Video"),
        is_foldable: bool = Form(default=True),
        _op: str = Depends(require_operator),
    ) -> dict[str, Any]:
        root = _require_writable_catalog_root()
        if not file.filename or Path(file.filename).suffix.lower() not in {".mp4", ".mov", ".webm", ".mkv"}:
            raise BuilderError(
                BuilderErrorCode.MISSING_PRODUCT_ASSETS,
                "Source video upload must be an .mp4, .mov, .webm, or .mkv file.",
                http_status=400,
            )
        safe_name = Path(file.filename).name
        with tempfile.TemporaryDirectory(prefix="eyb_vid_upload_") as td:
            tmp_vid = Path(td) / safe_name
            with tmp_vid.open("wb") as out_fh:
                while chunk := await file.read(1024 * 1024):
                    out_fh.write(chunk)
            manifest = import_local_folder(
                source_folder=Path(td),
                catalog_root=root,
                brand_name=brand_name,
                collection_name=collection_name or "Source Video Studio",
                product_name=product_name or Path(safe_name).stem,
                variant_name=variant_name or "Master Source Video",
                is_foldable=is_foldable,
                provenance_note="Direct single-file authentic source video import for Source-Video Recolouring.",
            )
        prod = state.catalog.get_product(manifest.product.product_id)
        var = prod.variants[0]
        readiness = evaluate_readiness(prod, var, catalog=state.catalog)
        return {"package": manifest.model_dump(), "readiness": readiness.model_dump()}

    @app.get("/api/products/{product_id}/variants/{variant_id}/export-package")
    def export_variant_package(
        product_id: str,
        variant_id: str,
        _op: str = Depends(require_operator),
    ) -> FileResponse:
        product = state.catalog.get_product(product_id)
        variant = state.catalog.get_variant(product_id, variant_id)
        cols = state.catalog.list_collections()
        collection = next((c for c in cols if c.collection_id == product.collection_id), None)
        if collection is None:
            from eyewear_video_builder.models.catalog import Collection

            collection = Collection(
                collection_id=product.collection_id,
                name=product.collection_id,
                slug=product.collection_id,
                is_foldable_collection=product.is_foldable,
            )
        export_dir = cfg.data_dir / "exports"
        zip_path = export_dir / f"{product_id}_{variant_id}_package.zip"
        export_product_package_zip(
            collection=collection,
            product=product,
            variant=variant,
            resolve_asset_path=state.catalog.resolve_asset_local_path,
            output_zip_path=zip_path,
        )
        return FileResponse(path=str(zip_path), media_type="application/zip", filename=zip_path.name)

    @app.get("/api/collections")
    def list_collections(_op: str = Depends(require_operator)) -> dict[str, Any]:
        cols = state.catalog.list_collections()
        return {"collections": [c.model_dump() for c in cols]}

    @app.get("/api/collections/{collection_id}/products")
    def list_products(collection_id: str, _op: str = Depends(require_operator)) -> dict[str, Any]:
        prods = state.catalog.list_products(collection_id)
        return {"products": [p.model_dump() for p in prods]}

    @app.get("/api/products/{product_id}/variants")
    def list_variants(product_id: str, _op: str = Depends(require_operator)) -> dict[str, Any]:
        variants = state.catalog.list_variants(product_id)
        return {"variants": [v.model_dump() for v in variants]}

    @app.get("/api/products/{product_id}/variants/{variant_id}/readiness")
    def get_readiness(product_id: str, variant_id: str, _op: str = Depends(require_operator)) -> dict[str, Any]:
        product = state.catalog.get_product(product_id)
        variant = state.catalog.get_variant(product_id, variant_id)
        report = evaluate_readiness(product, variant, catalog=state.catalog)
        return report.model_dump()

    @app.post("/api/products/{product_id}/variants/{variant_id}/verify-3d")
    def verify_variant_3d(product_id: str, variant_id: str, _op: str = Depends(require_operator)) -> dict[str, Any]:
        product = state.catalog.get_product(product_id)
        variant = state.catalog.get_variant(product_id, variant_id)
        models = [a for a in variant.assets if a.media_type == AssetMediaType.MODEL_3D]
        if not models:
            raise BuilderError(
                BuilderErrorCode.UNSUPPORTED_RECONSTRUCTION_LEVEL,
                "Variant has no authentic 3D mesh (.glb/.gltf/.obj) attached for Level C verification.",
                http_status=422,
            )
        model_asset = models[0]
        model_path = state.catalog.resolve_asset_local_path(model_asset)
        photos = [
            (a, state.catalog.resolve_asset_local_path(a))
            for a in variant.assets
            if a.media_type == AssetMediaType.IMAGE
        ]
        receipt = verify_3d_model_against_photos(
            product_id=product.product_id,
            variant_id=variant.variant_id,
            model_asset=model_asset,
            model_path=model_path,
            photo_assets=photos,
            renderer=SoftwareMesh3DRenderer(),
        )
        return {"receipt": receipt.model_dump()}

    @app.get("/api/products/{product_id}/variants/{variant_id}/assets/{asset_id}/file")
    def get_source_asset_file(
        product_id: str,
        variant_id: str,
        asset_id: str,
        _op: str = Depends(require_operator),
    ) -> FileResponse:
        variant = state.catalog.get_variant(product_id, variant_id)
        asset = next((a for a in variant.assets if a.asset_id == asset_id), None)
        if asset is None:
            raise BuilderError(BuilderErrorCode.NOT_FOUND, f"Source asset '{asset_id}' not found.", http_status=404)
        local_path = state.catalog.resolve_asset_local_path(asset)
        return FileResponse(path=str(local_path))

    # --- Source-Video Recolouring & Shadow-Preserving Studio Endpoints ---
    @app.post("/api/products/{product_id}/variants/{variant_id}/assets/{asset_id}/video/preview")
    def preview_source_video_recolor(
        product_id: str,
        variant_id: str,
        asset_id: str,
        req: VideoPreviewRequest,
        _op: str = Depends(require_operator),
    ) -> dict[str, Any]:
        variant = state.catalog.get_variant(product_id, variant_id)
        asset = next((a for a in variant.assets if a.asset_id == asset_id), None)
        if asset is None or asset.media_type != AssetMediaType.VIDEO:
            raise BuilderError(
                BuilderErrorCode.NOT_FOUND,
                f"Source video asset '{asset_id}' not found on variant '{variant_id}'.",
                http_status=404,
            )
        video_path = state.catalog.resolve_asset_local_path(asset)
        rec_rgba, orig_rgba, mask_rgba, stats = preview_recolored_video_frame(
            video_path,
            req.config,
            progress=req.progress,
            max_width=req.max_width,
        )
        return {
            "asset_id": asset_id,
            "width": int(rec_rgba.shape[1]),
            "height": int(rec_rgba.shape[0]),
            "customized_png_base64": base64.b64encode(_png_bytes(rec_rgba)).decode("ascii"),
            "original_png_base64": base64.b64encode(_png_bytes(orig_rgba)).decode("ascii"),
            "mask_overlay_png_base64": base64.b64encode(_png_bytes(mask_rgba)).decode("ascii"),
            "stats": stats,
        }

    @app.post("/api/products/{product_id}/variants/{variant_id}/assets/{asset_id}/video/render")
    def render_source_video_recolor(
        product_id: str,
        variant_id: str,
        asset_id: str,
        req: VideoRenderRequest,
        idempotency_header: str | None = Header(default=None, alias="Idempotency-Key"),
        operator_id: str = Depends(require_operator),
    ) -> dict[str, Any]:
        key = req.idempotency_key or idempotency_header
        job = state.job_manager.submit_video_recolor_job(
            product_id=product_id,
            variant_id=variant_id,
            asset_id=asset_id,
            config=req.config,
            operator_id=operator_id,
            mode=req.mode,
            output_format=req.output_format,
            max_output_long_side=req.max_output_long_side,
            idempotency_key=key,
        )
        return job.model_dump()

    # --- Reusable Production Presets ---
    @app.get("/api/presets")
    def list_presets(
        product_id: str | None = Query(default=None),
        variant_id: str | None = Query(default=None),
        _op: str = Depends(require_operator),
    ) -> dict[str, Any]:
        presets = state.repo.list_presets()
        if product_id and variant_id:
            product = state.catalog.get_product(product_id)
            variant = state.catalog.get_variant(product_id, variant_id)
            readiness = evaluate_readiness(product, variant, catalog=state.catalog)
            evaluated = [evaluate_preset_against_readiness(p, readiness).model_dump() for p in presets]
            return {"presets": evaluated, "evaluated": True}
        return {"presets": [p.model_dump() for p in presets], "evaluated": False}

    @app.post("/api/presets")
    def create_preset(req: PresetCreateRequest, _op: str = Depends(require_operator)) -> dict[str, Any]:
        now = utc_now()
        preset = ProductionPreset(
            preset_id=f"preset_{uuid.uuid4().hex[:10]}",
            name=req.name,
            description=req.description,
            category=req.category,
            builtin=False,
            motion_profile=req.motion_profile,
            studio=req.studio,
            output_spec=req.output_spec,
            camera_trajectory=req.camera_trajectory,
            tags=req.tags,
            created_at=now,
            updated_at=now,
        )
        return state.repo.save_preset(preset).model_dump()

    @app.put("/api/presets/{preset_id}")
    def update_preset(preset_id: str, req: PresetCreateRequest, _op: str = Depends(require_operator)) -> dict[str, Any]:
        existing = state.repo.get_preset(preset_id)
        updated = existing.model_copy(
            update={
                "name": req.name,
                "description": req.description,
                "category": req.category,
                "motion_profile": req.motion_profile,
                "studio": req.studio,
                "output_spec": req.output_spec,
                "camera_trajectory": req.camera_trajectory,
                "tags": req.tags,
                "updated_at": utc_now(),
            }
        )
        return state.repo.save_preset(updated).model_dump()

    @app.post("/api/presets/{preset_id}/duplicate")
    def duplicate_preset(preset_id: str, _op: str = Depends(require_operator)) -> dict[str, Any]:
        return state.repo.duplicate_preset(preset_id).model_dump()

    @app.get("/api/presets/{preset_id}/export")
    def export_preset(preset_id: str, _op: str = Depends(require_operator)) -> Response:
        preset = state.repo.get_preset(preset_id)
        payload = preset.model_dump(exclude={"builtin"})
        return Response(
            content=json.dumps(payload, indent=2),
            media_type="application/json",
            headers={"Content-Disposition": f'attachment; filename="{preset.preset_id}.json"'},
        )

    @app.post("/api/presets/import")
    def import_preset(payload: dict[str, Any], _op: str = Depends(require_operator)) -> dict[str, Any]:
        # Strip any disallowed product-specific geometry/masks/kinematics fields to preserve portability
        clean = {
            k: v
            for k, v in payload.items()
            if k not in ("product_id", "variant_id", "masks", "kinematics_spec", "source_asset_ids", "builtin")
        }
        now = utc_now()
        clean["preset_id"] = f"preset_{uuid.uuid4().hex[:10]}"
        clean["builtin"] = False
        clean["created_at"] = now
        clean["updated_at"] = now
        preset = ProductionPreset.model_validate(clean)
        return state.repo.save_preset(preset).model_dump()

    @app.delete("/api/presets/{preset_id}")
    def delete_preset(preset_id: str, _op: str = Depends(require_operator)) -> dict[str, Any]:
        state.repo.delete_preset(preset_id)
        return {"deleted": preset_id}

    # --- Component Masks & Refinement ---
    @app.post("/api/products/{product_id}/variants/{variant_id}/assets/{asset_id}/masks/extract")
    def extract_masks(
        product_id: str,
        variant_id: str,
        asset_id: str,
        _op: str = Depends(require_operator),
    ) -> dict[str, Any]:
        variant = state.catalog.get_variant(product_id, variant_id)
        asset = next((a for a in variant.assets if a.asset_id == asset_id), None)
        if asset is None or asset.media_type != AssetMediaType.IMAGE:
            raise BuilderError(BuilderErrorCode.NOT_FOUND, f"Image source asset '{asset_id}' not found.", http_status=404)
        local_path = state.catalog.resolve_asset_local_path(asset)
        bundle, _ = state.mask_manager.create_or_extract_bundle(asset, local_path)
        state.repo.save_mask_bundle(bundle)
        return bundle.model_dump()

    @app.get("/api/products/{product_id}/variants/{variant_id}/assets/{asset_id}/masks")
    def get_masks(
        product_id: str,
        variant_id: str,
        asset_id: str,
        _op: str = Depends(require_operator),
    ) -> dict[str, Any]:
        bundle = state.repo.get_latest_mask_bundle(product_id, variant_id, asset_id)
        if bundle is None:
            variant = state.catalog.get_variant(product_id, variant_id)
            asset = next((a for a in variant.assets if a.asset_id == asset_id), None)
            if asset is None:
                raise BuilderError(BuilderErrorCode.NOT_FOUND, f"Asset '{asset_id}' not found.", http_status=404)
            local_path = state.catalog.resolve_asset_local_path(asset)
            bundle, _ = state.mask_manager.create_or_extract_bundle(asset, local_path)
            state.repo.save_mask_bundle(bundle)
        return bundle.model_dump()

    @app.get("/api/products/{product_id}/variants/{variant_id}/assets/{asset_id}/masks/overlay")
    def get_mask_overlay_png(
        product_id: str,
        variant_id: str,
        asset_id: str,
        _op: str = Depends(require_operator),
    ) -> Response:
        variant = state.catalog.get_variant(product_id, variant_id)
        asset = next((a for a in variant.assets if a.asset_id == asset_id), None)
        if asset is None:
            raise BuilderError(BuilderErrorCode.NOT_FOUND, f"Asset '{asset_id}' not found.", http_status=404)
        local_path = state.catalog.resolve_asset_local_path(asset)
        bundle = state.repo.get_latest_mask_bundle(product_id, variant_id, asset_id)
        if bundle is None:
            bundle, masks = state.mask_manager.create_or_extract_bundle(asset, local_path)
            state.repo.save_mask_bundle(bundle)
        else:
            masks = state.mask_manager.load_masks(bundle)

        base = load_rgba_image(local_path).astype(np.float32)
        overlay = base.copy()
        for comp, mask in masks.items():
            idx = mask > 127
            if not np.any(idx):
                continue
            color = np.array(COMPONENT_PALETTE.get(comp, (255, 255, 255)), dtype=np.float32)
            overlay[idx, :3] = overlay[idx, :3] * 0.45 + color * 0.55
            overlay[idx, 3] = np.maximum(overlay[idx, 3], 220.0)
        png = _png_bytes(np.clip(np.round(overlay), 0, 255).astype(np.uint8))
        return Response(content=png, media_type="image/png")

    @app.put("/api/products/{product_id}/variants/{variant_id}/assets/{asset_id}/masks/{component}")
    def refine_mask(
        product_id: str,
        variant_id: str,
        asset_id: str,
        component: EyewearComponent,
        req: MaskRefineRequest,
        _op: str = Depends(require_operator),
    ) -> dict[str, Any]:
        variant = state.catalog.get_variant(product_id, variant_id)
        asset = next((a for a in variant.assets if a.asset_id == asset_id), None)
        if asset is None:
            raise BuilderError(BuilderErrorCode.NOT_FOUND, f"Asset '{asset_id}' not found.", http_status=404)
        local_path = state.catalog.resolve_asset_local_path(asset)
        bundle = state.repo.get_latest_mask_bundle(product_id, variant_id, asset_id)
        if bundle is None:
            bundle, _ = state.mask_manager.create_or_extract_bundle(asset, local_path)
        updated, _ = state.mask_manager.refine_component_mask(
            bundle,
            local_path,
            component,
            polygons=req.polygons,
            mode=req.mode,
            mark_verified=req.mark_verified,
        )
        state.repo.save_mask_bundle(updated)
        return updated.model_dump()

    # --- Live Interactive Preview ---
    @app.post("/api/preview/frame")
    def preview_frame(req: PreviewFrameRequest, _op: str = Depends(require_operator)) -> dict[str, Any]:
        product = state.catalog.get_product(req.product_id)
        variant = state.catalog.get_variant(req.product_id, req.variant_id)
        bundles = state.repo.get_mask_bundles_for_variant(req.product_id, req.variant_id)
        cust_rgba, orig_rgba, active_asset_id, _ = state.pipeline.render_interactive_preview_frame(
            product,
            variant,
            frame_colors=req.frame_colors,
            temple_colors=req.temple_colors,
            lens_colors=req.lens_colors,
            studio=req.studio,
            motion_profile=req.motion_profile,
            view_angle=req.view_angle,
            progress=req.progress,
            width=req.width,
            height=req.height,
            persisted_bundles=bundles,
            on_new_bundle=state.repo.save_mask_bundle,
        )
        return {
            "active_asset_id": active_asset_id,
            "width": req.width,
            "height": req.height,
            "customized_png_base64": base64.b64encode(_png_bytes(cust_rgba)).decode("ascii"),
            "original_png_base64": base64.b64encode(_png_bytes(orig_rgba)).decode("ascii"),
        }

    # --- Non-Destructive Drafts ---
    @app.post("/api/drafts")
    def create_draft(req: DraftCreateRequest, operator_id: str = Depends(require_operator)) -> dict[str, Any]:
        product = state.catalog.get_product(req.product_id)
        variant = state.catalog.get_variant(req.product_id, req.variant_id)
        readiness = evaluate_readiness(product, variant, catalog=state.catalog)
        bundles = state.repo.get_mask_bundles_for_variant(req.product_id, req.variant_id)
        now = utc_now()
        draft = DraftConfiguration(
            draft_id=f"drf_{uuid.uuid4().hex[:12]}",
            name=req.name,
            collection_id=req.collection_id,
            product_id=req.product_id,
            variant_id=req.variant_id,
            source_asset_ids=[a.asset_id for a in variant.assets],
            source_asset_hashes={a.asset_id: (a.sha256 or "") for a in variant.assets},
            mask_bundle_ids={aid: b.bundle_id for aid, b in bundles.items()},
            frame_colors=req.frame_colors,
            temple_colors=req.temple_colors,
            lens_colors=req.lens_colors,
            studio=req.studio,
            motion_profile=req.motion_profile.value,
            motion_params=req.motion_params,
            output_config=req.output_config.model_dump(),
            reconstruction_level=readiness.supported_level.value,
            engine_version=ENGINE_VERSION,
            version=1,
            created_by=operator_id,
            created_at=now,
            updated_at=now,
        )
        state.repo.save_draft(draft)
        return draft.model_dump()

    @app.get("/api/drafts")
    def list_drafts(
        product_id: str | None = Query(default=None),
        variant_id: str | None = Query(default=None),
        _op: str = Depends(require_operator),
    ) -> dict[str, Any]:
        drafts = state.repo.list_drafts(product_id=product_id, variant_id=variant_id)
        return {"drafts": [d.model_dump() for d in drafts]}

    @app.get("/api/drafts/{draft_id}")
    def get_draft(draft_id: str, _op: str = Depends(require_operator)) -> dict[str, Any]:
        return state.repo.get_draft(draft_id).model_dump()

    @app.put("/api/drafts/{draft_id}")
    def update_draft(draft_id: str, req: DraftUpdateRequest, _op: str = Depends(require_operator)) -> dict[str, Any]:
        draft = state.repo.get_draft(draft_id)
        updates: dict[str, Any] = {"version": draft.version + 1, "updated_at": utc_now()}
        if req.name is not None:
            updates["name"] = req.name
        if req.frame_colors is not None:
            updates["frame_colors"] = req.frame_colors
        if req.temple_colors is not None:
            updates["temple_colors"] = req.temple_colors
        if req.lens_colors is not None:
            updates["lens_colors"] = req.lens_colors
        if req.studio is not None:
            updates["studio"] = req.studio
        if req.motion_profile is not None:
            updates["motion_profile"] = req.motion_profile.value
        if req.motion_params is not None:
            updates["motion_params"] = req.motion_params
        if req.output_config is not None:
            updates["output_config"] = req.output_config.model_dump()
        updated = draft.model_copy(update=updates)
        state.repo.save_draft(updated)
        return updated.model_dump()

    @app.post("/api/drafts/{draft_id}/duplicate")
    def duplicate_draft(draft_id: str, _op: str = Depends(require_operator)) -> dict[str, Any]:
        return state.repo.duplicate_draft(draft_id).model_dump()

    @app.post("/api/drafts/{draft_id}/reset")
    def reset_draft_colors(draft_id: str, _op: str = Depends(require_operator)) -> dict[str, Any]:
        draft = state.repo.get_draft(draft_id)
        updated = draft.model_copy(
            update={
                "frame_colors": FrameColorConfig(),
                "temple_colors": TempleColorConfig(),
                "lens_colors": LensColorConfig(),
                "studio": StudioEnvironmentConfig(),
                "version": draft.version + 1,
                "updated_at": utc_now(),
            }
        )
        state.repo.save_draft(updated)
        return updated.model_dump()

    # --- Asynchronous Render Jobs ---
    @app.post("/api/jobs")
    def submit_job(
        req: JobSubmitRequest,
        idempotency_header: str | None = Header(default=None, alias="Idempotency-Key"),
        operator_id: str = Depends(require_operator),
    ) -> dict[str, Any]:
        key = req.idempotency_key or idempotency_header
        job = state.job_manager.submit_render_job(
            draft_id=req.draft_id,
            operator_id=operator_id,
            mode=req.mode,
            idempotency_key=key,
            output_override=req.output_override,
        )
        return job.model_dump()

    @app.get("/api/jobs")
    def list_jobs(
        product_id: str | None = Query(default=None),
        variant_id: str | None = Query(default=None),
        status: str | None = Query(default=None),
        _op: str = Depends(require_operator),
    ) -> dict[str, Any]:
        jobs = state.repo.list_jobs(product_id=product_id, variant_id=variant_id, status=status)
        return {"jobs": [j.model_dump() for j in jobs]}

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str, _op: str = Depends(require_operator)) -> dict[str, Any]:
        return state.repo.get_job(job_id).model_dump()

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel_job(job_id: str, _op: str = Depends(require_operator)) -> dict[str, Any]:
        return state.job_manager.cancel_job(job_id).model_dump()

    @app.post("/api/jobs/{job_id}/retry")
    def retry_job(job_id: str, operator_id: str = Depends(require_operator)) -> dict[str, Any]:
        return state.job_manager.retry_job(job_id, operator_id=operator_id).model_dump()

    @app.get("/api/jobs/{job_id}/media")
    def get_job_media(
        job_id: str,
        download: bool = Query(default=False),
        _op: str = Depends(require_operator),
    ) -> FileResponse:
        job = state.repo.get_job(job_id)
        if not job.output or not Path(job.output.output_path).is_file():
            raise BuilderError(BuilderErrorCode.NOT_FOUND, f"Rendered media not yet available for job '{job_id}'.", http_status=404)
        media_type = {
            "mp4": "video/mp4",
            "webm_alpha": "video/webm",
            "png_sequence": "application/zip",
            "still_png": "image/png",
            "still_jpg": "image/jpeg",
        }.get(job.output.format.value, "application/octet-stream")
        filename = Path(job.output.output_path).name if download else None
        return FileResponse(path=job.output.output_path, media_type=media_type, filename=filename)

    @app.get("/api/jobs/{job_id}/frames/{frame_index}")
    def get_job_review_frame(
        job_id: str,
        frame_index: int,
        _op: str = Depends(require_operator),
    ) -> FileResponse:
        job = state.repo.get_job(job_id)
        if not job.output or not job.output.preview_frames_dir:
            raise BuilderError(BuilderErrorCode.NOT_FOUND, "Frame inspection artifacts unavailable.", http_status=404)
        frame_path = Path(job.output.preview_frames_dir) / f"frame_{frame_index:05d}.png"
        if not frame_path.is_file():
            raise BuilderError(BuilderErrorCode.NOT_FOUND, f"Frame {frame_index} not found.", http_status=404)
        return FileResponse(path=str(frame_path), media_type="image/png")

    # --- Screening & Human Review Queue ---
    @app.get("/api/jobs/{job_id}/screening")
    def get_screening_report(job_id: str, _op: str = Depends(require_operator)) -> dict[str, Any]:
        report = state.repo.get_screening_report_for_job(job_id)
        if report is None:
            raise BuilderError(BuilderErrorCode.NOT_FOUND, f"Screening report not available for job '{job_id}'.", http_status=404)
        return report.model_dump()

    @app.post("/api/jobs/{job_id}/review")
    def submit_review_decision(
        job_id: str,
        req: ReviewDecisionRequest,
        operator_id: str = Depends(require_operator),
    ) -> dict[str, Any]:
        updated_job, decision = state.repo.record_review_decision(
            job_id=job_id,
            action=req.action,
            reviewer_id=req.reviewer_id or operator_id,
            expected_product_id=req.expected_product_id,
            expected_variant_id=req.expected_variant_id,
            notes=req.notes,
        )
        regenerated_job = None
        if req.action == ReviewAction.REGENERATE:
            regenerated_job = state.job_manager.submit_render_job(
                draft_id=updated_job.draft_id,
                operator_id=operator_id,
                mode=updated_job.mode,
            ).model_dump()
        return {
            "job": updated_job.model_dump(),
            "decision": decision.model_dump(),
            "regenerated_job": regenerated_job,
        }

    @app.get("/api/jobs/{job_id}/decisions")
    def list_decisions(job_id: str, _op: str = Depends(require_operator)) -> dict[str, Any]:
        return {"decisions": [d.model_dump() for d in state.repo.list_review_decisions(job_id)]}

    @app.get("/api/jobs/{job_id}/storefront-eligibility")
    def storefront_eligibility(
        job_id: str,
        product_id: str = Query(...),
        variant_id: str = Query(...),
        _op: str = Depends(require_operator),
    ) -> dict[str, Any]:
        return state.repo.verify_storefront_assignment_eligibility(
            job_id=job_id,
            target_product_id=product_id,
            target_variant_id=variant_id,
        )

    # --- Static Admin UI ---
    static_dir = Path(__file__).parent / "static"
    if static_dir.is_dir():
        app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

        @app.get("/")
        def index() -> FileResponse:
            return FileResponse(str(static_dir / "index.html"))

    return app
