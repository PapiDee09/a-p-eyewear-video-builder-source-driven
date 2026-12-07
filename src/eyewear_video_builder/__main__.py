"""CLI entrypoint & lightweight local launcher for the Eyewear Video Builder."""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from pathlib import Path

import uvicorn

from eyewear_video_builder import ENGINE_VERSION
from eyewear_video_builder.catalog.package_importer import (
    MINIMUM_ASSET_REQUIREMENTS,
    import_local_folder,
)
from eyewear_video_builder.config import BuilderSettings, detect_system_memory_gb, recommended_max_workers
from eyewear_video_builder.engine.encoder import check_ffmpeg_available
from eyewear_video_builder.engine.renderer_3d import diagnose_3d_renderers
from eyewear_video_builder.errors import BuilderError


def collect_diagnostics(settings: BuilderSettings) -> dict:
    ffmpeg_ok = True
    ffmpeg_info = ""
    try:
        ff, fp = check_ffmpeg_available(settings.ffmpeg_bin, settings.ffprobe_bin)
        ffmpeg_info = f"{ff} / {fp}"
    except BuilderError as exc:
        ffmpeg_ok = False
        ffmpeg_info = exc.message

    return {
        "engine_version": ENGINE_VERSION,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python_version": sys.version.split()[0],
        "cpu_count": os.cpu_count() or 1,
        "system_memory_gb": round(detect_system_memory_gb(), 2),
        "recommended_max_workers": recommended_max_workers(),
        "configured_max_workers": settings.max_workers,
        "catalog_mode": settings.catalog_mode,
        "catalog_root": str(settings.catalog_root) if settings.catalog_root else None,
        "data_dir": str(settings.data_dir),
        "output_dir": str(settings.output_dir),
        "ffmpeg_available": ffmpeg_ok,
        "ffmpeg_detail": ffmpeg_info,
        "renderers_3d": diagnose_3d_renderers(settings.blender_bin),
        "minimum_asset_requirements": MINIMUM_ASSET_REQUIREMENTS,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Eyewear Video Builder — Local-First Production Engine")
    parser.add_argument("--host", default=os.environ.get("EYB_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("EYB_PORT", "8080")))
    parser.add_argument("--catalog-root", default=None, help="Local catalog directory (sets EYB_CATALOG_ROOT)")
    parser.add_argument("--data-dir", default=None, help="Local workspace data directory (sets EYB_DATA_DIR)")
    parser.add_argument("--diagnostics", action="store_true", help="Print runtime & renderer diagnostics JSON and exit")
    parser.add_argument("--import-folder", default=None, help="Import an eyewear product from a local folder and exit")
    parser.add_argument("--brand", default="", help="Brand name for --import-folder")
    parser.add_argument("--collection", default="Imported Eyewear", help="Collection name for --import-folder")
    parser.add_argument("--product-name", default=None, help="Product name for --import-folder")
    parser.add_argument("--variant-name", default="Default Variant", help="Variant name for --import-folder")
    parser.add_argument("--foldable", action="store_true", help="Mark imported product as foldable")
    args = parser.parse_args(argv)

    if args.data_dir:
        os.environ["EYB_DATA_DIR"] = str(Path(args.data_dir).expanduser().resolve())
    if args.catalog_root:
        os.environ["EYB_CATALOG_MODE"] = "filesystem"
        os.environ["EYB_CATALOG_ROOT"] = str(Path(args.catalog_root).expanduser().resolve())

    settings = BuilderSettings.from_env()

    if args.diagnostics:
        print(json.dumps(collect_diagnostics(settings), indent=2))
        return

    if args.import_folder:
        if settings.catalog_root is None:
            raise SystemExit("Error: EYB_CATALOG_ROOT or --catalog-root is required for local folder import.")
        manifest = import_local_folder(
            source_folder=Path(args.import_folder),
            catalog_root=settings.catalog_root,
            brand_name=args.brand,
            collection_name=args.collection,
            product_name=args.product_name,
            variant_name=args.variant_name,
            is_foldable=args.foldable,
        )
        print(manifest.model_dump_json(indent=2))
        return

    uvicorn.run("eyewear_video_builder.api.app:create_app", factory=True, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
