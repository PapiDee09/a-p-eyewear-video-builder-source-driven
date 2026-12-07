"""Generate an explicitly labelled SYNTHETIC reusable eyewear product package ZIP.

IMPORTANT:
- Clearly marked `is_synthetic_fixture=True`.
- Intended ONLY for workspace import testing, onboarding, and regression validation.
- Does NOT represent authentic A&P Foldables product photography or CAD assets.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from eyewear_video_builder.catalog.filesystem_adapter import FilesystemCatalogAdapter
from eyewear_video_builder.catalog.package_importer import export_product_package_zip
from tests.fixtures.synthetic_eyewear_fixture import build_test_catalog


def generate_synthetic_package(output_zip: Path) -> Path:
    with tempfile.TemporaryDirectory(prefix="eyb_synth_pkg_") as td:
        cat_root = Path(td) / "catalog"
        build_test_catalog(cat_root)
        adapter = FilesystemCatalogAdapter(cat_root)
        col = adapter.list_collections()[0]
        prod = adapter.get_product("prod_fold_alpha").model_copy(update={"is_synthetic_fixture": True})
        var = adapter.get_variant("prod_fold_alpha", "var_alpha_obsidian").model_copy(update={"is_synthetic_fixture": True})
        return export_product_package_zip(
            collection=col,
            product=prod,
            variant=var,
            resolve_asset_path=adapter.resolve_asset_local_path,
            output_zip_path=output_zip.resolve(),
        )


if __name__ == "__main__":
    dest = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "outputs" / "synthetic_foldables_sample_package.zip"
    out = generate_synthetic_package(dest)
    print(f"Generated SYNTHETIC sample product package: {out}")
