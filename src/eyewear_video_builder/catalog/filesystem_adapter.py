"""Dynamic filesystem catalog adapter (supports catalog.json, collections/*.json, and imported packages)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from PIL import Image

from eyewear_video_builder.catalog.base import CatalogAdapter, compute_file_sha256
from eyewear_video_builder.errors import BuilderError, BuilderErrorCode
from eyewear_video_builder.models.catalog import (
    AssetMediaType,
    Collection,
    Product,
    ProductVariant,
    SourceAsset,
)


class FilesystemCatalogAdapter(CatalogAdapter):
    """Loads collections, products, variants, and source assets dynamically from a root directory.

    Supports:
      - `catalog.json`
      - `collections/*.json`
      - `packages/*/product_package.json` (imported reusable product packages)
    Reloaded dynamically on read so newly imported products/variants are immediately available.
    """

    def __init__(self, catalog_root: Path | None) -> None:
        self._root = catalog_root.resolve() if catalog_root is not None else None
        # Bounded stat-keyed cache (path, mtime_ns, size) -> (sha256, width, height) to avoid
        # re-hashing large video files or repeatedly opening images on every catalog read.
        self._asset_meta_cache: dict[tuple[str, int, int], tuple[str, int | None, int | None]] = {}
        self._max_meta_cache_entries = 512

    def source_root_path(self) -> Path | None:
        return self._root

    def _load_raw_catalog(self) -> dict[str, Any]:
        if self._root is None or not self._root.exists():
            return {"collections": [], "products": []}

        collections_by_id: dict[str, dict[str, Any]] = {}
        products_by_id: dict[str, dict[str, Any]] = {}

        manifest_path = self._root / "catalog.json"
        if manifest_path.is_file():
            with manifest_path.open("r", encoding="utf-8") as fh:
                doc = json.load(fh)
            for col in doc.get("collections", []):
                collections_by_id[col["collection_id"]] = col
            for prod in doc.get("products", []):
                products_by_id[prod["product_id"]] = prod

        col_dir = self._root / "collections"
        if col_dir.is_dir():
            for path in sorted(col_dir.glob("*.json")):
                with path.open("r", encoding="utf-8") as fh:
                    doc = json.load(fh)
                if "collection" in doc:
                    col = doc["collection"]
                    collections_by_id[col["collection_id"]] = col
                if "products" in doc:
                    for prod in doc["products"]:
                        products_by_id[prod["product_id"]] = prod

        # Dynamically merge imported reusable product packages
        pkg_dir = self._root / "packages"
        if pkg_dir.is_dir():
            for path in sorted(pkg_dir.glob("*/product_package.json")):
                try:
                    with path.open("r", encoding="utf-8") as fh:
                        pkg = json.load(fh)
                except Exception:
                    continue
                col = pkg.get("collection")
                if isinstance(col, dict) and "collection_id" in col:
                    collections_by_id.setdefault(col["collection_id"], col)
                prod = pkg.get("product")
                if isinstance(prod, dict) and "product_id" in prod:
                    pid = prod["product_id"]
                    if pid in products_by_id:
                        existing_vars = {v["variant_id"]: v for v in products_by_id[pid].get("variants", [])}
                        for v in prod.get("variants", []):
                            existing_vars[v["variant_id"]] = v
                        merged = dict(products_by_id[pid])
                        merged["variants"] = list(existing_vars.values())
                        products_by_id[pid] = merged
                    else:
                        products_by_id[pid] = prod

        return {
            "collections": list(collections_by_id.values()),
            "products": list(products_by_id.values()),
        }

    def _hydrate_asset(self, raw_asset: dict[str, Any]) -> SourceAsset:
        asset = SourceAsset.model_validate(raw_asset)
        local_path = self._resolve_raw_path(asset.path_or_url)
        if local_path.is_file():
            st = local_path.stat()
            cache_key = (str(local_path), st.st_mtime_ns, st.st_size)
            cached = self._asset_meta_cache.get(cache_key)
            if cached is not None:
                sha, width, height = cached
            else:
                sha = compute_file_sha256(local_path)
                width = asset.width
                height = asset.height
                # Always verify actual pixel dimensions on disk rather than trusting declared metadata blindly
                if asset.media_type == AssetMediaType.IMAGE:
                    try:
                        with Image.open(local_path) as img:
                            width, height = img.size
                    except Exception:
                        pass
                if len(self._asset_meta_cache) >= self._max_meta_cache_entries:
                    self._asset_meta_cache.clear()
                self._asset_meta_cache[cache_key] = (sha, width, height)
            asset = asset.model_copy(update={"sha256": sha, "width": width, "height": height})
        return asset

    def _resolve_raw_path(self, path_or_url: str) -> Path:
        p = Path(path_or_url)
        if not p.is_absolute() and self._root is not None:
            p = (self._root / p).resolve()
        else:
            p = p.resolve()
        return p

    def _hydrate_product(self, raw: dict[str, Any]) -> Product:
        product = Product.model_validate(raw)
        hydrated_variants: list[ProductVariant] = []
        for variant in product.variants:
            if variant.product_id != product.product_id:
                raise BuilderError(
                    BuilderErrorCode.OWNERSHIP_VIOLATION,
                    f"Variant {variant.variant_id} declares mismatched product_id {variant.product_id}",
                    http_status=409,
                )
            assets = [self._hydrate_asset(a.model_dump()) for a in variant.assets]
            hydrated_variants.append(variant.model_copy(update={"assets": assets}))
        return product.model_copy(update={"variants": hydrated_variants})

    def list_collections(self) -> list[Collection]:
        data = self._load_raw_catalog()
        return [Collection.model_validate(c) for c in data.get("collections", [])]

    def list_products(self, collection_id: str) -> list[Product]:
        data = self._load_raw_catalog()
        results: list[Product] = []
        for raw in data.get("products", []):
            if raw.get("collection_id") == collection_id:
                results.append(self._hydrate_product(raw))
        return results

    def get_product(self, product_id: str) -> Product:
        data = self._load_raw_catalog()
        for raw in data.get("products", []):
            if raw.get("product_id") == product_id:
                return self._hydrate_product(raw)
        raise BuilderError(
            BuilderErrorCode.NOT_FOUND,
            f"Product '{product_id}' was not found in the active catalog.",
            http_status=404,
            details={"product_id": product_id},
        )

    def list_variants(self, product_id: str) -> list[ProductVariant]:
        return self.get_product(product_id).variants

    def get_variant(self, product_id: str, variant_id: str) -> ProductVariant:
        product = self.get_product(product_id)
        for variant in product.variants:
            if variant.variant_id == variant_id:
                return variant
        raise BuilderError(
            BuilderErrorCode.NOT_FOUND,
            f"Variant '{variant_id}' was not found under product '{product_id}'.",
            http_status=404,
            details={"product_id": product_id, "variant_id": variant_id},
        )

    def resolve_asset_local_path(self, asset: SourceAsset) -> Path:
        path = self._resolve_raw_path(asset.path_or_url)
        if not path.is_file():
            raise BuilderError(
                BuilderErrorCode.MISSING_PRODUCT_ASSETS,
                f"Source asset file is missing or unreadable: {asset.asset_id}",
                http_status=404,
                details={"asset_id": asset.asset_id, "path": str(path)},
            )
        return path
