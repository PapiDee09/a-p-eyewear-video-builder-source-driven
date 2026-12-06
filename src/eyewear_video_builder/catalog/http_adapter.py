"""HTTP REST adapter for connecting directly to the live A&P backend API."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import httpx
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


class HttpCatalogAdapter(CatalogAdapter):
    """Connects dynamically to an A&P backend REST service and caches read-only asset copies locally."""

    def __init__(
        self,
        base_url: str,
        cache_dir: Path,
        *,
        auth_token: str | None = None,
        timeout_seconds: float = 20.0,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._cache_dir = cache_dir.resolve()
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        self._headers = {"Accept": "application/json"}
        if auth_token:
            self._headers["Authorization"] = f"Bearer {auth_token}"
        self._timeout = timeout_seconds

    def source_root_path(self) -> Path | None:
        return self._cache_dir

    def _get_json(self, path: str) -> Any:
        url = f"{self._base_url}{path}"
        try:
            with httpx.Client(timeout=self._timeout, headers=self._headers) as client:
                resp = client.get(url)
                if resp.status_code == 404:
                    raise BuilderError(
                        BuilderErrorCode.NOT_FOUND,
                        f"A&P backend resource not found: {path}",
                        http_status=404,
                    )
                resp.raise_for_status()
                return resp.json()
        except BuilderError:
            raise
        except Exception as exc:
            raise BuilderError(
                BuilderErrorCode.CATALOG_UNAVAILABLE,
                f"Failed to retrieve catalog data from A&P backend ({path}): {exc}",
                http_status=502,
            ) from exc

    def list_collections(self) -> list[Collection]:
        payload = self._get_json("/collections")
        items = payload.get("collections", payload) if isinstance(payload, dict) else payload
        return [Collection.model_validate(item) for item in items]

    def list_products(self, collection_id: str) -> list[Product]:
        payload = self._get_json(f"/collections/{collection_id}/products")
        items = payload.get("products", payload) if isinstance(payload, dict) else payload
        return [Product.model_validate(item) for item in items]

    def get_product(self, product_id: str) -> Product:
        payload = self._get_json(f"/products/{product_id}")
        return Product.model_validate(payload)

    def list_variants(self, product_id: str) -> list[ProductVariant]:
        payload = self._get_json(f"/products/{product_id}/variants")
        items = payload.get("variants", payload) if isinstance(payload, dict) else payload
        return [ProductVariant.model_validate(item) for item in items]

    def get_variant(self, product_id: str, variant_id: str) -> ProductVariant:
        payload = self._get_json(f"/products/{product_id}/variants/{variant_id}")
        variant = ProductVariant.model_validate(payload)
        if variant.product_id != product_id:
            raise BuilderError(
                BuilderErrorCode.OWNERSHIP_VIOLATION,
                f"Backend returned variant {variant_id} belonging to product {variant.product_id}, expected {product_id}",
                http_status=409,
            )
        return variant

    def resolve_asset_local_path(self, asset: SourceAsset) -> Path:
        url = asset.path_or_url
        if not (url.startswith("http://") or url.startswith("https://")):
            local = Path(url).resolve()
            if not local.is_file():
                raise BuilderError(
                    BuilderErrorCode.MISSING_PRODUCT_ASSETS,
                    f"Source asset missing: {asset.asset_id}",
                    http_status=404,
                )
            return local

        ext = Path(url.split("?")[0]).suffix or ".png"
        digest = hashlib.sha256(f"{asset.asset_id}:{url}".encode("utf-8")).hexdigest()[:24]
        cached_path = self._cache_dir / f"{asset.asset_id}_{digest}{ext}"
        if not cached_path.is_file():
            try:
                with httpx.Client(timeout=self._timeout, headers=self._headers) as client:
                    resp = client.get(url)
                    resp.raise_for_status()
                    tmp = cached_path.with_suffix(ext + ".tmp")
                    tmp.write_bytes(resp.content)
                    tmp.replace(cached_path)
            except Exception as exc:
                raise BuilderError(
                    BuilderErrorCode.MISSING_PRODUCT_ASSETS,
                    f"Failed to download source asset '{asset.asset_id}': {exc}",
                    http_status=502,
                ) from exc

        actual_sha = compute_file_sha256(cached_path)
        if asset.sha256 and asset.sha256.lower() != actual_sha.lower():
            raise BuilderError(
                BuilderErrorCode.SOURCE_IMMUTABILITY_VIOLATION,
                f"SHA-256 mismatch for source asset '{asset.asset_id}'",
                http_status=409,
                details={"expected": asset.sha256, "actual": actual_sha},
            )
        if asset.media_type == AssetMediaType.IMAGE and (asset.width is None or asset.height is None):
            with Image.open(cached_path) as img:
                asset.width, asset.height = img.size
        return cached_path
