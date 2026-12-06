"""Abstract dynamic catalog adapter for A&P collections, products, variants, and source assets."""

from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from pathlib import Path

from eyewear_video_builder.errors import BuilderError, BuilderErrorCode
from eyewear_video_builder.models.catalog import Collection, Product, ProductVariant, SourceAsset


def compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class CatalogAdapter(ABC):
    """Dynamic backend interface. Never hardcodes products, colours, or paths."""

    @abstractmethod
    def list_collections(self) -> list[Collection]:
        raise NotImplementedError

    @abstractmethod
    def list_products(self, collection_id: str) -> list[Product]:
        raise NotImplementedError

    @abstractmethod
    def get_product(self, product_id: str) -> Product:
        raise NotImplementedError

    @abstractmethod
    def list_variants(self, product_id: str) -> list[ProductVariant]:
        raise NotImplementedError

    @abstractmethod
    def get_variant(self, product_id: str, variant_id: str) -> ProductVariant:
        raise NotImplementedError

    @abstractmethod
    def resolve_asset_local_path(self, asset: SourceAsset) -> Path:
        """Resolve a verified read-only local filesystem path for processing."""
        raise NotImplementedError

    def verify_source_immutability(self, target_path: Path) -> None:
        """Ensure the builder never writes inside a source asset directory."""
        source_root = self.source_root_path()
        if source_root is None:
            return
        try:
            target_path.resolve().relative_to(source_root.resolve())
        except ValueError:
            return
        raise BuilderError(
            BuilderErrorCode.SOURCE_IMMUTABILITY_VIOLATION,
            f"Refusing to write inside authoritative source asset directory: {source_root}",
            http_status=403,
            details={"target_path": str(target_path), "source_root": str(source_root)},
        )

    def source_root_path(self) -> Path | None:
        return None
