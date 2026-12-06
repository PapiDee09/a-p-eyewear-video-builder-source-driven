"""Dynamic catalog adapters and readiness evaluation."""

from eyewear_video_builder.catalog.base import CatalogAdapter, compute_file_sha256
from eyewear_video_builder.catalog.filesystem_adapter import FilesystemCatalogAdapter
from eyewear_video_builder.catalog.http_adapter import HttpCatalogAdapter
from eyewear_video_builder.catalog.readiness import (
    assert_motion_supported,
    evaluate_readiness,
    parse_kinematics,
)

__all__ = [
    "CatalogAdapter",
    "FilesystemCatalogAdapter",
    "HttpCatalogAdapter",
    "assert_motion_supported",
    "compute_file_sha256",
    "evaluate_readiness",
    "parse_kinematics",
]
