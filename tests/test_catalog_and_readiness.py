"""Acceptance Tests #1 & #8: Dynamic Foldables catalog discovery and reconstruction readiness gating."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from eyewear_video_builder.catalog.filesystem_adapter import FilesystemCatalogAdapter
from eyewear_video_builder.catalog.readiness import assert_motion_supported, evaluate_readiness
from eyewear_video_builder.errors import BuilderError, BuilderErrorCode
from eyewear_video_builder.models.motion import MotionProfile, ReconstructionLevel


def test_dynamic_catalog_loads_new_products_without_hardcoding(fixture_env):
    catalog_root: Path = fixture_env["catalog_root"]
    adapter = FilesystemCatalogAdapter(catalog_root)

    cols = adapter.list_collections()
    assert len(cols) == 1
    assert cols[0].collection_id == "col_foldables_fixture"

    products = adapter.list_products("col_foldables_fixture")
    assert {p.product_id for p in products} == {"prod_fold_alpha", "prod_fold_minimal"}

    # Dynamically add a new Foldables product to the backend manifest and verify immediate discovery
    manifest_path = catalog_root / "catalog.json"
    doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    doc["products"].append(
        {
            "product_id": "prod_fold_dynamic_new",
            "collection_id": "col_foldables_fixture",
            "name": "Dynamically Added Foldable",
            "is_foldable": True,
            "variants": [],
        }
    )
    manifest_path.write_text(json.dumps(doc), encoding="utf-8")

    products_after = adapter.list_products("col_foldables_fixture")
    assert "prod_fold_dynamic_new" in {p.product_id for p in products_after}


def test_empty_catalog_root_returns_empty_not_hardcoded_products(tmp_path: Path):
    adapter = FilesystemCatalogAdapter(tmp_path / "nonexistent")
    assert adapter.list_collections() == []


def test_readiness_distinguishes_level_a_level_b_and_blocks_fake_360_and_folding(fixture_env):
    state = fixture_env["state"]

    # Multi-view product with verified kinematics -> Level B + folding enabled, 360 still blocked
    alpha = state.catalog.get_product("prod_fold_alpha")
    var_obs = state.catalog.get_variant("prod_fold_alpha", "var_alpha_obsidian")
    r_alpha = evaluate_readiness(alpha, var_obs)

    assert r_alpha.supported_level == ReconstructionLevel.LEVEL_B_MULTIVIEW
    assert r_alpha.folding_kinematics_verified is True
    assert r_alpha.supports_4k_native is False  # 1280x720 source cannot falsely claim 4K

    # Supported motions pass
    assert_motion_supported(r_alpha, MotionProfile.STRAIGHT_FRONT_REVEAL)
    assert_motion_supported(r_alpha, MotionProfile.CONTROLLED_HORIZONTAL_ROTATION)
    assert_motion_supported(r_alpha, MotionProfile.FOLDING_DEMONSTRATION)
    assert_motion_supported(r_alpha, MotionProfile.UNFOLDING_DEMONSTRATION)

    # Full 360 without verified Level C 3D or full turntable must be BLOCKED
    with pytest.raises(BuilderError) as exc_360:
        assert_motion_supported(r_alpha, MotionProfile.FULL_360_ROTATION)
    assert exc_360.value.code == BuilderErrorCode.UNSUPPORTED_RECONSTRUCTION_LEVEL

    # Single-photo product without kinematics -> Level A only; folding & horizontal rotation BLOCKED
    minimal = state.catalog.get_product("prod_fold_minimal")
    var_min = state.catalog.get_variant("prod_fold_minimal", "var_min_single")
    r_min = evaluate_readiness(minimal, var_min)

    assert r_min.supported_level == ReconstructionLevel.LEVEL_A_PHOTOGRAPHIC
    assert r_min.folding_kinematics_verified is False

    assert_motion_supported(r_min, MotionProfile.STRAIGHT_FRONT_REVEAL)
    with pytest.raises(BuilderError) as exc_fold:
        assert_motion_supported(r_min, MotionProfile.FOLDING_DEMONSTRATION)
    assert exc_fold.value.code == BuilderErrorCode.UNSUPPORTED_FOLDING_GEOMETRY

    with pytest.raises(BuilderError) as exc_rot:
        assert_motion_supported(r_min, MotionProfile.CONTROLLED_HORIZONTAL_ROTATION)
    assert exc_rot.value.code == BuilderErrorCode.INSUFFICIENT_SOURCE_ANGLES
