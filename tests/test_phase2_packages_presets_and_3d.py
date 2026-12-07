"""Phase II Verification Suite: Reusable Packages, Presets, Frame Editing, Still Exports, Bounded Memory & Level C 3D."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from eyewear_video_builder.catalog.base import compute_file_sha256
from eyewear_video_builder.catalog.filesystem_adapter import FilesystemCatalogAdapter
from eyewear_video_builder.catalog.package_importer import (
    export_product_package_zip,
    import_local_folder,
    import_product_package_zip,
)
from eyewear_video_builder.catalog.readiness import assert_motion_supported, evaluate_readiness
from eyewear_video_builder.engine.encoder import probe_video_stream
from eyewear_video_builder.engine.pipeline import EyewearRenderPipeline
from eyewear_video_builder.engine.renderer_3d import (
    SoftwareMesh3DRenderer,
    diagnose_3d_renderers,
    inspect_3d_mesh,
    verify_3d_model_against_photos,
)
from eyewear_video_builder.engine.segmentation import ComponentMaskManager, load_rgba_image
from eyewear_video_builder.engine.temple_recolor import apply_frame_recoloring
from eyewear_video_builder.errors import BuilderError, BuilderErrorCode
from eyewear_video_builder.models.catalog import (
    AssetMediaType,
    FoldState,
    Product,
    ProductVariant,
    SourceAsset,
    ViewAngle,
)
from eyewear_video_builder.models.components import PROTECTED_COMPONENTS, EyewearComponent
from eyewear_video_builder.models.customization import (
    FrameColorConfig,
    LensColorConfig,
    SingleTempleColor,
    StudioBackgroundMode,
    StudioEnvironmentConfig,
    TempleColorConfig,
)
from eyewear_video_builder.models.motion import MechanicalMotionMode, MotionProfile, ReconstructionLevel
from eyewear_video_builder.models.render import (
    AspectRatio,
    OutputFormat,
    OutputSpec,
    RenderMode,
    ResolutionPreset,
)
from eyewear_video_builder.screening.fidelity import screen_rendered_video
from tests.fixtures.synthetic_3d_eyewear import (
    render_matching_synthetic_photos_from_glb,
    write_synthetic_eyewear_glb,
    write_synthetic_eyewear_obj,
)
from tests.fixtures.synthetic_eyewear_fixture import _create_front_or_angled_view


def test_reusable_local_folder_import_preserves_originals_and_zip_roundtrip(tmp_path: Path):
    src_folder = tmp_path / "external_brand_photos"
    p_front, _ = _create_front_or_angled_view(src_folder, "front", view_mode="front")
    p_l3q, _ = _create_front_or_angled_view(src_folder, "left_3q", view_mode="left_3q")
    p_r3q, _ = _create_front_or_angled_view(src_folder, "right_3q", view_mode="right_3q")
    sha_front_before = compute_file_sha256(p_front)

    catalog_root = tmp_path / "workspace_catalog"
    manifest = import_local_folder(
        source_folder=src_folder,
        catalog_root=catalog_root,
        brand_name="Solstice Optics",
        collection_name="Aero Collection",
        product_name="Aero Classic 01",
        variant_name="Matte Slate",
        is_foldable=False,
        is_synthetic_fixture=True,
    )
    # Originals untouched
    assert compute_file_sha256(p_front) == sha_front_before

    # Dynamically discovered by FilesystemCatalogAdapter without editing Python code
    adapter = FilesystemCatalogAdapter(catalog_root)
    cols = adapter.list_collections()
    assert any(c.brand_name == "Solstice Optics" for c in cols)
    prod = adapter.get_product(manifest.product.product_id)
    var = prod.variants[0]
    readiness = evaluate_readiness(prod, var, catalog=adapter)
    assert readiness.supported_level == ReconstructionLevel.LEVEL_B_MULTIVIEW

    # Export to ZIP package and re-import into a brand new workspace catalog
    pkg_zip = tmp_path / "aero_package.zip"
    export_product_package_zip(
        collection=cols[0],
        product=prod,
        variant=var,
        resolve_asset_path=adapter.resolve_asset_local_path,
        output_zip_path=pkg_zip,
    )
    assert pkg_zip.is_file()

    catalog_root_2 = tmp_path / "workspace_catalog_2"
    reimported = import_product_package_zip(pkg_zip, catalog_root_2)
    adapter2 = FilesystemCatalogAdapter(catalog_root_2)
    prod2 = adapter2.get_product(reimported.product.product_id)
    assert len(prod2.variants[0].assets) == 3

    # Zip-slip path traversal archive MUST be rejected
    evil_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil_zip, "w") as zf:
        zf.writestr("../../escape.txt", "blocked")
    with pytest.raises(BuilderError) as exc:
        import_product_package_zip(evil_zip, catalog_root_2)
    assert exc.value.code == BuilderErrorCode.SOURCE_IMMUTABILITY_VIOLATION


def test_front_frame_and_bridge_recoloring_isolates_unrelated_components(fixture_env):
    state = fixture_env["state"]
    variant = state.catalog.get_variant("prod_fold_alpha", "var_alpha_obsidian")
    front_asset = next(a for a in variant.assets if a.asset_id == "ast_alpha_front")
    asset_path = state.catalog.resolve_asset_local_path(front_asset)
    _, masks = state.mask_manager.create_or_extract_bundle(front_asset, asset_path)
    orig = load_rgba_image(asset_path)

    frame_cfg = FrameColorConfig(
        front_frame=SingleTempleColor(enabled=True, hex_code="#1F5E4B"),
        bridge_linked_to_frame=False,
        bridge=SingleTempleColor(enabled=False),
    )
    out = apply_frame_recoloring(orig, masks, frame_cfg)

    # Front frame shifted to green
    ff_idx = masks[EyewearComponent.FRONT_FRAME] > 127
    ff_rgb = out[:, :, :3][ff_idx].astype(np.float32)
    assert float(ff_rgb[:, 1].mean()) > float(ff_rgb[:, 0].mean()) + 12.0

    # Bridge, temples, lenses, logos & hinges remain 100% untouched
    for untouched in (
        EyewearComponent.BRIDGE,
        EyewearComponent.LEFT_TEMPLE,
        EyewearComponent.RIGHT_TEMPLE,
        EyewearComponent.LEFT_LENS,
        EyewearComponent.RIGHT_LENS,
        *PROTECTED_COMPONENTS,
    ):
        idx = masks[untouched] > 127
        if int(idx.sum()) == 0:
            continue
        diff = float(np.abs(orig[:, :, :3][idx].astype(np.float32) - out[:, :, :3][idx].astype(np.float32)).max())
        assert diff == 0.0, f"Frame recolor leaked into {untouched.value} (diff={diff})"


def test_still_image_exports_and_bounded_memory_telemetry(fixture_env):
    state = fixture_env["state"]
    product = state.catalog.get_product("prod_fold_alpha")
    variant = state.catalog.get_variant("prod_fold_alpha", "var_alpha_obsidian")
    out_dir = fixture_env["tmp_path"] / "still_exports"

    art = state.pipeline.render_video(
        product,
        variant,
        motion_profile=MotionProfile.STRAIGHT_FRONT_REVEAL,
        temple_colors=TempleColorConfig(),
        lens_colors=LensColorConfig(),
        studio=StudioEnvironmentConfig(background_mode=StudioBackgroundMode.PURE_WHITE),
        output_spec=OutputSpec(
            resolution=ResolutionPreset.PREVIEW_720P,
            aspect_ratio=AspectRatio.PRODUCT_4_5,
            duration_seconds=0.0,
            format=OutputFormat.STILL_PNG,
            mode=RenderMode.PRODUCTION,
        ),
        output_dir=out_dir,
        basename="alpha_still",
    )
    assert Path(art.media.output_path).is_file()
    assert art.media.frame_count == 1
    assert art.media.peak_rss_mb > 0.0
    assert art.media.reconstruction_level == ReconstructionLevel.LEVEL_B_MULTIVIEW.value
    # Bounded-memory check: CompactFrameTelemetry never retains frame_rgba arrays
    assert len(art.frame_telemetry) == 1
    assert not hasattr(art.frame_telemetry[0], "frame_rgba")

    # Transparent JPG MUST be rejected
    with pytest.raises(BuilderError) as exc:
        state.pipeline.render_video(
            product,
            variant,
            motion_profile=MotionProfile.STRAIGHT_FRONT_REVEAL,
            temple_colors=TempleColorConfig(),
            lens_colors=LensColorConfig(),
            studio=StudioEnvironmentConfig(background_mode=StudioBackgroundMode.TRANSPARENT),
            output_spec=OutputSpec(resolution=ResolutionPreset.PREVIEW_720P, format=OutputFormat.STILL_JPG),
            output_dir=out_dir,
            basename="bad_jpg",
        )
    assert exc.value.code == BuilderErrorCode.UNSUPPORTED_TRANSPARENCY_FORMAT


def test_reusable_production_presets_api_and_readiness_gating(fixture_env):
    client = fixture_env["client"]

    # Diagnostics reports hardware, ffmpeg & 3D renderer status cleanly
    diag = client.get("/api/diagnostics").json()
    assert diag["ffmpeg_available"] is True
    assert diag["renderers_3d"]["software_cpu_mesh_v2"]["available"] is True
    assert "level_c_verified_3d" in diag["minimum_asset_requirements"]

    # All 14 built-in presets evaluated against minimal single-photo variant
    resp = client.get("/api/presets", params={"product_id": "prod_fold_minimal", "variant_id": "var_min_single"})
    assert resp.status_code == 200
    presets = resp.json()["presets"]
    assert len(presets) >= 14
    by_id = {item["preset"]["preset_id"]: item for item in presets}
    assert by_id["preset_front_reveal"]["supported"] is True
    assert by_id["preset_folding_demo"]["supported"] is False
    assert by_id["preset_verified_turntable"]["supported"] is False
    assert len(by_id["preset_verified_turntable"]["reason"]) > 10

    # Duplicate, export, and import portable preset stripping product-specific fields
    dup = client.post("/api/presets/preset_pure_white_studio/duplicate").json()
    assert dup["builtin"] is False
    exp = client.get(f"/api/presets/{dup['preset_id']}/export")
    assert exp.status_code == 200
    exported_payload = exp.json()
    exported_payload["product_id"] = "should_be_stripped"
    exported_payload["kinematics_spec"] = {"invalid": True}
    imp = client.post("/api/presets/import", json=exported_payload).json()
    assert "product_id" not in imp and "kinematics_spec" not in imp


def test_level_c_genuine_3d_mesh_ingestion_photo_verification_and_3d_rigid_folding(tmp_path: Path):
    glb_path = write_synthetic_eyewear_glb(tmp_path / "models" / "synthetic_eyewear.glb")
    obj_path = write_synthetic_eyewear_obj(tmp_path / "models" / "synthetic_eyewear.obj")

    # Inspect both GLB and OBJ meshes
    glb_insp = inspect_3d_mesh(glb_path)
    obj_insp = inspect_3d_mesh(obj_path)
    assert glb_insp.valid_for_eyewear_rendering is True
    assert obj_insp.valid_for_eyewear_rendering is True
    assert "front_frame" in glb_insp.detected_components
    assert "left_temple" in glb_insp.detected_components
    assert "logos_inscriptions" in glb_insp.protected_components_present

    # Render matching multi-angle synthetic reference photos from the GLB
    photo_paths = render_matching_synthetic_photos_from_glb(glb_path, tmp_path / "photos")

    # Build catalog with GLB + photos
    cat_root = tmp_path / "cat3d"
    cat_root.mkdir(parents=True, exist_ok=True)
    prod_id, var_id = "prod_synth_3d", "var_synth_3d_01"

    model_asset = SourceAsset(
        asset_id="ast_model_glb",
        product_id=prod_id,
        variant_id=var_id,
        media_type=AssetMediaType.MODEL_3D,
        view_angle=ViewAngle.FRONT,
        path_or_url=str(glb_path),
        sha256=compute_file_sha256(glb_path),
    )
    img_assets = [
        SourceAsset(
            asset_id=f"ast_{k}",
            product_id=prod_id,
            variant_id=var_id,
            media_type=AssetMediaType.IMAGE,
            view_angle=ViewAngle(k),
            fold_state=FoldState.FOLDED if k == "folded" else FoldState.UNFOLDED,
            path_or_url=str(p),
            sha256=compute_file_sha256(p),
        )
        for k, p in photo_paths.items()
    ]

    # Run real multi-angle projection verification to generate cryptographic receipt
    receipt = verify_3d_model_against_photos(
        product_id=prod_id,
        variant_id=var_id,
        model_asset=model_asset,
        model_path=glb_path,
        photo_assets=[(a, Path(a.path_or_url)) for a in img_assets],
        renderer=SoftwareMesh3DRenderer(),
    )
    assert receipt.verified is True
    assert receipt.mean_silhouette_iou >= 0.85
    assert len(receipt.receipt_digest) == 64

    verified_model_asset = model_asset.model_copy(
        update={
            "verified_3d_projection": True,
            "metadata": {"verification_receipt": receipt.model_dump()},
        }
    )
    manifest = {
        "collections": [{"collection_id": "col_3d", "name": "3D Synthetic", "slug": "3d-synth", "is_foldable_collection": True}],
        "products": [
            {
                "product_id": prod_id,
                "collection_id": "col_3d",
                "name": "Synthetic 3D Foldable",
                "is_foldable": True,
                "has_folding_kinematics": True,
                "is_synthetic_fixture": True,
                "kinematics_spec": {
                    "product_id": prod_id,
                    "mechanism_type": "classic_temple_fold_3d",
                    "verified": True,
                    "verified_by": "test_3d_calibration",
                    "unfolded_asset_id": "ast_front",
                    "folded_asset_id": "ast_folded",
                    "left_hinge": {"joint_id": "lh", "pivot_norm_x": 0.25, "pivot_norm_y": 0.5, "pivot_3d_xyz": [-0.066, 0.007, -0.002], "fold_order": 1, "side": "left"},
                    "right_hinge": {"joint_id": "rh", "pivot_norm_x": 0.75, "pivot_norm_y": 0.5, "pivot_3d_xyz": [0.066, -0.004, -0.002], "fold_order": 2, "side": "right"},
                },
                "variants": [
                    {
                        "variant_id": var_id,
                        "product_id": prod_id,
                        "collection_id": "col_3d",
                        "sku": "SYN-3D-01",
                        "name": "Synthetic 3D Variant",
                        "is_synthetic_fixture": True,
                        "assets": [a.model_dump() for a in img_assets] + [verified_model_asset.model_dump()],
                    }
                ],
            }
        ],
    }
    (cat_root / "catalog.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    adapter = FilesystemCatalogAdapter(cat_root)
    prod = adapter.get_product(prod_id)
    var = adapter.get_variant(prod_id, var_id)
    readiness = evaluate_readiness(prod, var, catalog=adapter)

    assert readiness.supported_level == ReconstructionLevel.LEVEL_C_VERIFIED_3D
    assert readiness.mechanical_motion_mode == MechanicalMotionMode.VERIFIED_3D_RIGID_BODY
    assert_motion_supported(readiness, MotionProfile.FULL_360_ROTATION)
    assert_motion_supported(readiness, MotionProfile.FOLDING_DEMONSTRATION)

    # Render genuine Level C 3D rigid-body folding video & 360 rotation video
    pipeline = EyewearRenderPipeline(adapter, ComponentMaskManager(tmp_path / "masks"))
    spec = OutputSpec(resolution=ResolutionPreset.PREVIEW_720P, aspect_ratio=AspectRatio.SQUARE_1_1, fps=24, duration_seconds=1.0)
    art_fold = pipeline.render_video(
        prod,
        var,
        motion_profile=MotionProfile.FOLDING_DEMONSTRATION,
        temple_colors=TempleColorConfig(linked=True, left=SingleTempleColor(enabled=True, hex_code="#8B1E2D")),
        lens_colors=LensColorConfig(),
        studio=StudioEnvironmentConfig(),
        output_spec=spec,
        output_dir=tmp_path / "out_3d_fold",
        basename="synth_3d_fold",
    )
    probed = probe_video_stream(Path(art_fold.media.output_path))
    assert probed["codec"] == "h264"
    assert art_fold.media.mechanical_motion_mode == MechanicalMotionMode.VERIFIED_3D_RIGID_BODY.value
    assert all(f.mechanical_telemetry.hinge_attached for f in art_fold.frame_telemetry if f.mechanical_telemetry)
    assert all(not f.mechanical_telemetry.collision_detected for f in art_fold.frame_telemetry if f.mechanical_telemetry)

    # Confirm 3D diagnostics never crash even when Blender Metal is unsupported on host
    d3d = diagnose_3d_renderers()
    assert d3d["software_cpu_mesh_v2"]["available"] is True
