"""Reconstruction level evaluator and motion eligibility gatekeeper (Sections 04, 05, 08).

Enforces the actual technical meaning of Levels A, B, and C:
- Level A: Source-preserving photographic compositing
- Level B: Verified multi-view registration, angular coverage, duplicate/identity checks
- Level C: Genuine verified 3D mesh with cryptographic multi-view photographic verification receipt
  (bare `verified_3d_projection=True` boolean flags are strictly rejected)
- Native 4K enforcement validates actual usable foreground resolution and crop path on disk
"""

from __future__ import annotations

from pathlib import Path

from eyewear_video_builder.catalog.base import CatalogAdapter
from eyewear_video_builder.errors import BuilderError, BuilderErrorCode
from eyewear_video_builder.models.catalog import (
    AssetMediaType,
    Product,
    ProductVariant,
    SourceAsset,
    ViewAngle,
)
from eyewear_video_builder.models.motion import (
    FoldablesKinematicsSpec,
    MechanicalMotionMode,
    MotionEligibility,
    MotionProfile,
    ReadinessReport,
    ReconstructionLevel,
)

RECOMMENDED_VIEWS: tuple[ViewAngle, ...] = (
    ViewAngle.FRONT,
    ViewAngle.LEFT_THREE_QUARTER,
    ViewAngle.RIGHT_THREE_QUARTER,
    ViewAngle.LEFT_SIDE,
    ViewAngle.RIGHT_SIDE,
    ViewAngle.FOLDED,
)


def parse_kinematics(product: Product) -> FoldablesKinematicsSpec | None:
    if not product.kinematics_spec:
        return None
    try:
        spec = FoldablesKinematicsSpec.model_validate(product.kinematics_spec)
        if spec.product_id != product.product_id:
            return None
        return spec
    except Exception:
        return None


def evaluate_readiness(
    product: Product,
    variant: ProductVariant,
    *,
    catalog: CatalogAdapter | None = None,
    signing_secret: str = "eyb-level-c-receipt-v2",
) -> ReadinessReport:
    """Strictly determine supported reconstruction level (A/B/C) and eligible motion profiles."""
    from eyewear_video_builder.engine.multiview import validate_multiview_set
    from eyewear_video_builder.engine.renderer_3d import validate_3d_verification_receipt

    images: list[SourceAsset] = [a for a in variant.assets if a.media_type == AssetMediaType.IMAGE]
    videos: list[SourceAsset] = [a for a in variant.assets if a.media_type == AssetMediaType.VIDEO]
    models_3d: list[SourceAsset] = [a for a in variant.assets if a.media_type == AssetMediaType.MODEL_3D]
    available_views_set = {a.view_angle for a in images}
    available_views = sorted(v.value for v in available_views_set)
    missing_recommended = [v.value for v in RECOMMENDED_VIEWS if v not in available_views_set]

    # Resolve local paths if catalog adapter is provided so we inspect real pixels on disk
    asset_paths: dict[str, Path] = {}
    if catalog is not None:
        for asset in images:
            try:
                asset_paths[asset.asset_id] = catalog.resolve_asset_local_path(asset)
            except Exception:
                pass

    # Level B multi-view registration, angular coverage, duplicate & identity audit
    mv_result = validate_multiview_set(product, variant, asset_paths=asset_paths or None)

    # Determine actual image dimensions AND usable foreground resolution (not just declared metadata)
    max_w = 0
    max_h = 0
    usable_w = 0
    usable_h = 0
    for asset in images:
        m = mv_result.per_asset_metrics.get(asset.asset_id)
        if m is not None:
            aw, ah = m.width, m.height
            uw, uh = m.usable_fg_width, m.usable_fg_height
        else:
            aw = asset.width or 0
            ah = asset.height or 0
            uw = asset.usable_foreground_width if asset.usable_foreground_width is not None else aw
            uh = asset.usable_foreground_height if asset.usable_foreground_height is not None else ah
        max_w = max(max_w, aw)
        max_h = max(max_h, ah)
        usable_w = max(usable_w, uw)
        usable_h = max(usable_h, uh)

    # Strict native-only 4K readiness:
    # Must have true 4K image dimensions (>=3840x2160 or >=2160x2160 for square) AND usable foreground >= 2600px
    # (prevents a tiny 600px product pasted on a 4000x3000 white canvas from falsely claiming native 4K).
    supports_4k_native = (
        max_w >= 3840
        and max_h >= 2160
        and usable_w >= 2600
        and usable_h >= 900
    )

    # Level C genuine evidence-based 3D verification (NEVER trusts bare boolean verified_3d_projection=True)
    verified_3d = False
    verified_3d_asset_id: str | None = None
    verified_3d_messages: list[str] = []
    false_3d_flag_detected = False
    for model in models_3d:
        ok_3d, msg_3d, _receipt = validate_3d_verification_receipt(
            model,
            product_id=product.product_id,
            variant_id=variant.variant_id,
            image_assets=images,
            signing_secret=signing_secret,
        )
        verified_3d_messages.append(msg_3d)
        if ok_3d:
            verified_3d = True
            verified_3d_asset_id = model.asset_id
            break
        elif model.verified_3d_projection:
            false_3d_flag_detected = True

    has_multiview = mv_result.valid_multiview
    has_full_turntable = mv_result.valid_full_360_turntable

    if not images:
        supported_level = ReconstructionLevel.INSUFFICIENT
    elif verified_3d:
        supported_level = ReconstructionLevel.LEVEL_C_VERIFIED_3D
    elif has_multiview:
        supported_level = ReconstructionLevel.LEVEL_B_MULTIVIEW
    else:
        supported_level = ReconstructionLevel.LEVEL_A_PHOTOGRAPHIC

    # Foldables mechanical kinematics verification & explicit mode differentiation
    kinematics = parse_kinematics(product)
    asset_ids = {a.asset_id for a in images}
    folding_verified = False
    folding_missing: list[str] = []
    mechanical_mode = MechanicalMotionMode.UNSUPPORTED

    if kinematics is None:
        folding_missing.append("missing_product_kinematics_spec")
    else:
        ok_kin, missing = kinematics.is_executable()
        folding_missing.extend(missing)
        if kinematics.unfolded_asset_id and kinematics.unfolded_asset_id not in asset_ids:
            folding_missing.append(f"unfolded_asset_missing_in_variant:{kinematics.unfolded_asset_id}")
        if kinematics.folded_asset_id and kinematics.folded_asset_id not in asset_ids:
            folding_missing.append(f"folded_asset_missing_in_variant:{kinematics.folded_asset_id}")
        folding_verified = ok_kin and len(folding_missing) == 0
        if folding_verified:
            mechanical_mode = (
                MechanicalMotionMode.VERIFIED_3D_RIGID_BODY
                if verified_3d
                else MechanicalMotionMode.PHOTOGRAPHIC_APPROXIMATION
            )

    warnings: list[str] = []
    if not images:
        if videos:
            warnings.append(
                f"No still photographs attached ({len(videos)} authentic source video(s) ready for Source-Video Recolouring & Studio Replacement)."
            )
        else:
            warnings.append("No verified source photographs are attached to this product variant.")
    if not supports_4k_native and images:
        warnings.append(
            f"Native 4K UHD blocked: source max {max_w}x{max_h} (usable foreground {usable_w}x{usable_h}) "
            f"cannot produce un-upscaled native 4K output."
        )
    if models_3d and not verified_3d:
        warnings.extend(verified_3d_messages)
    if mv_result.warnings:
        warnings.extend(mv_result.warnings)
    if product.is_foldable and not folding_verified:
        warnings.append(
            "Foldables mechanical folding/unfolding is disabled until verified hinge kinematics and folded/unfolded references are supplied."
        )
    elif folding_verified and mechanical_mode == MechanicalMotionMode.PHOTOGRAPHIC_APPROXIMATION:
        warnings.append(
            "Folding/unfolding uses source-driven photographic approximation (NOT verified 3D rigid-body motion); intermediate frames require human review."
        )

    def has_any(*views: ViewAngle) -> bool:
        return any(v in available_views_set for v in views)

    eligibility: list[MotionEligibility] = []

    def add(
        profile: MotionProfile,
        supported: bool,
        req_level: ReconstructionLevel,
        reason: str = "",
        missing: list[str] | None = None,
        disclosure: str = "",
    ) -> None:
        eligibility.append(
            MotionEligibility(
                profile=profile,
                supported=supported and supported_level != ReconstructionLevel.INSUFFICIENT,
                required_level=req_level,
                reason=reason if supported else (reason or "Required source views are missing."),
                missing_requirements=missing or [],
                motion_mode_disclosure=disclosure,
            )
        )

    has_front = ViewAngle.FRONT in available_views_set
    has_left_3q = ViewAngle.LEFT_THREE_QUARTER in available_views_set
    has_right_3q = ViewAngle.RIGHT_THREE_QUARTER in available_views_set
    has_side = has_any(ViewAngle.LEFT_SIDE, ViewAngle.RIGHT_SIDE)
    has_folded = ViewAngle.FOLDED in available_views_set

    add(
        MotionProfile.STRAIGHT_FRONT_REVEAL,
        has_front or verified_3d,
        ReconstructionLevel.LEVEL_A_PHOTOGRAPHIC,
        "Supported from verified front photograph." if has_front else "Requires verified 'front' source view.",
        [] if (has_front or verified_3d) else ["view:front"],
    )
    add(
        MotionProfile.LEFT_THREE_QUARTER_REVEAL,
        has_left_3q or verified_3d,
        ReconstructionLevel.LEVEL_A_PHOTOGRAPHIC,
        "Supported from verified left three-quarter view."
        if has_left_3q
        else "Requires verified 'left_three_quarter' source view.",
        [] if (has_left_3q or verified_3d) else ["view:left_three_quarter"],
    )
    add(
        MotionProfile.RIGHT_THREE_QUARTER_REVEAL,
        has_right_3q or verified_3d,
        ReconstructionLevel.LEVEL_A_PHOTOGRAPHIC,
        "Supported from verified right three-quarter view."
        if has_right_3q
        else "Requires verified 'right_three_quarter' source view.",
        [] if (has_right_3q or verified_3d) else ["view:right_three_quarter"],
    )
    add(
        MotionProfile.CONTROLLED_HORIZONTAL_ROTATION,
        has_multiview or verified_3d,
        ReconstructionLevel.LEVEL_B_MULTIVIEW,
        "Supported via verified Level C 3D camera orbit."
        if verified_3d
        else (
            "Supported via verified Level B multi-view pose sequence."
            if has_multiview
            else "Requires verified Level B multi-view assets (front + >=2 distinct consistent 3/4 or side views without identity/scale errors)."
        ),
        [] if (has_multiview or verified_3d) else ["level_b_verified_multiview_angles"],
    )
    full_360_ok = verified_3d or has_full_turntable
    add(
        MotionProfile.FULL_360_ROTATION,
        full_360_ok,
        ReconstructionLevel.LEVEL_C_VERIFIED_3D,
        "Supported via evidence-verified Level C 3D reconstruction."
        if verified_3d
        else (
            f"Supported via verified 360° turntable ({mv_result.turntable_unique_angle_count} unique angles, {mv_result.turntable_angular_coverage_deg:.0f}° coverage)."
            if has_full_turntable
            else "Blocked: requires evidence-verified Level C 3D model or >=12 non-duplicate turntable views covering >=315° (max gap <=45°)."
        ),
        [] if full_360_ok else ["verified_3d_receipt_or_complete_360_turntable"],
    )
    add(
        MotionProfile.SIDE_PROFILE_REVEAL,
        has_side or verified_3d,
        ReconstructionLevel.LEVEL_A_PHOTOGRAPHIC,
        "Supported from verified side profile view."
        if has_side
        else "Requires verified 'left_side' or 'right_side' view.",
        [] if (has_side or verified_3d) else ["view:left_side_or_right_side"],
    )
    lens_ok = has_any(ViewAngle.DETAIL_LENS, ViewAngle.FRONT, ViewAngle.LEFT_THREE_QUARTER, ViewAngle.RIGHT_THREE_QUARTER) or verified_3d
    add(
        MotionProfile.LENS_CLOSEUP,
        lens_ok,
        ReconstructionLevel.LEVEL_A_PHOTOGRAPHIC,
        "Supported from verified front/lens view." if lens_ok else "Requires front or detail lens view.",
        [] if lens_ok else ["view:front_or_detail_lens"],
    )
    temple_ok = (
        has_any(
            ViewAngle.DETAIL_TEMPLE,
            ViewAngle.LEFT_SIDE,
            ViewAngle.RIGHT_SIDE,
            ViewAngle.LEFT_THREE_QUARTER,
            ViewAngle.RIGHT_THREE_QUARTER,
        )
        or verified_3d
    )
    add(
        MotionProfile.TEMPLE_CLOSEUP,
        temple_ok,
        ReconstructionLevel.LEVEL_A_PHOTOGRAPHIC,
        "Supported from verified side/three-quarter/detail temple view."
        if temple_ok
        else "Requires side, three-quarter, or detail temple view.",
        [] if temple_ok else ["view:side_or_three_quarter_or_detail_temple"],
    )
    hinge_ok = (
        has_any(
            ViewAngle.DETAIL_HINGE,
            ViewAngle.LEFT_THREE_QUARTER,
            ViewAngle.RIGHT_THREE_QUARTER,
            ViewAngle.LEFT_SIDE,
            ViewAngle.RIGHT_SIDE,
            ViewAngle.FRONT,
        )
        or verified_3d
    )
    add(
        MotionProfile.HINGE_CLOSEUP,
        hinge_ok,
        ReconstructionLevel.LEVEL_A_PHOTOGRAPHIC,
        "Supported from verified hinge/3-quarter/side/front view." if hinge_ok else "Requires hinge-visible source view.",
        [] if hinge_ok else ["view:hinge_visible"],
    )
    add(
        MotionProfile.FOLDED_PRODUCT_REVEAL,
        has_folded or (verified_3d and folding_verified),
        ReconstructionLevel.LEVEL_A_PHOTOGRAPHIC,
        "Supported from verified folded photograph." if has_folded else "Requires verified 'folded' source photograph.",
        [] if (has_folded or (verified_3d and folding_verified)) else ["view:folded"],
    )
    fold_reason = (
        "Supported via verified 3D rigid-body mechanical folding."
        if mechanical_mode == MechanicalMotionMode.VERIFIED_3D_RIGID_BODY
        else (
            "Supported via source-driven photographic folding approximation (intermediate frames flagged for human review)."
            if mechanical_mode == MechanicalMotionMode.PHOTOGRAPHIC_APPROXIMATION
            else "Blocked: verified per-product folding kinematics and unfolded/folded references are required."
        )
    )
    add(
        MotionProfile.FOLDING_DEMONSTRATION,
        folding_verified,
        ReconstructionLevel.LEVEL_C_VERIFIED_3D
        if mechanical_mode == MechanicalMotionMode.VERIFIED_3D_RIGID_BODY
        else ReconstructionLevel.LEVEL_B_MULTIVIEW,
        fold_reason,
        [] if folding_verified else folding_missing,
        disclosure=mechanical_mode.value,
    )
    add(
        MotionProfile.UNFOLDING_DEMONSTRATION,
        folding_verified,
        ReconstructionLevel.LEVEL_C_VERIFIED_3D
        if mechanical_mode == MechanicalMotionMode.VERIFIED_3D_RIGID_BODY
        else ReconstructionLevel.LEVEL_B_MULTIVIEW,
        fold_reason,
        [] if folding_verified else folding_missing,
        disclosure=mechanical_mode.value,
    )
    macro_ok = len(images) >= 1
    add(
        MotionProfile.CINEMATIC_MACRO_MOVEMENT,
        macro_ok,
        ReconstructionLevel.LEVEL_A_PHOTOGRAPHIC,
        "Supported via source-preserving macro pan/zoom." if macro_ok else "Requires at least one source photograph.",
        [] if macro_ok else ["any_source_image"],
    )
    add(
        MotionProfile.FLOATING_PRODUCT_PRESENTATION,
        has_front or macro_ok,
        ReconstructionLevel.LEVEL_A_PHOTOGRAPHIC,
        "Supported via photographic studio floating hover." if macro_ok else "Requires at least one source photograph.",
        [] if macro_ok else ["any_source_image"],
    )
    add(
        MotionProfile.STATIC_CAMERA_MOVEMENT,
        macro_ok,
        ReconstructionLevel.LEVEL_A_PHOTOGRAPHIC,
        "Supported via controlled camera push/pull on static source product."
        if macro_ok
        else "Requires at least one source photograph.",
        [] if macro_ok else ["any_source_image"],
    )

    return ReadinessReport(
        product_id=product.product_id,
        variant_id=variant.variant_id,
        supported_level=supported_level,
        available_views=available_views,
        missing_recommended_views=missing_recommended,
        max_native_width=max_w,
        max_native_height=max_h,
        usable_native_width=usable_w,
        usable_native_height=usable_h,
        supports_4k_native=supports_4k_native,
        folding_kinematics_verified=folding_verified,
        mechanical_motion_mode=mechanical_mode,
        folding_missing_requirements=folding_missing,
        motion_eligibility=eligibility,
        warnings=warnings,
        evidence={
            "image_count": len(images),
            "video_count": len(videos),
            "supports_source_video_recolor": len(videos) > 0,
            "model_3d_count": len(models_3d),
            "verified_3d_projection": verified_3d,
            "verified_3d_asset_id": verified_3d_asset_id,
            "false_3d_flag_rejected": false_3d_flag_detected,
            "verified_3d_messages": verified_3d_messages,
            "mechanical_motion_mode": mechanical_mode.value,
            "mechanism_type": kinematics.mechanism_type if kinematics else None,
            "multiview": mv_result.to_evidence_dict(),
        },
    )


def assert_motion_supported(readiness: ReadinessReport, profile: MotionProfile) -> None:
    """Block unsupported motions transparently instead of fabricating geometry."""
    if readiness.supported_level == ReconstructionLevel.INSUFFICIENT:
        raise BuilderError(
            BuilderErrorCode.MISSING_PRODUCT_ASSETS,
            "Variant has no verified source photographs; cannot execute motion profile.",
            http_status=422,
            details={"product_id": readiness.product_id, "variant_id": readiness.variant_id},
        )
    for item in readiness.motion_eligibility:
        if item.profile == profile:
            if item.supported:
                return
            if profile in (MotionProfile.FOLDING_DEMONSTRATION, MotionProfile.UNFOLDING_DEMONSTRATION):
                code = BuilderErrorCode.UNSUPPORTED_FOLDING_GEOMETRY
            elif profile == MotionProfile.FULL_360_ROTATION:
                code = BuilderErrorCode.UNSUPPORTED_RECONSTRUCTION_LEVEL
            else:
                code = BuilderErrorCode.INSUFFICIENT_SOURCE_ANGLES
            raise BuilderError(
                code,
                f"Motion profile '{profile.value}' is not supported by current source assets: {item.reason}",
                http_status=422,
                details={
                    "motion_profile": profile.value,
                    "supported_level": readiness.supported_level.value,
                    "required_level": item.required_level.value,
                    "missing_requirements": item.missing_requirements,
                },
            )
    raise BuilderError(
        BuilderErrorCode.INSUFFICIENT_SOURCE_ANGLES,
        f"Unknown or unsupported motion profile: {profile.value}",
        http_status=422,
    )
