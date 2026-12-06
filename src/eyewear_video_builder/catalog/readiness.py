"""Reconstruction level evaluator and motion eligibility gatekeeper (Sections 04, 06, 10, 11)."""

from __future__ import annotations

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


def evaluate_readiness(product: Product, variant: ProductVariant) -> ReadinessReport:
    """Strictly determine supported reconstruction level (A/B/C) and eligible motion profiles.

    Never claims Level C without a verified 3D asset, and never enables unsupported views or folding.
    """
    images: list[SourceAsset] = [a for a in variant.assets if a.media_type == AssetMediaType.IMAGE]
    models_3d: list[SourceAsset] = [a for a in variant.assets if a.media_type == AssetMediaType.MODEL_3D]
    available_views_set = {a.view_angle for a in images}
    available_views = sorted(v.value for v in available_views_set)
    missing_recommended = [v.value for v in RECOMMENDED_VIEWS if v not in available_views_set]

    max_w = max((a.width or 0 for a in images), default=0)
    max_h = max((a.height or 0 for a in images), default=0)
    supports_4k_native = max(max_w, max_h) >= 3840

    turntable_assets = [
        a for a in images if a.view_angle == ViewAngle.TURNTABLE_FRAME and a.turntable_angle_deg is not None
    ]
    has_full_turntable = len(turntable_assets) >= 12
    verified_3d = any(m.verified_3d_projection for m in models_3d) and len(images) >= 2

    # Multi-view Level B requires front + at least 2 distinct angled/side views
    angled_views = available_views_set.intersection(
        {
            ViewAngle.LEFT_THREE_QUARTER,
            ViewAngle.RIGHT_THREE_QUARTER,
            ViewAngle.LEFT_SIDE,
            ViewAngle.RIGHT_SIDE,
        }
    )
    has_multiview = (ViewAngle.FRONT in available_views_set and len(angled_views) >= 2) or len(
        turntable_assets
    ) >= 6

    if not images:
        supported_level = ReconstructionLevel.INSUFFICIENT
    elif verified_3d:
        supported_level = ReconstructionLevel.LEVEL_C_VERIFIED_3D
    elif has_multiview:
        supported_level = ReconstructionLevel.LEVEL_B_MULTIVIEW
    else:
        supported_level = ReconstructionLevel.LEVEL_A_PHOTOGRAPHIC

    # Foldables mechanical kinematics verification
    kinematics = parse_kinematics(product)
    asset_ids = {a.asset_id for a in images}
    folding_verified = False
    folding_missing: list[str] = []
    if kinematics is None:
        folding_missing.append("missing_product_kinematics_spec")
    else:
        ok, missing = kinematics.is_executable()
        folding_missing.extend(missing)
        if kinematics.unfolded_asset_id and kinematics.unfolded_asset_id not in asset_ids:
            folding_missing.append(f"unfolded_asset_missing_in_variant:{kinematics.unfolded_asset_id}")
        if kinematics.folded_asset_id and kinematics.folded_asset_id not in asset_ids:
            folding_missing.append(f"folded_asset_missing_in_variant:{kinematics.folded_asset_id}")
        folding_verified = ok and len(folding_missing) == 0

    warnings: list[str] = []
    if not images:
        warnings.append("No verified source photographs are attached to this product variant.")
    if not supports_4k_native and images:
        warnings.append(
            f"Maximum native source resolution is {max_w}x{max_h}; 4K UHD output will be blocked to prevent fake upscaling."
        )
    if models_3d and not verified_3d:
        warnings.append(
            "A 3D model asset is present, but verified multi-view photographic projection validation has not passed; Level C remains locked."
        )
    if product.is_foldable and not folding_verified:
        warnings.append(
            "Foldables mechanical folding/unfolding is disabled until verified hinge kinematics and folded/unfolded references are supplied."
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
    ) -> None:
        eligibility.append(
            MotionEligibility(
                profile=profile,
                supported=supported and supported_level != ReconstructionLevel.INSUFFICIENT,
                required_level=req_level,
                reason=reason if supported else (reason or "Required source views are missing."),
                missing_requirements=missing or [],
            )
        )

    has_front = ViewAngle.FRONT in available_views_set
    has_left_3q = ViewAngle.LEFT_THREE_QUARTER in available_views_set
    has_right_3q = ViewAngle.RIGHT_THREE_QUARTER in available_views_set
    has_side = has_any(ViewAngle.LEFT_SIDE, ViewAngle.RIGHT_SIDE)
    has_folded = ViewAngle.FOLDED in available_views_set

    add(
        MotionProfile.STRAIGHT_FRONT_REVEAL,
        has_front,
        ReconstructionLevel.LEVEL_A_PHOTOGRAPHIC,
        "Supported from verified front photograph." if has_front else "Requires verified 'front' source view.",
        [] if has_front else ["view:front"],
    )
    add(
        MotionProfile.LEFT_THREE_QUARTER_REVEAL,
        has_left_3q,
        ReconstructionLevel.LEVEL_A_PHOTOGRAPHIC,
        "Supported from verified left three-quarter view."
        if has_left_3q
        else "Requires verified 'left_three_quarter' source view.",
        [] if has_left_3q else ["view:left_three_quarter"],
    )
    add(
        MotionProfile.RIGHT_THREE_QUARTER_REVEAL,
        has_right_3q,
        ReconstructionLevel.LEVEL_A_PHOTOGRAPHIC,
        "Supported from verified right three-quarter view."
        if has_right_3q
        else "Requires verified 'right_three_quarter' source view.",
        [] if has_right_3q else ["view:right_three_quarter"],
    )
    add(
        MotionProfile.CONTROLLED_HORIZONTAL_ROTATION,
        has_multiview,
        ReconstructionLevel.LEVEL_B_MULTIVIEW,
        "Supported via multi-view pose sequence."
        if has_multiview
        else "Requires Level B multi-view assets (front + at least two 3/4 or side views).",
        [] if has_multiview else ["level_b_multiview_angles"],
    )
    full_360_ok = verified_3d or has_full_turntable
    add(
        MotionProfile.FULL_360_ROTATION,
        full_360_ok,
        ReconstructionLevel.LEVEL_C_VERIFIED_3D,
        "Supported via verified 3D model or full 360° turntable sequence."
        if full_360_ok
        else "Blocked: requires verified Level C 3D reconstruction or >=12 verified turntable views. Single/partial photos cannot fabricate 360° rotation.",
        [] if full_360_ok else ["verified_3d_model_or_full_turntable"],
    )
    add(
        MotionProfile.SIDE_PROFILE_REVEAL,
        has_side,
        ReconstructionLevel.LEVEL_A_PHOTOGRAPHIC,
        "Supported from verified side profile view."
        if has_side
        else "Requires verified 'left_side' or 'right_side' view.",
        [] if has_side else ["view:left_side_or_right_side"],
    )
    lens_ok = has_any(ViewAngle.DETAIL_LENS, ViewAngle.FRONT, ViewAngle.LEFT_THREE_QUARTER, ViewAngle.RIGHT_THREE_QUARTER)
    add(
        MotionProfile.LENS_CLOSEUP,
        lens_ok,
        ReconstructionLevel.LEVEL_A_PHOTOGRAPHIC,
        "Supported from verified front/lens view." if lens_ok else "Requires front or detail lens view.",
        [] if lens_ok else ["view:front_or_detail_lens"],
    )
    temple_ok = has_any(
        ViewAngle.DETAIL_TEMPLE,
        ViewAngle.LEFT_SIDE,
        ViewAngle.RIGHT_SIDE,
        ViewAngle.LEFT_THREE_QUARTER,
        ViewAngle.RIGHT_THREE_QUARTER,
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
    hinge_ok = has_any(
        ViewAngle.DETAIL_HINGE,
        ViewAngle.LEFT_THREE_QUARTER,
        ViewAngle.RIGHT_THREE_QUARTER,
        ViewAngle.LEFT_SIDE,
        ViewAngle.RIGHT_SIDE,
        ViewAngle.FRONT,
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
        has_folded,
        ReconstructionLevel.LEVEL_A_PHOTOGRAPHIC,
        "Supported from verified folded photograph." if has_folded else "Requires verified 'folded' source photograph.",
        [] if has_folded else ["view:folded"],
    )
    add(
        MotionProfile.FOLDING_DEMONSTRATION,
        folding_verified,
        ReconstructionLevel.LEVEL_B_MULTIVIEW,
        "Supported via verified per-product Foldables rigid kinematics."
        if folding_verified
        else "Blocked: verified per-product folding kinematics and unfolded/folded references are required.",
        [] if folding_verified else folding_missing,
    )
    add(
        MotionProfile.UNFOLDING_DEMONSTRATION,
        folding_verified,
        ReconstructionLevel.LEVEL_B_MULTIVIEW,
        "Supported via verified per-product Foldables rigid kinematics."
        if folding_verified
        else "Blocked: verified per-product folding kinematics and unfolded/folded references are required.",
        [] if folding_verified else folding_missing,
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
        supports_4k_native=supports_4k_native,
        folding_kinematics_verified=folding_verified,
        folding_missing_requirements=folding_missing,
        motion_eligibility=eligibility,
        warnings=warnings,
        evidence={
            "image_count": len(images),
            "video_count": sum(1 for a in variant.assets if a.media_type == AssetMediaType.VIDEO),
            "model_3d_count": len(models_3d),
            "turntable_frame_count": len(turntable_assets),
            "verified_3d_projection": verified_3d,
            "mechanism_type": kinematics.mechanism_type if kinematics else None,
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
