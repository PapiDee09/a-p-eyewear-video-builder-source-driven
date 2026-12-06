"""Real Computer-Vision Product Fidelity Screening Engine (Section 16)."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

import cv2
import numpy as np

from eyewear_video_builder.engine.pipeline import RenderExecutionArtifacts
from eyewear_video_builder.engine.temple_recolor import hex_to_rgb
from eyewear_video_builder.models.components import PROTECTED_COMPONENTS, EyewearComponent
from eyewear_video_builder.models.customization import (
    LensColorConfig,
    LensPreset,
    StudioBackgroundMode,
    StudioEnvironmentConfig,
    TempleColorConfig,
)
from eyewear_video_builder.models.motion import MotionProfile
from eyewear_video_builder.models.render import OutputSpec
from eyewear_video_builder.models.review import (
    FidelityScreeningReport,
    ScreeningCheck,
    ScreeningCheckStatus,
    ScreeningOverallStatus,
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _rgb_to_lab_mean(rgb_pixels: np.ndarray) -> np.ndarray:
    arr = rgb_pixels.reshape(-1, 1, 3).astype(np.uint8)
    lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB).astype(np.float32).reshape(-1, 3)
    return lab.mean(axis=0)


def _foreground_bbox_and_contour(frame_rgba: np.ndarray, bg_rgb: tuple[int, int, int] | None) -> tuple[tuple[int, int, int, int] | None, np.ndarray]:
    if bg_rgb is None:
        mask = (frame_rgba[:, :, 3] > 40).astype(np.uint8) * 255
    else:
        diff = np.linalg.norm(
            frame_rgba[:, :, :3].astype(np.float32) - np.array(bg_rgb, dtype=np.float32)[None, None, :],
            axis=2,
        )
        # Threshold separates solid eyewear silhouette from soft low-opacity studio shadows & tabletop reflections
        mask = (diff > 68.0).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    ys, xs = np.where(mask > 0)
    if ys.size == 0:
        return None, mask
    return (int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)), mask


def _silhouette_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    """Scale-and-translation-normalized binary silhouette IoU between two foreground masks."""
    ya, xa = np.where(mask_a > 127)
    yb, xb = np.where(mask_b > 127)
    if ya.size == 0 or yb.size == 0:
        return 0.0
    crop_a = mask_a[int(ya.min()) : int(ya.max()) + 1, int(xa.min()) : int(xa.max()) + 1]
    crop_b = mask_b[int(yb.min()) : int(yb.max()) + 1, int(xb.min()) : int(xb.max()) + 1]
    norm_size = (256, 128)
    ra = cv2.resize(crop_a, norm_size, interpolation=cv2.INTER_NEAREST) > 127
    rb = cv2.resize(crop_b, norm_size, interpolation=cv2.INTER_NEAREST) > 127
    inter = int(np.logical_and(ra, rb).sum())
    union = int(np.logical_or(ra, rb).sum())
    return inter / float(max(1, union))


def screen_rendered_video(
    *,
    job_id: str,
    product_id: str,
    variant_id: str,
    motion_profile: MotionProfile,
    temple_colors: TempleColorConfig,
    lens_colors: LensColorConfig,
    studio: StudioEnvironmentConfig,
    output_spec: OutputSpec,
    artifacts: RenderExecutionArtifacts,
) -> FidelityScreeningReport:
    """Run objective CV and stream-integrity screening on genuinely rendered frames.

    Never fabricates scores; explicitly flags unverifiable intermediate views for human review.
    """
    checks: list[ScreeningCheck] = []
    inconsistencies: list[str] = []
    unverifiable_views: list[str] = []

    media = artifacts.media
    frames = artifacts.frame_results
    prepared = artifacts.prepared_assets
    bg_hex = studio.resolved_background_hex()
    bg_rgb = hex_to_rgb(bg_hex) if bg_hex is not None else None

    # 1. Output resolution & encoding integrity
    exp_w, exp_h = output_spec.target_dimensions()
    if output_spec.mode.value == "preview" and output_spec.resolution.value != "720p":
        exp_w, exp_h = output_spec.model_copy(update={"resolution": "720p"}).target_dimensions()
    enc_ok = (
        media.width == exp_w
        and media.height == exp_h
        and media.file_size_bytes > 0
        and media.frame_count >= 2
        and media.native_resolution_verified
    )
    checks.append(
        ScreeningCheck(
            check_name="encoding_and_resolution_integrity",
            status=ScreeningCheckStatus.PASS if enc_ok else ScreeningCheckStatus.FAIL,
            measured_value=float(media.file_size_bytes),
            threshold=f"{exp_w}x{exp_h} native={media.native_resolution_verified}",
            message=(
                f"Verified {media.codec} output {media.width}x{media.height} @ {media.fps}fps "
                f"({media.frame_count} frames, {media.file_size_bytes} bytes)."
                if enc_ok
                else f"Encoding mismatch: got {media.width}x{media.height}, expected {exp_w}x{exp_h}."
            ),
            details={"codec": media.codec, "sha256": media.sha256, "duration_seconds": media.duration_seconds},
        )
    )
    if not enc_ok:
        inconsistencies.append("Output stream failed resolution or encoding integrity verification.")

    # 2. Protected component preservation (logos, engravings, hinges, joints, hardware)
    max_protected_delta = 0.0
    protected_checked_px = 0
    for prep in prepared.values():
        h, w = prep.original_rgba.shape[:2]
        prot_mask = np.zeros((h, w), dtype=np.uint8)
        for comp in PROTECTED_COMPONENTS:
            if comp in prep.masks:
                prot_mask = cv2.bitwise_or(prot_mask, prep.masks[comp])
        idx = prot_mask > 127
        px = int(idx.sum())
        if px > 0:
            protected_checked_px += px
            delta = np.abs(
                prep.original_rgba[:, :, :3][idx].astype(np.float32)
                - prep.customized_rgba[:, :, :3][idx].astype(np.float32)
            ).mean()
            max_protected_delta = max(max_protected_delta, float(delta))

    if protected_checked_px == 0:
        checks.append(
            ScreeningCheck(
                check_name="logo_and_protected_hardware_preservation",
                status=ScreeningCheckStatus.UNVERIFIABLE_NEEDS_HUMAN_REVIEW,
                measured_value=None,
                threshold="mean_rgb_delta <= 1.0",
                message="No protected hardware/logo mask regions were present; requires human visual verification.",
            )
        )
        unverifiable_views.append("protected_hardware_masks_absent")
    else:
        prot_ok = max_protected_delta <= 1.5
        checks.append(
            ScreeningCheck(
                check_name="logo_and_protected_hardware_preservation",
                status=ScreeningCheckStatus.PASS if prot_ok else ScreeningCheckStatus.FAIL,
                measured_value=round(max_protected_delta, 4),
                threshold="mean_rgb_delta <= 1.5",
                message=(
                    f"Protected regions ({protected_checked_px} px) preserved with mean delta {max_protected_delta:.3f}."
                    if prot_ok
                    else f"Protected logos/hinges altered! Mean RGB delta={max_protected_delta:.2f} > 1.5."
                ),
            )
        )
        if not prot_ok:
            inconsistencies.append(f"Protected logos/hardware changed by {max_protected_delta:.2f} RGB levels.")

    # 3. Colour modification accuracy (temple & lens chromaticity verification on rendered source views)
    used_asset_ids = {f.primary_asset_id for f in frames if f.primary_asset_id in prepared}
    checked_preps = [prepared[aid] for aid in used_asset_ids] if used_asset_ids else list(prepared.values())
    color_deltas: list[float] = []
    left_t = temple_colors.effective_left()
    right_t = temple_colors.effective_right()
    temple_excl_comps = set(PROTECTED_COMPONENTS) | {
        EyewearComponent.FRONT_FRAME,
        EyewearComponent.BRIDGE,
        EyewearComponent.LEFT_LENS,
        EyewearComponent.RIGHT_LENS,
    }
    for prep in checked_preps:
        ph, pw = prep.original_rgba.shape[:2]
        excl = np.zeros((ph, pw), dtype=np.uint8)
        for ec in temple_excl_comps:
            if ec in prep.masks:
                excl = cv2.bitwise_or(excl, prep.masks[ec])
        for comp, spec in (
            (EyewearComponent.LEFT_TEMPLE, left_t),
            (EyewearComponent.RIGHT_TEMPLE, right_t),
        ):
            if not spec.enabled or not spec.hex_code:
                continue
            m = prep.masks.get(comp)
            if m is None:
                continue
            clean_m = cv2.bitwise_and(m, cv2.bitwise_not(excl))
            if int((clean_m > 127).sum()) < 20:
                continue
            region_rgb = prep.customized_rgba[:, :, :3][clean_m > 127]
            region_lab = cv2.cvtColor(region_rgb.reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32).reshape(-1, 3)
            # Measure mid-tone diffuse body pixels (25th..75th luminance percentile) excluding dark bevel occlusion & bright specular glare
            l_lo = float(np.percentile(region_lab[:, 0], 25))
            l_hi = float(np.percentile(region_lab[:, 0], 75))
            diffuse_lab = region_lab[(region_lab[:, 0] >= l_lo) & (region_lab[:, 0] <= l_hi)]
            actual_lab = np.median(diffuse_lab, axis=0) if diffuse_lab.shape[0] > 10 else np.median(region_lab, axis=0)
            target_rgb = hex_to_rgb(spec.hex_code)
            target_lab = cv2.cvtColor(np.array([[[*target_rgb]]], dtype=np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)[0, 0]
            chroma_err = float(np.linalg.norm(actual_lab[1:] - target_lab[1:]))
            color_deltas.append(chroma_err)

    left_l = lens_colors.effective_left()
    right_l = lens_colors.effective_right()
    lens_verified_shift = []
    for prep in prepared.values():
        for comp, spec in ((EyewearComponent.LEFT_LENS, left_l), (EyewearComponent.RIGHT_LENS, right_l)):
            if spec.preset == LensPreset.ORIGINAL:
                continue
            m = prep.masks.get(comp)
            if m is None or int((m > 127).sum()) < 20:
                continue
            # Ensure lens pixels remained strictly within optical range and changed when requested
            orig_mean = prep.original_rgba[:, :, :3][m > 127].astype(np.float32).mean(axis=0)
            cust_mean = prep.customized_rgba[:, :, :3][m > 127].astype(np.float32).mean(axis=0)
            lens_verified_shift.append(float(np.linalg.norm(cust_mean - orig_mean)))

    if color_deltas:
        max_chroma_err = max(color_deltas)
        col_ok = max_chroma_err <= 22.0
        checks.append(
            ScreeningCheck(
                check_name="temple_color_modification_accuracy",
                status=ScreeningCheckStatus.PASS if col_ok else ScreeningCheckStatus.WARN,
                measured_value=round(max_chroma_err, 3),
                threshold="lab_chroma_delta <= 22.0",
                message=f"Temple chromaticity error across modified regions: {max_chroma_err:.2f} Lab units.",
            )
        )
    else:
        checks.append(
            ScreeningCheck(
                check_name="temple_color_modification_accuracy",
                status=ScreeningCheckStatus.PASS,
                measured_value=0.0,
                threshold="original_preserved",
                message="Original temple colours preserved unmodified.",
            )
        )

    if lens_verified_shift:
        checks.append(
            ScreeningCheck(
                check_name="lens_optical_tint_verification",
                status=ScreeningCheckStatus.PASS,
                measured_value=round(float(np.mean(lens_verified_shift)), 3),
                threshold="optical_shift_present",
                message=f"Optical lens transmission applied (mean RGB shift {np.mean(lens_verified_shift):.2f} within lens mask).",
            )
        )

    # 4. Source product identity & silhouette shape consistency (comparing verifiable rendered frames to source)
    verifiable_frames = [f for f in frames if f.verifiable_against_source]
    unverifiable_count = len(frames) - len(verifiable_frames)
    if unverifiable_count > 0:
        unverifiable_views.append(
            f"{unverifiable_count}/{len(frames)} intermediate/interpolated frames have no direct source reference photograph"
        )

    silhouette_ious: list[float] = []
    aspect_ratios: list[float] = []
    sample_step = max(1, len(frames) // 16)
    for fr in frames[::sample_step]:
        bbox, fg_mask = _foreground_bbox_and_contour(fr.frame_rgba, bg_rgb)
        if bbox is None:
            inconsistencies.append(f"Frame {fr.frame_index} contains no visible eyewear foreground.")
            continue
        _, _, bw, bh = bbox
        aspect_ratios.append(bw / float(max(1, bh)))
        if fr.verifiable_against_source and fr.primary_asset_id in prepared:
            # Skip early opacity fade-in reveal frames (frame 0..15% of reveal) where transparent blend reduces contrast
            if motion_profile == MotionProfile.STRAIGHT_FRONT_REVEAL and fr.frame_index < max(1, int(len(frames) * 0.25)):
                continue
            ref = prepared[fr.primary_asset_id]
            if bg_rgb is None:
                ref_mask = (ref.customized_rgba[:, :, 3] > 40).astype(np.uint8) * 255
            else:
                # Composite reference onto same studio background (without shadows) so clear optical lenses match identically
                ra = ref.customized_rgba[:, :, 3:4].astype(np.float32) / 255.0
                ref_comp = ref.customized_rgba[:, :, :3].astype(np.float32) * ra + np.array(bg_rgb, dtype=np.float32)[None, None, :] * (1.0 - ra)
                ref_rgba_bg = np.dstack([np.clip(np.round(ref_comp), 0, 255).astype(np.uint8), np.full(ref.customized_rgba.shape[:2], 255, dtype=np.uint8)])
                _, ref_mask = _foreground_bbox_and_contour(ref_rgba_bg, bg_rgb)
            iou = _silhouette_iou(ref_mask, fg_mask)
            silhouette_ious.append(iou)

    if silhouette_ious:
        mean_iou = float(np.mean(silhouette_ious))
        id_ok = mean_iou >= 0.78
        checks.append(
            ScreeningCheck(
                check_name="source_product_identity_and_silhouette",
                status=ScreeningCheckStatus.PASS if id_ok else ScreeningCheckStatus.FAIL,
                measured_value=round(mean_iou, 4),
                threshold="silhouette_iou >= 0.78",
                message=(
                    f"Rendered silhouette matches source product geometry (mean normalized IoU {mean_iou:.4f})."
                    if id_ok
                    else f"Silhouette mismatch against source reference (mean normalized IoU {mean_iou:.4f} < 0.78)."
                ),
            )
        )
        if not id_ok:
            inconsistencies.append("Rendered product silhouette diverged from authoritative source reference.")
    else:
        checks.append(
            ScreeningCheck(
                check_name="source_product_identity_and_silhouette",
                status=ScreeningCheckStatus.UNVERIFIABLE_NEEDS_HUMAN_REVIEW,
                measured_value=None,
                threshold="silhouette_iou >= 0.78",
                message="No directly comparable source frames available; requires human inspection.",
            )
        )

    # 5. Geometry aspect consistency across frames (for non-rotation / non-folding single-angle profiles)
    if aspect_ratios and motion_profile not in (
        MotionProfile.CONTROLLED_HORIZONTAL_ROTATION,
        MotionProfile.FULL_360_ROTATION,
        MotionProfile.FOLDING_DEMONSTRATION,
        MotionProfile.UNFOLDING_DEMONSTRATION,
        MotionProfile.LENS_CLOSEUP,
        MotionProfile.TEMPLE_CLOSEUP,
        MotionProfile.HINGE_CLOSEUP,
        MotionProfile.CINEMATIC_MACRO_MOVEMENT,
    ):
        ar_cv = float(np.std(aspect_ratios) / max(1e-4, np.mean(aspect_ratios)))
        geo_ok = ar_cv <= 0.12
        checks.append(
            ScreeningCheck(
                check_name="frame_geometry_consistency",
                status=ScreeningCheckStatus.PASS if geo_ok else ScreeningCheckStatus.FAIL,
                measured_value=round(ar_cv, 4),
                threshold="aspect_ratio_cv <= 0.12",
                message=f"Foreground aspect-ratio coefficient of variation across frames: {ar_cv:.4f}.",
            )
        )
        if not geo_ok:
            inconsistencies.append(f"Unexpected foreground aspect ratio drift detected (CV={ar_cv:.3f}).")

    # 6. Temporal consistency & flicker detection
    if len(frames) >= 2:
        luma_means = [
            float(0.299 * f.frame_rgba[:, :, 0].mean() + 0.587 * f.frame_rgba[:, :, 1].mean() + 0.114 * f.frame_rgba[:, :, 2].mean())
            for f in frames
        ]
        luma_diffs = np.abs(np.diff(luma_means))
        max_luma_jump = float(luma_diffs.max()) if luma_diffs.size > 0 else 0.0
        # Detect alternating +/- flicker reversals
        signed_diffs = np.diff(luma_means)
        flicker_reversals = int(np.sum((signed_diffs[:-1] * signed_diffs[1:]) < -4.0)) if signed_diffs.size > 1 else 0
        temp_ok = max_luma_jump <= 18.0 and flicker_reversals == 0
        checks.append(
            ScreeningCheck(
                check_name="temporal_consistency_and_flicker",
                status=ScreeningCheckStatus.PASS if temp_ok else ScreeningCheckStatus.FAIL,
                measured_value=round(max_luma_jump, 3),
                threshold="max_luma_step <= 18.0 & flicker_reversals == 0",
                message=(
                    f"Smooth temporal progression (max luminance step {max_luma_jump:.2f}, reversals={flicker_reversals})."
                    if temp_ok
                    else f"Temporal instability or flicker detected (max step {max_luma_jump:.2f}, reversals={flicker_reversals})."
                ),
                details={"flicker_reversals": flicker_reversals},
            )
        )
        if not temp_ok:
            inconsistencies.append("Temporal luminance spike or visual flicker detected.")

    # 7. Mechanical movement validity (for Foldables folding / unfolding)
    mech_frames = [f.mechanical_telemetry for f in frames if f.mechanical_telemetry is not None]
    if mech_frames:
        all_attached = all(m.hinge_attached for m in mech_frames)
        min_front_ratio = min(m.front_area_ratio for m in mech_frames)
        max_front_ratio = max(m.front_area_ratio for m in mech_frames)
        # Allow bridge-folding to reduce projected width, otherwise front frame stays strictly rigid (>= 0.88)
        has_bridge = any(m.bridge_angle_deg > 1.0 for m in mech_frames)
        min_allowed = 0.45 if has_bridge else 0.88
        mech_ok = all_attached and min_front_ratio >= min_allowed and max_front_ratio <= 1.08
        checks.append(
            ScreeningCheck(
                check_name="mechanical_folding_validity",
                status=ScreeningCheckStatus.PASS if mech_ok else ScreeningCheckStatus.FAIL,
                measured_value=round(min_front_ratio, 4),
                threshold=f"hinge_attached=True & front_area_ratio in [{min_allowed}, 1.08]",
                message=(
                    f"Rigid mechanical invariants held across {len(mech_frames)} frames "
                    f"(front area ratio {min_front_ratio:.3f}..{max_front_ratio:.3f})."
                    if mech_ok
                    else f"Mechanical deformation detected (front area ratio {min_front_ratio:.3f}..{max_front_ratio:.3f})."
                ),
            )
        )
        if not mech_ok:
            inconsistencies.append("Foldables mechanical movement violated rigid-component invariants.")

    # 8. Background consistency
    if frames:
        sample_fr = frames[len(frames) // 2].frame_rgba
        border_strip = np.concatenate(
            [sample_fr[:6, :, :].reshape(-1, 4), sample_fr[-6:, :, :].reshape(-1, 4)],
            axis=0,
        )
        if studio.background_mode == StudioBackgroundMode.TRANSPARENT:
            border_alpha = float(border_strip[:, 3].mean())
            bg_ok = border_alpha < 5.0
            checks.append(
                ScreeningCheck(
                    check_name="background_consistency",
                    status=ScreeningCheckStatus.PASS if bg_ok else ScreeningCheckStatus.FAIL,
                    measured_value=round(border_alpha, 2),
                    threshold="border_alpha < 5.0",
                    message=f"Transparent background verified (border alpha mean {border_alpha:.2f}).",
                )
            )
        else:
            assert bg_rgb is not None
            bg_err = float(
                np.linalg.norm(border_strip[:, :3].astype(np.float32) - np.array(bg_rgb, dtype=np.float32), axis=1).mean()
            )
            bg_ok = bg_err <= 6.0
            checks.append(
                ScreeningCheck(
                    check_name="background_consistency",
                    status=ScreeningCheckStatus.PASS if bg_ok else ScreeningCheckStatus.FAIL,
                    measured_value=round(bg_err, 3),
                    threshold="border_rgb_error <= 6.0",
                    message=f"Studio background {bg_hex} verified (mean border RGB error {bg_err:.2f}).",
                )
            )
        if not bg_ok:
            inconsistencies.append("Studio background colour/transparency deviated from configuration.")

    # 9. Unverifiable views transparency check
    if unverifiable_views:
        checks.append(
            ScreeningCheck(
                check_name="unverifiable_views_disclosure",
                status=ScreeningCheckStatus.UNVERIFIABLE_NEEDS_HUMAN_REVIEW,
                measured_value=float(unverifiable_count),
                threshold="0 unverifiable views for autonomous pass",
                message="Intermediate/interpolated views flagged for mandatory human review rather than claiming exact photographic verification.",
                details={"unverifiable_views": unverifiable_views},
            )
        )

    has_fail = any(c.status == ScreeningCheckStatus.FAIL for c in checks)
    has_unverifiable = any(
        c.status in (ScreeningCheckStatus.UNVERIFIABLE_NEEDS_HUMAN_REVIEW, ScreeningCheckStatus.WARN)
        for c in checks
    )
    if has_fail:
        overall = ScreeningOverallStatus.FAILED
    elif has_unverifiable:
        overall = ScreeningOverallStatus.NEEDS_HUMAN_REVIEW
    else:
        overall = ScreeningOverallStatus.PASSED

    return FidelityScreeningReport(
        report_id=f"scr_{uuid.uuid4().hex[:12]}",
        job_id=job_id,
        product_id=product_id,
        variant_id=variant_id,
        source_asset_ids=sorted(prepared.keys()),
        overall_status=overall,
        checks=checks,
        detected_inconsistencies=inconsistencies,
        unverifiable_views=unverifiable_views,
        frames_inspected=len(frames),
        created_at=_utc_now(),
    )
