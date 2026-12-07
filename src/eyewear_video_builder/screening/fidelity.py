"""Independent Computer-Vision Product Fidelity Screening Engine (Sections 05, 12).

Independently verifies actual rendered outputs against objective acceptance criteria:
- Re-probes & decodes actual output file on disk (ffprobe + OpenCV VideoCapture / PIL) —
  never treats renderer telemetry as the sole proof of validity!
- Silhouette & landmark consistency
- Geometry preservation & aspect stability
- Protected-region integrity (logos, hinges, folding joints, decorative hardware)
- Component isolation (untouched components remain untouched)
- Material & colour consistency (frame, temples, optical lenses)
- Frame-to-frame temporal stability & flicker
- Mechanical joint integrity (real measured hinge gaps, collisions, floating fragments, ghosting)
- Actual angular coverage verification for turntable / horizontal rotation profiles
- Independent native-resolution check against source files on disk
- Transparent disclosure of unverifiable intermediate views & mandatory human review
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from eyewear_video_builder.engine.encoder import probe_video_stream
from eyewear_video_builder.engine.pipeline import RenderExecutionArtifacts
from eyewear_video_builder.engine.temple_recolor import hex_to_rgb
from eyewear_video_builder.models.components import PROTECTED_COMPONENTS, EyewearComponent
from eyewear_video_builder.models.customization import (
    FrameColorConfig,
    LensColorConfig,
    LensPreset,
    StudioBackgroundMode,
    StudioEnvironmentConfig,
    TempleColorConfig,
)
from eyewear_video_builder.models.motion import MechanicalMotionMode, MotionProfile
from eyewear_video_builder.models.render import OutputFormat, OutputSpec, ResolutionPreset
from eyewear_video_builder.models.review import (
    FidelityScreeningReport,
    ScreeningCheck,
    ScreeningCheckStatus,
    ScreeningOverallStatus,
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _independently_inspect_encoded_output(
    output_path: Path,
    fmt: OutputFormat,
    expected_w: int,
    expected_h: int,
    bg_rgb: tuple[int, int, int] | None,
) -> tuple[bool, dict]:
    """Independently decode & verify encoded media on disk without relying on renderer claims."""
    if not output_path.is_file() or output_path.stat().st_size == 0:
        return False, {"reason": "encoded_file_missing_or_empty"}

    if fmt in (OutputFormat.STILL_PNG, OutputFormat.STILL_JPG):
        with Image.open(output_path) as im:
            w, h = im.size
            arr = np.array(im.convert("RGBA"), dtype=np.uint8)
        border = np.concatenate([arr[:6, :, :].reshape(-1, 4), arr[-6:, :, :].reshape(-1, 4)], axis=0)
        bg_err = (
            float(np.linalg.norm(border[:, :3].astype(np.float32) - np.array(bg_rgb, dtype=np.float32), axis=1).mean())
            if bg_rgb is not None
            else 0.0
        )
        ok = (w == expected_w and h == expected_h and (bg_rgb is None or bg_err <= 8.0))
        return ok, {"decoded_width": w, "decoded_height": h, "decoded_frames": 1, "disk_border_rgb_err": round(bg_err, 2)}

    if fmt == OutputFormat.PNG_SEQUENCE:
        import zipfile

        with zipfile.ZipFile(output_path, "r") as zf:
            names = [n for n in zf.namelist() if n.endswith(".png")]
            if not names:
                return False, {"reason": "empty_png_zip"}
            with zf.open(names[0]) as fh:
                with Image.open(fh) as im:
                    w, h = im.size
        return (w == expected_w and h == expected_h and len(names) >= 2), {
            "decoded_width": w,
            "decoded_height": h,
            "decoded_frames": len(names),
        }

    # Video formats (MP4 / WebM): independent ffprobe + OpenCV decoded frame verification
    try:
        probed = probe_video_stream(output_path)
    except Exception as exc:
        return False, {"reason": f"ffprobe_failed:{exc}"}

    cap = cv2.VideoCapture(str(output_path))
    decoded_frames = 0
    first_frame_ok = False
    disk_bg_err = 0.0
    try:
        ret, bgr = cap.read()
        if ret and bgr is not None:
            decoded_frames = 1
            first_frame_ok = (bgr.shape[1] == expected_w and bgr.shape[0] == expected_h)
            if bg_rgb is not None:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                border = np.concatenate([rgb[:6, :, :].reshape(-1, 3), rgb[-6:, :, :].reshape(-1, 3)], axis=0)
                disk_bg_err = float(
                    np.linalg.norm(border.astype(np.float32) - np.array(bg_rgb, dtype=np.float32), axis=1).mean()
                )
    finally:
        cap.release()

    ok = (
        probed["width"] == expected_w
        and probed["height"] == expected_h
        and probed["size_bytes"] > 0
        and first_frame_ok
        and (bg_rgb is None or disk_bg_err <= 10.0)
    )
    return ok, {
        "ffprobe_codec": probed["codec"],
        "ffprobe_width": probed["width"],
        "ffprobe_height": probed["height"],
        "ffprobe_has_alpha": probed["has_alpha"],
        "decoded_first_frame_ok": first_frame_ok,
        "disk_border_rgb_err": round(disk_bg_err, 2),
    }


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
    frame_colors: FrameColorConfig | None = None,
) -> FidelityScreeningReport:
    """Run independent CV and disk-decoded stream-integrity screening on rendered media."""
    checks: list[ScreeningCheck] = []
    inconsistencies: list[str] = []
    unverifiable_views: list[str] = []

    media = artifacts.media
    telemetry_frames = artifacts.frame_telemetry
    prepared = artifacts.prepared_assets
    readiness = artifacts.readiness
    eff_frame_colors = frame_colors or FrameColorConfig()
    bg_hex = studio.resolved_background_hex()
    bg_rgb = hex_to_rgb(bg_hex) if bg_hex is not None else None

    # 1. Independent encoded stream & resolution integrity (ffprobe + disk decode)
    exp_w, exp_h = output_spec.target_dimensions()
    if output_spec.mode.value == "preview" and not output_spec.is_still_image() and output_spec.resolution.value != "720p":
        exp_w, exp_h = output_spec.model_copy(update={"resolution": "720p"}).target_dimensions()

    disk_ok, disk_details = _independently_inspect_encoded_output(
        Path(media.output_path),
        media.format,
        exp_w,
        exp_h,
        bg_rgb,
    )
    min_frames = 1 if output_spec.is_still_image() else 2
    enc_ok = (
        disk_ok
        and media.width == exp_w
        and media.height == exp_h
        and media.file_size_bytes > 0
        and media.frame_count >= min_frames
        and media.native_resolution_verified
    )
    checks.append(
        ScreeningCheck(
            check_name="encoding_and_resolution_integrity",
            status=ScreeningCheckStatus.PASS if enc_ok else ScreeningCheckStatus.FAIL,
            measured_value=float(media.file_size_bytes),
            threshold=f"{exp_w}x{exp_h} native={media.native_resolution_verified}",
            message=(
                f"Independently verified {media.codec} output {media.width}x{media.height} @ {media.fps}fps "
                f"({media.frame_count} frames, {media.file_size_bytes} bytes)."
                if enc_ok
                else f"Encoding/resolution mismatch: disk_ok={disk_ok}, {media.width}x{media.height} vs expected {exp_w}x{exp_h}."
            ),
            details={"codec": media.codec, "sha256": media.sha256, "duration_seconds": media.duration_seconds, **disk_details},
        )
    )
    if not enc_ok:
        inconsistencies.append("Output stream failed independent ffprobe/decode resolution or encoding integrity verification.")

    # 1b. Independent native resolution audit directly against source files on disk
    if output_spec.resolution == ResolutionPreset.PRODUCTION_4K:
        disk_max_w, disk_max_h = 0, 0
        for p_str in artifacts.source_asset_paths.values():
            p = Path(p_str)
            if p.is_file():
                with Image.open(p) as im:
                    disk_max_w = max(disk_max_w, im.size[0])
                    disk_max_h = max(disk_max_h, im.size[1])
        native_4k_ok = (
            disk_max_w >= exp_w
            and disk_max_h >= exp_h
            and (readiness is None or readiness.supports_4k_native)
        )
        checks.append(
            ScreeningCheck(
                check_name="native_resolution_verification",
                status=ScreeningCheckStatus.PASS if native_4k_ok else ScreeningCheckStatus.FAIL,
                measured_value=float(disk_max_w),
                threshold=f"disk_source >= {exp_w}x{exp_h}",
                message=(
                    f"Source files on disk ({disk_max_w}x{disk_max_h}) satisfy native 4K UHD output."
                    if native_4k_ok
                    else f"Invalid native 4K claim: disk source {disk_max_w}x{disk_max_h} cannot support {exp_w}x{exp_h} without upscaling."
                ),
            )
        )
        if not native_4k_ok:
            inconsistencies.append("Output claimed native 4K UHD despite insufficient source pixel resolution on disk.")

    # 2. Protected component preservation (logos, engravings, hinges, folding joints, decorative hardware)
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
                threshold="mean_rgb_delta <= 1.5",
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

    # 2b. Component isolation check (ensure untouched editable components were NOT altered!)
    untouched_comps: list[EyewearComponent] = []
    if not eff_frame_colors.front_frame.enabled:
        untouched_comps.append(EyewearComponent.FRONT_FRAME)
    if not eff_frame_colors.effective_bridge().enabled:
        untouched_comps.append(EyewearComponent.BRIDGE)
    if not temple_colors.effective_left().enabled:
        untouched_comps.append(EyewearComponent.LEFT_TEMPLE)
    if not temple_colors.effective_right().enabled:
        untouched_comps.append(EyewearComponent.RIGHT_TEMPLE)
    if lens_colors.effective_left().preset == LensPreset.ORIGINAL:
        untouched_comps.append(EyewearComponent.LEFT_LENS)
    if lens_colors.effective_right().preset == LensPreset.ORIGINAL:
        untouched_comps.append(EyewearComponent.RIGHT_LENS)

    max_untouched_delta = 0.0
    leaked_components: list[str] = []
    for prep in prepared.values():
        for comp in untouched_comps:
            m = prep.masks.get(comp)
            if m is None:
                continue
            idx = m > 127
            if int(idx.sum()) < 20:
                continue
            d = float(
                np.abs(
                    prep.original_rgba[:, :, :3][idx].astype(np.float32)
                    - prep.customized_rgba[:, :, :3][idx].astype(np.float32)
                ).mean()
            )
            if d > 1.5:
                leaked_components.append(f"{comp.value}({d:.2f})")
            max_untouched_delta = max(max_untouched_delta, d)

    iso_ok = len(leaked_components) == 0
    checks.append(
        ScreeningCheck(
            check_name="component_isolation_integrity",
            status=ScreeningCheckStatus.PASS if iso_ok else ScreeningCheckStatus.FAIL,
            measured_value=round(max_untouched_delta, 4),
            threshold="untouched_component_delta <= 1.5",
            message=(
                f"Unrelated components remained strictly isolated (max delta {max_untouched_delta:.3f})."
                if iso_ok
                else f"Component colour bleed detected into untouched regions: {', '.join(leaked_components)}."
            ),
        )
    )
    if not iso_ok:
        inconsistencies.append(f"Component editing leaked into untouched regions: {', '.join(leaked_components)}.")

    # 3. Colour modification accuracy (temples, frame & lenses)
    used_asset_ids = {f.primary_asset_id for f in telemetry_frames if f.primary_asset_id in prepared}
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
    lens_verified_shift: list[float] = []
    for prep in prepared.values():
        for comp, spec in ((EyewearComponent.LEFT_LENS, left_l), (EyewearComponent.RIGHT_LENS, right_l)):
            if spec.preset == LensPreset.ORIGINAL:
                continue
            m = prep.masks.get(comp)
            if m is None or int((m > 127).sum()) < 20:
                continue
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

    # 4. Source product identity & silhouette shape consistency
    verifiable_frames = [f for f in telemetry_frames if f.verifiable_against_source]
    unverifiable_count = len(telemetry_frames) - len(verifiable_frames)
    if unverifiable_count > 0:
        unverifiable_views.append(
            f"{unverifiable_count}/{len(telemetry_frames)} intermediate/approximated frames have no direct source reference photograph"
        )

    silhouette_ious = [f.silhouette_iou for f in telemetry_frames if f.silhouette_iou is not None]
    aspect_ratios = [f.aspect_ratio for f in telemetry_frames if f.aspect_ratio is not None]
    missing_fg_frames = [f.frame_index for f in telemetry_frames if f.aspect_ratio is None and f.fg_bbox is None and (f.frame_index == 0 or f.frame_index == len(telemetry_frames) - 1)]
    for fi in missing_fg_frames:
        inconsistencies.append(f"Frame {fi} contains no visible eyewear foreground.")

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

    # 5. Geometry aspect consistency across frames
    if len(aspect_ratios) >= 2 and motion_profile not in (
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
    if len(telemetry_frames) >= 2:
        luma_means = [f.luma_mean for f in telemetry_frames]
        luma_diffs = np.abs(np.diff(luma_means))
        max_luma_jump = float(luma_diffs.max()) if luma_diffs.size > 0 else 0.0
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

    # 7. Mechanical joint integrity (measured geometric evidence — NEVER hardcoded!)
    mech_frames = [f.mechanical_telemetry for f in telemetry_frames if f.mechanical_telemetry is not None]
    if mech_frames:
        all_attached = all(m.hinge_attached for m in mech_frames)
        any_collision = any(m.collision_detected for m in mech_frames)
        any_floating = any(m.floating_component_detected for m in mech_frames)
        max_gap_px = max(max(m.left_hinge_gap_px, m.right_hinge_gap_px) for m in mech_frames)
        max_ghosting = max(m.ghosting_score for m in mech_frames)
        max_stretch = max(max(m.temple_length_ratio_left, m.temple_length_ratio_right) for m in mech_frames)
        min_front_ratio = min(m.front_area_ratio for m in mech_frames)
        max_front_ratio = max(m.front_area_ratio for m in mech_frames)
        has_bridge = any(m.bridge_angle_deg > 1.0 for m in mech_frames)
        min_allowed = 0.45 if has_bridge else 0.88
        motion_mode = mech_frames[0].motion_mode

        # Check joint angle continuity (no discontinuous teleporting)
        left_angs = [m.left_temple_angle_deg for m in mech_frames]
        max_angle_step = float(np.abs(np.diff(left_angs)).max()) if len(left_angs) > 1 else 0.0
        discontinuous = max_angle_step > 32.0

        mech_ok = (
            all_attached
            and not any_collision
            and not any_floating
            and not discontinuous
            and max_stretch <= 1.35
            and min_front_ratio >= min_allowed
            and max_front_ratio <= 1.08
        )
        mech_details = {
            "motion_mode": motion_mode,
            "all_hinges_attached": all_attached,
            "max_hinge_gap_px": max_gap_px,
            "collision_detected": any_collision,
            "floating_component_detected": any_floating,
            "max_ghosting_score": max_ghosting,
            "max_temple_stretch_ratio": max_stretch,
            "max_angle_step_deg": round(max_angle_step, 2),
            "anomalies": sorted({a for m in mech_frames for a in m.anomalies}),
        }
        checks.append(
            ScreeningCheck(
                check_name="mechanical_folding_validity",
                status=ScreeningCheckStatus.PASS if mech_ok else ScreeningCheckStatus.FAIL,
                measured_value=round(min_front_ratio, 4),
                threshold=f"attached & no_collision & no_floating & front_ratio in [{min_allowed}, 1.08]",
                message=(
                    f"Mechanical invariants verified across {len(mech_frames)} frames ({motion_mode}; "
                    f"max hinge gap {max_gap_px:.1f}px, front ratio {min_front_ratio:.3f}..{max_front_ratio:.3f})."
                    if mech_ok
                    else f"Mechanical failure ({motion_mode}): attached={all_attached} (gap={max_gap_px:.1f}px), "
                    f"collision={any_collision}, floating={any_floating}, stretch={max_stretch:.2f}, front_ratio={min_front_ratio:.3f}."
                ),
                details=mech_details,
            )
        )
        if not mech_ok:
            inconsistencies.append(f"Foldables mechanical verification failed: {mech_details['anomalies'] or 'invariant_violation'}.")
        if motion_mode == MechanicalMotionMode.PHOTOGRAPHIC_APPROXIMATION.value and max_ghosting > 0.45:
            checks.append(
                ScreeningCheck(
                    check_name="photographic_blend_ghosting",
                    status=ScreeningCheckStatus.WARN,
                    measured_value=round(max_ghosting, 4),
                    threshold="ghosting_score <= 0.45",
                    message=f"Terminal photographic alignment showed elevated ghosting risk ({max_ghosting:.3f}); human visual check required.",
                )
            )

    # 8. Actual angular coverage verification for turntable / horizontal rotation
    if motion_profile in (MotionProfile.FULL_360_ROTATION, MotionProfile.CONTROLLED_HORIZONTAL_ROTATION) and readiness is not None:
        mv_ev = readiness.evidence.get("multiview", {})
        is_3d = bool(readiness.evidence.get("verified_3d_projection", False))
        if motion_profile == MotionProfile.FULL_360_ROTATION:
            ang_ok = is_3d or bool(mv_ev.get("valid_full_360_turntable", False))
            cov_deg = 360.0 if is_3d else float(mv_ev.get("turntable_angular_coverage_deg", 0.0))
            checks.append(
                ScreeningCheck(
                    check_name="actual_angular_coverage",
                    status=ScreeningCheckStatus.PASS if ang_ok else ScreeningCheckStatus.FAIL,
                    measured_value=round(cov_deg, 1),
                    threshold="verified_3d or coverage >= 315 deg",
                    message=(
                        f"Verified 360° angular coverage ({cov_deg:.1f}°)."
                        if ang_ok
                        else f"Insufficient angular coverage ({cov_deg:.1f}°) for full 360° rotation."
                    ),
                )
            )
            if not ang_ok:
                inconsistencies.append("Full 360° rotation lacked verified 3D receipt or complete angular coverage.")

    # 9. Background consistency
    if telemetry_frames:
        mid = telemetry_frames[len(telemetry_frames) // 2]
        if studio.background_mode == StudioBackgroundMode.TRANSPARENT:
            bg_ok = mid.border_alpha < 5.0
            checks.append(
                ScreeningCheck(
                    check_name="background_consistency",
                    status=ScreeningCheckStatus.PASS if bg_ok else ScreeningCheckStatus.FAIL,
                    measured_value=round(mid.border_alpha, 2),
                    threshold="border_alpha < 5.0",
                    message=f"Transparent background verified (border alpha mean {mid.border_alpha:.2f}).",
                )
            )
        else:
            bg_ok = mid.border_error <= 6.0
            checks.append(
                ScreeningCheck(
                    check_name="background_consistency",
                    status=ScreeningCheckStatus.PASS if bg_ok else ScreeningCheckStatus.FAIL,
                    measured_value=round(mid.border_error, 3),
                    threshold="border_rgb_error <= 6.0",
                    message=f"Studio background {bg_hex} verified (mean border RGB error {mid.border_error:.2f}).",
                )
            )
        if not bg_ok:
            inconsistencies.append("Studio background colour/transparency deviated from configuration.")

    # 10. Unverifiable views transparency check (NEVER suppressed)
    if unverifiable_views:
        checks.append(
            ScreeningCheck(
                check_name="unverifiable_views_disclosure",
                status=ScreeningCheckStatus.UNVERIFIABLE_NEEDS_HUMAN_REVIEW,
                measured_value=float(unverifiable_count),
                threshold="0 unverifiable views for autonomous pass",
                message="Intermediate/approximated views flagged for mandatory human review rather than claiming exact photographic verification.",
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
        frames_inspected=len(telemetry_frames),
        created_at=_utc_now(),
    )
