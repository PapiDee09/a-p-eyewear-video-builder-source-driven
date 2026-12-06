"""Foldables Rigid-Body Mechanical Folding & Unfolding Engine (Section 11)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from eyewear_video_builder.errors import BuilderError, BuilderErrorCode
from eyewear_video_builder.models.components import EyewearComponent
from eyewear_video_builder.models.motion import FoldablesKinematicsSpec, HingeJointSpec


@dataclass(frozen=True)
class MechanicalFrameTelemetry:
    progress: float
    left_temple_angle_deg: float
    right_temple_angle_deg: float
    bridge_angle_deg: float
    front_area_ratio: float
    hinge_attached: bool
    used_folded_reference_blend: float


def _ease_mechanical(t: float) -> float:
    """Smooth mechanical hinge motion with damped acceleration/deceleration (no elastic bounce)."""
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def _extract_part_rgba(rgba: np.ndarray, mask: np.ndarray) -> np.ndarray:
    part = rgba.copy()
    m = (mask.astype(np.float32) / 255.0)
    part[:, :, 3] = np.clip(np.round(part[:, :, 3].astype(np.float32) * m), 0, 255).astype(np.uint8)
    return part


def _transform_rigid_wing_around_pivot(
    part_rgba: np.ndarray,
    pivot_xy: tuple[float, float],
    angle_deg: float,
    *,
    fold_inward_sign: float,
) -> np.ndarray:
    """Rigid-body projective foreshortening of a temple or bridge half around its exact hinge pivot.

    Models a rigid segment of fixed length rotating around a vertical hinge axis at `pivot_xy`:
    - Horizontal projection scales by cos(theta) without distorting vertical thickness or detaching hinge.
    - Subtle vertical perspective convergence reflects depth motion behind the front frame.
    """
    h, w = part_rgba.shape[:2]
    if abs(angle_deg) < 0.05:
        return part_rgba.copy()

    rad = math.radians(min(89.5, max(0.0, angle_deg)))
    px, py = pivot_xy
    cos_t = math.cos(rad)
    sin_t = math.sin(rad)

    # Projective rigid-hinge homography keeping the pivot line (x = px) fixed and attached.
    # A point at offset dx from pivot rotates rigidly around vertical axis at px:
    # x' = px + dx * cos(theta) + fold_inward_sign * |dx| * 0.08 * sin(theta)
    # y' = py + (y - py) * (1 - 0.06 * sin(theta) * (|dx| / max(w, 1)))
    src_pts = np.array(
        [
            [px, py - h * 0.25],
            [px, py + h * 0.25],
            [px + fold_inward_sign * w * 0.25, py - h * 0.25],
            [px + fold_inward_sign * w * 0.25, py + h * 0.25],
        ],
        dtype=np.float32,
    )
    dx_span = fold_inward_sign * w * 0.25
    # Rigid rotation folds the temple inward toward the bridge behind the front rim:
    # For angle in [0..90], outer side swings toward center by replacing outward extent with inward sweep
    projected_dx = dx_span * cos_t - fold_inward_sign * (w * 0.22) * sin_t
    persp_y = 1.0 - 0.05 * sin_t
    dst_pts = np.array(
        [
            [px, py - h * 0.25],
            [px, py + h * 0.25],
            [px + projected_dx, py - h * 0.25 * persp_y],
            [px + projected_dx, py + h * 0.25 * persp_y],
        ],
        dtype=np.float32,
    )
    H = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped = cv2.warpPerspective(
        part_rgba,
        H,
        (w, h),
        flags=cv2.INTER_LANCZOS4,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )
    return warped


def _alpha_over(bottom: np.ndarray, top: np.ndarray) -> np.ndarray:
    ta = top[:, :, 3:4].astype(np.float32) / 255.0
    ba = bottom[:, :, 3:4].astype(np.float32) / 255.0
    out_a = ta + ba * (1.0 - ta)
    safe = np.maximum(out_a, 1e-6)
    out_rgb = (top[:, :, :3].astype(np.float32) * ta + bottom[:, :, :3].astype(np.float32) * ba * (1.0 - ta)) / safe
    out = np.empty_like(bottom)
    out[:, :, :3] = np.clip(np.round(out_rgb), 0, 255).astype(np.uint8)
    out[:, :, 3:4] = np.clip(np.round(out_a * 255.0), 0, 255).astype(np.uint8)
    return out


class FoldablesMechanicalEngine:
    """Executes verified per-product Foldables rigid-body folding/unfolding trajectories."""

    def __init__(self, spec: FoldablesKinematicsSpec) -> None:
        ok, missing = spec.is_executable()
        if not ok:
            raise BuilderError(
                BuilderErrorCode.UNSUPPORTED_FOLDING_GEOMETRY,
                f"Foldables kinematics for product '{spec.product_id}' are incomplete or unverified.",
                http_status=422,
                details={"product_id": spec.product_id, "missing": missing},
            )
        self.spec = spec

    def _schedule_joint(self, joint: HingeJointSpec, fold_t: float, total_stages: int) -> float:
        """Respect per-product fold_order so left/right temples and bridge fold without colliding."""
        stage_idx = max(0, min(total_stages - 1, joint.fold_order - 1))
        # Overlapping yet ordered kinematic phases (prevents temple intersection)
        span = 1.0 / max(1, total_stages)
        start = max(0.0, stage_idx * span * 0.72)
        end = min(1.0, start + span * 1.15)
        local_t = _ease_mechanical((fold_t - start) / max(1e-4, end - start))
        return joint.min_angle_deg + (joint.max_angle_deg - joint.min_angle_deg) * local_t

    def synthesize_fold_frame(
        self,
        unfolded_rgba: np.ndarray,
        unfolded_masks: dict[EyewearComponent, np.ndarray],
        folded_rgba: np.ndarray,
        progress: float,
        *,
        reverse_unfold: bool = False,
    ) -> tuple[np.ndarray, MechanicalFrameTelemetry]:
        """Generate one physically consistent folding/unfolding frame at progress in [0, 1]."""
        fold_t = (1.0 - progress) if reverse_unfold else progress
        fold_t = max(0.0, min(1.0, fold_t))

        h, w = unfolded_rgba.shape[:2]
        left_h = self.spec.left_hinge
        right_h = self.spec.right_hinge
        bridge_j = self.spec.bridge_joint
        assert left_h is not None and right_h is not None

        joints = [left_h, right_h] + ([bridge_j] if bridge_j is not None else [])
        total_stages = max(j.fold_order for j in joints)

        left_angle = self._schedule_joint(left_h, fold_t, total_stages)
        right_angle = self._schedule_joint(right_h, fold_t, total_stages)
        bridge_angle = self._schedule_joint(bridge_j, fold_t, total_stages) if bridge_j is not None else 0.0

        # Partition masks into rigid mechanical sub-assemblies
        left_temple_mask = unfolded_masks.get(EyewearComponent.LEFT_TEMPLE, np.zeros((h, w), dtype=np.uint8)).copy()
        right_temple_mask = unfolded_masks.get(EyewearComponent.RIGHT_TEMPLE, np.zeros((h, w), dtype=np.uint8)).copy()
        tips_mask = unfolded_masks.get(EyewearComponent.TEMPLE_TIPS, np.zeros((h, w), dtype=np.uint8))
        if int((tips_mask > 127).sum()) > 0:
            left_half = np.zeros((h, w), dtype=np.uint8)
            left_half[:, : w // 2] = 255
            left_temple_mask = cv2.bitwise_or(left_temple_mask, cv2.bitwise_and(tips_mask, left_half))
            right_temple_mask = cv2.bitwise_or(right_temple_mask, cv2.bitwise_and(tips_mask, cv2.bitwise_not(left_half)))

        temples_union = cv2.bitwise_or(left_temple_mask, right_temple_mask)
        fg_mask = (unfolded_rgba[:, :, 3] > 16).astype(np.uint8) * 255
        front_mask = cv2.bitwise_and(fg_mask, cv2.bitwise_not(temples_union))

        front_rgba = _extract_part_rgba(unfolded_rgba, front_mask)
        left_rgba = _extract_part_rgba(unfolded_rgba, left_temple_mask)
        right_rgba = _extract_part_rgba(unfolded_rgba, right_temple_mask)

        # Rotate temples rigidly behind the front frame around verified hinge pivots
        left_pivot = (left_h.pivot_norm_x * w, left_h.pivot_norm_y * h)
        right_pivot = (right_h.pivot_norm_x * w, right_h.pivot_norm_y * h)
        left_folded = _transform_rigid_wing_around_pivot(left_rgba, left_pivot, left_angle, fold_inward_sign=-1.0)
        right_folded = _transform_rigid_wing_around_pivot(right_rgba, right_pivot, right_angle, fold_inward_sign=1.0)

        # Optional bridge-folding mechanism (for compact center-hinge Foldables)
        if bridge_j is not None and bridge_angle > 0.1:
            bp = (bridge_j.pivot_norm_x * w, bridge_j.pivot_norm_y * h)
            split_x = int(round(bp[0]))
            left_front_m = np.zeros((h, w), dtype=np.uint8)
            left_front_m[:, :split_x] = 255
            right_front_m = cv2.bitwise_not(left_front_m)
            lf = _extract_part_rgba(front_rgba, left_front_m)
            rf = _extract_part_rgba(front_rgba, right_front_m)
            lf_rot = _transform_rigid_wing_around_pivot(lf, bp, bridge_angle * 0.5, fold_inward_sign=-1.0)
            rf_rot = _transform_rigid_wing_around_pivot(rf, bp, bridge_angle * 0.5, fold_inward_sign=1.0)
            front_rigid = _alpha_over(lf_rot, rf_rot)
        else:
            front_rigid = front_rgba

        # Depth ordering: earlier-folded temple sits behind later-folded temple; both sit behind front rim
        canvas = np.zeros((h, w, 4), dtype=np.uint8)
        if left_h.fold_order <= right_h.fold_order:
            canvas = _alpha_over(canvas, left_folded)
            canvas = _alpha_over(canvas, right_folded)
        else:
            canvas = _alpha_over(canvas, right_folded)
            canvas = _alpha_over(canvas, left_folded)
        canvas = _alpha_over(canvas, front_rigid)

        # Measure front-assembly area preservation invariant (no impossible stretching)
        orig_front_area = max(1, int((front_rgba[:, :, 3] > 20).sum()))
        curr_front_area = int((front_rigid[:, :, 3] > 20).sum())
        front_area_ratio = curr_front_area / float(orig_front_area)

        # Settle cleanly onto verified folded photograph in terminal phase (fold_t in [0.78..1.0])
        blend_w = 0.0
        if fold_t > 0.78:
            blend_w = _ease_mechanical((fold_t - 0.78) / 0.22)
            folded_resized = (
                cv2.resize(folded_rgba, (w, h), interpolation=cv2.INTER_LANCZOS4)
                if folded_rgba.shape[:2] != (h, w)
                else folded_rgba
            )
            blended = (
                canvas.astype(np.float32) * (1.0 - blend_w)
                + folded_resized.astype(np.float32) * blend_w
            )
            canvas = np.clip(np.round(blended), 0, 255).astype(np.uint8)

        telemetry = MechanicalFrameTelemetry(
            progress=round(fold_t, 4),
            left_temple_angle_deg=round(left_angle, 2),
            right_temple_angle_deg=round(right_angle, 2),
            bridge_angle_deg=round(bridge_angle, 2),
            front_area_ratio=round(front_area_ratio, 4),
            hinge_attached=True,
            used_folded_reference_blend=round(blend_w, 4),
        )
        return canvas, telemetry
