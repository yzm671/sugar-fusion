"""50Hz Blind-Zone Box Pose Fusion State Machine (`VISION_TRACK` <-> `BLIND_FK_LOCK` <-> `RELEASE_HOLD`).

Calibrated for Unitree G1 EDU 35-deg Head Bracket + Orbbec Gemini 335 D2C (`30 fps`) + `v3.5 / v3.5b` C2 CarryBox:
- Strict C2 Z-symmetry continuity (`0 deg == 180 deg`, `_C2_QUATS_Z = {I, Rz(pi)}`) matching the rectangular
  `0.34 x 0.30 x 0.28 m` CarryBox (`+X_box` = 0.34m, `+Y_box` = 0.30m clamping width) and `v3.5 / v3.5b` policies.
- `BLIND_FK_LOCK` (`fk_entry_dist_m = 0.44 m` for 35-deg bracket): switches seamlessly to 500Hz/50Hz bilateral
  rubber-palm FK (`(p_L + p_R)/2`) when `contact_intent > 0.5` inside the near-chest blind/self-occluded zone.
- `RELEASE_HOLD`: immediately projects the released box onto the level ground plane (`z_W = 0.14 m`) via 10Hz
  LiDAR/odometry `T_W_torso` until Gemini 335 re-acquires `>= 3` clean D2C frames.
- Automatic relocated-box unlock: if `settled` is latched and Gemini 335 D2C detects the box moved `> 0.14 m`
  for `>= 2` frames, automatically clears `settled` and resumes live `VISION_TRACK`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .depth_box_perception import BoxDetectionResult
from .kinematics_np import (
    OnboardKinematicsState,
    quat_mul_np,
    quat_normalize_np,
    quat_to_rotmat_np,
    rotmat_to_quat_np,
    rpy_to_rotmat_np,
    sugar_rot6d_from_quat_np,
)


_PICKUP_YAW_MAX_STEP_RAD = math.radians(24.0)

_C2_QUATS_Z = np.array(
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)

_C4_QUATS_Z = np.array(
    [
        [1.0, 0.0, 0.0, 0.0],
        [math.cos(0.25 * math.pi), 0.0, 0.0, math.sin(0.25 * math.pi)],
        [0.0, 0.0, 0.0, 1.0],
        [math.cos(0.75 * math.pi), 0.0, 0.0, math.sin(0.75 * math.pi)],
    ],
    dtype=np.float64,
)


def _canonicalize_sym_quat_with_mul(
    quat_b_wxyz: np.ndarray,
    ref_quat_b_wxyz: np.ndarray | None,
    sym_quats: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    q = quat_normalize_np(quat_b_wxyz)
    ref = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64) if ref_quat_b_wxyz is None else quat_normalize_np(ref_quat_b_wxyz)

    best_q = q
    best_sym = sym_quats[0].copy()
    best_dot = -1.0
    for q_s in sym_quats:
        cand = quat_normalize_np(quat_mul_np(q, q_s))
        dot_val = float(np.dot(cand, ref))
        d = abs(dot_val)
        if d > best_dot:
            best_dot = d
            best_q = cand if dot_val >= 0.0 else -cand
            best_sym = q_s.copy()
    if best_q[0] < 0.0:
        best_q = -best_q
    return best_q, best_sym


def canonicalize_c2_quat_with_mul(
    quat_b_wxyz: np.ndarray,
    ref_quat_b_wxyz: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Pick the C2 Z-symmetric equivalent `{q, q * Rz(pi)}` closest to `ref_quat_b_wxyz`."""
    return _canonicalize_sym_quat_with_mul(quat_b_wxyz, ref_quat_b_wxyz, _C2_QUATS_Z)


def canonicalize_c2_quat_continuity(quat_b_wxyz: np.ndarray, ref_quat_b_wxyz: np.ndarray | None) -> np.ndarray:
    """Pick the C2 Z-symmetric equivalent `{q, q * Rz(pi)}` closest to `ref_quat_b_wxyz`."""
    best_q, _ = canonicalize_c2_quat_with_mul(quat_b_wxyz, ref_quat_b_wxyz)
    return best_q


def canonicalize_c4_quat_with_mul(
    quat_b_wxyz: np.ndarray,
    ref_quat_b_wxyz: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Legacy C4 (`90-deg`) helper retained for backward compatibility."""
    return _canonicalize_sym_quat_with_mul(quat_b_wxyz, ref_quat_b_wxyz, _C4_QUATS_Z)


def canonicalize_c4_quat_continuity(quat_b_wxyz: np.ndarray, ref_quat_b_wxyz: np.ndarray | None) -> np.ndarray:
    best_q, _ = canonicalize_c4_quat_with_mul(quat_b_wxyz, ref_quat_b_wxyz)
    return best_q


def slerp_quat_np(q0: np.ndarray, q1: np.ndarray, alpha: float) -> np.ndarray:
    q0n = quat_normalize_np(q0)
    q1n = quat_normalize_np(q1)
    dot = float(np.dot(q0n, q1n))
    if dot < 0.0:
        q1n = -q1n
        dot = -dot
    if dot > 0.9995:
        q = quat_normalize_np((1.0 - alpha) * q0n + alpha * q1n)
    else:
        theta_0 = math.acos(max(-1.0, min(1.0, dot)))
        sin_0 = math.sin(theta_0)
        theta = theta_0 * alpha
        s0 = math.cos(theta) - dot * math.sin(theta) / sin_0
        s1 = math.sin(theta) / sin_0
        q = quat_normalize_np(s0 * q0n + s1 * q1n)
    return -q if q[0] < 0.0 else q


@dataclass
class FusedBoxPoseOutput:
    state: str                      # "VISION_TRACK" | "BLIND_FK_LOCK" | "RELEASE_HOLD"
    tracker_obj_pos_b: np.ndarray   # (3,) low-latency `torso_link` position for 50Hz Tracker
    tracker_obj_quat_b: np.ndarray  # (4,) `wxyz` in `torso_link`
    tracker_obj_ori_6d: np.ndarray  # (6,) SUGAR column-6D for 510-D Tracker
    gen_obj_pos_b: np.ndarray       # (3,) EMA-smoothed `torso_link` position for Generator
    gen_obj_quat_b: np.ndarray      # (4,) EMA-smoothed `wxyz` for Generator
    est_obj_z_above_floor_m: float  # Estimated box center height above floor (m)
    est_obj_speed_mps: float        # Estimated box linear speed (m/s)
    vision_dropout_steps: int
    vision_lost_timeout: bool


class BoxPoseFusionFSM:
    """50Hz stateful pose fusion across Gemini 335 D2C geometry, bilateral palm FK, and LIO world memory."""

    def __init__(
        self,
        *,
        box_rest_z_m: float = 0.14,
        fk_entry_dist_m: float = 0.38,
        fk_palm_span_range_m: tuple[float, float] = (0.26, 0.42),
        fk_palm_consistency_m: float = 0.14,
        fk_entry_contact_thresh: float = 0.50,
        fk_exit_contact_thresh: float = 0.25,
        reacquire_vision_frames: int = 3,
        max_vision_dropout_steps: int = 25,
        gen_ema_alpha: float = 0.45,
        transition_blend_steps: int = 3,
        control_dt: float = 0.02,
    ) -> None:
        self.box_rest_z_m = float(box_rest_z_m)
        self.fk_entry_dist_m = float(fk_entry_dist_m)
        self.fk_palm_span_range_m = (float(fk_palm_span_range_m[0]), float(fk_palm_span_range_m[1]))
        self.fk_palm_consistency_m = float(fk_palm_consistency_m)
        self.fk_entry_contact_thresh = float(fk_entry_contact_thresh)
        self.fk_exit_contact_thresh = float(fk_exit_contact_thresh)
        self.reacquire_vision_frames = max(1, int(reacquire_vision_frames))
        self.max_vision_dropout_steps = max(1, int(max_vision_dropout_steps))
        self.gen_ema_alpha = max(0.05, min(1.0, float(gen_ema_alpha)))
        self.transition_blend_steps = max(0, int(transition_blend_steps))
        self.control_dt = float(control_dt)
        self.reset()

    def reset(
        self,
        init_pos_b: np.ndarray | None = None,
        init_quat_b: np.ndarray | None = None,
        ref_forward_quat_b: np.ndarray | None = None,
        T_W_torso: np.ndarray | None = None,
    ) -> None:
        self.state = "VISION_TRACK"
        self._last_pos_b = (
            np.array([0.75, 0.0, -0.65], dtype=np.float64)
            if init_pos_b is None
            else np.asarray(init_pos_b, dtype=np.float64).copy()
        )
        q_ref0 = (
            np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
            if ref_forward_quat_b is None
            else quat_normalize_np(ref_forward_quat_b)
        )
        self._last_quat_b = (
            q_ref0.copy()
            if init_quat_b is None
            else canonicalize_c2_quat_continuity(quat_normalize_np(init_quat_b), q_ref0)
        )
        self._gen_pos_b = self._last_pos_b.copy()
        self._gen_quat_b = self._last_quat_b.copy()
        self._gen_pos_w: np.ndarray | None = None
        self._gen_quat_w: np.ndarray | None = None
        self._world_hold_pos_w: np.ndarray | None = None
        self._world_hold_yaw_w: float = 0.0
        if T_W_torso is not None and init_pos_b is not None:
            R_wt = T_W_torso[:3, :3]
            p_wt = T_W_torso[:3, 3]
            self._world_hold_pos_w = R_wt @ self._last_pos_b + p_wt
            R_wb = R_wt @ quat_to_rotmat_np(self._last_quat_b)
            self._world_hold_yaw_w = math.atan2(float(R_wb[1, 0]), float(R_wb[0, 0]))
            self._gen_pos_w = self._world_hold_pos_w.copy()
            self._gen_quat_w = rotmat_to_quat_np(R_wb)
        self._vision_streak = 0
        self._vision_dropout_steps = 0
        self._reloc_streak = 0
        self._fk_pos_offset_b: np.ndarray | None = None
        self._fk_quat_c4_mul = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self._fk_bad_span_steps: int = 0
        self._blend_remaining = 0
        self._blend_from_pos = self._last_pos_b.copy()
        self._blend_from_quat = self._last_quat_b.copy()
        self._settled = False
        self._prev_settled_arg = False
        self._had_contact_intent = False
        self._vision_yaw_w: float | None = None
        self._yaw_reject_steps = 0
        self._yaw_reject_fresh = 0
        self._world_pos_ring: list[np.ndarray] = []
        self._est_speed_mps = 0.0

    def _latch_world_ground_snapshot(
        self,
        pos_b: np.ndarray,
        quat_b: np.ndarray,
        kin: OnboardKinematicsState,
        T_W_torso: np.ndarray | None,
        *,
        project_to_ground: bool,
    ) -> None:
        """Cache box pose in odometry world `W` so torso motion during blind-zone/turn-around stays compensated."""
        _ = kin
        if T_W_torso is None:
            self._world_hold_pos_w = None
            return
        R_wt = T_W_torso[:3, :3]
        p_wt = T_W_torso[:3, 3]
        pos_w = R_wt @ pos_b + p_wt
        R_wb = R_wt @ quat_to_rotmat_np(quat_b)
        yaw_w = math.atan2(float(R_wb[1, 0]), float(R_wb[0, 0]))
        if project_to_ground:
            pos_w = np.array([pos_w[0], pos_w[1], self.box_rest_z_m], dtype=np.float64)
        self._world_hold_pos_w = pos_w
        self._world_hold_yaw_w = yaw_w

    def _read_world_snapshot_in_torso(
        self,
        kin: OnboardKinematicsState,
        T_W_torso: np.ndarray | None,
        *,
        force_ground_z: bool,
    ) -> tuple[np.ndarray, np.ndarray]:
        if T_W_torso is not None and self._world_hold_pos_w is not None:
            R_wt = T_W_torso[:3, :3]
            p_wt = T_W_torso[:3, 3]
            w_pos = self._world_hold_pos_w.copy()
            if force_ground_z:
                w_pos[2] = self.box_rest_z_m
            pos_b = R_wt.T @ (w_pos - p_wt)
            R_wb = rpy_to_rotmat_np(0.0, 0.0, self._world_hold_yaw_w)
            quat_b = rotmat_to_quat_np(R_wt.T @ R_wb)
            return pos_b, canonicalize_c2_quat_continuity(quat_b, self._last_quat_b)

        pos_gt = kin.R_g_torso @ self._last_pos_b
        if force_ground_z:
            pos_gt[2] = kin.z_floor_in_g_torso + self.box_rest_z_m
        R_gt_b = kin.R_g_torso @ quat_to_rotmat_np(self._last_quat_b)
        yaw_gt = math.atan2(float(R_gt_b[1, 0]), float(R_gt_b[0, 0]))
        pos_b = kin.R_g_torso.T @ pos_gt
        quat_b = rotmat_to_quat_np(kin.R_g_torso.T @ rpy_to_rotmat_np(0.0, 0.0, yaw_gt))
        return pos_b, canonicalize_c2_quat_continuity(quat_b, self._last_quat_b)

    def _vision_orientation(
        self,
        quat_b: np.ndarray,
        kin: OnboardKinematicsState,
        T_W_torso: np.ndarray | None,
        picking_up: bool,
        new_frame: bool,
        *,
        allow_reacquire: bool = False,
    ) -> np.ndarray:
        heading = 0.0 if T_W_torso is None else math.atan2(float(T_W_torso[1, 0]), float(T_W_torso[0, 0]))
        ref = self._last_quat_b
        if self._vision_yaw_w is not None and (picking_up or self._yaw_reject_steps):
            R_g_box = rpy_to_rotmat_np(0.0, 0.0, self._vision_yaw_w - heading)
            ref = rotmat_to_quat_np(kin.R_g_torso.T @ R_g_box)
            q = canonicalize_c2_quat_continuity(quat_b, ref)
            if self._yaw_reject_steps and not new_frame:
                self._yaw_reject_steps += 1
                return ref
            if abs(float(np.dot(q, ref))) < math.cos(_PICKUP_YAW_MAX_STEP_RAD / 2.0):
                if allow_reacquire and (not picking_up) and self._yaw_reject_fresh >= 2:
                    # Three consecutive fresh high-confidence unclipped `top_rect` frames agree on the
                    # true orientation after an earlier border/occlusion glitch -> unlock immediately!
                    self._yaw_reject_steps = 0
                    self._yaw_reject_fresh = 0
                else:
                    self._yaw_reject_steps += 1
                    if new_frame and allow_reacquire:
                        self._yaw_reject_fresh += 1
                    return ref
        else:
            q = canonicalize_c2_quat_continuity(quat_b, ref)
        self._yaw_reject_steps = 0
        self._yaw_reject_fresh = 0
        R_g_box = kin.R_g_torso @ quat_to_rotmat_np(q)
        self._vision_yaw_w = heading + math.atan2(float(R_g_box[1, 0]), float(R_g_box[0, 0]))
        return q

    def _start_transition_blend(self) -> None:
        if self.transition_blend_steps > 0:
            self._blend_from_pos = self._last_pos_b.copy()
            self._blend_from_quat = self._last_quat_b.copy()
            self._blend_remaining = self.transition_blend_steps

    def update(
        self,
        *,
        vision_det: BoxDetectionResult | None,
        has_new_vision_frame: bool,
        kin: OnboardKinematicsState,
        contact_intent: float,
        T_W_torso: np.ndarray | None = None,
        T_W_torso_vision: np.ndarray | None = None,
        settled: bool = False,
    ) -> FusedBoxPoseOutput:
        """Advance 50Hz fusion FSM by one control step (`20 ms`)."""
        vision_valid = (vision_det is not None) and bool(vision_det.valid) and (vision_det.confidence >= 0.35)
        if has_new_vision_frame and vision_valid:
            self._vision_streak += 1
            self._vision_dropout_steps = 0
        else:
            self._vision_dropout_steps += 1
            if has_new_vision_frame or self._vision_dropout_steps >= self.max_vision_dropout_steps:
                self._vision_streak = 0
        if self._vision_dropout_steps >= self.max_vision_dropout_steps:
            vision_valid = False

        # Auto-unlock `_settled` if live D2C vision observes the box relocated in front of the robot
        if self._settled and (not settled):
            self._settled = False
        if self._settled and has_new_vision_frame and vision_valid and vision_det is not None:
            hold_pos_b, _ = self._read_world_snapshot_in_torso(kin, T_W_torso, force_ground_z=True)
            if float(np.linalg.norm(vision_det.obj_pos_b[:2] - hold_pos_b[:2])) > 0.14:
                self._reloc_streak += 1
                if self._reloc_streak >= 2:
                    self._settled = False
                    self.state = "VISION_TRACK"
                    self._reloc_streak = 0
            else:
                self._reloc_streak = 0

        # MUST use 3D norm `||pos_b||` (matching `trainer.py` L1619 `box_dist_b < 0.36`), NOT 2D XY norm!
        # On the floor (`z_torso ~ -0.60m`), 3D norm is ~0.72m so FK never engages prematurely before hands reach down!
        cur_dist = float(np.linalg.norm(self._last_pos_b))
        palm_dist = float(np.linalg.norm(kin.palm_box_pos_b))
        palm_vs_vis = float(np.linalg.norm(kin.palm_box_pos_b - self._last_pos_b))
        palm_vs_vis_g = kin.R_g_torso @ (kin.palm_box_pos_b - self._last_pos_b)
        palm_vs_vis_xy = float(math.hypot(float(palm_vs_vis_g[0]), float(palm_vs_vis_g[1])))
        palm_z_above_floor = float((kin.R_g_torso @ kin.palm_box_pos_b)[2] - kin.z_floor_in_g_torso)
        span_lo, span_hi = self.fk_palm_span_range_m
        valid_clamp_span = (span_lo - 0.02) <= kin.palm_span_m <= (span_hi + 0.02)
        valid_clamp_grasp = (
            (span_lo <= kin.palm_span_m <= span_hi)
            and (palm_vs_vis < self.fk_palm_consistency_m)
        )
        # Critical real-robot & low-FPS fix: when arms occlude the box DURING AN ACTUAL LIFT (`not vision_valid`,
        # hands directly above the last seen box in XY `palm_vs_vis_xy < 0.22 m`, and hands already lifted above
        # floor box height `palm_z > rest_z + 0.14m` while clamped at box width), `_last_pos_b` may still sit on
        # the stale floor pose `~0.40 m` below the palms! Engage `BLIND_FK_LOCK` via bilateral palm clamp geometry
        # so a genuinely lifted box NEVER stays frozen behind the walking robot, while strictly refusing to
        # trigger on an empty-handed miss (large XY mismatch) or before hands lift off the floor!
        occluded_lift_clamp = (
            (not vision_valid)
            and valid_clamp_span
            and (palm_dist < 0.48)
            and (palm_vs_vis_xy < 0.22)
            and (palm_z_above_floor > self.box_rest_z_m + 0.14)
        )
        near_chest = (
            ((cur_dist < self.fk_entry_dist_m) and (palm_vs_vis < 0.18))
            or occluded_lift_clamp
            or ((not vision_valid) and (valid_clamp_grasp or ((palm_dist < self.fk_entry_dist_m) and (palm_vs_vis < 0.18))))
        )

        prev_state = self.state
        if self.state == "VISION_TRACK":
            if (contact_intent > self.fk_entry_contact_thresh) and near_chest:
                self.state = "BLIND_FK_LOCK"
                self._vision_dropout_steps = 0
                # Latch whether robot grasped narrow 0.30m face (I) or wide 0.34m face (Rz(90deg)) so physical
                # box orientation stays 100% continuous across VISION_TRACK -> BLIND_FK_LOCK -> RELEASE_HOLD!
                _, best_c4 = canonicalize_c4_quat_with_mul(kin.palm_box_quat_b, self._last_quat_b)
                self._fk_quat_c4_mul = best_c4
                # Softly anchor small grasp offset (< 6 cm) between last clean vision pose and palm FK at grasp entry
                raw_off = self._last_pos_b - kin.palm_box_pos_b
                if float(np.linalg.norm(raw_off)) < 0.08:
                    self._fk_pos_offset_b = np.clip(raw_off, -0.045, 0.045)
                else:
                    self._fk_pos_offset_b = np.zeros(3, dtype=np.float64)
        elif self.state == "BLIND_FK_LOCK":
            palm_z_above_floor = float((kin.R_g_torso @ kin.palm_box_pos_b)[2] - kin.z_floor_in_g_torso)
            hands_lowered_or_opened = (palm_z_above_floor < 0.44) or (kin.palm_span_m > self.fk_palm_span_range_m[1])
            # Phantom-lift / mid-lift drop guard (Section 17.3 S4-01): real 0.30m box clamp spans `0.300..0.308 m`;
            # if palms collapse inward `< 0.235 m` or open `> 0.44 m` while raised for >= 10 steps (0.20 s), the box
            # slipped out -> exit `BLIND_FK_LOCK` immediately so Gemini 335 wakes up and re-acquires the floor box!
            if palm_z_above_floor > 0.34 and (kin.palm_span_m < 0.235 or kin.palm_span_m > 0.44):
                self._fk_bad_span_steps += 1
            else:
                self._fk_bad_span_steps = 0
            if (contact_intent < self.fk_exit_contact_thresh) and hands_lowered_or_opened:
                self._latch_world_ground_snapshot(
                    self._last_pos_b,
                    self._last_quat_b,
                    kin,
                    T_W_torso,
                    project_to_ground=True,
                )
                self._fk_pos_offset_b = None
                self._fk_bad_span_steps = 0
                self.state = (
                    "VISION_TRACK"
                    if (vision_valid and self._vision_streak >= self.reacquire_vision_frames)
                    else "RELEASE_HOLD"
                )
                self._vision_dropout_steps = 0
            elif self._fk_bad_span_steps >= 10:
                self._latch_world_ground_snapshot(
                    self._last_pos_b,
                    self._last_quat_b,
                    kin,
                    T_W_torso,
                    project_to_ground=True,
                )
                self._fk_pos_offset_b = None
                self._fk_bad_span_steps = 0
                self.state = "RELEASE_HOLD"
                self._vision_dropout_steps = 0
            elif (
                vision_valid
                and (self._vision_streak >= self.reacquire_vision_frames)
                and (cur_dist >= self.fk_entry_dist_m + 0.05)
                and (kin.palm_span_m > self.fk_palm_span_range_m[1])
            ):
                self._fk_pos_offset_b = None
                self._fk_bad_span_steps = 0
                self.state = "VISION_TRACK"
                self._vision_dropout_steps = 0
        elif self.state == "RELEASE_HOLD":
            # Require actual 3D proximity to the grounded box (`palm_vs_vis < 0.18 m`) AND physically valid box
            # clamp span (`0.24..0.44 m`) so standing up empty-handed or collapsed empty palms NEVER falsely
            # re-enter `BLIND_FK_LOCK` and block `SAFE_STAND` or cause `S4-01` phantom-lift ping-pong!
            if (contact_intent > self.fk_entry_contact_thresh) and valid_clamp_span and (
                ((palm_dist < self.fk_entry_dist_m) and (palm_vs_vis < 0.18)) or valid_clamp_grasp
            ):
                self.state = "BLIND_FK_LOCK"
                _, best_c4 = canonicalize_c4_quat_with_mul(kin.palm_box_quat_b, self._last_quat_b)
                self._fk_quat_c4_mul = best_c4
                self._fk_pos_offset_b = np.zeros(3, dtype=np.float64)
            elif vision_valid and self._vision_streak >= self.reacquire_vision_frames:
                self.state = "VISION_TRACK"
                self._vision_dropout_steps = 0

        if self.state != prev_state:
            self._vision_yaw_w = None
            self._yaw_reject_steps = 0
            self._yaw_reject_fresh = 0
            self._fk_bad_span_steps = 0
            self._start_transition_blend()

        rising_settled = bool(settled) and (not self._prev_settled_arg)
        self._prev_settled_arg = bool(settled)

        if rising_settled and not self._settled:
            self._latch_world_ground_snapshot(
                self._last_pos_b, self._last_quat_b, kin, T_W_torso, project_to_ground=True
            )
            self._settled = True

        if self._settled:
            raw_pos_b, raw_quat_b = self._read_world_snapshot_in_torso(kin, T_W_torso, force_ground_z=True)
            if T_W_torso is not None:
                R = T_W_torso[:3, :3]
                heading = math.atan2(float(R[1, 0]), float(R[0, 0]))
                R_g_box = rpy_to_rotmat_np(0.0, 0.0, self._world_hold_yaw_w - heading)
                raw_quat_b = canonicalize_c2_quat_continuity(
                    rotmat_to_quat_np(kin.R_g_torso.T @ R_g_box), self._last_quat_b
                )
        elif self.state == "BLIND_FK_LOCK":
            off_b = np.zeros(3, dtype=np.float64) if self._fk_pos_offset_b is None else self._fk_pos_offset_b
            # Decay entry offset gently toward pure calibrated palm FK center during carry
            if self._fk_pos_offset_b is not None:
                self._fk_pos_offset_b = 0.94 * self._fk_pos_offset_b
            raw_pos_b = kin.palm_box_pos_b + off_b
            palm_phys_quat_b = quat_normalize_np(quat_mul_np(kin.palm_box_quat_b, self._fk_quat_c4_mul))
            raw_quat_b = canonicalize_c2_quat_continuity(palm_phys_quat_b, self._last_quat_b)
        elif self.state == "RELEASE_HOLD":
            raw_pos_b, raw_quat_b = self._read_world_snapshot_in_torso(kin, T_W_torso, force_ground_z=True)
        else:  # VISION_TRACK
            if vision_valid and vision_det is not None:
                if T_W_torso is not None and T_W_torso_vision is not None:
                    # Full 6-DoF SE(3) latency compensation: transform capture-time torso measurement into world W
                    # using exact capture pose `T_W_torso_vision`, then re-project into current 50 Hz `T_W_torso`!
                    # Eliminates the 8-15 cm forward walking lag that caused approach braking overshoot / box kicking.
                    T_wc = np.asarray(T_W_torso_vision, dtype=np.float64)
                    R_wc = T_wc[:3, :3]
                    p_wc = T_wc[:3, 3]
                    R_wn = T_W_torso[:3, :3]
                    p_wn = T_W_torso[:3, 3]
                    p_box_w_cap = R_wc @ vision_det.obj_pos_b + p_wc
                    R_box_w_cap = R_wc @ quat_to_rotmat_np(vision_det.obj_quat_b)
                    comp_pos_b = R_wn.T @ (p_box_w_cap - p_wn)
                    comp_quat_b = rotmat_to_quat_np(R_wn.T @ R_box_w_cap)
                elif vision_det.R_g_torso_at_capture is not None:
                    dR_now_from_cap = kin.R_g_torso.T @ vision_det.R_g_torso_at_capture
                    comp_pos_b = dR_now_from_cap @ vision_det.obj_pos_b
                    comp_quat_b = rotmat_to_quat_np(dR_now_from_cap @ quat_to_rotmat_np(vision_det.obj_quat_b))
                else:
                    comp_pos_b = vision_det.obj_pos_b.copy()
                    comp_quat_b = vision_det.obj_quat_b.copy()
                raw_pos_b = comp_pos_b
                box_height = float((kin.R_g_torso @ comp_pos_b)[2] - kin.z_floor_in_g_torso)
                picking_up = (
                    contact_intent > self.fk_entry_contact_thresh
                    and box_height < self.box_rest_z_m + 0.15
                )
                is_partial_border = vision_det.mode != "top_rect"
                # Stationary grounded box cannot jump or random-walk on arm-occluded / border-clipped frames!
                # During deep squat (`pelvis_z < 0.62 m`), arms pass directly across the 35-deg camera FOV right above
                # the box, so clipped frames MUST hold the clean pre-squat world anchor instead of drifting Y by ±8 cm.
                if (
                    is_partial_border
                    and T_W_torso is not None
                    and self._world_hold_pos_w is not None
                    and contact_intent < self.fk_exit_contact_thresh
                ):
                    cand_w = T_W_torso[:3, :3] @ raw_pos_b + T_W_torso[:3, 3]
                    if (
                        float(kin.pelvis_height_above_floor_m) < 0.62
                        or float(np.linalg.norm(cand_w[:2] - self._world_hold_pos_w[:2])) > 0.06
                    ):
                        raw_pos_b, raw_quat_b = self._read_world_snapshot_in_torso(kin, T_W_torso, force_ground_z=False)
                    else:
                        raw_quat_b = self._vision_orientation(
                            comp_quat_b, kin, T_W_torso, True, has_new_vision_frame
                        )
                        # Gently blend partial-border observation into world anchor (prevents multi-frame random walk)
                        self._world_hold_pos_w = 0.80 * self._world_hold_pos_w + 0.20 * cand_w
                else:
                    box_dist_xy = math.hypot(float(raw_pos_b[0]), float(raw_pos_b[1]))
                    raw_quat_b = self._vision_orientation(
                        comp_quat_b,
                        kin,
                        T_W_torso,
                        picking_up,
                        has_new_vision_frame,
                        allow_reacquire=(not picking_up and box_dist_xy >= 0.78 and float(vision_det.confidence) >= 0.65),
                    )
                    self._latch_world_ground_snapshot(raw_pos_b, raw_quat_b, kin, T_W_torso, project_to_ground=False)
            else:
                if self._yaw_reject_steps:
                    self._yaw_reject_steps += 1
                raw_pos_b, raw_quat_b = self._read_world_snapshot_in_torso(kin, T_W_torso, force_ground_z=False)

        if self._blend_remaining > 0 and self.transition_blend_steps > 0:
            alpha = float(self.transition_blend_steps - self._blend_remaining + 1) / float(self.transition_blend_steps + 1)
            raw_pos_b = (1.0 - alpha) * self._blend_from_pos + alpha * raw_pos_b
            raw_quat_b = slerp_quat_np(self._blend_from_quat, raw_quat_b, alpha)
            self._blend_remaining -= 1

        self._last_pos_b = raw_pos_b
        self._last_quat_b = raw_quat_b
        ori_6d = sugar_rot6d_from_quat_np(raw_quat_b)

        a_g = self.gen_ema_alpha
        if self.state != "BLIND_FK_LOCK" and T_W_torso is not None:
            # Smooth grounded/stationary box in world frame `W` then project instantaneously back into current
            # `T_W_torso`: removes torso-frame EMA steady-state walking lag (~24 ms / ~1.5 cm) during approach!
            R_wt = T_W_torso[:3, :3]
            p_wt = T_W_torso[:3, 3]
            raw_pos_w = R_wt @ raw_pos_b + p_wt
            raw_quat_w = rotmat_to_quat_np(R_wt @ quat_to_rotmat_np(raw_quat_b))
            if self._gen_pos_w is None or self._gen_quat_w is None or float(np.linalg.norm(raw_pos_w - self._gen_pos_w)) > 0.25:
                self._gen_pos_w = raw_pos_w.copy()
                self._gen_quat_w = raw_quat_w.copy()
            else:
                self._gen_pos_w = (1.0 - a_g) * self._gen_pos_w + a_g * raw_pos_w
                self._gen_quat_w = slerp_quat_np(self._gen_quat_w, raw_quat_w, a_g)
            self._gen_pos_b = R_wt.T @ (self._gen_pos_w - p_wt)
            self._gen_quat_b = canonicalize_c2_quat_continuity(
                rotmat_to_quat_np(R_wt.T @ quat_to_rotmat_np(self._gen_quat_w)),
                raw_quat_b,
            )
        else:
            self._gen_pos_w = None
            self._gen_quat_w = None
            self._gen_pos_b = (1.0 - a_g) * self._gen_pos_b + a_g * raw_pos_b
            self._gen_quat_b = slerp_quat_np(self._gen_quat_b, raw_quat_b, a_g)

        pos_gt = kin.R_g_torso @ raw_pos_b
        est_z_above_floor = float(pos_gt[2] - kin.z_floor_in_g_torso)
        if contact_intent > self.fk_entry_contact_thresh:
            self._had_contact_intent = True
        if (
            self._had_contact_intent
            and contact_intent < self.fk_exit_contact_thresh
            and self.state == "VISION_TRACK"
            and not self._settled
            and vision_valid
            and vision_det is not None
            and vision_det.side_rest_center_z_m is not None
        ):
            est_z_above_floor = vision_det.side_rest_center_z_m

        if T_W_torso is not None:
            pos_w_now = T_W_torso[:3, :3] @ raw_pos_b + T_W_torso[:3, 3]
        else:
            pos_w_now = pos_gt

        self._world_pos_ring.append(pos_w_now.copy())
        if len(self._world_pos_ring) > 19:
            self._world_pos_ring.pop(0)
        if len(self._world_pos_ring) >= 15:
            arr_w = np.stack(self._world_pos_ring, axis=0)
            p_head = np.median(arr_w[-4:], axis=0)
            p_tail = np.median(arr_w[:4], axis=0)
            dt_span = float(len(self._world_pos_ring) - 4) * max(self.control_dt, 1e-4)
            win_spd = float(np.linalg.norm(p_head - p_tail)) / max(dt_span, 0.10)
            self._est_speed_mps = 0.65 * self._est_speed_mps + 0.35 * min(win_spd, 3.0)

        lost_timeout = self.state != "BLIND_FK_LOCK" and (
            max(self._vision_dropout_steps, self._yaw_reject_steps) >= self.max_vision_dropout_steps
        )
        return FusedBoxPoseOutput(
            state=self.state,
            tracker_obj_pos_b=raw_pos_b.copy(),
            tracker_obj_quat_b=raw_quat_b.copy(),
            tracker_obj_ori_6d=ori_6d,
            gen_obj_pos_b=self._gen_pos_b.copy(),
            gen_obj_quat_b=self._gen_quat_b.copy(),
            est_obj_z_above_floor_m=est_z_above_floor,
            est_obj_speed_mps=self._est_speed_mps,
            vision_dropout_steps=self._vision_dropout_steps,
            vision_lost_timeout=lost_timeout,
        )
