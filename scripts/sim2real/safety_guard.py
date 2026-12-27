"""Hardware Safety Guard & Unified Debug-Mode Damping Contract for Unitree G1 EDU (29-DoF).

Strictly enforces `INV-01` (Python 3.8.10 AST), `INV-03` (`lowstate_timeout_ms=100`, `lowcmd_watchdog_timeout_ms=120`),
`INV-04` (unified 29-joint `kp=0, kd=8.0` debug-mode damping, NEVER returning to `SelectMode("ai")`), and `INV-05`
(hard-fault millisecond auto-damping ONLY on motor/fall survival limits; soft faults enter closed-loop `SAFE_STAND`).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional, Sequence, Tuple, Union

import numpy as np

from .kinematics_np import G1_29DOF_KINEMATIC_TREE, G1_29DOF_SDK_JOINT_NAMES


def _sdk_joint_limits() -> Tuple[np.ndarray, np.ndarray]:
    lo = np.full(29, -3.14, dtype=np.float64)
    hi = np.full(29, 3.14, dtype=np.float64)
    name_to_idx = {n: i for i, n in enumerate(G1_29DOF_SDK_JOINT_NAMES)}
    for row in G1_29DOF_KINEMATIC_TREE:
        jname = row[2]
        if jname is not None and jname in name_to_idx:
            idx = name_to_idx[jname]
            lo[idx] = float(row[6])
            hi[idx] = float(row[7])
    return lo, hi


SDK_JOINT_LOWER_RAD, SDK_JOINT_UPPER_RAD = _sdk_joint_limits()


def compute_damping_kd_sdk(
    kd_leg_waist: float = 8.0,
    kd_arm: float = 8.0,
    kd_wrist: float = 8.0,
) -> np.ndarray:
    """Return 29-D SDK damping vector (`INV-04`: uniform `8.0` Nm*s/rad matching SONIC E-stop feel)."""
    kd = np.full(29, float(kd_leg_waist), dtype=np.float64)
    # SDK 15..18 left shoulder/elbow, 19..21 left wrist, 22..25 right shoulder/elbow, 26..28 right wrist
    kd[15:19] = float(kd_arm)
    kd[19:22] = float(kd_wrist)
    kd[22:26] = float(kd_arm)
    kd[26:29] = float(kd_wrist)
    return kd


@dataclass
class SafetyGuardConfig:
    """Hard-fault motor-protection limits & command clamp thresholds (`INV-03/04/05`)."""

    max_roll_deg: float = 45.0
    min_pitch_deg: float = -35.0
    max_pitch_deg: float = 95.0
    max_joint_vel_rad_s: float = 28.0
    lowstate_timeout_ms: float = 100.0
    lowcmd_watchdog_timeout_ms: float = 120.0
    joint_limit_margin_rad: float = 0.03
    virtual_pd_headroom_rad: float = 1.60  # Virtual PD setpoint headroom beyond physical limits (`tau = kp*(q_tgt - q)`)
    max_q_target_step_rad: float = 0.60
    damping_kd_leg_waist: float = 8.0
    damping_kd_arm: float = 8.0
    damping_kd_wrist: float = 8.0
    motor_temp_hard_c: float = 95.0
    stall_track_err_rad: float = 1.85
    stall_vel_thresh_rad_s: float = 0.25
    stall_max_steps: int = 25


@dataclass
class SafetyFilterResult:
    ok: bool
    hard_fault: bool
    fault_reason: str
    q_target_sdk: np.ndarray
    kp_sdk: np.ndarray
    kd_sdk: np.ndarray


def quat_wxyz_to_roll_pitch_deg(quat_wxyz: Union[Sequence[float], np.ndarray]) -> Tuple[float, float]:
    """Extract IMU roll and pitch in degrees from normalized quaternion `(w, x, y, z)`."""
    q = np.asarray(quat_wxyz, dtype=np.float64).reshape(4)
    n = float(np.linalg.norm(q))
    if n < 1e-8 or (not math.isfinite(n)):
        return 999.0, 999.0
    w, x, y, z = float(q[0] / n), float(q[1] / n), float(q[2] / n), float(q[3] / n)
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)
    sinp = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
    pitch = math.asin(sinp)
    return math.degrees(roll), math.degrees(pitch)


class SafetyGuard:
    """50 Hz millisecond hard-fault safety gate & command filter for G1 29-DoF low-level control."""

    def __init__(self, cfg: Optional[SafetyGuardConfig] = None) -> None:
        self.cfg = SafetyGuardConfig() if cfg is None else cfg
        self.damping_kd_sdk = compute_damping_kd_sdk(
            kd_leg_waist=self.cfg.damping_kd_leg_waist,
            kd_arm=self.cfg.damping_kd_arm,
            kd_wrist=self.cfg.damping_kd_wrist,
        )
        self.zero_kp_sdk = np.zeros(29, dtype=np.float64)
        self.q_lo = SDK_JOINT_LOWER_RAD + float(self.cfg.joint_limit_margin_rad)
        self.q_hi = SDK_JOINT_UPPER_RAD - float(self.cfg.joint_limit_margin_rad)
        self.q_virt_lo = SDK_JOINT_LOWER_RAD - float(self.cfg.virtual_pd_headroom_rad)
        self.q_virt_hi = SDK_JOINT_UPPER_RAD + float(self.cfg.virtual_pd_headroom_rad)
        self._prev_q_target: Optional[np.ndarray] = None
        self._stall_steps: int = 0
        self._stall_joint_idx: int = -1
        self.tripped: bool = False
        self.trip_reason: str = ""

    def reset(self, init_q_sdk: Optional[np.ndarray] = None) -> None:
        self.tripped = False
        self.trip_reason = ""
        self._stall_steps = 0
        self._stall_joint_idx = -1
        self._prev_q_target = None if init_q_sdk is None else np.asarray(init_q_sdk, dtype=np.float64).copy()

    def build_damping_result(self, q_meas_sdk: np.ndarray, reason: str) -> SafetyFilterResult:
        q_safe = np.asarray(q_meas_sdk, dtype=np.float64).reshape(29)
        if not np.all(np.isfinite(q_safe)):
            q_safe = np.zeros(29, dtype=np.float64)
        return SafetyFilterResult(
            ok=False,
            hard_fault=True,
            fault_reason=str(reason),
            q_target_sdk=q_safe.copy(),
            kp_sdk=self.zero_kp_sdk.copy(),
            kd_sdk=self.damping_kd_sdk.copy(),
        )

    def check_hard_faults(
        self,
        *,
        imu_quat_wxyz: np.ndarray,
        q_meas_sdk: np.ndarray,
        qd_meas_sdk: np.ndarray,
        lowstate_age_ms: float,
        q_cmd_sdk: np.ndarray,
        motor_temp_max_c: float = 0.0,
        motor_temp_hot_idx: int = -1,
    ) -> Optional[str]:
        """Return non-empty hard-fault reason string if motor-survival protection must trigger immediately."""
        if not (
            np.all(np.isfinite(imu_quat_wxyz))
            and np.all(np.isfinite(q_meas_sdk))
            and np.all(np.isfinite(qd_meas_sdk))
            and np.all(np.isfinite(q_cmd_sdk))
            and math.isfinite(float(lowstate_age_ms))
            and math.isfinite(float(motor_temp_max_c))
        ):
            return "nan_or_inf_detected"

        if float(lowstate_age_ms) > float(self.cfg.lowstate_timeout_ms):
            return "lowstate_timeout(%.1fms>%.1fms)" % (float(lowstate_age_ms), float(self.cfg.lowstate_timeout_ms))

        roll_deg, pitch_deg = quat_wxyz_to_roll_pitch_deg(imu_quat_wxyz)
        if abs(roll_deg) > float(self.cfg.max_roll_deg):
            return "roll_exceeded(%.1fdeg)" % roll_deg
        if pitch_deg < float(self.cfg.min_pitch_deg) or pitch_deg > float(self.cfg.max_pitch_deg):
            return "pitch_exceeded(%.1fdeg)" % pitch_deg

        max_qd = float(np.max(np.abs(qd_meas_sdk)))
        if max_qd > float(self.cfg.max_joint_vel_rad_s):
            j_bad = int(np.argmax(np.abs(qd_meas_sdk)))
            return "joint_vel_exceeded(sdk=%d,%.2frad/s)" % (j_bad, max_qd)

        if float(self.cfg.motor_temp_hard_c) > 0.0 and float(motor_temp_max_c) >= float(self.cfg.motor_temp_hard_c):
            return "motor_overtemp_hard(sdk=%d,%.1fC>=%.1fC)" % (
                int(motor_temp_hot_idx),
                float(motor_temp_max_c),
                float(self.cfg.motor_temp_hard_c),
            )

        return None

    def filter_command(
        self,
        *,
        q_cmd_sdk: np.ndarray,
        kp_sdk: np.ndarray,
        kd_sdk: np.ndarray,
        imu_quat_wxyz: np.ndarray,
        q_meas_sdk: np.ndarray,
        qd_meas_sdk: np.ndarray,
        lowstate_age_ms: float,
        motor_temp_max_c: float = 0.0,
        motor_temp_hot_idx: int = -1,
    ) -> SafetyFilterResult:
        """Check survival limits, clip to joint limits & per-step slew limit, or immediately trip to `kd=8.0` damping."""
        if self.tripped:
            return self.build_damping_result(q_meas_sdk, self.trip_reason)

        reason = self.check_hard_faults(
            imu_quat_wxyz=imu_quat_wxyz,
            q_meas_sdk=q_meas_sdk,
            qd_meas_sdk=qd_meas_sdk,
            lowstate_age_ms=lowstate_age_ms,
            q_cmd_sdk=q_cmd_sdk,
            motor_temp_max_c=motor_temp_max_c,
            motor_temp_hot_idx=motor_temp_hot_idx,
        )
        if reason is not None:
            self.tripped = True
            self.trip_reason = reason
            return self.build_damping_result(q_meas_sdk, reason)

        # RL Tracker outputs virtual PD setpoints (`tau = clip(kp*(q_target - q) - kd*qd, +-tau_max)`).
        # Clamping virtual PD targets to physical joint limits starves narrow-range joints (`waist_pitch`,
        # `ankle_roll`) of lifting/balancing torque; bound with `virtual_pd_headroom_rad` + per-step slew limit!
        q_out = np.clip(np.asarray(q_cmd_sdk, dtype=np.float64).reshape(29), self.q_virt_lo, self.q_virt_hi)
        if self._prev_q_target is not None and self.cfg.max_q_target_step_rad > 0.0:
            dq = np.clip(
                q_out - self._prev_q_target,
                -float(self.cfg.max_q_target_step_rad),
                float(self.cfg.max_q_target_step_rad),
            )
            q_out = np.clip(self._prev_q_target + dq, self.q_virt_lo, self.q_virt_hi)
        self._prev_q_target = q_out.copy()

        kp_out = np.clip(np.asarray(kp_sdk, dtype=np.float64).reshape(29), 0.0, 250.0)
        kd_out = np.clip(np.asarray(kd_sdk, dtype=np.float64).reshape(29), 0.0, 20.0)

        # Sustained joint stall / mechanical snag protection (gated on active kp > 10 & low velocity so healthy
        # virtual PD squats up to ~1.72 rad never false-trip while jammed motors trip within 0.50 s).
        if int(self.cfg.stall_max_steps) > 0 and float(self.cfg.stall_track_err_rad) > 0.0:
            q_meas_v = np.asarray(q_meas_sdk, dtype=np.float64).reshape(29)
            qd_meas_v = np.asarray(qd_meas_sdk, dtype=np.float64).reshape(29)
            track_err = np.abs(q_out - q_meas_v)
            vel_abs = np.abs(qd_meas_v)
            stalled_mask = (
                (kp_out > 10.0)
                & (track_err > float(self.cfg.stall_track_err_rad))
                & (vel_abs < float(self.cfg.stall_vel_thresh_rad_s))
            )
            if bool(np.any(stalled_mask)):
                self._stall_steps += 1
                j_bad = int(np.argmax(np.where(stalled_mask, track_err, -1.0)))
                self._stall_joint_idx = j_bad
                if self._stall_steps >= int(self.cfg.stall_max_steps):
                    stall_reason = "joint_stall(sdk=%d,err=%.2frad,qd=%.2frad/s,steps=%d)" % (
                        j_bad,
                        float(track_err[j_bad]),
                        float(vel_abs[j_bad]),
                        int(self._stall_steps),
                    )
                    self.tripped = True
                    self.trip_reason = stall_reason
                    return self.build_damping_result(q_meas_sdk, stall_reason)
            else:
                self._stall_steps = 0
                self._stall_joint_idx = -1

        return SafetyFilterResult(
            ok=True,
            hard_fault=False,
            fault_reason="",
            q_target_sdk=q_out,
            kp_sdk=kp_out,
            kd_sdk=kd_out,
        )
