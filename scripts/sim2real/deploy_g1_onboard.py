"""Continuous Single-Process `5_session` Onboard Deployer for Unitree G1 EDU + Gemini 335 + Mid-360S.

Strictly enforces ALL 12 real-robot hard invariants (`INV-01` ~ `INV-12`):
  - `INV-01`: Python 3.8.10 AST compatible (`from __future__ import annotations`, zero runtime `X | Y`).
  - `INV-02`: Callback-free `rt/lowstate` `KeepLast(1)` on-demand 50 Hz `Read()` (eliminates 500 Hz GIL starvation).
  - `INV-03`: Dedicated `100 Hz` TX thread + `100 ms` `lowstate_timeout` + `120 ms` `lowcmd_watchdog`.
  - `INV-04`: `hold_damping_until_enter()` stays in debug mode with uniform 29-DoF `kp=0, kd=8.0` until `Enter`
              (NEVER calls `SelectMode("ai")` or `LocoClient.Damp()`).
  - `INV-05`: Never auto-damps on `max_steps` or `is_latched`; soft faults enter closed-loop `SAFE_STAND`;
              ONLY `o` / `L2+B` or `SafetyGuard` hard survival faults trigger pure damping.
  - `INV-06`: Single uninterrupted 50 Hz process (`PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE`).
  - `INV-07`: Single-thread mutually-exclusive `AsyncPlanner` (`can_request()` / `cancel()`).
  - `INV-08`: Default `--move_xy 0.90 0` relative carry + hard `>= 0.55 m` carry distance guard.
  - `INV-09/10`: Dual-state pause (`p`/`Space`): holding box locks arms SDK `15..28` + `contact=1.0` and blocks reacquire.
  - Stage A (`--enable_avoidance` off by default): open-space R1~R6; Stage B (`--enable_avoidance`): A* ESDF clutter B1~B3.
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass, field
import gc
import json
import math
import multiprocessing as mp
import os
# Default to single-threaded BLAS/OMP unless caller explicitly configured threads (prevents 4-core CPU oversubscription!)
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from pathlib import Path
import select
import socket
import struct
import sys
import threading
import time
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import yaml

_FUSION_ROOT = Path(__file__).resolve().parents[2]
if str(_FUSION_ROOT) not in sys.path:
    sys.path.insert(0, str(_FUSION_ROOT))

from scripts.sim2real.depth_box_perception import (  # noqa: E402
    BoxDetectionResult,
    CARDBOARD_COLOR_PRIOR,
    DepthBoxEstimator,
    DepthIntrinsics,
    Mid360WorldMapper,
    calibrate_gemini335_from_ground_plane,
)
from scripts.sim2real.gemini335_camera import (  # noqa: E402
    GEMINI335_D2C_640X480,
    GEMINI335_D2C_848X480,
    Gemini335D2CFrame,
    OrbbecGemini335D2CReader,
    PinholeIntrinsicsSpec,
    T_TORSO_GEMINI335_COLOR,
    depth_y16_mm_to_meters,
)
from scripts.sim2real.kinematics_np import (  # noqa: E402
    G1NumpyKinematics,
    OnboardKinematicsState,
    URDF_MID360_POS_TORSO,
    make_se3,
    quat_to_rotmat_np,
    rotmat_to_quat_np,
    rpy_to_rotmat_np,
)
from scripts.sim2real.obstacle_planner import min_chord_gap_2d  # noqa: E402
from scripts.sim2real.policy_runtime import (  # noqa: E402
    OnboardRuntimeConfig,
    OnnxGeneratorBackend,
    OnnxTrackerBackend,
    PolicyRuntime,
    RuntimeStepInput,
)
from scripts.sim2real.pose_fusion_fsm import BoxPoseFusionFSM, slerp_quat_np  # noqa: E402
from scripts.sim2real.safety_guard import (  # noqa: E402
    SafetyFilterResult,
    SafetyGuard,
    SafetyGuardConfig,
    compute_damping_kd_sdk,
    quat_wxyz_to_roll_pitch_deg,
)


# -----------------------------------------------------------------------------
# 1. Start-Box Validity Gate (`ISS-08`) & Local Calibration Helper (`HOST-04`)
# -----------------------------------------------------------------------------

def valid_start_box(
    det: Optional[BoxDetectionResult],
    kin: OnboardKinematicsState,
    *,
    x_range_m: Tuple[float, float] = (0.35, 1.40),
    y_range_m: Tuple[float, float] = (-0.50, 0.50),
    rest_center_z_m: float = 0.14,
    z_abv_tol_m: float = 0.08,
    min_confidence: float = 0.40,
) -> Tuple[bool, str]:
    """Validate stationary grounded start box (`ISS-08`: x in [0.35, 1.40], y in [-0.50, 0.50], |z-0.14|<=0.08)."""
    if det is None or (not det.valid):
        return False, "no_detection"
    if not (float(min_confidence) <= float(det.confidence) <= 1.0):
        return False, "low_conf(%.2f)" % float(det.confidence)
    pos_gt = kin.R_g_torso @ np.asarray(det.obj_pos_b, dtype=np.float64)
    z_abv = float(pos_gt[2] - kin.z_floor_in_g_torso)
    fwd = float(pos_gt[0])
    left = float(pos_gt[1])
    if not (float(x_range_m[0]) <= fwd <= float(x_range_m[1])):
        return False, "x_oob(%.2fm)" % fwd
    if not (float(y_range_m[0]) <= left <= float(y_range_m[1])):
        return False, "y_oob(%.2fm)" % left
    if abs(z_abv - float(rest_center_z_m)) > float(z_abv_tol_m):
        return False, "z_oob(%.3fm)" % z_abv
    return True, "ok"


def load_local_gemini_calib_rpy_deg(calib_path: Path) -> Tuple[float, float, float]:
    """Load `gemini335_calib.yaml` delta RPY (deg), defaulting to `[0.0, 0.0, 0.0]` (`HOST-04`)."""
    if not calib_path.exists():
        return (0.0, 0.0, 0.0)
    data = yaml.safe_load(calib_path.read_text(encoding="utf-8")) or {}
    rpy = data.get("calib_delta_rpy_deg", [0.0, 0.0, 0.0])
    return (float(rpy[0]), float(rpy[1]), float(rpy[2]))


def save_local_gemini_calib_rpy_deg(
    calib_path: Path,
    rpy_deg: Tuple[float, float, float],
    *,
    residual_tilt_deg: float,
    residual_height_mm: float,
    num_inliers: int,
) -> None:
    calib_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "calib_delta_rpy_deg": [round(float(v), 4) for v in rpy_deg],
        "verified_tilt_err_deg": round(float(residual_tilt_deg), 4),
        "verified_height_err_mm": round(float(residual_height_mm), 2),
        "num_inliers": int(num_inliers),
        "updated_unix_sec": round(time.time(), 2),
    }
    calib_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")


def compose_calibrated_gemini_extrinsic(calib_rpy_deg: Tuple[float, float, float]) -> np.ndarray:
    """Compose nominal `T_TORSO_GEMINI335_COLOR` with local `gemini335_calib.yaml` delta RPY (deg)."""
    R_delta = rpy_to_rotmat_np(
        math.radians(float(calib_rpy_deg[0])),
        math.radians(float(calib_rpy_deg[1])),
        math.radians(float(calib_rpy_deg[2])),
    )
    T = T_TORSO_GEMINI335_COLOR.copy()
    T[:3, :3] = R_delta @ T_TORSO_GEMINI335_COLOR[:3, :3]
    return T


class ShmGemini335Reader:
    """Lock-free binary `/dev/shm/fusion-gemini335-1000.v1` reader for `g1-onboard-teleop.service` (`HOST-05`).

    Header layout (little-endian, 40 bytes):
      `magic(4s="FG35") | version(I) | frame_index(Q) | timestamp_ns(Q) | width(I) | height(I) | depth_scale_mm(f) | has_rgb(I)`
    Payload: `uint16[height, width]` depth (1 mm/unit) + optional `uint8[height, width, 3]` RGB.
    """

    HEADER_FMT = "<4sIQQIIfI"
    HEADER_SIZE = struct.calcsize(HEADER_FMT)

    def __init__(self, shm_path: str) -> None:
        self.shm_path = Path(shm_path)
        self._last_frame_index: int = -1

    def get_latest_frame(self) -> Optional[Gemini335D2CFrame]:
        if not self.shm_path.exists():
            return None
        try:
            raw = self.shm_path.read_bytes()
        except Exception:
            return None
        if len(raw) < self.HEADER_SIZE:
            return None
        magic, _ver, fidx, ts_ns, width, height, depth_scale_mm, has_rgb = struct.unpack(
            self.HEADER_FMT, raw[: self.HEADER_SIZE]
        )
        if magic != b"FG35" or width <= 0 or height <= 0:
            return None
        n_px = int(width) * int(height)
        d_bytes = n_px * 2
        off = self.HEADER_SIZE
        if len(raw) < off + d_bytes:
            return None
        depth_u16 = np.frombuffer(raw, dtype=np.uint16, count=n_px, offset=off).reshape((height, width)).copy()
        if abs(float(depth_scale_mm) - 1.0) > 1e-4 and float(depth_scale_mm) > 0.0:
            depth_u16 = np.rint(depth_u16.astype(np.float32) * float(depth_scale_mm)).astype(np.uint16)
        rgb: Optional[np.ndarray] = None
        if int(has_rgb) != 0 and len(raw) >= off + d_bytes + n_px * 3:
            rgb = np.frombuffer(raw, dtype=np.uint8, count=n_px * 3, offset=off + d_bytes).reshape((height, width, 3)).copy()
        if (width, height) == (848, 480):
            spec = GEMINI335_D2C_848X480
        elif (width, height) == (640, 480):
            spec = GEMINI335_D2C_640X480
        else:
            sc = float(width) / 848.0
            spec = PinholeIntrinsicsSpec(
                width=int(width),
                height=int(height),
                fx=GEMINI335_D2C_848X480.fx * sc,
                fy=GEMINI335_D2C_848X480.fy * (float(height) / 480.0),
                cx=sc * (GEMINI335_D2C_848X480.cx + 0.5) - 0.5,
                cy=(float(height) / 480.0) * (GEMINI335_D2C_848X480.cy + 0.5) - 0.5,
                d2c_aligned=True,
            )
        return Gemini335D2CFrame(
            timestamp_s=float(ts_ns) * 1e-9,
            frame_index=int(fidx),
            depth_y16_mm=depth_u16,
            depth_m=depth_y16_mm_to_meters(depth_u16),
            color_bgr=(None if rgb is None else rgb[:, :, ::-1].copy()),
            intrinsics=spec,
            color_rgb=rgb,
        )

    def stop(self) -> None:
        return


class _SyntheticGroundOrbbecReader:
    """Offline synthetic floor-plane D2C reader used ONLY by `TC-12` to test isolated `orbbec` subprocess IPC."""

    def __init__(self, *, width: int = 848, height: int = 480) -> None:
        self._idx = 0
        self._spec = GEMINI335_D2C_640X480 if (int(width), int(height)) == (640, 480) else GEMINI335_D2C_848X480
        kin_c = G1NumpyKinematics().compute_state(np.zeros(29), pelvis_quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0]))
        T_c = compose_calibrated_gemini_extrinsic((0.0, 0.0, 0.0))
        uu, vv = np.meshgrid(np.arange(self._spec.width, dtype=np.float64), np.arange(self._spec.height, dtype=np.float64))
        rays = np.stack([(uu - self._spec.cx) / self._spec.fx, (vv - self._spec.cy) / self._spec.fy, np.ones_like(uu)], axis=-1)
        R_c = kin_c.R_g_torso @ T_c[:3, :3]
        cam_c = kin_c.R_g_torso @ T_c[:3, 3]
        rz = rays[..., 0] * R_c[2, 0] + rays[..., 1] * R_c[2, 1] + rays[..., 2] * R_c[2, 2]
        z = (float(kin_c.z_floor_in_g_torso) - float(cam_c[2])) / np.where(rz < -1e-4, rz, -1.0)
        self._dm = np.where((rz < -1e-4) & (z >= 0.45) & (z <= 3.00), z, 0.0).astype(np.float32)
        self._u16 = np.rint(np.clip(self._dm * 1000.0, 0.0, 65535.0)).astype(np.uint16)

    def start(self) -> None:
        return

    def get_latest_frame(self) -> Gemini335D2CFrame:
        self._idx += 1
        return Gemini335D2CFrame(
            timestamp_s=time.time(),
            frame_index=self._idx,
            depth_y16_mm=self._u16,
            depth_m=self._dm,
            color_bgr=None,
            intrinsics=self._spec,
            color_rgb=None,
        )

    def stop(self) -> None:
        return


@dataclass
class OrbbecCameraConfig:
    """Picklable config for spawning an isolated zero-GIL `pyorbbecsdk` + perception child process (`P0-2`)."""

    width: int = 848
    height: int = 480
    fps: int = 30
    serial_number: Optional[str] = None
    decode_color_bgr: bool = True
    reader_factory: Optional[str] = None  # Optional `module:callable` override for offline unit tests


def _vision_worker_proc(
    source_kind: str,
    source_cfg: Any,
    box_dims_xyz: Tuple[float, float, float],
    calib_rpy_deg: Tuple[float, float, float],
    use_rgb_prior: bool,
    ground_max_tilt_deg: float,
    ground_max_height_err_m: float,
    extract_obstacles: bool,
    min_worker_interval_s: float,
    conn: Any,
) -> None:
    """Isolated child process for SHM or direct Orbbec Gemini 335 perception & `c` calib (ZERO Python GIL impact!)."""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    reader: Any = None
    started_reader = False
    try:
        if source_kind == "shm":
            reader = ShmGemini335Reader(str(source_cfg))
        elif source_kind == "orbbec":
            cfg_d = dict(source_cfg)
            factory_spec = cfg_d.pop("reader_factory", None)
            if factory_spec == "builtin:synthetic_ground":
                reader = _SyntheticGroundOrbbecReader(width=int(cfg_d.get("width", 848)), height=int(cfg_d.get("height", 480)))
            elif factory_spec:
                import importlib

                mod_name, fn_name = str(factory_spec).rsplit(":", 1)
                mod = importlib.import_module(mod_name)
                reader = getattr(mod, fn_name)(**cfg_d)
            else:
                reader = OrbbecGemini335D2CReader(**cfg_d)
            if hasattr(reader, "start"):
                reader.start()
                started_reader = True
        else:
            raise ValueError("Unsupported vision worker source_kind: %s" % source_kind)
    except Exception as exc:
        try:
            conn.send(("ready", False, str(exc)))
        except Exception:
            pass
        try:
            conn.close()
        except Exception:
            pass
        return

    adapter = GeminiLiveVisionAdapter(
        box_dims_xyz=box_dims_xyz,
        calib_rpy_deg=calib_rpy_deg,
        use_rgb_prior=use_rgb_prior,
        ground_max_tilt_deg=ground_max_tilt_deg,
        ground_max_height_err_m=ground_max_height_err_m,
        reader=reader,
        extract_obstacles=extract_obstacles,
        min_worker_interval_s=min_worker_interval_s,
        use_process_for_shm=False,
        use_process_for_orbbec=False,
    )
    latest_state: Optional[Tuple[Any, ...]] = None
    # Short 50 Hz history `(t_wall_s, R_gt, z_fl, arm_sp, T_W_torso)` for exact camera capture-time kin pairing (`P0-4`)
    state_hist: Deque[Tuple[float, np.ndarray, float, np.ndarray, Optional[np.ndarray]]] = deque(maxlen=40)
    last_work_t = 0.0
    try:
        conn.send(("ready", True, ""))
    except Exception:
        if started_reader and reader is not None and hasattr(reader, "stop"):
            try:
                reader.stop()
            except Exception:
                pass
        return
    try:
        while True:
            do_calib_kin: Optional[Any] = None
            got_stop = False
            # Block briefly if idle, otherwise poll up to 10 ms (wakes immediately on Pipe arrival!) keeping freshest state
            wait_t = 0.015 if (latest_state is None or latest_state[0] == "idle") else 0.010
            if conn.poll(wait_t):
                while True:
                    try:
                        msg = conn.recv()
                    except EOFError:
                        got_stop = True
                        break
                    tag = msg[0]
                    if tag == "stop":
                        got_stop = True
                        break
                    elif tag == "calib":
                        do_calib_kin = SimpleNamespace(
                            R_g_torso=msg[1],
                            z_floor_in_g_torso=float(msg[2]),
                            arm_sphere_centers_torso=msg[3],
                        )
                    elif tag == "state":
                        latest_state = msg[1:]
                        t_st_w = float(msg[10]) if len(msg) >= 11 else 0.0
                        if t_st_w > 0.0:
                            state_hist.append((t_st_w, msg[2], float(msg[3]), msg[4], msg[5]))
                    if not conn.poll(0.0):
                        break
            if got_stop:
                break

            if do_calib_kin is not None:
                tv0 = time.perf_counter()
                try:
                    cal_tuple = adapter.calibrate_ground(do_calib_kin)
                    cal_res = (
                        bool(cal_tuple[0]),
                        float(cal_tuple[1]),
                        float(cal_tuple[2]),
                        tuple(float(v) for v in cal_tuple[3]),
                        int(adapter.last_calib_num_inliers),
                        int(adapter.last_calib_frames_used),
                        bool(adapter.last_calib_fallback),
                    )
                except Exception:
                    cal_res = (False, 999.0, 9.99, adapter.calib_rpy_deg, 0, 0, False)
                vms = (time.perf_counter() - tv0) * 1000.0
                last_work_t = time.perf_counter()
                try:
                    conn.send(("calib_res", cal_res, vms))
                except Exception:
                    break
                continue

            if latest_state is None:
                continue
            mode, R_gt, z_fl, arm_sp, t_cap, reaq, reaq_blk, h_pos, h_quat = latest_state[:9]
            if mode == "idle":
                continue
            # Mode-aware pacing to keep 4-core CPU headroom for 50 Hz Tracker + 500 Hz simulator:
            #   ground / detect_slow: 4-5 Hz; active approach detect: ~12.5 Hz (50 Hz IMU+LIO fills inter-frame motion)
            if mode == "ground":
                eff_iv = max(float(min_worker_interval_s), 0.20)
            elif mode == "detect_slow":
                eff_iv = max(float(min_worker_interval_s), 0.25)
            else:
                eff_iv = max(float(min_worker_interval_s), 0.080)
            if eff_iv > 0.0 and last_work_t > 0.0:
                since = time.perf_counter() - last_work_t
                if since < eff_iv:
                    time.sleep(min(0.012, eff_iv - since))
                    continue

            frame, is_new = adapter._pull_latest_frame()
            if frame is None or not is_new:
                continue
            # Strictly pair `kin_lite` & fallback `t_cap` to `frame.timestamp_s` so fast squat pitching NEVER mixes
            # a current torso tilt with a 40-100 ms older depth frame (`P0-4`)!
            R_gt_use, z_fl_use, arm_sp_use, t_cap_use = R_gt, float(z_fl), arm_sp, t_cap
            f_ts = float(frame.timestamp_s)
            if f_ts > 0.0 and state_hist:
                age_f = state_hist[-1][0] - f_ts
                if -0.05 <= age_f <= 0.65:
                    if f_ts <= state_hist[0][0]:
                        _, R_gt_use, z_fl_use, arm_sp_use, t_cap_use = state_hist[0]
                    elif f_ts >= state_hist[-1][0]:
                        _, R_gt_use, z_fl_use, arm_sp_use, t_cap_use = state_hist[-1]
                    else:
                        for i_h in range(len(state_hist) - 1, 0, -1):
                            t0_h, R0_h, z0_h, a0_h, T0_h = state_hist[i_h - 1]
                            t1_h, R1_h, z1_h, a1_h, T1_h = state_hist[i_h]
                            if t0_h <= f_ts <= t1_h:
                                dt_h = t1_h - t0_h
                                al_h = 0.0 if dt_h <= 1e-9 else max(0.0, min(1.0, (f_ts - t0_h) / dt_h))
                                q_i = slerp_quat_np(rotmat_to_quat_np(R0_h), rotmat_to_quat_np(R1_h), al_h)
                                R_gt_use = quat_to_rotmat_np(q_i)
                                z_fl_use = (1.0 - al_h) * z0_h + al_h * z1_h
                                arm_sp_use = a0_h if al_h < 0.5 else a1_h
                                if T0_h is not None and T1_h is not None:
                                    p_ti = (1.0 - al_h) * T0_h[:3, 3] + al_h * T1_h[:3, 3]
                                    q_ti = slerp_quat_np(rotmat_to_quat_np(T0_h[:3, :3]), rotmat_to_quat_np(T1_h[:3, :3]), al_h)
                                    t_cap_use = make_se3(quat_to_rotmat_np(q_ti), p_ti)
                                else:
                                    t_cap_use = T0_h if al_h < 0.5 else T1_h
                                break
            kin_lite = SimpleNamespace(
                R_g_torso=R_gt_use,
                z_floor_in_g_torso=float(z_fl_use),
                arm_sphere_centers_torso=arm_sp_use,
            )
            tv0 = time.perf_counter()
            det_out: Optional[BoxDetectionResult] = None
            gchk_out: Optional[Tuple[bool, float, float]] = None
            creaq_out = False
            try:
                if mode == "ground":
                    gchk_out = adapter.check_ground(kin_lite, frame=frame)
                else:
                    det_out, _ = adapter.poll_detection(
                        kin_lite,
                        reacquire_requested=bool(reaq),
                        reacquire_blocked=bool(reaq_blk),
                        frame=frame,
                        hint_pos_b=h_pos,
                        hint_quat_b=h_quat,
                    )
                    creaq_out = bool(adapter.consumed_reacquire)
            except Exception:
                continue
            vms = (time.perf_counter() - tv0) * 1000.0
            last_work_t = time.perf_counter()
            try:
                conn.send(("vis_res", det_out, t_cap_use, gchk_out, creaq_out, vms, float(frame.timestamp_s)))
            except Exception:
                break
    finally:
        if started_reader and reader is not None and hasattr(reader, "stop"):
            try:
                reader.stop()
            except Exception:
                pass
        try:
            conn.close()
        except Exception:
            pass


def _shm_vision_worker_proc(
    shm_path: str,
    box_dims_xyz: Tuple[float, float, float],
    calib_rpy_deg: Tuple[float, float, float],
    use_rgb_prior: bool,
    ground_max_tilt_deg: float,
    ground_max_height_err_m: float,
    extract_obstacles: bool,
    min_worker_interval_s: float,
    conn: Any,
) -> None:
    """Backwards-compatible wrapper forwarding SHM worker invocation to `_vision_worker_proc`."""
    _vision_worker_proc(
        "shm",
        str(shm_path),
        box_dims_xyz,
        calib_rpy_deg,
        use_rgb_prior,
        ground_max_tilt_deg,
        ground_max_height_err_m,
        extract_obstacles,
        min_worker_interval_s,
        conn,
    )


class GeminiLiveVisionAdapter:
    """Bridges live Orbbec/SHM Gemini 335 D2C frames into `DepthBoxEstimator` + online `GROUND_VERIFY` calibration.

    Supports both real hardware streams (`orbbec` / `shm`) and direct synthetic frame injection in unit tests.
    When `reader` is a `ShmGemini335Reader`, `start_async()` isolates perception into a `multiprocessing` child
    process so heavy NumPy/SciPy depth clustering causes ZERO Python GIL contention with the 50 Hz control loop!
    """

    def __init__(
        self,
        *,
        box_dims_xyz: Tuple[float, float, float] = (0.34, 0.30, 0.28),
        calib_rpy_deg: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        use_rgb_prior: bool = True,
        ground_max_tilt_deg: float = 1.0,
        ground_max_height_err_m: float = 0.015,
        reader: Any = None,
        orbbec_cfg: Optional[OrbbecCameraConfig] = None,
        extract_obstacles: bool = True,
        min_worker_interval_s: float = 0.032,
        use_process_for_shm: bool = True,
        use_process_for_orbbec: bool = True,
    ) -> None:
        self.box_dims_xyz: Tuple[float, float, float] = (
            float(box_dims_xyz[0]),
            float(box_dims_xyz[1]),
            float(box_dims_xyz[2]),
        )
        self.calib_rpy_deg: Tuple[float, float, float] = (
            float(calib_rpy_deg[0]),
            float(calib_rpy_deg[1]),
            float(calib_rpy_deg[2]),
        )
        self.use_rgb_prior = bool(use_rgb_prior)
        self.extract_obstacles = bool(extract_obstacles)
        self.ground_max_tilt_deg = float(ground_max_tilt_deg)
        self.ground_max_height_err_m = float(ground_max_height_err_m)
        self.reader = reader
        self.orbbec_cfg = orbbec_cfg
        self.min_worker_interval_s = max(0.0, float(min_worker_interval_s))
        self.use_process_for_shm = bool(use_process_for_shm)
        self.use_process_for_orbbec = bool(use_process_for_orbbec)
        self.estimator = DepthBoxEstimator(
            box_dims_xyz=box_dims_xyz,
            T_torso_from_opt=compose_calibrated_gemini_extrinsic(self.calib_rpy_deg),
            color_prior=(CARDBOARD_COLOR_PRIOR if use_rgb_prior else None),
            extract_obstacles=bool(extract_obstacles),
        )
        self._last_frame_index: int = -1
        self._last_frame: Optional[Gemini335D2CFrame] = None
        self._last_valid_pos_b: Optional[np.ndarray] = None
        self._last_valid_quat_b: Optional[np.ndarray] = None
        self.consumed_reacquire: bool = False
        self.last_calib_num_inliers: int = 0
        self.last_calib_frames_used: int = 0
        self.last_calib_fallback: bool = False

        # Dedicated background vision worker (`multiprocessing` for SHM -> zero GIL; thread fallback for Orbbec/tests)
        self._async_lock = threading.Lock()
        self._async_evt = threading.Event()
        self._async_running: bool = False
        self._async_thread: Optional[threading.Thread] = None
        self._proc: Any = None
        self._proc_conn: Any = None
        self._proc_last_send_t: float = 0.0
        self._proc_last_mode: str = ""
        self._req_kin: Optional[OnboardKinematicsState] = None
        self._req_T_W_torso: Optional[np.ndarray] = None
        self._req_mode: str = "idle"
        self._req_reacquire: bool = False
        self._req_reacquire_blocked: bool = False
        self._req_hint_pos_b: Optional[np.ndarray] = None
        self._req_hint_quat_b: Optional[np.ndarray] = None
        self._req_calibrate: bool = False
        self._res_seq: int = 0
        self._consumed_res_seq: int = 0
        self._res_det: Optional[BoxDetectionResult] = None
        self._res_T_W_torso: Optional[np.ndarray] = None
        self._res_ground: Optional[Tuple[bool, float, float]] = None
        self._res_calib: Optional[Tuple[bool, float, float, Tuple[float, float, float], int]] = None
        self._res_consumed_reacquire: bool = False
        self._res_vision_ms: float = 0.0
        self._res_frame_ts_s: float = 0.0
        self.last_res_frame_ts_s: float = 0.0
        self._calib_lock = threading.Lock()

    def _pull_latest_frame(self) -> Tuple[Optional[Gemini335D2CFrame], bool]:
        if self.reader is None:
            return self._last_frame, False
        frame = self.reader.get_latest_frame()
        if frame is None:
            return self._last_frame, False
        is_new = int(frame.frame_index) != self._last_frame_index
        if is_new:
            self._last_frame_index = int(frame.frame_index)
            self._last_frame = frame
        return self._last_frame, is_new

    def inject_frame(self, frame: Gemini335D2CFrame) -> None:
        """Inject a frame directly (used for offline verification and unit tests)."""
        self._last_frame = frame
        self._last_frame_index = int(frame.frame_index)

    def check_ground(
        self, kin: OnboardKinematicsState, *, frame: Optional[Gemini335D2CFrame] = None
    ) -> Optional[Tuple[bool, float, float]]:
        """Run non-blocking RANSAC ground-plane check against calibrated `T_torso_opt` (`HOST-04`)."""
        if frame is None:
            frame, is_new = self._pull_latest_frame()
            if frame is None or (self.reader is not None and not is_new):
                return None
        intr = DepthIntrinsics.from_spec(frame.intrinsics)
        rep = calibrate_gemini335_from_ground_plane(
            frame.depth_m, intr, kin, T_torso_from_opt=self.estimator.T_torso_opt
        )
        return (bool(rep.valid), float(rep.tilt_error_deg), float(rep.height_error_m))

    def calibrate_ground(
        self, kin: OnboardKinematicsState, *, frame: Optional[Gemini335D2CFrame] = None, max_iters: int = 3
    ) -> Tuple[bool, float, float, Tuple[float, float, float]]:
        """Iterative press-`c` online ground extrinsic calibration with 3-frame median sway suppression (`HOST-04`)."""
        max_attempts = 1 if frame is not None else 3
        self.last_calib_frames_used = 0
        self.last_calib_fallback = False
        best_fail: Tuple[bool, float, float, Tuple[float, float, float]] = (False, 999.0, 9.99, self.calib_rpy_deg)
        valid_samples: List[Tuple[float, float, float, float, float, int, Gemini335D2CFrame]] = []
        last_fidx_used = -1
        for attempt in range(max_attempts):
            cur_frame = frame
            if cur_frame is None:
                cur_frame, _ = self._pull_latest_frame()
                if cur_frame is None:
                    if attempt + 1 < max_attempts:
                        time.sleep(0.03)
                        continue
                    break
                # Wait briefly for a distinct frame on subsequent samples so standing sway averages out
                if last_fidx_used >= 0 and int(cur_frame.frame_index) == last_fidx_used:
                    time.sleep(0.055)
                    cur_frame, _ = self._pull_latest_frame()
                    if cur_frame is None:
                        continue
                last_fidx_used = int(cur_frame.frame_index)
            intr = DepthIntrinsics.from_spec(cur_frame.intrinsics)
            roll_deg, pitch_deg, yaw_deg = self.calib_rpy_deg
            last_tilt = 999.0
            last_herr = 9.99
            for _ in range(max(1, int(max_iters))):
                T_try = compose_calibrated_gemini_extrinsic((roll_deg, pitch_deg, yaw_deg))
                rep = calibrate_gemini335_from_ground_plane(cur_frame.depth_m, intr, kin, T_torso_from_opt=T_try)
                last_tilt = float(rep.tilt_error_deg)
                last_herr = float(rep.height_error_m)
                if not rep.valid:
                    break
                if last_tilt < 0.15 and abs(last_herr) < 0.004:
                    break
                # Subtract measured normal tilt to cancel mounting roll/pitch offset (clamped to +/-15 deg physical bracket)
                roll_deg = float(np.clip(roll_deg - math.degrees(float(rep.suggested_delta_roll_rad)), -15.0, 15.0))
                pitch_deg = float(np.clip(pitch_deg - math.degrees(float(rep.suggested_delta_pitch_rad)), -15.0, 15.0))

            # Final post-update verification on the calibrated transform
            T_final = compose_calibrated_gemini_extrinsic((roll_deg, pitch_deg, yaw_deg))
            rep_fin = calibrate_gemini335_from_ground_plane(cur_frame.depth_m, intr, kin, T_torso_from_opt=T_final)
            ok = bool(
                rep_fin.valid
                and float(rep_fin.tilt_error_deg) < self.ground_max_tilt_deg
                and abs(float(rep_fin.height_error_m)) < self.ground_max_height_err_m
            )
            if ok:
                valid_samples.append(
                    (
                        roll_deg,
                        pitch_deg,
                        yaw_deg,
                        float(rep_fin.tilt_error_deg),
                        float(rep_fin.height_error_m),
                        int(rep_fin.num_inliers),
                        cur_frame,
                    )
                )
            else:
                best_fail = (
                    False,
                    float(rep_fin.tilt_error_deg if rep_fin.valid else last_tilt),
                    float(rep_fin.height_error_m if rep_fin.valid else last_herr),
                    self.calib_rpy_deg,
                )
                if attempt + 1 < max_attempts:
                    time.sleep(0.05)

        if valid_samples:
            med_r = float(np.median([s[0] for s in valid_samples]))
            med_p = float(np.median([s[1] for s in valid_samples]))
            med_y = float(np.median([s[2] for s in valid_samples]))
            T_med = compose_calibrated_gemini_extrinsic((med_r, med_p, med_y))
            last_frm = valid_samples[-1][6]
            rep_med = calibrate_gemini335_from_ground_plane(
                last_frm.depth_m, DepthIntrinsics.from_spec(last_frm.intrinsics), kin, T_torso_from_opt=T_med
            )
            if (
                rep_med.valid
                and float(rep_med.tilt_error_deg) < self.ground_max_tilt_deg
                and abs(float(rep_med.height_error_m)) < self.ground_max_height_err_m
            ):
                self.last_calib_num_inliers = int(rep_med.num_inliers)
                self.last_calib_frames_used = int(len(valid_samples))
                self.last_calib_fallback = False
                with self._calib_lock:
                    self.calib_rpy_deg = (med_r, med_p, med_y)
                    self.estimator.T_torso_opt = T_med
                return (True, float(rep_med.tilt_error_deg), float(rep_med.height_error_m), self.calib_rpy_deg)
            best_s = min(valid_samples, key=lambda s: s[3])
            T_best = compose_calibrated_gemini_extrinsic((best_s[0], best_s[1], best_s[2]))
            self.last_calib_num_inliers = int(best_s[5])
            self.last_calib_frames_used = int(len(valid_samples))
            self.last_calib_fallback = True
            with self._calib_lock:
                self.calib_rpy_deg = (best_s[0], best_s[1], best_s[2])
                self.estimator.T_torso_opt = T_best
            return (True, best_s[3], best_s[4], self.calib_rpy_deg)
        return best_fail

    def poll_detection(
        self,
        kin: OnboardKinematicsState,
        *,
        reacquire_requested: bool = False,
        reacquire_blocked: bool = False,
        frame: Optional[Gemini335D2CFrame] = None,
        hint_pos_b: Optional[np.ndarray] = None,
        hint_quat_b: Optional[np.ndarray] = None,
    ) -> Tuple[Optional[BoxDetectionResult], bool]:
        """Run `DepthBoxEstimator.detect(...)` whenever a fresh Gemini 335 D2C frame arrives."""
        self.consumed_reacquire = False
        if frame is None:
            frame, is_new = self._pull_latest_frame()
            if frame is None or not is_new:
                return None, False
        if reacquire_requested and not reacquire_blocked:
            self._last_valid_pos_b = None
            self._last_valid_quat_b = None
            self.consumed_reacquire = True
            prev_p = None
            prev_q = None
        else:
            prev_p = hint_pos_b if hint_pos_b is not None else self._last_valid_pos_b
            prev_q = hint_quat_b if hint_quat_b is not None else self._last_valid_quat_b
        intr = DepthIntrinsics.from_spec(frame.intrinsics)
        det = self.estimator.detect(
            frame.depth_m,
            intr,
            kin,
            prev_obj_pos_b=prev_p,
            prev_obj_quat_b=prev_q,
            color_rgb=frame.color_rgb,
        )
        if det.valid:
            self._last_valid_pos_b = det.obj_pos_b.copy()
            self._last_valid_quat_b = det.obj_quat_b.copy()
        return det, True

    def start_async(self) -> None:
        """Start background vision worker (isolated child process for SHM & Orbbec -> ZERO GIL contention on 50 Hz loop!)."""
        if self._async_running or (self.reader is None and self.orbbec_cfg is None):
            return
        self._async_running = True

        proc_spec: Optional[Tuple[str, Any, float]] = None
        if self.use_process_for_shm and isinstance(self.reader, ShmGemini335Reader):
            proc_spec = ("shm", str(self.reader.shm_path), 5.0)
        elif self.use_process_for_orbbec and self.orbbec_cfg is not None:
            proc_spec = (
                "orbbec",
                {
                    "width": int(self.orbbec_cfg.width),
                    "height": int(self.orbbec_cfg.height),
                    "fps": int(self.orbbec_cfg.fps),
                    "serial_number": self.orbbec_cfg.serial_number,
                    "decode_color_bgr": bool(self.orbbec_cfg.decode_color_bgr),
                    "reader_factory": self.orbbec_cfg.reader_factory,
                },
                10.0,
            )

        if proc_spec is not None:
            src_kind, src_cfg, ready_timeout_s = proc_spec
            ctx = mp.get_context("spawn")
            p_conn, c_conn = ctx.Pipe(duplex=True)
            self._proc_conn = p_conn
            self._proc = ctx.Process(
                target=_vision_worker_proc,
                args=(
                    src_kind,
                    src_cfg,
                    self.box_dims_xyz,
                    self.calib_rpy_deg,
                    self.use_rgb_prior,
                    self.ground_max_tilt_deg,
                    self.ground_max_height_err_m,
                    self.extract_obstacles,
                    self.min_worker_interval_s,
                    c_conn,
                ),
                name="gemini_vision_proc_%s" % src_kind,
                daemon=True,
            )
            self._proc.start()
            c_conn.close()
            # Wait for child process boot + USB open BEFORE 100 Hz TX watchdog starts (zero cold-start stall!)
            try:
                if self._proc_conn.poll(ready_timeout_s):
                    msg = self._proc_conn.recv()
                    if isinstance(msg, tuple) and len(msg) >= 2 and msg[0] == "ready" and (not bool(msg[1])):
                        err_s = str(msg[2]) if len(msg) >= 3 else "unknown error"
                        self.close()
                        raise RuntimeError("Isolated %s vision worker failed to start: %s" % (src_kind, err_s))
                elif src_kind == "orbbec":
                    self.close()
                    raise RuntimeError("Timed out (%.1fs) waiting for isolated Orbbec Gemini 335 worker process!" % ready_timeout_s)
            except RuntimeError:
                raise
            except Exception:
                pass
            return

        if self.reader is None and self.orbbec_cfg is not None:
            self.reader = OrbbecGemini335D2CReader(
                width=int(self.orbbec_cfg.width),
                height=int(self.orbbec_cfg.height),
                fps=int(self.orbbec_cfg.fps),
                serial_number=self.orbbec_cfg.serial_number,
                decode_color_bgr=bool(self.orbbec_cfg.decode_color_bgr),
            )
            self.reader.start()
        self._async_thread = threading.Thread(target=self._async_worker_loop, name="gemini_vision_worker", daemon=True)
        self._async_thread.start()

    def _drain_proc_results(self) -> None:
        if self._proc_conn is None:
            return
        try:
            while self._proc_conn.poll(0.0):
                msg = self._proc_conn.recv()
                tag = msg[0]
                if tag == "calib_res":
                    cal_res = msg[1]
                    vms = float(msg[2])
                    if cal_res[0]:
                        self.calib_rpy_deg = cal_res[3]
                        self.last_calib_num_inliers = int(cal_res[4])
                        if len(cal_res) >= 7:
                            self.last_calib_frames_used = int(cal_res[5])
                            self.last_calib_fallback = bool(cal_res[6])
                        self.estimator.T_torso_opt = compose_calibrated_gemini_extrinsic(self.calib_rpy_deg)
                    self._res_calib = cal_res
                    self._res_vision_ms = vms
                elif tag == "vis_res":
                    self._res_det = msg[1]
                    self._res_T_W_torso = msg[2]
                    self._res_ground = msg[3]
                    self._res_consumed_reacquire = bool(msg[4])
                    self._res_vision_ms = float(msg[5])
                    self._res_frame_ts_s = float(msg[6]) if len(msg) >= 7 else 0.0
                    self._res_seq += 1
        except Exception:
            pass

    def submit_async_state(
        self,
        kin: OnboardKinematicsState,
        *,
        mode: str,
        T_W_torso: Optional[np.ndarray] = None,
        reacquire_requested: bool = False,
        reacquire_blocked: bool = False,
        hint_pos_b: Optional[np.ndarray] = None,
        hint_quat_b: Optional[np.ndarray] = None,
        t_wall_s: Optional[float] = None,
    ) -> None:
        """Non-blocking (<0.03ms) deposit of latest kinematics + capture-time `T_W_torso` for background vision worker."""
        if self._proc_conn is not None:
            self._req_kin = kin
            now = time.perf_counter()
            mode_s = str(mode)
            # Push ~30 Hz (32 ms, matching 30 fps Gemini 335) pose/kin snapshots so worker interpolates `kin_lite(frame.timestamp_s)` (`P0-4`)
            if mode_s != self._proc_last_mode or (mode_s != "idle" and (now - self._proc_last_send_t) >= 0.032):
                self._proc_last_mode = mode_s
                self._proc_last_send_t = now
                ts_w = time.time() if t_wall_s is None else float(t_wall_s)
                try:
                    self._proc_conn.send(
                        (
                            "state",
                            mode_s,
                            kin.R_g_torso,
                            float(kin.z_floor_in_g_torso),
                            kin.arm_sphere_centers_torso,
                            None if T_W_torso is None else np.asarray(T_W_torso, dtype=np.float64),
                            bool(reacquire_requested),
                            bool(reacquire_blocked),
                            None if hint_pos_b is None else np.asarray(hint_pos_b, dtype=np.float64),
                            None if hint_quat_b is None else np.asarray(hint_quat_b, dtype=np.float64),
                            ts_w,
                        )
                    )
                except Exception:
                    pass
            return
        with self._async_lock:
            self._req_kin = kin
            self._req_T_W_torso = None if T_W_torso is None else np.asarray(T_W_torso, dtype=np.float64).copy()
            self._req_mode = str(mode)
            self._req_reacquire = bool(reacquire_requested)
            self._req_reacquire_blocked = bool(reacquire_blocked)
            self._req_hint_pos_b = None if hint_pos_b is None else np.asarray(hint_pos_b, dtype=np.float64).copy()
            self._req_hint_quat_b = None if hint_quat_b is None else np.asarray(hint_quat_b, dtype=np.float64).copy()
        self._async_evt.set()

    def pop_async_result(
        self,
    ) -> Tuple[Optional[BoxDetectionResult], bool, Optional[Tuple[bool, float, float]], bool, float, Optional[np.ndarray]]:
        """Non-blocking (<0.02ms) retrieval of latest completed background vision/ground result + capture-time `T_W_torso`."""
        if self._proc_conn is not None:
            self._drain_proc_results()
            if self._res_seq == self._consumed_res_seq:
                return None, False, None, False, 0.0, None
            self._consumed_res_seq = self._res_seq
            det = self._res_det
            t_cap = None if self._res_T_W_torso is None else self._res_T_W_torso.copy()
            gchk = self._res_ground
            creaq = self._res_consumed_reacquire
            vms = self._res_vision_ms
            self.last_res_frame_ts_s = float(self._res_frame_ts_s)
            self._res_consumed_reacquire = False
            self._res_ground = None
            return det, (det is not None), gchk, creaq, vms, t_cap
        with self._async_lock:
            if self._res_seq == self._consumed_res_seq:
                return None, False, None, False, 0.0, None
            self._consumed_res_seq = self._res_seq
            det = self._res_det
            t_cap = None if self._res_T_W_torso is None else self._res_T_W_torso.copy()
            gchk = self._res_ground
            creaq = self._res_consumed_reacquire
            vms = self._res_vision_ms
            self.last_res_frame_ts_s = float(self._res_frame_ts_s)
            self._res_consumed_reacquire = False
            self._res_ground = None
            return det, (det is not None), gchk, creaq, vms, t_cap

    def request_async_calibration(self) -> None:
        """Schedule press-`c` RANSAC calibration on background vision worker (0 ms impact on 50 Hz control loop!)."""
        if self._proc_conn is not None:
            kin = self._req_kin
            if kin is not None:
                try:
                    self._proc_conn.send(
                        ("calib", kin.R_g_torso, float(kin.z_floor_in_g_torso), kin.arm_sphere_centers_torso)
                    )
                except Exception:
                    pass
            return
        with self._async_lock:
            self._req_calibrate = True
        self._async_evt.set()

    def pop_async_calib_result(self) -> Optional[Tuple[bool, float, float, Tuple[float, float, float], int]]:
        """Non-blocking retrieval of completed background `c`-key calibration result (or `None`)."""
        if self._proc_conn is not None:
            self._drain_proc_results()
            res = self._res_calib
            self._res_calib = None
            return res
        with self._async_lock:
            res = self._res_calib
            self._res_calib = None
            return res

    def _async_worker_loop(self) -> None:
        last_work_t = 0.0
        while self._async_running:
            self._async_evt.wait(timeout=0.02)
            self._async_evt.clear()
            with self._async_lock:
                kin = self._req_kin
                t_cap = None if self._req_T_W_torso is None else self._req_T_W_torso.copy()
                mode = self._req_mode
                reaq = self._req_reacquire
                reaq_blk = self._req_reacquire_blocked
                h_pos = self._req_hint_pos_b
                h_quat = self._req_hint_quat_b
                do_calib = self._req_calibrate
                self._req_calibrate = False
            if kin is None or (mode == "idle" and not do_calib):
                continue
            if do_calib:
                tv0 = time.perf_counter()
                try:
                    cal_tuple = self.calibrate_ground(kin)
                    cal_res = (
                        cal_tuple[0],
                        cal_tuple[1],
                        cal_tuple[2],
                        cal_tuple[3],
                        int(self.last_calib_num_inliers),
                        int(self.last_calib_frames_used),
                        bool(self.last_calib_fallback),
                    )
                except Exception:
                    cal_res = (False, 999.0, 9.99, self.calib_rpy_deg, 0, 0, False)
                vms = (time.perf_counter() - tv0) * 1000.0
                with self._async_lock:
                    self._res_calib = cal_res
                    self._res_vision_ms = vms
                last_work_t = time.perf_counter()
                continue
            # Rate-limit & yield GIL cleanly so 50 Hz Tracker never starves on 4-core laptop/edge CPUs!
            if self.min_worker_interval_s > 0.0 and last_work_t > 0.0:
                since = time.perf_counter() - last_work_t
                if since < self.min_worker_interval_s:
                    time.sleep(min(0.015, self.min_worker_interval_s - since))
                    continue
            frame, is_new = self._pull_latest_frame()
            if frame is None or not is_new:
                continue
            tv0 = time.perf_counter()
            det_out: Optional[BoxDetectionResult] = None
            gchk_out: Optional[Tuple[bool, float, float]] = None
            creaq_out = False
            try:
                with self._calib_lock:
                    if mode == "ground":
                        gchk_out = self.check_ground(kin, frame=frame)
                    else:
                        det_out, _ = self.poll_detection(
                            kin,
                            reacquire_requested=reaq,
                            reacquire_blocked=reaq_blk,
                            frame=frame,
                            hint_pos_b=h_pos,
                            hint_quat_b=h_quat,
                        )
                        creaq_out = bool(self.consumed_reacquire)
            except Exception:
                continue
            vms = (time.perf_counter() - tv0) * 1000.0
            last_work_t = time.perf_counter()
            with self._async_lock:
                self._res_det = det_out
                self._res_T_W_torso = t_cap
                self._res_ground = gchk_out
                self._res_consumed_reacquire = creaq_out
                self._res_vision_ms = vms
                self._res_frame_ts_s = float(frame.timestamp_s)
                self._res_seq += 1
            # Explicit brief GIL release after heavy SciPy/NumPy frame so 50 Hz Tracker always gets immediate priority
            time.sleep(0.005)

    def close(self) -> None:
        self._async_running = False
        self._async_evt.set()
        if self._proc_conn is not None:
            try:
                self._proc_conn.send(("stop",))
            except Exception:
                pass
            try:
                self._proc_conn.close()
            except Exception:
                pass
            self._proc_conn = None
        if self._proc is not None:
            self._proc.join(timeout=1.5)
            if self._proc.is_alive():
                self._proc.terminate()
                self._proc.join(timeout=0.5)
            self._proc = None
        if self._async_thread is not None:
            self._async_thread.join(timeout=0.5)
            self._async_thread = None
        if self.reader is not None and hasattr(self.reader, "stop"):
            try:
                self.reader.stop()
            except Exception:
                pass


# -----------------------------------------------------------------------------
# 2. Low-Level State & Callback-Free Unitree G1 Bridge (`INV-02/03/04`)
# -----------------------------------------------------------------------------

@dataclass
class LowStateSnapshot:
    valid: bool
    timestamp_s: float
    age_ms: float
    q_sdk: np.ndarray              # (29,)
    qd_sdk: np.ndarray             # (29,)
    imu_quat_wxyz: np.ndarray      # (4,)
    imu_gyro_b: np.ndarray         # (3,)
    mode_machine: int = 5
    remote_keys: int = 0           # Bitmask from wireless_remote (`L2+B` E-stop)
    motor_temp_max_c: float = 25.0 # Max motor winding/MOS temperature across 29 DoFs (deg C)
    motor_temp_hot_idx: int = -1   # SDK joint index of hottest motor


def _extract_motor_temp_c(temp_val: Any) -> float:
    """Safely parse Unitree HG `MotorState_.temperature` (scalar or `[winding, mos]` sequence) into Celsius."""
    if temp_val is None:
        return 0.0
    if isinstance(temp_val, (list, tuple, np.ndarray)):
        vals = [float(x) for x in temp_val if math.isfinite(float(x))]
        return max(vals) if vals else 0.0
    v = float(temp_val)
    return v if math.isfinite(v) else 0.0


# Unitree wireless remote key bits (`L2 = 1<<5`, `B = 1<<9` in standard G1 KeyMap)
REMOTE_BIT_L2 = 1 << 5
REMOTE_BIT_B = 1 << 9

# Loopback UDP binary wire formats for dual-process Sim2Sim when CycloneDDS is unavailable (`--lowlevel_transport udp`)
UDP_LOWSTATE_FMT = "<4sI29d29d4d3dII"
UDP_LOWSTATE_SIZE = struct.calcsize(UDP_LOWSTATE_FMT)
UDP_LOWCMD_FMT = "<4sI29d29d29d"
UDP_LOWCMD_SIZE = struct.calcsize(UDP_LOWCMD_FMT)


def configure_cyclonedds_loopback_if_needed(dds_interface: str) -> bool:
    """Configure CycloneDDS unicast loopback XML when `dds_interface == 'lo'` (e.g. WSL2 / Linux Sim2Sim).

    Returns True when `ChannelFactoryInitialize(domain_id)` should be invoked WITHOUT `networkInterface` so
    `unitree_sdk2py` honors `CYCLONEDDS_URI` instead of overriding it with `multicast="default"`.
    """
    if os.environ.get("CYCLONEDDS_URI"):
        return True
    if str(dds_interface).strip() == "lo":
        os.environ["CYCLONEDDS_URI"] = (
            "<CycloneDDS><Domain><General>"
            "<Interfaces><NetworkInterface name=\"lo\" priority=\"default\" multicast=\"false\"/></Interfaces>"
            "<AllowMulticast>false</AllowMulticast>"
            "<MaxMessageSize>1200B</MaxMessageSize>"
            "<FragmentSize>1024B</FragmentSize>"
            "</General><Discovery>"
            "<ParticipantIndex>auto</ParticipantIndex>"
            "<MaxAutoParticipantIndex>16</MaxAutoParticipantIndex>"
            "<Peers><Peer Address=\"127.0.0.1\"/></Peers>"
            "</Discovery></Domain></CycloneDDS>"
        )
        return True
    return False


def resolve_sdk_channel_reader(
    channel: Any,
    qos: Any,
    *,
    domain_id: Optional[int] = None,
    topic_name: Optional[str] = None,
    msg_type: Any = None,
) -> Tuple[Any, Any]:
    """Attach a strictly non-blocking callback-free `KeepLast(1)` `DataReader` (`.take(...)`).

    Handles all known `unitree_sdk2py` layouts without ever falling back to blocking `Channel.Read(0)`
    (which `cyclonedds 0.10.2` turns into `duration(weeks=99999)` -> infinite deadlock!):
      1. Direct `SetReader(...)` return value (if it exposes `.take`).
      2. `channel._reader` (older/custom SDK wrappers).
      3. `channel._Channel__reader._Reader__reader` (exact `unitree_sdk2py 1.0.1` name-mangled path).
      4. Generic 2-hop attribute scan over `channel.__dict__` for any reader exposing `.take`.
      5. Public `cyclonedds.sub.DataReader(DomainParticipant, Topic, qos)` fallback if SDK internals change.
    """
    ret = channel.SetReader(qos, None, 0)
    if ret is not None and hasattr(ret, "take"):
        return channel, ret

    # Explicit known paths including `unitree_sdk2py 1.0.1` (`_Channel__reader._Reader__reader`)
    cands: List[Any] = [getattr(channel, "_reader", None)]
    ch_priv = getattr(channel, "_Channel__reader", None)
    if ch_priv is not None:
        cands.append(ch_priv)
        cands.append(getattr(ch_priv, "_Reader__reader", None))
        cands.append(getattr(ch_priv, "_reader", None))
    for v in getattr(channel, "__dict__", {}).values():
        if v is not None:
            cands.append(v)
            for v2 in getattr(v, "__dict__", {}).values():
                if v2 is not None:
                    cands.append(v2)
    for cand in cands:
        if cand is not None and hasattr(cand, "take"):
            return channel, cand

    # Public CycloneDDS fallback (zero private SDK attribute dependency!)
    if domain_id is not None and topic_name is not None and msg_type is not None:
        from cyclonedds.domain import DomainParticipant
        from cyclonedds.sub import DataReader
        from cyclonedds.topic import Topic

        dp = DomainParticipant(int(domain_id))
        tp = Topic(dp, str(topic_name), msg_type)
        rdr = DataReader(dp, tp, qos)
        setattr(rdr, "_sugar_keepalive", (dp, tp))
        return channel, rdr

    return channel, None


def drain_sdk_channel_all(channel: Any, reader: Any, max_samples: int = 16) -> List[Any]:
    """Strictly non-blocking drain returning ALL newly arrived valid DDS samples in FIFO order."""
    _ = channel
    if reader is not None and hasattr(reader, "take"):
        try:
            samples = reader.take(int(max_samples))
        except Exception:
            return []
        if samples:
            return [item for item in samples if item is not None and type(item).__name__ != "InvalidSample"]
    return []


def drain_sdk_channel_latest(channel: Any, reader: Any) -> Any:
    """Strictly non-blocking drain returning the newest valid DDS message sample (or `None`).

    NEVER calls `channel.Read(0)` because `cyclonedds 0.10.2` treats `timeout=0` as `duration(weeks=99999)`!
    """
    valid = drain_sdk_channel_all(channel, reader, max_samples=8)
    return valid[-1] if valid else None


def is_remote_estop(remote_keys: int) -> bool:
    return bool((int(remote_keys) & REMOTE_BIT_L2) and (int(remote_keys) & REMOTE_BIT_B))


class UnitreeG1LowLevelBridge:
    """Callback-free `KeepLast(1)` 50 Hz `Read()` + 100 Hz CRC32 TX thread with 120 ms watchdog (`INV-02/03/04`).

    Supports:
      - `transport="dds"` (default for real G1 PC2 and Linux/WSL2 `unitree_sdk2py` Sim2Sim): real CycloneDDS
        `rt/lowstate` (`KeepLast(1)`, callback-free) & `rt/lowcmd` (CRC32).
      - `transport="udp"` (cross-platform dual-process Sim2Sim fallback when CycloneDDS is not installed).
    """

    def __init__(
        self,
        *,
        dds_domain_id: int = 0,
        dds_interface: str = "eth0",
        lowcmd_tx_hz: float = 100.0,
        lowcmd_watchdog_timeout_ms: float = 120.0,
        damping_kd_sdk: Optional[np.ndarray] = None,
        expected_mode_machine: int = 5,
        expected_mode_pr: int = 0,
        transport: str = "dds",
        udp_host: str = "127.0.0.1",
        udp_lowstate_port: int = 28520,
        udp_lowcmd_port: int = 28521,
    ) -> None:
        self.dds_domain_id = int(dds_domain_id)
        self.dds_interface = str(dds_interface)
        self.lowcmd_tx_hz = float(lowcmd_tx_hz)
        self.watchdog_timeout_s = float(lowcmd_watchdog_timeout_ms) * 1e-3
        self.damping_kd_sdk = compute_damping_kd_sdk() if damping_kd_sdk is None else np.asarray(damping_kd_sdk, dtype=np.float64).copy()
        self.expected_mode_machine = int(expected_mode_machine)
        self.expected_mode_pr = int(expected_mode_pr)
        self.transport = str(transport).lower()
        self.udp_host = str(udp_host)
        self.udp_lowstate_port = int(udp_lowstate_port)
        self.udp_lowcmd_port = int(udp_lowcmd_port)

        self._lock = threading.Lock()
        self._tx_io_lock = threading.Lock()
        self._tx_wake_evt = threading.Event()
        self._zero_kp_sdk = np.zeros(29, dtype=np.float64)
        self._cmd_q = np.zeros(29, dtype=np.float64)
        self._cmd_kp = np.zeros(29, dtype=np.float64)
        self._cmd_kd = self.damping_kd_sdk.copy()
        self._cmd_update_t: float = 0.0
        self._tx_running: bool = False
        self._tx_thread: Optional[threading.Thread] = None
        self._watchdog_latched: bool = False
        self.write_failures: int = 0
        self.watchdog_trips: int = 0
        self._udp_tx_seq: int = 0
        self._cmd_version: int = 0
        self._dds_ser_sig: Optional[Tuple[Tuple[Any, ...], Dict[str, Any]]] = None
        self._dds_cmd_buf: Any = None
        self._dds_damp_buf: Any = None
        self._dds_cached_ver: int = -1
        self._dds_cached_bytes: Optional[Any] = None

        self._lowstate_channel: Any = None
        self._lowstate_reader: Any = None
        self._lowcmd_pub: Any = None
        self._crc: Any = None
        self._udp_rx_sock: Optional[socket.socket] = None
        self._udp_tx_sock: Optional[socket.socket] = None
        self._last_state_t: float = 0.0
        self._last_snapshot = LowStateSnapshot(
            valid=False,
            timestamp_s=0.0,
            age_ms=9999.0,
            q_sdk=np.zeros(29, dtype=np.float64),
            qd_sdk=np.zeros(29, dtype=np.float64),
            imu_quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
            imu_gyro_b=np.zeros(3, dtype=np.float64),
        )

    def connect_lowstate(self) -> None:
        """Initialize callback-free `DataReader(KeepLast(1))` (`INV-02`) or UDP loopback sockets."""
        if self.transport == "udp":
            rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            rx.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            rx.bind((self.udp_host, self.udp_lowstate_port))
            rx.setblocking(False)
            self._udp_rx_sock = rx
            self._udp_tx_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            return

        from cyclonedds.qos import Policy, Qos
        from unitree_sdk2py.core.channel import ChannelFactory, ChannelFactoryInitialize, ChannelPublisher
        from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
        from unitree_sdk2py.utils.crc import CRC

        if configure_cyclonedds_loopback_if_needed(self.dds_interface):
            ChannelFactoryInitialize(self.dds_domain_id)
        else:
            ChannelFactoryInitialize(self.dds_domain_id, self.dds_interface)
        factory = ChannelFactory()
        ch = factory.CreateChannel("rt/lowstate", LowState_)
        qos = Qos(Policy.History.KeepLast(1))
        self._lowstate_channel, self._lowstate_reader = resolve_sdk_channel_reader(
            ch, qos, domain_id=self.dds_domain_id, topic_name="rt/lowstate", msg_type=LowState_
        )
        if self._lowstate_reader is None:
            raise RuntimeError("Failed to resolve non-blocking KeepLast(1) CycloneDDS DataReader for rt/lowstate!")
        self._lowcmd_pub = ChannelPublisher("rt/lowcmd", LowCmd_)
        self._lowcmd_pub.Init()
        self._lowcmd_default_fn = unitree_hg_msg_dds__LowCmd_
        self._crc = CRC()

    def ensure_debug_mode(
        self,
        *,
        auto_release: bool = True,
        timeout_s: float = 5.0,
        client: Any = None,
    ) -> Tuple[bool, str]:
        """Verify G1 is in low-level Debug Mode (release built-in `ai`/motion controller to prevent control-fighting).

        NEVER calls `SelectMode("ai")` (`INV-04`). Automatically skipped on UDP or loopback Sim2Sim (`lo`)
        unless an explicit mock `client` is injected for testing.
        """
        if client is None:
            if self.transport != "dds":
                return True, "udp_transport_skip"
            if str(self.dds_interface).strip() == "lo":
                return True, "sim2sim_loopback_skip"
            from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient

            client = MotionSwitcherClient()
            client.SetTimeout(float(timeout_s))
            client.Init()

        def _parse_check(ret: Any) -> Tuple[int, str]:
            if isinstance(ret, tuple) and len(ret) >= 2:
                st, res = int(ret[0]), ret[1]
            else:
                st, res = -1, None
            name = ""
            if isinstance(res, dict):
                name = str(res.get("name", "") or "").strip()
            elif res is not None:
                name = str(getattr(res, "name", "") or "").strip()
            return st, name

        try:
            st0, mode0 = _parse_check(client.CheckMode())
        except Exception as exc:
            return False, "check_mode_error(%s)" % exc
        if st0 == 0 and mode0 == "":
            return True, "already_debug_mode"
        if not auto_release:
            return False, "active_mode=%s(status=%d,auto_release=False)" % (mode0 or "unknown", st0)

        deadline = time.monotonic() + max(0.2, float(timeout_s))
        last_st, last_mode = st0, mode0
        while time.monotonic() < deadline:
            try:
                client.ReleaseMode()
            except Exception as exc:
                return False, "release_mode_error(%s)" % exc
            time.sleep(0.2)
            try:
                last_st, last_mode = _parse_check(client.CheckMode())
            except Exception as exc:
                return False, "check_mode_poll_error(%s)" % exc
            if last_st == 0 and last_mode == "":
                return True, "released_from_%s_to_debug_mode" % (mode0 or "active")
        return False, "release_mode_timeout(status=%d,mode=%s)" % (last_st, last_mode or "unknown")

    def read_lowstate(self) -> LowStateSnapshot:
        """Non-blocking on-demand 50 Hz drain of `KeepLast(1)` `rt/lowstate` reader (`INV-02`) or UDP socket."""
        now = time.perf_counter()
        if self.transport == "udp" and self._udp_rx_sock is not None:
            latest_raw: Optional[bytes] = None
            while True:
                try:
                    data, _ = self._udp_rx_sock.recvfrom(2048)
                    if len(data) >= UDP_LOWSTATE_SIZE and data[:4] == b"GLST":
                        latest_raw = data
                except BlockingIOError:
                    break
                except OSError:
                    break
            if latest_raw is not None:
                vals = struct.unpack(UDP_LOWSTATE_FMT, latest_raw[:UDP_LOWSTATE_SIZE])
                q = np.array(vals[2:31], dtype=np.float64)
                qd = np.array(vals[31:60], dtype=np.float64)
                iq = np.array(vals[60:64], dtype=np.float64)
                ig = np.array(vals[64:67], dtype=np.float64)
                mode_m = int(vals[67])
                rem_k = int(vals[68])
                self._last_state_t = now
                self._last_snapshot = LowStateSnapshot(
                    valid=True,
                    timestamp_s=now,
                    age_ms=0.0,
                    q_sdk=q,
                    qd_sdk=qd,
                    imu_quat_wxyz=iq,
                    imu_gyro_b=ig,
                    mode_machine=mode_m,
                    remote_keys=rem_k,
                )
        elif self._lowstate_reader is not None or self._lowstate_channel is not None:
            msg = drain_sdk_channel_latest(self._lowstate_channel, self._lowstate_reader)
            if msg is not None:
                q = np.array([float(msg.motor_state[i].q) for i in range(29)], dtype=np.float64)
                qd = np.array([float(msg.motor_state[i].dq) for i in range(29)], dtype=np.float64)
                iq = np.array([float(msg.imu_state.quaternion[k]) for k in range(4)], dtype=np.float64)
                ig = np.array([float(msg.imu_state.gyroscope[k]) for k in range(3)], dtype=np.float64)
                rem_bytes = bytes(msg.wireless_remote[:4])
                rem_keys = struct.unpack("<H", rem_bytes[2:4])[0] if len(rem_bytes) >= 4 else 0
                t_max = 0.0
                t_idx = -1
                for i in range(29):
                    ti = _extract_motor_temp_c(getattr(msg.motor_state[i], "temperature", 0.0))
                    if ti > t_max:
                        t_max = ti
                        t_idx = i
                self._last_state_t = now
                self._last_snapshot = LowStateSnapshot(
                    valid=True,
                    timestamp_s=now,
                    age_ms=0.0,
                    q_sdk=q,
                    qd_sdk=qd,
                    imu_quat_wxyz=iq,
                    imu_gyro_b=ig,
                    mode_machine=int(msg.mode_machine),
                    remote_keys=int(rem_keys),
                    motor_temp_max_c=float(t_max),
                    motor_temp_hot_idx=int(t_idx),
                )
        age_ms = (now - self._last_state_t) * 1000.0 if self._last_snapshot.valid else 9999.0
        return LowStateSnapshot(
            valid=self._last_snapshot.valid,
            timestamp_s=self._last_snapshot.timestamp_s,
            age_ms=age_ms,
            q_sdk=self._last_snapshot.q_sdk.copy(),
            qd_sdk=self._last_snapshot.qd_sdk.copy(),
            imu_quat_wxyz=self._last_snapshot.imu_quat_wxyz.copy(),
            imu_gyro_b=self._last_snapshot.imu_gyro_b.copy(),
            mode_machine=self._last_snapshot.mode_machine,
            remote_keys=self._last_snapshot.remote_keys,
            motor_temp_max_c=float(self._last_snapshot.motor_temp_max_c),
            motor_temp_hot_idx=int(self._last_snapshot.motor_temp_hot_idx),
        )

    @property
    def watchdog_latched(self) -> bool:
        with self._lock:
            return bool(self._watchdog_latched)

    def clear_watchdog_latch(self) -> None:
        with self._lock:
            self._watchdog_latched = False
            self._cmd_update_t = time.perf_counter()

    def set_command(self, q_sdk: np.ndarray, kp_sdk: np.ndarray, kd_sdk: np.ndarray) -> None:
        with self._lock:
            if self._watchdog_latched:
                # Once watchdog / process-stall damping has latched, refuse non-zero `kp` until explicitly cleared!
                self._cmd_q = self._last_snapshot.q_sdk.copy()
                self._cmd_kp = np.zeros(29, dtype=np.float64)
                self._cmd_kd = self.damping_kd_sdk.copy()
                self._cmd_update_t = time.perf_counter()
                return
            self._cmd_q = np.asarray(q_sdk, dtype=np.float64).copy()
            self._cmd_kp = np.asarray(kp_sdk, dtype=np.float64).copy()
            self._cmd_kd = np.asarray(kd_sdk, dtype=np.float64).copy()
            self._cmd_version += 1
            self._cmd_update_t = time.perf_counter()
        self._tx_wake_evt.set()

    def set_pure_damping(self, q_meas_sdk: Optional[np.ndarray] = None) -> None:
        q = self._last_snapshot.q_sdk if q_meas_sdk is None else np.asarray(q_meas_sdk, dtype=np.float64)
        with self._lock:
            self._cmd_q = q.copy()
            self._cmd_kp = np.zeros(29, dtype=np.float64)
            self._cmd_kd = self.damping_kd_sdk.copy()
            self._cmd_version += 1
            self._cmd_update_t = time.perf_counter()
        self._tx_wake_evt.set()

    def latch_damping_fault(self, q_meas_sdk: Optional[np.ndarray] = None) -> None:
        """Immediately latch pure `kp=0, kd=8.0` damping and flush 1 packet now (blocks post-SIGCONT `kp>0`!)."""
        q = self._last_snapshot.q_sdk if q_meas_sdk is None else np.asarray(q_meas_sdk, dtype=np.float64)
        with self._lock:
            self._watchdog_latched = True
            self._cmd_q = q.copy()
            self._cmd_kp = np.zeros(29, dtype=np.float64)
            self._cmd_kd = self.damping_kd_sdk.copy()
            self._cmd_version += 1
            ver_out = int(self._cmd_version)
            self._cmd_update_t = time.perf_counter()
            q_out = self._cmd_q.copy()
            kp_out = self._cmd_kp.copy()
            kd_out = self._cmd_kd.copy()
        self._publish_once(q_out, kp_out, kd_out, is_damping=True, cmd_version=ver_out)
        self._tx_wake_evt.set()

    def _fill_dds_lowcmd(self, cmd: Any, q: np.ndarray, kp: np.ndarray, kd: np.ndarray) -> Any:
        cmd.mode_pr = self.expected_mode_pr
        cmd.mode_machine = self.expected_mode_machine
        mc = cmd.motor_cmd
        for i in range(29):
            m = mc[i]
            m.mode = 1
            m.q = float(q[i])
            m.dq = 0.0
            m.tau = 0.0
            m.kp = float(kp[i])
            m.kd = float(kd[i])
        cmd.crc = self._crc.Crc(cmd)
        return cmd

    def _build_dds_lowcmd(self, q: np.ndarray, kp: np.ndarray, kd: np.ndarray, *, use_damp_buf: bool = False) -> Any:
        if use_damp_buf:
            if self._dds_damp_buf is None:
                self._dds_damp_buf = self._lowcmd_default_fn()
            cmd = self._dds_damp_buf
        else:
            if self._dds_cmd_buf is None:
                self._dds_cmd_buf = self._lowcmd_default_fn()
            cmd = self._dds_cmd_buf
        return self._fill_dds_lowcmd(cmd, q, kp, kd)

    def _is_stale_or_latched_now(self) -> Tuple[bool, np.ndarray]:
        """Re-check command freshness & latch state immediately before wire Write (blocks mid-CRC SIGSTOP leaks!)."""
        now = time.perf_counter()
        with self._lock:
            age = now - self._cmd_update_t
            if self._watchdog_latched or age > self.watchdog_timeout_s:
                if age > self.watchdog_timeout_s:
                    self.watchdog_trips += 1
                self._watchdog_latched = True
                return True, self._last_snapshot.q_sdk.copy()
            return False, self._cmd_q

    def _publish_once(
        self,
        q: np.ndarray,
        kp: np.ndarray,
        kd: np.ndarray,
        *,
        is_damping: bool = False,
        cmd_version: int = -1,
    ) -> None:
        with self._tx_io_lock:
            if self.transport == "udp":
                if self._udp_tx_sock is None:
                    return
                try:
                    self._udp_tx_seq += 1
                    pkt = struct.pack(
                        UDP_LOWCMD_FMT,
                        b"GCMD",
                        self._udp_tx_seq,
                        *(float(v) for v in q),
                        *(float(v) for v in kp),
                        *(float(v) for v in kd),
                    )
                    if not is_damping:
                        stale, q_damp = self._is_stale_or_latched_now()
                        if stale:
                            pkt = struct.pack(
                                UDP_LOWCMD_FMT,
                                b"GCMD",
                                self._udp_tx_seq,
                                *(float(v) for v in q_damp),
                                *(0.0 for _ in range(29)),
                                *(float(v) for v in self.damping_kd_sdk),
                            )
                    self._udp_tx_sock.sendto(pkt, (self.udp_host, self.udp_lowcmd_port))
                except Exception:
                    self.write_failures += 1
                return

            if self._lowcmd_pub is None:
                return
            cmd: Any = None
            patched_serialize = False
            try:
                cached_sig = self._dds_ser_sig
                can_reuse_bytes = (
                    (not is_damping)
                    and cmd_version >= 0
                    and cmd_version == self._dds_cached_ver
                    and self._dds_cached_bytes is not None
                    and cached_sig is not None
                    and self._dds_cmd_buf is not None
                )
                if can_reuse_bytes:
                    # 2nd 100 Hz tick of unchanged 50 Hz command: skip 29-joint fill + CRC + CDR serialize (-50% TX GIL!)
                    cmd = self._dds_cmd_buf
                    pre_ser_bytes: Optional[Any] = self._dds_cached_bytes
                else:
                    cmd = self._build_dds_lowcmd(q, kp, kd, use_damp_buf=is_damping)
                    pre_ser_bytes = None
                    if not is_damping:
                        cls_ser_pre = getattr(type(cmd), "serialize", None)
                        if callable(cls_ser_pre) and cached_sig is not None:
                            try:
                                pre_ser_bytes = cls_ser_pre(cmd, *cached_sig[0], **cached_sig[1])
                            except Exception:
                                pre_ser_bytes = None
                                self._dds_ser_sig = None
                        if pre_ser_bytes is not None and cmd_version >= 0:
                            self._dds_cached_ver = int(cmd_version)
                            self._dds_cached_bytes = pre_ser_bytes

                if not is_damping:
                    # Gate 1: freshness & latch check AFTER fill + CRC + pre-serialization!
                    stale, q_damp = self._is_stale_or_latched_now()
                    if stale:
                        self._dds_cached_ver = -1
                        self._dds_cached_bytes = None
                        cmd = self._build_dds_lowcmd(q_damp, self._zero_kp_sdk, self.damping_kd_sdk, use_damp_buf=True)
                    else:
                        cls_ser = getattr(type(cmd), "serialize", None)
                        if callable(cls_ser):
                            # Gate 2: ZERO-CYCLE guard right inside `cyclonedds/pub.py:183` immediately before
                            # C `ddspy_write` (uses unbound `cls_ser` + `finally: delattr` -> ZERO reference cycles!).
                            bridge_ref = self
                            cmd_target = cmd

                            def _guarded_serialize(*s_args: Any, **s_kwargs: Any) -> Any:
                                if (
                                    pre_ser_bytes is not None
                                    and cached_sig is not None
                                    and s_args == cached_sig[0]
                                    and s_kwargs == cached_sig[1]
                                ):
                                    raw_out = pre_ser_bytes
                                else:
                                    bridge_ref._dds_ser_sig = (s_args, dict(s_kwargs))
                                    raw_out = cls_ser(cmd_target, *s_args, **s_kwargs)
                                    if cmd_version >= 0:
                                        bridge_ref._dds_cached_ver = int(cmd_version)
                                        bridge_ref._dds_cached_bytes = raw_out
                                stale_post, q_damp_post = bridge_ref._is_stale_or_latched_now()
                                if stale_post:
                                    bridge_ref._dds_cached_ver = -1
                                    bridge_ref._dds_cached_bytes = None
                                    damp_cmd = bridge_ref._build_dds_lowcmd(
                                        q_damp_post,
                                        bridge_ref._zero_kp_sdk,
                                        bridge_ref.damping_kd_sdk,
                                        use_damp_buf=True,
                                    )
                                    return cls_ser(damp_cmd, *s_args, **s_kwargs)
                                return raw_out

                            try:
                                setattr(cmd, "serialize", _guarded_serialize)
                                patched_serialize = True
                            except Exception:
                                patched_serialize = False
                self._lowcmd_pub.Write(cmd)
            except Exception:
                self.write_failures += 1
            finally:
                if patched_serialize and cmd is not None:
                    try:
                        delattr(cmd, "serialize")
                    except Exception:
                        pass

    def close(self) -> None:
        self.stop_tx()
        for s_attr in ("_udp_rx_sock", "_udp_tx_sock"):
            sock = getattr(self, s_attr, None)
            if sock is not None:
                try:
                    sock.close()
                except Exception:
                    pass
                setattr(self, s_attr, None)

    def start_tx(self) -> None:
        if self._tx_running:
            return
        self._tx_running = True
        self._cmd_update_t = time.perf_counter()
        self._tx_thread = threading.Thread(target=self._tx_loop, name="lowcmd_tx_100hz", daemon=True)
        self._tx_thread.start()

    def _tx_loop(self) -> None:
        dt = 1.0 / max(10.0, self.lowcmd_tx_hz)
        while self._tx_running:
            self._tx_wake_evt.clear()
            now = time.perf_counter()
            is_damp_pkt = False
            with self._lock:
                age = now - self._cmd_update_t
                if self._watchdog_latched or age > self.watchdog_timeout_s:
                    # Watchdog fallback + permanent latch until explicit re-arm (`INV-03/04`, prevents post-SIGCONT kp>0!)
                    if age > self.watchdog_timeout_s:
                        self.watchdog_trips += 1
                    self._watchdog_latched = True
                    is_damp_pkt = True
                    cmd_ver = -1
                    q_out = self._last_snapshot.q_sdk.copy()
                    kp_out = self._zero_kp_sdk
                    kd_out = self.damping_kd_sdk.copy()
                else:
                    q_out = self._cmd_q.copy()
                    kp_out = self._cmd_kp.copy()
                    kd_out = self._cmd_kd.copy()
                    cmd_ver = int(self._cmd_version)
                    is_damp_pkt = float(np.max(kp_out)) <= 0.0
            self._publish_once(q_out, kp_out, kd_out, is_damping=is_damp_pkt, cmd_version=cmd_ver)
            rem = dt - (time.perf_counter() - now)
            if rem > 0.0:
                # Wake immediately (< 0.1 ms) when 50 Hz control posts a new `set_command()` instead of waiting 0..10 ms!
                # Keeps full 100 Hz keepalive & 120 ms watchdog heartbeat when no new command arrives.
                self._tx_wake_evt.wait(timeout=rem)

    def stop_tx(self) -> None:
        self._tx_running = False
        self._tx_wake_evt.set()
        if self._tx_thread is not None:
            self._tx_thread.join(timeout=0.5)
            self._tx_thread = None

    def hold_damping_until_enter(
        self,
        reason: str,
        *,
        wait_fn: Optional[Callable[[], None]] = None,
    ) -> None:
        """Remain in debug mode broadcasting 100 Hz `kp=0, kd=8.0` until hoisted & operator presses Enter (`INV-04`)."""
        self.set_pure_damping()
        print(
            "[DAMPING_HOLD] Reason=%s | Debug mode 100Hz kp=0, kd=8.0 active (NEVER returning to SelectMode('ai'))."
            % reason,
            flush=True,
        )
        print("[DAMPING_HOLD] Secure robot on gantry hoist, then press <Enter> to exit and save run.npz...", flush=True)
        stop_evt = threading.Event()

        def _keep_fresh() -> None:
            while not stop_evt.is_set():
                self.set_pure_damping()
                time.sleep(0.04)

        refresher = threading.Thread(target=_keep_fresh, daemon=True)
        refresher.start()
        try:
            if wait_fn is not None:
                wait_fn()
            else:
                if sys.platform != "win32" and sys.stdin.isatty():
                    try:
                        import termios

                        termios.tcflush(sys.stdin.fileno(), termios.TCIFLUSH)
                    except Exception:
                        pass
                input()
        finally:
            stop_evt.set()
            refresher.join(timeout=0.3)
            self.stop_tx()


# -----------------------------------------------------------------------------
# 3. Non-Blocking FAST-LIO2 UDP Receiver (`127.0.0.1:28510`)
# -----------------------------------------------------------------------------

_RX_PI_DIAG = np.diag([1.0, -1.0, -1.0]).astype(np.float64)


def conjugate_rx_pi_se3(T_raw: np.ndarray) -> np.ndarray:
    """Apply exact `R_x(pi) = diag(1, -1, -1)` conjugation for upside-down Livox Mid-360S (`P1-3`).

    Maps inverted LiDAR world/body pose `(px, py, pz, qw, qx, qy, qz)` -> upright `(px, -py, -pz, qw, qx, -qy, -qz)`,
    verified on real Unitree G1 EDU `R1.2` (`+X` forward, `+Y` left, `+yaw` CCW).
    """
    T = np.asarray(T_raw, dtype=np.float64)
    p_up = _RX_PI_DIAG @ T[:3, 3]
    R_up = _RX_PI_DIAG @ T[:3, :3] @ _RX_PI_DIAG
    return make_se3(R_up, p_up)


class FastLioUdpReceiver:
    """Non-blocking UDP receiver for 10 Hz `FAST-LIO2` pose (native 68B `GLIO` `<4sd7d>`, 56B `<7d>`, or JSON).

    For real Unitree G1 EDU 68B `GLIO` packets (inverted head-mounted Mid-360S), applies BOTH:
      1. `R_x(pi)` conjugation (`P1-3`: `p=(px,-py,-pz), q=(qw,qx,-qy,-qz)`), and
      2. Exact head-to-torso lever-arm subtraction (`P0-4`: `p_W_torso = p_W_mid - R_W_torso @ URDF_MID360_POS_TORSO`,
         `URDF_MID360_POS_TORSO = [0.00028, 0.00003, 0.41618] m`, verified `< 6 mm` on real `R4 #2` 53-deg squat!)
         plus floor-anchored `z_W = 0` alignment via 50 Hz `torso_z_fk_m` so world box/target Z stay invariant!
    """

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 28510,
        inverted_roll_pi: bool = True,
        apply_inverted_on_56b: bool = False,
        lever_arm_in_torso: Optional[Sequence[float]] = None,
        apply_lever_arm_on_56b: bool = False,
    ) -> None:
        self.host = str(host)
        self.port = int(port)
        self.inverted_roll_pi = bool(inverted_roll_pi)
        self.apply_inverted_on_56b = bool(apply_inverted_on_56b)
        self.apply_lever_arm_on_56b = bool(apply_lever_arm_on_56b)
        self.lever_arm_in_torso = (
            URDF_MID360_POS_TORSO.copy()
            if lever_arm_in_torso is None
            else np.asarray(lever_arm_in_torso, dtype=np.float64).reshape(3).copy()
        )
        self.mapper = Mid360WorldMapper(inverted_roll_pi=inverted_roll_pi)
        self._sock: Optional[socket.socket] = None
        self._last_T_wlio_mid: np.ndarray = np.eye(4, dtype=np.float64)
        self._last_T_lio_torso: np.ndarray = np.eye(4, dtype=np.float64)
        self._last_rx_t: float = 0.0
        self._prev_rx_t: float = 0.0
        self._last_p_w: Optional[np.ndarray] = None
        self._vel_xy_w: np.ndarray = np.zeros(2, dtype=np.float64)
        self._yaw_w_minus_imu: float = 0.0
        self._has_yaw_offset: bool = False
        self._z_lio_minus_fk: float = 0.0
        self._has_z_offset: bool = False
        self.rx_count: int = 0
        self.last_packet_format: str = ""
        self.last_packet_timestamp_s: float = 0.0

    def bind(self) -> None:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind((self.host, self.port))
        s.setblocking(False)
        self._sock = s

    def drain(
        self,
        imu_quat_wxyz: Optional[np.ndarray] = None,
        R_pelvis_torso: Optional[np.ndarray] = None,
        torso_z_fk_m: Optional[float] = None,
    ) -> Tuple[np.ndarray, float]:
        """Drain queued 10 Hz LIO UDP packets, subtract Mid-360S lever arm (`P0-4`), and fuse 50 Hz torso pose."""
        now = time.perf_counter()
        R_torso_imu: Optional[np.ndarray] = None
        if imu_quat_wxyz is not None:
            R_pel = quat_to_rotmat_np(imu_quat_wxyz)
            R_torso_imu = (R_pel @ np.asarray(R_pelvis_torso, dtype=np.float64)) if R_pelvis_torso is not None else R_pel

        got_new = False
        if self._sock is not None:
            while True:
                try:
                    data, _ = self._sock.recvfrom(512)
                except BlockingIOError:
                    break
                except OSError:
                    break
                parsed_meta = self._parse_packet_with_meta(data)
                if parsed_meta is not None:
                    T_pkt, pkt_fmt, pkt_ts = parsed_meta
                    if self.inverted_roll_pi and (
                        pkt_fmt == "glio68" or (self.apply_inverted_on_56b and pkt_fmt in ("raw56", "json"))
                    ):
                        T_pkt = conjugate_rx_pi_se3(T_pkt)
                    self._last_T_wlio_mid = T_pkt
                    self.last_packet_format = pkt_fmt
                    self.last_packet_timestamp_s = float(pkt_ts)
                    self._prev_rx_t = self._last_rx_t
                    self._last_rx_t = now
                    self.rx_count += 1
                    got_new = True
        age_s = (now - self._last_rx_t) if self.rx_count > 0 else 9.999
        age_ms = age_s * 1000.0

        use_lever = (
            (not self.mapper.is_calibrated)
            and float(np.linalg.norm(self.lever_arm_in_torso)) > 1e-6
            and (
                self.last_packet_format == "glio68"
                or (self.apply_lever_arm_on_56b and self.last_packet_format in ("raw56", "json"))
            )
        )
        if got_new:
            T_base = (
                self.mapper.map_lio_pose_to_torso_world(self._last_T_wlio_mid)
                if self.mapper.is_calibrated
                else self._last_T_wlio_mid.copy()
            )
            if R_torso_imu is not None:
                # Pitch/roll-invariant yaw offset `Rz(dyaw) @ R_imu ~= T_base[:3,:3]` (exact even at 60-deg squat!)
                R_err = T_base[:3, :3] @ R_torso_imu.T
                if abs(float(R_err[2, 2])) > 0.5:
                    self._yaw_w_minus_imu = math.atan2(float(R_err[1, 0]), float(R_err[0, 0]))
                else:
                    yaw_lio = math.atan2(float(T_base[1, 0]), float(T_base[0, 0]))
                    yaw_imu = math.atan2(float(R_torso_imu[1, 0]), float(R_torso_imu[0, 0]))
                    self._yaw_w_minus_imu = ((yaw_lio - yaw_imu + math.pi) % (2.0 * math.pi)) - math.pi
                self._has_yaw_offset = True

            T_lio = T_base.copy()
            if use_lever:
                if R_torso_imu is not None and self._has_yaw_offset:
                    cy_p = math.cos(self._yaw_w_minus_imu)
                    sy_p = math.sin(self._yaw_w_minus_imu)
                    Rz_p = np.array([[cy_p, -sy_p, 0.0], [sy_p, cy_p, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
                    R_w_torso_at_pkt = Rz_p @ R_torso_imu
                else:
                    R_w_torso_at_pkt = T_base[:3, :3]
                T_lio[:3, 3] = T_base[:3, 3] - (R_w_torso_at_pkt @ self.lever_arm_in_torso)
                T_lio[:3, :3] = R_w_torso_at_pkt
            self._last_T_lio_torso = T_lio.copy()

            p_cur = T_lio[:3, 3].copy()
            if self._last_p_w is not None and self._prev_rx_t > 0.0:
                dt_lio = self._last_rx_t - self._prev_rx_t
                if 0.03 <= dt_lio <= 0.30:
                    raw_v = (p_cur[:2] - self._last_p_w[:2]) / dt_lio
                    self._vel_xy_w = 0.5 * self._vel_xy_w + 0.5 * np.clip(raw_v, -0.85, 0.85)
                else:
                    self._vel_xy_w[:] = 0.0
            self._last_p_w = p_cur
            if torso_z_fk_m is not None and math.isfinite(float(torso_z_fk_m)):
                z_diff = float(T_lio[2, 3]) - float(torso_z_fk_m)
                if not self._has_z_offset:
                    self._z_lio_minus_fk = z_diff
                    self._has_z_offset = True
                else:
                    self._z_lio_minus_fk = 0.85 * self._z_lio_minus_fk + 0.15 * z_diff
        else:
            if self.last_packet_format:
                T_lio = self._last_T_lio_torso.copy()
            else:
                T_lio = (
                    self.mapper.map_lio_pose_to_torso_world(self._last_T_wlio_mid)
                    if self.mapper.is_calibrated
                    else self._last_T_wlio_mid.copy()
                )

        T_W_torso = T_lio.copy()
        if self.rx_count > 0 and R_torso_imu is not None and self._has_yaw_offset:
            # Smooth 50 Hz torso orientation: exact 50 Hz pelvis IMU * waist FK (`R_pelvis_torso`), yaw anchored to 10 Hz LIO!
            cy = math.cos(self._yaw_w_minus_imu)
            sy = math.sin(self._yaw_w_minus_imu)
            Rz_off = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            T_W_torso[:3, :3] = Rz_off @ R_torso_imu
            dt_extrap = min(max(0.0, age_s), 0.12)
            T_W_torso[:2, 3] = T_lio[:2, 3] + self._vel_xy_w * dt_extrap
            # Keep world Z strictly floor-anchored (`z_W = 0` at support-foot sole, `T_W_torso[2, 3] == torso_z_fk_m`):
            # matches `rest_center_z_m = 0.14`, `BoxPoseFusionFSM` `force_ground_z`, and `DepthBoxEstimator` with 0 mm drift!
            if torso_z_fk_m is not None and math.isfinite(float(torso_z_fk_m)):
                T_W_torso[2, 3] = float(torso_z_fk_m)
        elif self.rx_count > 0 and torso_z_fk_m is not None and math.isfinite(float(torso_z_fk_m)):
            T_W_torso[2, 3] = float(torso_z_fk_m)
        return T_W_torso, age_ms

    @staticmethod
    def _parse_packet_with_meta(data: bytes) -> Optional[Tuple[np.ndarray, str, float]]:
        """Parse PC2 68-byte `GLIO` (`<4sd7d`), 56-byte `<7d>`, or JSON UDP pose packet."""
        # 1. Native PC2 `fastlio_udp_bridge.py` 68-byte `GLIO` header + timestamp + (px,py,pz,qw,qx,qy,qz)
        if len(data) >= 68 and data[:4] == b"GLIO":
            try:
                vals = struct.unpack("<4sd7d", data[:68])
                ts_s = float(vals[1])
                pose_vals = vals[2:9]
                if math.isfinite(ts_s) and all(math.isfinite(v) for v in pose_vals):
                    q = np.array(pose_vals[3:7], dtype=np.float64)
                    if float(np.linalg.norm(q)) > 1e-6:
                        return make_se3(quat_to_rotmat_np(q), np.array(pose_vals[:3], dtype=np.float64)), "glio68", ts_s
            except Exception:
                pass
            return None

        # 2. Legacy/Sim2Sim 56-byte raw `<7d>` `(px,py,pz,qw,qx,qy,qz)` (never misparse JSON starting with `{`)
        if len(data) >= 56 and data[:4] != b"GLIO" and data[:1] != b"{":
            try:
                vals = struct.unpack("<7d", data[:56])
                if all(math.isfinite(v) for v in vals):
                    q = np.array(vals[3:7], dtype=np.float64)
                    if float(np.linalg.norm(q)) > 1e-6:
                        return make_se3(quat_to_rotmat_np(q), np.array(vals[:3], dtype=np.float64)), "raw56", 0.0
            except Exception:
                pass

        # 3. JSON fallback `{"pos": [...], "quat_wxyz": [...]}`
        try:
            obj = json.loads(data.decode("utf-8"))
            p = np.asarray(obj["pos"], dtype=np.float64).reshape(3)
            q = np.asarray(obj["quat_wxyz"], dtype=np.float64).reshape(4)
            if np.all(np.isfinite(p)) and np.all(np.isfinite(q)) and float(np.linalg.norm(q)) > 1e-6:
                return make_se3(quat_to_rotmat_np(q), p), "json", float(obj.get("timestamp_s", 0.0))
        except Exception:
            return None
        return None

    @staticmethod
    def _parse_packet(data: bytes) -> Optional[np.ndarray]:
        res = FastLioUdpReceiver._parse_packet_with_meta(data)
        return None if res is None else res[0]

    def close(self) -> None:
        if self._sock is not None:
            self._sock.close()
            self._sock = None


class PoseHistoryBuffer:
    """50 Hz short-horizon `T_W_torso(t_wall_s)` ring buffer for exact camera exposure-time pose alignment."""

    def __init__(self, max_len: int = 50, max_age_s: float = 0.65) -> None:
        self.max_len = max(4, int(max_len))
        self.max_age_s = float(max_age_s)
        self._buf: List[Tuple[float, np.ndarray, np.ndarray]] = []  # (t_wall_s, p_w (3,), q_wxyz (4,))

    def push(self, t_wall_s: float, T_W_torso: np.ndarray) -> None:
        T = np.asarray(T_W_torso, dtype=np.float64)
        p = T[:3, 3].copy()
        q = rotmat_to_quat_np(T[:3, :3])
        self._buf.append((float(t_wall_s), p, q))
        if len(self._buf) > self.max_len:
            self._buf.pop(0)

    def lookup(
        self,
        query_ts_s: float,
        now_wall_s: float,
        fallback: Optional[np.ndarray] = None,
    ) -> Optional[np.ndarray]:
        if not self._buf or query_ts_s <= 0.0:
            return fallback
        age_s = float(now_wall_s) - float(query_ts_s)
        # Guard against mismatched clock domains (e.g. synthetic test frames with monotonic/zero timestamps)
        if age_s < -0.05 or age_s > self.max_age_s:
            return fallback
        if query_ts_s <= self._buf[0][0]:
            _, p0, q0 = self._buf[0]
            return make_se3(quat_to_rotmat_np(q0), p0)
        if query_ts_s >= self._buf[-1][0]:
            _, p1, q1 = self._buf[-1]
            return make_se3(quat_to_rotmat_np(q1), p1)
        for i in range(len(self._buf) - 1, 0, -1):
            t0, p0, q0 = self._buf[i - 1]
            t1, p1, q1 = self._buf[i]
            if t0 <= query_ts_s <= t1:
                dt = t1 - t0
                alpha = 0.0 if dt <= 1e-9 else max(0.0, min(1.0, (query_ts_s - t0) / dt))
                p_i = (1.0 - alpha) * p0 + alpha * p1
                q_i = slerp_quat_np(q0, q1, alpha)
                return make_se3(quat_to_rotmat_np(q_i), p_i)
        return fallback


# -----------------------------------------------------------------------------
# 4. Continuous Single-Process `5_session` State Machine (`INV-05/06/08/10`)
# -----------------------------------------------------------------------------

@dataclass
class SessionConfig:
    move_xy: Tuple[float, float] = (0.90, 0.0)
    static_target_pos_w: Optional[Tuple[float, float, float]] = None
    target_yaw_deg: float = 0.0
    min_move_dist_m: float = 0.55
    max_move_dist_m: float = 2.50
    manual_start_carry: bool = False
    require_ramp_complete_for_takeover: bool = True
    takeover_max_tilt_deg: float = 15.0
    geofence_radius_m: float = 3.50
    motor_temp_warn_c: float = 75.0
    motor_temp_soft_c: float = 85.0
    # `P0-1` anti-sag landing PD gains & gentle damped IMU pitch trim in `PRE_HANGING`
    prehang_ankle_kp: float = 75.0
    prehang_ankle_kd: float = 5.0
    prehang_knee_kp: float = 175.0
    prehang_knee_kd: float = 5.5
    prehang_waist_kp: float = 200.0
    prehang_waist_kd: float = 6.0
    prehang_ankle_pitch_bias_rad: float = 0.035
    prehang_ankle_pitch_kp_imu: float = 0.80
    prehang_ankle_pitch_kd_imu: float = 0.12
    box_settle_sec: float = 1.5
    box_settle_pos_tol_m: float = 0.03
    reanchor_move_thresh_m: float = 0.15
    reacquire_loss_frames: int = 6
    ground_max_tilt_deg: float = 1.0
    ground_max_height_err_m: float = 0.015
    lio_timeout_ms: float = 500.0
    no_auto_damping: bool = True
    enable_avoidance: bool = False
    control_dt: float = 0.02
    rest_center_z_m: float = 0.14
    x_range_m: Tuple[float, float] = (0.35, 1.40)
    y_range_m: Tuple[float, float] = (-0.50, 0.50)
    z_abv_tol_m: float = 0.08
    min_box_conf: float = 0.40


class OnboardSessionFSM:
    """Exact implementation of `AI_CONTEXT` Section 4 `5_session` continuous closed-loop state machine.

    States:
      - `PRE_HANGING`      : Infinite hanging hold until feet planted & operator presses `Enter` / `]`
      - `GROUND_VERIFY`    : Closed-loop 50Hz stand + non-blocking ground plane & LIO freshness check (press `c` to calib)
      - `SEARCH_AND_STAND` : Closed-loop 50Hz stand waiting for valid box stationary `>= 1.5 s` and net move `>= 0.55 m`
      - `CARRY_ACTIVE`     : Autonomous carry (`p`/`Space` -> `PAUSED_STAND`; latch/soft-fault -> `SAFE_STAND`)
      - `PAUSED_STAND`     : Empty-hand full stand OR holding-box arms-locked upright stand (`p`/`Space` resumes)
      - `SAFE_STAND`       : Smooth 50Hz closed-loop stand after placement latch or soft fault (`p` returns to `SEARCH_AND_STAND`)
      - `DAMPING_HOLD`     : Entered ONLY via `o` or remote `L2+B` (`INV-04/05`)
      - `DAMPING_FAULT`    : Entered ONLY via `SafetyGuard` hard survival fault (`INV-05`)
    """

    def __init__(
        self,
        runtime: PolicyRuntime,
        safety: SafetyGuard,
        fusion: BoxPoseFusionFSM,
        kin_solver: G1NumpyKinematics,
        cfg: Optional[SessionConfig] = None,
        *,
        calib_path: Optional[Path] = None,
    ) -> None:
        self.runtime = runtime
        self.safety = safety
        self.fusion = fusion
        self.kin_solver = kin_solver
        self.cfg = SessionConfig() if cfg is None else cfg
        self.calib_path = calib_path

        self.state: str = "PRE_HANGING"
        self.reacquire_blocked: bool = False
        self.reacquire_requested: bool = False
        self._vision_loss_frames: int = 0
        self._settle_ref_xy: Optional[np.ndarray] = None
        self._settle_steps: int = 0
        self._settle_start_t: Optional[float] = None
        self._settle_miss_streak: int = 0
        self._start_box_xy_w: Optional[np.ndarray] = None
        self._start_T_W_torso: Optional[np.ndarray] = None
        self._reanchor_streak: int = 0
        self._world_obstacles: List[Dict[str, Any]] = []
        self._next_obs_uid: int = 1
        self._ground_ok: bool = False
        self._ground_last_err: Tuple[float, float] = (99.0, 9.9)
        self._calib_rpy_deg: Tuple[float, float, float] = (0.0, 0.0, 0.0)
        if self.calib_path is not None:
            self._calib_rpy_deg = load_local_gemini_calib_rpy_deg(self.calib_path)
        self.fault_reason: str = ""
        self.last_alert: str = ""
        self._hang_start_q_sdk: Optional[np.ndarray] = None
        self._hang_step: int = 0
        self._carry_armed: bool = False
        self._armed_shift_streak: int = 0
        self._armed_anchor_xy_w: Optional[np.ndarray] = None
        self._armed_det_pos_b: Optional[np.ndarray] = None
        self._armed_det_quat_b: Optional[np.ndarray] = None
        self._armed_gdist_m: float = 0.0
        self._geofence_origin_xy_w: Optional[np.ndarray] = None
        self._step_counter: int = 0
        self._last_temp_warn_step: int = -1000
        self._gv_enter_step: int = 0
        self._last_lio_wait_warn_step: int = -1000

        # Black-box telemetry ring for `run.npz`
        self.log_rows: Dict[str, List[Any]] = {
            "t_s": [],
            "fsm_state": [],
            "q_sdk": [],
            "qd_sdk": [],
            "q_cmd_sdk": [],
            "obj_pos_b": [],
            "goal_dist_xy_m": [],
            "contact_intent": [],
            "compute_ms": [],
            "loop_total_ms": [],
            "read_ms": [],
            "kin_vis_ms": [],
            "vision_ms": [],
            "lowstate_age_ms": [],
            "known_obstacles": [],
            "lift_stand_complete": [],
            "lift_rise_steps": [],
            "est_obj_z_m": [],
            "pelvis_z_m": [],
            "nav_detouring": [],
            "nav_target_b": [],
            "fusion_state": [],
            "palm_span_m": [],
            "motor_temp_max_c": [],
        }
        self._pending_loop_total_ms: float = 0.0
        self._pending_read_ms: float = 0.0
        self._pending_kin_vis_ms: float = 0.0
        self._pending_vision_ms: float = 0.0
        self.tx_watchdog_trips: int = 0
        self.tx_write_failures: int = 0

    def set_reacquire_blocked(self, holding_now: bool) -> None:
        """`INV-10`: strictly block RGB/YOLOE visual re-search while holding box or in `BLIND_FK_LOCK`."""
        self.reacquire_blocked = bool(holding_now)
        if self.reacquire_blocked:
            self.reacquire_requested = False

    def is_holding_box(self) -> bool:
        return bool(
            (self.fusion.state == "BLIND_FK_LOCK")
            or (self.runtime.has_lifted_box and float(self.runtime.current_cmd_36_pol[35]) > 0.5)
        )

    def _ingest_obstacles_w(
        self,
        obstacles_b: Sequence[Tuple[float, float, float]],
        T_W_torso: np.ndarray,
        est_box_xy_w: np.ndarray,
        pelvis_z_m: float,
        torso_pitch_rate: float,
        torso_yaw_rate: float = 0.0,
        torso_roll_rate: float = 0.0,
    ) -> None:
        if (not self.cfg.enable_avoidance) or (not obstacles_b):
            return
        if (
            pelvis_z_m < 0.69
            or abs(torso_pitch_rate) >= 0.22
            or abs(torso_roll_rate) >= 0.22
            or abs(torso_yaw_rate) >= 0.18
        ):
            return
        R2 = T_W_torso[:2, :2]
        p2 = T_W_torso[:2, 3]
        holding_now = self.is_holding_box()
        min_rob_d = 0.72 if holding_now else 0.40
        min_box_d = 0.55 if holding_now else 0.50
        for xb, yb, rad in obstacles_b:
            if math.hypot(float(xb), float(yb)) < min_rob_d:
                continue
            obs_w = R2 @ np.array([float(xb), float(yb)], dtype=np.float64) + p2
            if float(np.linalg.norm(obs_w - est_box_xy_w)) < min_box_d:
                continue
            matched = None
            best_d = 1e9
            for e in self._world_obstacles:
                d = float(np.linalg.norm(obs_w - e["xy"]))
                merge_thr = max(0.45, float(e["r"]) + float(rad) + 0.14)
                if d < merge_thr and d < best_d:
                    best_d = d
                    matched = e
            if matched is not None:
                h = int(matched["hits"])
                a = max(0.04, 1.0 / float(h + 1))
                matched["xy"] = (1.0 - a) * matched["xy"] + a * obs_w
                matched["r"] = (1.0 - a) * float(matched["r"]) + a * float(rad)
                matched["hits"] = h + 1
            elif len(self._world_obstacles) < 24:
                self._world_obstacles.append({"uid": self._next_obs_uid, "xy": obs_w, "r": float(rad), "hits": 1})
                self._next_obs_uid += 1

    def get_confirmed_obstacles_w(self) -> List[Tuple[float, float, float]]:
        return [(float(e["xy"][0]), float(e["xy"][1]), float(e["r"])) for e in self._world_obstacles if int(e["hits"]) >= 3]

    def _compute_target_from_box_w(self, box_w: np.ndarray, T_W_torso: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if self.cfg.static_target_pos_w is not None:
            tp = np.asarray(self.cfg.static_target_pos_w, dtype=np.float64).reshape(3)
        else:
            # Relative `--move_xy` expressed in current robot horizontal heading frame (`INV-08`)
            c_y = float(T_W_torso[0, 0])
            s_y = float(T_W_torso[1, 0])
            n = max(math.hypot(c_y, s_y), 1e-8)
            c_y, s_y = c_y / n, s_y / n
            mx, my = float(self.cfg.move_xy[0]), float(self.cfg.move_xy[1])
            dx_w = c_y * mx - s_y * my
            dy_w = s_y * mx + c_y * my
            tp = np.array([float(box_w[0]) + dx_w, float(box_w[1]) + dy_w, float(self.cfg.rest_center_z_m)], dtype=np.float64)
        rad = math.radians(float(self.cfg.target_yaw_deg))
        tq = np.array([math.cos(0.5 * rad), 0.0, 0.0, math.sin(0.5 * rad)], dtype=np.float64)
        return tp, tq

    def step(
        self,
        *,
        lowstate: LowStateSnapshot,
        T_W_torso: np.ndarray,
        lio_age_ms: float,
        vision_det: Optional[BoxDetectionResult],
        has_new_vision_frame: bool,
        key_pressed: str = "",
        ground_check_result: Optional[Tuple[bool, float, float]] = None,
        on_calibrate_ground: Optional[Callable[[], Tuple[Any, ...]]] = None,
        async_calib_result: Optional[Tuple[Any, ...]] = None,
        T_W_torso_vision: Optional[np.ndarray] = None,
        kin: Optional[OnboardKinematicsState] = None,
    ) -> SafetyFilterResult:
        """Advance single-process `5_session` FSM by one 50 Hz step (NEVER auto-damps on timeout or latch!)."""
        t0 = time.perf_counter()
        self._step_counter += 1
        key = str(key_pressed).strip().lower()

        # 0. Global instant damping trigger: `o` key or remote `L2+B` (`INV-04/05`)
        if key == "o" or is_remote_estop(lowstate.remote_keys):
            self.state = "DAMPING_HOLD"
            self.fault_reason = "operator_o_key" if key == "o" else "remote_L2_B"
            self.runtime.planner.cancel()
            res = self.safety.build_damping_result(lowstate.q_sdk, self.fault_reason)
            self._record(lowstate, res, np.zeros(3), 0.0, 0.0, t0)
            return res

        if self.state in ("DAMPING_HOLD", "DAMPING_FAULT"):
            res = self.safety.build_damping_result(lowstate.q_sdk, self.fault_reason or self.state)
            self._record(lowstate, res, np.zeros(3), 0.0, 0.0, t0)
            return res

        # 1. Pure-NumPy 29-DoF kinematics + gravity vector (reuse precomputed `kin` when provided to avoid 2x FK!)
        if kin is None:
            kin = self.kin_solver.compute_state(lowstate.q_sdk, pelvis_quat_wxyz=lowstate.imu_quat_wxyz)
        R_wb = quat_to_rotmat_np(lowstate.imu_quat_wxyz)
        proj_g = (R_wb.T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)).astype(np.float32)

        # 2. `PRE_HANGING`: ramp to default standing pose over 2.5 s (125 steps) and hold infinitely (`INV-05/06`)
        if self.state == "PRE_HANGING":
            if self._hang_start_q_sdk is None:
                self._hang_start_q_sdk = lowstate.q_sdk.copy()
                self._hang_step = 0
                self.safety.reset(lowstate.q_sdk)
            takeover_accepted = False
            if key in ("enter", "\r", "\n", "]"):
                roll_deg, pitch_deg = quat_wxyz_to_roll_pitch_deg(lowstate.imu_quat_wxyz)
                if self.cfg.require_ramp_complete_for_takeover and self._hang_step < 125:
                    rem_s = max(0.0, float(125 - self._hang_step) * float(self.cfg.control_dt))
                    self.last_alert = (
                        "[BLOCKED] PRE_HANGING ramp incomplete (%d/125 steps, %.1fs left). Wait until ramp completes before Enter."
                        % (self._hang_step, rem_s)
                    )
                elif (
                    abs(roll_deg) >= float(self.cfg.takeover_max_tilt_deg)
                    or abs(pitch_deg) >= float(self.cfg.takeover_max_tilt_deg)
                ):
                    self.last_alert = (
                        "[BLOCKED] PRE_HANGING tilt too large (roll=%.1fdeg, pitch=%.1fdeg, limit=%.1fdeg). Plant feet upright before Enter."
                        % (roll_deg, pitch_deg, float(self.cfg.takeover_max_tilt_deg))
                    )
                else:
                    takeover_accepted = True
                    self.runtime.init_history_from_measurement(lowstate.q_sdk, lowstate.qd_sdk, lowstate.imu_gyro_b, proj_g)
                    self._geofence_origin_xy_w = np.asarray(T_W_torso[:2, 3], dtype=np.float64).copy()
                    self.state = "GROUND_VERIFY"
                    self._ground_ok = False
                    self._gv_enter_step = self._step_counter
                    self._last_lio_wait_warn_step = -1000
                    self.last_alert = "Entered GROUND_VERIFY (closed-loop 50Hz stand-locked, geofence origin set)."
            if not takeover_accepted:
                alpha = min(1.0, float(self._hang_step + 1) / 125.0)
                self._hang_step += 1
                if self._hang_step == 125 and self.cfg.require_ramp_complete_for_takeover:
                    self.last_alert = (
                        "[READY] PRE_HANGING 2.5s ramp complete! Plant both feet flat on floor and press <Enter> to stand-lock."
                    )
                q_cmd = (1.0 - alpha) * self._hang_start_q_sdk + alpha * self.runtime.default_q_sdk.astype(np.float64)
                # `P0-1`: Reinforce static landing stiffness (ankle/knee/waist) + gentle damped IMU pitch trim
                # smoothly over the 2.5 s ramp so feet-on-floor landing does NOT droop -15 deg at the ankles before Enter!
                kp_hang = self.runtime.kp_sdk.copy()
                kd_hang = self.runtime.kd_sdk.copy()
                for j_ank in (4, 5, 10, 11):
                    kp_hang[j_ank] = (1.0 - alpha) * kp_hang[j_ank] + alpha * float(self.cfg.prehang_ankle_kp)
                    kd_hang[j_ank] = (1.0 - alpha) * kd_hang[j_ank] + alpha * float(self.cfg.prehang_ankle_kd)
                for j_kn in (3, 9):
                    kp_hang[j_kn] = (1.0 - alpha) * kp_hang[j_kn] + alpha * float(self.cfg.prehang_knee_kp)
                    kd_hang[j_kn] = (1.0 - alpha) * kd_hang[j_kn] + alpha * float(self.cfg.prehang_knee_kd)
                for j_w in (13, 14):
                    kp_hang[j_w] = (1.0 - alpha) * kp_hang[j_w] + alpha * float(self.cfg.prehang_waist_kp)
                    kd_hang[j_w] = (1.0 - alpha) * kd_hang[j_w] + alpha * float(self.cfg.prehang_waist_kd)
                _, pit_hang_deg = quat_wxyz_to_roll_pitch_deg(lowstate.imu_quat_wxyz)
                gy_hang = float(lowstate.imu_gyro_b[1])
                ank_trim = alpha * float(
                    np.clip(
                        float(self.cfg.prehang_ankle_pitch_bias_rad)
                        + float(self.cfg.prehang_ankle_pitch_kp_imu) * math.radians(pit_hang_deg)
                        + float(self.cfg.prehang_ankle_pitch_kd_imu) * gy_hang,
                        -0.08,
                        0.14,
                    )
                )
                q_cmd[4] += ank_trim
                q_cmd[10] += ank_trim
                res = self.safety.filter_command(
                    q_cmd_sdk=q_cmd,
                    kp_sdk=kp_hang,
                    kd_sdk=kd_hang,
                    imu_quat_wxyz=lowstate.imu_quat_wxyz,
                    q_meas_sdk=lowstate.q_sdk,
                    qd_meas_sdk=lowstate.qd_sdk,
                    lowstate_age_ms=lowstate.age_ms,
                    motor_temp_max_c=lowstate.motor_temp_max_c,
                    motor_temp_hot_idx=lowstate.motor_temp_hot_idx,
                )
                if res.hard_fault:
                    self.state = "DAMPING_FAULT"
                    self.fault_reason = res.fault_reason
                self._record(lowstate, res, np.zeros(3), 0.0, 0.0, t0)
                return res

        # 3. `GROUND_VERIFY`: closed-loop 50Hz stand + ground extrinsic & LIO check (press `c` to calibrate)
        if self.state == "GROUND_VERIFY":
            calib_msg = ""
            cal_ret: Optional[Tuple[Any, ...]] = None
            if async_calib_result is not None:
                cal_ret = async_calib_result
            elif key == "c" and on_calibrate_ground is not None:
                cal_ret = on_calibrate_ground()
            if cal_ret is not None:
                ok_c, tilt_c, h_err_c, new_rpy = cal_ret[0], cal_ret[1], cal_ret[2], cal_ret[3]
                n_inl_c = int(cal_ret[4]) if len(cal_ret) >= 5 else 0
                n_frm_c = int(cal_ret[5]) if len(cal_ret) >= 6 else 1
                fb_c = bool(cal_ret[6]) if len(cal_ret) >= 7 else False
                self._ground_last_err = (tilt_c, h_err_c)
                if ok_c:
                    self._calib_rpy_deg = new_rpy
                    self._ground_ok = True
                    if self.calib_path is not None:
                        save_local_gemini_calib_rpy_deg(
                            self.calib_path,
                            new_rpy,
                            residual_tilt_deg=tilt_c,
                            residual_height_mm=h_err_c * 1000.0,
                            num_inliers=n_inl_c,
                        )
                    calib_msg = (
                        "Calibrated gemini335_calib.yaml (rpy=(%.2f,%.2f,%.2f)deg, tilt=%.3fdeg, h=%.1fmm, "
                        "inliers=%d, frames=%d, fallback=%s). "
                    ) % (
                        new_rpy[0],
                        new_rpy[1],
                        new_rpy[2],
                        tilt_c,
                        h_err_c * 1000.0,
                        n_inl_c,
                        n_frm_c,
                        fb_c,
                    )
                    self.last_alert = calib_msg.strip()
                else:
                    self.last_alert = "Ground calibration failed (tilt=%.2fdeg, h=%.1fmm); still standing safely." % (
                        tilt_c,
                        h_err_c * 1000.0,
                    )
            elif ground_check_result is not None:
                valid_g, tilt_deg, h_err_m = ground_check_result
                self._ground_last_err = (tilt_deg, h_err_m)
                if valid_g and tilt_deg < self.cfg.ground_max_tilt_deg and abs(h_err_m) < self.cfg.ground_max_height_err_m:
                    self._ground_ok = True

            if self._ground_ok and float(lio_age_ms) <= float(self.cfg.lio_timeout_ms):
                self.state = "SEARCH_AND_STAND"
                self._settle_steps = 0
                self._settle_ref_xy = None
                self._settle_start_t = None
                self._settle_miss_streak = 0
                self._carry_armed = False
                self._armed_shift_streak = 0
                self._armed_anchor_xy_w = None
                self._armed_det_pos_b = None
                self._armed_det_quat_b = None
                if self.cfg.manual_start_carry:
                    self.last_alert = (
                        calib_msg
                        + "[READY] Entered SEARCH_AND_STAND (stand-locked). Pre-slack rope 40-45cm, place box, wait for [ARMED], then press 'g' to carry!"
                    )
                else:
                    self.last_alert = (
                        calib_msg + "[READY] Entered SEARCH_AND_STAND. Pre-slack gantry rope 40-45cm before placing box!"
                    )
            elif (not calib_msg) and float(lio_age_ms) > float(self.cfg.lio_timeout_ms):
                gv_steps = max(0, int(self._step_counter - self._gv_enter_step))
                if (self._ground_ok or gv_steps >= 25) and (self._step_counter - self._last_lio_wait_warn_step) >= 100:
                    self._last_lio_wait_warn_step = self._step_counter
                    wait_s = float(gv_steps) * float(self.cfg.control_dt)
                    self.last_alert = (
                        "[WAIT] LIO offline (age=%.0fms > %.0fms, ground_ok=%s, wait=%.0fs); check livox/fastlio_udp_bridge on UDP 28510."
                        % (float(lio_age_ms), float(self.cfg.lio_timeout_ms), self._ground_ok, wait_s)
                    )

        # 4. Fuse box pose (`VISION_TRACK <-> BLIND_FK_LOCK <-> RELEASE_HOLD`)
        holding_now = self.is_holding_box()
        self.set_reacquire_blocked(holding_now)
        contact_intent_prev = float(self.runtime.current_cmd_36_pol[35])
        T_vis = T_W_torso if T_W_torso_vision is None else np.asarray(T_W_torso_vision, dtype=np.float64)
        fused = self.fusion.update(
            vision_det=vision_det,
            has_new_vision_frame=has_new_vision_frame,
            kin=kin,
            contact_intent=contact_intent_prev,
            T_W_torso=T_W_torso,
            T_W_torso_vision=T_vis,
            settled=self.runtime.is_latched,
        )
        est_box_w = T_W_torso[:3, :3] @ fused.tracker_obj_pos_b + T_W_torso[:3, 3]
        if (
            self.state in ("SEARCH_AND_STAND", "CARRY_ACTIVE")
            and has_new_vision_frame
            and vision_det is not None
            and vision_det.obstacles_b
            and vision_det.valid
            and (not holding_now)
        ):
            self._ingest_obstacles_w(
                vision_det.obstacles_b,
                T_vis,
                est_box_w[:2],
                float(kin.pelvis_height_above_floor_m),
                float(lowstate.imu_gyro_b[1]),
                float(lowstate.imu_gyro_b[2]),
                float(lowstate.imu_gyro_b[0]),
            )

        # 5. State transitions across `SEARCH_AND_STAND <-> CARRY_ACTIVE <-> PAUSED_STAND / SAFE_STAND`
        if (
            float(self.cfg.motor_temp_warn_c) > 0.0
            and float(lowstate.motor_temp_max_c) >= float(self.cfg.motor_temp_warn_c)
            and float(lowstate.motor_temp_max_c) < float(self.cfg.motor_temp_soft_c)
            and (self._step_counter - self._last_temp_warn_step) >= 100
        ):
            self._last_temp_warn_step = self._step_counter
            self.last_alert = "[WARN] Motor temperature high: %.1fC (sdk=%d, soft=%.1fC, hard=%.1fC)." % (
                float(lowstate.motor_temp_max_c),
                int(lowstate.motor_temp_hot_idx),
                float(self.cfg.motor_temp_soft_c),
                float(self.safety.cfg.motor_temp_hard_c),
            )

        if self.state == "SEARCH_AND_STAND":
            ok_box, why_box = valid_start_box(
                vision_det,
                kin,
                x_range_m=self.cfg.x_range_m,
                y_range_m=self.cfg.y_range_m,
                rest_center_z_m=self.cfg.rest_center_z_m,
                z_abv_tol_m=self.cfg.z_abv_tol_m,
                min_confidence=self.cfg.min_box_conf,
            )
            if ok_box and has_new_vision_frame and vision_det is not None:
                self._settle_miss_streak = 0
                cur_xy_w = (T_vis[:3, :3] @ vision_det.obj_pos_b + T_vis[:3, 3])[:2]
                if self._carry_armed and self._settle_ref_xy is not None:
                    # Hysteresis + 3-frame debounce once [ARMED]: single-frame Gemini 335 stereo jitter (>6cm)
                    # MUST NOT silently disarm the operator's 'g' trigger! Only >=3 consecutive real shifts (>10cm) disarm.
                    shift_m = float(np.linalg.norm(cur_xy_w - self._settle_ref_xy))
                    disarm_tol_m = max(0.10, 1.5 * float(self.cfg.box_settle_pos_tol_m))
                    if shift_m > disarm_tol_m:
                        self._armed_shift_streak += 1
                        if self._armed_shift_streak >= 3:
                            self._armed_shift_streak = 0
                            self._settle_ref_xy = cur_xy_w.copy()
                            self._settle_steps = 1
                            self._settle_start_t = float(lowstate.timestamp_s)
                            self._carry_armed = False
                            self.last_alert = (
                                "[DISARMED] Box shifted > %.2fm for 3 frames; re-settling before [ARMED]."
                                % disarm_tol_m
                            )
                    else:
                        self._armed_shift_streak = 0
                        if shift_m <= float(self.cfg.box_settle_pos_tol_m):
                            self._settle_ref_xy = 0.90 * self._settle_ref_xy + 0.10 * cur_xy_w
                            self._armed_anchor_xy_w = self._settle_ref_xy.copy()
                            self._armed_det_pos_b = np.asarray(vision_det.obj_pos_b, dtype=np.float64).copy()
                            self._armed_det_quat_b = np.asarray(vision_det.obj_quat_b, dtype=np.float64).copy()
                else:
                    self._armed_shift_streak = 0
                    if self._settle_ref_xy is None or float(np.linalg.norm(cur_xy_w - self._settle_ref_xy)) > self.cfg.box_settle_pos_tol_m:
                        self._settle_ref_xy = cur_xy_w.copy()
                        self._settle_steps = 1
                        self._settle_start_t = float(lowstate.timestamp_s)
                        self._carry_armed = False
                    else:
                        self._settle_ref_xy = 0.90 * self._settle_ref_xy + 0.10 * cur_xy_w
                        self._settle_steps += 1
                wall_elapsed = (
                    max(0.0, float(lowstate.timestamp_s) - float(self._settle_start_t))
                    if self._settle_start_t is not None
                    else 0.0
                )
                req_steps = max(1, int(round(float(self.cfg.box_settle_sec) / max(1e-3, self.cfg.control_dt))))
                settled_ok = (not self._carry_armed) and (
                    (self._settle_steps >= req_steps)
                    or (wall_elapsed >= float(self.cfg.box_settle_sec) and self._settle_steps >= 5)
                )
                if settled_ok:
                    anchor_xy_w = self._settle_ref_xy.copy() if self._settle_ref_xy is not None else cur_xy_w.copy()
                    tp_w, tq_w = self._compute_target_from_box_w(
                        np.array([anchor_xy_w[0], anchor_xy_w[1], self.cfg.rest_center_z_m], dtype=np.float64), T_W_torso
                    )
                    ok_dist, gdist = self.runtime.set_target_world(
                        tp_w, tq_w, box_pos_w=np.array([anchor_xy_w[0], anchor_xy_w[1], self.cfg.rest_center_z_m], dtype=np.float64)
                    )
                    ok_max_dist = (float(self.cfg.max_move_dist_m) <= 0.0) or (float(gdist) <= float(self.cfg.max_move_dist_m))
                    if not ok_dist:
                        self._carry_armed = False
                        self.last_alert = "REFUSED start: net carry distance %.2fm < %.2fm (`INV-08`)." % (
                            gdist,
                            self.cfg.min_move_dist_m,
                        )
                    elif not ok_max_dist:
                        self._carry_armed = False
                        self.last_alert = "REFUSED start: net carry distance %.2fm > %.2fm (max_move_dist_m)." % (
                            gdist,
                            self.cfg.max_move_dist_m,
                        )
                    elif self.cfg.manual_start_carry:
                        self._carry_armed = True
                        self._armed_shift_streak = 0
                        self._armed_anchor_xy_w = anchor_xy_w.copy()
                        self._armed_det_pos_b = np.asarray(vision_det.obj_pos_b, dtype=np.float64).copy()
                        self._armed_det_quat_b = np.asarray(vision_det.obj_quat_b, dtype=np.float64).copy()
                        self._armed_gdist_m = float(gdist)
                        self.last_alert = (
                            "[ARMED] Stand-locked & box ready (gdist=%.2fm). Press 'g' to start CARRY_ACTIVE (or 'o' to damp)."
                            % gdist
                        )
                    else:
                        self.fusion.reset(
                            init_pos_b=vision_det.obj_pos_b,
                            init_quat_b=vision_det.obj_quat_b,
                            T_W_torso=T_W_torso,
                        )
                        self._start_box_xy_w = anchor_xy_w.copy()
                        self._start_T_W_torso = T_W_torso.copy()
                        self._reanchor_streak = 0
                        self._vision_loss_frames = 0
                        self.runtime.has_lifted_box = False
                        self.runtime.is_latched = False
                        self.runtime.is_paused = False
                        self.runtime.gen_plan_step = -999
                        self.state = "CARRY_ACTIVE"
                        self.last_alert = "CARRY_ACTIVE started (gdist=%.2fm)." % gdist
            elif has_new_vision_frame:
                self._settle_miss_streak += 1
                req_miss = 6 if self._carry_armed else 3
                if self._settle_miss_streak >= req_miss:
                    was_armed = bool(self._carry_armed)
                    self._settle_steps = 0
                    self._settle_ref_xy = None
                    self._settle_start_t = None
                    self._carry_armed = False
                    self._armed_shift_streak = 0
                    if was_armed:
                        self.last_alert = "[DISARMED] Box lost from view for %d frames; waiting for box." % req_miss

            if self.state == "SEARCH_AND_STAND" and self.cfg.manual_start_carry and key == "g":
                if self._carry_armed and self._armed_anchor_xy_w is not None and self._armed_det_pos_b is not None:
                    if float(lio_age_ms) > float(self.cfg.lio_timeout_ms):
                        self.last_alert = "[BLOCKED] Press 'g' rejected: LIO stale (%.0fms > %.0fms)." % (
                            float(lio_age_ms),
                            float(self.cfg.lio_timeout_ms),
                        )
                    else:
                        anchor_xy_w = self._armed_anchor_xy_w.copy()
                        tp_w, tq_w = self._compute_target_from_box_w(
                            np.array([anchor_xy_w[0], anchor_xy_w[1], self.cfg.rest_center_z_m], dtype=np.float64),
                            T_W_torso,
                        )
                        ok_dist, gdist = self.runtime.set_target_world(
                            tp_w,
                            tq_w,
                            box_pos_w=np.array([anchor_xy_w[0], anchor_xy_w[1], self.cfg.rest_center_z_m], dtype=np.float64),
                        )
                        ok_max_dist = (float(self.cfg.max_move_dist_m) <= 0.0) or (float(gdist) <= float(self.cfg.max_move_dist_m))
                        if ok_dist and ok_max_dist:
                            self.fusion.reset(
                                init_pos_b=self._armed_det_pos_b,
                                init_quat_b=self._armed_det_quat_b,
                                T_W_torso=T_W_torso,
                            )
                            self._start_box_xy_w = anchor_xy_w.copy()
                            self._start_T_W_torso = T_W_torso.copy()
                            self._reanchor_streak = 0
                            self._vision_loss_frames = 0
                            self._carry_armed = False
                            self._armed_shift_streak = 0
                            self.runtime.has_lifted_box = False
                            self.runtime.is_latched = False
                            self.runtime.is_paused = False
                            self.runtime.gen_plan_step = -999
                            self.state = "CARRY_ACTIVE"
                            self.last_alert = "CARRY_ACTIVE started by operator 'g' (gdist=%.2fm)." % gdist
                        else:
                            self._carry_armed = False
                            self.last_alert = "REFUSED start on 'g': carry distance %.2fm outside [%.2f, %.2f]m." % (
                                gdist,
                                self.cfg.min_move_dist_m,
                                self.cfg.max_move_dist_m,
                            )
                else:
                    self.last_alert = "[BLOCKED] Press 'g' ignored: waiting for box settled & [ARMED] in workspace."

        elif self.state == "CARRY_ACTIVE":
            geo_dist_m = (
                float(np.linalg.norm(np.asarray(T_W_torso[:2, 3], dtype=np.float64) - self._geofence_origin_xy_w))
                if self._geofence_origin_xy_w is not None
                else 0.0
            )
            if key in ("p", " "):
                self.runtime.pause_to_stand(holding_box=holding_now)
                self.state = "PAUSED_STAND"
                self.last_alert = "PAUSED_STAND (holding_box=%s)." % holding_now
            elif float(lio_age_ms) > float(self.cfg.lio_timeout_ms):
                self.runtime.pause_to_stand(holding_box=holding_now)
                self.state = "SAFE_STAND"
                self.last_alert = "Soft fault: LIO timeout (%.0fms) -> SAFE_STAND." % lio_age_ms
            elif float(self.cfg.motor_temp_soft_c) > 0.0 and float(lowstate.motor_temp_max_c) >= float(self.cfg.motor_temp_soft_c):
                self.runtime.pause_to_stand(holding_box=holding_now)
                self.state = "SAFE_STAND"
                self.last_alert = "Soft fault: motor overtemp (sdk=%d, %.1fC >= %.1fC) -> SAFE_STAND." % (
                    int(lowstate.motor_temp_hot_idx),
                    float(lowstate.motor_temp_max_c),
                    float(self.cfg.motor_temp_soft_c),
                )
            elif float(self.cfg.geofence_radius_m) > 0.0 and geo_dist_m > float(self.cfg.geofence_radius_m):
                self.runtime.pause_to_stand(holding_box=holding_now)
                self.state = "SAFE_STAND"
                self.last_alert = "Soft fault: LIO geofence exceeded (%.2fm > %.2fm) -> SAFE_STAND." % (
                    geo_dist_m,
                    float(self.cfg.geofence_radius_m),
                )
            elif (not holding_now) and (not self.runtime.has_lifted_box):
                # Mid-approach dynamic box re-acquisition & relocation handling (`ISS-08`).
                # Strictly gated by `not self.runtime.has_lifted_box` so post-placement release at the goal
                # NEVER triggers false relocation re-anchoring while standing up for `is_latched -> SAFE_STAND`!
                # Also suppress near-box bend-down dropout aborts (`dist_xy < 0.72m` or `pelvis_z < 0.68m`)
                # where the 35-deg camera normally clips the box edge while `BoxPoseFusionFSM` tracks via LIO+FK!
                if has_new_vision_frame:
                    dist_box_xy = float(np.linalg.norm(fused.tracker_obj_pos_b[:2]))
                    in_near_pickup_zone = (dist_box_xy < 0.72) or (float(kin.pelvis_height_above_floor_m) < 0.68)
                    obs_confirmed = self.get_confirmed_obstacles_w() if self.cfg.enable_avoidance else []
                    obs_occluding_los = bool(
                        obs_confirmed
                        and (
                            (not self.runtime._empty_native_latch)
                            or (min_chord_gap_2d(T_W_torso[:2, 3], est_box_w[:2], obs_confirmed) < 0.30)
                        )
                    )
                    in_detour_blind = (
                        (self.runtime._nav_path_w is not None)
                        or (self.runtime._active_empty_avoid_pose_b is not None)
                        or obs_occluding_los
                    )
                    if vision_det is not None and vision_det.valid and vision_det.confidence >= self.cfg.min_box_conf:
                        self._vision_loss_frames = 0
                        new_xy_w = (T_vis[:3, :3] @ vision_det.obj_pos_b + T_vis[:3, 3])[:2]
                        if (
                            (not in_near_pickup_zone)
                            and (not in_detour_blind)
                            and (vision_det.mode == "top_rect")
                            and self._start_box_xy_w is not None
                            and float(np.linalg.norm(new_xy_w - self._start_box_xy_w)) > float(self.cfg.reanchor_move_thresh_m)
                        ):
                            self._reanchor_streak += 1
                            req_reanchor = 3 if self.cfg.enable_avoidance else 1
                            if self._reanchor_streak >= req_reanchor:
                                self._reanchor_streak = 0
                                self._start_box_xy_w = new_xy_w.copy()
                                self.fusion.reset(init_pos_b=vision_det.obj_pos_b, init_quat_b=vision_det.obj_quat_b, T_W_torso=T_vis)
                                T_ref_heading = self._start_T_W_torso if self._start_T_W_torso is not None else T_vis
                                tp_w, tq_w = self._compute_target_from_box_w(
                                    np.array([new_xy_w[0], new_xy_w[1], self.cfg.rest_center_z_m], dtype=np.float64), T_ref_heading
                                )
                                self.runtime.set_target_world(tp_w, tq_w)
                                self.runtime.planner.cancel()
                                self.runtime.gen_plan_step = -999
                                self.last_alert = "Re-anchored relocated box & target (shift > %.2fm)." % self.cfg.reanchor_move_thresh_m
                        else:
                            self._reanchor_streak = 0
                    elif (not in_near_pickup_zone) and (not in_detour_blind):
                        self._vision_loss_frames += 1
                        req_loss_frames = (
                            max(int(self.cfg.reacquire_loss_frames), 120)
                            if obs_confirmed
                            else int(self.cfg.reacquire_loss_frames)
                        )
                        if self._vision_loss_frames >= req_loss_frames:
                            self.reacquire_requested = True
                            self.runtime.pause_to_stand(holding_box=False)
                            self._settle_steps = 0
                            self._settle_ref_xy = None
                            self._settle_start_t = None
                            self.state = "SEARCH_AND_STAND"
                            self.last_alert = "Box lost (%d frames) -> SEARCH_AND_STAND + reacquire." % self._vision_loss_frames
                    else:
                        self._vision_loss_frames = 0

        elif self.state == "PAUSED_STAND":
            if key in ("p", " "):
                if self.runtime.pause_holding_box:
                    self.runtime.resume_from_pause(holding_box=True)
                    self.state = "CARRY_ACTIVE"
                    self.last_alert = "Resumed CARRY_ACTIVE (holding_box=True)."
                else:
                    self.runtime.is_paused = False
                    self._settle_steps = 0
                    self._settle_ref_xy = None
                    self._settle_start_t = None
                    self._settle_miss_streak = 0
                    self._carry_armed = False
                    self._armed_shift_streak = 0
                    self.state = "SEARCH_AND_STAND"
                    self.last_alert = "Returned to SEARCH_AND_STAND from empty pause."

        elif self.state == "SAFE_STAND":
            if key in ("p", " "):
                self.runtime.is_paused = False
                self.runtime.is_latched = False
                self._settle_steps = 0
                self._settle_ref_xy = None
                self._settle_start_t = None
                self._settle_miss_streak = 0
                self._carry_armed = False
                self._armed_shift_streak = 0
                self.state = "SEARCH_AND_STAND"
                self.last_alert = "Returned to SEARCH_AND_STAND from SAFE_STAND."

        # 6. Execute 50 Hz Tracker (+ async Generator when in `CARRY_ACTIVE`)
        fresh_top = bool(
            has_new_vision_frame
            and (vision_det is not None)
            and bool(vision_det.valid)
            and (getattr(vision_det, "mode", "") == "top_rect")
            and (float(getattr(vision_det, "confidence", 0.0)) >= 0.65)
            and (int(getattr(self.fusion, "_yaw_reject_steps", 0)) == 0)
        )
        step_inp = RuntimeStepInput(
            q_sdk=lowstate.q_sdk,
            qd_sdk=lowstate.qd_sdk,
            base_ang_vel_b=lowstate.imu_gyro_b,
            project_gravity_b=proj_g,
            T_W_torso=T_W_torso,
            obj_pos_b=fused.tracker_obj_pos_b,
            obj_quat_b=fused.tracker_obj_quat_b,
            gen_obj_pos_b=fused.gen_obj_pos_b,
            gen_obj_quat_b=fused.gen_obj_quat_b,
            est_obj_z_m=float(fused.est_obj_z_above_floor_m),
            est_obj_speed_mps=float(fused.est_obj_speed_mps),
            pelvis_z_m=float(kin.pelvis_height_above_floor_m),
            max_ankle_z_m=float(kin.max_ankle_height_m),
            fusion_state=str(fused.state),
            fresh_top_rect=fresh_top,
            obstacles_w=self.get_confirmed_obstacles_w() if self.cfg.enable_avoidance else None,
        )
        rt_out = self.runtime.step(step_inp, active_carry=(self.state == "CARRY_ACTIVE"))

        if self.state == "CARRY_ACTIVE":
            if rt_out.is_latched:
                self.state = "SAFE_STAND"
                self._carry_armed = False
                self.last_alert = "Placement latched -> SAFE_STAND (stand-locked, no auto-damping; press 'p' for next box or 'o' to damp)."
            elif rt_out.soft_fault is not None:
                self.runtime.pause_to_stand(holding_box=self.is_holding_box())
                self.state = "SAFE_STAND"
                self._carry_armed = False
                self.last_alert = "Soft fault (%s) -> SAFE_STAND." % rt_out.soft_fault

        # 7. Hard-fault millisecond safety filter (`INV-05`)
        s_res = self.safety.filter_command(
            q_cmd_sdk=rt_out.q_target_sdk,
            kp_sdk=rt_out.kp_sdk,
            kd_sdk=rt_out.kd_sdk,
            imu_quat_wxyz=lowstate.imu_quat_wxyz,
            q_meas_sdk=lowstate.q_sdk,
            qd_meas_sdk=lowstate.qd_sdk,
            lowstate_age_ms=lowstate.age_ms,
            motor_temp_max_c=lowstate.motor_temp_max_c,
            motor_temp_hot_idx=lowstate.motor_temp_hot_idx,
        )
        if s_res.hard_fault:
            self.state = "DAMPING_FAULT"
            self.fault_reason = s_res.fault_reason
            self.runtime.planner.cancel()

        self._record(
            lowstate,
            s_res,
            fused.tracker_obj_pos_b,
            rt_out.goal_dist_xy_m,
            rt_out.contact_intent,
            t0,
            est_obj_z_m=float(fused.est_obj_z_above_floor_m),
            pelvis_z_m=float(kin.pelvis_height_above_floor_m),
            fusion_state=str(fused.state),
            palm_span_m=float(kin.palm_span_m),
        )
        return s_res

    def _record(
        self,
        lowstate: LowStateSnapshot,
        s_res: SafetyFilterResult,
        obj_pos_b: np.ndarray,
        gdist: float,
        contact: float,
        t0: float,
        *,
        est_obj_z_m: float = 0.0,
        pelvis_z_m: float = 0.0,
        fusion_state: str = "",
        palm_span_m: float = 0.0,
    ) -> None:
        self.log_rows["t_s"].append(float(lowstate.timestamp_s))
        self.log_rows["fsm_state"].append(str(self.state))
        self.log_rows["q_sdk"].append(lowstate.q_sdk.astype(np.float32))
        self.log_rows["qd_sdk"].append(lowstate.qd_sdk.astype(np.float32))
        self.log_rows["q_cmd_sdk"].append(s_res.q_target_sdk.astype(np.float32))
        self.log_rows["obj_pos_b"].append(np.asarray(obj_pos_b, dtype=np.float32).reshape(3))
        self.log_rows["goal_dist_xy_m"].append(float(gdist))
        self.log_rows["contact_intent"].append(float(contact))
        self.log_rows["compute_ms"].append(float((time.perf_counter() - t0) * 1000.0))
        self.log_rows["loop_total_ms"].append(float(self._pending_loop_total_ms))
        self.log_rows["read_ms"].append(float(self._pending_read_ms))
        self.log_rows["kin_vis_ms"].append(float(self._pending_kin_vis_ms))
        self.log_rows["vision_ms"].append(float(self._pending_vision_ms))
        self.log_rows["lowstate_age_ms"].append(float(lowstate.age_ms))
        self.log_rows["known_obstacles"].append(len(self.get_confirmed_obstacles_w()))
        self.log_rows["lift_stand_complete"].append(1 if bool(getattr(self.runtime, "_lift_stand_complete", False)) else 0)
        self.log_rows["lift_rise_steps"].append(int(getattr(self.runtime, "_lift_rise_steps", 0)))
        self.log_rows["est_obj_z_m"].append(float(est_obj_z_m))
        self.log_rows["pelvis_z_m"].append(float(pelvis_z_m))
        self.log_rows["nav_detouring"].append(1 if bool(getattr(self.runtime, "last_nav_detouring", False)) else 0)
        self.log_rows["nav_target_b"].append(np.asarray(getattr(self.runtime, "last_nav_target_b", np.zeros(2)), dtype=np.float32).reshape(2))
        self.log_rows["fusion_state"].append(str(fusion_state))
        self.log_rows["palm_span_m"].append(float(palm_span_m))
        self.log_rows["motor_temp_max_c"].append(float(lowstate.motor_temp_max_c))

    def save_run_npz(self, out_path: Path) -> Path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            str(out_path),
            t_s=np.asarray(self.log_rows["t_s"], dtype=np.float64),
            fsm_state=np.asarray(self.log_rows["fsm_state"]),
            q_sdk=np.asarray(self.log_rows["q_sdk"], dtype=np.float32),
            qd_sdk=np.asarray(self.log_rows["qd_sdk"], dtype=np.float32),
            q_cmd_sdk=np.asarray(self.log_rows["q_cmd_sdk"], dtype=np.float32),
            obj_pos_b=np.asarray(self.log_rows["obj_pos_b"], dtype=np.float32),
            goal_dist_xy_m=np.asarray(self.log_rows["goal_dist_xy_m"], dtype=np.float32),
            contact_intent=np.asarray(self.log_rows["contact_intent"], dtype=np.float32),
            compute_ms=np.asarray(self.log_rows["compute_ms"], dtype=np.float32),
            loop_total_ms=np.asarray(self.log_rows["loop_total_ms"], dtype=np.float32),
            read_ms=np.asarray(self.log_rows["read_ms"], dtype=np.float32),
            kin_vis_ms=np.asarray(self.log_rows["kin_vis_ms"], dtype=np.float32),
            vision_ms=np.asarray(self.log_rows["vision_ms"], dtype=np.float32),
            lowstate_age_ms=np.asarray(self.log_rows["lowstate_age_ms"], dtype=np.float32),
            known_obstacles=np.asarray(self.log_rows["known_obstacles"], dtype=np.int32),
            lift_stand_complete=np.asarray(self.log_rows["lift_stand_complete"], dtype=np.int8),
            lift_rise_steps=np.asarray(self.log_rows["lift_rise_steps"], dtype=np.int16),
            est_obj_z_m=np.asarray(self.log_rows["est_obj_z_m"], dtype=np.float32),
            pelvis_z_m=np.asarray(self.log_rows["pelvis_z_m"], dtype=np.float32),
            nav_detouring=np.asarray(self.log_rows["nav_detouring"], dtype=np.int8),
            nav_target_b=np.asarray(self.log_rows["nav_target_b"], dtype=np.float32),
            fusion_state=np.asarray(self.log_rows["fusion_state"]),
            palm_span_m=np.asarray(self.log_rows["palm_span_m"], dtype=np.float32),
            motor_temp_max_c=np.asarray(self.log_rows["motor_temp_max_c"], dtype=np.float32),
            fault_reason=np.asarray(self.fault_reason),
            planner_req=np.asarray(self.runtime.planner.req_count, dtype=np.int32),
            planner_delivered=np.asarray(self.runtime.planner.delivered_count, dtype=np.int32),
            tx_watchdog_trips=np.asarray(self.tx_watchdog_trips, dtype=np.int32),
            tx_write_failures=np.asarray(self.tx_write_failures, dtype=np.int32),
        )
        return out_path


def _poll_stdin_key_nonblocking() -> str:
    if sys.platform == "win32":
        try:
            import msvcrt

            if msvcrt.kbhit():
                ch = msvcrt.getwch()
                return "enter" if ch in ("\r", "\n") else ch
        except Exception:
            pass
        return ""
    try:
        r, _, _ = select.select([sys.stdin], [], [], 0.0)
        if r:
            ch = sys.stdin.read(1)
            return "enter" if ch in ("\r", "\n") else ch
    except Exception:
        pass
    return ""


class _NonBlockingKeyReader:
    """Instant single-key non-blocking keyboard reader (POSIX TTY `cbreak` + Windows console/pipe)."""

    def __init__(self) -> None:
        self._posix_fd: Optional[int] = None
        self._posix_old_attrs: Any = None
        self._win_queue: Optional[Any] = None
        self._win_lock = threading.Lock()
        self._win_thread: Optional[threading.Thread] = None

    def start(self) -> None:
        if sys.platform == "win32":
            try:
                is_tty = bool(sys.stdin is not None and sys.stdin.isatty())
            except Exception:
                is_tty = False
            if not is_tty and sys.stdin is not None:
                self._win_queue = deque(maxlen=64)

                def _pump() -> None:
                    while True:
                        try:
                            ch = sys.stdin.read(1)
                        except Exception:
                            break
                        if not ch:
                            break
                        with self._win_lock:
                            if self._win_queue is not None:
                                self._win_queue.append("enter" if ch in ("\r", "\n") else ch)

                self._win_thread = threading.Thread(target=_pump, name="stdin_pipe_reader", daemon=True)
                self._win_thread.start()
            return
        try:
            if sys.stdin is not None and sys.stdin.isatty():
                import termios
                import tty

                fd = sys.stdin.fileno()
                self._posix_old_attrs = termios.tcgetattr(fd)
                self._posix_fd = fd
                tty.setcbreak(fd)
        except Exception:
            self._posix_fd = None
            self._posix_old_attrs = None

    def poll(self) -> str:
        if self._win_queue is not None:
            with self._win_lock:
                if self._win_queue:
                    return str(self._win_queue.popleft())
            return ""
        return _poll_stdin_key_nonblocking()

    def restore(self) -> None:
        if self._posix_fd is not None and self._posix_old_attrs is not None:
            try:
                import termios

                termios.tcsetattr(self._posix_fd, termios.TCSADRAIN, self._posix_old_attrs)
            except Exception:
                pass
            self._posix_fd = None
            self._posix_old_attrs = None


def main() -> None:
    parser = argparse.ArgumentParser(description="Continuous 5_session Onboard Deployer for Unitree G1 EDU (v3.5b)")
    parser.add_argument("--config", type=str, default=str(_FUSION_ROOT / "sim2real" / "configs" / "g1edu_u2_v6_v35b.yaml"))
    parser.add_argument("--move_xy", type=float, nargs=2, default=None, help="Relative target offset (dx dy) in meters")
    parser.add_argument("--target_pos_w", type=float, nargs=3, default=None, help="Optional static target world XYZ")
    parser.add_argument("--target_yaw_deg", type=float, default=0.0)
    parser.add_argument("--enable_avoidance", action="store_true", help="Enable Stage B world-frame A* ESDF avoidance")
    parser.add_argument("--manual_start", action="store_true", help="Require explicit 'g' key in SEARCH_AND_STAND to start CARRY_ACTIVE")
    parser.add_argument("--auto_start_carry", action="store_true", help="Auto-start CARRY_ACTIVE after 1.5s box settle (overrides --manual_start/YAML)")
    parser.add_argument("--skip_mode_switch", action="store_true", help="Skip MotionSwitcherClient Debug-Mode check & mode_machine gate")
    parser.add_argument("--geofence_radius_m", type=float, default=None, help="Override LIO soft-stop geofence radius in meters (<=0 disables)")
    parser.add_argument("--max_move_dist_m", type=float, default=None, help="Override maximum allowed carry displacement in meters (<=0 disables)")
    parser.add_argument("--lowlevel_transport", type=str, choices=("dds", "udp"), default="dds", help="LowState/LowCmd transport")
    parser.add_argument("--dds_domain_id", type=int, default=None, help="Override DDS domain id (e.g. 1 for Sim2Sim, 0 for real G1)")
    parser.add_argument("--dds_interface", type=str, default=None, help="Override DDS NIC (e.g. lo for Sim2Sim, eth0 for real G1)")
    parser.add_argument("--udp_lowstate_port", type=int, default=28520, help="UDP LowState RX port (`--lowlevel_transport udp`)")
    parser.add_argument("--udp_lowcmd_port", type=int, default=28521, help="UDP LowCmd TX port (`--lowlevel_transport udp`)")
    parser.add_argument("--lio_port", type=int, default=None, help="Override FAST-LIO2 UDP RX port (default 28510)")
    parser.add_argument(
        "--lio_inverted_roll_pi",
        type=str,
        choices=("auto", "true", "false"),
        default="auto",
        help="Apply R_x(pi) inverted Mid-360S conjugation to native 68B GLIO packets (default: YAML config)",
    )
    parser.add_argument("--camera_source", type=str, choices=("shm", "orbbec", "none"), default="shm", help="Gemini 335 source")
    parser.add_argument("--shm_path", type=str, default=None, help="Override Gemini 335 SHM binary file path")
    parser.add_argument("--camera_serial", type=str, default=None, help="Optional Orbbec serial number (`--camera_source orbbec`)")
    parser.add_argument("--ddim_steps", type=int, default=None)
    parser.add_argument("--max_sim_sec", type=float, default=0.0, help="Sim2Sim only: auto-exit after N seconds (0=infinite for real robot)")
    parser.add_argument("--auto_enter_after_sec", type=float, default=-1.0, help="Sim2Sim only: auto-press Enter after N sec in PRE_HANGING")
    parser.add_argument("--no_exit_prompt", action="store_true", help="Sim2Sim only: skip Enter wait on exit (NEVER use on real robot!)")
    parser.add_argument("--log_dir", type=str, default=str(_FUSION_ROOT / "logs" / "sim2real"))
    args = parser.parse_args()

    cfg_raw = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    onnx_dir = _FUSION_ROOT / str(cfg_raw["models"]["onnx_dir"])
    tracker = OnnxTrackerBackend(
        onnx_dir / str(cfg_raw["models"]["tracker_onnx"]),
        onnx_dir / str(cfg_raw["models"]["tracker_meta"]),
    )
    ddim = int(cfg_raw["runtime"]["ddim_steps"]) if args.ddim_steps is None else int(args.ddim_steps)
    generator = OnnxGeneratorBackend(
        onnx_dir / str(cfg_raw["models"]["generator_obs_encoder_onnx"]),
        onnx_dir / str(cfg_raw["models"]["generator_denoiser_onnx"]),
        onnx_dir / str(cfg_raw["models"]["generator_meta"]),
        ddim_steps=ddim,
    )
    rt_cfg = OnboardRuntimeConfig(
        generator_call_interval=int(cfg_raw["runtime"]["generator_call_interval"]),
        detour_generator_call_interval=int(cfg_raw["runtime"]["detour_generator_call_interval"]),
        crossfade_steps=int(cfg_raw["runtime"]["crossfade_steps"]),
        cmd_lag_steps=int(cfg_raw["runtime"]["cmd_lag_steps"]),
        max_planner_delay_steps=int(cfg_raw["runtime"]["max_planner_delay_steps"]),
        canonicalize_box_c4=bool(cfg_raw["runtime"]["canonicalize_box_c4"]),
        enable_avoidance=bool(args.enable_avoidance or cfg_raw["runtime"]["enable_avoidance"]),
        rest_obj_z_m=float(cfg_raw["box_spec"]["rest_center_z_m"]),
        min_move_dist_m=float(cfg_raw["runtime"]["min_move_dist_m"]),
    )
    runtime = PolicyRuntime(tracker, generator, rt_cfg)
    s_raw = cfg_raw["safety"]
    safety = SafetyGuard(
        SafetyGuardConfig(
            max_roll_deg=float(s_raw["max_roll_deg"]),
            min_pitch_deg=float(s_raw["min_pitch_deg"]),
            max_pitch_deg=float(s_raw["max_pitch_deg"]),
            max_joint_vel_rad_s=float(s_raw["max_joint_vel_rad_s"]),
            lowstate_timeout_ms=float(s_raw["lowstate_timeout_ms"]),
            lowcmd_watchdog_timeout_ms=float(s_raw["lowcmd_watchdog_timeout_ms"]),
            joint_limit_margin_rad=float(s_raw["joint_limit_margin_rad"]),
            virtual_pd_headroom_rad=float(s_raw.get("virtual_pd_headroom_rad", 1.60)),
            max_q_target_step_rad=float(s_raw["max_q_target_step_rad"]),
            damping_kd_leg_waist=float(s_raw["damping_kd_min_leg_waist"]),
            damping_kd_arm=float(s_raw["damping_kd_min_arm"]),
            damping_kd_wrist=float(s_raw["damping_kd_min_wrist"]),
            motor_temp_hard_c=float(s_raw.get("motor_temp_hard_c", 95.0)),
            stall_track_err_rad=float(s_raw.get("stall_track_err_rad", 1.85)),
            stall_vel_thresh_rad_s=float(s_raw.get("stall_vel_thresh_rad_s", 0.25)),
            stall_max_steps=int(s_raw.get("stall_max_steps", 25)),
        )
    )
    move_xy = tuple(cfg_raw["runtime"]["default_move_xy"]) if args.move_xy is None else (float(args.move_xy[0]), float(args.move_xy[1]))
    max_move_dist_m = (
        float(cfg_raw["runtime"].get("max_move_dist_m", 2.50))
        if args.max_move_dist_m is None
        else float(args.max_move_dist_m)
    )
    if args.target_pos_w is None and max_move_dist_m > 0.0:
        req_dist = math.hypot(float(move_xy[0]), float(move_xy[1]))
        if req_dist > max_move_dist_m:
            raise ValueError(
                "Refusing --move_xy %s: norm %.2fm exceeds max_move_dist_m=%.2fm!"
                % (move_xy, req_dist, max_move_dist_m)
            )
    manual_start_flag = (
        False
        if args.auto_start_carry
        else (True if args.manual_start else bool(cfg_raw["runtime"].get("manual_start_carry", False)))
    )
    geofence_r = (
        float(s_raw.get("geofence_radius_m", 3.50))
        if args.geofence_radius_m is None
        else float(args.geofence_radius_m)
    )
    ws = cfg_raw["box_spec"]["safe_initial_workspace"]
    sess_cfg = SessionConfig(
        move_xy=(float(move_xy[0]), float(move_xy[1])),
        static_target_pos_w=(None if args.target_pos_w is None else tuple(float(v) for v in args.target_pos_w)),
        target_yaw_deg=float(args.target_yaw_deg),
        min_move_dist_m=float(cfg_raw["runtime"]["min_move_dist_m"]),
        max_move_dist_m=max_move_dist_m,
        manual_start_carry=manual_start_flag,
        require_ramp_complete_for_takeover=(args.auto_enter_after_sec < 0.0),
        takeover_max_tilt_deg=float(s_raw.get("takeover_max_tilt_deg", 15.0)),
        geofence_radius_m=geofence_r,
        motor_temp_warn_c=float(s_raw.get("motor_temp_warn_c", 75.0)),
        motor_temp_soft_c=float(s_raw.get("motor_temp_soft_c", 85.0)),
        prehang_ankle_kp=float(s_raw.get("prehang_ankle_kp", 75.0)),
        prehang_ankle_kd=float(s_raw.get("prehang_ankle_kd", 5.0)),
        prehang_knee_kp=float(s_raw.get("prehang_knee_kp", 175.0)),
        prehang_knee_kd=float(s_raw.get("prehang_knee_kd", 5.5)),
        prehang_waist_kp=float(s_raw.get("prehang_waist_kp", 200.0)),
        prehang_waist_kd=float(s_raw.get("prehang_waist_kd", 6.0)),
        prehang_ankle_pitch_bias_rad=float(s_raw.get("prehang_ankle_pitch_bias_rad", 0.035)),
        prehang_ankle_pitch_kp_imu=float(s_raw.get("prehang_ankle_pitch_kp_imu", 0.80)),
        prehang_ankle_pitch_kd_imu=float(s_raw.get("prehang_ankle_pitch_kd_imu", 0.12)),
        box_settle_sec=float(cfg_raw["runtime"]["box_settle_sec"]),
        box_settle_pos_tol_m=float(cfg_raw["runtime"]["box_settle_pos_tol_m"]),
        reanchor_move_thresh_m=float(cfg_raw["runtime"]["reanchor_move_thresh_m"]),
        reacquire_loss_frames=int(cfg_raw["runtime"]["reacquire_loss_frames"]),
        ground_max_tilt_deg=float(cfg_raw["sensors"]["gemini335"]["ground_verify_max_tilt_deg"]),
        ground_max_height_err_m=float(cfg_raw["sensors"]["gemini335"]["ground_verify_max_height_err_m"]),
        lio_timeout_ms=float(cfg_raw["sensors"]["mid360s"]["lio_timeout_ms"]),
        no_auto_damping=True,
        enable_avoidance=rt_cfg.enable_avoidance,
        rest_center_z_m=float(cfg_raw["box_spec"]["rest_center_z_m"]),
        x_range_m=(float(ws["x_range_m"][0]), max(float(ws["x_range_m"][1]), 1.55) if rt_cfg.enable_avoidance else float(ws["x_range_m"][1])),
        y_range_m=(
            (min(float(ws["y_range_m"][0]), -0.65), max(float(ws["y_range_m"][1]), 0.65))
            if rt_cfg.enable_avoidance
            else (float(ws["y_range_m"][0]), float(ws["y_range_m"][1]))
        ),
        z_abv_tol_m=float(ws["z_abv_tol_m"]),
        min_box_conf=(min(float(ws["min_confidence"]), 0.25) if rt_cfg.enable_avoidance else float(ws["min_confidence"])),
    )

    calib_path = _FUSION_ROOT / str(cfg_raw["sensors"]["gemini335"]["local_calib_yaml"])
    fsm = OnboardSessionFSM(
        runtime=runtime,
        safety=safety,
        fusion=BoxPoseFusionFSM(box_rest_z_m=sess_cfg.rest_center_z_m),
        kin_solver=G1NumpyKinematics(),
        cfg=sess_cfg,
        calib_path=calib_path,
    )
    dds_domain = int(cfg_raw["robot"]["dds_domain_id"]) if args.dds_domain_id is None else int(args.dds_domain_id)
    dds_nic = str(cfg_raw["robot"]["dds_interface"]) if args.dds_interface is None else str(args.dds_interface)
    bridge = UnitreeG1LowLevelBridge(
        dds_domain_id=dds_domain,
        dds_interface=dds_nic,
        lowcmd_tx_hz=float(s_raw["lowcmd_tx_hz"]),
        lowcmd_watchdog_timeout_ms=float(s_raw["lowcmd_watchdog_timeout_ms"]),
        damping_kd_sdk=safety.damping_kd_sdk,
        expected_mode_machine=int(cfg_raw["robot"]["expected_mode_machine"]),
        expected_mode_pr=int(cfg_raw["robot"]["expected_mode_pr"]),
        transport=args.lowlevel_transport,
        udp_lowstate_port=int(args.udp_lowstate_port),
        udp_lowcmd_port=int(args.udp_lowcmd_port),
    )
    lio_port = int(cfg_raw["sensors"]["mid360s"]["udp_port"]) if args.lio_port is None else int(args.lio_port)
    lio_inv = (
        bool(cfg_raw["sensors"]["mid360s"]["inverted_roll_pi"])
        if args.lio_inverted_roll_pi == "auto"
        else (args.lio_inverted_roll_pi == "true")
    )
    lio_rx = FastLioUdpReceiver(
        host=str(cfg_raw["sensors"]["mid360s"]["udp_host"]),
        port=lio_port,
        inverted_roll_pi=lio_inv,
    )
    cam_raw = cfg_raw["sensors"]["gemini335"]
    shm_path = str(cam_raw["shm_path"]) if args.shm_path is None else str(args.shm_path)
    cam_reader: Any = None
    orbbec_cfg: Optional[OrbbecCameraConfig] = None
    if args.camera_source == "shm":
        cam_reader = ShmGemini335Reader(shm_path)
    elif args.camera_source == "orbbec":
        # Read calibrated native D2C resolution from YAML (never hardcoded) & run in isolated child process (`P0-2`)!
        cam_w = int(cam_raw.get("orbbec_width", cam_raw.get("width", 848)))
        cam_h = int(cam_raw.get("orbbec_height", cam_raw.get("height", 480)))
        orbbec_cfg = OrbbecCameraConfig(
            width=cam_w,
            height=cam_h,
            fps=int(cam_raw["fps"]),
            serial_number=args.camera_serial,
            decode_color_bgr=bool(cam_raw["use_rgb_prior"]),
        )

    box_dims = tuple(float(v) for v in cfg_raw["box_spec"]["dims_xyz_m"])
    vision = GeminiLiveVisionAdapter(
        box_dims_xyz=(box_dims[0], box_dims[1], box_dims[2]),
        calib_rpy_deg=fsm._calib_rpy_deg,
        use_rgb_prior=bool(cam_raw["use_rgb_prior"]),
        ground_max_tilt_deg=sess_cfg.ground_max_tilt_deg,
        ground_max_height_err_m=sess_cfg.ground_max_height_err_m,
        reader=cam_reader,
        orbbec_cfg=orbbec_cfg,
        extract_obstacles=rt_cfg.enable_avoidance,
    )
    print(
        "[5_session] Ready (transport=%s domain=%d nic=%s, lio_port=%d inv_rx_pi=%s, avoidance=%s, manual_start=%s, cam=%s%s, ddim=%d, move_xy=%s, geofence=%.1fm). Connecting..."
        % (
            args.lowlevel_transport,
            dds_domain,
            dds_nic,
            lio_port,
            lio_inv,
            rt_cfg.enable_avoidance,
            sess_cfg.manual_start_carry,
            args.camera_source,
            ("(%dx%d@%d,proc)" % (orbbec_cfg.width, orbbec_cfg.height, orbbec_cfg.fps)) if orbbec_cfg is not None else "",
            ddim,
            sess_cfg.move_xy,
            sess_cfg.geofence_radius_m,
        ),
        flush=True,
    )
    bridge.connect_lowstate()
    if not args.skip_mode_switch:
        ok_dbg, dbg_msg = bridge.ensure_debug_mode(auto_release=True)
        print("[5_session] Debug mode check: ok=%s (%s)" % (ok_dbg, dbg_msg), flush=True)
        if not ok_dbg:
            raise RuntimeError("Refusing to start TX: failed to verify/enter G1 Debug Mode (%s)!" % dbg_msg)
    lio_rx.bind()

    # Wait for first valid LowState sample before engaging PRE_HANGING ramp (prevents cold-start q=0 jump!)
    print("[5_session] Waiting for first valid LowState frame...", flush=True)
    wait_t0 = time.monotonic()
    while True:
        ls0 = bridge.read_lowstate()
        if ls0.valid:
            if (not args.skip_mode_switch) and int(ls0.mode_machine) != int(bridge.expected_mode_machine):
                raise RuntimeError(
                    "LowState mode_machine=%d != expected %d (check G1 29-DoF / Debug Mode)! Refusing to start TX."
                    % (int(ls0.mode_machine), int(bridge.expected_mode_machine))
                )
            bridge.set_pure_damping(ls0.q_sdk)
            break
        if args.max_sim_sec > 0.0 and (time.monotonic() - wait_t0) > float(args.max_sim_sec):
            raise RuntimeError("Timed out waiting for initial LowState packet!")
        time.sleep(0.01)

    try:
        sys.setswitchinterval(0.001)
    except Exception:
        pass
    # Start isolated SHM vision process & flush startup GC BEFORE 100 Hz TX watchdog so neither stalls control loop!
    vision.start_async()
    gc.collect()
    gc_stats_start = [int(s["collections"]) for s in gc.get_stats()]
    bridge.start_tx()
    print(
        "[5_session] LowState synced (mode_machine=%d)! In PRE_HANGING (2.5s ramp).\n"
        "[5_session] Keys: <Enter>=stand-lock (after 2.5s ramp & upright) | c=ground-calib | %s | p/Space=pause/resume | o=DAMPING E-STOP"
        % (
            int(ls0.mode_machine),
            "g=start-carry (MANUAL)" if sess_cfg.manual_start_carry else "auto-carry after 1.5s box settle",
        ),
        flush=True,
    )

    key_reader = _NonBlockingKeyReader()
    key_reader.start()
    dt = 1.0 / float(cfg_raw["runtime"]["control_hz"])
    wd_limit_ms = float(s_raw["lowcmd_watchdog_timeout_ms"])
    next_t = time.monotonic()
    loop_t0 = next_t
    prev_iter_t: Optional[float] = None
    pose_hist = PoseHistoryBuffer(max_len=50, max_age_s=0.65)
    auto_entered = False
    last_printed_alert = ""
    try:
        while fsm.state not in ("DAMPING_HOLD", "DAMPING_FAULT"):
            iter_t0 = time.perf_counter()
            now_m = time.monotonic()
            if args.max_sim_sec > 0.0 and (now_m - loop_t0) >= float(args.max_sim_sec):
                fsm.fault_reason = "sim_max_sec_reached"
                break
            ls = bridge.read_lowstate()
            t_after_read = time.perf_counter()
            read_ms_now = (t_after_read - iter_t0) * 1000.0

            # Detect post-freeze (`SIGSTOP/SIGCONT`) or TX watchdog latch BEFORE computing/sending any `kp > 0` command!
            iter_gap_ms = 0.0 if prev_iter_t is None else ((iter_t0 - prev_iter_t) * 1000.0)
            prev_iter_t = iter_t0
            if bridge.watchdog_latched or iter_gap_ms > wd_limit_ms:
                wd_reason = (
                    "lowcmd_watchdog_latched"
                    if bridge.watchdog_latched
                    else ("control_loop_stall(%.1fms>%.1fms)" % (iter_gap_ms, wd_limit_ms))
                )
                bridge.latch_damping_fault(ls.q_sdk)
                fsm.state = "DAMPING_FAULT"
                fsm.fault_reason = wd_reason
                fsm.runtime.planner.cancel()
                d_res = fsm.safety.build_damping_result(ls.q_sdk, wd_reason)
                fsm._record(ls, d_res, np.zeros(3), 0.0, 0.0, iter_t0)
                if fsm.log_rows["loop_total_ms"]:
                    fsm.log_rows["loop_total_ms"][-1] = float(iter_gap_ms)
                break

            kin_now: OnboardKinematicsState = fsm.kin_solver.compute_state(ls.q_sdk, pelvis_quat_wxyz=ls.imu_quat_wxyz)
            T_W_torso, lio_age_ms = lio_rx.drain(
                imu_quat_wxyz=ls.imu_quat_wxyz,
                R_pelvis_torso=kin_now.torso_rot_pelvis,
                torso_z_fk_m=-float(kin_now.z_floor_in_g_torso),
            )
            now_wall_s = time.time()
            pose_hist.push(now_wall_s, T_W_torso)
            key = key_reader.poll()
            if (
                (not auto_entered)
                and args.auto_enter_after_sec >= 0.0
                and fsm.state == "PRE_HANGING"
                and (now_m - loop_t0) >= float(args.auto_enter_after_sec)
            ):
                key = "enter"
                auto_entered = True

            # Non-blocking isolated-process vision & async `c`-key calibration (`< 0.05 ms` in 50 Hz loop; ZERO GIL!)
            vision_det: Optional[BoxDetectionResult] = None
            has_new_vision = False
            ground_chk: Optional[Tuple[bool, float, float]] = None
            async_cal_res: Optional[Tuple[Any, ...]] = None
            vis_ms = 0.0
            t_vis_cap: Optional[np.ndarray] = None
            if fsm.state != "PRE_HANGING":
                if fsm.state == "GROUND_VERIFY":
                    v_mode = "ground"
                elif fsm.state == "CARRY_ACTIVE" and fsm.fusion.state == "BLIND_FK_LOCK":
                    # Blind chest-carry (`BLIND_FK_LOCK`): box blocks lower camera FOV and static obstacles are
                    # already mapped -> sleep vision worker to free an entire CPU core for 50 Hz Tracker!
                    v_mode = "idle"
                else:
                    v_mode = "detect"
                use_fusion_hint = fsm.state == "CARRY_ACTIVE"
                vision.submit_async_state(
                    kin_now,
                    mode=v_mode,
                    T_W_torso=T_W_torso,
                    reacquire_requested=fsm.reacquire_requested,
                    reacquire_blocked=fsm.reacquire_blocked,
                    hint_pos_b=(fsm.fusion._last_pos_b if use_fusion_hint else None),
                    hint_quat_b=(fsm.fusion._last_quat_b if use_fusion_hint else None),
                    t_wall_s=now_wall_s,
                )
                if fsm.state == "GROUND_VERIFY" and str(key).strip().lower() == "c":
                    vision.request_async_calibration()
                async_cal_res = vision.pop_async_calib_result()
                vision_det, has_new_vision, ground_chk, creaq, vis_ms, t_vis_cap = vision.pop_async_result()
                if has_new_vision and vision.last_res_frame_ts_s > 0.0:
                    t_vis_cap = pose_hist.lookup(vision.last_res_frame_ts_s, now_wall_s, fallback=t_vis_cap)
                if creaq:
                    fsm.reacquire_requested = False

            fsm._pending_read_ms = read_ms_now
            fsm._pending_kin_vis_ms = (time.perf_counter() - t_after_read) * 1000.0
            fsm._pending_vision_ms = vis_ms
            s_res = fsm.step(
                lowstate=ls,
                T_W_torso=T_W_torso,
                lio_age_ms=lio_age_ms,
                vision_det=vision_det,
                has_new_vision_frame=has_new_vision,
                key_pressed=key,
                ground_check_result=ground_chk,
                async_calib_result=async_cal_res,
                T_W_torso_vision=t_vis_cap,
                kin=kin_now,
            )
            if fsm.last_alert and fsm.last_alert != last_printed_alert:
                print("[5_session][%s] %s" % (fsm.state, fsm.last_alert), flush=True)
                last_printed_alert = fsm.last_alert
            if fsm.state in ("DAMPING_HOLD", "DAMPING_FAULT"):
                bridge.latch_damping_fault(ls.q_sdk)
            else:
                bridge.set_command(s_res.q_target_sdk, s_res.kp_sdk, s_res.kd_sdk)
            iter_ms = (time.perf_counter() - iter_t0) * 1000.0
            if fsm.log_rows["loop_total_ms"]:
                fsm.log_rows["loop_total_ms"][-1] = float(iter_ms)
            next_t += dt
            rem = next_t - time.monotonic()
            if rem > 0.0:
                time.sleep(rem)
            else:
                next_t = time.monotonic()
    finally:
        key_reader.restore()
        fsm.tx_watchdog_trips = int(bridge.watchdog_trips)
        fsm.tx_write_failures = int(bridge.write_failures)
        if args.no_exit_prompt:
            bridge.hold_damping_until_enter(fsm.fault_reason or fsm.state, wait_fn=lambda: time.sleep(0.05))
        else:
            bridge.hold_damping_until_enter(fsm.fault_reason or fsm.state)
        ts = time.strftime("%Y%m%d-%H%M%S")
        out_npz = Path(args.log_dir) / ("session_%s" % ts) / "run.npz"
        fsm.save_run_npz(out_npz)
        gc_stats_end = [int(s["collections"]) for s in gc.get_stats()]
        gc_delta = [gc_stats_end[i] - gc_stats_start[i] for i in range(min(len(gc_stats_end), len(gc_stats_start)))]
        print(
            "[5_session] Saved black-box log -> %s | GC collections (gen0/1/2)=%s" % (out_npz, gc_delta),
            flush=True,
        )
        bridge.close()
        vision.close()
        lio_rx.close()
        runtime.close()


if __name__ == "__main__":
    main()
