"""Zero-PyTorch Onboard Policy Runtime for Unitree G1 EDU (Python 3.8.10 + NumPy + ONNXRuntime / TRT 8.5.2).

Strictly enforces:
  - `INV-01`: Python 3.8.10 AST compatible (`from __future__ import annotations`, zero runtime `X | Y`).
  - `INV-05`: Never triggers damping on `is_latched` or soft faults; soft faults enter closed-loop `SAFE_STAND`.
  - `INV-07`: Single-thread `AsyncPlanner` with strict `can_request()` / `cancel()` mutual exclusion for TRT 8.5.2.
  - `INV-08`: Enforces minimum carry distance `>= 0.55 m` before starting autonomous carry.
  - `INV-10`: Dual-state `pause_to_stand(holding_box)`: empty-handed ramps all 29 joints + `contact=0`;
              carrying ramps ONLY legs+waist (SDK `0..14`) upright while locking arms (SDK `15..28`) + `contact=1.0`.
  - Stage A (`enable_avoidance=False`, open-space R1~R6) and Stage B (`enable_avoidance=True`, solid clutter B1~B3)
    share the exact same verified `v3.5` Tracker + `v3.5b` C2-Ori Generator + world-frame A* ESDF planner.
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

_FUSION_ROOT = Path(__file__).resolve().parents[2]
if str(_FUSION_ROOT) not in sys.path:
    sys.path.insert(0, str(_FUSION_ROOT))

from scripts.sim2real.export_onboard_onnx import _ddim_step_np, _ddim_timesteps_np  # noqa: E402
from scripts.sim2real.kinematics_np import (  # noqa: E402
    quat_mul_np,
    quat_normalize_np,
    quat_to_rotmat_np,
    rotmat_to_quat_np,
    subtract_frame_transforms_np,
    sugar_rot6d_from_quat_np,
)
from scripts.sim2real.obstacle_planner import (  # noqa: E402
    min_chord_gap_2d,
    min_point_gap_2d,
    plan_world_path_astar_esdf,
    sample_pure_pursuit_target,
    seg_point_dist_2d,
)


def _sanitize_rot6d_np(ori_6d: np.ndarray) -> np.ndarray:
    """Guard against degenerate all-zero / non-finite 6D rotations before ONNX obs_encoder (prevents NaN obs_tokens)."""
    arr = np.asarray(ori_6d, dtype=np.float32).copy()
    flat = arr.reshape(-1, 6)
    for idx in range(flat.shape[0]):
        v = flat[idx]
        c0 = np.array([v[0], v[2], v[4]], dtype=np.float64)
        c1 = np.array([v[1], v[3], v[5]], dtype=np.float64)
        if (not np.all(np.isfinite(v))) or float(np.linalg.norm(c0)) < 1e-4 or float(np.linalg.norm(c1)) < 1e-4:
            flat[idx] = np.array([1.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    return arr


def _quat_to_6d_col_np(q_wxyz: np.ndarray) -> np.ndarray:
    """Exact NumPy replica of `GeneratorWrapper.quat_to_6d_rotation_col` -> `[r00, r01, r10, r11, r20, r21]`."""
    q = np.asarray(q_wxyz, dtype=np.float64).reshape(4)
    n = float(np.linalg.norm(q))
    if n > 1e-8:
        q = q / n
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    r00 = 1.0 - 2.0 * (y * y + z * z)
    r10 = 2.0 * (x * y + z * w)
    r20 = 2.0 * (x * z - y * w)
    r01 = 2.0 * (x * y - z * w)
    r11 = 1.0 - 2.0 * (x * x + z * z)
    r21 = 2.0 * (y * z + x * w)
    return np.array([r00, r01, r10, r11, r20, r21], dtype=np.float32)


def _linear_interp_action_np(action_na: np.ndarray, downsample_rate: int = 5) -> np.ndarray:
    """Exact NumPy replica of `F.interpolate(..., mode='linear', align_corners=True)` on `(n_act, 36)`."""
    na = int(action_na.shape[0])
    out_len = (na - 1) * int(downsample_rate) + 1
    if na <= 1:
        return action_na.copy()
    x_old = np.linspace(0.0, 1.0, na, dtype=np.float64)
    x_new = np.linspace(0.0, 1.0, out_len, dtype=np.float64)
    out = np.empty((out_len, action_na.shape[1]), dtype=np.float32)
    for d in range(action_na.shape[1]):
        out[:, d] = np.interp(x_new, x_old, action_na[:, d]).astype(np.float32)
    return out


def _make_ort_session_options(intra_threads: int) -> Any:
    """Create low-jitter ORT SessionOptions with spin-waiting disabled (prevents 4-core CPU thrashing!)."""
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = max(1, int(intra_threads))
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    for k in ("session.intra_op.allow_spinning", "session.inter_op.allow_spinning"):
        try:
            so.add_session_config_entry(k, "0")
        except Exception:
            pass
    return so


class OnnxTrackerBackend:
    """50 Hz ONNXRuntime CPU Tracker (`~2.5 ms` on Orin NX, `~1.5 ms` single-thread zero-spin on x86)."""

    def __init__(self, onnx_path: Path, meta_path: Path, intra_threads: int = 1) -> None:
        import onnxruntime as ort

        self.meta: Dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))
        so = _make_ort_session_options(intra_threads)
        self.sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])

    def infer(self, obs_510: np.ndarray) -> np.ndarray:
        x = np.ascontiguousarray(obs_510, dtype=np.float32).reshape(1, 510)
        return self.sess.run(["action_29"], {"obs_510": x})[0].reshape(29)


class OnnxGeneratorBackend:
    """ONNXRuntime (or TRT-compatible) 2-stage DDIM Generator (`obs_encoder` + `denoiser` loop)."""

    def __init__(
        self,
        enc_path: Path,
        den_path: Path,
        meta_path: Path,
        *,
        ddim_steps: Optional[int] = None,
        intra_threads: int = 1,
        providers: Optional[List[str]] = None,
    ) -> None:
        import onnxruntime as ort

        self.meta: Dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))
        so = _make_ort_session_options(intra_threads)
        prov = ["CPUExecutionProvider"] if providers is None else list(providers)
        self.enc_sess = ort.InferenceSession(str(enc_path), sess_options=so, providers=prov)
        self.den_sess = ort.InferenceSession(str(den_path), sess_options=so, providers=prov)

        self.n_obs_steps = int(self.meta["n_obs_steps"])
        self.n_action_steps = int(self.meta["n_action_steps"])
        self.horizon = int(self.meta["horizon"])
        self.action_dim = int(self.meta["action_dim"])
        self.downsample_rate = int(self.meta["downsample_rate"])
        self.n_cond_tokens = int(self.meta["n_cond_tokens"])
        self.obs_part_length = [int(x) for x in self.meta["obs_part_length"]]
        self.use_target_ori = bool(self.meta.get("use_target_ori", True))
        self.c2_canonicalize_obj = bool(self.meta.get("c2_canonicalize_obj", True))
        self.c2_canonicalize_target = bool(self.meta.get("c2_canonicalize_target", True))

        sched = self.meta["scheduler"]
        self.num_train_timesteps = int(sched["num_train_timesteps"])
        self.prediction_type = str(sched["prediction_type"])
        self.clip_sample = bool(sched["clip_sample"])
        self.set_alpha_to_one = bool(sched["set_alpha_to_one"])
        self.steps_offset = int(sched["steps_offset"])
        self.timestep_spacing = str(sched["timestep_spacing"])
        self.alphas_cumprod = np.asarray(sched["alphas_cumprod"], dtype=np.float64)

        norm = self.meta["action_normalizer"]
        self.act_scale = np.asarray(norm["scale"], dtype=np.float32)
        self.act_offset = np.asarray(norm["offset"], dtype=np.float32)

        self.ddim_steps = int(self.meta["default_ddim_steps"]) if ddim_steps is None else max(1, int(ddim_steps))
        self.timesteps = _ddim_timesteps_np(
            self.num_train_timesteps,
            self.ddim_steps,
            timestep_spacing=self.timestep_spacing,
            steps_offset=self.steps_offset,
        )
        self.step_ratio = self.num_train_timesteps // self.ddim_steps

    def predict(
        self,
        *,
        obj_pos_b: np.ndarray,
        obj_ori_6d: np.ndarray,
        last_action: np.ndarray,
        target_obj_pos_b: np.ndarray,
        target_obj_ori_6d: np.ndarray,
        drop_last_action: bool = False,
        rng: Optional[np.random.Generator] = None,
        z0: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Run full DDIM sampling and return interpolated `(36, 36)` action chunk in IsaacLab BFS order."""
        op = np.ascontiguousarray(obj_pos_b, dtype=np.float32).reshape(1, self.n_obs_steps, 3)
        oo = _sanitize_rot6d_np(np.ascontiguousarray(obj_ori_6d, dtype=np.float32).reshape(1, self.n_obs_steps, 6))
        la = np.ascontiguousarray(last_action, dtype=np.float32).reshape(1, self.n_obs_steps, self.action_dim)
        tp = np.ascontiguousarray(target_obj_pos_b, dtype=np.float32).reshape(1, self.n_obs_steps, 3)
        to = _sanitize_rot6d_np(np.ascontiguousarray(target_obj_ori_6d, dtype=np.float32).reshape(1, self.n_obs_steps, 6))

        if self.c2_canonicalize_obj and float(oo[0, 0, 0]) < 0.0:
            oo = -oo
        if self.c2_canonicalize_target:
            dot_xy = float(np.sum(oo[0, 0, :4] * to[0, 0, :4]))
            if dot_xy < -10.0:
                to = -to

        cond = self.enc_sess.run(
            ["obs_tokens"],
            {
                "obj_pos_b": op,
                "obj_ori_b": oo,
                "last_action": la,
                "target_obj_pos_b": tp,
                "target_obj_ori_b": to,
            },
        )[0]

        attn_bias = np.zeros((1, 1, 1, self.n_cond_tokens + 1), dtype=np.float32)
        if drop_last_action and len(self.obs_part_length) >= 2:
            r0 = int(self.obs_part_length[0])
            r1 = r0 + int(self.obs_part_length[1])
            attn_bias[:, :, :, r0:r1] = -1.0e4

        if z0 is not None:
            traj = np.ascontiguousarray(z0, dtype=np.float32).reshape(1, self.horizon, self.action_dim).copy()
        else:
            r = np.random.default_rng() if rng is None else rng
            traj = r.normal(0.0, 1.0, size=(1, self.horizon, self.action_dim)).astype(np.float32)

        for t_val in self.timesteps:
            mo = self.den_sess.run(
                ["model_output"],
                {
                    "sample": traj,
                    "timestep": np.array([int(t_val)], dtype=np.int64),
                    "cond": cond,
                    "attn_bias": attn_bias,
                },
            )[0]
            prev_t = int(t_val) - self.step_ratio
            traj = _ddim_step_np(
                mo,
                int(t_val),
                prev_t,
                traj,
                self.alphas_cumprod,
                prediction_type=self.prediction_type,
                clip_sample=self.clip_sample,
                set_alpha_to_one=self.set_alpha_to_one,
            ).astype(np.float32)

        act_bfs = (traj[0] - self.act_offset[None, :]) / self.act_scale[None, :]
        act_tail = act_bfs[self.n_obs_steps - 1 :, :]
        return _linear_interp_action_np(act_tail, downsample_rate=self.downsample_rate)


@dataclass
class PlannerResult:
    trigger_step: int
    plan_bfs: np.ndarray
    elapsed_ms: float
    error: Optional[str] = None


class AsyncPlanner:
    """Single-thread mutually exclusive async planner (`INV-07`: strictly protects TRT 8.5.2 CUDA Context)."""

    def __init__(self, predict_fn: Callable[..., np.ndarray]) -> None:
        self._predict_fn = predict_fn
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sugar_planner")
        self._future: Optional[Future] = None
        self._trigger_step: int = -1
        self._submit_t0: float = 0.0
        self._generation: int = 0
        self._active_gen: int = 0
        self.req_count: int = 0
        self.delivered_count: int = 0
        self.last_worker_ms: float = 0.0
        self.last_error: Optional[str] = None

    def can_request(self) -> bool:
        """Return True ONLY when no worker job is currently executing (mandatory before `request()`!)."""
        return (self._future is None) or bool(self._future.done())

    def is_pending(self) -> bool:
        return (self._future is not None) and (not self._future.done())

    def pending_age_steps(self, current_step: int) -> int:
        if self._future is None or self._trigger_step < 0:
            return 0
        return max(0, int(current_step) - int(self._trigger_step))

    def pending_wall_ms(self) -> float:
        if self._future is None or self._submit_t0 <= 0.0:
            return 0.0
        return max(0.0, (time.perf_counter() - self._submit_t0) * 1000.0)

    def cancel(self) -> None:
        """Invalidate any in-flight plan so stale results are discarded on arrival without racing TRT context."""
        self._generation += 1
        if self._future is not None and self._future.done():
            self._future = None
            self._trigger_step = -1

    def request(self, trigger_step: int, kwargs: Dict[str, Any]) -> bool:
        if not self.can_request():
            return False
        if self._future is not None and self._future.done():
            self._future = None
        self._trigger_step = int(trigger_step)
        self._submit_t0 = time.perf_counter()
        self._active_gen = self._generation
        self.req_count += 1
        self._future = self._pool.submit(self._worker, dict(kwargs), self._submit_t0)
        return True

    def _worker(self, kwargs: Dict[str, Any], t0: float) -> Tuple[np.ndarray, float]:
        out = self._predict_fn(**kwargs)
        ms = (time.perf_counter() - t0) * 1000.0
        return out, ms

    def poll(self) -> Optional[PlannerResult]:
        if self._future is None or (not self._future.done()):
            return None
        fut = self._future
        trig = self._trigger_step
        gen = self._active_gen
        self._future = None
        self._trigger_step = -1
        try:
            plan_bfs, ms = fut.result()
            self.last_worker_ms = float(ms)
            if gen != self._generation:
                return None  # Cancelled while in flight; drop cleanly
            self.delivered_count += 1
            self.last_error = None
            return PlannerResult(trigger_step=trig, plan_bfs=plan_bfs, elapsed_ms=ms, error=None)
        except Exception as exc:
            self.last_error = str(exc)
            if gen != self._generation:
                return None
            return PlannerResult(trigger_step=trig, plan_bfs=np.zeros((1, 36), dtype=np.float32), elapsed_ms=0.0, error=str(exc))

    def close(self) -> None:
        self.cancel()
        self._pool.shutdown(wait=False)


@dataclass
class OnboardRuntimeConfig:
    generator_call_interval: int = 24
    detour_generator_call_interval: int = 12
    crossfade_steps: int = 8
    cmd_lag_steps: int = 5
    max_planner_delay_steps: int = 6
    canonicalize_box_c4: bool = True
    enable_avoidance: bool = False
    rest_obj_z_m: float = 0.14
    settle_latch_xy_thresh_m: float = 0.55
    settle_latch_frames: int = 10
    pause_vel_ramp_steps: int = 12
    pause_posture_ramp_steps: int = 40
    min_move_dist_m: float = 0.55


@dataclass
class RuntimeStepInput:
    q_sdk: np.ndarray                  # (29,) measured SDK joint positions
    qd_sdk: np.ndarray                 # (29,) measured SDK joint velocities
    base_ang_vel_b: np.ndarray         # (3,) pelvis IMU angular velocity
    project_gravity_b: np.ndarray      # (3,) pelvis projected gravity
    T_W_torso: np.ndarray              # (4, 4) 10Hz LIO torso pose in world W
    obj_pos_b: np.ndarray              # (3,) fused Tracker box position in torso_link
    obj_quat_b: np.ndarray             # (4,) fused Tracker box quat wxyz in torso_link
    gen_obj_pos_b: np.ndarray          # (3,) EMA-smoothed Generator box position
    gen_obj_quat_b: np.ndarray         # (4,) EMA-smoothed Generator box quat wxyz
    est_obj_z_m: float                 # Estimated box center height above floor
    est_obj_speed_mps: float           # Estimated world XY speed of box
    pelvis_z_m: float                  # FK pelvis height above floor
    max_ankle_z_m: float               # FK max ankle height above floor
    fusion_state: str                  # "VISION_TRACK" | "BLIND_FK_LOCK" | "RELEASE_HOLD"
    fresh_top_rect: bool = True
    obstacles_w: Optional[List[Tuple[float, float, float]]] = None


@dataclass
class RuntimeStepOutput:
    q_target_sdk: np.ndarray           # (29,) desired SDK PD targets
    kp_sdk: np.ndarray                 # (29,) SDK stiffness
    kd_sdk: np.ndarray                 # (29,) SDK damping
    contact_intent: float              # Generator contact channel [0, 1]
    is_latched: bool
    has_lifted_box: bool
    soft_fault: Optional[str]
    cmd_jump_rad: float
    goal_dist_xy_m: float


class PolicyRuntime:
    """Zero-PyTorch 50 Hz Onboard Tracker + Async Diffusion Generator + Dual-State Pause + Optional A* Avoidance."""

    def __init__(
        self,
        tracker: OnnxTrackerBackend,
        generator: OnnxGeneratorBackend,
        cfg: Optional[OnboardRuntimeConfig] = None,
        *,
        seed: int = 0,
    ) -> None:
        self.tracker = tracker
        self.generator = generator
        self.cfg = OnboardRuntimeConfig() if cfg is None else cfg
        self.rng = np.random.default_rng(int(seed))

        tmeta = tracker.meta
        self.bfs_to_pol = np.asarray(tmeta["bfs_to_pol"], dtype=np.int64)
        self.pol_to_bfs = np.asarray(tmeta["pol_to_bfs"], dtype=np.int64)
        self.sdk_to_pol = np.asarray(tmeta["sdk_to_pol"], dtype=np.int64)
        self.pol_to_sdk = np.asarray(tmeta["pol_to_sdk"], dtype=np.int64)
        self.default_q_pol = np.asarray(tmeta["default_joint_pos_pol"], dtype=np.float32)
        self.default_q_sdk = self.default_q_pol[self.pol_to_sdk].copy()
        self.default_q_bfs = self.default_q_pol[self.pol_to_bfs].copy()
        self.action_scale_pol = np.asarray(tmeta["action_scale_pol"], dtype=np.float32)
        self.kp_sdk = np.asarray(tmeta["kp_sdk"], dtype=np.float64)
        self.kd_sdk = np.asarray(tmeta["kd_sdk"], dtype=np.float64)

        # Indices in policy order belonging to SDK legs+waist (0..14) vs arms (15..28) (`INV-10`)
        sdk_arm_set = set(range(15, 29))
        self.arm_mask_pol = np.array([int(self.sdk_to_pol[i]) in sdk_arm_set for i in range(29)], dtype=bool)
        self.arm_mask_bfs = self.arm_mask_pol[self.bfs_to_pol].copy()

        self.planner = AsyncPlanner(self.generator.predict)
        self.reset_state()

    def reset_state(self) -> None:
        self.planner.cancel()
        self.step_count: int = 0
        self.target_pos_w = np.array([2.0, 0.0, self.cfg.rest_obj_z_m], dtype=np.float64)
        self.target_quat_w = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

        self.hist_ang_vel = np.zeros((5, 3), dtype=np.float32)
        self.hist_q_rel = np.zeros((5, 29), dtype=np.float32)
        self.hist_qd_rel = np.zeros((5, 29), dtype=np.float32)
        self.hist_actions = np.zeros((5, 29), dtype=np.float32)
        self.hist_proj_g = np.zeros((5, 3), dtype=np.float32)
        self.hist_proj_g[:, 2] = -1.0
        self.last_action_pol = np.zeros(29, dtype=np.float32)

        stand_bfs = self.build_stand_cmd_bfs(self.default_q_pol)
        self.cmd_exec_hist = np.repeat(stand_bfs[None, :], self.cfg.cmd_lag_steps, axis=0)
        self.current_cmd_36_bfs = stand_bfs.copy()
        self.current_cmd_36_pol = self._bfs_cmd_to_pol(stand_bfs)
        self.prev_exec_cmd_36_pol = self.current_cmd_36_pol.copy()
        self.gen_cmd_buffer_bfs = np.repeat(stand_bfs[None, :], 36, axis=0)
        self.gen_cmd_buffer_pol = np.repeat(self.current_cmd_36_pol[None, :], 36, axis=0)
        self.gen_plan_step: int = 0

        self.has_lifted_box: bool = False
        self._lift_stand_complete: bool = False
        self._lift_rise_steps: int = 0
        self._dropped_far_steps: int = 0
        self.max_obj_z_m: float = float(self.cfg.rest_obj_z_m)
        self.is_latched: bool = False
        self.settle_counter: int = 0
        self.c4_box_quat_mul: Optional[np.ndarray] = None
        self._c2_tgt_sign: float = 1.0
        self._carry_c2_latched: bool = False
        self._stage_done: bool = False
        self._stage_L_torso: float = 0.78

        # Dual-state pause buffers (`INV-10`)
        self.is_paused: bool = False
        self.pause_holding_box: bool = False
        self._pause_step: int = 0
        self._pause_start_cmd_bfs = stand_bfs.copy()
        self._pause_target_q_bfs = self.default_q_bfs.copy()

        # Optional Stage B world-frame A* avoidance state
        self._empty_grasp_face_k: Optional[int] = None
        self._empty_native_latch: bool = False
        self._empty_box_ref_w: Optional[np.ndarray] = None
        self._empty_box_yaw_ref_w: Optional[float] = None
        self._empty_box_move_streak: int = 0
        self._carry_nav_done: bool = False
        self._nav_phase: str = ""
        self._nav_path_w: Optional[np.ndarray] = None
        self._nav_goal_w: Optional[np.ndarray] = None
        self._nav_obs_count: int = 0
        self._nav_last_replan_step: int = -100
        self._active_empty_avoid_pose_b: Optional[Tuple[np.ndarray, np.ndarray]] = None
        self.last_nav_detouring: bool = False
        self.last_nav_target_b: np.ndarray = np.zeros(2, dtype=np.float32)

    def _bfs_cmd_to_pol(self, cmd_bfs: np.ndarray) -> np.ndarray:
        out = np.empty(36, dtype=np.float32)
        out[:29] = cmd_bfs[self.bfs_to_pol]
        out[29:] = cmd_bfs[29:]
        return out

    def build_stand_cmd_bfs(self, q_pol: Optional[np.ndarray] = None, contact: float = 0.0) -> np.ndarray:
        q_p = self.default_q_pol if q_pol is None else np.asarray(q_pol, dtype=np.float32).reshape(29)
        cmd = np.zeros(36, dtype=np.float32)
        cmd[:29] = q_p[self.pol_to_bfs]
        cmd[35] = float(contact)
        return cmd

    def build_walk_guide_cmd_bfs(self, q_pol: np.ndarray, dir_b_xy: np.ndarray) -> np.ndarray:
        """Initial 0.50 m/s forward walk guide matching `ISS-01` & Sim2Sim."""
        cmd = self.build_stand_cmd_bfs(q_pol, contact=0.0)
        d = np.asarray(dir_b_xy, dtype=np.float64).reshape(2)
        n = float(np.linalg.norm(d))
        u = (d / n) if n > 1e-4 else np.array([1.0, 0.0], dtype=np.float64)
        yaw_err = math.atan2(float(u[1]), float(u[0]))
        cmd[29] = float(0.50 * u[0])
        cmd[30] = float(0.50 * u[1])
        cmd[34] = float(max(-0.6, min(0.6, 0.8 * yaw_err)))
        return cmd

    def init_history_from_measurement(
        self,
        q_sdk: np.ndarray,
        qd_sdk: np.ndarray,
        base_ang_vel_b: np.ndarray,
        project_gravity_b: np.ndarray,
    ) -> None:
        q_pol = np.asarray(q_sdk, dtype=np.float32)[self.sdk_to_pol]
        qd_pol = np.asarray(qd_sdk, dtype=np.float32)[self.sdk_to_pol]
        self.hist_ang_vel[:] = np.asarray(base_ang_vel_b, dtype=np.float32).reshape(1, 3)
        self.hist_q_rel[:] = (q_pol - self.default_q_pol).reshape(1, 29)
        self.hist_qd_rel[:] = qd_pol.reshape(1, 29)
        self.hist_actions[:] = 0.0
        self.hist_proj_g[:] = np.asarray(project_gravity_b, dtype=np.float32).reshape(1, 3)
        self.last_action_pol[:] = 0.0
        stand = self.build_stand_cmd_bfs(self.default_q_pol, contact=0.0)
        self.cmd_exec_hist[:] = stand[None, :]
        self.current_cmd_36_bfs = stand.copy()
        self.current_cmd_36_pol = self._bfs_cmd_to_pol(stand)
        self.prev_exec_cmd_36_pol = self.current_cmd_36_pol.copy()

    def set_target_world(
        self,
        target_pos_w: Sequence[float] | np.ndarray,
        target_quat_w: Optional[Sequence[float] | np.ndarray] = None,
        *,
        box_pos_w: Optional[Sequence[float] | np.ndarray] = None,
    ) -> Tuple[bool, float]:
        """Set world target with `INV-08` `>= 0.55 m` net carry-distance safety check."""
        tp = np.asarray(target_pos_w, dtype=np.float64).reshape(3)
        tq = (
            np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
            if target_quat_w is None
            else quat_normalize_np(np.asarray(target_quat_w, dtype=np.float64).reshape(4))
        )
        gdist = 999.0
        if box_pos_w is not None:
            bp = np.asarray(box_pos_w, dtype=np.float64).reshape(3)
            gdist = float(np.linalg.norm(tp[:2] - bp[:2]))
            if gdist < float(self.cfg.min_move_dist_m):
                return False, gdist
        self.target_pos_w = tp.copy()
        self.target_quat_w = tq.copy()
        self._carry_c2_latched = False
        self._stage_done = False
        self._carry_nav_done = False
        self._nav_path_w = None
        self._lift_stand_complete = False
        self._lift_rise_steps = 0
        return True, gdist

    def pause_to_stand(self, holding_box: bool, q_hold_pol: Optional[np.ndarray] = None) -> None:
        """Dual-state pause (`INV-10`): empty-handed -> full default stand; carrying -> legs/waist upright, arms locked!"""
        self.planner.cancel()
        self.is_paused = True
        self.pause_holding_box = bool(holding_box)
        self._pause_step = 0
        self._pause_start_cmd_bfs = self.current_cmd_36_bfs.copy()
        if self.pause_holding_box:
            # Lock arms (SDK 15..28) at exact grasp posture; only bring legs+waist (SDK 0..14) to upright stand!
            q_ref_bfs = (
                self.current_cmd_36_bfs[:29].copy()
                if q_hold_pol is None
                else np.asarray(q_hold_pol, dtype=np.float32)[self.pol_to_bfs].copy()
            )
            tgt_bfs = self.default_q_bfs.copy()
            tgt_bfs[self.arm_mask_bfs] = q_ref_bfs[self.arm_mask_bfs]
            self._pause_target_q_bfs = tgt_bfs
        else:
            self._pause_target_q_bfs = self.default_q_bfs.copy()

    def resume_from_pause(self, *, holding_box: Optional[bool] = None) -> None:
        """Resume autonomous carry cleanly without dropping box or injecting zero-contact walk_guide (`INV-10`)."""
        self.planner.cancel()
        eff_hold = self.pause_holding_box if holding_box is None else bool(holding_box)
        self.is_paused = False
        self.is_latched = False
        self.settle_counter = 0
        self.has_lifted_box = bool(eff_hold or self.has_lifted_box)
        self._lift_stand_complete = bool(eff_hold)
        self._lift_rise_steps = 0
        self._nav_path_w = None
        self._carry_nav_done = False
        self._empty_native_latch = False
        # Force immediate replan on next step
        self.gen_plan_step = -999

    def _compute_pause_cmd_bfs(self) -> np.ndarray:
        s = self._pause_step
        self._pause_step += 1
        cmd = self._pause_start_cmd_bfs.copy()
        # 1. Ramp linear & angular base velocities to 0 over 12 steps
        v_alpha = max(0.0, 1.0 - float(s + 1) / float(max(1, self.cfg.pause_vel_ramp_steps)))
        cmd[29:35] = self._pause_start_cmd_bfs[29:35] * float(v_alpha)
        # 2. Smooth cosine ramp of joints to target posture over 40 steps
        p_t = min(1.0, float(s + 1) / float(max(1, self.cfg.pause_posture_ramp_steps)))
        p_alpha = 0.5 * (1.0 - math.cos(math.pi * p_t))
        cmd[:29] = (1.0 - p_alpha) * self._pause_start_cmd_bfs[:29] + p_alpha * self._pause_target_q_bfs
        # 3. Preserve `contact=1.0` when holding box (`INV-10`), `0.0` when empty-handed
        cmd[35] = 1.0 if self.pause_holding_box else 0.0
        return cmd.astype(np.float32)

    def _install_plan(self, pred_bfs: np.ndarray, delta_k: int = 0) -> None:
        pred = np.asarray(pred_bfs, dtype=np.float32).copy()
        dk = min(max(0, int(delta_k)), int(pred.shape[0]) - 1)
        if self.cfg.crossfade_steps > 0:
            s0 = min(max(0, int(self.step_count - self.gen_plan_step)), int(self.gen_cmd_buffer_bfs.shape[0]))
            old_tail = self.gen_cmd_buffer_bfs[s0 : s0 + self.cfg.crossfade_steps]
            k_fade = min(int(old_tail.shape[0]), int(pred.shape[0]) - dk)
            if k_fade > 0:
                alphas = (np.arange(1, k_fade + 1, dtype=np.float32) / float(k_fade + 1))[:, None]
                pred[dk : dk + k_fade, :35] = (1.0 - alphas) * old_tail[:k_fade, :35] + alphas * pred[dk : dk + k_fade, :35]
        self.gen_cmd_buffer_bfs = pred
        self.gen_cmd_buffer_pol = np.empty_like(pred)
        self.gen_cmd_buffer_pol[:, :29] = pred[:, self.bfs_to_pol]
        self.gen_cmd_buffer_pol[:, 29:] = pred[:, 29:]

    def _update_c4_canonicalization(self, obj_pos_b: np.ndarray, obj_quat_b: np.ndarray, in_grasp: bool) -> None:
        if not self.cfg.canonicalize_box_c4:
            self.c4_box_quat_mul = None
            return
        if in_grasp and self.c4_box_quat_mul is not None:
            return
        R_bo = quat_to_rotmat_np(obj_quat_b)
        best_dot = -1e9
        best_q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        u_approach = np.array([float(obj_pos_b[0]), float(obj_pos_b[1])], dtype=np.float64)
        un = float(np.linalg.norm(u_approach))
        u_approach = (u_approach / un) if un > 1e-4 else np.array([1.0, 0.0], dtype=np.float64)
        for k in range(4):
            ang = k * 0.5 * math.pi
            q_k = np.array([math.cos(0.5 * ang), 0.0, 0.0, math.sin(0.5 * ang)], dtype=np.float64)
            R_k = quat_to_rotmat_np(quat_normalize_np(quat_mul_np(obj_quat_b, q_k)))
            d = float(R_k[0, 0] * u_approach[0] + R_k[1, 0] * u_approach[1])
            if d > best_dot:
                best_dot = d
                best_q = q_k
        self.c4_box_quat_mul = best_q

    def _build_generator_inputs(
        self,
        inp: RuntimeStepInput,
        eff_obj_pos_b: np.ndarray,
        eff_obj_quat_b: np.ndarray,
    ) -> Tuple[Dict[str, Any], bool]:
        """Build Generator obs dict with C2 branch selection and optional Stage B A* obstacle avoidance."""
        torso_pos_w = inp.T_W_torso[:3, 3]
        torso_quat_w = rotmat_to_quat_np(inp.T_W_torso[:3, :3])
        tgt_q_w = (
            quat_normalize_np(quat_mul_np(self.target_quat_w, self.c4_box_quat_mul))
            if self.c4_box_quat_mul is not None
            else self.target_quat_w
        )
        t_pos_b, t_ori_b = subtract_frame_transforms_np(torso_pos_w, torso_quat_w, self.target_pos_w, tgt_q_w)
        obj_p_b = eff_obj_pos_b.copy()
        obj_q_b = eff_obj_quat_b.copy()

        obs_w = list(inp.obstacles_w) if (self.cfg.enable_avoidance and inp.obstacles_w) else []
        c_yaw = float(inp.T_W_torso[0, 0])
        s_yaw = float(inp.T_W_torso[1, 0])
        yn = max(math.hypot(c_yaw, s_yaw), 1e-8)
        c_yaw, s_yaw = c_yaw / yn, s_yaw / yn
        torso_yaw_w = math.atan2(s_yaw, c_yaw)
        p_rob_w = torso_pos_w[:2].copy()

        # C2 placement branch selection with world-frame obstacle penalty (invariant to squat pitch!)
        o6 = _quat_to_6d_col_np(obj_q_b)
        if self.generator.c2_canonicalize_obj and float(o6[0]) < 0.0:
            o6 = -o6
        t6 = _quat_to_6d_col_np(t_ori_b)
        u_box_xy = o6[[0, 2]].astype(np.float64)
        u_box_xy /= max(float(np.linalg.norm(u_box_xy)), 1e-6)
        u_tgt_raw = t6[[0, 2]].astype(np.float64)
        u_tgt_raw /= max(float(np.linalg.norm(u_tgt_raw)), 1e-6)
        tq_c = tgt_q_w
        cur_tyaw = math.atan2(
            2.0 * (tq_c[0] * tq_c[3] + tq_c[1] * tq_c[2]),
            1.0 - 2.0 * (tq_c[2] * tq_c[2] + tq_c[3] * tq_c[3]),
        )
        u_tgt_w_pos = np.array([math.cos(cur_tyaw), math.sin(cur_tyaw)], dtype=np.float64)

        def _c2_branch_obs_pen(u_cand_w: np.ndarray) -> float:
            if not obs_w:
                return 0.0
            sp43 = self.target_pos_w[:2] - 0.43 * u_cand_w
            sp70 = self.target_pos_w[:2] - 0.70 * u_cand_w
            pen = 0.0
            for ox, oy, rad in obs_w:
                d43 = math.hypot(float(sp43[0] - ox), float(sp43[1] - oy))
                d70 = math.hypot(float(sp70[0] - ox), float(sp70[1] - oy))
                d_s = seg_point_dist_2d(float(sp70[0]), float(sp70[1]), float(sp43[0]), float(sp43[1]), ox, oy)
                d_ch = seg_point_dist_2d(float(p_rob_w[0]), float(p_rob_w[1]), float(sp43[0]), float(sp43[1]), ox, oy)
                if d43 < rad + 0.36:
                    pen += 8.0 + 4.0 * ((rad + 0.36) - d43)
                else:
                    pen += max(0.0, (rad + 0.48) - d43) * 2.5
                pen += max(0.0, (rad + 0.46) - d_s) * 2.0 + max(0.0, (rad + 0.44) - d70) * 1.2
                if d_ch < rad + 0.35:
                    pen += 2.5 * ((rad + 0.35) - d_ch)
            return pen

        carry_ready = bool(
            self.has_lifted_box
            and (
                self._lift_stand_complete
                or (float(inp.pelvis_z_m) >= 0.68 and float(inp.est_obj_z_m) >= float(self.cfg.rest_obj_z_m) + 0.42)
            )
        )
        if carry_ready:
            self._lift_stand_complete = True
        if not carry_ready:
            self._carry_c2_latched = False
            self._stage_done = False
            self._carry_nav_done = False
            self._c2_tgt_sign = 1.0 if float(np.sum(o6[:4] * t6[:4])) >= 0.0 else -1.0
        elif not self._carry_c2_latched:
            v_travel = t_pos_b[:2].astype(np.float64)
            dist_tr = float(np.linalg.norm(v_travel))
            u_tr = v_travel / max(dist_tr, 1e-4)
            d_box_tgt0 = float(np.linalg.norm(t_pos_b[:2] - obj_p_b[:2]))
            w_tr = 0.78 if d_box_tgt0 >= 0.72 else 0.20
            base_score = float(np.dot(w_tr * u_tr + (1.0 - w_tr) * u_box_xy, u_tgt_raw))
            pen_diff = (_c2_branch_obs_pen(-u_tgt_w_pos) - _c2_branch_obs_pen(u_tgt_w_pos)) if obs_w else 0.0
            self._c2_tgt_sign = 1.0 if (base_score + pen_diff) >= 0.0 else -1.0
            self._carry_c2_latched = True

            # Pre-placement orientation staging gate (`policy_runner.py` L2122-2138):
            # On large target yaw rotations (e.g. `rot90`: 90-deg box -> 0-deg target), route onto the
            # target's approach runway (`0.68..0.88 m` behind target along `-u_tgt_xy`) so the Generator
            # turns smoothly onto target orientation BEFORE final placement (`c2_err < 10 deg`)!
            u_chosen = u_tgt_raw * float(self._c2_tgt_sign)
            t_al0 = float(np.dot(v_travel, u_chosen))
            t_la0 = float(np.linalg.norm(v_travel - t_al0 * u_chosen))
            cross0_deg = math.degrees(math.atan2(t_la0, max(t_al0, -2.0))) if dist_tr > 0.08 else 0.0
            stand_d0 = float(np.linalg.norm(v_travel - 0.43 * u_chosen))
            if (cross0_deg <= 25.0 and t_al0 >= 0.36) or stand_d0 < 0.16:
                self._stage_done = True
            else:
                self._stage_done = False
                if obs_w:
                    self._stage_L_torso = min(0.64, max(0.45, 0.85 * dist_tr))
                else:
                    ideal_L = min(0.88, max(0.68, 0.68 + 0.20 * ((cross0_deg - 45.0) / 45.0)))
                    self._stage_L_torso = min(ideal_L, max(0.43, 0.88 * dist_tr))
        elif obs_w and (not self._stage_done):
            # Dynamic C2 branch flip if newly confirmed obstacle blocks the chosen 0.43m placement standpoint
            if float(np.linalg.norm(t_pos_b[:2])) > 0.60:
                u_cur_w = u_tgt_w_pos * float(self._c2_tgt_sign)
                if _c2_branch_obs_pen(u_cur_w) >= 6.0 and _c2_branch_obs_pen(-u_cur_w) < 1.5:
                    self._c2_tgt_sign = -self._c2_tgt_sign
                    self._stage_L_torso = 0.62
                    self._carry_nav_done = False
                    self._nav_path_w = None

        if self._c2_tgt_sign < 0.0:
            t_ori_b = quat_normalize_np(quat_mul_np(t_ori_b, np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)))

        # Pre-placement orientation staging carrot (`policy_runner.py` L2155-2236)
        if self.generator.use_target_ori:
            t6_f = _quat_to_6d_col_np(t_ori_b)
            u_tgt_xy = t6_f[[0, 2]].astype(np.float64)
            u_tgt_xy /= max(float(np.linalg.norm(u_tgt_xy)), 1e-6)
            if not self.has_lifted_box:
                box_to_tgt0 = t_pos_b[:2].astype(np.float64) - obj_p_b[:2].astype(np.float64)
                d_bt0 = float(np.linalg.norm(box_to_tgt0))
                cos_al0 = max(-1.0, min(1.0, float(np.dot(u_box_xy, u_tgt_xy))))
                dpsi0_deg = math.degrees(math.acos(cos_al0))
                if d_bt0 < 0.52 and (dpsi0_deg > 18.0 or d_bt0 > 0.16):
                    t_pos_b = t_pos_b.copy()
                    t_pos_b[:2] = obj_p_b[:2] + 0.58 * u_tgt_xy
            elif carry_ready and (not self._stage_done):
                torso_to_tgt = t_pos_b[:2].astype(np.float64)
                dist_torso_tgt = float(np.linalg.norm(torso_to_tgt))
                t_along = float(np.dot(torso_to_tgt, u_tgt_xy))
                t_lat = float(np.linalg.norm(torso_to_tgt - t_along * u_tgt_xy))
                t_cross_deg = math.degrees(math.atan2(t_lat, max(t_along, -2.0))) if dist_torso_tgt > 0.08 else 0.0
                L_tor = min(float(self._stage_L_torso), max(0.43, 0.92 * dist_torso_tgt))
                torso_stage_delta = torso_to_tgt - L_tor * u_tgt_xy
                d_t_stage = float(np.linalg.norm(torso_stage_delta))
                if d_t_stage < 0.18 or (t_along > 0.48 and t_lat < 0.12 and t_cross_deg < 14.0):
                    self._stage_done = True
                else:
                    dir_stage = torso_stage_delta / max(d_t_stage, 1e-4)
                    box_to_tgt = t_pos_b[:2].astype(np.float64) - obj_p_b[:2].astype(np.float64)
                    w_st = (
                        min(1.0, max(0.0, (d_t_stage - 0.16) / 0.48))
                        if obs_w
                        else min(1.0, max(0.0, (d_t_stage - 0.15) / 0.18))
                    )
                    rem_len = (
                        min(1.10, max(0.48, d_t_stage + 0.22))
                        if obs_w
                        else max(0.56, d_t_stage + max(0.22, L_tor - 0.35))
                    )
                    carrot_delta = w_st * (rem_len * dir_stage) + (1.0 - w_st) * box_to_tgt
                    t_pos_b = t_pos_b.copy()
                    t_pos_b[:2] = obj_p_b[:2] + carrot_delta

                    w_ori = (
                        min(1.0, max(0.0, (d_t_stage - 0.45) / 0.42))
                        if obs_w
                        else min(1.0, max(0.0, (d_t_stage - 0.26) / 0.34))
                    )
                    if w_ori > 0.0:
                        u_blend = w_ori * dir_stage + (1.0 - w_ori) * u_tgt_xy
                        u_blend /= max(float(np.linalg.norm(u_blend)), 1e-6)
                        yaw_tgt = math.atan2(float(u_tgt_xy[1]), float(u_tgt_xy[0]))
                        yaw_bl = math.atan2(float(u_blend[1]), float(u_blend[0]))
                        dy_b = ((yaw_bl - yaw_tgt + math.pi) % (2.0 * math.pi)) - math.pi
                        dq_b = np.array([math.cos(0.5 * dy_b), 0.0, 0.0, math.sin(0.5 * dy_b)], dtype=np.float64)
                        t_ori_b = quat_normalize_np(quat_mul_np(dq_b, t_ori_b))

        # Optional Stage B world-frame A* ESDF + Pure-Pursuit avoidance
        self._active_empty_avoid_pose_b = None
        is_detouring = False
        if obs_w:
            if not self.has_lifted_box:
                bx, by = float(obj_p_b[0]), float(obj_p_b[1])
                d_box = math.hypot(bx, by)
                p_box_w = np.array([p_rob_w[0] + c_yaw * bx - s_yaw * by, p_rob_w[1] + s_yaw * bx + c_yaw * by])
                obs_ex = [(ox, oy, r) for ox, oy, r in obs_w if math.hypot(ox - p_box_w[0], oy - p_box_w[1]) >= 0.30]
                wp_empty = self._plan_empty_avoid_b(p_rob_w, c_yaw, s_yaw, torso_yaw_w, p_box_w, bx, by, d_box, inp.obj_quat_b, obs_ex, inp.fresh_top_rect)
                if wp_empty is not None:
                    is_detouring = True
                    u_av = wp_empty / max(float(np.linalg.norm(wp_empty)), 1e-4)
                    obj_p_b = obj_p_b.copy()
                    obj_p_b[:2] = 1.15 * u_av
                    t_pos_b = t_pos_b.copy()
                    t_pos_b[:2] = obj_p_b[:2] + 0.85 * u_av
                    yaw_av = math.atan2(float(u_av[1]), float(u_av[0]))
                    w0, x0, y0, z0 = [float(v) for v in obj_q_b]
                    yaw_o = math.atan2(2.0 * (w0 * z0 + x0 * y0), 1.0 - 2.0 * (y0 * y0 + z0 * z0))
                    dy_o = ((yaw_av - yaw_o + math.pi) % (2.0 * math.pi)) - math.pi
                    dq_o = np.array([math.cos(0.5 * dy_o), 0.0, 0.0, math.sin(0.5 * dy_o)], dtype=np.float64)
                    obj_q_b = quat_normalize_np(quat_mul_np(dq_o, obj_q_b))
                    self._active_empty_avoid_pose_b = (obj_p_b.copy(), sugar_rot6d_from_quat_np(obj_q_b))
                    wt, xt, yt, zt = [float(v) for v in t_ori_b]
                    yaw_t = math.atan2(2.0 * (wt * zt + xt * yt), 1.0 - 2.0 * (yt * yt + zt * zt))
                    dy_t = ((yaw_av - yaw_t + math.pi) % (2.0 * math.pi)) - math.pi
                    dq_t = np.array([math.cos(0.5 * dy_t), 0.0, 0.0, math.sin(0.5 * dy_t)], dtype=np.float64)
                    t_ori_b = quat_normalize_np(quat_mul_np(dq_t, t_ori_b))
            elif carry_ready:
                u_tgt_w = u_tgt_w_pos * float(self._c2_tgt_sign)
                wp_carry = self._plan_carry_avoid_b(p_rob_w, c_yaw, s_yaw, u_tgt_w, obs_w)
                if wp_carry is not None:
                    is_detouring = True
                    wp_b, rem_arc = wp_carry
                    u_av = wp_b / max(float(np.linalg.norm(wp_b)), 1e-4)
                    av_len = min(1.05, max(0.75, rem_arc + 0.25))
                    t_pos_b = t_pos_b.copy()
                    t_pos_b[:2] = obj_p_b[:2] + av_len * u_av
                    u_tgt_b = np.array([c_yaw * u_tgt_w[0] + s_yaw * u_tgt_w[1], -s_yaw * u_tgt_w[0] + c_yaw * u_tgt_w[1]])
                    w_tan = min(1.0, max(0.0, (rem_arc - 0.16) / 0.50))
                    u_bl = w_tan * u_av + (1.0 - w_tan) * u_tgt_b
                    u_bl /= max(float(np.linalg.norm(u_bl)), 1e-4)
                    t6_cur = _quat_to_6d_col_np(t_ori_b)
                    yaw_cur = math.atan2(float(t6_cur[2]), float(t6_cur[0]))
                    yaw_bl = math.atan2(float(u_bl[1]), float(u_bl[0]))
                    dy_av = ((yaw_bl - yaw_cur + math.pi) % (2.0 * math.pi)) - math.pi
                    dq_av = np.array([math.cos(0.5 * dy_av), 0.0, 0.0, math.sin(0.5 * dy_av)], dtype=np.float64)
                    t_ori_b = quat_normalize_np(quat_mul_np(dq_av, t_ori_b))

        o6_out = _quat_to_6d_col_np(obj_q_b)
        if self.generator.c2_canonicalize_obj and float(o6_out[0]) < 0.0:
            o6_out = -o6_out
        t6_out = _quat_to_6d_col_np(t_ori_b)

        self.last_nav_detouring = bool(is_detouring)
        self.last_nav_target_b = np.asarray(t_pos_b[:2], dtype=np.float32).copy()

        return (
            {
                "obj_pos_b": obj_p_b.astype(np.float32),
                "obj_ori_6d": o6_out.astype(np.float32),
                "last_action": self.cmd_exec_hist[0].astype(np.float32),
                "target_obj_pos_b": t_pos_b.astype(np.float32),
                "target_obj_ori_6d": t6_out.astype(np.float32),
            },
            is_detouring,
        )

    def _plan_empty_avoid_b(
        self,
        p_rob_w: np.ndarray,
        c_yaw: float,
        s_yaw: float,
        torso_yaw_w: float,
        p_box_w: np.ndarray,
        bx: float,
        by: float,
        d_box: float,
        raw_box_q_b: np.ndarray,
        obs_w: List[Tuple[float, float, float]],
        fresh_top_rect: bool,
    ) -> Optional[np.ndarray]:
        if not obs_w:
            return None
        if self._empty_box_ref_w is None:
            box_moved = True
        else:
            shift = float(np.linalg.norm(p_box_w - self._empty_box_ref_w))
            if self._empty_native_latch:
                thr = 0.16 if fresh_top_rect else 0.22
                self._empty_box_move_streak = (self._empty_box_move_streak + 1) if shift > thr else 0
                box_moved = self._empty_box_move_streak >= 4
            else:
                self._empty_box_move_streak = 0
                box_moved = shift > 0.22
        if box_moved:
            self._empty_box_ref_w = p_box_w.copy()
            self._empty_box_yaw_ref_w = None
            self._empty_native_latch = False
            self._empty_grasp_face_k = None
            if self._nav_phase == "empty":
                self._nav_path_w = None

        w, x, y, z = float(raw_box_q_b[0]), float(raw_box_q_b[1]), float(raw_box_q_b[2]), float(raw_box_q_b[3])
        meas_yaw_w = torso_yaw_w + math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        cos_head = bx / max(d_box, 1e-4)
        if self._empty_box_yaw_ref_w is None:
            self._empty_box_yaw_ref_w = meas_yaw_w
        elif fresh_top_rect and cos_head >= 0.80 and min_chord_gap_2d(p_rob_w, p_box_w, obs_w) >= 0.18:
            d_c4 = ((meas_yaw_w - self._empty_box_yaw_ref_w + 0.25 * math.pi) % (0.5 * math.pi)) - 0.25 * math.pi
            self._empty_box_yaw_ref_w += 0.20 * d_c4
        box_yaw_w = self._empty_box_yaw_ref_w
        normals_w = [np.array([math.cos(box_yaw_w + k * 0.5 * math.pi), math.sin(box_yaw_w + k * 0.5 * math.pi)]) for k in range(4)]
        u_b2r = (p_rob_w - p_box_w) / max(d_box, 1e-4)
        heading_ready = (cos_head >= 0.85) if d_box <= 0.88 else (cos_head >= 0.45)

        p_nat_w = p_box_w + 0.47 * u_b2r
        psq_nat_w = p_box_w + 0.58 * u_b2r
        p_front_w = p_box_w + 0.16 * u_b2r
        if self._empty_native_latch:
            ok = (
                min_chord_gap_2d(p_rob_w, p_front_w, obs_w) >= (0.12 if d_box <= 0.56 else 0.24)
                if d_box <= 0.58
                else (min_chord_gap_2d(p_rob_w, p_nat_w, obs_w) >= 0.35 and min_chord_gap_2d(p_rob_w, p_front_w, obs_w) >= 0.26)
            )
            if ok and (d_box > 0.88 or cos_head >= 0.72):
                return None
            self._empty_native_latch = False

        face_align = max(float(nk.dot(u_b2r)) for nk in normals_w)
        req_chord = 0.38 if d_box <= 1.25 else 0.54
        req_box_chord = 0.34 if d_box > 0.65 else 0.26
        if (
            face_align >= 0.78
            and min_point_gap_2d(p_nat_w, obs_w) >= 0.23
            and min_point_gap_2d(psq_nat_w, obs_w) >= 0.23
            and min_chord_gap_2d(p_rob_w, p_nat_w, obs_w) >= req_chord
            and min_chord_gap_2d(p_rob_w, p_front_w, obs_w) >= req_box_chord
        ):
            if heading_ready:
                self._empty_native_latch = True
                self._nav_path_w = None
                return None
            if d_box <= 0.88:
                self._nav_path_w = None
                return np.array([bx, by], dtype=np.float64)

        if d_box <= 0.65 and heading_ready and min_chord_gap_2d(p_rob_w, p_front_w, obs_w) >= (0.12 if d_box <= 0.56 else 0.22):
            self._empty_native_latch = True
            self._nav_path_w = None
            return None

        cooldown_ok = (self.step_count - self._nav_last_replan_step) >= 25
        need_replan = (self._nav_phase != "empty") or (
            (self._nav_path_w is None or self._nav_goal_w is None) and (self._nav_last_replan_step < 0 or cooldown_ok)
        )
        p_look_w = p_box_w
        rem_arc = d_box
        if not need_replan and self._nav_path_w is not None and self._nav_goal_w is not None:
            p_look_w, rem_arc, cte = sample_pure_pursuit_target(p_rob_w, self._nav_path_w, lookahead_m=0.62)
            obs_changed = (len(obs_w) != self._nav_obs_count) or (
                not self._path_remaining_clear_w(p_rob_w, self._nav_path_w, obs_w, min_req=0.32)
            )
            if cooldown_ok and (cte > 0.38 or obs_changed):
                need_replan = True

        if need_replan:
            best_score = 1e18
            best_path: Optional[np.ndarray] = None
            best_goal: Optional[np.ndarray] = None
            best_k: Optional[int] = None
            for pass_idx, (r_box_try, res_try, sw_try, psq_min_try, max_faces) in enumerate(
                ((0.40, 0.10, 0.85, 0.21, 3), (0.36, 0.08, 0.90, 0.18, 1))
            ):
                cand_faces = []
                for k, nk in enumerate(normals_w):
                    pk_w = p_box_w + 0.48 * nk
                    psq_w = p_box_w + 0.58 * nk
                    g_pk = min_point_gap_2d(pk_w, obs_w)
                    g_psq = min_point_gap_2d(psq_w, obs_w)
                    g_ch = min_chord_gap_2d(pk_w, p_box_w + 0.16 * nk, obs_w)
                    if g_pk < 0.23 or g_psq < psq_min_try or g_ch < 0.23:
                        continue
                    prox = sum(
                        max(0.0, (ro + 0.55) - math.hypot(float(psq_w[0] - ox), float(psq_w[1] - oy))) * 2.4
                        for ox, oy, ro in obs_w
                    )
                    hyst = -0.45 if (self._empty_grasp_face_k is not None and k == self._empty_grasp_face_k) else 0.0
                    v_pk = pk_w - p_rob_w
                    d_pk = max(float(np.linalg.norm(v_pk)), 1e-4)
                    turn_pen = 0.65 * (1.0 - (float(v_pk[0]) * c_yaw + float(v_pk[1]) * s_yaw) / d_pk)
                    heur = d_pk + turn_pen + prox + hyst
                    lb_score = d_pk + prox + hyst
                    cand_faces.append((heur, lb_score, prox, hyst, k, nk, pk_w, psq_w))
                cand_faces.sort(key=lambda item: item[0])
                cand_faces = cand_faces[:max_faces]
                for _, lb_score, prox, hyst, k, nk, pk_w, psq_w in cand_faces:
                    # Exact branch-and-bound pruning: A* cost >= Euclidean `d_pk`, so skip strictly dominated faces!
                    if best_path is not None and lb_score >= best_score:
                        continue
                    cost_k, path_k = plan_world_path_astar_esdf(
                        p_rob_w, pk_w, obs_w, r_hard=0.43, r_soft=0.61, soft_weight=sw_try, res=res_try, pad_m=1.25,
                        box_obstacle=(float(p_box_w[0]), float(p_box_w[1]), r_box_try),
                        box_keyhole_dir=(float(nk[0]), float(nk[1])), init_heading_xy=(c_yaw, s_yaw),
                        max_expansions=1200, max_time_ms=3.0,
                    )
                    if path_k is None or cost_k >= 1e8:
                        continue
                    if cost_k + prox + hyst < best_score:
                        best_score, best_path, best_goal, best_k = cost_k + prox + hyst, path_k, pk_w, k
                if best_path is not None:
                    break
            if best_path is None:
                _, best_path = plan_world_path_astar_esdf(
                    p_rob_w, p_box_w, obs_w, r_hard=0.41, r_soft=0.59, soft_weight=0.85, res=0.10, pad_m=1.25,
                    init_heading_xy=(c_yaw, s_yaw), max_expansions=1200, max_time_ms=3.0,
                )
                best_goal = p_box_w.copy()
            self._nav_phase = "empty"
            self._nav_obs_count = len(obs_w)
            self._nav_last_replan_step = self.step_count
            if best_path is None:
                return None if heading_ready else np.array([bx, by], dtype=np.float64)
            self._nav_path_w = best_path
            self._nav_goal_w = best_goal
            self._empty_grasp_face_k = best_k
            p_look_w, rem_arc, _ = sample_pure_pursuit_target(p_rob_w, self._nav_path_w, lookahead_m=0.62)
        elif self._nav_path_w is None:
            return None if heading_ready else np.array([bx, by], dtype=np.float64)

        dist_g = float(np.linalg.norm(p_rob_w - self._nav_goal_w)) if self._nav_goal_w is not None else rem_arc
        in_quad = True if self._empty_grasp_face_k is None else (float(normals_w[self._empty_grasp_face_k].dot(u_b2r)) >= 0.72)
        if (rem_arc <= 0.24 or dist_g <= 0.24) or (in_quad and (rem_arc <= 0.38 or dist_g <= 0.34)):
            if heading_ready and min_chord_gap_2d(p_rob_w, p_front_w, obs_w) >= (0.12 if d_box <= 0.56 else 0.24):
                self._empty_native_latch = True
                self._nav_path_w = None
                return None
            return np.array([bx, by], dtype=np.float64)

        dx_w = float(p_look_w[0] - p_rob_w[0])
        dy_w = float(p_look_w[1] - p_rob_w[1])
        return np.array([c_yaw * dx_w + s_yaw * dy_w, -s_yaw * dx_w + c_yaw * dy_w], dtype=np.float64)

    @staticmethod
    def _path_remaining_clear_w(
        rob_xy_w: np.ndarray,
        path_w: np.ndarray,
        obs_w: List[Tuple[float, float, float]],
        min_req: float,
    ) -> bool:
        if path_w.shape[0] <= 2 or not obs_w:
            return True
        diffs = path_w - rob_xy_w[None, :]
        idx_near = int(np.argmin(np.hypot(diffs[:, 0], diffs[:, 1])))
        sub = path_w[min(idx_near + 1, path_w.shape[0] - 1) : max(idx_near + 1, path_w.shape[0] - 2)]
        for pt in sub:
            if min_point_gap_2d(pt, obs_w) < min_req:
                return False
        return True

    def _plan_carry_avoid_b(
        self,
        p_rob_w: np.ndarray,
        c_yaw: float,
        s_yaw: float,
        u_tgt_w: np.ndarray,
        obs_w: List[Tuple[float, float, float]],
    ) -> Optional[Tuple[np.ndarray, float]]:
        p_tgt_w = self.target_pos_w[:2]
        p_stand_w = p_tgt_w - 0.43 * u_tgt_w
        p_runway_w = p_tgt_w - 0.66 * u_tgt_w
        p_goal_w = (
            p_runway_w
            if (min_point_gap_2d(p_runway_w, obs_w) >= 0.40 and min_chord_gap_2d(p_runway_w, p_stand_w, obs_w) >= 0.38)
            else p_stand_w
        )
        d_stand = float(np.linalg.norm(p_rob_w - p_stand_w))
        if self._carry_nav_done:
            req = 0.38 if d_stand > 0.45 else 0.30
            if d_stand > 0.34 and min_chord_gap_2d(p_rob_w, p_stand_w, obs_w) < req:
                self._carry_nav_done = False
                self._nav_path_w = None
            else:
                return None
        req_dir = 0.43 if d_stand <= 1.25 else 0.55
        if (
            min_chord_gap_2d(p_rob_w, p_goal_w, obs_w) >= req_dir
            and min_chord_gap_2d(p_rob_w, p_stand_w, obs_w) >= max(0.38, req_dir - 0.05)
            and min_chord_gap_2d(p_rob_w, p_tgt_w, obs_w) >= 0.32
        ):
            self._carry_nav_done = True
            self._nav_path_w = None
            return None

        cooldown_c = (self.step_count - self._nav_last_replan_step) >= 25
        need_replan = (
            (self._nav_phase != "carry")
            or (
                (self._nav_path_w is None or self._nav_goal_w is None)
                and (self._nav_last_replan_step < 0 or cooldown_c)
            )
            or (
                self._nav_goal_w is not None
                and cooldown_c
                and float(np.linalg.norm(p_goal_w - self._nav_goal_w)) > 0.14
            )
        )
        p_look_w = p_goal_w
        rem_arc = float(np.linalg.norm(p_goal_w - p_rob_w))
        if not need_replan and self._nav_path_w is not None:
            p_look_w, rem_arc, cte = sample_pure_pursuit_target(p_rob_w, self._nav_path_w, lookahead_m=0.68)
            if cooldown_c and (cte > 0.36 or (len(obs_w) != self._nav_obs_count)):
                need_replan = True
        if need_replan:
            _, path_c = plan_world_path_astar_esdf(
                p_rob_w, p_goal_w, obs_w, r_hard=0.435, r_soft=0.64, soft_weight=1.15, res=0.10, pad_m=1.25,
                init_heading_xy=(c_yaw, s_yaw), max_expansions=1200, max_time_ms=3.0,
            )
            if path_c is None:
                _, path_c = plan_world_path_astar_esdf(
                    p_rob_w, p_stand_w, obs_w, r_hard=0.39, r_soft=0.60, soft_weight=1.15, res=0.10, pad_m=1.25,
                    init_heading_xy=(c_yaw, s_yaw), max_expansions=1200, max_time_ms=3.0,
                )
            self._nav_phase = "carry"
            self._nav_obs_count = len(obs_w)
            self._nav_last_replan_step = self.step_count
            if path_c is None:
                return None
            self._nav_path_w = path_c
            self._nav_goal_w = p_goal_w.copy()
            p_look_w, rem_arc, _ = sample_pure_pursuit_target(p_rob_w, self._nav_path_w, lookahead_m=0.68)
        elif self._nav_path_w is None:
            return None

        dist_g = float(np.linalg.norm(p_rob_w - p_goal_w))
        if (rem_arc <= 0.24 or dist_g <= 0.24) and min_chord_gap_2d(p_rob_w, p_stand_w, obs_w) >= 0.34:
            self._carry_nav_done = True
            self._nav_path_w = None
            return None
        dx_w = float(p_look_w[0] - p_rob_w[0])
        dy_w = float(p_look_w[1] - p_rob_w[1])
        return np.array([c_yaw * dx_w + s_yaw * dy_w, -s_yaw * dx_w + c_yaw * dy_w], dtype=np.float64), float(rem_arc)

    def step(self, inp: RuntimeStepInput, *, active_carry: bool = True, sync_first_plan: bool = False) -> RuntimeStepOutput:
        """Advance 50 Hz onboard control by 1 tick (`20 ms`)."""
        q_pol = np.asarray(inp.q_sdk, dtype=np.float32)[self.sdk_to_pol]
        qd_pol = np.asarray(inp.qd_sdk, dtype=np.float32)[self.sdk_to_pol]
        soft_fault: Optional[str] = None

        # 1. Update rolling 5-step Tracker observation history
        self.hist_ang_vel[:-1] = self.hist_ang_vel[1:]
        self.hist_ang_vel[-1] = np.asarray(inp.base_ang_vel_b, dtype=np.float32).reshape(3)
        self.hist_q_rel[:-1] = self.hist_q_rel[1:]
        self.hist_q_rel[-1] = q_pol - self.default_q_pol
        self.hist_qd_rel[:-1] = self.hist_qd_rel[1:]
        self.hist_qd_rel[-1] = qd_pol
        self.hist_actions[:-1] = self.hist_actions[1:]
        self.hist_actions[-1] = self.last_action_pol
        self.hist_proj_g[:-1] = self.hist_proj_g[1:]
        self.hist_proj_g[-1] = np.asarray(inp.project_gravity_b, dtype=np.float32).reshape(3)

        # 2. Lift / settle status (strictly onboard estimates, zero GT).
        # Gate lift latch so a close-range bottom-FOV depth clip spike during empty-hand approach
        # (`VISION_TRACK` & `contact < 0.25`) CANNOT falsely switch into carry-to-target mode!
        in_grasp_contact = (inp.fusion_state == "BLIND_FK_LOCK") or (float(self.current_cmd_36_pol[35]) >= 0.25)
        if in_grasp_contact or self.has_lifted_box:
            self.max_obj_z_m = max(self.max_obj_z_m, float(inp.est_obj_z_m))
        if (in_grasp_contact and inp.est_obj_z_m > float(self.cfg.rest_obj_z_m) + 0.06) or (
            inp.est_obj_z_m > float(self.cfg.rest_obj_z_m) + 0.16
        ):
            self.has_lifted_box = True
        if not self.has_lifted_box:
            self._lift_stand_complete = False
            self._lift_rise_steps = 0
        elif not self._lift_stand_complete:
            self._lift_rise_steps += 1
            if (
                (float(inp.pelvis_z_m) >= 0.68 and float(inp.est_obj_z_m) >= float(self.cfg.rest_obj_z_m) + 0.42)
                or self._lift_rise_steps >= 75
            ):
                self._lift_stand_complete = True
        est_box_w = inp.T_W_torso[:3, :3] @ inp.obj_pos_b + inp.T_W_torso[:3, 3]
        goal_dist_xy = float(np.linalg.norm(est_box_w[:2] - self.target_pos_w[:2]))
        if (
            self.has_lifted_box
            and (not self.is_latched)
            and (inp.fusion_state != "BLIND_FK_LOCK")
            and (float(inp.est_obj_z_m) < float(self.cfg.rest_obj_z_m) + 0.08)
            and (goal_dist_xy > float(self.cfg.settle_latch_xy_thresh_m))
        ):
            self._dropped_far_steps += 1
            if self._dropped_far_steps >= 10:
                # Box slipped / phantom-lifted and is confirmed back on the floor far from target -> return to empty pickup!
                self.has_lifted_box = False
                self._lift_stand_complete = False
                self._lift_rise_steps = 0
                self._dropped_far_steps = 0
        else:
            self._dropped_far_steps = 0
        R_wb_est = inp.T_W_torso[:3, :3] @ quat_to_rotmat_np(inp.obj_quat_b)
        est_yaw_w = math.atan2(float(R_wb_est[1, 0]), float(R_wb_est[0, 0]))
        tq_w = self.target_quat_w
        tgt_yaw_w = math.atan2(
            2.0 * float(tq_w[0] * tq_w[3] + tq_w[1] * tq_w[2]),
            1.0 - 2.0 * float(tq_w[2] * tq_w[2] + tq_w[3] * tq_w[3]),
        )
        dy_c2 = ((tgt_yaw_w - est_yaw_w + math.pi) % (2.0 * math.pi)) - math.pi
        goal_c2_err_deg = abs(math.degrees(0.5 * math.atan2(math.sin(2.0 * dy_c2), math.cos(2.0 * dy_c2))))

        in_grasp = (
            self.has_lifted_box
            or (float(self.current_cmd_36_pol[35]) >= 0.2)
            or (inp.fusion_state == "BLIND_FK_LOCK")
            or (inp.pelvis_z_m < 0.66)
        )
        self._update_c4_canonicalization(inp.obj_pos_b, inp.obj_quat_b, in_grasp=in_grasp)
        trk_q_b = (
            quat_normalize_np(quat_mul_np(inp.obj_quat_b, self.c4_box_quat_mul))
            if self.c4_box_quat_mul is not None
            else inp.obj_quat_b
        )
        gen_q_b = (
            quat_normalize_np(quat_mul_np(inp.gen_obj_quat_b, self.c4_box_quat_mul))
            if self.c4_box_quat_mul is not None
            else inp.gen_obj_quat_b
        )

        # 3. High-level command selection: standing/paused vs autonomous async Generator
        if (not active_carry) or self.is_paused:
            if not self.is_paused:
                self.current_cmd_36_bfs = self.build_stand_cmd_bfs(self.default_q_pol, contact=0.0)
            else:
                self.current_cmd_36_bfs = self._compute_pause_cmd_bfs()
            self.current_cmd_36_pol = self._bfs_cmd_to_pol(self.current_cmd_36_bfs)
        else:
            # Check placement completion latch (`INV-05`: latches into 50Hz closed-loop standing, NEVER auto-damps!)
            # Exact parity with `policy_runner.py` L2729-2751 (onboard stereo speed tol `0.15 m/s`, `pelvis_z >= 0.58`,
            # `contact < 0.25`, `effective_lift`, and leaky counter decay; no raw C2 gate that can deadlock on 90-deg C4 box).
            effective_lift = self.max_obj_z_m > (float(self.cfg.rest_obj_z_m) + 0.15)
            cond_box = (
                (not self.is_latched)
                and self.has_lifted_box
                and effective_lift
                and (inp.est_obj_z_m < self.cfg.rest_obj_z_m + 0.06)
                and (inp.est_obj_speed_mps < 0.15)
                and (goal_dist_xy < self.cfg.settle_latch_xy_thresh_m)
            )
            cond_rel = float(self.current_cmd_36_pol[35]) < 0.25
            cond_rob = (inp.pelvis_z_m >= 0.58) and (inp.max_ankle_z_m < 0.09)
            if cond_box and cond_rel and cond_rob:
                self.settle_counter += 1
                if self.settle_counter >= int(self.cfg.settle_latch_frames):
                    self.is_latched = True
                    self.pause_to_stand(holding_box=False)
            elif cond_box:
                self.settle_counter = max(0, self.settle_counter - 1)
            else:
                self.settle_counter = 0

            if self.is_latched:
                self.current_cmd_36_bfs = self._compute_pause_cmd_bfs()
                self.current_cmd_36_pol = self._bfs_cmd_to_pol(self.current_cmd_36_bfs)
            else:
                # Poll async planner completion (`INV-07` & `INV-11`)
                res = self.planner.poll()
                if res is not None:
                    if res.error is not None:
                        soft_fault = "planner_error(%s)" % res.error
                    else:
                        delta_k = max(0, self.step_count - res.trigger_step)
                        self._install_plan(res.plan_bfs, delta_k=delta_k)
                        self.gen_plan_step = res.trigger_step
                elif (
                    self.planner.is_pending()
                    and self.planner.pending_age_steps(self.step_count) > self.cfg.max_planner_delay_steps
                    and self.planner.pending_wall_ms() > float(self.cfg.max_planner_delay_steps) * 18.0
                ):
                    soft_fault = "planner_timeout(%dsteps,%.0fms)" % (
                        self.planner.pending_age_steps(self.step_count),
                        self.planner.pending_wall_ms(),
                    )
                    self.planner.cancel()

                # Refresh navigation & `_active_empty_avoid_pose_b` at 50 Hz (`policy_runner.py` parity)
                # so Tracker's detour mask & native-grasp handoff never suffer 240 ms lag during turns!
                gen_kwargs_now, is_detour_now = self._build_generator_inputs(inp, inp.gen_obj_pos_b, gen_q_b)
                in_lift_rise = bool(self.has_lifted_box and (not self._lift_stand_complete))
                nav_active = (not in_lift_rise) and (
                    bool(is_detour_now) or (self._nav_path_w is not None) or (self._active_empty_avoid_pose_b is not None)
                )
                eff_interval = (
                    int(self.cfg.detour_generator_call_interval)
                    if nav_active
                    else int(self.cfg.generator_call_interval)
                )
                age = self.step_count - self.gen_plan_step
                if sync_first_plan and self.gen_plan_step < 0 and self.planner.can_request():
                    plan_bfs = self.generator.predict(rng=self.rng, **gen_kwargs_now)
                    self._install_plan(plan_bfs, delta_k=0)
                    self.gen_plan_step = self.step_count
                elif (self.gen_plan_step < 0 or age >= eff_interval) and self.planner.can_request():
                    gen_kwargs = dict(gen_kwargs_now)
                    gen_kwargs["rng"] = self.rng
                    self.planner.request(self.step_count, gen_kwargs)

                if self.gen_plan_step < 0:
                    self.current_cmd_36_bfs = self.build_stand_cmd_bfs(self.default_q_pol, contact=0.0)
                    self.current_cmd_36_pol = self._bfs_cmd_to_pol(self.current_cmd_36_bfs)
                else:
                    buf_idx = min(max(0, self.step_count - self.gen_plan_step), int(self.gen_cmd_buffer_bfs.shape[0]) - 1)
                    self.current_cmd_36_bfs = self.gen_cmd_buffer_bfs[buf_idx].copy()
                    self.current_cmd_36_pol = self.gen_cmd_buffer_pol[buf_idx].copy()

        # 4. Assemble 510-D Tracker observation vector (sync empty-hand detour mask if active)
        if (not active_carry) and (not self.pause_holding_box):
            # Empty-hand standing states (`GROUND_VERIFY`, `SEARCH_AND_STAND`, `SAFE_STAND`, empty `PAUSED_STAND`):
            # Feed the exact training neutral far-field anchor (`d_xy=0.85m >= d_out=0.85m`, `I_6d`) so `tracker.onnx`'s
            # `empty_obj_mask` outputs the exact neutral standing embedding (`alpha=1.0`) — NEVER `[0,0,0]` (phantom box
            # inside pelvis) and NEVER biased by an off-center box waiting for `'g'`!
            trk_obj_pos = np.array([0.85, 0.0, -0.55], dtype=np.float32)
            trk_obj_6d = np.array([1.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float32)
        else:
            trk_obj_pos = inp.obj_pos_b.astype(np.float32)
            trk_obj_6d = sugar_rot6d_from_quat_np(trk_q_b).astype(np.float32)
        if (
            active_carry
            and (not self.is_paused)
            and (not self.has_lifted_box)
            and (self._active_empty_avoid_pose_b is not None)
            and float(self.current_cmd_36_pol[35]) < 0.2
        ):
            trk_obj_pos = self._active_empty_avoid_pose_b[0].astype(np.float32)
            trk_obj_6d = self._active_empty_avoid_pose_b[1].astype(np.float32)

        obs_510 = np.concatenate(
            [
                self.current_cmd_36_pol.reshape(36),
                self.hist_ang_vel.reshape(15),
                self.hist_q_rel.reshape(145),
                self.hist_qd_rel.reshape(145),
                self.hist_actions.reshape(145),
                self.hist_proj_g.reshape(15),
                trk_obj_pos.reshape(3),
                trk_obj_6d.reshape(6),
            ],
            axis=0,
        ).astype(np.float32)

        # 5. 50 Hz ONNX Tracker inference -> 29-D SDK PD target
        raw_act_pol = self.tracker.infer(obs_510)
        self.last_action_pol = raw_act_pol.copy()
        q_target_pol = self.default_q_pol + raw_act_pol * self.action_scale_pol
        q_target_sdk = q_target_pol[self.pol_to_sdk].astype(np.float64)

        cmd_jump = float(np.linalg.norm(self.current_cmd_36_pol[:29] - self.prev_exec_cmd_36_pol[:29])) if self.step_count > 0 else 0.0
        self.prev_exec_cmd_36_pol = self.current_cmd_36_pol.copy()

        # Push executed command into lag FIFO (`t - 5` for Generator `last_action`)
        if self.cfg.cmd_lag_steps > 1:
            self.cmd_exec_hist[:-1] = self.cmd_exec_hist[1:]
        self.cmd_exec_hist[-1] = self.current_cmd_36_bfs
        self.step_count += 1

        return RuntimeStepOutput(
            q_target_sdk=q_target_sdk,
            kp_sdk=self.kp_sdk.copy(),
            kd_sdk=self.kd_sdk.copy(),
            contact_intent=float(self.current_cmd_36_pol[35]),
            is_latched=self.is_latched,
            has_lifted_box=self.has_lifted_box,
            soft_fault=soft_fault,
            cmd_jump_rad=cmd_jump,
            goal_dist_xy_m=goal_dist_xy,
        )

    def close(self) -> None:
        self.planner.close()
