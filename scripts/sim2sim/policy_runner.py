"""Zero-IsaacLab Policy & Physics Runner for Local MuJoCo Sim-to-Sim Deployment.

Supports:
1. Both checkpoint formats seamlessly:
   - SuperMimic fused checkpoints (`format="supermimic_sugar_v2"`, `policy_state_dict`)
   - Original SUGAR RSL-RL / BCPPO `demo_ckpts/<TASK>/tracker.pt` (`model_state_dict`, pure PyTorch)
2. Both Sim-to-Sim execution modes:
   - `replay`: Open-loop reference command playback from `data/<TASK>/data_xxx` (isolates low-level Tracker & PD physics)
   - `autonomous`: Closed-loop 10Hz `GeneratorWrapper` (`generator.ckpt`) + 50Hz `Tracker` (`tracker.pt`) + 500Hz MuJoCo
     (works with dataset trajectories OR completely standalone custom initial/target object poses + live mouse target dragging!)
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import math
from pathlib import Path
import sys
from typing import Any

import mujoco
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

_FUSION_ROOT = Path(__file__).resolve().parents[2]
_SUGAR_RL_SRC = _FUSION_ROOT / "source" / "sugar_rl"
_SUGAR_IL_SRC = _FUSION_ROOT / "source" / "sugar_il"
for _p in (_SUGAR_RL_SRC, _SUGAR_IL_SRC):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from sugar_rl.pickle_compat import load_pickle_compat  # noqa: E402
from sugar_rl.supermimic.hoi_task import HISTORY_LEN, TRACKER_OBS_DIM, TrackerHistoryState  # noqa: E402
from sugar_rl.supermimic.rotations import (  # noqa: E402
    quat_apply_inverse,
    quat_mul,
    quat_normalize,
    rotmat_to_quat,
    subtract_frame_transforms,
    sugar_rot6d_from_quat,
)
from sugar_rl.supermimic.trainer import load_supermimic_policy  # noqa: E402
from sugar_rl.supermimic.urdf_kinematics import (  # noqa: E402
    G1_29DOF_SDK_JOINT_NAMES,
    build_g1_actuator_params,
)

from .obstacle_planner import (  # noqa: E402
    min_chord_gap_2d,
    min_point_gap_2d,
    plan_world_path_astar_esdf,
    sample_pure_pursuit_target,
    seg_point_dist_2d,
)
from .scene_builder import (  # noqa: E402
    G1_ISAACLAB_BFS_JOINT_NAMES,
    Sim2SimTaskSpec,
    build_mujoco_scene_xml,
)
try:
    from scripts.sim2real.depth_box_perception import (  # noqa: E402
        BoxDetectionResult,
        DepthBoxEstimator,
        DepthIntrinsics,
    )
    from scripts.sim2real.gemini335_camera import (  # noqa: E402
        Gemini335NoiseConfig,
        meters_to_depth_y16_mm,
        simulate_gemini335_depth_noise,
        simulate_gemini335_rgb_noise,
    )
    from scripts.sim2real.kinematics_np import (  # noqa: E402
        G1NumpyKinematics,
        build_joint_permutation,
        make_se3,
        quat_to_rotmat_np,
        rotmat_to_quat_np as _np_rotmat_to_quat,
    )
    from scripts.sim2real.pose_fusion_fsm import BoxPoseFusionFSM  # noqa: E402
    _HAS_SIM2REAL = True
except ImportError:
    BoxDetectionResult = DepthBoxEstimator = DepthIntrinsics = None  # type: ignore[assignment]
    Gemini335NoiseConfig = meters_to_depth_y16_mm = simulate_gemini335_depth_noise = simulate_gemini335_rgb_noise = None  # type: ignore[assignment]
    G1NumpyKinematics = build_joint_permutation = make_se3 = None  # type: ignore[assignment]
    quat_to_rotmat_np = _np_rotmat_to_quat = BoxPoseFusionFSM = None  # type: ignore[assignment]
    _HAS_SIM2REAL = False


# -----------------------------------------------------------------------------
# Dual-Format Tracker Checkpoint Adapter (SuperMimic `.pt` + SUGAR `demo_ckpts`)
# -----------------------------------------------------------------------------

class _LegacyRslRlActorWrapper(nn.Module):
    """Pure-PyTorch inference wrapper for original SUGAR RSL-RL `demo_ckpts` (`model_state_dict`)."""

    def __init__(self, state_dict: dict[str, Tensor], obs_dim: int, action_dim: int) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim

        actor_w_keys = sorted(
            [k for k in state_dict.keys() if k.startswith("actor.") and k.endswith(".weight")],
            key=lambda x: int(x.split(".")[1]),
        )
        if not actor_w_keys:
            raise ValueError("Legacy RSL-RL checkpoint missing 'actor.*.weight' keys.")

        layers: list[nn.Module] = []
        for idx, w_key in enumerate(actor_w_keys):
            layer_idx = w_key.split(".")[1]
            b_key = f"actor.{layer_idx}.bias"
            w = state_dict[w_key]
            lin = nn.Linear(w.shape[1], w.shape[0])
            lin.weight.data.copy_(w)
            lin.bias.data.copy_(state_dict[b_key])
            layers.append(lin)
            if idx < len(actor_w_keys) - 1:
                layers.append(nn.ELU())
        self.actor = nn.Sequential(*layers)

        # Optional empirical normalizer compatibility
        self.has_norm = "actor_obs_normalizer._mean" in state_dict and "actor_obs_normalizer._std" in state_dict
        if self.has_norm:
            self.register_buffer("obs_mean", state_dict["actor_obs_normalizer._mean"].view(-1).float())
            self.register_buffer("obs_std", state_dict["actor_obs_normalizer._std"].view(-1).float().clamp_min(1e-6))

    @torch.no_grad()
    def act_inference(self, obs: Tensor) -> Tensor:
        x = (obs - self.obs_mean) / self.obs_std if self.has_norm else obs
        return self.actor(x)


@dataclass
class LoadedTrackerBundle:
    """Unified Tracker policy + exact joint ordering & actuator parameters."""

    policy: nn.Module
    ckpt_format: str               # "supermimic" | "rsl_rl_legacy"
    joint_names: list[str]         # 29 joint names in policy observation/action order
    default_joint_pos: Tensor      # (29,) in `joint_names` order
    action_scale: Tensor           # (29,) in `joint_names` order
    stiffness: Tensor              # (29,) in `joint_names` order
    damping: Tensor                # (29,) in `joint_names` order
    effort_limit: Tensor           # (29,) in `joint_names` order


def _infer_joint_order_from_default_pos(default_q: Tensor) -> list[str]:
    """Distinguish IsaacLab BFS vs Unitree SDK DFS joint order via `default_joint_pos` signature."""
    q_cpu = default_q.detach().cpu().float().view(29)
    bfs_q = build_g1_actuator_params(G1_ISAACLAB_BFS_JOINT_NAMES, device="cpu").default_joint_pos
    sdk_q = build_g1_actuator_params(G1_29DOF_SDK_JOINT_NAMES, device="cpu").default_joint_pos
    err_bfs = float((q_cpu - bfs_q).abs().max().item())
    err_sdk = float((q_cpu - sdk_q).abs().max().item())
    return list(G1_ISAACLAB_BFS_JOINT_NAMES) if err_bfs <= err_sdk else list(G1_29DOF_SDK_JOINT_NAMES)


def load_tracker_checkpoint(
    ckpt_path: str | Path,
    device: torch.device | str = "cuda",
) -> LoadedTrackerBundle:
    """Load either a SuperMimic `tracker.pt` or an original SUGAR `demo_ckpts` `tracker.pt`."""
    dev = torch.device(device)
    payload = torch.load(str(ckpt_path), map_location=dev, weights_only=False)
    if not isinstance(payload, dict):
        raise ValueError(f"Invalid checkpoint file (expected dict): {ckpt_path}")

    if "policy_state_dict" in payload:
        pol = load_supermimic_policy(ckpt_path, device=dev)
        if pol.obs_dim != TRACKER_OBS_DIM:
            raise ValueError(
                f"Checkpoint '{ckpt_path}' has obs_dim={pol.obs_dim} (likely a Stage 1 Refiner checkpoint of 890-D). "
                f"Sim-to-Sim requires a 510-D Stage 2 Tracker checkpoint (`tracker.pt`)."
            )
        j_names = getattr(pol, "joint_names", None)
        if not j_names or len(j_names) != 29:
            j_names = _infer_joint_order_from_default_pos(pol.default_joint_pos)
        act_params = build_g1_actuator_params(j_names, device=dev)
        return LoadedTrackerBundle(
            policy=pol,
            ckpt_format="supermimic",
            joint_names=list(j_names),
            default_joint_pos=pol.default_joint_pos.detach().clone().to(dev),
            action_scale=pol.action_scale.detach().clone().to(dev),
            stiffness=act_params.stiffness,
            damping=act_params.damping,
            effort_limit=act_params.effort_limit,
        )

    if "model_state_dict" in payload:
        sd = {k: v.to(dev) if isinstance(v, Tensor) else v for k, v in payload["model_state_dict"].items()}
        first_w = next(v for k, v in sorted(sd.items()) if k.startswith("actor.") and k.endswith(".weight"))
        obs_dim = int(first_w.shape[1])
        if obs_dim != TRACKER_OBS_DIM:
            raise ValueError(
                f"Legacy RSL-RL checkpoint '{ckpt_path}' has obs_dim={obs_dim}, expected {TRACKER_OBS_DIM} (`tracker.pt`)."
            )
        legacy_pol = _LegacyRslRlActorWrapper(sd, obs_dim=obs_dim, action_dim=29).to(dev)
        legacy_pol.eval()
        j_names = list(G1_ISAACLAB_BFS_JOINT_NAMES)
        act_params = build_g1_actuator_params(j_names, device=dev)
        return LoadedTrackerBundle(
            policy=legacy_pol,
            ckpt_format="rsl_rl_legacy",
            joint_names=j_names,
            default_joint_pos=act_params.default_joint_pos,
            action_scale=act_params.action_scale,
            stiffness=act_params.stiffness,
            damping=act_params.damping,
            effort_limit=act_params.effort_limit,
        )

    raise ValueError(
        f"Unrecognized Tracker checkpoint format in '{ckpt_path}' "
        f"(keys={list(payload.keys())[:8]})."
    )


# -----------------------------------------------------------------------------
# Reference Clip Loader (for `--mode replay` and optional `--motion_folder` init)
# -----------------------------------------------------------------------------

@dataclass
class MotionClipData:
    """Single 50Hz reference trajectory clip loaded from `data/<TASK>/data_xxx`."""

    clip_name: str
    length: int
    joint_pos_bfs: Tensor       # (T, 29) in IsaacLab BFS joint order
    joint_vel_bfs: Tensor       # (T, 29)
    root_pos_w: Tensor          # (T, 3) pelvis world pos
    root_quat_w: Tensor         # (T, 4) pelvis world quat (wxyz)
    root_lin_vel_w: Tensor      # (T, 3) pelvis world linear vel
    root_ang_vel_w: Tensor      # (T, 3) pelvis world angular vel
    obj_pos_w: Tensor           # (T, 3)
    obj_quat_w: Tensor          # (T, 4) wxyz
    obj_lin_vel_w: Tensor       # (T, 3)
    obj_ang_vel_w: Tensor       # (T, 3)
    contact_label: Tensor       # (T, 1) float in {0.0, 1.0}


def load_single_motion_clip(
    motion_folder: str | Path,
    motion_index: int = 0,
    device: torch.device | str = "cpu",
) -> MotionClipData:
    """Load one `data_xxx` clip from a SUGAR dataset folder (`data/<TASK>` or `rl_dataset`)."""
    folder = Path(motion_folder).resolve()
    if (folder / "robot_50hz.npz").exists():
        clip_dir = folder
    else:
        sub_dirs = sorted([d for d in folder.glob("data_*") if d.is_dir()])
        if not sub_dirs:
            raise FileNotFoundError(f"No 'data_*' trajectory folders found inside: {folder}")
        clip_dir = sub_dirs[int(motion_index) % len(sub_dirs)]

    with np.load(clip_dir / "robot_50hz.npz") as rob_npz:
        jp_np = np.asarray(rob_npz["joint_pos"], dtype=np.float32)
        jv_np = np.asarray(rob_npz["joint_vel"], dtype=np.float32)
        explicit_order = str(rob_npz["joint_order"].item()).lower() if "joint_order" in rob_npz.files else ""
        is_sdk_clip = (
            explicit_order == "sdk"
            or (
                explicit_order not in ("bfs", "sim", "isaac")
                and ((clip_dir / "clip_meta.json").is_file() or (clip_dir / "phase_meta_50hz.npz").is_file())
            )
        )
        if is_sdk_clip and jp_np.shape[-1] == 29:
            sdk_map = {n: idx for idx, n in enumerate(G1_29DOF_SDK_JOINT_NAMES)}
            sdk_to_bfs = [sdk_map[n] for n in G1_ISAACLAB_BFS_JOINT_NAMES]
            jp_np = jp_np[:, sdk_to_bfs]
            jv_np = jv_np[:, sdk_to_bfs]
        jpos = torch.as_tensor(jp_np, dtype=torch.float32, device=device)
        jvel = torch.as_tensor(jv_np, dtype=torch.float32, device=device)
        bpos = torch.as_tensor(rob_npz["body_pos_w"], dtype=torch.float32, device=device)
        bquat = torch.as_tensor(rob_npz["body_quat_w"], dtype=torch.float32, device=device)
        blin = torch.as_tensor(rob_npz["body_lin_vel_w"], dtype=torch.float32, device=device)
        bang = torch.as_tensor(rob_npz["body_ang_vel_w"], dtype=torch.float32, device=device)

    with open(clip_dir / "obj_motion_global_50hz.pkl", "rb") as f:
        obj_pkl = load_pickle_compat(f)

    contact_np = np.load(clip_dir / "contact_labels_50hz.npy")
    T = min(int(jpos.shape[0]), int(len(obj_pkl["obj_trans"])), int(len(contact_np)))

    obj_pos = torch.as_tensor(obj_pkl["obj_trans"][:T], dtype=torch.float32, device=device)
    obj_rot = torch.as_tensor(obj_pkl["obj_rot"][:T], dtype=torch.float32, device=device)
    obj_quat = quat_normalize(rotmat_to_quat(obj_rot))
    obj_lin = torch.as_tensor(obj_pkl["obj_lin_vel"][:T], dtype=torch.float32, device=device)
    obj_ang = torch.as_tensor(obj_pkl["obj_ang_vel"][:T], dtype=torch.float32, device=device)
    contact = torch.as_tensor(contact_np[:T], dtype=torch.float32, device=device).reshape(T, 1)

    # Index 0 of `body_*_w` is always `pelvis` in both 35-body raw and 14-body rollout datasets
    return MotionClipData(
        clip_name=clip_dir.name,
        length=T,
        joint_pos_bfs=jpos[:T],
        joint_vel_bfs=jvel[:T],
        root_pos_w=bpos[:T, 0],
        root_quat_w=quat_normalize(bquat[:T, 0]),
        root_lin_vel_w=blin[:T, 0],
        root_ang_vel_w=bang[:T, 0],
        obj_pos_w=obj_pos,
        obj_quat_w=obj_quat,
        obj_lin_vel_w=obj_lin,
        obj_ang_vel_w=obj_ang,
        contact_label=contact,
    )


# -----------------------------------------------------------------------------
# Main Closed-Loop MuJoCo Sim-to-Sim Runner
# -----------------------------------------------------------------------------

class MuJoCoSim2SimRunner:
    """50Hz Policy + 10Hz Diffusion Planner + 500Hz MuJoCo Physics Runner across all 6 SUGAR tasks."""

    def __init__(
        self,
        task_name: str,
        tracker_ckpt: str | Path,
        mode: str = "autonomous",
        generator_ckpt: str | Path | None = None,
        descriptions_dir: str | Path | None = None,
        motion_folder: str | Path | None = None,
        motion_index: int = 0,
        sim_dt: float = 0.002,
        control_dt: float = 0.02,
        generator_call_interval: int = 20,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        scene_xml_out: str | Path | None = None,
        cmd_lag_steps: int = 5,
        init_cmd_mode: str = "auto",
        start_blend_steps: int = 10,
        crossfade_steps: int = 4,
        enable_settle_latch: bool = True,
        settle_latch_xy_thresh: float = 0.55,
        settle_latch_frames: int = 10,
        latch_posture_ramp_steps: int = 40,
        enable_deadlock_escape: bool = True,
        canonicalize_box_c4: bool = False,
        canonicalize_box_upright: bool = False,
        guard_tracker_empty_obj_pos: bool = False,
        action_delay_steps: int = 0,
        action_delay_ms: float = 0.0,
        cam_delay_steps: int = 0,
        cam_zoh_period: int = 1,
        gen_async_delay_steps: int = 0,
        onboard_depth_sim: bool = False,
        lio_zoh_period: int = 5,
        depth_noise_scale: float = 1.0,
        use_rgb_prior: bool = True,
        clutter_sim: bool = False,
        action_ema_alpha: float = 1.0,
        substep_interp: bool = False,
        obj_mass_kg: float | None = None,
        obj_pos_noise_std: float = 0.0,
        obj_ori_noise_deg: float = 0.0,
        imu_ang_vel_noise_std: float = 0.0,
        seed: int | None = None,
        fast_render: bool = False,
        ddim_steps: int | None = None,
        async_gen_thread: bool = False,
        lock_target_to_ground: bool = False,
    ) -> None:
        if mode not in ("replay", "autonomous"):
            raise ValueError(f"Unsupported mode '{mode}'. Expected 'replay' or 'autonomous'.")
        if mode == "autonomous" and generator_ckpt is None:
            raise ValueError("`--generator_ckpt` is required when running in `--mode autonomous`.")
        if mode == "replay" and motion_folder is None:
            raise ValueError("`--motion_folder` is required when running in `--mode replay`.")
        if init_cmd_mode not in ("auto", "walk_guide", "zero_stand"):
            raise ValueError(
                f"Unsupported init_cmd_mode '{init_cmd_mode}'. Expected 'auto', 'walk_guide', or 'zero_stand'."
            )

        self.mode = mode
        self.device = torch.device(device)
        self.sim_dt = float(sim_dt)
        self.control_dt = float(control_dt)
        self.decimation = max(1, int(round(self.control_dt / self.sim_dt)))
        self.generator_call_interval = int(generator_call_interval)
        self.cmd_lag_steps = max(1, int(cmd_lag_steps))
        self.init_cmd_mode = str(init_cmd_mode)
        self.start_blend_steps = max(0, int(start_blend_steps))
        self.crossfade_steps = max(0, int(crossfade_steps))
        self.enable_settle_latch = bool(enable_settle_latch)
        self.settle_latch_xy_thresh = max(0.10, float(settle_latch_xy_thresh))
        self.settle_latch_frames = max(1, int(settle_latch_frames))
        self.latch_posture_ramp_steps = max(1, int(latch_posture_ramp_steps))
        self.enable_deadlock_escape = bool(enable_deadlock_escape)
        self.canonicalize_box_c4 = bool(canonicalize_box_c4)
        self.canonicalize_box_upright = bool(canonicalize_box_upright)
        self.guard_tracker_empty_obj_pos = bool(guard_tracker_empty_obj_pos)
        self._upright_sym_quat: Tensor | None = None
        self.action_delay_steps = max(0, int(action_delay_steps))
        self.action_delay_substeps = (
            max(0, int(round((float(action_delay_ms) * 1.0e-3) / self.sim_dt)))
            if float(action_delay_ms) > 0.0
            else 0
        )
        self.cam_delay_steps = max(0, int(cam_delay_steps))
        self.cam_zoh_period = max(1, int(cam_zoh_period))
        self.gen_async_delay_steps = max(0, int(gen_async_delay_steps))
        self.onboard_depth_sim = bool(onboard_depth_sim)
        self.lio_zoh_period = max(1, int(lio_zoh_period))
        self.depth_noise_scale = max(0.0, float(depth_noise_scale))
        self.use_rgb_prior = bool(use_rgb_prior)
        self.clutter_sim = bool(clutter_sim)
        self.action_ema_alpha = max(1e-3, min(1.0, float(action_ema_alpha)))
        self.substep_interp = bool(substep_interp)
        self.obj_mass_kg = float(obj_mass_kg) if obj_mass_kg is not None else None
        self.obj_pos_noise_std = max(0.0, float(obj_pos_noise_std))
        self.obj_ori_noise_deg = max(0.0, float(obj_ori_noise_deg))
        self.imu_ang_vel_noise_std = max(0.0, float(imu_ang_vel_noise_std))
        self.default_seed = seed
        self.active_seed: int | None = seed
        self.fast_render = bool(fast_render)
        self.async_gen_thread = bool(async_gen_thread)
        self.lock_target_to_ground = bool(lock_target_to_ground)
        self._gen_executor: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="gen_ddim")
            if (self.mode == "autonomous" and self.async_gen_thread)
            else None
        )
        self._async_gen_future: tuple[int, Future[Tensor]] | None = None

        # 1. Build task-aligned MuJoCo scene XML & compile MjModel / MjData
        self.xml_path, self.spec, self.asset_report = build_mujoco_scene_xml(
            task_name=task_name,
            descriptions_dir=descriptions_dir,
            sim_dt=self.sim_dt,
            output_xml_path=scene_xml_out,
            motion_folder=motion_folder,
            fast_render=self.fast_render,
            clutter_sim=self.clutter_sim,
        )
        self.mj_model = mujoco.MjModel.from_xml_path(str(self.xml_path))
        self.mj_data = mujoco.MjData(self.mj_model)

        # 2. Load Tracker policy & resolve exact 29-DoF joint bijection
        self.tracker = load_tracker_checkpoint(tracker_ckpt, device=self.device)
        self._setup_mujoco_indices()

        # 3. Optional dataset clip (used by `replay` and optional `autonomous` initial/target sampling)
        self.clip: MotionClipData | None = (
            load_single_motion_clip(motion_folder, motion_index=motion_index, device=self.device)
            if motion_folder is not None
            else None
        )

        # 4. Optional high-level Diffusion Generator (`sugar_il`)
        self.generator: Any = None
        self.downsample_rate: int = 5
        self.supports_stand_start: bool = False
        if self.mode == "autonomous":
            from sugar_il.wrapper.sugar_il_wrapper import DOWNSAMPLE_RATE, GeneratorObs, GeneratorWrapper

            self._GeneratorObs = GeneratorObs
            self.downsample_rate = int(DOWNSAMPLE_RATE)
            self.generator = GeneratorWrapper.load(str(generator_ckpt), device=str(self.device))
            if ddim_steps is not None and int(ddim_steps) > 0:
                self.generator.policy.num_inference_steps = int(ddim_steps)
            self.supports_stand_start = bool(getattr(self.generator.cfg, "supports_stand_start", False))
            n_obs = int(self.generator.n_obs_steps)
            n_act = int(self.generator.n_action_steps)
            obs_buf_len = (n_obs - 1) * self.downsample_rate + 1
            act_buf_len = (n_act - 1) * self.downsample_rate + 1
            if self.generator_call_interval > act_buf_len:
                self.generator_call_interval = act_buf_len

            self.gen_obs_buffer: dict[str, Tensor] = {
                "obj_pos_b": torch.zeros(1, obs_buf_len, 3, device=self.device),
                "obj_ori_b": torch.zeros(1, obs_buf_len, 4, device=self.device),
                "joint_pos": torch.zeros(1, obs_buf_len, 29, device=self.device),
                "project_gravity": torch.zeros(1, obs_buf_len, 3, device=self.device),
                "target_obj_pos_b": torch.zeros(1, obs_buf_len, 3, device=self.device),
                "target_obj_ori_b": torch.zeros(1, obs_buf_len, 4, device=self.device),
                "last_command": torch.zeros(1, obs_buf_len, 36, device=self.device),
            }
            self.gen_cmd_buffer = torch.zeros(1, act_buf_len, 36, device=self.device)
            self.gen_cmd_buffer_bfs = torch.zeros(1, act_buf_len, 36, device=self.device)

        # Runtime state buffers
        self.step_count: int = 0
        self.last_action = torch.zeros(1, 29, device=self.device)
        self.last_command = torch.zeros(1, 1, 36, device=self.device)
        self.cmd_exec_hist = torch.zeros(1, self.cmd_lag_steps, 36, device=self.device)
        self.current_cmd_36 = torch.zeros(1, 36, device=self.device)
        self.current_cmd_36_bfs = torch.zeros(1, 36, device=self.device)
        self.prev_exec_cmd_36 = torch.zeros(1, 36, device=self.device)
        self.history: TrackerHistoryState | None = None
        self.target_pos_w = torch.tensor([self.spec.default_target_pos], dtype=torch.float32, device=self.device)
        self.target_quat_w = torch.tensor([self.spec.default_target_quat], dtype=torch.float32, device=self.device)

        # Phase I state: steady-state placement latch, pre-latch KPI snapshot, deadlock escape, static C4
        self.rest_obj_z = (
            float(self.spec.default_obj_pos[2])
            if self.spec.task_name in ("CarryBox", "PushBox", "KickBox", "SitChair")
            else float(self.spec.default_half_extents[2])
        )
        self.has_lifted_box: bool = False
        self.max_obj_z: float = self.rest_obj_z
        self.settle_counter: int = 0
        self.is_latched: bool = False
        self.latch_step: int = -1
        self.latched_target_xy = torch.zeros(2, device=self.device)
        self.latched_target_yaw_rad: float = 0.0
        self.latched_goal_dist_xy: float = 0.0
        self._c2_tgt_sign: float = 0.0
        self._carry_c2_latched: bool = False
        self._latched_tgt_xy_chk: np.ndarray | None = None
        self._latched_tgt_yaw_chk: float = 0.0
        self._stage_done: bool = False
        self._stage_L_torso: float = 0.78
        self._near_target_pivot: bool = False
        self._pure_spin_0cm: bool = False
        self._c4_yaw_offset_rad: float | None = None
        self._world_obstacles: list[dict[str, Any]] = []
        self._next_obs_uid: int = 1
        self._avoid_latch: tuple[int, float] | None = None
        self._empty_grasp_face_k: int | None = None
        self._empty_native_latch: bool = False
        self._empty_box_ref_w: np.ndarray | None = None
        self._empty_box_yaw_ref_w: float | None = None
        self._empty_box_move_streak: int = 0
        self._carry_nav_done: bool = False
        self._nav_phase: str = ""
        self._nav_path_w: np.ndarray | None = None
        self._nav_goal_w: np.ndarray | None = None
        self._nav_obs_count: int = 0
        self._nav_last_replan_step: int = -100
        self._active_empty_avoid_pose_b: tuple[Tensor, Tensor] | None = None
        self.total_clutter_contacts: int = 0
        self.latched_q_pol = torch.zeros(1, 29, device=self.device)
        self.latched_q_bfs = torch.zeros(1, 29, device=self.device)
        self.latched_target_q_pol = torch.zeros(1, 29, device=self.device)
        self.latched_target_q_bfs = torch.zeros(1, 29, device=self.device)
        self.latched_start_cmd_bfs = torch.zeros(1, 36, device=self.device)
        self.gen_plan_step: int = 0
        self._replanned_prev_step: bool = False
        self.deadlock_counter: int = 0
        self.deadlock_escapes: int = 0
        self._snap_settle_counter: int = 0
        self.first_settle_step: int = -1
        self.placement_err_xy_at_settle: float = float("nan")
        self.c4_box_quat_mul: Tensor | None = None
        self.last_cmd_jump_rad: float = 0.0
        self._action_delay_queue: list[np.ndarray] = []
        self._action_delay_seeded: bool = False
        self._substep_q_delay_queue: list[np.ndarray] = []
        self._cam_obs_queue: list[tuple[Tensor, Tensor, Tensor]] = []
        self._latched_cam_obs: tuple[Tensor, Tensor, Tensor] | None = None
        self._ema_action_np: np.ndarray | None = None
        self._prev_q_target_np: np.ndarray | None = None
        self._obs_noise_rng = np.random.default_rng(0)
        self._cur_obs_st: dict[str, Tensor] | None = None
        self.is_safe_standing: bool = False
        self._pending_async_gen: tuple[int, int, Tensor] | None = None  # (trigger_step, ready_step, raw_pred_bfs)
        self._empty_ref_obj_xy: np.ndarray | None = None
        self._empty_ref_obj_yaw_deg: float = 0.0
        self._pending_drop_last_action: bool = False
        self._last_drop_step: int = -100
        self._last_async_deliver_step: int = -100

        # Calibrated G1 EDU 35-deg bracket + Orbbec Gemini 335 848x480@30fps D2C RGB-D + palm FK + 10Hz LIO ZOH
        self._d435_renderer: mujoco.Renderer | None = None
        self._d435_scene_opt: mujoco.MjvOption | None = None
        self._rgbd_rgb_buf: np.ndarray | None = None
        self._rgbd_z_buf: np.ndarray | None = None
        self._cam_noise_cfg = Gemini335NoiseConfig() if _HAS_SIM2REAL else None
        self._cam_noise_rng = np.random.default_rng(1337)
        self._onboard_cam_name: str = "gemini335_d2c"
        self._d435_intr = None
        self._kin_np = None
        self._pol_to_sdk_np = None
        self._depth_estimator = None
        self._fusion_fsm = None
        self._depth_det_queue: list = []
        self._latched_lio_anchor: tuple[Tensor, Tensor, np.ndarray] | None = None
        self.last_fusion_state: str = "ONBOARD_INIT" if self.onboard_depth_sim else "GT"
        self.last_vision_pos_err_m: float = 0.0
        self.last_vision_ori_err_c2_deg: float = 0.0
        if self.onboard_depth_sim:
            if not _HAS_SIM2REAL:
                raise RuntimeError("`onboard_depth_sim=True` requires optional `scripts.sim2real` perception package.")
            # In fast_render GUI mode, use exact 0.5x pixel-center-scaled 424x240 Gemini 335 D2C viewport
            # (identical 85.36°x55.10° frustum & T_torso_color extrinsic, 4x faster OpenGL glReadPixels on CPU/iGPU!)
            full_intr = DepthIntrinsics.gemini335_d2c_848x480()
            self._d435_intr = full_intr.scaled(0.5) if self.fast_render else full_intr
            self._kin_np = G1NumpyKinematics()
            self._pol_to_sdk_np = build_joint_permutation(self.tracker.joint_names, G1_29DOF_SDK_JOINT_NAMES)
            box_dims = tuple(2.0 * float(h) for h in self.spec.default_half_extents)
            self._depth_estimator = DepthBoxEstimator(box_dims_xyz=box_dims, stride=(3 if self.fast_render else None))
            self._fusion_fsm = BoxPoseFusionFSM(box_rest_z_m=self.rest_obj_z, fk_entry_dist_m=0.38)
            self._init_d435_depth_renderer()

    def _setup_mujoco_indices(self) -> None:
        """Build exact index permutations between MuJoCo qpos/qvel/ctrl and Policy 29-DoF joint order."""
        self.pelvis_body_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self.torso_body_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        self.obj_body_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "obj")
        self.target_body_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "target_vis")
        self.left_ankle_body_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
        self.right_ankle_body_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")
        self.target_mocap_id = int(self.mj_model.body_mocapid[self.target_body_id])

        if min(self.pelvis_body_id, self.torso_body_id, self.obj_body_id) < 0:
            raise RuntimeError("MuJoCo model missing required bodies ('pelvis', 'torso_link', 'obj').")

        pelvis_jnt_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_JOINT, "pelvis_freejoint")
        obj_jnt_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_JOINT, "obj_freejoint")
        self.pelvis_qpos_adr = int(self.mj_model.jnt_qposadr[pelvis_jnt_id])  # 0
        self.pelvis_dof_adr = int(self.mj_model.jnt_dofadr[pelvis_jnt_id])    # 0
        self.obj_qpos_adr = int(self.mj_model.jnt_qposadr[obj_jnt_id])        # 36
        self.obj_dof_adr = int(self.mj_model.jnt_dofadr[obj_jnt_id])          # 35

        # For each of the 29 policy joints, find its exact qpos, qvel, and actuator index in MuJoCo
        qpos_adrs, dof_adrs, ctrl_ids = [], [], []
        for j_name in self.tracker.joint_names:
            jid = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_JOINT, j_name)
            aid = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_ACTUATOR, j_name)
            if jid < 0 or aid < 0:
                raise RuntimeError(f"Joint or motor '{j_name}' not found in MuJoCo model!")
            qpos_adrs.append(int(self.mj_model.jnt_qposadr[jid]))
            dof_adrs.append(int(self.mj_model.jnt_dofadr[jid]))
            ctrl_ids.append(int(aid))

        self.pol_qpos_adrs = np.asarray(qpos_adrs, dtype=np.int64)
        self.pol_dof_adrs = np.asarray(dof_adrs, dtype=np.int64)
        self.pol_ctrl_ids = np.asarray(ctrl_ids, dtype=np.int64)

        # Permutation from IsaacLab BFS dataset joint order -> Policy joint order
        bfs_name_to_idx = {n: i for i, n in enumerate(G1_ISAACLAB_BFS_JOINT_NAMES)}
        self.bfs_to_pol_idx = torch.tensor(
            [bfs_name_to_idx[n] for n in self.tracker.joint_names],
            dtype=torch.long,
            device=self.device,
        )
        self.pol_to_bfs_idx = torch.argsort(self.bfs_to_pol_idx)

        # Numpy actuator gains in Policy joint order & sync to MuJoCo `<position>` implicit PD actuators
        self.kp_np = self.tracker.stiffness.detach().cpu().numpy().astype(np.float64)
        self.kd_np = self.tracker.damping.detach().cpu().numpy().astype(np.float64)
        self.eff_np = self.tracker.effort_limit.detach().cpu().numpy().astype(np.float64)
        self.q_def_np = self.tracker.default_joint_pos.detach().cpu().numpy().astype(np.float64)
        self.scale_np = self.tracker.action_scale.detach().cpu().numpy().astype(np.float64)

        self._use_implicit_pos_actuators = bool(
            np.all(self.mj_model.actuator_biastype[self.pol_ctrl_ids] == int(mujoco.mjtBias.mjBIAS_AFFINE))
        )
        if self._use_implicit_pos_actuators:
            for idx_p, aid in enumerate(self.pol_ctrl_ids):
                kp, kd, eff = self.kp_np[idx_p], self.kd_np[idx_p], self.eff_np[idx_p]
                self.mj_model.actuator_gainprm[aid, 0] = kp
                self.mj_model.actuator_biasprm[aid, 0] = 0.0
                self.mj_model.actuator_biasprm[aid, 1] = -kp
                self.mj_model.actuator_biasprm[aid, 2] = -kd
                self.mj_model.actuator_forcerange[aid, 0] = -eff
                self.mj_model.actuator_forcerange[aid, 1] = eff

        # Optional object mass override (scales both mass & inertia uniformly for stress testing)
        if self.obj_mass_kg is not None and self.obj_mass_kg > 0.0 and self.obj_body_id >= 0:
            orig_m = float(self.mj_model.body_mass[self.obj_body_id])
            if orig_m > 1e-8:
                m_scale = self.obj_mass_kg / orig_m
                self.mj_model.body_mass[self.obj_body_id] = self.obj_mass_kg
                self.mj_model.body_inertia[self.obj_body_id] *= m_scale
                mujoco.mj_setConst(self.mj_model, self.mj_data)

        # Precompute 3x3 object inertia tensor in `obj` local body frame for PhysX-isomorphic `angular_damping` (s^-1)
        iq = np.asarray(self.mj_model.body_iquat[self.obj_body_id], dtype=np.float64)
        iw, ix, iy, iz = iq[0], iq[1], iq[2], iq[3]
        R_iq = np.array(
            [
                [1.0 - 2.0 * (iy * iy + iz * iz), 2.0 * (ix * iy - iz * iw), 2.0 * (ix * iz + iy * iw)],
                [2.0 * (ix * iy + iz * iw), 1.0 - 2.0 * (ix * ix + iz * iz), 2.0 * (iy * iz - ix * iw)],
                [2.0 * (ix * iz - iy * iw), 2.0 * (iy * iz + ix * iw), 1.0 - 2.0 * (ix * ix + iy * iy)],
            ],
            dtype=np.float64,
        )
        I_diag = np.asarray(self.mj_model.body_inertia[self.obj_body_id], dtype=np.float64)
        self.obj_inertia_body_np = (R_iq * I_diag[None, :]) @ R_iq.T
        self._torso_vel6_buf = np.zeros(6, dtype=np.float64)

        # Discover solid physical `clutter_*` obstacle geoms (for 500Hz zero-collision verification & GT-mode obstacle list)
        self._clutter_geom_ids: set[int] = set()
        self._clutter_geom_specs: list[tuple[int, float]] = []
        for gid in range(int(self.mj_model.ngeom)):
            gname = mujoco.mj_id2name(self.mj_model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            if gname.startswith("clutter_"):
                self._clutter_geom_ids.add(int(gid))
                gtype = int(self.mj_model.geom_type[gid])
                gsz = self.mj_model.geom_size[gid]
                if gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
                    rad = float(math.hypot(float(gsz[0]), float(gsz[1])))
                else:
                    rad = float(gsz[0])
                self._clutter_geom_specs.append((int(gid), rad))

    def _init_d435_depth_renderer(self) -> None:
        """Create offscreen `gemini335_d2c` renderer (`848x480`, `85.36°x55.10°`) hiding group-2 ghost `target_vis`."""
        if self._d435_renderer is not None:
            return
        cam_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_CAMERA, "gemini335_d2c")
        if cam_id >= 0:
            self._onboard_cam_name = "gemini335_d2c"
        else:
            cam_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_CAMERA, "d435_depth")
            if cam_id < 0:
                raise RuntimeError("MuJoCo scene XML is missing `<camera name='gemini335_d2c'/>` on `torso_link`.")
            self._onboard_cam_name = "d435_depth"
        self._d435_renderer = mujoco.Renderer(self.mj_model, height=self._d435_intr.height, width=self._d435_intr.width)
        self._rgbd_rgb_buf = np.empty((self._d435_intr.height, self._d435_intr.width, 3), dtype=np.uint8)
        self._rgbd_z_buf = np.empty((self._d435_intr.height, self._d435_intr.width), dtype=np.float32)
        opt = mujoco.MjvOption()
        opt.geomgroup[2] = 0  # Hide semi-transparent green `target_vis` ghost marker from onboard sensor!
        opt.sitegroup[:] = 0  # Hide coordinate triad sites
        self._d435_scene_opt = opt

    def _render_onboard_rgbd_single_pass(self) -> tuple[np.ndarray, np.ndarray]:
        """Render D2C-aligned `(rgb_u8, depth_m)` in ONE OpenGL `mjr_render` pass (zero extra pass overhead!)."""
        rend = self._d435_renderer
        assert rend is not None and self._d435_scene_opt is not None
        assert self._rgbd_rgb_buf is not None and self._rgbd_z_buf is not None
        rend.update_scene(self.mj_data, camera=self._onboard_cam_name, scene_option=self._d435_scene_opt)
        if getattr(rend, "_gl_context", None) is not None:
            rend._gl_context.make_current()
        mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, rend._mjr_context)
        mujoco.mjr_render(rend._rect, rend._scene, rend._mjr_context)
        mujoco.mjr_readPixels(self._rgbd_rgb_buf, self._rgbd_z_buf, rend._rect, rend._mjr_context)

        extent = self.mj_model.stat.extent
        znear = np.float32(self.mj_model.vis.map.znear * extent)
        zfar = np.float32(self.mj_model.vis.map.zfar * extent)
        c_coef = np.float32(-0.5) * (-(zfar + znear) / (zfar - znear)) - np.float32(0.5)
        d_coef = np.float32(-0.5) * (-(np.float32(2) * zfar * znear) / (zfar - znear))
        dep_m = (d_coef / (self._rgbd_z_buf.astype(np.float64) + c_coef)).astype(np.float32)

        if getattr(rend, "_gl_context", None) is not None:
            return np.flipud(self._rgbd_rgb_buf).copy(), np.flipud(dep_m).copy()
        return self._rgbd_rgb_buf.copy(), dep_m

    def _cancel_async_gen(self) -> None:
        if self._async_gen_future is not None:
            _, fut = self._async_gen_future
            self._async_gen_future = None
            if not fut.done():
                try:
                    fut.result(timeout=5.0)
                except Exception:
                    pass

    def close(self) -> None:
        self._cancel_async_gen()
        if self._gen_executor is not None:
            self._gen_executor.shutdown(wait=False)
            self._gen_executor = None
        if self._d435_renderer is not None:
            self._d435_renderer.close()
            self._d435_renderer = None

    def _render_and_fuse_onboard_sensors(
        self,
        st_gt: dict[str, Tensor],
        *,
        contact_intent: float,
        is_reset: bool = False,
    ) -> dict[str, Tensor]:
        """Run real onboard pure-depth geometry + 500Hz leg/waist FK + blind-zone palm FK FSM on virtual D435i."""
        assert self._d435_renderer is not None and self._d435_scene_opt is not None
        q_pol_np = st_gt["q"][0].detach().cpu().numpy().astype(np.float64)
        q_sdk_np = q_pol_np[self._pol_to_sdk_np]
        p_grav_np = st_gt["project_gravity"][0].detach().cpu().numpy().astype(np.float64)
        kin_st = self._kin_np.compute_state(q_sdk_np, project_gravity_pelvis=p_grav_np)

        # 10Hz (`lio_zoh_period=5`) ZOH odometry snapshot for world target projection & release ground latch
        if is_reset or self._latched_lio_anchor is None or (self.step_count % self.lio_zoh_period == 0):
            anc_p = st_gt["anchor_pos_w"].clone()
            anc_q = st_gt["anchor_quat_w"].clone()
            T_W_t = make_se3(
                quat_to_rotmat_np(anc_q[0].detach().cpu().numpy()),
                anc_p[0].detach().cpu().numpy(),
            )
            self._latched_lio_anchor = (anc_p, anc_q, T_W_t)
        lio_anc_p, lio_anc_q, T_W_torso = self._latched_lio_anchor

        # Render calibrated Gemini 335 D2C depth frame:
        # - During `BLIND_FK_LOCK` chest carry, hands clamp the box at 50Hz via FK; poll background vision at 5Hz
        #   (every 10 steps) instead of 30Hz to eliminate pointless OpenGL readback stalls in interactive GUI!
        # - In `fast_render` interactive mode, capture at 16.7Hz (every 3 steps; 50Hz IMU+FK compensates inter-frame torso motion);
        #   in full-quality mode, capture at exact 30.0Hz (3 frames / 5 steps).
        if self.cam_zoh_period > 1:
            should_capture = is_reset or (self.step_count % self.cam_zoh_period == 0)
        elif (not is_reset) and getattr(self._fusion_fsm, "state", "") == "BLIND_FK_LOCK":
            should_capture = (self.step_count % 10 == 0)
        elif self.fast_render:
            should_capture = is_reset or (self.step_count % 3 == 0)
        else:
            should_capture = is_reset or (((self.step_count * 3) // 5) != (((self.step_count - 1) * 3) // 5))
        raw_det: BoxDetectionResult | None = None
        if should_capture:
            rgb_img, depth_img = self._render_onboard_rgbd_single_pass()
            frame_dropped = False
            if self.depth_noise_scale > 0.0 and self._cam_noise_cfg is not None:
                cfg_eff = (
                    Gemini335NoiseConfig(**{**self._cam_noise_cfg.__dict__, "frame_drop_prob": 0.0})
                    if is_reset
                    else self._cam_noise_cfg
                )
                depth_y16, frame_dropped = simulate_gemini335_depth_noise(
                    depth_img, self._cam_noise_rng, cfg_eff, scale=self.depth_noise_scale
                )
                if self.use_rgb_prior and not frame_dropped:
                    rgb_img = simulate_gemini335_rgb_noise(
                        rgb_img, self._cam_noise_rng, cfg_eff, scale=self.depth_noise_scale
                    )
            else:
                depth_y16 = meters_to_depth_y16_mm(depth_img)

            if not frame_dropped:
                prev_hint = None if is_reset else self._fusion_fsm._last_pos_b
                prev_q_hint = None if is_reset else self._fusion_fsm._last_quat_b
                raw_det = self._depth_estimator.detect(
                    depth_y16,
                    self._d435_intr,
                    kin_st,
                    prev_obj_pos_b=prev_hint,
                    prev_obj_quat_b=prev_q_hint,
                    color_rgb=(rgb_img if self.use_rgb_prior else None),
                )

        if is_reset:
            init_pos = raw_det.obj_pos_b if (raw_det is not None and raw_det.valid) else st_gt["obj_pos_b"][0].detach().cpu().numpy()
            init_quat = raw_det.obj_quat_b if (raw_det is not None and raw_det.valid) else st_gt["obj_quat_b"][0].detach().cpu().numpy()
            ref_fwd_q = _np_rotmat_to_quat(kin_st.R_g_torso.T)
            self._fusion_fsm.reset(
                init_pos_b=init_pos,
                init_quat_b=init_quat,
                ref_forward_quat_b=ref_fwd_q,
                T_W_torso=T_W_torso,
            )
            self._depth_det_queue = [raw_det for _ in range(max(1, self.cam_delay_steps))]

        has_arrived_frame = should_capture
        arrived_det = raw_det
        if self.cam_delay_steps > 0:
            if should_capture:
                arrived_det = self._depth_det_queue.pop(0)
                self._depth_det_queue.append(raw_det)
                has_arrived_frame = arrived_det is not None
            else:
                has_arrived_frame = False
                arrived_det = None

        fused = self._fusion_fsm.update(
            vision_det=arrived_det,
            has_new_vision_frame=has_arrived_frame,
            kin=kin_st,
            contact_intent=contact_intent,
            T_W_torso=T_W_torso,
            settled=self.is_latched,
        )
        self.last_fusion_state = fused.state
        gt_pos_b = st_gt["obj_pos_b"][0].detach().cpu().numpy()
        gt_quat_b = st_gt.get("raw_obj_quat_b", st_gt["obj_quat_b"])[0].detach().cpu().numpy()
        self.last_vision_pos_err_m = float(np.linalg.norm(fused.tracker_obj_pos_b - gt_pos_b))
        R_est_gt = kin_st.R_g_torso @ quat_to_rotmat_np(fused.tracker_obj_quat_b)
        R_true_gt = kin_st.R_g_torso @ quat_to_rotmat_np(gt_quat_b)
        yaw_est = math.atan2(float(R_est_gt[1, 0]), float(R_est_gt[0, 0]))
        yaw_true = math.atan2(float(R_true_gt[1, 0]), float(R_true_gt[0, 0]))
        dyaw_v = yaw_est - yaw_true
        self.last_vision_ori_err_c2_deg = abs(math.degrees(0.5 * math.atan2(math.sin(2.0 * dyaw_v), math.cos(2.0 * dyaw_v))))
        est_obj_pos_w_np = T_W_torso[:3, :3] @ fused.tracker_obj_pos_b + T_W_torso[:3, 3]
        tgt_xy_np = self.target_pos_w[0, :2].detach().cpu().numpy()
        onboard_goal_dist_xy = float(np.linalg.norm(est_obj_pos_w_np[:2] - tgt_xy_np))

        # Update onboard LIO-world 2D obstacle map strictly from Gemini 335 D2C non-cardboard 3D clusters (zero GT!):
        # Gate updates to upright walking (`pelvis_z >= 0.69m` & low torso pitch rate) so fast squat/lift pitch transients
        # never project shifted ghost clusters under 10Hz LIO ZOH lag!
        if (
            arrived_det is not None
            and getattr(arrived_det, "obstacles_b", None)
            and (
                is_reset
                or (
                    float(kin_st.pelvis_height_above_floor_m) >= 0.69
                    and abs(float(st_gt.get("torso_pitch_rate", 0.0))) < 0.50
                )
            )
        ):
            self._ingest_onboard_obstacles_w(
                arrived_det.obstacles_b,
                T_W_torso=T_W_torso,
                est_box_xy_w=est_obj_pos_w_np[:2],
                instant_confirm=is_reset,
            )

        onboard_in_grasp = (
            self.has_lifted_box
            or (contact_intent >= 0.2)
            or (fused.state == "BLIND_FK_LOCK")
            or (float(fused.est_obj_z_above_floor_m) > float(self.rest_obj_z) + 0.06)
            or (float(kin_st.pelvis_height_above_floor_m) < 0.66)
        )
        pos_horiz_ob = kin_st.R_g_torso @ fused.tracker_obj_pos_b
        quat_horiz_ob = _np_rotmat_to_quat(kin_st.R_g_torso @ quat_to_rotmat_np(fused.tracker_obj_quat_b))
        self._update_dynamic_c4_from_body_pose(
            pos_horiz_ob,
            quat_horiz_ob,
            in_grasp=onboard_in_grasp,
        )

        raw_onboard_qb = torch.as_tensor(fused.tracker_obj_quat_b, dtype=torch.float32, device=self.device).view(1, 4)
        trk_qb = raw_onboard_qb
        gen_qb = torch.as_tensor(fused.gen_obj_quat_b, dtype=torch.float32, device=self.device).view(1, 4)
        if self.c4_box_quat_mul is not None:
            trk_qb = quat_normalize(quat_mul(trk_qb, self.c4_box_quat_mul))
            gen_qb = quat_normalize(quat_mul(gen_qb, self.c4_box_quat_mul))
            trk_ori_6d = sugar_rot6d_from_quat(trk_qb)
        else:
            trk_ori_6d = torch.as_tensor(fused.tracker_obj_ori_6d, dtype=torch.float32, device=self.device).view(1, 6)

        out = dict(st_gt)
        out["raw_onboard_obj_quat_b"] = raw_onboard_qb
        out["obj_pos_b"] = torch.as_tensor(fused.tracker_obj_pos_b, dtype=torch.float32, device=self.device).view(1, 3)
        out["obj_quat_b"] = trk_qb
        out["obj_ori_6d"] = trk_ori_6d
        out["gen_obj_pos_b"] = torch.as_tensor(fused.gen_obj_pos_b, dtype=torch.float32, device=self.device).view(1, 3)
        out["gen_obj_quat_b"] = gen_qb
        out["lio_anchor_pos_w"] = lio_anc_p
        out["lio_anchor_quat_w"] = lio_anc_q
        out["onboard_pelvis_z"] = float(kin_st.pelvis_height_above_floor_m)
        out["onboard_max_ankle_z"] = float(kin_st.max_ankle_height_m)
        out["onboard_obj_z"] = float(fused.est_obj_z_above_floor_m)
        out["onboard_obj_speed"] = float(fused.est_obj_speed_mps)
        out["onboard_goal_dist_xy"] = onboard_goal_dist_xy
        out["onboard_fresh_top_rect"] = bool(
            has_arrived_frame
            and (arrived_det is not None)
            and bool(arrived_det.valid)
            and (getattr(arrived_det, "mode", "") == "top_rect")
            and (float(getattr(arrived_det, "confidence", 0.0)) >= 0.65)
            and (int(getattr(self._fusion_fsm, "_yaw_reject_steps", 0)) == 0)
        )
        return out

    # ------------------------------------------------------------------
    # State Reading & Coordinate Conversions
    # ------------------------------------------------------------------

    def _noisy_obs_state(self, st: dict[str, Tensor]) -> dict[str, Tensor]:
        """Return observation-only noisy view of `st` without perturbing ground-truth eval tensors."""
        if (
            self.obj_pos_noise_std <= 0.0
            and self.obj_ori_noise_deg <= 0.0
            and self.imu_ang_vel_noise_std <= 0.0
        ):
            return st
        out = dict(st)
        rng = self._obs_noise_rng
        if self.imu_ang_vel_noise_std > 0.0:
            dw = rng.normal(0.0, self.imu_ang_vel_noise_std, size=(1, 3)).astype(np.float32)
            out["base_ang_vel"] = st["base_ang_vel"] + torch.from_numpy(dw).to(self.device)
        if self.obj_pos_noise_std > 0.0:
            dp = rng.normal(0.0, self.obj_pos_noise_std, size=(1, 3)).astype(np.float32)
            out["obj_pos_b"] = st["obj_pos_b"] + torch.from_numpy(dp).to(self.device)
        if self.obj_ori_noise_deg > 0.0:
            axis = rng.normal(0.0, 1.0, size=(3,))
            an = float(np.linalg.norm(axis))
            axis = axis / an if an > 1e-8 else np.array([0.0, 0.0, 1.0])
            ang = float(rng.normal(0.0, math.radians(self.obj_ori_noise_deg)))
            s_half = math.sin(0.5 * ang)
            dq = torch.tensor(
                [[math.cos(0.5 * ang), axis[0] * s_half, axis[1] * s_half, axis[2] * s_half]],
                dtype=torch.float32,
                device=self.device,
            )
            noisy_qb = quat_normalize(quat_mul(dq, st["obj_quat_b"]))
            out["obj_quat_b"] = noisy_qb
            out["obj_ori_6d"] = sugar_rot6d_from_quat(noisy_qb)
        return out

    @staticmethod
    def _project_quat_yaw_only_np(q: np.ndarray) -> np.ndarray:
        """Project a wxyz quaternion onto pure vertical-Z (yaw-only) upright rotation."""
        w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
        yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        return np.array([math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)], dtype=np.float64)

    def sync_target_from_viewer_mocap(self) -> None:
        """Read back `target_vis` mocap pose so Ctrl+Mouse dragging in `mujoco.viewer` updates the goal live!"""
        if self.target_mocap_id >= 0:
            m_pos = self.mj_data.mocap_pos[self.target_mocap_id]
            m_quat = self.mj_data.mocap_quat[self.target_mocap_id]
            if self.lock_target_to_ground:
                m_pos[2] = float(self.rest_obj_z)
                m_quat[:] = self._project_quat_yaw_only_np(m_quat)
            self.target_pos_w = torch.as_tensor(m_pos, dtype=torch.float32, device=self.device).view(1, 3)
            self.target_quat_w = quat_normalize(
                torch.as_tensor(m_quat, dtype=torch.float32, device=self.device).view(1, 4)
            )

    @staticmethod
    def _compute_upright_box_sym_quat_np(
        obj_quat_wxyz: np.ndarray,
        robot_xy: np.ndarray,
        obj_xy: np.ndarray,
    ) -> np.ndarray | None:
        """Compute O(24) cuboid symmetry quaternion mapping a tipped/flipped box back to an upright frame.

        Returns `None` when the box is already upright (`R_obj[2, 2] >= 0.707`, tilt <= 45 deg),
        leaving normal upright episodes bit-for-bit unchanged. When tipped 90 deg onto a side or
        flipped 180 deg upside down, picks the signed local axis closest to world +Z as canonical +Z
        and the orthogonal horizontal local axis closest to the robot->box approach ray as canonical +X.
        """
        w, x, y, z = (float(obj_quat_wxyz[0]), float(obj_quat_wxyz[1]), float(obj_quat_wxyz[2]), float(obj_quat_wxyz[3]))
        n = math.sqrt(w * w + x * x + y * y + z * z)
        if n < 1e-12:
            return None
        w, x, y, z = w / n, x / n, y / n, z / n
        R = np.array(
            [
                [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
                [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
                [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
            ],
            dtype=np.float64,
        )
        # Already upright within 45 deg -> keep identity (zero change on normal upright episodes)
        if R[2, 2] >= 0.7071:
            return None

        # 1. Pick local signed axis pointing most closely toward world +Z
        z_scores = R[2, :]  # world-Z component of local +x, +y, +z
        z_idx = int(np.argmax(np.abs(z_scores)))
        z_sgn = 1.0 if z_scores[z_idx] >= 0.0 else -1.0
        ez_loc = np.zeros(3, dtype=np.float64)
        ez_loc[z_idx] = z_sgn

        # 2. Pick orthogonal local signed axis pointing most closely along horizontal robot -> box approach ray
        d_xy = np.array([float(obj_xy[0] - robot_xy[0]), float(obj_xy[1] - robot_xy[1])], dtype=np.float64)
        dn = float(np.linalg.norm(d_xy))
        app_xy = (d_xy / dn) if dn > 1e-4 else np.array([1.0, 0.0], dtype=np.float64)
        best_dot = -1e9
        ex_loc = np.zeros(3, dtype=np.float64)
        for ax in range(3):
            if ax == z_idx:
                continue
            for sgn in (1.0, -1.0):
                w_axis_xy = sgn * R[:2, ax]
                dot = float(w_axis_xy[0] * app_xy[0] + w_axis_xy[1] * app_xy[1])
                if dot > best_dot:
                    best_dot = dot
                    ex_loc[:] = 0.0
                    ex_loc[ax] = sgn
        ey_loc = np.cross(ez_loc, ex_loc)
        S = np.column_stack([ex_loc, ey_loc, ez_loc])  # det(S) = +1, S in O(24)

        # Convert 3x3 orthogonal matrix S to unit wxyz quaternion
        tr = float(S[0, 0] + S[1, 1] + S[2, 2])
        if tr > 0.0:
            s = math.sqrt(max(tr + 1.0, 1e-12)) * 2.0
            q = np.array([0.25 * s, (S[2, 1] - S[1, 2]) / s, (S[0, 2] - S[2, 0]) / s, (S[1, 0] - S[0, 1]) / s])
        elif S[0, 0] > S[1, 1] and S[0, 0] > S[2, 2]:
            s = math.sqrt(max(1.0 + S[0, 0] - S[1, 1] - S[2, 2], 1e-12)) * 2.0
            q = np.array([(S[2, 1] - S[1, 2]) / s, 0.25 * s, (S[0, 1] + S[1, 0]) / s, (S[0, 2] + S[2, 0]) / s])
        elif S[1, 1] > S[2, 2]:
            s = math.sqrt(max(1.0 + S[1, 1] - S[0, 0] - S[2, 2], 1e-12)) * 2.0
            q = np.array([(S[0, 2] - S[2, 0]) / s, (S[0, 1] + S[1, 0]) / s, 0.25 * s, (S[1, 2] + S[2, 1]) / s])
        else:
            s = math.sqrt(max(1.0 + S[2, 2] - S[0, 0] - S[1, 1], 1e-12)) * 2.0
            q = np.array([(S[1, 0] - S[0, 1]) / s, (S[0, 2] + S[2, 0]) / s, (S[1, 2] + S[2, 1]) / s, 0.25 * s])
        if q[0] < 0.0:
            q = -q
        return q / max(float(np.linalg.norm(q)), 1e-12)

    def _update_dynamic_c4_from_body_pose(
        self,
        raw_pos_b: np.ndarray,
        raw_quat_b_wxyz: np.ndarray,
        *,
        in_grasp: bool,
    ) -> None:
        """Dynamically select whichever of the 4 box faces points toward the robot->box approach ray.

        Computed strictly in `torso_link` (`raw_pos_b[:2]` vs physical box `+X` axis from `raw_quat_b_wxyz`),
        so it is invariant to `torso_link` global yaw and requires zero ground-truth world pose in
        `-OnboardDepth` / real-robot deployment. Uses +-53 deg hysteresis around 45 deg face boundaries
        and latches throughout grasp/carry (`in_grasp=True` or `d_xy <= 0.34 m`).
        """
        if not (self.canonicalize_box_c4 and self.spec.task_name == "CarryBox"):
            self.c4_box_quat_mul = None
            self._c4_yaw_offset_rad = None
            return

        d_xy = float(math.hypot(float(raw_pos_b[0]), float(raw_pos_b[1])))
        if (in_grasp or d_xy <= 0.52) and self._c4_yaw_offset_rad is not None:
            return

        w, x, y, z = (
            float(raw_quat_b_wxyz[0]),
            float(raw_quat_b_wxyz[1]),
            float(raw_quat_b_wxyz[2]),
            float(raw_quat_b_wxyz[3]),
        )
        n = math.sqrt(w * w + x * x + y * y + z * z)
        if n < 1e-12:
            return
        w, x, y, z = w / n, x / n, y / n, z / n
        bx = 1.0 - 2.0 * (y * y + z * z)
        by = 2.0 * (x * y + w * z)
        box_yaw_b = math.atan2(by, bx)
        ray_yaw_b = math.atan2(float(raw_pos_b[1]), float(raw_pos_b[0])) if d_xy > 1e-4 else 0.0
        raw_diff = ((ray_yaw_b - box_yaw_b + math.pi) % (2.0 * math.pi)) - math.pi

        if self._c4_yaw_offset_rad is not None:
            cur_res = ((raw_diff - self._c4_yaw_offset_rad + math.pi) % (2.0 * math.pi)) - math.pi
            if abs(cur_res) <= math.radians(53.0):
                d_yaw = self._c4_yaw_offset_rad
            else:
                k_c4 = int(math.floor(raw_diff / (0.5 * math.pi) + 0.5))
                d_yaw = ((k_c4 * 0.5 * math.pi + math.pi) % (2.0 * math.pi)) - math.pi
        else:
            k_c4 = int(math.floor(raw_diff / (0.5 * math.pi) + 0.5))
            d_yaw = ((k_c4 * 0.5 * math.pi + math.pi) % (2.0 * math.pi)) - math.pi

        if self._c4_yaw_offset_rad is None or abs(d_yaw - self._c4_yaw_offset_rad) > 1e-6:
            self._c4_yaw_offset_rad = d_yaw
            self.c4_box_quat_mul = torch.tensor(
                [[math.cos(0.5 * d_yaw), 0.0, 0.0, math.sin(0.5 * d_yaw)]],
                dtype=torch.float32,
                device=self.device,
            )

    def _read_mujoco_tensors(self) -> dict[str, Tensor]:
        """Extract exact sensor tensors from `mj_data` (must be called after `mj_forward`)."""
        p_adr = self.pelvis_qpos_adr
        v_adr = self.pelvis_dof_adr
        o_adr = self.obj_qpos_adr

        root_pos_w = torch.as_tensor(self.mj_data.qpos[p_adr : p_adr + 3], dtype=torch.float32, device=self.device).view(1, 3)
        root_quat_w = quat_normalize(
            torch.as_tensor(self.mj_data.qpos[p_adr + 3 : p_adr + 7], dtype=torch.float32, device=self.device).view(1, 4)
        )
        # NOTE: In MuJoCo `<freejoint>`, `qvel[3:6]` is ALREADY in the local `pelvis` body frame!
        base_ang_vel_b = torch.as_tensor(
            self.mj_data.qvel[v_adr + 3 : v_adr + 6], dtype=torch.float32, device=self.device
        ).view(1, 3)

        q_pol = torch.as_tensor(self.mj_data.qpos[self.pol_qpos_adrs], dtype=torch.float32, device=self.device).view(1, 29)
        qd_pol = torch.as_tensor(self.mj_data.qvel[self.pol_dof_adrs], dtype=torch.float32, device=self.device).view(1, 29)

        anchor_pos_w = torch.as_tensor(self.mj_data.xpos[self.torso_body_id], dtype=torch.float32, device=self.device).view(1, 3)
        anchor_quat_w = quat_normalize(
            torch.as_tensor(self.mj_data.xquat[self.torso_body_id], dtype=torch.float32, device=self.device).view(1, 4)
        )

        obj_pos_w = torch.as_tensor(self.mj_data.qpos[o_adr : o_adr + 3], dtype=torch.float32, device=self.device).view(1, 3)
        raw_obj_quat_w = quat_normalize(
            torch.as_tensor(self.mj_data.qpos[o_adr + 3 : o_adr + 7], dtype=torch.float32, device=self.device).view(1, 4)
        )
        obj_quat_w = raw_obj_quat_w
        cur_c = float(self.current_cmd_36_bfs[0, 35].item()) if getattr(self, "current_cmd_36_bfs", None) is not None else 0.0
        if self.canonicalize_box_upright and self.spec.task_name == "CarryBox":
            # Re-evaluate O(24) upright symmetry while box rests ungrasped on floor; latch during grasp/carry
            if float(self.mj_data.qpos[o_adr + 2]) < float(self.rest_obj_z) + 0.08 and (self.step_count == 0 or cur_c < 0.5):
                q_sym_np = self._compute_upright_box_sym_quat_np(
                    self.mj_data.qpos[o_adr + 3 : o_adr + 7],
                    self.mj_data.qpos[p_adr : p_adr + 2],
                    self.mj_data.qpos[o_adr : o_adr + 2],
                )
                self._upright_sym_quat = (
                    torch.as_tensor(q_sym_np, dtype=torch.float32, device=self.device).view(1, 4)
                    if q_sym_np is not None
                    else None
                )
            if self._upright_sym_quat is not None:
                obj_quat_w = quat_normalize(quat_mul(obj_quat_w, self._upright_sym_quat))

        obj_pos_b, raw_obj_quat_b = subtract_frame_transforms(anchor_pos_w, anchor_quat_w, obj_pos_w, obj_quat_w)
        if not self.onboard_depth_sim:
            in_grasp_gt = (
                self.has_lifted_box
                or (self.step_count > 0 and cur_c >= 0.2)
                or (float(self.mj_data.qpos[o_adr + 2]) > float(self.rest_obj_z) + 0.06)
                or (float(self.mj_data.qpos[p_adr + 2]) < 0.66)
            )
            # Use world horizontal ray `obj_pos_w - anchor_pos_w` & `obj_quat_w` so torso squat pitch never perturbs `d_xy`
            ray_w_np = (obj_pos_w[0] - anchor_pos_w[0]).detach().cpu().numpy()
            self._update_dynamic_c4_from_body_pose(
                ray_w_np,
                obj_quat_w[0].detach().cpu().numpy(),
                in_grasp=in_grasp_gt,
            )
            if self.c4_box_quat_mul is not None:
                obj_quat_w = quat_normalize(quat_mul(obj_quat_w, self.c4_box_quat_mul))
                obj_quat_b = quat_normalize(quat_mul(raw_obj_quat_b, self.c4_box_quat_mul))
            else:
                obj_quat_b = raw_obj_quat_b
        else:
            obj_quat_b = raw_obj_quat_b

        obj_lin_vel_w = torch.as_tensor(
            self.mj_data.qvel[self.obj_dof_adr : self.obj_dof_adr + 3], dtype=torch.float32, device=self.device
        ).view(1, 3)
        l_ankle_z = float(self.mj_data.xpos[self.left_ankle_body_id, 2]) if self.left_ankle_body_id >= 0 else 0.04
        r_ankle_z = float(self.mj_data.xpos[self.right_ankle_body_id, 2]) if self.right_ankle_body_id >= 0 else 0.04

        grav_w = torch.tensor([[0.0, 0.0, -1.0]], dtype=torch.float32, device=self.device)
        proj_grav = quat_apply_inverse(root_quat_w, grav_w)

        obj_ori_6d = sugar_rot6d_from_quat(obj_quat_b)
        mujoco.mj_objectVelocity(
            self.mj_model, self.mj_data, mujoco.mjtObj.mjOBJ_BODY, self.torso_body_id, self._torso_vel6_buf, 1
        )

        return {
            "root_pos_w": root_pos_w,
            "root_quat_w": root_quat_w,
            "base_ang_vel": base_ang_vel_b,
            "torso_pitch_rate": float(self._torso_vel6_buf[1]),
            "q": q_pol,
            "qd": qd_pol,
            "joint_pos_rel": q_pol - self.tracker.default_joint_pos.unsqueeze(0),
            "joint_vel_rel": qd_pol,
            "project_gravity": proj_grav,
            "anchor_pos_w": anchor_pos_w,
            "anchor_quat_w": anchor_quat_w,
            "obj_pos_w": obj_pos_w,
            "obj_quat_w": obj_quat_w,
            "raw_obj_quat_w": raw_obj_quat_w,
            "raw_obj_quat_b": raw_obj_quat_b,
            "obj_lin_vel_w": obj_lin_vel_w,
            "obj_pos_b": obj_pos_b,
            "obj_quat_b": obj_quat_b,
            "obj_ori_6d": obj_ori_6d,
            "max_ankle_z": max(l_ankle_z, r_ankle_z),
        }

    # ------------------------------------------------------------------
    # Reset & Initialization Helpers (M1.0 / M1.3)
    # ------------------------------------------------------------------

    def _set_rng_seed(self, seed: int | None) -> None:
        if seed is None:
            return
        self.active_seed = int(seed)
        torch.manual_seed(self.active_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.active_seed)
        np.random.seed(self.active_seed % (2**32 - 1))

    def _resolve_init_cmd_mode(self) -> str:
        if self.init_cmd_mode == "auto":
            return "zero_stand" if self.supports_stand_start else "walk_guide"
        return self.init_cmd_mode

    def _get_clip_command_bfs(self, t_idx: int) -> Tensor:
        assert self.clip is not None
        t = min(max(0, int(t_idx)), self.clip.length - 1)
        q_ref_bfs = self.clip.joint_pos_bfs[t : t + 1]
        rq = self.clip.root_quat_w[t : t + 1]
        v_b = quat_apply_inverse(rq, self.clip.root_lin_vel_w[t : t + 1])
        w_b = quat_apply_inverse(rq, self.clip.root_ang_vel_w[t : t + 1])
        c = self.clip.contact_label[t : t + 1]
        if int(t_idx) >= self.clip.length:
            over = float(int(t_idx) - (self.clip.length - 1))
            vel_decay = max(0.0, 1.0 - over / 5.0)
            v_b = v_b * vel_decay
            w_b = w_b * vel_decay
            if float(c.item()) < 0.5:
                c = torch.zeros_like(c)
        return torch.cat([q_ref_bfs, v_b, w_b, c], dim=-1)

    def _build_stand_cmd_bfs(self, st: dict[str, Tensor]) -> Tensor:
        q_bfs = st["q"][:, self.pol_to_bfs_idx]
        zeros7 = torch.zeros(1, 7, dtype=torch.float32, device=self.device)
        return torch.cat([q_bfs, zeros7], dim=-1)

    def _build_walk_guide_cmd_bfs(self, st: dict[str, Tensor]) -> Tensor:
        q_bfs = st["q"][:, self.pol_to_bfs_idx]
        d_xy = st["obj_pos_w"][0, :2] - st["root_pos_w"][0, :2]
        dist = float(d_xy.norm().item())
        dir_w = torch.zeros(1, 3, dtype=torch.float32, device=self.device)
        if dist > 1e-4:
            dir_w[0, :2] = d_xy / dist
        else:
            dir_w[0, 0] = 1.0
        dir_b = quat_apply_inverse(st["root_quat_w"], dir_w)
        dir_b_xy = dir_b[0, :2]
        bn = float(dir_b_xy.norm().item())
        if bn > 1e-4:
            dir_b_xy = dir_b_xy / bn
        else:
            dir_b_xy = torch.tensor([1.0, 0.0], dtype=torch.float32, device=self.device)
        vx_guide = 0.50 * float(dir_b_xy[0].item())
        vy_guide = 0.50 * float(dir_b_xy[1].item())
        yaw_err = float(np.arctan2(float(dir_b_xy[1].item()), float(dir_b_xy[0].item())))
        w_yaw_guide = float(np.clip(0.8 * yaw_err, -0.6, 0.6))
        vel_and_c = torch.tensor(
            [[vx_guide, vy_guide, 0.0, 0.0, 0.0, w_yaw_guide, 0.0]],
            dtype=torch.float32,
            device=self.device,
        )
        return torch.cat([q_bfs, vel_and_c], dim=-1)

    def _init_cmd_exec_hist(self, cmd_bfs: Tensor) -> None:
        self.cmd_exec_hist = cmd_bfs.unsqueeze(1).repeat(1, self.cmd_lag_steps, 1).clone()
        self.last_command = self.cmd_exec_hist[:, 0:1, :].clone()

    def _push_cmd_exec_hist(self, executed_cmd_36_bfs: Tensor) -> None:
        if self.cmd_lag_steps > 1:
            self.cmd_exec_hist[:, :-1, :] = self.cmd_exec_hist[:, 1:, :].clone()
        self.cmd_exec_hist[:, -1, :] = executed_cmd_36_bfs
        self.last_command = self.cmd_exec_hist[:, 0:1, :].clone()

    def reset(
        self,
        custom_obj_pos: tuple[float, float, float] | None = None,
        custom_obj_quat: tuple[float, float, float, float] | None = None,
        custom_target_pos: tuple[float, float, float] | None = None,
        custom_target_quat: tuple[float, float, float, float] | None = None,
        seed: int | None = None,
    ) -> dict[str, Tensor]:
        """Reset MuJoCo simulation, 5-step Tracker history, and (if autonomous) Generator buffers."""
        self._set_rng_seed(seed if seed is not None else self.default_seed)
        mujoco.mj_resetData(self.mj_model, self.mj_data)
        p_adr = self.pelvis_qpos_adr
        v_adr = self.pelvis_dof_adr
        o_adr = self.obj_qpos_adr
        ov_adr = self.obj_dof_adr

        # Custom object pose benchmarks must spawn the robot in nominal standing pose rather than clip[0]
        use_clip_init = (self.clip is not None) and (
            self.mode == "replay" or (custom_obj_pos is None and custom_obj_quat is None)
        )
        if use_clip_init:
            assert self.clip is not None
            # Initialize from frame 0 of the loaded SUGAR reference clip
            q0_pol = self.clip.joint_pos_bfs[0, self.bfs_to_pol_idx].detach().cpu().numpy()
            qd0_pol = self.clip.joint_vel_bfs[0, self.bfs_to_pol_idx].detach().cpu().numpy()
            r_pos0 = self.clip.root_pos_w[0].detach().cpu().numpy()
            r_quat0 = self.clip.root_quat_w[0].detach().cpu().numpy()
            r_lin0 = self.clip.root_lin_vel_w[0].detach().cpu().numpy()
            # Convert world angular velocity in clip -> local body frame for MuJoCo freejoint `qvel[3:6]`
            r_ang_b0 = quat_apply_inverse(
                self.clip.root_quat_w[0:1], self.clip.root_ang_vel_w[0:1]
            )[0].detach().cpu().numpy()

            self.mj_data.qpos[p_adr : p_adr + 3] = r_pos0
            self.mj_data.qpos[p_adr + 3 : p_adr + 7] = r_quat0
            self.mj_data.qpos[self.pol_qpos_adrs] = q0_pol
            self.mj_data.qvel[v_adr : v_adr + 3] = r_lin0
            self.mj_data.qvel[v_adr + 3 : v_adr + 6] = r_ang_b0
            self.mj_data.qvel[self.pol_dof_adrs] = qd0_pol

            o_pos0 = self.clip.obj_pos_w[0].detach().cpu().numpy()
            o_quat0 = self.clip.obj_quat_w[0].detach().cpu().numpy()
            o_lin0 = self.clip.obj_lin_vel_w[0].detach().cpu().numpy()
            o_ang_b0 = quat_apply_inverse(
                self.clip.obj_quat_w[0:1], self.clip.obj_ang_vel_w[0:1]
            )[0].detach().cpu().numpy()
            self.mj_data.qpos[o_adr : o_adr + 3] = o_pos0
            self.mj_data.qpos[o_adr + 3 : o_adr + 7] = o_quat0
            self.mj_data.qvel[ov_adr : ov_adr + 3] = o_lin0
            self.mj_data.qvel[ov_adr + 3 : ov_adr + 6] = o_ang_b0

            t_pos = self.clip.obj_pos_w[-1].detach().cpu().numpy()
            t_quat = self.clip.obj_quat_w[-1].detach().cpu().numpy()
        else:
            # Nominal standing init matching `sugar_rl/assets/robots/unitree.py` (`pos=(0, 0, 0.76)`)
            self.mj_data.qpos[p_adr : p_adr + 3] = np.array([0.0, 0.0, 0.76], dtype=np.float64)
            self.mj_data.qpos[p_adr + 3 : p_adr + 7] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
            self.mj_data.qpos[self.pol_qpos_adrs] = self.q_def_np
            self.mj_data.qpos[o_adr : o_adr + 3] = np.asarray(self.spec.default_obj_pos, dtype=np.float64)
            self.mj_data.qpos[o_adr + 3 : o_adr + 7] = np.asarray(self.spec.default_obj_quat, dtype=np.float64)
            t_pos = np.asarray(self.spec.default_target_pos, dtype=np.float64)
            t_quat = np.asarray(self.spec.default_target_quat, dtype=np.float64)

        # Apply explicit user overrides if provided
        if custom_obj_pos is not None:
            self.mj_data.qpos[o_adr : o_adr + 3] = np.asarray(custom_obj_pos, dtype=np.float64)
            self.mj_data.qvel[ov_adr : ov_adr + 6] = 0.0
        if custom_obj_quat is not None:
            self.mj_data.qpos[o_adr + 3 : o_adr + 7] = np.asarray(custom_obj_quat, dtype=np.float64)
            self.mj_data.qvel[ov_adr : ov_adr + 6] = 0.0
        if custom_target_pos is not None:
            t_pos = np.asarray(custom_target_pos, dtype=np.float64)
        if custom_target_quat is not None:
            t_quat = np.asarray(custom_target_quat, dtype=np.float64)

        self.target_pos_w = torch.as_tensor(t_pos, dtype=torch.float32, device=self.device).view(1, 3)
        self.target_quat_w = quat_normalize(
            torch.as_tensor(t_quat, dtype=torch.float32, device=self.device).view(1, 4)
        )
        if self.target_mocap_id >= 0:
            self.mj_data.mocap_pos[self.target_mocap_id] = self.target_pos_w[0].detach().cpu().numpy()
            self.mj_data.mocap_quat[self.target_mocap_id] = self.target_quat_w[0].detach().cpu().numpy()

        if self._use_implicit_pos_actuators:
            self.mj_data.ctrl[self.pol_ctrl_ids] = self.mj_data.qpos[self.pol_qpos_adrs]

        mujoco.mj_forward(self.mj_model, self.mj_data)

        # Reset Phase I state & optional static C4 canonicalization (fixed for whole episode; never switched mid-run)
        self.step_count = 0
        self.last_action.zero_()
        self.last_command.zero_()
        self.cmd_exec_hist.zero_()
        self.has_lifted_box = False
        self.max_obj_z = float(self.mj_data.qpos[o_adr + 2])
        self.settle_counter = 0
        self.is_latched = False
        self.latch_step = -1
        self.latched_target_xy.zero_()
        self.latched_goal_dist_xy = 0.0
        self.latched_q_pol.zero_()
        self.latched_q_bfs.zero_()
        self.latched_target_q_pol.zero_()
        self.latched_target_q_bfs.zero_()
        self.latched_start_cmd_bfs.zero_()
        self.gen_plan_step = 0
        self._replanned_prev_step = False
        self.deadlock_counter = 0
        self.deadlock_escapes = 0
        self._snap_settle_counter = 0
        self.first_settle_step = -1
        self.placement_err_xy_at_settle = float("nan")
        self.last_cmd_jump_rad = 0.0
        self.c4_box_quat_mul = None
        self._c4_yaw_offset_rad = None
        self._upright_sym_quat = None
        self._empty_ref_obj_xy = self.mj_data.qpos[o_adr : o_adr + 2].astype(np.float64, copy=True)
        q_o0 = self.mj_data.qpos[o_adr + 3 : o_adr + 7]
        self._empty_ref_obj_yaw_deg = math.degrees(
            math.atan2(2.0 * (q_o0[0] * q_o0[3] + q_o0[1] * q_o0[2]), 1.0 - 2.0 * (q_o0[2] ** 2 + q_o0[3] ** 2))
        )
        self._pending_drop_last_action = False
        self._last_drop_step = -100
        self._last_async_deliver_step = -100
        self._c2_tgt_sign = 0.0
        self._carry_c2_latched = False
        self._latched_tgt_xy_chk = None
        self._latched_tgt_yaw_chk = 0.0
        self._stage_done = False
        self._stage_L_torso = 0.78
        self._near_target_pivot = False
        self._pure_spin_0cm = False
        self._world_obstacles = []
        self._next_obs_uid = 1
        self._avoid_latch = None
        self._empty_grasp_face_k = None
        self._empty_native_latch = False
        self._empty_box_ref_w = None
        self._empty_box_yaw_ref_w = None
        self._empty_box_move_streak = 0
        self._carry_nav_done = False
        self._nav_phase = ""
        self._nav_path_w = None
        self._nav_goal_w = None
        self._nav_obs_count = 0
        self._nav_last_replan_step = -100
        self._active_empty_avoid_pose_b = None
        self.total_clutter_contacts = 0
        if (not self.onboard_depth_sim) and self._clutter_geom_specs:
            for gid, rad in self._clutter_geom_specs:
                gxy = self.mj_data.geom_xpos[gid, :2].astype(np.float64, copy=True)
                self._world_obstacles.append(
                    {"uid": self._next_obs_uid, "xy": gxy, "r": float(rad), "hits": 10, "last_step": 0}
                )
                self._next_obs_uid += 1
        self._action_delay_queue = [
            np.zeros(29, dtype=np.float64) for _ in range(self.action_delay_steps)
        ]
        self._action_delay_seeded = False
        q_init_pol = self.mj_data.qpos[self.pol_qpos_adrs].astype(np.float64, copy=True)
        self._substep_q_delay_queue = [
            q_init_pol.copy() for _ in range(self.action_delay_substeps)
        ]
        self._ema_action_np = None
        self._prev_q_target_np = q_init_pol.copy()
        self._obs_noise_rng = np.random.default_rng((int(self.active_seed) if self.active_seed is not None else 0) + 9973)
        self._cam_noise_rng = np.random.default_rng((int(self.active_seed) if self.active_seed is not None else 0) + 20263)

        st = self._read_mujoco_tensors()
        st_obs = self._noisy_obs_state(st)
        self.is_safe_standing = False
        self._pending_async_gen = None
        self._cancel_async_gen()
        self._latched_lio_anchor = None
        if self.onboard_depth_sim:
            if not _HAS_SIM2REAL:
                raise RuntimeError("`onboard_depth_sim=True` requires optional `scripts.sim2real` perception package.")
            st_obs = self._render_and_fuse_onboard_sensors(st_obs, contact_intent=0.0, is_reset=True)
        init_cam = (st_obs["obj_pos_b"].clone(), st_obs["obj_quat_b"].clone(), st_obs["obj_ori_6d"].clone())
        self._cam_obs_queue = [init_cam for _ in range(max(1, self.cam_delay_steps))]
        self._latched_cam_obs = init_cam
        self._cur_obs_st = st_obs
        self.history = TrackerHistoryState(
            base_ang_vel=st_obs["base_ang_vel"].unsqueeze(1).repeat(1, HISTORY_LEN, 1),
            joint_pos_rel=st_obs["joint_pos_rel"].unsqueeze(1).repeat(1, HISTORY_LEN, 1),
            joint_vel_rel=st_obs["joint_vel_rel"].unsqueeze(1).repeat(1, HISTORY_LEN, 1),
            actions=torch.zeros(1, HISTORY_LEN, 29, device=self.device),
            project_gravity=st_obs["project_gravity"].unsqueeze(1).repeat(1, HISTORY_LEN, 1),
        )

        if self.mode == "autonomous":
            start_tail_bfs: Tensor | None = None
            if use_clip_init:
                init_cmd_bfs = self._get_clip_command_bfs(0)
            elif self._resolve_init_cmd_mode() == "zero_stand":
                init_cmd_bfs = self._build_stand_cmd_bfs(st_obs)
            else:
                init_cmd_bfs = self._build_walk_guide_cmd_bfs(st_obs)
                if self.start_blend_steps > 0:
                    start_tail_bfs = self._build_stand_cmd_bfs(st_obs).unsqueeze(1).repeat(1, self.start_blend_steps, 1)
            self._init_cmd_exec_hist(init_cmd_bfs)
            self._fill_generator_obs_buffer(st_obs)
            self._run_generator_inference(old_tail_bfs=start_tail_bfs)
            self.gen_plan_step = 0
            self.current_cmd_36 = self.gen_cmd_buffer[:, 0, :].clone()
            self.current_cmd_36_bfs = self.gen_cmd_buffer_bfs[:, 0, :].clone()
            self.prev_exec_cmd_36 = self.current_cmd_36.clone()
        else:
            self.current_cmd_36 = self._get_replay_command(0)
            self.current_cmd_36_bfs = self._get_clip_command_bfs(0)
            self.prev_exec_cmd_36 = self.current_cmd_36.clone()

        return st

    # ------------------------------------------------------------------
    # Command Generation (`replay` vs `autonomous` Diffusion Planner)
    # ------------------------------------------------------------------

    def _get_replay_command(self, t_idx: int) -> Tensor:
        """Construct 36-D `[ref_joint_pos(29), ref_root_lin_vel_b(3), ref_root_ang_vel_b(3), contact(1)]`."""
        assert self.clip is not None
        t = min(max(0, int(t_idx)), self.clip.length - 1)
        q_ref = self.clip.joint_pos_bfs[t : t + 1, self.bfs_to_pol_idx]
        rq = self.clip.root_quat_w[t : t + 1]
        v_b = quat_apply_inverse(rq, self.clip.root_lin_vel_w[t : t + 1])
        w_b = quat_apply_inverse(rq, self.clip.root_ang_vel_w[t : t + 1])
        c = self.clip.contact_label[t : t + 1]
        if int(t_idx) >= self.clip.length:
            # Post-trajectory standing hold: decay residual terminal sway velocity to zero so robot stands rock-still!
            over = float(int(t_idx) - (self.clip.length - 1))
            vel_decay = max(0.0, 1.0 - over / 5.0)
            v_b = v_b * vel_decay
            w_b = w_b * vel_decay
            if float(c.item()) < 0.5:
                c = torch.zeros_like(c)
        return torch.cat([q_ref, v_b, w_b, c], dim=-1)

    def _ingest_onboard_obstacles_w(
        self,
        obstacles_b: list[tuple[float, float, float]],
        *,
        T_W_torso: np.ndarray,
        est_box_xy_w: np.ndarray,
        instant_confirm: bool = False,
    ) -> None:
        """Fuse Gemini 335 D2C non-cardboard 3D obstacle detections into persistent LIO-world 2D obstacle memory."""
        R_wt_2d = T_W_torso[:2, :2]
        p_wt_2d = T_W_torso[:2, 3]
        for xb, yb, rad_m in obstacles_b:
            if math.hypot(float(xb), float(yb)) < 0.36:
                continue
            obs_w = R_wt_2d @ np.array([float(xb), float(yb)], dtype=np.float64) + p_wt_2d
            # Never register the target CarryBox itself as an obstacle
            if float(np.linalg.norm(obs_w - est_box_xy_w)) < 0.36:
                continue
            matched = None
            best_d = 0.38
            for entry in self._world_obstacles:
                d_e = float(np.linalg.norm(obs_w - entry["xy"]))
                if d_e < best_d:
                    best_d = d_e
                    matched = entry
            if matched is not None:
                prev_hits = int(matched["hits"])
                alpha = max(0.04, 1.0 / float(prev_hits + 1))
                matched["xy"] = (1.0 - alpha) * matched["xy"] + alpha * obs_w
                matched["r"] = (1.0 - alpha) * float(matched["r"]) + alpha * float(rad_m)
                matched["hits"] = prev_hits + (2 if instant_confirm else 1)
                matched["last_step"] = self.step_count
            elif len(self._world_obstacles) < 24:
                self._world_obstacles.append(
                    {
                        "uid": self._next_obs_uid,
                        "xy": obs_w,
                        "r": float(rad_m),
                        "hits": (2 if instant_confirm else 1),
                        "last_step": self.step_count,
                    }
                )
                self._next_obs_uid += 1

    def _get_confirmed_obstacles_in_torso(
        self,
        anc_p: Tensor,
        anc_q: Tensor,
        *,
        exclude_xy_b: np.ndarray | None = None,
    ) -> list[tuple[int, float, float, float]]:
        """Project confirmed (`hits >= 2`) world obstacles into current `torso_link` XY `(uid, x_b, y_b, radius_m)`."""
        if not self._world_obstacles:
            return []
        ap = anc_p[0].detach().cpu().numpy().astype(np.float64)
        aq = anc_q[0].detach().cpu().numpy().astype(np.float64)
        w, x, y, z = float(aq[0]), float(aq[1]), float(aq[2]), float(aq[3])
        c_yaw = 1.0 - 2.0 * (y * y + z * z)
        s_yaw = 2.0 * (x * y + w * z)
        n_cs = max(math.hypot(c_yaw, s_yaw), 1e-8)
        c_yaw, s_yaw = c_yaw / n_cs, s_yaw / n_cs

        out: list[tuple[int, float, float, float]] = []
        for entry in self._world_obstacles:
            if int(entry["hits"]) < 2:
                continue
            dx = float(entry["xy"][0] - ap[0])
            dy = float(entry["xy"][1] - ap[1])
            xb = c_yaw * dx + s_yaw * dy
            yb = -s_yaw * dx + c_yaw * dy
            if exclude_xy_b is not None and math.hypot(xb - float(exclude_xy_b[0]), yb - float(exclude_xy_b[1])) < 0.30:
                continue
            out.append((int(entry["uid"]), xb, yb, float(entry["r"])))
        return out

    @staticmethod
    def _seg_point_dist_2d(ax: float, ay: float, bx: float, by: float, px: float, py: float) -> float:
        dx = bx - ax
        dy = by - ay
        l2 = dx * dx + dy * dy
        if l2 < 1e-10:
            return math.hypot(px - ax, py - ay)
        t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / l2))
        return math.hypot(px - (ax + t * dx), py - (ay + t * dy))

    @staticmethod
    def _torso_frame_2d_np(anc_p: Tensor, anc_q: Tensor) -> tuple[np.ndarray, float, float, float]:
        """Extract `(p_rob_w_xy, cos_yaw, sin_yaw, yaw_rad)` from `torso_link` pose tensor."""
        ap = anc_p[0].detach().cpu().numpy().astype(np.float64)
        aq = anc_q[0].detach().cpu().numpy().astype(np.float64)
        w, x, y, z = float(aq[0]), float(aq[1]), float(aq[2]), float(aq[3])
        c_yaw = 1.0 - 2.0 * (y * y + z * z)
        s_yaw = 2.0 * (x * y + w * z)
        n_cs = max(math.hypot(c_yaw, s_yaw), 1e-8)
        c_yaw, s_yaw = c_yaw / n_cs, s_yaw / n_cs
        return ap[:2].copy(), c_yaw, s_yaw, math.atan2(s_yaw, c_yaw)

    def _get_confirmed_obstacles_world(
        self,
        *,
        exclude_xy_w: np.ndarray | None = None,
    ) -> list[tuple[float, float, float]]:
        """Return confirmed (`hits >= 2`) world-frame 2D obstacles `(x_w, y_w, radius_m)`."""
        out: list[tuple[float, float, float]] = []
        for entry in self._world_obstacles:
            if int(entry["hits"]) < 2:
                continue
            ox, oy = float(entry["xy"][0]), float(entry["xy"][1])
            if exclude_xy_w is not None and math.hypot(ox - float(exclude_xy_w[0]), oy - float(exclude_xy_w[1])) < 0.30:
                continue
            out.append((ox, oy, float(entry["r"])))
        return out

    def _path_remaining_clear_w(
        self,
        rob_xy_w: np.ndarray,
        path_w: np.ndarray,
        obs_w: list[tuple[float, float, float]],
        min_req: float,
    ) -> bool:
        """Check whether interior points of cached world path ahead of `rob_xy_w` remain collision-free."""
        if path_w.shape[0] <= 2 or not obs_w:
            return True
        diffs = path_w - rob_xy_w[None, :]
        idx_near = int(np.argmin(np.hypot(diffs[:, 0], diffs[:, 1])))
        # Check interior points skipping final 2 points near endpoint standpoint
        sub = path_w[min(idx_near + 1, path_w.shape[0] - 1) : max(idx_near + 1, path_w.shape[0] - 2)]
        for pt in sub:
            if min_point_gap_2d(pt, obs_w) < min_req:
                return False
        return True

    def _compute_empty_hand_world_nav_b(
        self,
        anc_p: Tensor,
        anc_q: Tensor,
        box_xy_b: np.ndarray,
        raw_box_quat_b_wxyz: np.ndarray,
        *,
        fresh_box_ori: bool = True,
    ) -> np.ndarray | None:
        """World-frame A* ESDF + Pure-Pursuit empty-handed obstacle avoidance with heading-gated native grasp handoff."""
        p_rob_w, c_yaw, s_yaw, torso_yaw_w = self._torso_frame_2d_np(anc_p, anc_q)
        bx, by = float(box_xy_b[0]), float(box_xy_b[1])
        d_box = math.hypot(bx, by)
        p_box_w = np.array(
            [p_rob_w[0] + c_yaw * bx - s_yaw * by, p_rob_w[1] + s_yaw * bx + c_yaw * by],
            dtype=np.float64,
        )
        obs_w = self._get_confirmed_obstacles_world(exclude_xy_w=p_box_w)
        if not obs_w:
            self._empty_grasp_face_k = None
            self._empty_native_latch = False
            self._nav_path_w = None
            return None

        # Unlock latches & cached path if the CarryBox was moved live (debounce ONLY while already latched in
        # OnboardDepth native grasp so a single 20ms border-clipped depth spike cannot wipe `_empty_native_latch`!)
        if self._empty_box_ref_w is None:
            box_moved_live = True
            self._empty_box_move_streak = 0
        else:
            box_shift = float(np.linalg.norm(p_box_w - self._empty_box_ref_w))
            if self.onboard_depth_sim and self._empty_native_latch:
                shift_thr = 0.16 if fresh_box_ori else 0.22
                if box_shift > shift_thr:
                    self._empty_box_move_streak += 1
                else:
                    self._empty_box_move_streak = 0
                box_moved_live = self._empty_box_move_streak >= 4
            else:
                self._empty_box_move_streak = 0
                box_moved_live = box_shift > 0.14
        if box_moved_live:
            self._empty_box_ref_w = p_box_w.copy()
            self._empty_box_move_streak = 0
            self._empty_box_yaw_ref_w = None
            self._empty_native_latch = False
            self._empty_grasp_face_k = None
            if self._nav_phase == "empty":
                self._nav_path_w = None

        w, x, y, z = (
            float(raw_box_quat_b_wxyz[0]),
            float(raw_box_quat_b_wxyz[1]),
            float(raw_box_quat_b_wxyz[2]),
            float(raw_box_quat_b_wxyz[3]),
        )
        box_yaw_b = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        meas_box_yaw_w = torso_yaw_w + box_yaw_b
        cos_head = bx / max(d_box, 1e-4)
        # Update face-grid reference yaw modulo pi/2 (C4 symmetry) ONLY on a FRESH unclipped `top_rect` frame
        # centered inside forward FOV (`cos_head >= 0.80`) with unoccluded camera-to-box sightline (`los_gap >= 0.18m`):
        # prevents stale `_world_hold_yaw_w` snapshots or pole-occluded frames from flipping grasp faces mid-detour!
        los_gap = min_chord_gap_2d(p_rob_w, p_box_w, obs_w)
        if self._empty_box_yaw_ref_w is None:
            self._empty_box_yaw_ref_w = meas_box_yaw_w
        elif fresh_box_ori and cos_head >= 0.80 and los_gap >= 0.18:
            d_c4 = ((meas_box_yaw_w - self._empty_box_yaw_ref_w + 0.25 * math.pi) % (0.5 * math.pi)) - 0.25 * math.pi
            self._empty_box_yaw_ref_w += 0.20 * d_c4
        box_yaw_w = self._empty_box_yaw_ref_w
        normals_w = [
            np.array([math.cos(box_yaw_w + k * 0.5 * math.pi), math.sin(box_yaw_w + k * 0.5 * math.pi)], dtype=np.float64)
            for k in range(4)
        ]
        u_box_to_rob_w = (p_rob_w - p_box_w) / max(d_box, 1e-4)
        # Releasing avoidance within `0.88m` unmasks `obj_pos_b` to Tracker -> enforce `cos_head >= 0.85` (+-31 deg)!
        heading_ready = (cos_head >= 0.85) if (d_box <= 0.88) else (cos_head >= 0.45)

        # 1. Maintain active native grasp latch if direct chord remains safe and heading is valid
        p_nat_w = p_box_w + 0.47 * u_box_to_rob_w
        psq_nat_w = p_box_w + 0.58 * u_box_to_rob_w
        if self._empty_native_latch:
            latch_chord_ok = (
                min_chord_gap_2d(p_rob_w, p_box_w, obs_w) >= 0.24
                if d_box <= 0.58
                else (
                    min_chord_gap_2d(p_rob_w, p_nat_w, obs_w) >= 0.35
                    and min_chord_gap_2d(p_rob_w, p_box_w, obs_w) >= 0.28
                )
            )
            if latch_chord_ok and (d_box > 0.88 or cos_head >= 0.72):
                return None
            self._empty_native_latch = False

        # 2. Direct unobstructed native approach check (checked EVERY step -> immediate zero-overshoot handoff once clear!)
        face_align = max(float(nk.dot(u_box_to_rob_w)) for nk in normals_w)
        req_chord_nat = 0.38 if d_box <= 1.25 else 0.54
        if (
            face_align >= 0.78
            and min_point_gap_2d(p_nat_w, obs_w) >= 0.23
            and min_point_gap_2d(psq_nat_w, obs_w) >= 0.23
            and min_chord_gap_2d(p_rob_w, p_nat_w, obs_w) >= req_chord_nat
            and min_chord_gap_2d(p_rob_w, p_box_w, obs_w) >= 0.28
        ):
            if heading_ready:
                self._empty_native_latch = True
                self._nav_path_w = None
                return None
            if d_box <= 0.88:
                self._nav_path_w = None
                return np.array([bx, by], dtype=np.float64)

        # 3. Cached World-Frame A* + ESDF path to best squat-safe grasp face standpoint `pk_w`
        need_replan = (self._nav_phase != "empty") or (self._nav_path_w is None) or (self._nav_goal_w is None)
        p_look_w = p_box_w
        rem_arc = d_box
        if not need_replan and self._nav_path_w is not None and self._nav_goal_w is not None:
            p_look_w, rem_arc, cte = sample_pure_pursuit_target(p_rob_w, self._nav_path_w, lookahead_m=0.62)
            goal_shifted = False
            if self._empty_grasp_face_k is not None:
                cur_pk_w = p_box_w + 0.48 * normals_w[self._empty_grasp_face_k]
                goal_shifted = float(np.linalg.norm(cur_pk_w - self._nav_goal_w)) > 0.12
            obs_changed = (
                goal_shifted
                or (len(obs_w) != self._nav_obs_count)
                or (not self._path_remaining_clear_w(p_rob_w, self._nav_path_w, obs_w, min_req=0.35))
            )
            if cte > 0.34 or (obs_changed and (self.step_count - self._nav_last_replan_step) >= 12):
                need_replan = True

        if need_replan:
            best_score = 1e18
            best_path: np.ndarray | None = None
            best_goal: np.ndarray | None = None
            best_k: int | None = None
            for r_box_try, res_try, sw_try, psq_min_try in ((0.40, 0.08, 0.85, 0.21), (0.36, 0.06, 0.90, 0.18)):
                for k, nk in enumerate(normals_w):
                    pk_w = p_box_w + 0.48 * nk
                    psq_w = p_box_w + 0.58 * nk
                    if (
                        min_point_gap_2d(pk_w, obs_w) < 0.23
                        or min_point_gap_2d(psq_w, obs_w) < psq_min_try
                        or min_chord_gap_2d(pk_w, p_box_w, obs_w) < 0.23
                    ):
                        continue
                    cost_k, path_k = plan_world_path_astar_esdf(
                        p_rob_w,
                        pk_w,
                        obs_w,
                        r_hard=0.43,
                        r_soft=0.61,
                        soft_weight=sw_try,
                        res=res_try,
                        box_obstacle=(float(p_box_w[0]), float(p_box_w[1]), r_box_try),
                        box_keyhole_dir=(float(nk[0]), float(nk[1])),
                        init_heading_xy=(c_yaw, s_yaw),
                    )
                    if path_k is None or cost_k >= 1e8:
                        continue
                    prox_pen = sum(
                        max(0.0, (r_o + 0.55) - math.hypot(float(psq_w[0] - ox), float(psq_w[1] - oy))) * 2.4
                        for ox, oy, r_o in obs_w
                    )
                    hyst_k = -0.45 if (self._empty_grasp_face_k is not None and k == self._empty_grasp_face_k) else 0.0
                    tot = cost_k + prox_pen + hyst_k
                    if tot < best_score:
                        best_score = tot
                        best_path = path_k
                        best_goal = pk_w
                        best_k = k
                if best_path is not None:
                    break

            if best_path is None:
                # Fallback: route directly toward box while avoiding obstacles
                _, best_path = plan_world_path_astar_esdf(
                    p_rob_w, p_box_w, obs_w, r_hard=0.41, r_soft=0.59, soft_weight=0.85, init_heading_xy=(c_yaw, s_yaw)
                )
                best_goal = p_box_w

            if best_path is None:
                return None if heading_ready else np.array([bx, by], dtype=np.float64)

            self._nav_phase = "empty"
            self._nav_path_w = best_path
            self._nav_goal_w = best_goal
            self._empty_grasp_face_k = best_k
            self._nav_obs_count = len(obs_w)
            self._nav_last_replan_step = self.step_count
            p_look_w, rem_arc, _ = sample_pure_pursuit_target(p_rob_w, self._nav_path_w, lookahead_m=0.62)

        # 4. Arrival at chosen open grasp standpoint `pk_w`:
        # Start decelerating/pivoting early (`rem_arc <= 0.38m`) once inside the chosen face's open quadrant so
        # 24-step Generator coasting inertia lands right ON `pk_w` instead of overshooting into adjacent obstacles!
        dist_to_goal = float(np.linalg.norm(p_rob_w - self._nav_goal_w)) if self._nav_goal_w is not None else rem_arc
        in_chosen_quad = (
            True
            if self._empty_grasp_face_k is None
            else (float(normals_w[self._empty_grasp_face_k].dot(u_box_to_rob_w)) >= 0.72)
        )
        if (rem_arc <= 0.24 or dist_to_goal <= 0.24) or (in_chosen_quad and (rem_arc <= 0.38 or dist_to_goal <= 0.34)):
            if heading_ready and min_chord_gap_2d(p_rob_w, p_box_w, obs_w) >= 0.24:
                self._empty_native_latch = True
                self._nav_path_w = None
                return None
            return np.array([bx, by], dtype=np.float64)

        dx_w = float(p_look_w[0] - p_rob_w[0])
        dy_w = float(p_look_w[1] - p_rob_w[1])
        lx_b = c_yaw * dx_w + s_yaw * dy_w
        ly_b = -s_yaw * dx_w + c_yaw * dy_w
        if math.hypot(lx_b, ly_b) < 1e-4:
            return np.array([bx, by], dtype=np.float64)
        return np.array([lx_b, ly_b], dtype=np.float64)

    def _compute_carry_world_nav_b(
        self,
        anc_p: Tensor,
        anc_q: Tensor,
        u_tgt_b_np: np.ndarray,
    ) -> tuple[np.ndarray, float] | None:
        """World-frame A* ESDF + Pure-Pursuit carry navigation into unobstructed C2 placement runway."""
        self._empty_grasp_face_k = None
        self._empty_native_latch = False
        obs_w = self._get_confirmed_obstacles_world(exclude_xy_w=None)
        if not obs_w:
            self._nav_path_w = None
            return None

        p_rob_w, c_yaw, s_yaw, _ = self._torso_frame_2d_np(anc_p, anc_q)
        p_tgt_w = self.target_pos_w[0, :2].detach().cpu().numpy().astype(np.float64)
        utx_b, uty_b = float(u_tgt_b_np[0]), float(u_tgt_b_np[1])
        u_tgt_w = np.array([c_yaw * utx_b - s_yaw * uty_b, s_yaw * utx_b + c_yaw * uty_b], dtype=np.float64)
        un = float(np.linalg.norm(u_tgt_w))
        if un > 1e-6:
            u_tgt_w /= un
        else:
            u_tgt_w = np.array([1.0, 0.0], dtype=np.float64)

        p_stand_w = p_tgt_w - 0.43 * u_tgt_w
        p_runway_w = p_tgt_w - 0.66 * u_tgt_w
        # Prefer 0.66m runway entry if wide clear (prevents 90-deg T-bone), else aim directly at 0.43m placement standpoint
        if min_point_gap_2d(p_runway_w, obs_w) >= 0.40 and min_chord_gap_2d(p_runway_w, p_stand_w, obs_w) >= 0.38:
            p_goal_w = p_runway_w
        else:
            p_goal_w = p_stand_w

        # 1. Keep native placement active once carry detour is done unless a newly seen obstacle / drift threatens the chord
        d_to_stand = float(np.linalg.norm(p_rob_w - p_stand_w))
        if self._carry_nav_done:
            req_keep = 0.38 if d_to_stand > 0.45 else 0.30
            if d_to_stand > 0.34 and min_chord_gap_2d(p_rob_w, p_stand_w, obs_w) < req_keep:
                self._carry_nav_done = False
                self._nav_path_w = None
            else:
                return None

        # 2. Direct unobstructed check EVERY step -> immediate zero-overshoot handoff to native placement once past obstacles!
        req_carry_direct = 0.43 if d_to_stand <= 1.25 else 0.55
        if (
            min_chord_gap_2d(p_rob_w, p_goal_w, obs_w) >= req_carry_direct
            and min_chord_gap_2d(p_rob_w, p_stand_w, obs_w) >= max(0.38, req_carry_direct - 0.05)
            and min_chord_gap_2d(p_rob_w, p_tgt_w, obs_w) >= 0.32
        ):
            self._carry_nav_done = True
            self._nav_path_w = None
            return None

        # 3. Cached World-Frame A* + ESDF path to `p_goal_w`
        need_replan = (
            (self._nav_phase != "carry")
            or (self._nav_path_w is None)
            or (self._nav_goal_w is None)
            or (float(np.linalg.norm(p_goal_w - self._nav_goal_w)) > 0.14)
        )
        p_look_w = p_goal_w
        rem_arc = float(np.linalg.norm(p_goal_w - p_rob_w))
        if not need_replan and self._nav_path_w is not None:
            p_look_w, rem_arc, cte = sample_pure_pursuit_target(p_rob_w, self._nav_path_w, lookahead_m=0.68)
            obs_changed = (len(obs_w) != self._nav_obs_count) or (
                not self._path_remaining_clear_w(p_rob_w, self._nav_path_w, obs_w, min_req=0.37)
            )
            if cte > 0.34 or (obs_changed and (self.step_count - self._nav_last_replan_step) >= 12):
                need_replan = True

        if need_replan:
            _, path_c = plan_world_path_astar_esdf(
                p_rob_w,
                p_goal_w,
                obs_w,
                r_hard=0.435,
                r_soft=0.64,
                soft_weight=1.15,
                res=0.05,
                init_heading_xy=(c_yaw, s_yaw),
            )
            if path_c is None:
                _, path_c = plan_world_path_astar_esdf(
                    p_rob_w, p_stand_w, obs_w, r_hard=0.39, r_soft=0.60, soft_weight=1.15, res=0.05, init_heading_xy=(c_yaw, s_yaw)
                )
            if path_c is None:
                return None
            self._nav_phase = "carry"
            self._nav_path_w = path_c
            self._nav_goal_w = p_goal_w.copy()
            self._nav_obs_count = len(obs_w)
            self._nav_last_replan_step = self.step_count
            p_look_w, rem_arc, _ = sample_pure_pursuit_target(p_rob_w, self._nav_path_w, lookahead_m=0.68)

        # 4. Runway arrival handoff to native Generator alignment & placement
        dist_to_goal = float(np.linalg.norm(p_rob_w - p_goal_w))
        if (rem_arc <= 0.24 or dist_to_goal <= 0.24) and min_chord_gap_2d(p_rob_w, p_stand_w, obs_w) >= 0.34:
            self._carry_nav_done = True
            self._nav_path_w = None
            return None

        dx_w = float(p_look_w[0] - p_rob_w[0])
        dy_w = float(p_look_w[1] - p_rob_w[1])
        lx_b = c_yaw * dx_w + s_yaw * dy_w
        ly_b = -s_yaw * dx_w + c_yaw * dy_w
        if math.hypot(lx_b, ly_b) < 1e-4:
            return None
        return np.array([lx_b, ly_b], dtype=np.float64), float(rem_arc)

    def _single_generator_obs_frame(self, st: dict[str, Tensor]) -> dict[str, Tensor]:
        """Compute current single-frame inputs matching `MotionCommand._get_generator_obs`."""
        tgt_q_w = (
            quat_normalize(quat_mul(self.target_quat_w, self.c4_box_quat_mul))
            if self.c4_box_quat_mul is not None
            else self.target_quat_w
        )
        anc_p = st.get("lio_anchor_pos_w", st["anchor_pos_w"])
        anc_q = st.get("lio_anchor_quat_w", st["anchor_quat_w"])
        t_pos_b, t_ori_b = subtract_frame_transforms(
            anc_p, anc_q, self.target_pos_w, tgt_q_w
        )
        obj_p_b = st.get("gen_obj_pos_b", st["obj_pos_b"])
        obj_ori_b = st.get("gen_obj_quat_b", st["obj_quat_b"])
        true_obj_xy_np = obj_p_b[0, :2].detach().cpu().numpy().astype(np.float64)
        raw_t_pos_xy_np = t_pos_b[0, :2].detach().cpu().numpy().astype(np.float64)
        carry_goal_torso_xy_np = raw_t_pos_xy_np.copy()
        obs_b_list = self._get_confirmed_obstacles_in_torso(
            anc_p,
            anc_q,
            exclude_xy_b=(None if self.has_lifted_box else true_obj_xy_np),
        )

        obs_w_carry = self._get_confirmed_obstacles_world(exclude_xy_w=None) if obs_b_list else []

        def _c2_branch_obs_pen(u_cand_w: np.ndarray) -> float:
            """Evaluate C2 placement runway obstacle penalty in exact flat world XY (invariant to squat torso pitch!)."""
            if not obs_w_carry:
                return 0.0
            p_tw = self.target_pos_w[0, :2].detach().cpu().numpy().astype(np.float64)
            sp43 = p_tw - 0.43 * u_cand_w
            sp70 = p_tw - 0.70 * u_cand_w
            pen = 0.0
            for ox, oy, rad in obs_w_carry:
                d43 = math.hypot(float(sp43[0] - ox), float(sp43[1] - oy))
                d70 = math.hypot(float(sp70[0] - ox), float(sp70[1] - oy))
                d_s = self._seg_point_dist_2d(float(sp70[0]), float(sp70[1]), float(sp43[0]), float(sp43[1]), ox, oy)
                if d43 < rad + 0.34:
                    pen += 8.0 + 4.0 * ((rad + 0.34) - d43)
                else:
                    pen += max(0.0, (rad + 0.46) - d43) * 2.0
                pen += max(0.0, (rad + 0.44) - d_s) * 2.0 + max(0.0, (rad + 0.44) - d70) * 1.2
            return pen

        if self.generator is not None and getattr(self.generator, "c2_canonicalize_target", False):
            o6 = self.generator.quat_to_6d_rotation_col(obj_ori_b)
            if getattr(self.generator, "c2_canonicalize_obj", False):
                o6 = o6 * torch.where(o6[..., 0:1] < 0.0, -1.0, 1.0)
            t6 = self.generator.quat_to_6d_rotation_col(t_ori_b)
            u_box_xy = F.normalize(o6[:, [0, 2]], dim=-1, eps=1e-6)
            u_tgt_raw = F.normalize(t6[:, [0, 2]], dim=-1, eps=1e-6)

            # Unlock latched C2 placement branch & staging corridor if user moves/rotates `target_vis` live
            cur_txy = self.target_pos_w[0, :2].detach().cpu().numpy().copy()
            tq_c = tgt_q_w[0]
            cur_tyaw = math.atan2(
                2.0 * float(tq_c[0] * tq_c[3] + tq_c[1] * tq_c[2]),
                1.0 - 2.0 * float(tq_c[2] ** 2 + tq_c[3] ** 2),
            )
            u_tgt_w_pos = np.array([math.cos(cur_tyaw), math.sin(cur_tyaw)], dtype=np.float64)
            if self._latched_tgt_xy_chk is not None:
                d_t = float(np.linalg.norm(cur_txy - self._latched_tgt_xy_chk))
                dy_t = abs(((cur_tyaw - self._latched_tgt_yaw_chk + math.pi) % (2.0 * math.pi)) - math.pi)
                if d_t > 0.12 or dy_t > math.radians(15.0):
                    self._carry_c2_latched = False
                    self._stage_done = False
                    self._carry_nav_done = False
                    self._nav_path_w = None

            if not self.has_lifted_box:
                self._carry_c2_latched = False
                self._stage_done = False
                self._carry_nav_done = False
                dot_xy = float((o6[0, :4] * t6[0, :4]).sum().item())
                self._c2_tgt_sign = 1.0 if dot_xy >= 0.0 else -1.0
            elif not self._carry_c2_latched:
                # Closest-standpoint C2 branch theorem in `torso_link` (`t_pos_b[:, :2] == p_tgt - p_torso`):
                # Gate near-vs-far on true box-to-target distance `d_box_tgt0`:
                # - Far (`d_box_tgt0 >= 0.72m`): favor near-side approach standpoint & smooth upstream entry (`0.68..0.88m`).
                # - Near (`d_box_tgt0 < 0.72m`): favor <=90-deg shorter rotation arc from `u_box_xy` & step directly onto
                #   the `0.43m` `turn_in_place_v35` placement circle with ZERO outward turn (`w_ori = 0`)!
                v_travel = t_pos_b[0, :2]
                dist_tr = float(v_travel.norm().item())
                d_box_tgt0 = float((t_pos_b[0, :2] - obj_p_b[0, :2]).norm().item())
                self._near_target_pivot = d_box_tgt0 < 0.72
                self._pure_spin_0cm = d_box_tgt0 < 0.12
                if not self._near_target_pivot:
                    u_tr = v_travel / max(dist_tr, 1e-4)
                    base_score = float((0.78 * u_tr + 0.22 * u_box_xy[0]).dot(u_tgt_raw[0]).item())
                    if obs_w_carry:
                        pen_pos = _c2_branch_obs_pen(u_tgt_w_pos)
                        pen_neg = _c2_branch_obs_pen(-u_tgt_w_pos)
                        score = base_score + (pen_neg - pen_pos)
                    else:
                        score = base_score
                else:
                    u_tr = v_travel / max(dist_tr, 1e-4)
                    base_score = float((0.20 * u_tr + 0.80 * u_box_xy[0]).dot(u_tgt_raw[0]).item())
                    if obs_w_carry:
                        pen_pos = _c2_branch_obs_pen(u_tgt_w_pos)
                        pen_neg = _c2_branch_obs_pen(-u_tgt_w_pos)
                        score = base_score + (pen_neg - pen_pos)
                    else:
                        score = base_score
                self._c2_tgt_sign = 1.0 if score >= 0.0 else -1.0
                self._carry_c2_latched = True
                self._latched_tgt_xy_chk = cur_txy
                self._latched_tgt_yaw_chk = cur_tyaw

                u_chosen = u_tgt_raw[0] * self._c2_tgt_sign
                t_al0 = float(v_travel.dot(u_chosen).item())
                t_la0 = float((v_travel - t_al0 * u_chosen).norm().item())
                cross0_deg = math.degrees(math.atan2(t_la0, max(t_al0, -2.0))) if dist_tr > 0.08 else 0.0
                stand_d0 = float((v_travel - 0.43 * u_chosen).norm().item())
                if (cross0_deg <= 25.0 and t_al0 >= 0.36) or stand_d0 < 0.16:
                    # Already inside straight/mild approach cone or right on the 0.43m placement standpoint!
                    self._stage_done = True
                else:
                    self._stage_done = False
                    if self._near_target_pivot:
                        self._stage_L_torso = 0.43
                    elif obs_b_list:
                        self._stage_L_torso = min(0.64, max(0.45, 0.85 * dist_tr))
                    else:
                        ideal_L = min(0.88, max(0.68, 0.68 + 0.20 * ((cross0_deg - 45.0) / 45.0)))
                        self._stage_L_torso = min(ideal_L, max(0.43, 0.88 * dist_tr))
            elif obs_w_carry and (not self._stage_done):
                # If a newly perceived onboard obstacle physically blocks the latched 0.43m placement standpoint while
                # the 180-deg C2 opposite standpoint is unobstructed, flip C2 branch cleanly!
                v_tr_chk = t_pos_b[0, :2]
                if float(v_tr_chk.norm().item()) > 0.60:
                    u_cur_w = u_tgt_w_pos * float(self._c2_tgt_sign)
                    if _c2_branch_obs_pen(u_cur_w) >= 6.0 and _c2_branch_obs_pen(-u_cur_w) < 1.5:
                        self._c2_tgt_sign = -self._c2_tgt_sign
                        self._stage_L_torso = 0.62
                        self._carry_nav_done = False
                        self._nav_path_w = None

            if self._c2_tgt_sign < 0.0:
                q_rz_pi = t_ori_b.new_tensor([[0.0, 0.0, 0.0, 1.0]])
                t_ori_b = quat_normalize(quat_mul(t_ori_b, q_rz_pi))

            if getattr(self.generator, "use_target_ori", False):
                t6_f = self.generator.quat_to_6d_rotation_col(t_ori_b)
                u_tgt_xy = F.normalize(t6_f[:, [0, 2]], dim=-1, eps=1e-6)[0]

                if not self.has_lifted_box:
                    # Empty-handed near-target realignment pickup:
                    # In training episodes, `||target - box|| < 0.25m` with `contact=0` only occurs during terminal
                    # post-placement stand. If the box is sitting on/near the target (`< 0.52m`) but misaligned in yaw
                    # (`> 18 deg`) or displaced (`> 0.16m`), keep virtual `target - box` at 0.58m along `u_tgt_xy`
                    # until lifted so Generator cleanly picks the box up to adjust its pose in place!
                    box_to_tgt0 = t_pos_b[0, :2] - obj_p_b[0, :2]
                    d_bt0 = float(box_to_tgt0.norm().item())
                    cos_al0 = float((u_box_xy[0] * u_tgt_xy).sum().clamp(-1.0, 1.0).item())
                    dpsi0_deg = math.degrees(math.acos(cos_al0))
                    if d_bt0 < 0.52 and (dpsi0_deg > 18.0 or d_bt0 > 0.16):
                        t_pos_b = t_pos_b.clone()
                        t_pos_b[0, :2] = obj_p_b[0, :2] + 0.58 * u_tgt_xy
                elif not self._stage_done:
                    torso_to_tgt = t_pos_b[0, :2]
                    dist_torso_tgt = float(torso_to_tgt.norm().item())
                    t_along = float(torso_to_tgt.dot(u_tgt_xy).item())
                    t_lat = float((torso_to_tgt - t_along * u_tgt_xy).norm().item())
                    t_cross_deg = math.degrees(math.atan2(t_lat, max(t_along, -2.0))) if dist_torso_tgt > 0.08 else 0.0

                    is_near_piv = getattr(self, "_near_target_pivot", False)
                    L_tor = 0.43 if is_near_piv else min(self._stage_L_torso, max(0.43, 0.92 * dist_torso_tgt))
                    torso_stage_delta = torso_to_tgt - L_tor * u_tgt_xy
                    carry_goal_torso_xy_np = torso_stage_delta.detach().cpu().numpy().astype(np.float64)
                    d_t_stage = float(torso_stage_delta.norm().item())

                    if d_t_stage < 0.18 or ((not is_near_piv) and t_along > 0.48 and t_lat < 0.12 and t_cross_deg < 14.0):
                        self._stage_done = True
                        carry_goal_torso_xy_np = (torso_to_tgt - 0.42 * u_tgt_xy).detach().cpu().numpy().astype(np.float64)
                    else:
                        dir_stage = torso_stage_delta / max(d_t_stage, 1e-4)
                        box_to_tgt = t_pos_b[0, :2] - obj_p_b[0, :2]
                        w_st = (
                            min(1.0, max(0.0, (d_t_stage - 0.16) / 0.48))
                            if obs_b_list
                            else min(1.0, max(0.0, (d_t_stage - 0.15) / 0.18))
                        )
                        if is_near_piv:
                            if getattr(self, "_pure_spin_0cm", False):
                                rem_len = max(0.46, d_t_stage + 0.14)
                                carrot_delta = w_st * (rem_len * dir_stage) + (1.0 - w_st) * box_to_tgt
                                t_pos_b = t_pos_b.clone()
                                t_pos_b[0, :2] = obj_p_b[0, :2] + carrot_delta
                                if float(dir_stage.dot(u_tgt_xy).item()) < -0.08:
                                    w_ori_n = min(1.0, max(0.0, (d_t_stage - 0.22) / 0.24))
                                    if w_ori_n > 0.0:
                                        u_blend = F.normalize(w_ori_n * dir_stage + (1.0 - w_ori_n) * u_tgt_xy, dim=-1, eps=1e-6)
                                        yaw_tgt = math.atan2(float(u_tgt_xy[1].item()), float(u_tgt_xy[0].item()))
                                        yaw_bl = math.atan2(float(u_blend[1].item()), float(u_blend[0].item()))
                                        dy_b = ((yaw_bl - yaw_tgt + math.pi) % (2.0 * math.pi)) - math.pi
                                        dq_b = t_ori_b.new_tensor([[math.cos(0.5 * dy_b), 0.0, 0.0, math.sin(0.5 * dy_b)]])
                                        t_ori_b = quat_normalize(quat_mul(dq_b, t_ori_b))
                            else:
                                rem_len = max(0.40, d_t_stage + 0.08)
                                carrot_delta = w_st * (rem_len * dir_stage) + (1.0 - w_st) * box_to_tgt
                                t_pos_b = t_pos_b.clone()
                                t_pos_b[0, :2] = obj_p_b[0, :2] + carrot_delta
                        else:
                            if obs_b_list:
                                rem_len = min(1.10, max(0.48, d_t_stage + 0.22))
                            else:
                                rem_len = max(0.56, d_t_stage + max(0.22, L_tor - 0.35))
                            carrot_delta = w_st * (rem_len * dir_stage) + (1.0 - w_st) * box_to_tgt
                            t_pos_b = t_pos_b.clone()
                            t_pos_b[0, :2] = obj_p_b[0, :2] + carrot_delta

                            w_ori = (
                                min(1.0, max(0.0, (d_t_stage - 0.45) / 0.42))
                                if obs_b_list
                                else min(1.0, max(0.0, (d_t_stage - 0.26) / 0.34))
                            )
                            if w_ori > 0.0:
                                u_blend = F.normalize(w_ori * dir_stage + (1.0 - w_ori) * u_tgt_xy, dim=-1, eps=1e-6)
                                yaw_tgt = math.atan2(float(u_tgt_xy[1].item()), float(u_tgt_xy[0].item()))
                                yaw_bl = math.atan2(float(u_blend[1].item()), float(u_blend[0].item()))
                                dy_b = ((yaw_bl - yaw_tgt + math.pi) % (2.0 * math.pi)) - math.pi
                                dq_b = t_ori_b.new_tensor([[math.cos(0.5 * dy_b), 0.0, 0.0, math.sin(0.5 * dy_b)]])
                                t_ori_b = quat_normalize(quat_mul(dq_b, t_ori_b))
                else:
                    carry_goal_torso_xy_np = (t_pos_b[0, :2] - 0.42 * u_tgt_xy).detach().cpu().numpy().astype(np.float64)

        # World-frame 2D Grid A* + ESDF + Pure-Pursuit obstacle avoidance (approach & carry!)
        self._active_empty_avoid_pose_b = None
        if obs_b_list:
            if not self.has_lifted_box:
                raw_phys_qb = st.get("raw_onboard_obj_quat_b", st.get("raw_obj_quat_b", obj_ori_b))
                raw_q_np = raw_phys_qb[0].detach().cpu().numpy().astype(np.float64)
                fresh_ori = bool(st.get("onboard_fresh_top_rect", True)) if self.onboard_depth_sim else True
                wp_empty = self._compute_empty_hand_world_nav_b(
                    anc_p, anc_q, true_obj_xy_np, raw_q_np, fresh_box_ori=fresh_ori
                )
                if wp_empty is not None:
                    d_wp = float(math.hypot(float(wp_empty[0]), float(wp_empty[1])))
                    u_av = wp_empty / max(d_wp, 1e-4)
                    # Keep `av_dist = 1.15m` (>= 0.85m Tracker `empty_obj_mask` threshold & inside Generator turn-to-pickup manifold!)
                    av_dist = 1.15
                    u_av_t = obj_p_b.new_tensor([float(u_av[0]), float(u_av[1])])
                    new_obj_xy = av_dist * u_av_t
                    obj_p_b = obj_p_b.clone()
                    obj_p_b[0, :2] = new_obj_xy
                    t_pos_b = t_pos_b.clone()
                    t_pos_b[0, :2] = new_obj_xy + 0.85 * u_av_t
                    # Preserve C4 SE(2) covariance: align virtual box & target `+X` with `u_av`
                    yaw_av = math.atan2(float(u_av[1]), float(u_av[0]))
                    oq = obj_ori_b[0]
                    yaw_o = math.atan2(
                        2.0 * float(oq[0] * oq[3] + oq[1] * oq[2]),
                        1.0 - 2.0 * float(oq[2] ** 2 + oq[3] ** 2),
                    )
                    dy_o = ((yaw_av - yaw_o + math.pi) % (2.0 * math.pi)) - math.pi
                    dq_o = obj_ori_b.new_tensor([[math.cos(0.5 * dy_o), 0.0, 0.0, math.sin(0.5 * dy_o)]])
                    obj_ori_b = quat_normalize(quat_mul(dq_o, obj_ori_b))
                    self._active_empty_avoid_pose_b = (obj_p_b.clone(), sugar_rot6d_from_quat(obj_ori_b))
                    tq = t_ori_b[0]
                    yaw_t = math.atan2(
                        2.0 * float(tq[0] * tq[3] + tq[1] * tq[2]),
                        1.0 - 2.0 * float(tq[2] ** 2 + tq[3] ** 2),
                    )
                    dy_t2 = ((yaw_av - yaw_t + math.pi) % (2.0 * math.pi)) - math.pi
                    dq_t2 = t_ori_b.new_tensor([[math.cos(0.5 * dy_t2), 0.0, 0.0, math.sin(0.5 * dy_t2)]])
                    t_ori_b = quat_normalize(quat_mul(dq_t2, t_ori_b))
            else:
                if self.generator is not None and getattr(self.generator, "use_target_ori", False):
                    t6_c2 = self.generator.quat_to_6d_rotation_col(
                        quat_normalize(
                            quat_mul(
                                subtract_frame_transforms(anc_p, anc_q, self.target_pos_w, tgt_q_w)[1],
                                t_ori_b.new_tensor([[0.0, 0.0, 0.0, 1.0]]),
                            )
                        )
                        if self._c2_tgt_sign < 0.0
                        else subtract_frame_transforms(anc_p, anc_q, self.target_pos_w, tgt_q_w)[1]
                    )
                    u_tgt_b_np = F.normalize(t6_c2[:, [0, 2]], dim=-1, eps=1e-6)[0].detach().cpu().numpy().astype(np.float64)
                else:
                    u_tgt_b_np = np.array([1.0, 0.0], dtype=np.float64)
                carry_nav = self._compute_carry_world_nav_b(anc_p, anc_q, u_tgt_b_np)
                if carry_nav is not None:
                    wp_carry, rem_arc = carry_nav
                    d_wp = float(math.hypot(float(wp_carry[0]), float(wp_carry[1])))
                    u_av = wp_carry / max(d_wp, 1e-4)
                    av_len = min(1.05, max(0.75, rem_arc + 0.25))
                    u_av_t = t_pos_b.new_tensor([float(u_av[0]), float(u_av[1])])
                    t_pos_b = t_pos_b.clone()
                    t_pos_b[0, :2] = obj_p_b[0, :2] + av_len * u_av_t
                    if self.generator is not None and getattr(self.generator, "use_target_ori", False):
                        # Smoothly blend target orientation from path tangent `u_av` into final runway axis `u_tgt_b_np`!
                        w_tan = min(1.0, max(0.0, (rem_arc - 0.16) / 0.50))
                        u_ori_blend = w_tan * u_av + (1.0 - w_tan) * u_tgt_b_np
                        ub_n = float(np.linalg.norm(u_ori_blend))
                        u_ori_blend = (u_ori_blend / ub_n) if ub_n > 1e-4 else u_av
                        t6_cur = self.generator.quat_to_6d_rotation_col(t_ori_b)
                        yaw_cur = math.atan2(float(t6_cur[0, 2].item()), float(t6_cur[0, 0].item()))
                        yaw_bl = math.atan2(float(u_ori_blend[1]), float(u_ori_blend[0]))
                        dy_av = ((yaw_bl - yaw_cur + math.pi) % (2.0 * math.pi)) - math.pi
                        dq_av = t_ori_b.new_tensor([[math.cos(0.5 * dy_av), 0.0, 0.0, math.sin(0.5 * dy_av)]])
                        t_ori_b = quat_normalize(quat_mul(dq_av, t_ori_b))

        # Generator always expects 29-DoF joints in IsaacLab BFS order (`robot_joint_pos`)
        q_bfs = st["q"][:, self.pol_to_bfs_idx]
        return {
            "obj_pos_b": obj_p_b,
            "obj_ori_b": obj_ori_b,
            "joint_pos": q_bfs,
            "project_gravity": st["project_gravity"],
            "target_obj_pos_b": t_pos_b,
            "target_obj_ori_b": t_ori_b,
            "last_command": self.last_command.squeeze(1),
        }

    def _fill_generator_obs_buffer(self, st: dict[str, Tensor]) -> None:
        cur = self._single_generator_obs_frame(st)
        L = next(iter(self.gen_obs_buffer.values())).shape[1]
        for k, val in cur.items():
            self.gen_obs_buffer[k] = val.unsqueeze(1).repeat(1, L, 1).clone()

    def _update_generator_obs_buffer(self, st: dict[str, Tensor]) -> None:
        cur = self._single_generator_obs_frame(st)
        for k, val in cur.items():
            if self.gen_obs_buffer[k].shape[1] > 1:
                self.gen_obs_buffer[k][:, :-1] = self.gen_obs_buffer[k][:, 1:].clone()
            self.gen_obs_buffer[k][:, -1] = val

    def _predict_raw_generator_plan_from_buf(
        self,
        obs_buf: dict[str, Tensor],
        *,
        drop_last_action: bool = False,
    ) -> Tensor:
        gen_obs = self._GeneratorObs(
            obj_pos_b=obs_buf["obj_pos_b"],
            obj_ori_b=obs_buf["obj_ori_b"],
            joint_pos=obs_buf["joint_pos"],
            project_gravity=obs_buf["project_gravity"],
            target_obj_pos_b=obs_buf["target_obj_pos_b"],
            target_obj_ori_b=obs_buf["target_obj_ori_b"],
            last_command=obs_buf["last_command"],
        )
        # `t_ori_b` is already folded via stateful 10-deg hysteresis `_c2_tgt_sign` in `_single_generator_obs_frame`
        c2_hyst = 10.0 if getattr(self.generator, "c2_canonicalize_target", False) else 0.0
        pred_kw: dict[str, Any] = {}
        if drop_last_action:
            pred_kw["drop_last_action"] = True
        if c2_hyst > 0.0:
            pred_kw["c2_hysteresis_margin"] = c2_hyst
        with torch.no_grad():
            return self.generator.predict(gen_obs, **pred_kw)  # (1, L_act, 36) where [:29] is in IsaacLab BFS order

    def _predict_raw_generator_plan(self, *, drop_last_action: bool = False) -> Tensor:
        return self._predict_raw_generator_plan_from_buf(
            self.gen_obs_buffer, drop_last_action=drop_last_action
        )

    def _install_generator_plan(
        self,
        pred_bfs: Tensor,
        *,
        delta_k: int = 0,
        old_tail_bfs: Tensor | None = None,
    ) -> None:
        """Install plan with optional async phase offset `delta_k` & aligned cross-fade on `[:35]`."""
        pred_bfs = pred_bfs.clone()
        dk = min(max(0, int(delta_k)), int(pred_bfs.shape[1]) - 1)
        if old_tail_bfs is not None and old_tail_bfs.shape[1] > 0:
            rem_new = int(pred_bfs.shape[1]) - dk
            k_fade = min(int(old_tail_bfs.shape[1]), rem_new)
            if k_fade > 0:
                alphas = torch.arange(1, k_fade + 1, dtype=pred_bfs.dtype, device=pred_bfs.device).view(1, k_fade, 1) / float(
                    k_fade + 1
                )
                pred_bfs[:, dk : dk + k_fade, :35] = (
                    (1.0 - alphas) * old_tail_bfs[:, :k_fade, :35] + alphas * pred_bfs[:, dk : dk + k_fade, :35]
                )
        self.gen_cmd_buffer_bfs = pred_bfs
        q_cmd_pol = pred_bfs[..., :29][:, :, self.bfs_to_pol_idx]
        self.gen_cmd_buffer = torch.cat([q_cmd_pol, pred_bfs[..., 29:]], dim=-1)

    def _run_generator_inference(
        self,
        old_tail_bfs: Tensor | None = None,
        *,
        drop_last_action: bool = False,
    ) -> None:
        pred_bfs = self._predict_raw_generator_plan(drop_last_action=drop_last_action)
        self._install_generator_plan(pred_bfs, delta_k=0, old_tail_bfs=old_tail_bfs)

    def trigger_safe_stand(self) -> None:
        """Enter `TRACKER_SAFE_STAND` (Review #5): keep 50Hz Tracker active while smoothly ramping to symmetric stand."""
        if self.is_safe_standing:
            return
        self.is_safe_standing = True
        self.is_latched = True
        self.latch_step = self.step_count
        self._pending_async_gen = None
        self._cancel_async_gen()
        self.latched_target_xy = self.target_pos_w[0, :2].clone()
        self.latched_goal_dist_xy = 999.0
        self.latched_q_pol = self.prev_exec_cmd_36[:, :29].clone()
        self.latched_q_bfs = self.current_cmd_36_bfs[:, :29].clone()
        q_def_pol = self.tracker.default_joint_pos.unsqueeze(0)
        self.latched_target_q_pol = q_def_pol.clone()
        self.latched_target_q_bfs = q_def_pol[:, self.pol_to_bfs_idx].clone()
        self.latched_start_cmd_bfs = self.current_cmd_36_bfs.clone()

    # ------------------------------------------------------------------
    # 50Hz Control Step + 500Hz Inner MuJoCo Physics Substeps
    # ------------------------------------------------------------------

    @torch.no_grad()
    def step(self) -> dict[str, float]:
        """Execute one 50Hz policy control step (`decimation` MuJoCo physics substeps)."""
        assert self.history is not None
        self.sync_target_from_viewer_mocap()
        has_obs_mod = (
            self.onboard_depth_sim
            or self.obj_pos_noise_std > 0.0
            or self.obj_ori_noise_deg > 0.0
            or self.imu_ang_vel_noise_std > 0.0
            or self.cam_delay_steps > 0
            or self.cam_zoh_period > 1
        )
        st_obs = (
            self._cur_obs_st
            if (has_obs_mod and self._cur_obs_st is not None)
            else self._read_mujoco_tensors()
        )

        is_boundary_step = (self.step_count > 0) and self._replanned_prev_step
        self._replanned_prev_step = False
        cmd_jump_rad = (
            float((self.current_cmd_36[0, :29] - self.prev_exec_cmd_36[0, :29]).norm().item())
            if self.step_count > 0
            else 0.0
        )
        self.last_cmd_jump_rad = cmd_jump_rad
        executed_cmd_36_bfs = self.current_cmd_36_bfs.clone()
        self.prev_exec_cmd_36 = self.current_cmd_36.clone()

        # 1. Assemble 510-D `TrackerCfg` observation vector
        tracker_obj_pos_b = st_obs["obj_pos_b"]
        tracker_obj_ori_6d = st_obs["obj_ori_6d"]
        if (
            (not self.has_lifted_box)
            and (self._active_empty_avoid_pose_b is not None)
            and float(self.current_cmd_36[0, 35].item()) < 0.2
        ):
            # Keep Tracker's `empty_obj_mask` (`>= 0.85m`) synchronized with Generator while detouring past blocked faces!
            tracker_obj_pos_b, tracker_obj_ori_6d = self._active_empty_avoid_pose_b
        native_empty_mask = bool(getattr(self.tracker.policy, "empty_obj_mask", False))
        if (
            self.guard_tracker_empty_obj_pos
            and (not native_empty_mask)
            and float(self.current_cmd_36[0, 35].item()) < 0.2
        ):
            # While empty-handed (`contact=0`), keep Tracker's `obj_pos_b` inside its in-distribution
            # approach cone so side/behind boxes (`|y| > 0.35m` or `x < 0.25m`, >5 sigma in `state_rms`)
            # cannot destabilize low-level balance while Generator steers the turn-in-place.
            tracker_obj_pos_b = torch.stack(
                [
                    tracker_obj_pos_b[:, 0].clamp(0.25, 1.80),
                    tracker_obj_pos_b[:, 1].clamp(-0.35, 0.35),
                    tracker_obj_pos_b[:, 2].clamp(-0.85, 0.15),
                ],
                dim=-1,
            )
        obs_510 = torch.cat(
            [
                self.current_cmd_36,
                self.history.base_ang_vel.reshape(1, -1),
                self.history.joint_pos_rel.reshape(1, -1),
                self.history.joint_vel_rel.reshape(1, -1),
                self.history.actions.reshape(1, -1),
                self.history.project_gravity.reshape(1, -1),
                tracker_obj_pos_b,
                tracker_obj_ori_6d,
            ],
            dim=-1,
        )

        # 2. Tracker forward pass -> raw action `a` (1, 29) -> optional delay/EMA -> PD target `q_target`
        raw_action = self.tracker.policy.act_inference(obs_510)
        raw_act_np = raw_action[0].detach().cpu().numpy().astype(np.float64)
        if self.action_delay_steps > 0:
            if not self._action_delay_seeded:
                self._action_delay_queue = [raw_act_np.copy() for _ in range(self.action_delay_steps)]
                self._action_delay_seeded = True
            exec_act_np = self._action_delay_queue.pop(0)
            self._action_delay_queue.append(raw_act_np)
        else:
            exec_act_np = raw_act_np
        if self.action_ema_alpha < 1.0:
            if self._ema_action_np is None:
                self._ema_action_np = exec_act_np.copy()
            else:
                a_f = self.action_ema_alpha
                self._ema_action_np = a_f * exec_act_np + (1.0 - a_f) * self._ema_action_np
            exec_act_np = self._ema_action_np
        q_target_np = self.q_def_np + self.scale_np * exec_act_np
        q_prev_np = self._prev_q_target_np if self._prev_q_target_np is not None else q_target_np

        # 3. Step MuJoCo physics `decimation` times with 500Hz implicit PD (`ImplicitActuatorCfg` isomorphic)
        ov_adr = self.obj_dof_adr
        ang_damp = float(self.spec.angular_damping)
        lin_damp = float(getattr(self.spec, "linear_damping", 0.0))
        obj_mass_val = float(self.mj_model.body_mass[self.obj_body_id]) if self.obj_body_id >= 0 else 0.0
        use_interp = self.substep_interp and self.decimation > 1
        use_sub_delay = self.action_delay_substeps > 0
        if self._use_implicit_pos_actuators and not use_interp and not use_sub_delay:
            self.mj_data.ctrl[self.pol_ctrl_ids] = q_target_np
        for sub_i in range(self.decimation):
            if use_interp:
                frac = float(sub_i + 1) / float(self.decimation)
                q_cmd_sub = (1.0 - frac) * q_prev_np + frac * q_target_np
            else:
                q_cmd_sub = q_target_np
            if use_sub_delay:
                q_sub_np = self._substep_q_delay_queue.pop(0)
                self._substep_q_delay_queue.append(q_cmd_sub.copy())
            else:
                q_sub_np = q_cmd_sub
            if self._use_implicit_pos_actuators:
                if use_interp or use_sub_delay:
                    self.mj_data.ctrl[self.pol_ctrl_ids] = q_sub_np
            else:
                q_cur = self.mj_data.qpos[self.pol_qpos_adrs]
                qd_cur = self.mj_data.qvel[self.pol_dof_adrs]
                tau = np.clip(
                    self.kp_np * (q_sub_np - q_cur) - self.kd_np * qd_cur,
                    -self.eff_np,
                    self.eff_np,
                )
                self.mj_data.ctrl[self.pol_ctrl_ids] = tau
            if lin_damp > 0.0 and obj_mass_val > 0.0:
                v_obj_w = self.mj_data.qvel[ov_adr : ov_adr + 3]
                self.mj_data.qfrc_applied[ov_adr : ov_adr + 3] = -lin_damp * obj_mass_val * v_obj_w
            if ang_damp > 0.0:
                w_obj_b = self.mj_data.qvel[ov_adr + 3 : ov_adr + 6]
                self.mj_data.qfrc_applied[ov_adr + 3 : ov_adr + 6] = -ang_damp * (self.obj_inertia_body_np @ w_obj_b)
            mujoco.mj_step(self.mj_model, self.mj_data)
            if self._clutter_geom_ids and int(self.mj_data.ncon) > 0:
                for c_i in range(int(self.mj_data.ncon)):
                    con = self.mj_data.contact[c_i]
                    g1, g2 = int(con.geom1), int(con.geom2)
                    if (g1 in self._clutter_geom_ids or g2 in self._clutter_geom_ids) and float(con.dist) <= 1e-4:
                        # Ignore static clutter resting on floor if ever movable; count all robot/CarryBox vs clutter contacts!
                        other_g = g2 if (g1 in self._clutter_geom_ids) else g1
                        other_name = mujoco.mj_id2name(self.mj_model, mujoco.mjtObj.mjOBJ_GEOM, other_g) or ""
                        if other_name != "floor":
                            self.total_clutter_contacts += 1
        self._prev_q_target_np = q_target_np.copy()

        # 4. Advance step counter, rolling 5-step proprioception history & next reference command
        self.step_count += 1
        self.last_action = raw_action.clone()
        st_next = self._read_mujoco_tensors()
        st_next_obs = self._noisy_obs_state(st_next)
        if self.onboard_depth_sim:
            if not _HAS_SIM2REAL:
                raise RuntimeError("`onboard_depth_sim=True` requires optional `scripts.sim2real` perception package.")
            st_next_obs = self._render_and_fuse_onboard_sensors(
                st_next_obs,
                contact_intent=float(executed_cmd_36_bfs[0, 35].item()),
                is_reset=False,
            )
        elif self.cam_delay_steps > 0 or self.cam_zoh_period > 1:
            raw_cam = (
                st_next_obs["obj_pos_b"].clone(),
                st_next_obs["obj_quat_b"].clone(),
                st_next_obs["obj_ori_6d"].clone(),
            )
            if self.cam_delay_steps > 0:
                arrived_cam = self._cam_obs_queue.pop(0)
                self._cam_obs_queue.append(raw_cam)
            else:
                arrived_cam = raw_cam
            if self._latched_cam_obs is None or (self.step_count % self.cam_zoh_period == 0):
                self._latched_cam_obs = arrived_cam
            st_next_obs = dict(st_next_obs)
            st_next_obs["obj_pos_b"] = self._latched_cam_obs[0]
            st_next_obs["obj_quat_b"] = self._latched_cam_obs[1]
            st_next_obs["obj_ori_6d"] = self._latched_cam_obs[2]
        self._cur_obs_st = st_next_obs

        self.history = TrackerHistoryState(
            base_ang_vel=torch.cat([self.history.base_ang_vel[:, 1:], st_next_obs["base_ang_vel"].unsqueeze(1)], dim=1),
            joint_pos_rel=torch.cat([self.history.joint_pos_rel[:, 1:], st_next_obs["joint_pos_rel"].unsqueeze(1)], dim=1),
            joint_vel_rel=torch.cat([self.history.joint_vel_rel[:, 1:], st_next_obs["joint_vel_rel"].unsqueeze(1)], dim=1),
            actions=torch.cat([self.history.actions[:, 1:], self.last_action.unsqueeze(1)], dim=1),
            project_gravity=torch.cat([self.history.project_gravity[:, 1:], st_next_obs["project_gravity"].unsqueeze(1)], dim=1),
        )

        obj_z = float(st_next["obj_pos_w"][0, 2].item())
        obj_speed = float(st_next["obj_lin_vel_w"].norm(dim=-1).item())
        goal_dist_xy = float((st_next["obj_pos_w"][0, :2] - self.target_pos_w[0, :2]).norm().item())
        goal_dist = float((st_next["obj_pos_w"] - self.target_pos_w).norm(dim=-1).item())
        qvel_norm = float(st_next["qd"].norm(dim=-1).item())

        obj_z_ctrl = float(st_next_obs.get("onboard_obj_z", obj_z))
        self.max_obj_z = max(self.max_obj_z, obj_z_ctrl)
        if obj_z_ctrl > self.rest_obj_z + 0.06:
            self.has_lifted_box = True

        # Evaluation isolation: record pre-latch placement accuracy the first time the lifted box settles
        if self.has_lifted_box and self.first_settle_step < 0:
            if obj_z < self.rest_obj_z + 0.03 and obj_speed < 0.05:
                self._snap_settle_counter += 1
                if self._snap_settle_counter >= 5:
                    self.first_settle_step = self.step_count
                    self.placement_err_xy_at_settle = goal_dist_xy
            else:
                self._snap_settle_counter = 0

        if self.mode == "autonomous":
            # M1.0: Push executed cmd into FIFO so `self.last_command` strictly reflects `t - cmd_lag_steps`
            self._push_cmd_exec_hist(executed_cmd_36_bfs)
            self._update_generator_obs_buffer(st_next_obs)

            escaped_this_step = False
            unlocked_this_step = False

            oq_w = st_next.get("raw_obj_quat_w", st_next["obj_quat_w"])[0]
            tq_w = self.target_quat_w[0]
            obj_yaw_w = math.atan2(
                2.0 * float(oq_w[0] * oq_w[3] + oq_w[1] * oq_w[2]),
                1.0 - 2.0 * float(oq_w[2] ** 2 + oq_w[3] ** 2),
            )
            tgt_yaw_w = math.atan2(
                2.0 * float(tq_w[0] * tq_w[3] + tq_w[1] * tq_w[2]),
                1.0 - 2.0 * float(tq_w[2] ** 2 + tq_w[3] ** 2),
            )
            dyaw_raw = ((tgt_yaw_w - obj_yaw_w + math.pi) % (2.0 * math.pi)) - math.pi
            goal_yaw_err_c2_deg = abs(math.degrees(0.5 * math.atan2(math.sin(2.0 * dyaw_raw), math.cos(2.0 * dyaw_raw))))

            # M1.3: Check drag-away / target-rotate unlock when latched (with hysteresis so relaxed latch threshold cannot chatter)
            target_moved = (
                float((self.target_pos_w[0, :2] - self.latched_target_xy).norm().item()) > 0.18
                if self.is_latched
                else False
            )
            target_rotated = False
            if self.is_latched and self.generator is not None and getattr(self.generator, "use_target_ori", False):
                dt_yaw = ((tgt_yaw_w - self.latched_target_yaw_rad + math.pi) % (2.0 * math.pi)) - math.pi
                if getattr(self.generator, "c2_canonicalize_target", False):
                    dt_yaw = 0.5 * math.atan2(math.sin(2.0 * dt_yaw), math.cos(2.0 * dt_yaw))
                target_rotated = abs(math.degrees(dt_yaw)) > 22.0
            ctrl_goal_dist_xy = float(st_next_obs.get("onboard_goal_dist_xy", goal_dist_xy))
            box_pushed_away = ctrl_goal_dist_xy > max(
                self.settle_latch_xy_thresh + 0.12, self.latched_goal_dist_xy + 0.18
            )
            if self.is_latched and (not self.is_safe_standing) and (target_moved or target_rotated or box_pushed_away):
                self.is_latched = False
                self.settle_counter = 0
                self.has_lifted_box = False
                self._c2_tgt_sign = 0.0
                self._carry_c2_latched = False
                self._stage_done = False
                self._empty_native_latch = False
                self._empty_grasp_face_k = None
                self._carry_nav_done = False
                self._nav_path_w = None
                self._c4_yaw_offset_rad = None
                self.max_obj_z = obj_z_ctrl
                self.first_settle_step = -1
                self._snap_settle_counter = 0
                o_adr_u = self.obj_qpos_adr
                self._empty_ref_obj_xy = self.mj_data.qpos[o_adr_u : o_adr_u + 2].astype(np.float64, copy=True)
                q_ou = self.mj_data.qpos[o_adr_u + 3 : o_adr_u + 7]
                self._empty_ref_obj_yaw_deg = math.degrees(
                    math.atan2(2.0 * (q_ou[0] * q_ou[3] + q_ou[1] * q_ou[2]), 1.0 - 2.0 * (q_ou[2] ** 2 + q_ou[3] ** 2))
                )
                self._pending_drop_last_action = False
                unlocked_this_step = True
                unlock_tail_bfs: Tensor | None = None
                if self._resolve_init_cmd_mode() == "zero_stand":
                    guide_cmd = self._build_stand_cmd_bfs(st_next_obs)
                else:
                    guide_cmd = self._build_walk_guide_cmd_bfs(st_next_obs)
                    if self.start_blend_steps > 0:
                        unlock_tail_bfs = (
                            self._build_stand_cmd_bfs(st_next_obs).unsqueeze(1).repeat(1, self.start_blend_steps, 1)
                        )
                self._init_cmd_exec_hist(guide_cmd)
                self._fill_generator_obs_buffer(st_next_obs)
                self._cancel_async_gen()
                self._run_generator_inference(old_tail_bfs=unlock_tail_bfs)
                self.gen_plan_step = self.step_count
                self.current_cmd_36 = self.gen_cmd_buffer[:, 0, :].clone()
                self.current_cmd_36_bfs = self.gen_cmd_buffer_bfs[:, 0, :].clone()

            if self.is_latched:
                # Smoothly ramp residual velocity/contact to zero over 12 steps & gently recover upright stance
                dt_latch = float(self.step_count - self.latch_step)
                ramp = max(0.0, 1.0 - dt_latch / 12.0)
                u_posture = min(1.0, max(0.0, dt_latch / float(self.latch_posture_ramp_steps)))
                s_posture = 0.5 * (1.0 - math.cos(math.pi * u_posture))
                q_pol_hold = (1.0 - s_posture) * self.latched_q_pol + s_posture * self.latched_target_q_pol
                q_bfs_hold = (1.0 - s_posture) * self.latched_q_bfs + s_posture * self.latched_target_q_bfs
                tail_cmd = self.latched_start_cmd_bfs[:, 29:].clone() * ramp
                tail_cmd[:, 6] = 0.0
                self.current_cmd_36 = torch.cat([q_pol_hold, tail_cmd], dim=-1)
                self.current_cmd_36_bfs = torch.cat([q_bfs_hold, tail_cmd], dim=-1)
            elif not unlocked_this_step:
                # M1.3: Task-completion steady-state latch (avoids Catch-22 deadlock while recovering bent posture)
                if self.enable_settle_latch and self.spec.task_name == "CarryBox":
                    contact_val = float(executed_cmd_36_bfs[0, 35].item())
                    proj_grav_z = float(st_next["project_gravity"][0, 2].item())
                    pel_z = float(st_next_obs.get("onboard_pelvis_z", st_next["root_pos_w"][0, 2].item()))
                    ankle_z_chk = float(st_next_obs.get("onboard_max_ankle_z", st_next["max_ankle_z"]))
                    obj_z_chk = float(st_next_obs.get("onboard_obj_z", obj_z))
                    obj_spd_chk = float(st_next_obs.get("onboard_obj_speed", obj_speed))
                    spd_lim = 0.15 if self.onboard_depth_sim else 0.06
                    effective_lift = self.max_obj_z > (self.rest_obj_z + 0.15)
                    cond_box = (
                        self.has_lifted_box
                        and effective_lift
                        and (obj_z_chk < self.rest_obj_z + 0.04)
                        and (obj_spd_chk < spd_lim)
                        and (ctrl_goal_dist_xy < self.settle_latch_xy_thresh)
                    )
                    cond_rel = contact_val < 0.25
                    cond_rob = (
                        (pel_z >= 0.58)
                        and (proj_grav_z <= -0.90)
                        and (ankle_z_chk <= 0.085)
                    )
                    if cond_box and cond_rel and cond_rob:
                        self.settle_counter += 1
                    elif cond_box:
                        self.settle_counter = max(0, self.settle_counter - 1)
                    else:
                        self.settle_counter = 0

                    if cond_box and cond_rel and cond_rob and self.settle_counter >= self.settle_latch_frames:
                        self.is_latched = True
                        self.latch_step = self.step_count
                        self.latched_target_xy = self.target_pos_w[0, :2].clone()
                        self.latched_target_yaw_rad = float(tgt_yaw_w)
                        self.latched_goal_dist_xy = float(ctrl_goal_dist_xy)
                        # Bumpless transfer at t_latch, smoothly converging to symmetric default stand
                        self.latched_q_pol = self.prev_exec_cmd_36[:, :29].clone()
                        self.latched_q_bfs = executed_cmd_36_bfs[:, :29].clone()
                        q_def_pol = self.tracker.default_joint_pos.unsqueeze(0)
                        self.latched_target_q_pol = q_def_pol.clone()
                        self.latched_target_q_bfs = q_def_pol[:, self.pol_to_bfs_idx].clone()
                        self.latched_start_cmd_bfs = executed_cmd_36_bfs.clone()

                # M1.3: KISS deadlock escape when stuck static pre-pickup for 3 blocks (60 steps)
                if (not self.is_latched) and self.enable_deadlock_escape and (not self.has_lifted_box) and (goal_dist_xy > 0.20):
                    cmd_v_xy = float(executed_cmd_36_bfs[0, 29:31].norm().item())
                    cmd_w = float(executed_cmd_36_bfs[0, 32:35].norm().item())
                    if cmd_v_xy < 0.08 and cmd_w < 0.10 and qvel_norm < 0.35:
                        self.deadlock_counter += 1
                    else:
                        self.deadlock_counter = 0
                    if self.deadlock_counter >= 60:
                        self.deadlock_counter = 0
                        self.deadlock_escapes += 1
                        new_seed = (self.active_seed or 0) + 1009 * self.deadlock_escapes + self.step_count
                        self._set_rng_seed(new_seed)
                        guide_cmd = self._build_walk_guide_cmd_bfs(st_next)
                        esc_tail_bfs = (
                            self._build_stand_cmd_bfs(st_next).unsqueeze(1).repeat(1, self.start_blend_steps, 1)
                            if self.start_blend_steps > 0
                            else None
                        )
                        self._init_cmd_exec_hist(guide_cmd)
                        self._fill_generator_obs_buffer(st_next)
                        self._run_generator_inference(old_tail_bfs=esc_tail_bfs)
                        self.gen_plan_step = self.step_count
                        self.current_cmd_36 = self.gen_cmd_buffer[:, 0, :].clone()
                        self.current_cmd_36_bfs = self.gen_cmd_buffer_bfs[:, 0, :].clone()
                        escaped_this_step = True

                if self.is_latched:
                    tail_cmd = self.latched_start_cmd_bfs[:, 29:].clone()
                    tail_cmd[:, 6] = 0.0
                    self.current_cmd_36 = torch.cat([self.latched_q_pol, tail_cmd], dim=-1)
                    self.current_cmd_36_bfs = torch.cat([self.latched_q_bfs, tail_cmd], dim=-1)
                elif not escaped_this_step:
                    # Detect dynamic live box drag/spin while empty-handed so Generator breaks straight-walk
                    # `last_action` inertia on the next replan (uses the model's trained cross-attention mask).
                    if self.spec.task_name == "CarryBox":
                        if self.onboard_depth_sim and self._latched_lio_anchor is not None:
                            _, _, T_W_t_cur = self._latched_lio_anchor
                            ob_p_b = st_next_obs["obj_pos_b"][0].detach().cpu().numpy().astype(np.float64)
                            ob_q_b = st_next_obs.get("raw_onboard_obj_quat_b", st_next_obs["obj_quat_b"])[0].detach().cpu().numpy().astype(np.float64)
                            cur_xy_d = (T_W_t_cur[:3, :3] @ ob_p_b + T_W_t_cur[:3, 3])[:2]
                            R_w_ob = T_W_t_cur[:3, :3] @ quat_to_rotmat_np(ob_q_b)
                            cur_yaw_d = math.degrees(math.atan2(float(R_w_ob[1, 0]), float(R_w_ob[0, 0])))
                        else:
                            o_adr_d = self.obj_qpos_adr
                            cur_xy_d = self.mj_data.qpos[o_adr_d : o_adr_d + 2]
                            q_od = self.mj_data.qpos[o_adr_d + 3 : o_adr_d + 7]
                            cur_yaw_d = math.degrees(
                                math.atan2(
                                    2.0 * (q_od[0] * q_od[3] + q_od[1] * q_od[2]),
                                    1.0 - 2.0 * (q_od[2] ** 2 + q_od[3] ** 2),
                                )
                            )
                        cur_c_d = float(executed_cmd_36_bfs[0, 35].item())
                        if cur_c_d >= 0.2 or self.is_latched or self.has_lifted_box or obj_z > self.rest_obj_z + 0.08:
                            self._empty_ref_obj_xy = cur_xy_d.astype(np.float64, copy=True)
                            self._empty_ref_obj_yaw_deg = cur_yaw_d
                        elif self._empty_ref_obj_xy is not None:
                            d_box_xy = float(np.linalg.norm(cur_xy_d - self._empty_ref_obj_xy))
                            d_box_yaw = abs(((cur_yaw_d - self._empty_ref_obj_yaw_deg + 180.0) % 360.0) - 180.0)
                            if (d_box_xy > 0.15 or d_box_yaw > 20.0) and (self.step_count - self._last_drop_step >= 15):
                                self._pending_drop_last_action = True
                                self._empty_ref_obj_xy = cur_xy_d.astype(np.float64, copy=True)
                                self._empty_ref_obj_yaw_deg = cur_yaw_d
                                self._last_drop_step = self.step_count

                    # Deliver completed real background-thread Generator plan (zero main-thread freeze!)
                    if self._async_gen_future is not None:
                        trig_s, fut = self._async_gen_future
                        buf_near_end = (self.step_count - self.gen_plan_step) >= (int(self.gen_cmd_buffer.shape[1]) - 2)
                        if fut.done() or buf_near_end:
                            self._async_gen_future = None
                            pred_async = fut.result()
                            dk = self.step_count - trig_s
                            old_tail_bfs: Tensor | None = None
                            if self.crossfade_steps > 0:
                                eff_cf = max(int(self.crossfade_steps), min(10, int(dk)))
                                s0 = min(int(self.step_count - self.gen_plan_step), int(self.gen_cmd_buffer_bfs.shape[1]))
                                s1 = min(int(self.gen_cmd_buffer_bfs.shape[1]), s0 + eff_cf)
                                if s1 > s0:
                                    old_tail_bfs = self.gen_cmd_buffer_bfs[:, s0:s1, :].clone()
                            self._install_generator_plan(pred_async, delta_k=dk, old_tail_bfs=old_tail_bfs)
                            self.gen_plan_step = trig_s
                            self._last_async_deliver_step = self.step_count
                            self._replanned_prev_step = True

                    # Deliver pending simulated-async Generator plan once `gen_async_delay_steps` elapsed
                    if self._pending_async_gen is not None:
                        trig_s, ready_s, pred_async = self._pending_async_gen
                        if self.step_count >= ready_s:
                            self._pending_async_gen = None
                            dk = self.step_count - trig_s
                            old_tail_bfs = None
                            if self.crossfade_steps > 0:
                                s0 = min(int(self.step_count - self.gen_plan_step), int(self.gen_cmd_buffer_bfs.shape[1]))
                                s1 = min(int(self.gen_cmd_buffer_bfs.shape[1]), s0 + self.crossfade_steps)
                                if s1 > s0:
                                    old_tail_bfs = self.gen_cmd_buffer_bfs[:, s0:s1, :].clone()
                            self._install_generator_plan(pred_async, delta_k=dk, old_tail_bfs=old_tail_bfs)
                            self.gen_plan_step = trig_s
                            self._replanned_prev_step = True

                    buf_low = (self.step_count - self.gen_plan_step) >= (int(self.gen_cmd_buffer.shape[1]) - 12)
                    # While actively curving around obstacles, tighten replan cadence to 12 steps (0.24s) while keeping
                    # full `crossfade_steps` (8) for rock-solid bipedal balance and zero coasting overshoot!
                    nav_active = (self._nav_path_w is not None) or (self._active_empty_avoid_pose_b is not None)
                    eff_gen_interval = min(self.generator_call_interval, 12) if nav_active else self.generator_call_interval
                    if (
                        self._gen_executor is not None
                        and self._async_gen_future is None
                        and (
                            self._pending_drop_last_action
                            or (
                                (self.step_count - self.gen_plan_step) >= max(1, eff_gen_interval - 6)
                                and ((self.step_count - self._last_async_deliver_step) >= 8 or buf_low)
                            )
                        )
                    ):
                        obs_snap = {k: v.detach().clone() for k, v in self.gen_obs_buffer.items()}
                        use_drop = self._pending_drop_last_action
                        self._pending_drop_last_action = False
                        self._async_gen_future = (
                            self.step_count,
                            self._gen_executor.submit(
                                self._predict_raw_generator_plan_from_buf,
                                obs_snap,
                                drop_last_action=use_drop,
                            ),
                        )
                    elif (
                        self._gen_executor is None
                        and self._pending_async_gen is None
                        and (self.step_count - self.gen_plan_step) >= eff_gen_interval
                    ):
                        use_drop = self._pending_drop_last_action
                        self._pending_drop_last_action = False
                        if self.gen_async_delay_steps <= 0:
                            old_tail_bfs = None
                            if self.crossfade_steps > 0:
                                s0 = min(int(self.step_count - self.gen_plan_step), int(self.gen_cmd_buffer_bfs.shape[1]))
                                s1 = min(int(self.gen_cmd_buffer_bfs.shape[1]), s0 + self.crossfade_steps)
                                if s1 > s0:
                                    old_tail_bfs = self.gen_cmd_buffer_bfs[:, s0:s1, :].clone()
                            self._run_generator_inference(old_tail_bfs=old_tail_bfs, drop_last_action=use_drop)
                            self.gen_plan_step = self.step_count
                            self._replanned_prev_step = True
                        else:
                            pred_future = self._predict_raw_generator_plan(drop_last_action=use_drop)
                            self._pending_async_gen = (
                                self.step_count,
                                self.step_count + self.gen_async_delay_steps,
                                pred_future,
                            )

                    cmd_idx = min(
                        max(0, int(self.step_count - self.gen_plan_step)),
                        int(self.gen_cmd_buffer.shape[1]) - 1,
                    )
                    self.current_cmd_36 = self.gen_cmd_buffer[:, cmd_idx, :].clone()
                    self.current_cmd_36_bfs = self.gen_cmd_buffer_bfs[:, cmd_idx, :].clone()
        else:
            self.current_cmd_36 = self._get_replay_command(self.step_count)
            self.current_cmd_36_bfs = self._get_clip_command_bfs(self.step_count)

        proj_grav_z_ret = float(st_next["project_gravity"][0, 2].item())
        pelvis_tilt_deg = float(np.degrees(np.arccos(np.clip(-proj_grav_z_ret, -1.0, 1.0))))
        oq_ret = st_next.get("raw_obj_quat_w", st_next["obj_quat_w"])[0]
        tq_ret = self.target_quat_w[0]
        oy_ret = math.atan2(
            2.0 * float(oq_ret[0] * oq_ret[3] + oq_ret[1] * oq_ret[2]),
            1.0 - 2.0 * float(oq_ret[2] ** 2 + oq_ret[3] ** 2),
        )
        ty_ret = math.atan2(
            2.0 * float(tq_ret[0] * tq_ret[3] + tq_ret[1] * tq_ret[2]),
            1.0 - 2.0 * float(tq_ret[2] ** 2 + tq_ret[3] ** 2),
        )
        dy_ret = ((ty_ret - oy_ret + math.pi) % (2.0 * math.pi)) - math.pi
        yaw_err_c2_ret = abs(math.degrees(0.5 * math.atan2(math.sin(2.0 * dy_ret), math.cos(2.0 * dy_ret))))
        return {
            "step": float(self.step_count),
            "sim_time_s": float(self.mj_data.time),
            "pelvis_z": float(st_next["root_pos_w"][0, 2].item()),
            "pelvis_tilt_deg": pelvis_tilt_deg,
            "torso_z": float(st_next["anchor_pos_w"][0, 2].item()),
            "obj_z": obj_z,
            "goal_dist_m": goal_dist,
            "goal_dist_xy_m": goal_dist_xy,
            "goal_yaw_err_c2_deg": yaw_err_c2_ret,
            "contact_cmd": float(self.current_cmd_36[0, 35].item()),
            "cmd_jump_rad": cmd_jump_rad,
            "is_block_boundary": float(is_boundary_step),
            "qvel_norm": qvel_norm,
            "pitch_rate_rads": st_next["torso_pitch_rate"],
            "is_latched": float(self.is_latched),
            "is_safe_standing": float(self.is_safe_standing),
            "has_lifted_box": float(self.has_lifted_box),
            "settled_xy_err_m": float(self.placement_err_xy_at_settle),
            "fusion_state": self.last_fusion_state,
            "vision_pos_err_m": float(self.last_vision_pos_err_m),
            "vision_ori_err_c2_deg": float(self.last_vision_ori_err_c2_deg),
            "clutter_contacts": float(self.total_clutter_contacts),
            "known_obstacles": float(sum(1 for e in self._world_obstacles if int(e["hits"]) >= 2)),
        }
