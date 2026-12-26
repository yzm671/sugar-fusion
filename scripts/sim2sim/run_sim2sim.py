"""Unified CLI Entry Point for Local Windows/Linux MuJoCo Sim-to-Sim Deployment.

Supports all 6 SUGAR loco-manipulation tasks (`CarryBox`, `PushBox`, `KickBox`, `PickBottle`, `StandBottle`, `SitChair`)
and both Sim-to-Sim verification modes:
  1. `--mode replay`     : Single `tracker.pt` tracking a reference trajectory from `data/<TASK>`
  2. `--mode autonomous` : Closed-loop `generator.ckpt` (10Hz) + `tracker.pt` (50Hz) + MuJoCo (500Hz)

Interactive `mujoco.viewer` controls:
  - Press `R` (or Backspace) : Reset robot & object to initial pose
  - Press `Space`            : Pause / Resume physics
  - Double-click green ghost target + `Ctrl + Right-Drag` : Move target goal live during autonomous run!
  - Double-click robot/box + `Ctrl + Right-Drag`          : Apply external push perturbations!
"""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import sys
import time

_FUSION_ROOT = Path(__file__).resolve().parents[2]
if str(_FUSION_ROOT) not in sys.path:
    sys.path.insert(0, str(_FUSION_ROOT))

import mujoco
import numpy as np
import torch

from scripts.sim2sim.policy_runner import MuJoCoSim2SimRunner  # noqa: E402
from scripts.sim2sim.scene_builder import SIM2SIM_TASK_SPECS  # noqa: E402


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Local MuJoCo Sim-to-Sim Deployment for SuperMimic x SUGAR (All 6 Tasks)."
    )
    p.add_argument(
        "--task",
        type=str,
        required=True,
        help=f"SUGAR task name ({', '.join(SIM2SIM_TASK_SPECS.keys())}).",
    )
    p.add_argument(
        "--mode",
        type=str,
        choices=["replay", "autonomous"],
        default=None,
        help="Execution mode: 'replay' (Tracker only) or 'autonomous' (Generator + Tracker). Auto-inferred if omitted.",
    )
    p.add_argument("--tracker_ckpt", type=str, required=True, help="Path to trained 510-D `tracker.pt`.")
    p.add_argument("--generator_ckpt", type=str, default=None, help="Path to trained `generator.ckpt` (for autonomous mode).")
    p.add_argument("--descriptions_dir", type=str, default=None, help="Optional path to extracted `descriptions/` folder.")
    p.add_argument("--motion_folder", type=str, default=None, help="Path to `data/<TASK>` (required for replay; optional for autonomous).")
    p.add_argument("--motion_index", type=int, default=0, help="Trajectory index inside `--motion_folder` (default: 0).")

    p.add_argument("--obj_pos", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"), help="Custom initial object position (m).")
    p.add_argument("--obj_quat", type=float, nargs=4, default=None, metavar=("W", "X", "Y", "Z"), help="Custom initial object quaternion (wxyz).")
    p.add_argument("--target_pos", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"), help="Custom target object position (m).")
    p.add_argument("--target_quat", type=float, nargs=4, default=None, metavar=("W", "X", "Y", "Z"), help="Custom target object quaternion (wxyz).")

    p.add_argument("--sim_dt", type=float, default=0.002, help="MuJoCo physics timestep in seconds (default: 0.002 = 500Hz).")
    p.add_argument("--control_dt", type=float, default=0.02, help="Policy control timestep in seconds (default: 0.02 = 50Hz).")
    p.add_argument("--generator_interval", type=int, default=20, help="Generator replanning interval in 50Hz steps (default: 20 = 0.4s).")
    p.add_argument("--seed", type=int, default=None, help="Optional RNG seed for reproducible diffusion sampling.")
    p.add_argument("--cmd_lag_steps", type=int, default=5, help="Autoregressive `last_command` lag in 50Hz steps (default: 5 = 10Hz stride).")
    p.add_argument("--crossfade_steps", type=int, default=4, help="Short-window cross-fade steps on block boundaries (default: 4; 0 disables).")
    p.add_argument("--init_cmd_mode", type=str, choices=["auto", "walk_guide", "zero_stand"], default="auto", help="Autonomous nominal-stand start `last_command` init mode.")
    p.add_argument("--start_blend_steps", type=int, default=10, help="Linearly blend initial walk_guide command from static stand over N steps (default: 10 = 0.2s; 0 disables).")
    p.add_argument("--settle_latch_xy_thresh", type=float, default=0.55, help="Post-place steady-state latch XY distance threshold in meters (default: 0.55).")
    p.add_argument("--no_settle_latch", action="store_true", help="Disable Phase I steady-state placement latch.")
    p.add_argument("--no_deadlock_escape", action="store_true", help="Disable Phase I pre-pickup deadlock escape.")
    p.add_argument("--canonicalize_box_c4", action="store_true", help="Enable dynamic 4-side C4 box pickup canonicalization (enabled by default for autonomous CarryBox).")
    p.add_argument("--no_canonicalize_box_c4", action="store_true", help="Disable dynamic 4-side C4 box pickup canonicalization (restrict pickup to C2 narrow faces only).")
    p.add_argument("--no_canonicalize_box_upright", action="store_true", help="Disable automatic O(24) upright symmetry canonicalization when a CarryBox gets tipped on its side or flipped upside down.")
    p.add_argument("--action_delay_steps", type=int, default=0, help="Optional simulated control delay in 50Hz steps (e.g. 1 = 20ms; default: 0).")
    p.add_argument("--cam_delay_steps", type=int, default=0, help="Optional simulated camera pose delay in 50Hz steps (e.g. 2 = 40ms; default: 0).")
    p.add_argument("--cam_zoh_period", type=int, default=1, help="Optional camera Zero-Order-Hold period in 50Hz steps (e.g. 2 = 25Hz; default: 1).")
    p.add_argument("--gen_async_delay_steps", type=int, default=0, help="Optional simulated async Generator inference delay in 50Hz steps (e.g. 3 = 60ms; default: 0).")
    p.add_argument("--onboard_depth_sim", action="store_true", help="Calibrated G1 EDU 35-deg bracket + Orbbec Gemini 335 848x480@30fps D2C RGB-D + stereo IR noise + blind-zone palm FK + 10Hz LIO relative target.")
    p.add_argument("--lio_zoh_period", type=int, default=5, help="Simulated FAST-LIO2 odometry ZOH period in 50Hz steps when `--onboard_depth_sim` is active (default: 5 = 10Hz).")
    p.add_argument("--depth_noise_scale", type=float, default=1.0, help="Realistic Gemini 335 stereo IR depth noise scale (z^2 noise + edge holes + flying pixels; default: 1.0, 0.0 disables).")
    p.add_argument("--no_rgb_prior", action="store_true", help="Disable D2C RGB cardboard chromaticity prior in `--onboard_depth_sim` (use pure depth geometry only).")
    p.add_argument("--clutter_sim", action="store_true", help="Spawn laboratory RGB-D background clutter distractors (blue crate, gray storage bin, steel table legs).")
    p.add_argument("--action_ema_alpha", type=float, default=1.0, help="Optional deployment EMA smoothing factor in (0, 1] (1.0 disables).")
    p.add_argument("--substep_interp", action="store_true", help="Linearly interpolate PD target `q_target` across 500Hz physics substeps.")
    p.add_argument("--obj_mass_kg", type=float, default=None, help="Optional object mass override (kg) for stress testing (e.g. 0.3 or 1.2).")
    p.add_argument("--obj_pos_noise_std", type=float, default=0.0, help="Optional Gaussian noise std (m) on observed `obj_pos_b`.")
    p.add_argument("--obj_ori_noise_deg", type=float, default=0.0, help="Optional Gaussian angle noise std (deg) on observed `obj_ori_b`.")
    p.add_argument("--imu_ang_vel_noise_std", type=float, default=0.0, help="Optional Gaussian noise std (rad/s) on observed IMU angular velocity.")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="PyTorch inference device.")

    p.add_argument("--steps", type=int, default=None, help="Max 50Hz control steps to run (default: unlimited in viewer, 500 in headless/video).")
    p.add_argument("--headless", action="store_true", help="Run without opening interactive 3D GUI window.")
    p.add_argument("--no_realtime", action="store_true", help="Run as fast as possible in viewer without sleeping to match wall-clock.")
    p.add_argument("--fast_render", action="store_true", help="Lightweight OpenGL rendering for integrated GPUs: LOD meshes, no shadows/reflections/skybox/haze, hide duplicate collision meshes.")
    p.add_argument("--render_stride", type=int, default=0, help="Sync MuJoCo viewer every N 50Hz steps (default: 2 when --fast_render else 1).")
    p.add_argument("--ddim_steps", type=int, default=None, help="Override Generator DDIM denoising steps (default: checkpoint value, e.g. 16).")
    p.add_argument("--async_gen_thread", action="store_true", help="Run Generator DDIM replanning in a background thread to eliminate 200ms CPU frame hitches.")
    p.add_argument("--free_target_3d", action="store_true", help="Allow dragging `target_vis` freely in 3D (by default ground tasks lock `target_vis` onto the floor plane).")
    p.add_argument("--record_mp4", type=str, default=None, help="Optional output path to record an offscreen 50fps `.mp4` video.")
    p.add_argument("--video_width", type=int, default=1280, help="Recorded video width (default: 1280).")
    p.add_argument("--video_height", type=int, default=720, help="Recorded video height (default: 720).")
    return p.parse_args()


def main() -> None:
    args = _parse_args()

    mode = args.mode
    if mode is None:
        mode = "autonomous" if args.generator_ckpt is not None else "replay"

    lock_target_ground = (not args.headless) and (not args.free_target_3d) and (
        args.task in ("CarryBox", "PushBox", "KickBox", "SitChair")
    )
    canonicalize_box_upright = (not args.no_canonicalize_box_upright) and (args.task == "CarryBox")
    canonicalize_box_c4 = bool(args.canonicalize_box_c4) or (
        (not args.no_canonicalize_box_c4) and (args.task == "CarryBox") and (mode == "autonomous")
    )
    if args.onboard_depth_sim and str(args.device).startswith("cpu"):
        torch.set_num_threads(2)

    runner = MuJoCoSim2SimRunner(
        task_name=args.task,
        tracker_ckpt=args.tracker_ckpt,
        mode=mode,
        generator_ckpt=args.generator_ckpt,
        descriptions_dir=args.descriptions_dir,
        motion_folder=args.motion_folder,
        motion_index=args.motion_index,
        sim_dt=args.sim_dt,
        control_dt=args.control_dt,
        generator_call_interval=args.generator_interval,
        device=args.device,
        cmd_lag_steps=args.cmd_lag_steps,
        init_cmd_mode=args.init_cmd_mode,
        start_blend_steps=args.start_blend_steps,
        crossfade_steps=args.crossfade_steps,
        enable_settle_latch=not args.no_settle_latch,
        settle_latch_xy_thresh=args.settle_latch_xy_thresh,
        enable_deadlock_escape=not args.no_deadlock_escape,
        canonicalize_box_c4=canonicalize_box_c4,
        canonicalize_box_upright=canonicalize_box_upright,
        guard_tracker_empty_obj_pos=(args.task == "CarryBox"),
        action_delay_steps=args.action_delay_steps,
        cam_delay_steps=args.cam_delay_steps,
        cam_zoh_period=args.cam_zoh_period,
        gen_async_delay_steps=args.gen_async_delay_steps,
        onboard_depth_sim=args.onboard_depth_sim,
        lio_zoh_period=args.lio_zoh_period,
        depth_noise_scale=args.depth_noise_scale,
        use_rgb_prior=not args.no_rgb_prior,
        clutter_sim=args.clutter_sim,
        action_ema_alpha=args.action_ema_alpha,
        substep_interp=args.substep_interp,
        obj_mass_kg=args.obj_mass_kg,
        obj_pos_noise_std=args.obj_pos_noise_std,
        obj_ori_noise_deg=args.obj_ori_noise_deg,
        imu_ang_vel_noise_std=args.imu_ang_vel_noise_std,
        seed=args.seed,
        fast_render=args.fast_render,
        ddim_steps=args.ddim_steps,
        async_gen_thread=args.async_gen_thread,
        lock_target_to_ground=lock_target_ground,
    )

    custom_obj_pos = tuple(args.obj_pos) if args.obj_pos is not None else None
    custom_obj_quat = tuple(args.obj_quat) if args.obj_quat is not None else None
    custom_target_pos = tuple(args.target_pos) if args.target_pos is not None else None
    custom_target_quat = tuple(args.target_quat) if args.target_quat is not None else None

    runner.reset(
        custom_obj_pos=custom_obj_pos,
        custom_obj_quat=custom_obj_quat,
        custom_target_pos=custom_target_pos,
        custom_target_quat=custom_target_quat,
    )

    print("=" * 78)
    print(f"[Sim2Sim] Task             : {runner.spec.task_name} (mode='{runner.mode}')")
    print(f"[Sim2Sim] Tracker format   : {runner.tracker.ckpt_format} | device={runner.device}")
    print(f"[Sim2Sim] Robot geometry   : {runner.asset_report['robot_geometry']}")
    print(f"[Sim2Sim] Object geometry  : {runner.asset_report['object_geometry']}")
    print(f"[Sim2Sim] Scene XML        : {runner.asset_report['scene_xml']}")
    print(f"[Sim2Sim] Timing           : policy={1.0 / runner.control_dt:.0f}Hz, physics={1.0 / runner.sim_dt:.0f}Hz (decimation={runner.decimation})")
    if runner.clip is not None:
        print(f"[Sim2Sim] Loaded clip      : {runner.clip.clip_name} ({runner.clip.length} frames @ 50Hz)")
    print("=" * 78)

    # Optional offscreen MP4 recorder
    mp4_writer = None
    offscreen_renderer = None
    offscreen_cam = None
    if args.record_mp4:
        import imageio

        mp4_path = Path(args.record_mp4).resolve()
        mp4_path.parent.mkdir(parents=True, exist_ok=True)
        offscreen_renderer = mujoco.Renderer(runner.mj_model, height=args.video_height, width=args.video_width)
        offscreen_cam = mujoco.MjvCamera()
        offscreen_cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        offscreen_cam.trackbodyid = runner.pelvis_body_id
        offscreen_cam.distance = 2.6
        offscreen_cam.elevation = -18.0
        offscreen_cam.azimuth = 135.0
        mp4_writer = imageio.get_writer(str(mp4_path), fps=int(round(1.0 / runner.control_dt)))
        print(f"[Sim2Sim] Recording MP4 to : {mp4_path}")

    def _capture_frame() -> None:
        if offscreen_renderer is not None and mp4_writer is not None:
            offscreen_renderer.update_scene(runner.mj_data, camera=offscreen_cam)
            mp4_writer.append_data(offscreen_renderer.render())

    max_steps = args.steps
    if max_steps is None and (args.headless or args.record_mp4):
        max_steps = runner.clip.length if (runner.mode == "replay" and runner.clip is not None) else 500

    min_pelvis_z = 999.0
    total_steps = 0
    paused_accum_s = 0.0
    t_wall_start = time.perf_counter()
    info: dict[str, float] = {}

    try:
        if args.headless:
            assert max_steps is not None
            _capture_frame()
            for s in range(max_steps):
                info = runner.step()
                total_steps += 1
                min_pelvis_z = min(min_pelvis_z, info["pelvis_z"])
                _capture_frame()
                if (s + 1) % 50 == 0 or (s + 1) == max_steps:
                    elapsed = max(1e-6, time.perf_counter() - t_wall_start)
                    fps = (s + 1) / elapsed
                    print(
                        f"[Step {s + 1:4d}/{max_steps}] t={info['sim_time_s']:5.2f}s | "
                        f"pelvis_z={info['pelvis_z']:.3f}m | obj_z={info['obj_z']:.3f}m | "
                        f"goal_dist={info['goal_dist_m']:.3f}m | {fps:6.1f} Hz"
                    )
        else:
            from mujoco import viewer as mj_viewer

            state_flags: dict[str, object] = {
                "reset_requested": False,
                "paused": False,
                "select_body_id": None,
                "nudge_fwd": 0.0,
                "nudge_right": 0.0,
            }

            def _disable_windows_ime_for_viewer() -> bool:
                """Disable Windows IME composition strictly on this process's MuJoCo window.

                On Windows with CJK IME active, GLFW 3.4 drops letter keys (`wParam == VK_PROCESSKEY`)
                before `key_callback` is invoked. Disassociating the IME context from the 3D viewport
                window lets single-key shortcuts (`R`, `Space`, etc.) work regardless of input method,
                without changing the user's IME state in any other application.
                """
                if sys.platform != "win32":
                    return False
                try:
                    import ctypes
                    from ctypes import wintypes

                    user32 = ctypes.windll.user32
                    imm32 = ctypes.windll.imm32
                    imm32.ImmAssociateContext.argtypes = [wintypes.HWND, wintypes.HANDLE]
                    imm32.ImmAssociateContext.restype = wintypes.HANDLE
                    pid = os.getpid()
                    matched = [False]

                    def _enum_cb(hwnd, _lparam):
                        proc_id = wintypes.DWORD(0)
                        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(proc_id))
                        if proc_id.value == pid:
                            buf = ctypes.create_unicode_buffer(256)
                            user32.GetWindowTextW(hwnd, buf, 256)
                            if "MuJoCo" in buf.value:
                                imm32.ImmAssociateContext(hwnd, None)
                                matched[0] = True
                        return True

                    enum_proc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
                    user32.EnumWindows(enum_proc(_enum_cb), 0)
                    return matched[0]
                except Exception:
                    return False

            def _on_key(keycode: int) -> None:
                # Reset: 'R'/'r' (82/114), Backspace (259/8), or F8 (297)
                if keycode in (82, 114, 259, 8, 297):
                    state_flags["reset_requested"] = True
                elif keycode == 32:
                    state_flags["paused"] = not bool(state_flags["paused"])
                    print(
                        "[Sim2Sim] Paused." if state_flags["paused"] else "[Sim2Sim] Resumed.",
                        flush=True,
                    )
                elif keycode == 298:  # F9 -> select green target (`target_vis`)
                    state_flags["select_body_id"] = int(runner.target_body_id)
                elif keycode == 299:  # F10 -> select physical box (`obj`)
                    state_flags["select_body_id"] = int(runner.obj_body_id)
                elif keycode == 265:  # Up arrow -> nudge green target forward on floor
                    state_flags["nudge_fwd"] = float(state_flags["nudge_fwd"]) + 0.15
                elif keycode == 264:  # Down arrow -> nudge green target backward on floor
                    state_flags["nudge_fwd"] = float(state_flags["nudge_fwd"]) - 0.15
                elif keycode == 262:  # Right arrow -> nudge green target right on floor
                    state_flags["nudge_right"] = float(state_flags["nudge_right"]) + 0.15
                elif keycode == 263:  # Left arrow -> nudge green target left on floor
                    state_flags["nudge_right"] = float(state_flags["nudge_right"]) - 0.15

            render_stride = int(args.render_stride) if int(args.render_stride) > 0 else (2 if args.fast_render else 1)
            print(
                f"[Sim2Sim] Launching interactive 3D viewer "
                f"(fast_render={args.fast_render}, render_stride={render_stride}, async_gen={args.async_gen_thread}, "
                f"ground_lock={lock_target_ground}; "
                f"`Backspace`/`R`/`F8`: Reset, `Space`: Pause, `F9`: Select Target, `F10`: Select Box, "
                f"`Ctrl+Right-Drag` or `Arrows`: Move Green Target on Floor)...",
                flush=True,
            )
            with mj_viewer.launch_passive(runner.mj_model, runner.mj_data, key_callback=_on_key) as viewer:
                ime_disabled = (sys.platform != "win32") or _disable_windows_ime_for_viewer()
                viewer.cam.lookat[:] = np.array([0.4, 0.0, 0.75], dtype=np.float64)
                viewer.cam.distance = 2.8
                viewer.cam.elevation = -18.0
                viewer.cam.azimuth = 135.0
                # Always hide group-3 duplicate robot collision meshes so links aren't drawn twice
                viewer.opt.geomgroup[3] = 0
                # Show selected body name & perturbation force arrow so double-click selection is immediately visible
                viewer.opt.label = int(mujoco.mjtLabel.mjLABEL_SELECTION)
                viewer.opt.flags[int(mujoco.mjtVisFlag.mjVIS_PERTFORCE)] = 1
                # Pre-select `target_vis` so Ctrl+Right-Drag immediately slides the green target on the floor
                if runner.target_body_id >= 0:
                    with viewer.lock():
                        viewer.perturb.select = int(runner.target_body_id)
                        viewer.perturb.localpos[:] = 0.0
                if args.fast_render:
                    scn_obj = getattr(viewer, "scn", None)
                    if scn_obj is not None and hasattr(scn_obj, "flags"):
                        for flag_name in ("mjRND_SHADOW", "mjRND_REFLECTION", "mjRND_SKYBOX", "mjRND_HAZE", "mjRND_FOG"):
                            flag = getattr(mujoco.mjtRndFlag, flag_name, None)
                            if flag is not None:
                                scn_obj.flags[int(flag)] = 0
                        cull = getattr(mujoco.mjtRndFlag, "mjRND_CULL_FACE", None)
                        if cull is not None:
                            scn_obj.flags[int(cull)] = 1

                last_hud_state: tuple[int, bool] | None = None

                def _constrain_target_vis_to_ground() -> None:
                    """Keep `target_vis` (and ungrasped `obj` while being dragged) smoothly upright on the floor.

                    When dragging with `Ctrl+Right-Drag` (without Shift), MuJoCo uses `mjMOUSE_MOVE_V`,
                    which maps mouse up/down to world +Z/-Z. We redirect any vertical `dz` delta onto
                    the camera-forward horizontal axis so dragging up/down glides forward/backward on
                    the floor — and when dragging the physical box `obj` while it rests ungrasped on
                    the floor, we slide it cleanly upright instead of letting spring-vs-friction torque
                    tumble/flip the box onto its side (`roll/pitch = 90 deg`).
                    """
                    if runner.target_mocap_id < 0:
                        return
                    rest_z = float(runner.rest_obj_z)
                    az_rad = math.radians(float(viewer.cam.azimuth))
                    fwd_x, fwd_y = math.cos(az_rad), math.sin(az_rad)
                    right_x, right_y = fwd_y, -fwd_x
                    o_adr = runner.obj_qpos_adr
                    ov_adr = runner.obj_dof_adr
                    cur_contact = (
                        float(runner.current_cmd_36_bfs[0, 35].item())
                        if getattr(runner, "current_cmd_36_bfs", None) is not None
                        else 0.0
                    )
                    obj_grounded_free = (
                        float(runner.mj_data.qpos[o_adr + 2]) < rest_z + 0.14
                        and cur_contact < 0.5
                    )

                    with viewer.lock():
                        # 1. Handle F9 / F10 instant body selection
                        req_sel = state_flags["select_body_id"]
                        if req_sel is not None:
                            state_flags["select_body_id"] = None
                            bid = int(req_sel)
                            if 0 <= bid < runner.mj_model.nbody:
                                viewer.perturb.select = bid
                                viewer.perturb.active = 0
                                viewer.perturb.localpos[:] = 0.0

                        # 2. Handle Arrow-key floor nudges on whichever is selected (`obj` if F10 & grounded, else `target_vis`)
                        nf = float(state_flags["nudge_fwd"])
                        nr = float(state_flags["nudge_right"])
                        if abs(nf) > 1e-9 or abs(nr) > 1e-9:
                            state_flags["nudge_fwd"] = 0.0
                            state_flags["nudge_right"] = 0.0
                            dx = nf * fwd_x + nr * right_x
                            dy = nf * fwd_y + nr * right_y
                            if viewer.perturb.select == runner.obj_body_id and lock_target_ground and obj_grounded_free:
                                runner.mj_data.qpos[o_adr] += dx
                                runner.mj_data.qpos[o_adr + 1] += dy
                                runner.mj_data.qpos[o_adr + 2] = rest_z
                                runner.mj_data.qpos[o_adr + 3 : o_adr + 7] = runner._project_quat_yaw_only_np(
                                    runner.mj_data.qpos[o_adr + 3 : o_adr + 7]
                                )
                                runner.mj_data.qvel[ov_adr : ov_adr + 6] = 0.0
                                runner.mj_data.xfrc_applied[runner.obj_body_id, :] = 0.0
                                viewer.perturb.refpos[0] = runner.mj_data.qpos[o_adr]
                                viewer.perturb.refpos[1] = runner.mj_data.qpos[o_adr + 1]
                                viewer.perturb.refpos[2] = rest_z
                                viewer.perturb.refselpos[:] = viewer.perturb.refpos[:]
                                mujoco.mj_forward(runner.mj_model, runner.mj_data)
                            else:
                                runner.mj_data.mocap_pos[runner.target_mocap_id, 0] += dx
                                runner.mj_data.mocap_pos[runner.target_mocap_id, 1] += dy
                                if lock_target_ground:
                                    runner.mj_data.mocap_pos[runner.target_mocap_id, 2] = rest_z
                                if viewer.perturb.select == runner.target_body_id:
                                    viewer.perturb.refpos[0] += dx
                                    viewer.perturb.refpos[1] += dy
                                    if lock_target_ground:
                                        viewer.perturb.refpos[2] = rest_z
                                    viewer.perturb.refselpos[0] += dx
                                    viewer.perturb.refselpos[1] += dy
                                    if lock_target_ground:
                                        viewer.perturb.refselpos[2] = rest_z

                        if not lock_target_ground:
                            return

                        # 3a. Constrain live mouse drag of `target_vis` strictly to ground plane (XY + yaw-only)
                        if viewer.perturb.select == runner.target_body_id and (
                            viewer.perturb.active or viewer.perturb.active2
                        ):
                            dz = float(viewer.perturb.refpos[2]) - rest_z
                            if abs(dz) > 1e-9:
                                viewer.perturb.refpos[0] += dz * fwd_x
                                viewer.perturb.refpos[1] += dz * fwd_y
                                viewer.perturb.refpos[2] = rest_z
                                viewer.perturb.refselpos[0] += dz * fwd_x
                                viewer.perturb.refselpos[1] += dz * fwd_y
                                viewer.perturb.refselpos[2] = rest_z
                            viewer.perturb.refquat[:] = runner._project_quat_yaw_only_np(viewer.perturb.refquat)

                        # 3b. When dragging physical box `obj` while resting ungrasped on floor, slide it cleanly
                        # upright on the ground plane so floor friction cannot flip it onto its side (`roll/pitch=90 deg`)!
                        if (
                            viewer.perturb.select == runner.obj_body_id
                            and (viewer.perturb.active or viewer.perturb.active2)
                            and obj_grounded_free
                        ):
                            dz = float(viewer.perturb.refpos[2]) - rest_z
                            if abs(dz) > 1e-9:
                                viewer.perturb.refpos[0] += dz * fwd_x
                                viewer.perturb.refpos[1] += dz * fwd_y
                                viewer.perturb.refpos[2] = rest_z
                                viewer.perturb.refselpos[0] += dz * fwd_x
                                viewer.perturb.refselpos[1] += dz * fwd_y
                                viewer.perturb.refselpos[2] = rest_z
                            viewer.perturb.refquat[:] = runner._project_quat_yaw_only_np(viewer.perturb.refquat)
                            runner.mj_data.qpos[o_adr] = float(viewer.perturb.refpos[0])
                            runner.mj_data.qpos[o_adr + 1] = float(viewer.perturb.refpos[1])
                            runner.mj_data.qpos[o_adr + 2] = rest_z
                            runner.mj_data.qpos[o_adr + 3 : o_adr + 7] = viewer.perturb.refquat[:]
                            runner.mj_data.qvel[ov_adr : ov_adr + 6] = 0.0
                            runner.mj_data.xfrc_applied[runner.obj_body_id, :] = 0.0
                            mujoco.mj_forward(runner.mj_model, runner.mj_data)

                        # 4. Always enforce ground plane on `mocap_pos`/`mocap_quat`
                        runner.mj_data.mocap_pos[runner.target_mocap_id, 2] = rest_z
                        runner.mj_data.mocap_quat[runner.target_mocap_id] = runner._project_quat_yaw_only_np(
                            runner.mj_data.mocap_quat[runner.target_mocap_id]
                        )

                def _update_hud_if_needed() -> None:
                    nonlocal last_hud_state
                    sel_id = int(viewer.perturb.select)
                    is_paused = bool(state_flags["paused"])
                    cur_state = (sel_id, is_paused)
                    if cur_state == last_hud_state:
                        return
                    last_hud_state = cur_state
                    if 0 < sel_id < runner.mj_model.nbody:
                        sel_name = mujoco.mj_id2name(runner.mj_model, mujoco.mjtObj.mjOBJ_BODY, sel_id) or f"body_{sel_id}"
                    else:
                        sel_name = "None"
                    if sel_id == runner.target_body_id:
                        sel_desc = f"{sel_name} [Floor-Locked: Ctrl+Right-Drag / Arrows]"
                    elif sel_id == runner.obj_body_id:
                        sel_desc = f"{sel_name} [Box Floor-Slide: Ctrl+Right-Drag / Arrows]"
                    else:
                        sel_desc = sel_name
                    status_str = "PAUSED" if is_paused else "RUNNING"
                    viewer.set_texts([
                        (
                            mujoco.mjtFontScale.mjFONTSCALE_100,
                            mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
                            f"Selected\nState\nControls",
                            f"{sel_desc}\n{status_str}\nF9: Target | F10: Box | Arrows: Move Selected | Backspace/R: Reset | Space: Pause",
                        )
                    ])
                    print(f"[Sim2Sim] Selected: {sel_desc}", flush=True)

                _capture_frame()
                _update_hud_if_needed()
                while viewer.is_running():
                    if not ime_disabled:
                        ime_disabled = _disable_windows_ime_for_viewer()
                    if max_steps is not None and runner.step_count >= max_steps:
                        break
                    step_t0 = time.perf_counter()

                    # Also detect MuJoCo built-in UI `Reset` button (which calls mj_resetData -> time == 0.0)
                    if runner.step_count > 0 and runner.mj_data.time < 1e-6:
                        state_flags["reset_requested"] = True

                    if state_flags["reset_requested"]:
                        state_flags["reset_requested"] = False
                        state_flags["paused"] = False
                        state_flags["nudge_fwd"] = 0.0
                        state_flags["nudge_right"] = 0.0
                        # Drain any pending MuJoCo C++ `pending_.reset` first so it cannot overwrite custom poses afterwards
                        viewer.sync()
                        with viewer.lock():
                            runner.reset(
                                custom_obj_pos=custom_obj_pos,
                                custom_obj_quat=custom_obj_quat,
                                custom_target_pos=custom_target_pos,
                                custom_target_quat=custom_target_quat,
                            )
                            viewer.perturb.active = 0
                            if runner.target_body_id >= 0:
                                viewer.perturb.select = int(runner.target_body_id)
                                viewer.perturb.localpos[:] = 0.0
                        viewer.sync()
                        last_hud_state = None
                        _update_hud_if_needed()
                        print("[Sim2Sim] Environment reset.", flush=True)
                        continue

                    if state_flags["paused"]:
                        _constrain_target_vis_to_ground()
                        viewer.sync()
                        runner.sync_target_from_viewer_mocap()
                        _update_hud_if_needed()
                        if runner.step_count > 0 and runner.mj_data.time < 1e-6:
                            state_flags["reset_requested"] = True
                            continue
                        time.sleep(0.02)
                        paused_accum_s += time.perf_counter() - step_t0
                        continue

                    info = runner.step()
                    total_steps += 1
                    min_pelvis_z = min(min_pelvis_z, info["pelvis_z"])
                    if (total_steps % render_stride) == 0:
                        _constrain_target_vis_to_ground()
                        viewer.sync()
                        # Keep grounded box free of spring-vs-friction tumble forces during interactive floor-slide
                        if (
                            lock_target_ground
                            and viewer.perturb.select == runner.obj_body_id
                            and (viewer.perturb.active or viewer.perturb.active2)
                            and float(runner.mj_data.qpos[runner.obj_qpos_adr + 2]) < float(runner.rest_obj_z) + 0.14
                            and float(runner.current_cmd_36_bfs[0, 35].item()) < 0.5
                        ):
                            runner.mj_data.xfrc_applied[runner.obj_body_id, :] = 0.0
                        _update_hud_if_needed()
                        if runner.step_count > 0 and runner.mj_data.time < 1e-6:
                            state_flags["reset_requested"] = True
                    _capture_frame()

                    if runner.step_count % 50 == 0:
                        print(
                            f"[Step {runner.step_count:4d}] t={info['sim_time_s']:5.2f}s | "
                            f"pelvis_z={info['pelvis_z']:.3f}m | obj_z={info['obj_z']:.3f}m | "
                            f"goal_dist={info['goal_dist_m']:.3f}m | contact={info['contact_cmd']:.2f}",
                            flush=True,
                        )

                    # Auto-loop reference clip in replay mode if `--steps` was not capped
                    if (
                        max_steps is None
                        and runner.mode == "replay"
                        and runner.clip is not None
                        and runner.step_count >= runner.clip.length
                    ):
                        runner.reset(
                            custom_obj_pos=custom_obj_pos,
                            custom_obj_quat=custom_obj_quat,
                            custom_target_pos=custom_target_pos,
                            custom_target_quat=custom_target_quat,
                        )

                    if not args.no_realtime:
                        rem = runner.control_dt - (time.perf_counter() - step_t0)
                        if rem > 0.0:
                            time.sleep(rem)
    finally:
        if mp4_writer is not None:
            mp4_writer.close()
        if offscreen_renderer is not None:
            offscreen_renderer.close()
        runner.close()

    total_elapsed = max(1e-6, (time.perf_counter() - t_wall_start) - paused_accum_s)
    if total_steps > 0:
        print("=" * 78)
        print(
            f"[Sim2Sim Summary] Completed {total_steps} steps ({total_steps * runner.control_dt:.2f}s sim) | "
            f"min_pelvis_z={min_pelvis_z:.3f}m | final_goal_dist={info.get('goal_dist_m', 0.0):.3f}m | "
            f"avg_rate={total_steps / total_elapsed:.1f} Hz"
        )
        print("=" * 78)


if __name__ == "__main__":
    main()
