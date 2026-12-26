"""Verification suite for calibrated G1 EDU 35-deg bracket + Orbbec Gemini 335 D2C onboard perception."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import time

import mujoco
import numpy as np

FUSION_ROOT = Path(__file__).resolve().parents[1]
if str(FUSION_ROOT) not in sys.path:
    sys.path.insert(0, str(FUSION_ROOT))

from scripts.sim2real.depth_box_perception import (
    DepthBoxEstimator,
    DepthIntrinsics,
    Mid360WorldMapper,
    calibrate_gemini335_from_ground_plane,
    filter_depth_flying_pixels,
)
from scripts.sim2real.gemini335_camera import (
    GEMINI335_BODY_CONV_QUAT_WXYZ,
    GEMINI335_D2C_640X480,
    GEMINI335_D2C_848X480,
    Gemini335NoiseConfig,
    T_TORSO_GEMINI335_COLOR,
    crop_d2c_common_424x240,
    depth_y16_mm_to_meters,
    meters_to_depth_y16_mm,
    simulate_gemini335_depth_noise,
    simulate_gemini335_rgb_noise,
    yuyv_to_rgb_np,
)
from scripts.sim2real.kinematics_np import (
    G1_29DOF_SDK_JOINT_NAMES,
    G1NumpyKinematics,
    quat_to_rotmat_np,
    rpy_to_rotmat_np,
    rotmat_to_quat_np,
    subtract_frame_transforms_np,
)
from scripts.sim2sim.policy_runner import MuJoCoSim2SimRunner
from scripts.sim2sim.scene_builder import build_mujoco_scene_xml


def _c2_yaw_err_deg(R_a: np.ndarray, R_b: np.ndarray) -> float:
    ya = math.atan2(float(R_a[1, 0]), float(R_a[0, 0]))
    yb = math.atan2(float(R_b[1, 0]), float(R_b[0, 0]))
    d = ya - yb
    return abs(math.degrees(0.5 * math.atan2(math.sin(2.0 * d), math.cos(2.0 * d))))


def test_calibrated_intrinsics_extrinsics_and_crop() -> None:
    assert abs(GEMINI335_D2C_848X480.hfov_deg - 85.360) < 0.05
    assert abs(GEMINI335_D2C_848X480.vfov_deg - 55.101) < 0.05
    assert abs(GEMINI335_D2C_640X480.hfov_deg - 69.690) < 0.05
    assert abs(GEMINI335_D2C_640X480.vfov_deg - 55.101) < 0.05
    assert abs(GEMINI335_D2C_848X480.normalized_horizontal_aperture - 1.8441727) < 1e-5
    assert abs(GEMINI335_D2C_848X480.normalized_vertical_aperture - 1.0433851) < 1e-5

    # Verify T_torso_color consistency with 35.0 deg body-convention quaternion wxyz=(0.9537170, 0, 0.3007058, 0)
    R_body = quat_to_rotmat_np(GEMINI335_BODY_CONV_QUAT_WXYZ)
    R_link_opt = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    assert np.max(np.abs(R_body @ R_link_opt - T_TORSO_GEMINI335_COLOR[:3, :3])) < 1e-5

    # Verify dual-resolution 848x480 vs 640x480 common 424x240 frustum crop
    img848 = np.zeros((480, 848), dtype=np.uint16)
    img640 = np.zeros((480, 640), dtype=np.uint16)
    img848[300, 350] = 1425
    img640[300, 350 - 104] = 1425  # 212 - 108 = 104 px centered horizontal crop offset
    c848, i848 = crop_d2c_common_424x240(img848)
    c640, i640 = crop_d2c_common_424x240(img640)
    assert np.array_equal(c848, c640)
    assert abs(i848.cx - i640.cx) < 1e-9 and abs(i848.cy - i640.cy) < 1e-9

    d_m = depth_y16_mm_to_meters(np.array([[0, 1425]], dtype=np.uint16))
    assert d_m[0, 0] == 0.0 and abs(float(d_m[0, 1]) - 1.425) < 1e-6
    print("[PASS] test_calibrated_intrinsics_extrinsics_and_crop")


def test_mujoco_gemini335_ground_and_multipose_c2_box_detection() -> None:
    xml_path, spec, _ = build_mujoco_scene_xml("CarryBox", descriptions_dir=FUSION_ROOT / "descriptions", fast_render=True)
    mj_model = mujoco.MjModel.from_xml_path(str(xml_path))
    mj_data = mujoco.MjData(mj_model)

    # Set default standing joint configuration
    default_rules = {
        "left_hip_pitch_joint": -0.312,
        "right_hip_pitch_joint": -0.312,
        "left_knee_joint": 0.669,
        "right_knee_joint": 0.669,
        "left_ankle_pitch_joint": -0.363,
        "right_ankle_pitch_joint": -0.363,
        "left_elbow_joint": 0.6,
        "right_elbow_joint": 0.6,
        "left_shoulder_roll_joint": 0.2,
        "right_shoulder_roll_joint": -0.2,
        "left_shoulder_pitch_joint": 0.2,
        "right_shoulder_pitch_joint": 0.2,
    }
    mj_data.qpos[0:3] = [0.0, 0.0, 0.755]
    mj_data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    q_sdk = np.zeros(29, dtype=np.float64)
    for idx, jname in enumerate(G1_29DOF_SDK_JOINT_NAMES):
        val = default_rules.get(jname, 0.0)
        q_sdk[idx] = val
        jid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        mj_data.qpos[mj_model.jnt_qposadr[jid]] = val

    obj_jid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, "obj_freejoint")
    o_adr = int(mj_model.jnt_qposadr[obj_jid])
    torso_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")

    intr = DepthIntrinsics.gemini335_d2c_848x480()
    kin_engine = G1NumpyKinematics()
    box_dims = tuple(2.0 * float(h) for h in spec.default_half_extents)
    estimator = DepthBoxEstimator(box_dims_xyz=box_dims)

    renderer = mujoco.Renderer(mj_model, height=intr.height, width=intr.width)
    renderer.enable_depth_rendering()
    opt = mujoco.MjvOption()
    opt.geomgroup[2] = 0
    opt.sitegroup[:] = 0

    try:
        # 1. Ground-plane RANSAC extrinsic & FK floor check (move box behind robot out of view)
        mj_data.qpos[o_adr : o_adr + 3] = [-1.5, 0.0, 0.14]
        mj_data.qpos[o_adr + 3 : o_adr + 7] = [1.0, 0.0, 0.0, 0.0]
        mujoco.mj_forward(mj_model, mj_data)
        kin_st = kin_engine.compute_state(q_sdk, pelvis_quat_wxyz=mj_data.qpos[3:7])

        renderer.update_scene(mj_data, camera="gemini335_d2c", scene_option=opt)
        depth_y16 = meters_to_depth_y16_mm(renderer.render())
        rep = calibrate_gemini335_from_ground_plane(depth_y16, intr, kin_st)
        print(
            f"  [Ground Check] valid={rep.valid} inliers={rep.num_inliers} "
            f"h_err={rep.height_error_m*100:.2f}cm tilt_err={rep.tilt_error_deg:.3f}deg"
        )
        assert rep.valid and abs(rep.height_error_m) < 0.012 and rep.tilt_error_deg < 0.5

        # 2. Multi-pose 0.34x0.30x0.28 m C2 box 6D detection accuracy (including rot90 & near bottom-clipped!)
        test_poses = [
            ("straight_0deg", (1.25, 0.00, 0.14), 0.0),
            ("rot90_sideways", (1.30, 0.40, 0.14), 90.0),
            ("diag_minus38deg", (1.65, -0.45, 0.14), -38.0),
            ("near_clipped_0.49m", (0.49, 0.04, 0.14), 18.0),
            ("far_2.25m_plus62deg", (2.25, 0.50, 0.14), 62.0),
        ]
        for label, pos_w, yaw_deg in test_poses:
            yaw_rad = math.radians(yaw_deg)
            q_w = np.array([math.cos(0.5 * yaw_rad), 0.0, 0.0, math.sin(0.5 * yaw_rad)], dtype=np.float64)
            mj_data.qpos[o_adr : o_adr + 3] = pos_w
            mj_data.qpos[o_adr + 3 : o_adr + 7] = q_w
            mujoco.mj_forward(mj_model, mj_data)

            t_pos_w = mj_data.xpos[torso_id].copy()
            t_quat_w = mj_data.xquat[torso_id].copy()
            gt_pos_b, gt_quat_b = subtract_frame_transforms_np(t_pos_w, t_quat_w, np.asarray(pos_w), q_w)

            renderer.update_scene(mj_data, camera="gemini335_d2c", scene_option=opt)
            d_y16 = meters_to_depth_y16_mm(renderer.render())
            t0 = time.perf_counter()
            det = estimator.detect(d_y16, intr, kin_st)
            dt_ms = (time.perf_counter() - t0) * 1000.0

            assert det.valid, f"Failed to detect box at {label}!"
            pos_err_cm = float(np.linalg.norm(det.obj_pos_b - gt_pos_b)) * 100.0
            c2_err_deg = _c2_yaw_err_deg(
                kin_st.R_g_torso @ quat_to_rotmat_np(det.obj_quat_b),
                kin_st.R_g_torso @ quat_to_rotmat_np(gt_quat_b),
            )
            print(
                f"  [{label:19s}] mode={det.mode:11s} pts={det.num_cluster_points:3d} "
                f"pos_err={pos_err_cm:4.2f}cm c2_yaw_err={c2_err_deg:4.2f}deg ({dt_ms:.2f}ms)"
            )
            assert pos_err_cm < 2.8, f"Position error too large on {label}: {pos_err_cm:.2f} cm"
            assert c2_err_deg < 6.0, f"C2 yaw error too large on {label} (0.34 vs 0.30 disambiguation): {c2_err_deg:.2f} deg"
    finally:
        renderer.close()
    print("[PASS] test_mujoco_gemini335_ground_and_multipose_c2_box_detection")


def test_closed_loop_onboard_gemini335_carry_and_relocation() -> None:
    ckpt_dir = FUSION_ROOT / "outputs" / "CarryBox_sm_v3_5_omni" / "ckpts"
    tracker_ckpt = ckpt_dir / "tracker.pt"
    gen_ckpt = ckpt_dir / "generator_54d_v3_5b_c2ori.ckpt"
    if not gen_ckpt.is_file():
        gen_ckpt = ckpt_dir / "generator_48d_v3_5_omni.ckpt"
    assert tracker_ckpt.is_file() and gen_ckpt.is_file(), "Missing local v3.5 checkpoints"

    runner = MuJoCoSim2SimRunner(
        task_name="CarryBox",
        mode="autonomous",
        tracker_ckpt=tracker_ckpt,
        generator_ckpt=gen_ckpt,
        descriptions_dir=FUSION_ROOT / "descriptions",
        device="cpu",
        onboard_depth_sim=True,
        cam_delay_steps=1,
        lio_zoh_period=5,
        ddim_steps=4,
        crossfade_steps=8,
        generator_call_interval=24,
        fast_render=True,
        seed=0,
    )
    try:
        # Start with rotated sideways box (`rot90`: +90 deg yaw, shifted +0.35m left)
        runner.reset(
            custom_obj_pos=(1.25, 0.35, 0.14),
            custom_obj_quat=(0.7071068, 0.0, 0.0, 0.7071068),
            custom_target_pos=(2.30, 0.25, 0.14),
            custom_target_quat=(1.0, 0.0, 0.0, 0.0),
        )
        seen_states: set[str] = set()
        min_pelvis_z = 999.0
        vis_errs_approach: list[float] = []
        latched_step = -1

        for s in range(1600):
            info = runner.step()
            seen_states.add(str(info["fusion_state"]))
            min_pelvis_z = min(min_pelvis_z, float(info["pelvis_z"]))
            if not runner.has_lifted_box and info["fusion_state"] == "VISION_TRACK":
                vis_errs_approach.append(float(info["vision_pos_err_m"]))
            if info["is_latched"] > 0.5:
                latched_step = s + 1
                break

        med_vis_cm = float(np.median(vis_errs_approach)) * 100.0 if vis_errs_approach else 0.0
        print(
            f"  [Round 1 Onboard Closed-Loop] states={sorted(seen_states)} min_pel_z={min_pelvis_z:.3f}m "
            f"max_obj_z={runner.max_obj_z:.3f}m med_approach_vis_err={med_vis_cm:.2f}cm "
            f"latched_step={latched_step} final_goal_xy={info['goal_dist_xy_m']*100:.2f}cm "
            f"final_c2_yaw_err={info['goal_yaw_err_c2_deg']:.2f}deg"
        )
        # Note: Normal G1 deep squat to grasp a 0.14m floor box reaches pelvis_z ~ 0.44m (a fall is < 0.35m).
        assert min_pelvis_z > 0.38, f"Robot fell during onboard depth closed-loop: min_pelvis_z={min_pelvis_z:.3f}"
        assert "VISION_TRACK" in seen_states and "BLIND_FK_LOCK" in seen_states, f"Missing expected fusion states: {seen_states}"
        assert runner.has_lifted_box and runner.max_obj_z > 0.60
        assert latched_step > 0 and info["goal_dist_xy_m"] < 0.24, (
            f"Did not complete/latch placement cleanly: latched_step={latched_step}, err={info['goal_dist_xy_m']:.3f} m"
        )

        # Round 2: Relocate box 1.35 m ahead of robot in Gemini 335 FOV and verify zero-GT visual re-acquisition & unlock!
        torso_p = runner.mj_data.xpos[runner.torso_body_id].copy()
        torso_q = runner.mj_data.xquat[runner.torso_body_id].copy()
        R_wt = quat_to_rotmat_np(torso_q)
        fwd_xy = R_wt[:2, 0] / max(float(np.linalg.norm(R_wt[:2, 0])), 1e-6)
        reloc_xy = torso_p[:2] + 1.35 * fwd_xy
        o_adr = runner.obj_qpos_adr
        runner.mj_data.qpos[o_adr : o_adr + 3] = [reloc_xy[0], reloc_xy[1], 0.14]
        runner.mj_data.qpos[o_adr + 3 : o_adr + 7] = [1.0, 0.0, 0.0, 0.0]
        runner.mj_data.qvel[runner.obj_dof_adr : runner.obj_dof_adr + 6] = 0.0
        mujoco.mj_forward(runner.mj_model, runner.mj_data)

        unlocked_ok = False
        reacquired_err_cm = 999.0
        for _ in range(35):
            info2 = runner.step()
            if info2["is_latched"] < 0.5:
                unlocked_ok = True
            if info2["fusion_state"] == "VISION_TRACK":
                reacquired_err_cm = min(reacquired_err_cm, float(info2["vision_pos_err_m"]) * 100.0)
        print(
            f"  [Round 2 Relocated Box Re-Acquisition] unlocked={unlocked_ok} "
            f"reacquired_vis_err={reacquired_err_cm:.2f}cm state={info2['fusion_state']}"
        )
        assert unlocked_ok and reacquired_err_cm < 4.0, (
            f"Failed to visually re-acquire relocated box without GT: unlocked={unlocked_ok}, err={reacquired_err_cm:.2f}cm"
        )
    finally:
        runner.close()
    print("[PASS] test_closed_loop_onboard_gemini335_carry_and_relocation")


def test_stereo_noise_flying_pixels_and_clutter_rgbd_segmentation() -> None:
    """Verify Gemini 335 stereo IR noise + edge-veil flying-pixel scrubbing + D2C RGB+Depth clutter rejection."""
    # 1. Pure-NumPy YUYV -> RGB conversion sanity check
    yuyv = np.zeros((4, 8, 2), dtype=np.uint8)
    yuyv[..., 0] = 160
    yuyv[:, 0::2, 1] = 90   # U < 128
    yuyv[:, 1::2, 1] = 175  # V > 128 -> warm reddish-brown
    rgb_conv = yuyv_to_rgb_np(yuyv)
    assert rgb_conv.shape == (4, 8, 3) and int(rgb_conv[0, 0, 0]) > int(rgb_conv[0, 0, 2]) + 40

    # 2. Explicit synthetic edge-veil flying-pixel scrubbing check (>95% veil removal, 100% flat-surface retention)
    synth = np.full((30, 30), 1.50, dtype=np.float32)
    synth[8:22, 8:22] = 0.90  # Foreground box at 0.90m against 1.50m background
    synth[8:22, 7] = 1.18     # Classic linear stereo edge-veil flying pixels on left boundary!
    synth[7, 8:22] = 1.22     # Classic linear stereo edge-veil flying pixels on top boundary!
    synth[3, 3] = 0.55        # Isolated single-pixel depth spike!
    cleaned = filter_depth_flying_pixels(synth)
    assert np.all(cleaned[9:21, 9:21] == 0.90), "Interior box depth pixels must remain 100% intact!"
    assert np.all(cleaned[8:22, 7] == 0.0) and np.all(cleaned[7, 8:22] == 0.0), "Edge-veil flying pixels not scrubbed!"
    assert cleaned[3, 3] == 0.0, "Isolated depth spike not scrubbed!"

    # 3. Cluttered MuJoCo laboratory scene (`clutter_sim=True`) + 1.2x severe stereo IR noise + RGB noise!
    xml_path, spec, _ = build_mujoco_scene_xml(
        "CarryBox", descriptions_dir=FUSION_ROOT / "descriptions", fast_render=True, clutter_sim=True
    )
    mj_model = mujoco.MjModel.from_xml_path(str(xml_path))
    mj_data = mujoco.MjData(mj_model)
    mj_data.qpos[0:3] = [0.0, 0.0, 0.755]
    mj_data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    q_sdk = np.zeros(29, dtype=np.float64)
    for idx, jname in enumerate(G1_29DOF_SDK_JOINT_NAMES):
        if "hip_pitch" in jname:
            q_sdk[idx] = -0.312
        elif "knee" in jname:
            q_sdk[idx] = 0.669
        elif "ankle_pitch" in jname:
            q_sdk[idx] = -0.363
        elif "elbow" in jname:
            q_sdk[idx] = 0.6
        jid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        mj_data.qpos[mj_model.jnt_qposadr[jid]] = q_sdk[idx]

    obj_jid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, "obj_freejoint")
    o_adr = int(mj_model.jnt_qposadr[obj_jid])
    torso_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")

    intr = DepthIntrinsics.gemini335_d2c_848x480().scaled(0.5)  # 424x240 interactive D2C resolution
    kin_engine = G1NumpyKinematics()
    box_dims = tuple(2.0 * float(h) for h in spec.default_half_extents)
    est_rgbd = DepthBoxEstimator(box_dims_xyz=box_dims)
    est_depth_only = DepthBoxEstimator(box_dims_xyz=box_dims, color_prior=None)

    rend = mujoco.Renderer(mj_model, height=intr.height, width=intr.width)
    rgb_buf = np.empty((intr.height, intr.width, 3), dtype=np.uint8)
    z_buf = np.empty((intr.height, intr.width), dtype=np.float32)
    opt = mujoco.MjvOption()
    opt.geomgroup[2] = 0
    opt.sitegroup[:] = 0
    rng = np.random.default_rng(2026)
    noise_cfg = Gemini335NoiseConfig(frame_drop_prob=0.0)

    def _capture_noisy_rgbd(noise_scale: float = 1.2) -> tuple[np.ndarray, np.ndarray]:
        rend.update_scene(mj_data, camera="gemini335_d2c", scene_option=opt)
        rend._gl_context.make_current()
        mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, rend._mjr_context)
        mujoco.mjr_render(rend._rect, rend._scene, rend._mjr_context)
        mujoco.mjr_readPixels(rgb_buf, z_buf, rend._rect, rend._mjr_context)
        ext = mj_model.stat.extent
        zn, zf = np.float32(mj_model.vis.map.znear * ext), np.float32(mj_model.vis.map.zfar * ext)
        cc = np.float32(-0.5) * (-(zf + zn) / (zf - zn)) - np.float32(0.5)
        dc = np.float32(-0.5) * (-(np.float32(2) * zf * zn) / (zf - zn))
        dep = np.flipud((dc / (z_buf.astype(np.float64) + cc)).astype(np.float32)).copy()
        rgb = np.flipud(rgb_buf).copy()
        d_y16, _ = simulate_gemini335_depth_noise(dep, rng, noise_cfg, scale=noise_scale)
        rgb_n = simulate_gemini335_rgb_noise(rgb, rng, noise_cfg, scale=noise_scale)
        return rgb_n, d_y16

    try:
        # Case A: Place brown CarryBox further back `(2.25, -0.22, 0.14)` with clear optical line-of-sight alongside
        # closer identical-size BLUE crate `(1.88, 0.42)`, GRAY bin `(1.35, -0.75)`, and steel cylinder `(0.72, 0.22)`,
        # PLUS touching within 3 cm of the identical-size blue crate!
        clutter_poses = [
            ("far_beyond_near_crates", (2.10, -0.22, 0.14), -35.0),
            ("touching_blue_crate_3cm", (1.88, 0.09, 0.14), 15.0),  # Only 3 cm gap from 0.30m blue crate at y=+0.42!
            ("rot90_noisy_clutter", (1.30, 0.45, 0.14), 90.0),
        ]
        for label, pos_w, yaw_deg in clutter_poses:
            yr = math.radians(yaw_deg)
            q_w = np.array([math.cos(0.5 * yr), 0.0, 0.0, math.sin(0.5 * yr)], dtype=np.float64)
            mj_data.qpos[o_adr : o_adr + 3] = pos_w
            mj_data.qpos[o_adr + 3 : o_adr + 7] = q_w
            mujoco.mj_forward(mj_model, mj_data)
            kin_st = kin_engine.compute_state(q_sdk, pelvis_quat_wxyz=mj_data.qpos[3:7])
            gt_pos_b, gt_quat_b = subtract_frame_transforms_np(
                mj_data.xpos[torso_id], mj_data.xquat[torso_id], np.asarray(pos_w), q_w
            )

            rgb_n, d_y16 = _capture_noisy_rgbd(noise_scale=1.2)
            det_rgbd = est_rgbd.detect(d_y16, intr, kin_st, color_rgb=rgb_n)
            det_donly = est_depth_only.detect(d_y16, intr, kin_st, color_rgb=None)

            assert det_rgbd.valid, f"RGB+D failed on noisy cluttered {label}!"
            assert len(det_rgbd.obstacles_b) >= 2, f"Expected >=2 non-box 3D obstacles detected, got {det_rgbd.obstacles_b}"
            err_rgbd_cm = float(np.linalg.norm(det_rgbd.obj_pos_b - gt_pos_b)) * 100.0
            err_donly_cm = float(np.linalg.norm(det_donly.obj_pos_b - gt_pos_b)) * 100.0 if det_donly.valid else 999.0
            c2_err = _c2_yaw_err_deg(
                kin_st.R_g_torso @ quat_to_rotmat_np(det_rgbd.obj_quat_b),
                kin_st.R_g_torso @ quat_to_rotmat_np(gt_quat_b),
            )
            print(
                f"  [Noisy1.2x+Clutter {label:24s}] RGB+D err={err_rgbd_cm:4.2f}cm (yaw={c2_err:4.2f}deg, obs={len(det_rgbd.obstacles_b)}) "
                f"| Depth-Only err={err_donly_cm:6.2f}cm"
            )
            assert err_rgbd_cm < 4.5 and c2_err < 8.0, f"Noisy RGB+D error too high on {label}: {err_rgbd_cm:.2f}cm, {c2_err:.2f}deg"
            if label in ("far_beyond_near_crates", "touching_blue_crate_3cm"):
                assert err_donly_cm > 15.0, "Expected pure-depth without RGB prior to be distracted/merged by adjacent identical-size blue crate!"
    finally:
        rend.close()
    print("[PASS] test_stereo_noise_flying_pixels_and_clutter_rgbd_segmentation")


if __name__ == "__main__":
    test_calibrated_intrinsics_extrinsics_and_crop()
    test_mujoco_gemini335_ground_and_multipose_c2_box_detection()
    test_stereo_noise_flying_pixels_and_clutter_rgbd_segmentation()
    test_closed_loop_onboard_gemini335_carry_and_relocation()
    print("ALL GEMINI 335 ONBOARD PERCEPTION TESTS PASSED!")
