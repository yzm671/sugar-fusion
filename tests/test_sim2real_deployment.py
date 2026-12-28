"""Comprehensive Offline Deployment, Safety Invariant & Zero-PyTorch ONNX Closed-Loop Test Suite (`TC-01` ~ `TC-09`).

Verifies every hard invariant from `AI_CONTEXT_G1_SIM2REAL_ISSUES_AND_INVARIANTS.md` (`INV-01` ~ `INV-12`)
without requiring real Unitree G1 hardware or ROS 2:
  - TC-01: Python 3.8.10 AST compatibility on all onboard deployment modules (`INV-01`)
  - TC-02: `SafetyGuard` hard-fault survival trips, slew clamp & uniform `kd=8.0` damping (`INV-03/04/05`)
  - TC-03: `5_session` `PRE_HANGING -> GROUND_VERIFY (press c calib) -> SEARCH_AND_STAND (1.5s settle)` (`INV-05/06`)
  - TC-04: `INV-08` minimum `>= 0.55 m` net carry distance guard vs `--move_xy 0.90 0`
  - TC-05: Mid-approach box relocation re-anchor, 6-frame dropout recovery & holding reacquire block (`ISS-08 / INV-10`)
  - TC-06: Dual-state `PAUSED_STAND` (empty full-stand vs holding arms-locked SDK `15..28` + `contact=1.0`) & `AsyncPlanner` (`INV-07/10`)
  - TC-07: Global `o` / remote `L2+B` 1-frame damping + `run.npz` black-box persistence (`INV-04/05`)
  - TC-08: Zero-PyTorch ONNX (`tracker.onnx` + `generator_*.onnx`) closed-loop MuJoCo carry verification
  - TC-09: `orin_check` latency budgets + `build_g1_runner_bundle` tarball & `SHA256SUMS` self-verification (`INV-11/12`)
  - TC-10: `ShmGemini335Reader` binary roundtrip & `GeminiLiveVisionAdapter` online `GROUND_VERIFY` calibration (`+1.30°/+5.52°`)
"""

from __future__ import annotations

import ast
import math
from pathlib import Path
import struct
import sys
import tarfile
import tempfile
import time
import unittest

import numpy as np

_FUSION_ROOT = Path(__file__).resolve().parents[1]
if str(_FUSION_ROOT) not in sys.path:
    sys.path.insert(0, str(_FUSION_ROOT))

from scripts.sim2real.build_g1_runner_bundle import build_bundle  # noqa: E402
from scripts.sim2real.depth_box_perception import BoxDetectionResult  # noqa: E402
from scripts.sim2real.deploy_g1_onboard import (  # noqa: E402
    GeminiLiveVisionAdapter,
    LowStateSnapshot,
    OnboardSessionFSM,
    REMOTE_BIT_B,
    REMOTE_BIT_L2,
    SessionConfig,
    ShmGemini335Reader,
    UnitreeG1LowLevelBridge,
    compose_calibrated_gemini_extrinsic,
    configure_cyclonedds_loopback_if_needed,
    drain_sdk_channel_latest,
    load_local_gemini_calib_rpy_deg,
    resolve_sdk_channel_reader,
)
from scripts.sim2real.gemini335_camera import (  # noqa: E402
    GEMINI335_D2C_848X480,
    Gemini335D2CFrame,
    meters_to_depth_y16_mm,
)
from scripts.sim2real.kinematics_np import G1NumpyKinematics, make_se3, quat_to_rotmat_np, sugar_rot6d_from_quat_np  # noqa: E402
from scripts.sim2real.orin_check import benchmark_runtime, check_bundle_integrity, check_py38_ast  # noqa: E402
from scripts.sim2real.policy_runtime import (  # noqa: E402
    AsyncPlanner,
    OnboardRuntimeConfig,
    OnnxGeneratorBackend,
    OnnxTrackerBackend,
    PolicyRuntime,
    RuntimeStepInput,
)
from scripts.sim2real.pose_fusion_fsm import BoxPoseFusionFSM  # noqa: E402
from scripts.sim2real.safety_guard import SafetyGuard, SafetyGuardConfig, compute_damping_kd_sdk  # noqa: E402


def _load_onnx_runtime(enable_avoidance: bool = False) -> PolicyRuntime:
    onnx_dir = _FUSION_ROOT / "sim2real" / "models" / "v35b_onnx"
    tracker = OnnxTrackerBackend(onnx_dir / "tracker.onnx", onnx_dir / "tracker_meta.json", intra_threads=2)
    generator = OnnxGeneratorBackend(
        onnx_dir / "generator_obs_encoder.onnx",
        onnx_dir / "generator_denoiser.onnx",
        onnx_dir / "generator_meta.json",
        ddim_steps=4,
        intra_threads=2,
    )
    return PolicyRuntime(tracker, generator, OnboardRuntimeConfig(enable_avoidance=enable_avoidance), seed=0)


def _make_lowstate(
    q_sdk: np.ndarray,
    *,
    qd_sdk: np.ndarray | None = None,
    imu_quat: np.ndarray | None = None,
    age_ms: float = 2.0,
    remote_keys: int = 0,
    t_s: float = 1.0,
    motor_temp_max_c: float = 25.0,
    motor_temp_hot_idx: int = -1,
) -> LowStateSnapshot:
    return LowStateSnapshot(
        valid=True,
        timestamp_s=t_s,
        age_ms=age_ms,
        q_sdk=np.asarray(q_sdk, dtype=np.float64).copy(),
        qd_sdk=(np.zeros(29, dtype=np.float64) if qd_sdk is None else np.asarray(qd_sdk, dtype=np.float64).copy()),
        imu_quat_wxyz=(
            np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
            if imu_quat is None
            else np.asarray(imu_quat, dtype=np.float64).copy()
        ),
        imu_gyro_b=np.zeros(3, dtype=np.float64),
        remote_keys=int(remote_keys),
        motor_temp_max_c=float(motor_temp_max_c),
        motor_temp_hot_idx=int(motor_temp_hot_idx),
    )


def _make_det(pos_b: tuple[float, float, float], conf: float = 0.90) -> BoxDetectionResult:
    q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return BoxDetectionResult(
        valid=True,
        obj_pos_b=np.array(pos_b, dtype=np.float64),
        obj_quat_b=q,
        obj_ori_6d=sugar_rot6d_from_quat_np(q),
        confidence=float(conf),
        num_cluster_points=120,
        mode="top_rect",
    )


class TestSim2RealDeployment(unittest.TestCase):
    """End-to-end offline deployment & invariant regression suite."""

    def test_tc01_python38_ast_compatibility(self) -> None:
        res = check_py38_ast(_FUSION_ROOT)
        self.assertTrue(res["ok"], "Py3.8 AST failures: %s" % res["failures"])
        # Also check this test file itself (`INV-01`)
        ast.parse(Path(__file__).read_text(encoding="utf-8"), filename=__file__, feature_version=(3, 8))

    def test_tc02_safety_guard_hard_faults_and_damping(self) -> None:
        kd = compute_damping_kd_sdk()
        self.assertEqual(kd.shape, (29,))
        self.assertTrue(np.allclose(kd, 8.0))

        guard = SafetyGuard(SafetyGuardConfig())
        q0 = np.zeros(29, dtype=np.float64)
        qd0 = np.zeros(29, dtype=np.float64)
        kp = np.full(29, 100.0, dtype=np.float64)
        kd_run = np.full(29, 4.0, dtype=np.float64)
        q_ok = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

        # Normal command passes and obeys per-step slew limit
        guard.reset(q0)
        r_ok = guard.filter_command(
            q_cmd_sdk=np.full(29, 1.0), kp_sdk=kp, kd_sdk=kd_run, imu_quat_wxyz=q_ok, q_meas_sdk=q0, qd_meas_sdk=qd0, lowstate_age_ms=5.0
        )
        self.assertTrue(r_ok.ok and (not r_ok.hard_fault))
        self.assertLessEqual(float(np.max(np.abs(r_ok.q_target_sdk - q0))), guard.cfg.max_q_target_step_rad + 1e-6)

        # Hard fault 1: Roll > 45 deg -> immediate kp=0, kd=8.0 damping
        guard.reset(q0)
        ang = math.radians(52.0)
        q_roll = np.array([math.cos(0.5 * ang), math.sin(0.5 * ang), 0.0, 0.0], dtype=np.float64)
        r_roll = guard.filter_command(
            q_cmd_sdk=q0, kp_sdk=kp, kd_sdk=kd_run, imu_quat_wxyz=q_roll, q_meas_sdk=q0, qd_meas_sdk=qd0, lowstate_age_ms=5.0
        )
        self.assertTrue(r_roll.hard_fault and "roll_exceeded" in r_roll.fault_reason)
        self.assertTrue(np.allclose(r_roll.kp_sdk, 0.0) and np.allclose(r_roll.kd_sdk, 8.0))

        # Hard fault 2: LowState timeout > 100 ms
        guard.reset(q0)
        r_to = guard.filter_command(
            q_cmd_sdk=q0, kp_sdk=kp, kd_sdk=kd_run, imu_quat_wxyz=q_ok, q_meas_sdk=q0, qd_meas_sdk=qd0, lowstate_age_ms=115.0
        )
        self.assertTrue(r_to.hard_fault and "lowstate_timeout" in r_to.fault_reason)

        # Hard fault 3: Joint velocity > 28 rad/s
        guard.reset(q0)
        qd_bad = np.zeros(29, dtype=np.float64)
        qd_bad[3] = 30.5
        r_vel = guard.filter_command(
            q_cmd_sdk=q0, kp_sdk=kp, kd_sdk=kd_run, imu_quat_wxyz=q_ok, q_meas_sdk=q0, qd_meas_sdk=qd_bad, lowstate_age_ms=5.0
        )
        self.assertTrue(r_vel.hard_fault and "joint_vel_exceeded" in r_vel.fault_reason)

        # Hard fault 4: NaN command
        guard.reset(q0)
        q_nan = q0.copy()
        q_nan[0] = float("nan")
        r_nan = guard.filter_command(
            q_cmd_sdk=q_nan, kp_sdk=kp, kd_sdk=kd_run, imu_quat_wxyz=q_ok, q_meas_sdk=q0, qd_meas_sdk=qd0, lowstate_age_ms=5.0
        )
        self.assertTrue(r_nan.hard_fault and "nan" in r_nan.fault_reason)

    def test_tc03_tc04_session_workflow_calib_settle_and_min_move_guard(self) -> None:
        rt = _load_onnx_runtime(enable_avoidance=False)
        q0 = rt.default_q_sdk.astype(np.float64)
        T_eye = np.eye(4, dtype=np.float64)
        T_eye[2, 3] = 0.76
        with tempfile.TemporaryDirectory() as td:
            calib_p = Path(td) / "gemini335_calib.yaml"
            # Case A: Static target too close (`0.13 m < 0.55 m`, `ISS-01 / INV-08`) MUST refuse start without damping!
            fsm = OnboardSessionFSM(
                rt,
                SafetyGuard(),
                BoxPoseFusionFSM(),
                G1NumpyKinematics(),
                SessionConfig(static_target_pos_w=(1.13, 0.0, 0.14), box_settle_sec=0.10),
                calib_path=calib_p,
            )
            # Stay in PRE_HANGING for 150 steps -> NEVER auto-damps (`INV-05`)
            for i in range(150):
                res = fsm.step(lowstate=_make_lowstate(q0, t_s=0.02 * i), T_W_torso=T_eye, lio_age_ms=10.0, vision_det=None, has_new_vision_frame=False)
                self.assertFalse(res.hard_fault)
            self.assertEqual(fsm.state, "PRE_HANGING")

            # Press Enter -> GROUND_VERIFY -> press 'c' -> writes gemini335_calib.yaml -> SEARCH_AND_STAND
            fsm.step(lowstate=_make_lowstate(q0), T_W_torso=T_eye, lio_age_ms=10.0, vision_det=None, has_new_vision_frame=False, key_pressed="enter")
            self.assertEqual(fsm.state, "GROUND_VERIFY")
            fsm.step(
                lowstate=_make_lowstate(q0),
                T_W_torso=T_eye,
                lio_age_ms=10.0,
                vision_det=None,
                has_new_vision_frame=False,
                key_pressed="c",
                on_calibrate_ground=lambda: (True, 0.04, 0.003, (1.30, 5.52, 0.0)),
            )
            self.assertEqual(fsm.state, "SEARCH_AND_STAND")
            self.assertTrue(calib_p.exists())
            self.assertAlmostEqual(load_local_gemini_calib_rpy_deg(calib_p)[1], 5.52, places=2)

            # Feed stationary valid box at x=1.00 m -> target at 1.13 m (gdist=0.13 < 0.55) -> MUST refuse start!
            det_box = _make_det((1.00, 0.0, -0.62), conf=0.92)
            for _ in range(12):
                res = fsm.step(lowstate=_make_lowstate(q0), T_W_torso=T_eye, lio_age_ms=10.0, vision_det=det_box, has_new_vision_frame=True)
                self.assertFalse(res.hard_fault)
            self.assertEqual(fsm.state, "SEARCH_AND_STAND")
            self.assertIn("REFUSED", fsm.last_alert)

            # Switch to default `--move_xy 0.90 0` (`INV-08`) -> starts CARRY_ACTIVE cleanly after settle window!
            fsm.cfg.static_target_pos_w = None
            fsm.cfg.move_xy = (0.90, 0.0)
            for _ in range(8):
                fsm.step(lowstate=_make_lowstate(q0), T_W_torso=T_eye, lio_age_ms=10.0, vision_det=det_box, has_new_vision_frame=True)
            self.assertEqual(fsm.state, "CARRY_ACTIVE")
            self.assertAlmostEqual(float(rt.target_pos_w[0]), 1.90, places=2)
        rt.close()

    def test_tc05_tc06_tc07_reacquire_dual_pause_async_mutex_and_estop(self) -> None:
        # 1. AsyncPlanner strict single-thread mutual exclusion (`INV-07`)
        def _slow_predict(**kwargs: object) -> np.ndarray:
            time.sleep(0.05)
            return np.zeros((36, 36), dtype=np.float32)

        ap = AsyncPlanner(_slow_predict)
        self.assertTrue(ap.can_request())
        self.assertTrue(ap.request(10, {}))
        self.assertFalse(ap.can_request())
        self.assertFalse(ap.request(11, {}))
        ap.cancel()
        time.sleep(0.08)
        self.assertIsNone(ap.poll())  # Cancelled result discarded cleanly!
        self.assertTrue(ap.can_request())
        ap.close()

        # 2. Mid-approach relocation + 6-frame dropout + holding-box reacquire block + dual-state pause + `o`/L2+B
        rt = _load_onnx_runtime(enable_avoidance=False)
        q0 = rt.default_q_sdk.astype(np.float64)
        T_eye = np.eye(4, dtype=np.float64)
        T_eye[2, 3] = 0.76
        fsm = OnboardSessionFSM(rt, SafetyGuard(), BoxPoseFusionFSM(), G1NumpyKinematics(), SessionConfig(box_settle_sec=0.06))
        fsm.state = "SEARCH_AND_STAND"
        rt.init_history_from_measurement(q0, np.zeros(29), np.zeros(3), np.array([0.0, 0.0, -1.0]))

        det1 = _make_det((0.90, 0.0, -0.62))
        for _ in range(5):
            fsm.step(lowstate=_make_lowstate(q0), T_W_torso=T_eye, lio_age_ms=10.0, vision_det=det1, has_new_vision_frame=True)
        self.assertEqual(fsm.state, "CARRY_ACTIVE")

        # Relocate box by +0.30 m laterally -> re-anchors target without damping (`ISS-08`)
        det_moved = _make_det((0.90, 0.30, -0.62))
        fsm.step(lowstate=_make_lowstate(q0), T_W_torso=T_eye, lio_age_ms=10.0, vision_det=det_moved, has_new_vision_frame=True)
        self.assertEqual(fsm.state, "CARRY_ACTIVE")
        self.assertAlmostEqual(float(rt.target_pos_w[1]), 0.30, places=2)

        # Lose box for 6 consecutive frames -> returns to SEARCH_AND_STAND + requests reacquire (`ISS-08`)
        for _ in range(6):
            res = fsm.step(lowstate=_make_lowstate(q0), T_W_torso=T_eye, lio_age_ms=10.0, vision_det=None, has_new_vision_frame=True)
            self.assertFalse(res.hard_fault)
        self.assertEqual(fsm.state, "SEARCH_AND_STAND")
        self.assertTrue(fsm.reacquire_requested)

        # Simulate holding box (`BLIND_FK_LOCK`) + pressing `p` -> arms SDK 15..28 MUST stay locked & contact=1.0 (`INV-10`)
        fsm.state = "CARRY_ACTIVE"
        fsm.fusion.state = "BLIND_FK_LOCK"
        rt.has_lifted_box = True
        grasp_cmd_bfs = rt.build_stand_cmd_bfs(rt.default_q_pol, contact=1.0)
        grasp_cmd_bfs[:29][rt.arm_mask_bfs] = 0.77  # Distinct arm clamp posture
        rt.current_cmd_36_bfs = grasp_cmd_bfs.copy()
        rt.current_cmd_36_pol = rt._bfs_cmd_to_pol(grasp_cmd_bfs)

        fsm.step(lowstate=_make_lowstate(q0), T_W_torso=T_eye, lio_age_ms=10.0, vision_det=None, has_new_vision_frame=True, key_pressed="p")
        self.assertEqual(fsm.state, "PAUSED_STAND")
        self.assertTrue(fsm.reacquire_blocked)
        self.assertTrue(rt.pause_holding_box)
        # Step 45 times to finish posture ramp: arms MUST remain locked at 0.77 and contact MUST stay 1.0!
        for _ in range(45):
            fsm.step(lowstate=_make_lowstate(q0), T_W_torso=T_eye, lio_age_ms=10.0, vision_det=None, has_new_vision_frame=False)
        self.assertTrue(np.allclose(rt.current_cmd_36_bfs[:29][rt.arm_mask_bfs], 0.77, atol=1e-5))
        self.assertAlmostEqual(float(rt.current_cmd_36_bfs[35]), 1.0, places=5)

        # Press `p` again -> resumes CARRY_ACTIVE directly with `has_lifted_box=True`
        fsm.step(lowstate=_make_lowstate(q0), T_W_torso=T_eye, lio_age_ms=10.0, vision_det=None, has_new_vision_frame=False, key_pressed="p")
        self.assertEqual(fsm.state, "CARRY_ACTIVE")
        self.assertTrue(rt.has_lifted_box)

        # Remote `L2+B` instant 1-frame damping + `run.npz` black-box persistence (`INV-04/05`)
        res_stop = fsm.step(
            lowstate=_make_lowstate(q0, remote_keys=(REMOTE_BIT_L2 | REMOTE_BIT_B)),
            T_W_torso=T_eye,
            lio_age_ms=10.0,
            vision_det=None,
            has_new_vision_frame=False,
        )
        self.assertEqual(fsm.state, "DAMPING_HOLD")
        self.assertTrue(np.allclose(res_stop.kp_sdk, 0.0) and np.allclose(res_stop.kd_sdk, 8.0))

        with tempfile.TemporaryDirectory() as td:
            npz_p = fsm.save_run_npz(Path(td) / "run.npz")
            with np.load(str(npz_p)) as data:
                for k in ("t_s", "fsm_state", "q_sdk", "q_cmd_sdk", "compute_ms", "fault_reason"):
                    self.assertIn(k, data)
                self.assertGreater(data["q_sdk"].shape[0], 50)
        rt.close()

    def test_tc08_zero_pytorch_onnx_closed_loop_mujoco_carry(self) -> None:
        """Verify exported opset-16 ONNX models drive G1 through a complete lift + carry + place in 500Hz MuJoCo!"""
        import mujoco
        from scripts.sim2sim.scene_builder import build_mujoco_scene_xml

        rt = _load_onnx_runtime(enable_avoidance=False)
        box_mf = (
            _FUSION_ROOT / "data" / "CarryBoxUnified"
            if (_FUSION_ROOT / "data" / "CarryBoxUnified" / "box_spec.json").is_file()
            else _FUSION_ROOT / "sim2real" / "assets" / "CarryBoxUnified"
        )
        xml_path, spec, _ = build_mujoco_scene_xml(
            "CarryBox", descriptions_dir=_FUSION_ROOT / "descriptions", motion_folder=box_mf
        )
        mj_model = mujoco.MjModel.from_xml_path(str(xml_path))
        mj_data = mujoco.MjData(mj_model)
        mujoco.mj_resetData(mj_model, mj_data)

        from scripts.sim2real.kinematics_np import G1_29DOF_SDK_JOINT_NAMES, rotmat_to_quat_np, subtract_frame_transforms_np

        sdk_qpos_adrs = [int(mj_model.jnt_qposadr[mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, n)]) for n in G1_29DOF_SDK_JOINT_NAMES]
        sdk_dof_adrs = [int(mj_model.jnt_dofadr[mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, n)]) for n in G1_29DOF_SDK_JOINT_NAMES]
        sdk_ctrl_ids = [int(mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_ACTUATOR, n)) for n in G1_29DOF_SDK_JOINT_NAMES]
        pel_q = int(mj_model.jnt_qposadr[mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, "pelvis_freejoint")])
        pel_v = int(mj_model.jnt_dofadr[mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, "pelvis_freejoint")])
        obj_q = int(mj_model.jnt_qposadr[mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, "obj_freejoint")])
        obj_v = int(mj_model.jnt_dofadr[mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, "obj_freejoint")])
        torso_bid = int(mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "torso_link"))
        l_ank_bid = int(mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link"))
        r_ank_bid = int(mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link"))

        mj_data.qpos[pel_q : pel_q + 3] = [0.0, 0.0, 0.76]
        mj_data.qpos[pel_q + 3 : pel_q + 7] = [1.0, 0.0, 0.0, 0.0]
        mj_data.qpos[sdk_qpos_adrs] = rt.default_q_sdk
        mj_data.qpos[obj_q : obj_q + 3] = [0.90, 0.0, 0.14]
        mj_data.qpos[obj_q + 3 : obj_q + 7] = [1.0, 0.0, 0.0, 0.0]
        mj_data.ctrl[sdk_ctrl_ids] = rt.default_q_sdk
        mujoco.mj_forward(mj_model, mj_data)

        rt.init_history_from_measurement(rt.default_q_sdk, np.zeros(29), np.zeros(3), np.array([0.0, 0.0, -1.0]))
        ok_t, _ = rt.set_target_world([1.85, 0.0, 0.14], [1.0, 0.0, 0.0, 0.0], box_pos_w=[0.90, 0.0, 0.14])
        self.assertTrue(ok_t)

        min_pz = 9.0
        max_oz = 0.0
        for s in range(1400):
            q_sdk = mj_data.qpos[sdk_qpos_adrs].copy()
            qd_sdk = mj_data.qvel[sdk_dof_adrs].copy()
            rq = mj_data.qpos[pel_q + 3 : pel_q + 7].copy()
            R_wp = quat_to_rotmat_np(rq)
            proj_g = R_wp.T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
            ang_vel_b = mj_data.qvel[pel_v + 3 : pel_v + 6].copy()

            t_p = mj_data.xpos[torso_bid].copy()
            t_R = mj_data.xmat[torso_bid].reshape(3, 3).copy()
            t_q = rotmat_to_quat_np(t_R)
            T_W_torso = make_se3(t_R, t_p)
            op_w = mj_data.qpos[obj_q : obj_q + 3].copy()
            oq_w = mj_data.qpos[obj_q + 3 : obj_q + 7].copy()
            op_b, oq_b = subtract_frame_transforms_np(t_p, t_q, op_w, oq_w)
            o_spd = float(np.linalg.norm(mj_data.qvel[obj_v : obj_v + 3]))

            inp = RuntimeStepInput(
                q_sdk=q_sdk,
                qd_sdk=qd_sdk,
                base_ang_vel_b=ang_vel_b,
                project_gravity_b=proj_g,
                T_W_torso=T_W_torso,
                obj_pos_b=op_b,
                obj_quat_b=oq_b,
                gen_obj_pos_b=op_b,
                gen_obj_quat_b=oq_b,
                est_obj_z_m=float(op_w[2]),
                est_obj_speed_mps=o_spd,
                pelvis_z_m=float(mj_data.qpos[pel_q + 2]),
                max_ankle_z_m=float(max(mj_data.xpos[l_ank_bid, 2], mj_data.xpos[r_ank_bid, 2])),
                fusion_state="VISION_TRACK",
            )
            # Simulate realistic 40 ms (2-step) async Generator latency in unpaced headless CPU loop
            if rt.planner.is_pending() and rt.planner.pending_age_steps(rt.step_count) >= 2:
                while rt.planner.is_pending():
                    time.sleep(0.001)
            out = rt.step(inp, active_carry=True, sync_first_plan=(s == 0))
            mj_data.ctrl[sdk_ctrl_ids] = out.q_target_sdk
            for _ in range(10):
                mujoco.mj_step(mj_model, mj_data)
            min_pz = min(min_pz, float(mj_data.qpos[pel_q + 2]))
            max_oz = max(max_oz, float(mj_data.qpos[obj_q + 2]))
            if out.is_latched:
                break

        final_dist_cm = float(np.linalg.norm(mj_data.qpos[obj_q : obj_q + 2] - np.array([1.85, 0.0]))) * 100.0
        print(
            "  [TC-08 Zero-PyTorch ONNX Closed-Loop] steps=%d latched=%s min_pz=%.3fm max_oz=%.3fm final_err=%.1fcm"
            % (s + 1, rt.is_latched, min_pz, max_oz, final_dist_cm),
            flush=True,
        )
        rt.close()
        self.assertGreaterEqual(min_pz, 0.40)
        self.assertGreater(max_oz, 0.55)
        self.assertTrue(rt.is_latched)
        self.assertLess(final_dist_cm, 20.0)

    def test_tc09_orin_check_and_bundle_self_verification(self) -> None:
        cfg_p = _FUSION_ROOT / "sim2real" / "configs" / "g1edu_u2_v6_v35b.yaml"
        chk = benchmark_runtime(cfg_p, ddim_steps=4, n_tracker=40, n_gen=4)
        print("  [TC-09 OrinCheck]", chk["metrics"], flush=True)
        self.assertTrue(chk["ok"], "orin_check failed: %s" % chk)

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            bundle_p, sha, n_files = build_bundle(td_p / "dist", root=_FUSION_ROOT)
            self.assertTrue(bundle_p.exists())
            self.assertEqual(len(sha), 64)
            self.assertGreaterEqual(n_files, 20)
            extract_dir = td_p / "unpacked"
            with tarfile.open(str(bundle_p), "r:gz") as tf:
                tf.extractall(str(extract_dir))
            unpacked_root = extract_dir / "fusion-g1-runner"
            integ = check_bundle_integrity(unpacked_root)
            self.assertTrue(integ["ok"], "Bundle integrity failed: %s" % integ)
            self.assertEqual(integ["warnings"], [])

            # Standalone zero-PyTorch / zero-MuJoCo unpacked bundle execution gate (catches report 5.1.2!)
            import os
            import subprocess

            clean_env = dict(os.environ)
            clean_env.pop("PYTHONPATH", None)
            clean_env["OMP_NUM_THREADS"] = "2"
            clean_env["MKL_NUM_THREADS"] = "2"
            guard_code = (
                "import sys, runpy\n"
                "class _Block:\n"
                "    def find_spec(self, name, path=None, target=None):\n"
                "        if name.split('.')[0] in ('torch', 'mujoco', 'sugar_rl', 'sugar_il'):\n"
                "            raise ModuleNotFoundError('Forbidden onboard dependency: ' + name)\n"
                "sys.meta_path.insert(0, _Block())\n"
                "script = sys.argv[1]\n"
                "sys.argv = sys.argv[1:]\n"
                "runpy.run_path(script, run_name='__main__')\n"
            )
            for cmd_args in (
                [str(unpacked_root / "scripts" / "sim2real" / "orin_check.py"), "--mode", "preflight"],
                [str(unpacked_root / "scripts" / "sim2real" / "deploy_g1_onboard.py"), "--help"],
            ):
                p = subprocess.run(
                    [sys.executable, "-c", guard_code] + cmd_args,
                    cwd=str(unpacked_root),
                    env=clean_env,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                self.assertEqual(p.returncode, 0, "Standalone bundle cmd %s failed:\n%s\n%s" % (cmd_args, p.stdout, p.stderr))

    def test_tc10_live_vision_adapter_shm_and_ground_calibration(self) -> None:
        """Verify SHM binary reader roundtrip + online ground calibration recovering `(roll=+1.30°, pitch=+5.52°)`."""
        kin = G1NumpyKinematics().compute_state(np.zeros(29, dtype=np.float64), pelvis_quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0]))
        spec = GEMINI335_D2C_848X480
        true_rpy = (1.30, 5.52, 0.0)
        T_true = compose_calibrated_gemini_extrinsic(true_rpy)

        # Ray-cast a noiseless level floor plane `z_gt == kin.z_floor_in_g_torso` through the tilted camera!
        uu, vv = np.meshgrid(np.arange(spec.width, dtype=np.float64), np.arange(spec.height, dtype=np.float64))
        rays_opt = np.stack([(uu - spec.cx) / spec.fx, (vv - spec.cy) / spec.fy, np.ones_like(uu)], axis=-1)
        R_gt_opt = kin.R_g_torso @ T_true[:3, :3]
        cam_gt = kin.R_g_torso @ T_true[:3, 3]
        ray_z_gt = rays_opt[..., 0] * R_gt_opt[2, 0] + rays_opt[..., 1] * R_gt_opt[2, 1] + rays_opt[..., 2] * R_gt_opt[2, 2]
        denom = np.where(ray_z_gt < -1e-4, ray_z_gt, -1.0)
        z_opt = (float(kin.z_floor_in_g_torso) - float(cam_gt[2])) / denom
        depth_m = np.where((ray_z_gt < -1e-4) & (z_opt >= 0.45) & (z_opt <= 3.00), z_opt, 0.0).astype(np.float32)
        depth_u16 = meters_to_depth_y16_mm(depth_m)
        rgb_u8 = np.full((spec.height, spec.width, 3), 120, dtype=np.uint8)

        with tempfile.TemporaryDirectory() as td:
            shm_p = Path(td) / "fusion-gemini335-1000.v1"
            hdr = struct.pack(
                ShmGemini335Reader.HEADER_FMT,
                b"FG35",
                1,
                7,
                int(1.234e9),
                spec.width,
                spec.height,
                1.0,
                1,
            )
            shm_p.write_bytes(hdr + depth_u16.tobytes() + rgb_u8.tobytes())
            reader = ShmGemini335Reader(str(shm_p))
            frm = reader.get_latest_frame()
            self.assertIsNotNone(frm)
            assert frm is not None
            self.assertEqual(frm.frame_index, 7)
            self.assertEqual(frm.depth_m.shape, (480, 848))
            self.assertIsNotNone(frm.color_rgb)

            adapter = GeminiLiveVisionAdapter(calib_rpy_deg=(0.0, 0.0, 0.0), reader=reader)
            # Before calibration: nominal extrinsic MUST flag large tilt (~5.6 deg > 1.0 deg)
            chk0 = adapter.check_ground(kin)
            self.assertIsNotNone(chk0)
            assert chk0 is not None
            self.assertTrue(chk0[0])
            self.assertGreater(chk0[1], 4.5)

            # Online press-`c` iterative calibration MUST recover `(+1.30°, +5.52°)` with residual `< 0.25°` & `< 5 mm`!
            ok_cal, tilt_res, h_res, cal_rpy = adapter.calibrate_ground(kin)
            print(
                "  [TC-10 GroundCalib] ok=%s recovered_rpy=(%.2f, %.2f, %.2f)deg res_tilt=%.3fdeg res_h=%.1fmm"
                % (ok_cal, cal_rpy[0], cal_rpy[1], cal_rpy[2], tilt_res, h_res * 1000.0),
                flush=True,
            )
            self.assertTrue(ok_cal)
            self.assertLess(tilt_res, 0.25)
            self.assertLess(abs(h_res), 0.005)
            self.assertAlmostEqual(cal_rpy[0], 1.30, delta=0.25)
            self.assertAlmostEqual(cal_rpy[1], 5.52, delta=0.25)

            # Verify reacquire_blocked protects cached prior when holding box (`INV-10`), whereas unblocked clears it!
            adapter._last_valid_pos_b = np.array([0.85, 0.0, -0.60], dtype=np.float64)
            adapter._last_valid_quat_b = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
            adapter.poll_detection(kin, reacquire_requested=True, reacquire_blocked=True, frame=frm)
            self.assertFalse(adapter.consumed_reacquire)
            self.assertIsNotNone(adapter._last_valid_pos_b)

            adapter.poll_detection(kin, reacquire_requested=True, reacquire_blocked=False, frame=frm)
            self.assertTrue(adapter.consumed_reacquire)
            self.assertIsNone(adapter._last_valid_pos_b)

    def test_tc11_dual_process_virtual_g1_udp_shm_end_to_end(self) -> None:
        """Launch VirtualG1 simulator + unmodified `deploy_g1_onboard.py` in 2 separate processes over UDP + LIO + SHM!"""
        import subprocess
        from scripts.sim2real.analyze_run_npz import analyze_run_npz

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            shm_p = td_p / "fusion-gemini335-1000.v1"
            log_dir = td_p / "logs"
            sum_p = td_p / "sim_truth.json"

            # Use dedicated high ports & file logs (avoid 4KB OS PIPE deadlock!)
            p_ls, p_lc, p_lio = 29520, 29521, 29510
            sim_log = td_p / "sim.log"
            dep_log = td_p / "dep.log"
            with sim_log.open("w", encoding="utf-8") as fs, dep_log.open("w", encoding="utf-8") as fd:
                sim_proc = subprocess.Popen(
                    [
                        sys.executable,
                        "-u",
                        str(_FUSION_ROOT / "scripts" / "sim2real" / "virtual_g1_sim_bridge.py"),
                        "--transport",
                        "udp",
                        "--udp_lowstate_port",
                        str(p_ls),
                        "--udp_lowcmd_port",
                        str(p_lc),
                        "--lio_port",
                        str(p_lio),
                        "--shm_path",
                        str(shm_p),
                        "--preset",
                        "straight",
                        "--noise_scale",
                        "0.5",
                        "--max_sec",
                        "8.0",
                        "--summary_json",
                        str(sum_p),
                    ],
                    stdin=subprocess.DEVNULL,
                    stdout=fs,
                    stderr=subprocess.STDOUT,
                )
                dep_proc = subprocess.Popen(
                    [
                        sys.executable,
                        "-u",
                        str(_FUSION_ROOT / "scripts" / "sim2real" / "deploy_g1_onboard.py"),
                        "--lowlevel_transport",
                        "udp",
                        "--udp_lowstate_port",
                        str(p_ls),
                        "--udp_lowcmd_port",
                        str(p_lc),
                        "--lio_port",
                        str(p_lio),
                        "--camera_source",
                        "shm",
                        "--shm_path",
                        str(shm_p),
                        "--move_xy",
                        "0.90",
                        "0.0",
                        "--auto_enter_after_sec",
                        "0.6",
                        "--max_sim_sec",
                        "6.5",
                        "--no_exit_prompt",
                        "--log_dir",
                        str(log_dir),
                    ],
                    stdin=subprocess.DEVNULL,
                    stdout=fd,
                    stderr=subprocess.STDOUT,
                )
                dep_proc.wait(timeout=45)
                sim_proc.wait(timeout=45)
            dep_out = dep_log.read_text(encoding="utf-8", errors="replace")
            sim_out = sim_log.read_text(encoding="utf-8", errors="replace")
            self.assertEqual(dep_proc.returncode, 0, "deploy_g1_onboard failed:\n%s\nSIM:\n%s" % (dep_out, sim_out))
            self.assertEqual(sim_proc.returncode, 0, "virtual_g1_sim_bridge failed:\n%s" % sim_out)

            npz_files = list(log_dir.glob("session_*/run.npz"))
            self.assertEqual(len(npz_files), 1, "Expected 1 run.npz, got %s\nOUT:\n%s" % (npz_files, dep_out))
            rep = analyze_run_npz(npz_files[0], sum_p)
            print(
                "  [TC-11 Dual-Process Sim2Sim] states=%s steps=%d fsm_p99=%.2fms loop_p99=%.2fms ls_age_max=%.1fms wd=%d req/del=%d/%d min_pz_active=%.3fm"
                % (
                    "->".join(rep["state_sequence"]),
                    rep["steps"],
                    rep["compute_p99_ms"],
                    rep["loop_total_p99_ms"],
                    rep["lowstate_age_max_ms"],
                    rep["tx_watchdog_trips"],
                    rep["planner_req"],
                    rep["planner_delivered"],
                    rep["sim_truth"]["min_pelvis_z_active_m"],
                ),
                flush=True,
            )
            self.assertIn("GROUND_VERIFY", rep["state_sequence"])
            self.assertIn("SEARCH_AND_STAND", rep["state_sequence"])
            self.assertIn("CARRY_ACTIVE", rep["state_sequence"])
            self.assertGreater(rep["planner_delivered"], 0)
            self.assertEqual(rep["tx_watchdog_trips"], 0)
            self.assertLess(rep["lowstate_age_max_ms"], 80.0)
            self.assertGreater(rep["sim_truth"]["min_pelvis_z_active_m"], 0.38)
            self.assertTrue(rep["sim_truth"]["got_any_cmd"])

    def test_tc12_remote_bug_regressions_dds_reader_postlift_reanchor_and_nan_guard(self) -> None:
        """Regression tests for all remote report findings (5.1.1 SetReader->None, 5.3 calib, 5.4 post-lift reanchor, zero-rot6d)."""
        import os

        # 1. `unitree_sdk2py 1.0.1` `Channel.SetReader` returns `None` and stores DataReader at
        #    `channel._Channel__reader._Reader__reader` (Report 6.3.2); MUST NEVER call blocking `Channel.Read(0)`!
        class _FakeDataReader:
            def __init__(self, msgs: list) -> None:
                self._msgs = list(msgs)

            def take(self, n: int) -> list:
                out = self._msgs[:n]
                self._msgs = self._msgs[n:]
                return out

        class _FakeInternalReader:
            def __init__(self, msgs: list) -> None:
                self._Reader__reader = _FakeDataReader(msgs)

        class _FakeChannelV101:
            def __init__(self) -> None:
                self._Channel__reader = None
                self.read_called = False

            def SetReader(self, qos: object, handler: object, queue_len: int) -> None:
                self._Channel__reader = _FakeInternalReader(["sample_old", "sample_latest"])
                return None

            def Read(self, timeout: object = None) -> None:
                self.read_called = True
                raise AssertionError("Blocking Channel.Read(%r) must NEVER be called!" % (timeout,))

        ch_v101 = _FakeChannelV101()
        ch, rdr = resolve_sdk_channel_reader(ch_v101, qos=None)
        self.assertIsNotNone(rdr)
        self.assertEqual(drain_sdk_channel_latest(ch, rdr), "sample_latest")
        self.assertIsNone(drain_sdk_channel_latest(ch, rdr))
        self.assertFalse(ch_v101.read_called)
        # Even when reader is None, `drain_sdk_channel_latest` MUST return None immediately without calling `Read(0)`!
        self.assertIsNone(drain_sdk_channel_latest(ch_v101, None))
        self.assertFalse(ch_v101.read_called)

        # 2. Loopback unicast auto-configuration for `dds_interface='lo'`
        prev_uri = os.environ.pop("CYCLONEDDS_URI", None)
        try:
            self.assertFalse(configure_cyclonedds_loopback_if_needed("eth0"))
            self.assertTrue(configure_cyclonedds_loopback_if_needed("lo"))
            uri = os.environ.get("CYCLONEDDS_URI", "")
            self.assertIn("AllowMulticast", uri)
            self.assertIn("127.0.0.1", uri)
        finally:
            if prev_uri is None:
                os.environ.pop("CYCLONEDDS_URI", None)
            else:
                os.environ["CYCLONEDDS_URI"] = prev_uri

        # 3. Degenerate all-zero 6D rotation MUST NOT produce NaN/Inf in ONNX Generator (Report 2.2)
        rt = _load_onnx_runtime(enable_avoidance=False)
        plan_zero = rt.generator.predict(
            obj_pos_b=np.array([0.85, 0.0, -0.60], dtype=np.float32),
            obj_ori_6d=np.zeros(6, dtype=np.float32),
            last_action=np.zeros(36, dtype=np.float32),
            target_obj_pos_b=np.array([1.75, 0.0, -0.60], dtype=np.float32),
            target_obj_ori_6d=np.zeros(6, dtype=np.float32),
            rng=np.random.default_rng(0),
        )
        self.assertTrue(np.all(np.isfinite(plan_zero)))

        # 4. Post-lift release at target MUST NOT trigger mid-approach re-anchoring! (Report 5.4)
        q0 = rt.default_q_sdk.astype(np.float64)
        T_eye = np.eye(4, dtype=np.float64)
        T_eye[2, 3] = 0.76
        fsm = OnboardSessionFSM(rt, SafetyGuard(), BoxPoseFusionFSM(), G1NumpyKinematics(), SessionConfig(box_settle_sec=0.06))
        fsm.state = "SEARCH_AND_STAND"
        rt.init_history_from_measurement(q0, np.zeros(29), np.zeros(3), np.array([0.0, 0.0, -1.0]))
        det_start = _make_det((0.90, 0.0, -0.62))
        for _ in range(5):
            fsm.step(lowstate=_make_lowstate(q0), T_W_torso=T_eye, lio_age_ms=10.0, vision_det=det_start, has_new_vision_frame=True)
        self.assertEqual(fsm.state, "CARRY_ACTIVE")
        orig_tgt_x = float(rt.target_pos_w[0])
        self.assertAlmostEqual(orig_tgt_x, 1.80, places=2)

        # Simulate: robot lifted box, carried it to goal (1.80m), released it (`contact=0`, `holding_now=False`),
        # and is currently standing up (`pelvis_z < 0.65m`, not yet latched). Target MUST stay at 1.80m!
        rt.has_lifted_box = True
        fsm.fusion.state = "RELEASE_HOLD"
        rt.current_cmd_36_pol[35] = 0.0
        det_at_goal = _make_det((1.80, 0.0, -0.62))
        fsm.step(lowstate=_make_lowstate(q0), T_W_torso=T_eye, lio_age_ms=10.0, vision_det=det_at_goal, has_new_vision_frame=True)
        self.assertAlmostEqual(float(rt.target_pos_w[0]), orig_tgt_x, places=2)
        self.assertNotIn("Re-anchored", fsm.last_alert)

        # 5. Calibration (sync & async worker result) preserves both `Calibrated` and `[READY]` alert & real `num_inliers > 0` (Report 5.3 / 6.3.3)
        with tempfile.TemporaryDirectory() as td:
            cp = Path(td) / "gemini335_calib.yaml"
            fsm2 = OnboardSessionFSM(rt, SafetyGuard(), BoxPoseFusionFSM(), G1NumpyKinematics(), SessionConfig(), calib_path=cp)
            fsm2.state = "GROUND_VERIFY"
            fsm2.step(
                lowstate=_make_lowstate(q0),
                T_W_torso=T_eye,
                lio_age_ms=10.0,
                vision_det=None,
                has_new_vision_frame=False,
                key_pressed="c",
                on_calibrate_ground=lambda: (True, 0.12, 0.003, (1.30, 5.52, 0.0), 4321),
            )
            self.assertIn("Calibrated", fsm2.last_alert)
            self.assertIn("[READY]", fsm2.last_alert)
            self.assertIn("num_inliers: 4321", cp.read_text(encoding="utf-8"))

            cp_async = Path(td) / "gemini335_calib_async.yaml"
            fsm3 = OnboardSessionFSM(rt, SafetyGuard(), BoxPoseFusionFSM(), G1NumpyKinematics(), SessionConfig(), calib_path=cp_async)
            fsm3.state = "GROUND_VERIFY"
            # Async `c` calibration completes on background vision worker -> 50 Hz loop receives `async_calib_result` with zero stall!
            fsm3.step(
                lowstate=_make_lowstate(q0),
                T_W_torso=T_eye,
                lio_age_ms=10.0,
                vision_det=None,
                has_new_vision_frame=False,
                async_calib_result=(True, 0.15, 0.004, (1.48, 5.45, 0.0), 5120),
            )
            self.assertEqual(fsm3.state, "SEARCH_AND_STAND")
            self.assertIn("Calibrated", fsm3.last_alert)
            self.assertIn("[READY]", fsm3.last_alert)
            self.assertIn("num_inliers: 5120", cp_async.read_text(encoding="utf-8"))

        # 6. Watchdog / process-stall (`SIGSTOP/SIGCONT`) damping latch + mid-CRC freshness gate (Report 6.3.3 / 7.3.3)
        br = UnitreeG1LowLevelBridge(transport="udp", lowcmd_watchdog_timeout_ms=120.0)
        br.set_command(q0, np.full(29, 99.0), np.full(29, 4.0))
        self.assertFalse(br.watchdog_latched)
        br.latch_damping_fault(q0)
        self.assertTrue(br.watchdog_latched)
        # Attempt to re-arm non-zero `kp` after stall recovery -> MUST stay locked at `kp=0, kd=8.0`!
        br.set_command(q0 + 0.3, np.full(29, 99.1), np.full(29, 4.0))
        self.assertTrue(np.allclose(br._cmd_kp, 0.0))
        self.assertTrue(np.allclose(br._cmd_kd, 8.0))
        br.clear_watchdog_latch()
        self.assertFalse(br.watchdog_latched)
        br.close()

        # 6b. Exact Round 3 `SIGSTOP` mid-CRC reproduction: pause >120 ms INSIDE `CRC.Crc(cmd)` AFTER `_tx_loop`
        #     copied `kp=99.1` -> pre-Write freshness check MUST abort stale `kp>0` and write `kp=0, kd=8.0` instead!
        class _FakeMotor:
            def __init__(self) -> None:
                self.mode = 0
                self.q = 0.0
                self.dq = 0.0
                self.tau = 0.0
                self.kp = 0.0
                self.kd = 0.0

        class _FakeLowCmd:
            def __init__(self) -> None:
                self.mode_pr = 0
                self.mode_machine = 0
                self.motor_cmd = [_FakeMotor() for _ in range(29)]
                self.crc = 0

        class _SlowCrcStall:
            def __init__(self) -> None:
                self.calls = 0

            def Crc(self, cmd: _FakeLowCmd) -> int:
                self.calls += 1
                if self.calls == 1:
                    # Simulate OS `SIGSTOP` pausing TX thread inside `CRC().Crc(cmd)` for 150 ms (> 120 ms watchdog!)
                    time.sleep(0.15)
                return 123456

        written_cmds: list = []

        class _FakePub:
            def Write(self, cmd: _FakeLowCmd) -> None:
                written_cmds.append(([m.kp for m in cmd.motor_cmd], [m.kd for m in cmd.motor_cmd]))

        br_dds = UnitreeG1LowLevelBridge(transport="dds", lowcmd_watchdog_timeout_ms=100.0)
        br_dds._lowcmd_pub = _FakePub()
        br_dds._lowcmd_default_fn = _FakeLowCmd
        br_dds._crc = _SlowCrcStall()
        br_dds._last_snapshot.q_sdk = q0.copy()
        br_dds.set_command(q0, np.full(29, 99.1), np.full(29, 4.0))
        # Direct call to `_publish_once` with copied `kp=99.1`: stall hits inside `Crc()`, so `Write()` MUST ONLY see `kp=0, kd=8.0`!
        br_dds._publish_once(q0, np.full(29, 99.1), np.full(29, 4.0), is_damping=False)
        self.assertEqual(len(written_cmds), 1)
        self.assertTrue(all(kp == 0.0 for kp in written_cmds[0][0]))
        self.assertTrue(all(abs(kd - 8.0) < 1e-6 for kd in written_cmds[0][1]))
        self.assertTrue(br_dds.watchdog_latched)
        self.assertGreaterEqual(br_dds.watchdog_trips, 1)

        # 6c. Round 4 S5-02 regression: `SIGSTOP` pausing TX thread INSIDE `cyclonedds/pub.py:183 -> cmd.serialize()`!
        # Even after `CRC()` and Gate 1 pass, Gate 2 inside `cmd.serialize()` MUST detect >100 ms stall and return
        # serialized pure damping (`kp=0, kd=8.0`) bytes to C `ddspy_write` (ZERO `kp>0` wire leak!).
        ser_stall_flag = {"hit": False}

        class _FakeSerLowCmd(_FakeLowCmd):
            def serialize(self, use_version_2: bool = True) -> bytes:
                if (not ser_stall_flag["hit"]) and any(m.kp > 0.0 for m in self.motor_cmd):
                    ser_stall_flag["hit"] = True
                    time.sleep(0.15)  # Simulate SIGSTOP inside `cyclonedds/pub.py:183 -> serialize()`
                return struct.pack("<29d29d", *(m.kp for m in self.motor_cmd), *(m.kd for m in self.motor_cmd))

        class _FastCrc:
            def Crc(self, cmd: _FakeLowCmd) -> int:
                return 654321

        wire_payloads: list = []

        class _FakeCdsPub:
            def Write(self, cmd: _FakeSerLowCmd) -> None:
                # Replicates exact `cyclonedds/pub.py:183`: calls `sample.serialize(use_version_2=True)` -> `ddspy_write`
                ser = cmd.serialize(use_version_2=True)
                wire_payloads.append(ser)

        br_ser = UnitreeG1LowLevelBridge(transport="dds", lowcmd_watchdog_timeout_ms=100.0)
        br_ser._lowcmd_pub = _FakeCdsPub()
        br_ser._lowcmd_default_fn = _FakeSerLowCmd
        br_ser._crc = _FastCrc()
        br_ser._last_snapshot.q_sdk = q0.copy()
        br_ser.set_command(q0, np.full(29, 99.1), np.full(29, 4.0))
        br_ser._publish_once(q0, np.full(29, 99.1), np.full(29, 4.0), is_damping=False)
        self.assertEqual(len(wire_payloads), 1)
        unpacked = struct.unpack("<29d29d", wire_payloads[0])
        self.assertTrue(all(kp == 0.0 for kp in unpacked[:29]))
        self.assertTrue(all(abs(kd - 8.0) < 1e-6 for kd in unpacked[29:]))
        self.assertTrue(br_ser.watchdog_latched)
        self.assertEqual(br_ser._dds_ser_sig, ((), {"use_version_2": True}))

        # Verify pre-serialization fast path on packet #2 also blocks late stall right inside `Write()`!
        wire_payloads2: list = []

        class _FakeCdsPubDelayOnSecond:
            def __init__(self) -> None:
                self.n = 0

            def Write(self, cmd: _FakeSerLowCmd) -> None:
                self.n += 1
                if self.n == 2:
                    # Simulate SIGSTOP right before `sample.serialize()` after Gate 1 already pre-serialized!
                    time.sleep(0.15)
                wire_payloads2.append(cmd.serialize(use_version_2=True))

        br_ser2 = UnitreeG1LowLevelBridge(transport="dds", lowcmd_watchdog_timeout_ms=100.0)
        br_ser2._lowcmd_pub = _FakeCdsPubDelayOnSecond()
        br_ser2._lowcmd_default_fn = _FakeSerLowCmd
        br_ser2._crc = _FastCrc()
        br_ser2._last_snapshot.q_sdk = q0.copy()
        br_ser2.set_command(q0, np.full(29, 99.1), np.full(29, 4.0))
        br_ser2._publish_once(q0, np.full(29, 99.1), np.full(29, 4.0), is_damping=False)
        self.assertEqual(br_ser2._dds_ser_sig, ((), {"use_version_2": True}))
        br_ser2.set_command(q0, np.full(29, 99.1), np.full(29, 4.0))
        br_ser2._publish_once(q0, np.full(29, 99.1), np.full(29, 4.0), is_damping=False)
        unpacked2 = struct.unpack("<29d29d", wire_payloads2[1])
        self.assertTrue(all(kp == 0.0 for kp in unpacked2[:29]))
        self.assertTrue(all(abs(kd - 8.0) < 1e-6 for kd in unpacked2[29:]))
        self.assertTrue(br_ser2.watchdog_latched)

        # 6d. Round 5 GC-spike regression: 1,000 consecutive DDS `_publish_once()` calls MUST produce ZERO reference
        # cycles (`gc.collect() == 0`) AND reuse cached serialized bytes on repeated 100 Hz ticks of the same 50 Hz cmd!
        import gc

        crc_counter = {"n": 0}

        class _CountingCrc:
            def Crc(self, cmd: _FakeLowCmd) -> int:
                crc_counter["n"] += 1
                return 777777

        ser_counter = {"n": 0}

        class _CountingSerLowCmd(_FakeLowCmd):
            def serialize(self, use_version_2: bool = True) -> bytes:
                ser_counter["n"] += 1
                return struct.pack("<29d29d", *(m.kp for m in self.motor_cmd), *(m.kd for m in self.motor_cmd))

        class _NoopCdsPub:
            def Write(self, cmd: _CountingSerLowCmd) -> None:
                _ = cmd.serialize(use_version_2=True)

        br_gc = UnitreeG1LowLevelBridge(transport="dds", lowcmd_watchdog_timeout_ms=500.0)
        br_gc._lowcmd_pub = _NoopCdsPub()
        br_gc._lowcmd_default_fn = _CountingSerLowCmd
        br_gc._crc = _CountingCrc()
        br_gc._last_snapshot.q_sdk = q0.copy()
        gc.collect()
        for step_k in range(500):
            br_gc.set_command(q0 + 0.001 * float(step_k % 5), np.full(29, 99.1), np.full(29, 4.0))
            ver_k = int(br_gc._cmd_version)
            # 2 TX ticks at 100 Hz per 1 control update at 50 Hz:
            br_gc._publish_once(q0, np.full(29, 99.1), np.full(29, 4.0), is_damping=False, cmd_version=ver_k)
            br_gc._publish_once(q0, np.full(29, 99.1), np.full(29, 4.0), is_damping=False, cmd_version=ver_k)
        # Every cycle MUST be broken immediately in `finally: delattr(cmd, 'serialize')` -> 0 cyclic garbage!
        self.assertEqual(gc.collect(), 0)
        # 500 50Hz updates x 2 100Hz ticks = 1000 packets, but CRC & serialize MUST run ONLY 500 times (-50% TX GIL!)
        self.assertEqual(crc_counter["n"], 500)
        self.assertEqual(ser_counter["n"], 500)
        self.assertFalse(hasattr(br_gc._dds_cmd_buf, "__dict__") and "serialize" in br_gc._dds_cmd_buf.__dict__)

        # 7. `FastLioUdpReceiver.drain()` MUST compose `R_pelvis @ R_pelvis_torso` so 30-deg waist bend is exact!
        from scripts.sim2real.deploy_g1_onboard import FastLioUdpReceiver
        from scripts.sim2real.kinematics_np import rpy_to_rotmat_np, rotmat_to_quat_np

        lio = FastLioUdpReceiver(inverted_roll_pi=False)
        R_torso_true = rpy_to_rotmat_np(0.0, math.radians(30.0), 0.0)
        lio._last_T_wlio_mid = np.eye(4, dtype=np.float64)
        lio._last_T_wlio_mid[:3, :3] = R_torso_true
        lio._last_T_wlio_mid[:3, 3] = np.array([1.2, 0.0, 0.56])
        lio._last_rx_t = time.perf_counter()
        lio.rx_count = 1
        lio._has_yaw_offset = True
        lio._yaw_w_minus_imu = 0.0
        T_fused, _ = lio.drain(
            imu_quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0]),  # Level pelvis IMU
            R_pelvis_torso=R_torso_true,                   # +30 deg waist_pitch FK
        )
        self.assertTrue(np.allclose(T_fused[:3, :3], R_torso_true, atol=1e-6))

        # 8. `rot90` pre-placement orientation staging gate MUST activate (`_stage_done=False`) on 90-deg cross-track target!
        rt.reset_state()
        rt.set_target_world([1.80, 0.0, 0.14], [1.0, 0.0, 0.0, 0.0])  # target_yaw = 0 deg
        rt.has_lifted_box = True
        rt.c4_box_quat_mul = np.array([math.cos(-math.pi / 4.0), 0.0, 0.0, math.sin(-math.pi / 4.0)])  # -90 deg C4
        T_rot = np.eye(4, dtype=np.float64)
        T_rot[:3, 3] = np.array([0.85, 0.0, 0.76])
        inp_rot = RuntimeStepInput(
            q_sdk=q0,
            qd_sdk=np.zeros(29),
            base_ang_vel_b=np.zeros(3),
            project_gravity_b=np.array([0.0, 0.0, -1.0]),
            T_W_torso=T_rot,
            obj_pos_b=np.array([0.36, 0.0, -0.05]),
            obj_quat_b=np.array([math.cos(math.pi / 4.0), 0.0, 0.0, math.sin(math.pi / 4.0)]),  # box_yaw = +90 deg
            gen_obj_pos_b=np.array([0.36, 0.0, -0.05]),
            gen_obj_quat_b=np.array([math.cos(math.pi / 4.0), 0.0, 0.0, math.sin(math.pi / 4.0)]),
            est_obj_z_m=0.70,
            est_obj_speed_mps=0.0,
            pelvis_z_m=0.75,
            max_ankle_z_m=0.04,
            fusion_state="BLIND_FK_LOCK",
        )
        gen_q_rot = np.array([1.0, 0.0, 0.0, 0.0])
        gen_kw, _ = rt._build_generator_inputs(inp_rot, inp_rot.gen_obj_pos_b, gen_q_rot)
        self.assertFalse(rt._stage_done)
        # Staged target carrot MUST pull laterally (`|y| > 0.20 m`) onto the 90-deg approach runway instead of walking straight!
        self.assertGreater(abs(float(gen_kw["target_obj_pos_b"][1])), 0.20)

        # 9. Empty-hand close-range depth clip spike (`VISION_TRACK`, `contact=0`, `est_obj_z_m=0.24`) MUST NOT falsely latch lift!
        rt.reset_state()
        rt.set_target_world([2.0, 0.0, 0.14], [1.0, 0.0, 0.0, 0.0])
        rt.init_history_from_measurement(q0, np.zeros(29), np.zeros(3), np.array([0.0, 0.0, -1.0]))
        inp_spike = RuntimeStepInput(
            q_sdk=q0,
            qd_sdk=np.zeros(29),
            base_ang_vel_b=np.zeros(3),
            project_gravity_b=np.array([0.0, 0.0, -1.0]),
            T_W_torso=np.eye(4, dtype=np.float64),
            obj_pos_b=np.array([0.48, 0.0, -0.52]),
            obj_quat_b=np.array([1.0, 0.0, 0.0, 0.0]),
            gen_obj_pos_b=np.array([0.48, 0.0, -0.52]),
            gen_obj_quat_b=np.array([1.0, 0.0, 0.0, 0.0]),
            est_obj_z_m=0.24,
            est_obj_speed_mps=0.0,
            pelvis_z_m=0.75,
            max_ankle_z_m=0.04,
            fusion_state="VISION_TRACK",
        )
        rt.step(inp_spike, active_carry=False)
        self.assertFalse(rt.has_lifted_box)
        inp_lift = RuntimeStepInput(
            q_sdk=q0,
            qd_sdk=np.zeros(29),
            base_ang_vel_b=np.zeros(3),
            project_gravity_b=np.array([0.0, 0.0, -1.0]),
            T_W_torso=np.eye(4, dtype=np.float64),
            obj_pos_b=np.array([0.36, 0.0, -0.20]),
            obj_quat_b=np.array([1.0, 0.0, 0.0, 0.0]),
            gen_obj_pos_b=np.array([0.36, 0.0, -0.20]),
            gen_obj_quat_b=np.array([1.0, 0.0, 0.0, 0.0]),
            est_obj_z_m=0.25,
            est_obj_speed_mps=0.0,
            pelvis_z_m=0.65,
            max_ankle_z_m=0.04,
            fusion_state="BLIND_FK_LOCK",
        )
        rt.step(inp_lift, active_carry=False)
        self.assertTrue(rt.has_lifted_box)

        # 10. Round 4 S2-01 regression: large uncalibrated bracket tilt (+1.5 deg roll, +7.5 deg pitch+sway)
        # pushes floor points below `z_floor - 0.12 m`; first-shot `calibrate_ground` MUST recover cleanly!
        kin_cal = G1NumpyKinematics().compute_state(q0, pelvis_quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0]))
        spec_cal = GEMINI335_D2C_848X480
        T_big_tilt = compose_calibrated_gemini_extrinsic((1.50, 7.50, 0.0))
        uu_c, vv_c = np.meshgrid(np.arange(spec_cal.width, dtype=np.float64), np.arange(spec_cal.height, dtype=np.float64))
        rays_c = np.stack([(uu_c - spec_cal.cx) / spec_cal.fx, (vv_c - spec_cal.cy) / spec_cal.fy, np.ones_like(uu_c)], axis=-1)
        R_big = kin_cal.R_g_torso @ T_big_tilt[:3, :3]
        cam_big = kin_cal.R_g_torso @ T_big_tilt[:3, 3]
        rz_big = rays_c[..., 0] * R_big[2, 0] + rays_c[..., 1] * R_big[2, 1] + rays_c[..., 2] * R_big[2, 2]
        z_big = (float(kin_cal.z_floor_in_g_torso) - float(cam_big[2])) / np.where(rz_big < -1e-4, rz_big, -1.0)
        dm_big = np.where((rz_big < -1e-4) & (z_big >= 0.45) & (z_big <= 3.00), z_big, 0.0).astype(np.float32)
        frm_big = Gemini335D2CFrame(
            timestamp_s=1.0,
            frame_index=1,
            depth_y16_mm=meters_to_depth_y16_mm(dm_big),
            depth_m=dm_big,
            color_bgr=None,
            intrinsics=spec_cal,
            color_rgb=None,
        )
        ad_big = GeminiLiveVisionAdapter(calib_rpy_deg=(0.0, 0.0, 0.0))
        ok_big, tilt_big, herr_big, rpy_big = ad_big.calibrate_ground(kin_cal, frame=frm_big)
        self.assertTrue(ok_big)
        self.assertLess(tilt_big, 0.25)
        self.assertLess(abs(herr_big), 0.005)
        self.assertAlmostEqual(rpy_big[0], 1.50, delta=0.25)
        self.assertAlmostEqual(rpy_big[1], 7.50, delta=0.25)
        self.assertEqual(ad_big.last_calib_frames_used, 1)
        self.assertFalse(ad_big.last_calib_fallback)

        # 11. Round 6 S4 post-lift mid-squat roll-over regression: carry avoidance MUST NOT yank `t_pos_b` sideways
        # while the robot is still deeply crouched (`pelvis_z=0.46, est_obj_z=0.22`), and MUST engage once upright!
        rt_s4 = PolicyRuntime(
            rt.tracker,
            rt.generator,
            OnboardRuntimeConfig(enable_avoidance=True, canonicalize_box_c4=True, rest_obj_z_m=0.14),
        )
        rt_s4.set_target_world([2.30, -0.15, 0.14], [1.0, 0.0, 0.0, 0.0])
        rt_s4.init_history_from_measurement(q0, np.zeros(29), np.zeros(3), np.array([0.0, 0.0, -1.0]))
        T_north = np.eye(4, dtype=np.float64)
        T_north[:3, :3] = rpy_to_rotmat_np(0.0, 0.0, -0.5 * math.pi)  # Facing -Y from North grasp face
        T_north[:3, 3] = np.array([1.30, 0.98, 0.46])
        obs_s4 = [(2.02, -0.78, 0.07), (1.85, 0.40, 0.22), (0.71, 0.23, 0.07), (1.28, -0.95, 0.23)]
        inp_squat = RuntimeStepInput(
            q_sdk=q0,
            qd_sdk=np.zeros(29),
            base_ang_vel_b=np.zeros(3),
            project_gravity_b=np.array([0.0, 0.0, -1.0]),
            T_W_torso=T_north,
            obj_pos_b=np.array([0.38, 0.0, -0.24]),
            obj_quat_b=np.array([1.0, 0.0, 0.0, 0.0]),
            gen_obj_pos_b=np.array([0.38, 0.0, -0.24]),
            gen_obj_quat_b=np.array([1.0, 0.0, 0.0, 0.0]),
            est_obj_z_m=0.23,
            est_obj_speed_mps=0.05,
            pelvis_z_m=0.46,
            max_ankle_z_m=0.04,
            fusion_state="BLIND_FK_LOCK",
            obstacles_w=obs_s4,
        )
        rt_s4.step(inp_squat, active_carry=False)
        self.assertTrue(rt_s4.has_lifted_box)
        self.assertFalse(rt_s4._lift_stand_complete)
        _, det_squat = rt_s4._build_generator_inputs(inp_squat, inp_squat.gen_obj_pos_b, inp_squat.gen_obj_quat_b)
        self.assertFalse(det_squat)
        self.assertNotEqual(rt_s4._nav_phase, "carry")

        # Round 7 S4-02 regression: mid-rise (`pelvis_z=0.62, est_obj_z=0.45`, still leaning forward ~20 deg)
        # MUST keep `_lift_stand_complete=False` until truly upright (`>= 0.68 m / >= 0.56 m`)!
        T_north_mid = T_north.copy()
        T_north_mid[2, 3] = 0.62
        inp_midrise = RuntimeStepInput(
            q_sdk=q0,
            qd_sdk=np.zeros(29),
            base_ang_vel_b=np.zeros(3),
            project_gravity_b=np.array([0.0, 0.0, -1.0]),
            T_W_torso=T_north_mid,
            obj_pos_b=np.array([0.36, 0.0, -0.17]),
            obj_quat_b=np.array([1.0, 0.0, 0.0, 0.0]),
            gen_obj_pos_b=np.array([0.36, 0.0, -0.17]),
            gen_obj_quat_b=np.array([1.0, 0.0, 0.0, 0.0]),
            est_obj_z_m=0.45,
            est_obj_speed_mps=0.05,
            pelvis_z_m=0.62,
            max_ankle_z_m=0.04,
            fusion_state="BLIND_FK_LOCK",
            obstacles_w=obs_s4,
        )
        rt_s4.step(inp_midrise, active_carry=False)
        self.assertFalse(rt_s4._lift_stand_complete)
        _, det_mid = rt_s4._build_generator_inputs(inp_midrise, inp_midrise.gen_obj_pos_b, inp_midrise.gen_obj_quat_b)
        self.assertFalse(det_mid)

        T_north_up = T_north.copy()
        T_north_up[2, 3] = 0.72
        inp_upright = RuntimeStepInput(
            q_sdk=q0,
            qd_sdk=np.zeros(29),
            base_ang_vel_b=np.zeros(3),
            project_gravity_b=np.array([0.0, 0.0, -1.0]),
            T_W_torso=T_north_up,
            obj_pos_b=np.array([0.36, 0.0, -0.10]),
            obj_quat_b=np.array([1.0, 0.0, 0.0, 0.0]),
            gen_obj_pos_b=np.array([0.36, 0.0, -0.10]),
            gen_obj_quat_b=np.array([1.0, 0.0, 0.0, 0.0]),
            est_obj_z_m=0.60,
            est_obj_speed_mps=0.05,
            pelvis_z_m=0.70,
            max_ankle_z_m=0.04,
            fusion_state="BLIND_FK_LOCK",
            obstacles_w=obs_s4,
        )
        rt_s4.step(inp_upright, active_carry=False)
        self.assertTrue(rt_s4._lift_stand_complete)
        _, det_up = rt_s4._build_generator_inputs(inp_upright, inp_upright.gen_obj_pos_b, inp_upright.gen_obj_quat_b)
        self.assertTrue(det_up)
        self.assertEqual(rt_s4._nav_phase, "carry")
        rt_s4.close()

        # 12. Round 6 S2 3-frame median calibration reports `frames=3, fallback=False` on distinct frames!
        class _Fake3FrameReader:
            def __init__(self) -> None:
                self.k = 0

            def get_latest_frame(self):
                self.k += 1
                return Gemini335D2CFrame(
                    timestamp_s=1.0 + 0.05 * self.k,
                    frame_index=self.k,
                    depth_y16_mm=frm_big.depth_y16_mm,
                    depth_m=frm_big.depth_m,
                    color_bgr=None,
                    intrinsics=spec_cal,
                    color_rgb=None,
                )

        ad_med = GeminiLiveVisionAdapter(calib_rpy_deg=(0.0, 0.0, 0.0), reader=_Fake3FrameReader())
        ok_m, tilt_m, herr_m, rpy_m = ad_med.calibrate_ground(kin_cal)
        self.assertTrue(ok_m)
        self.assertEqual(ad_med.last_calib_frames_used, 3)
        self.assertFalse(ad_med.last_calib_fallback)
        self.assertAlmostEqual(rpy_m[0], 1.50, delta=0.25)
        self.assertAlmostEqual(rpy_m[1], 7.50, delta=0.25)

        # 13. Zero-wait TX event wake: `set_command()` MUST wake `_tx_loop` immediately (< 15 ms even with 10 Hz keepalive)!
        wake_times: list = []

        class _WakeRecordBridge(UnitreeG1LowLevelBridge):
            def _publish_once(self, q_sdk, kp_sdk, kd_sdk, *, is_damping=False, cmd_version=-1) -> None:
                if cmd_version == 2:
                    wake_times.append(time.perf_counter())

        br_wk = _WakeRecordBridge(transport="udp", lowcmd_tx_hz=10.0, lowcmd_watchdog_timeout_ms=500.0)
        br_wk.set_command(q0, np.full(29, 40.0), np.full(29, 2.5))  # ver=1
        br_wk.start_tx()
        try:
            time.sleep(0.015)  # TX thread is now parked inside 100 ms wait
            t_set = time.perf_counter()
            br_wk.set_command(q0 + 0.01, np.full(29, 40.0), np.full(29, 2.5))  # ver=2 -> MUST wake immediately!
            deadline_wk = t_set + 0.05
            while (not wake_times) and time.perf_counter() < deadline_wk:
                time.sleep(0.001)
            self.assertTrue(len(wake_times) >= 1)
            self.assertLess((wake_times[0] - t_set) * 1000.0, 20.0)
        finally:
            br_wk.stop_tx()

        # 14. Round 9 anti-box-kick: 50 Hz PoseHistoryBuffer + full 6-DoF SE(3) vision latency compensation
        #     + world-frame EMA MUST eliminate the 8-15 cm forward walking lag when async vision lags 200 ms!
        from scripts.sim2real.deploy_g1_onboard import PoseHistoryBuffer
        from scripts.sim2real.depth_box_perception import BoxDetectionResult
        from scripts.sim2real.kinematics_np import OnboardKinematicsState

        ph = PoseHistoryBuffer(max_len=50, max_age_s=0.65)
        t_base = 1700000000.0
        for k_step in range(11):  # 0..200 ms walking forward x = 0.30 -> 0.42 m (+12 cm @ 0.60 m/s)
            T_k = np.eye(4, dtype=np.float64)
            T_k[:3, 3] = [0.30 + 0.012 * k_step, 0.0, 0.75]
            ph.push(t_base + 0.02 * k_step, T_k)
        T_now_w = np.eye(4, dtype=np.float64)
        T_now_w[:3, 3] = [0.42, 0.0, 0.75]
        # Query exact capture timestamp 200 ms earlier (t_base + 0.00 -> x=0.30 m)
        T_cap_lk = ph.lookup(t_base + 0.01, t_base + 0.20, fallback=T_now_w)
        self.assertIsNotNone(T_cap_lk)
        self.assertAlmostEqual(float(T_cap_lk[0, 3]), 0.306, delta=1e-4)

        T_cap_0 = ph.lookup(t_base, t_base + 0.20, fallback=T_now_w)
        kin_walk = kin_cal
        fus_lag = BoxPoseFusionFSM(box_rest_z_m=0.14)
        T_init_w = np.eye(4, dtype=np.float64)
        T_init_w[:3, 3] = [0.30, 0.0, 0.75]
        fus_lag.reset(
            init_pos_b=np.array([0.60, 0.0, -0.61]),
            init_quat_b=np.array([1.0, 0.0, 0.0, 0.0]),
            T_W_torso=T_init_w,
        )
        # Delayed vision frame captured at x=0.30 m (`obj_pos_b=[0.60,0,-0.61]`, true world box at x=0.90 m)
        # arrives when robot is already at x=0.42 m -> true current distance MUST be 0.48 m (NOT 0.60 m)!
        det_old = BoxDetectionResult(
            valid=True,
            obj_pos_b=np.array([0.60, 0.0, -0.61], dtype=np.float64),
            obj_quat_b=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
            obj_ori_6d=np.array([1.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float64),
            confidence=0.95,
            num_cluster_points=400,
            mode="top_rect",
            R_g_torso_at_capture=np.eye(3, dtype=np.float64),
        )
        out_lag = fus_lag.update(
            vision_det=det_old,
            has_new_vision_frame=True,
            kin=kin_walk,
            contact_intent=0.0,
            T_W_torso=T_now_w,
            T_W_torso_vision=T_cap_0,
        )
        self.assertAlmostEqual(float(out_lag.tracker_obj_pos_b[0]), 0.48, delta=0.002)
        self.assertAlmostEqual(float(out_lag.gen_obj_pos_b[0]), 0.48, delta=0.002)

        # 15. Round 9 Section 17.3 S4-01 phantom-lift guard: empty palms collapsing `< 0.235 m` while raised
        #     MUST exit `BLIND_FK_LOCK` -> `RELEASE_HOLD` within 10 steps (0.20 s) so vision re-acquires floor box!
        from dataclasses import replace as _dc_replace

        fus_ph = BoxPoseFusionFSM(box_rest_z_m=0.14)
        fus_ph.reset(init_pos_b=np.array([0.30, 0.0, -0.10]), T_W_torso=T_init_w)
        kin_clamp = _dc_replace(
            kin_cal,
            R_g_torso=np.eye(3),
            z_floor_in_g_torso=-0.75,
            pelvis_height_above_floor_m=0.71,
            max_ankle_height_m=0.04,
            palm_box_pos_b=np.array([0.30, 0.0, -0.10]),
            palm_box_quat_b=np.array([1.0, 0.0, 0.0, 0.0]),
            palm_span_m=0.304,
        )
        fus_ph.update(vision_det=None, has_new_vision_frame=False, kin=kin_clamp, contact_intent=0.95, T_W_torso=T_init_w)
        self.assertEqual(fus_ph.state, "BLIND_FK_LOCK")
        kin_empty_collapse = _dc_replace(
            kin_clamp,
            palm_box_pos_b=np.array([0.28, 0.0, 0.02]),  # palm_z = 0.77 m above floor (like S4-01!)
            palm_span_m=0.18,  # collapsed empty palms (< 0.235 m)
        )
        out_ph = None
        for _ in range(13):  # 10 steps to exit BLIND_FK_LOCK + 3 transition-blend steps (also proves zero ping-pong!)
            out_ph = fus_ph.update(
                vision_det=None,
                has_new_vision_frame=False,
                kin=kin_empty_collapse,
                contact_intent=0.99,
                T_W_torso=T_init_w,
            )
        self.assertEqual(fus_ph.state, "RELEASE_HOLD")
        self.assertIsNotNone(out_ph)
        self.assertLess(float(out_ph.est_obj_z_above_floor_m), 0.18)

        # 16. Round 10 PRE_HANGING takeover gate: reject early Enter (<125 steps) AND tilted Enter (|roll|>=15 deg),
        #     accept upright Enter after 125 steps and lock LIO geofence origin!
        from scripts.sim2real.deploy_g1_onboard import _extract_motor_temp_c

        rt_r10 = _load_onnx_runtime(enable_avoidance=False)
        fsm_r10 = OnboardSessionFSM(
            rt_r10,
            SafetyGuard(),
            BoxPoseFusionFSM(),
            G1NumpyKinematics(),
            SessionConfig(
                box_settle_sec=0.06,
                manual_start_carry=True,
                require_ramp_complete_for_takeover=True,
                takeover_max_tilt_deg=15.0,
                geofence_radius_m=3.50,
                max_move_dist_m=2.50,
            ),
        )
        T_org = np.eye(4, dtype=np.float64)
        T_org[:3, 3] = [0.20, -0.10, 0.76]
        for _ in range(50):
            fsm_r10.step(lowstate=_make_lowstate(q0), T_W_torso=T_org, lio_age_ms=10.0, vision_det=None, has_new_vision_frame=False)
        # Early Enter at step 50 MUST be blocked
        fsm_r10.step(
            lowstate=_make_lowstate(q0),
            T_W_torso=T_org,
            lio_age_ms=10.0,
            vision_det=None,
            has_new_vision_frame=False,
            key_pressed="enter",
        )
        self.assertEqual(fsm_r10.state, "PRE_HANGING")
        self.assertIn("ramp incomplete", fsm_r10.last_alert)
        # Finish 125-step ramp
        for _ in range(76):
            fsm_r10.step(lowstate=_make_lowstate(q0), T_W_torso=T_org, lio_age_ms=10.0, vision_det=None, has_new_vision_frame=False)
        self.assertGreaterEqual(fsm_r10._hang_step, 125)
        # Tilted Enter (roll = 20 deg >= 15 deg) MUST be blocked
        roll20 = math.radians(20.0)
        q_tilt20 = np.array([math.cos(0.5 * roll20), math.sin(0.5 * roll20), 0.0, 0.0], dtype=np.float64)
        fsm_r10.step(
            lowstate=_make_lowstate(q0, imu_quat=q_tilt20),
            T_W_torso=T_org,
            lio_age_ms=10.0,
            vision_det=None,
            has_new_vision_frame=False,
            key_pressed="enter",
        )
        self.assertEqual(fsm_r10.state, "PRE_HANGING")
        self.assertIn("tilt too large", fsm_r10.last_alert)
        # Upright Enter after 125 steps -> GROUND_VERIFY + geofence origin locked!
        fsm_r10.step(
            lowstate=_make_lowstate(q0),
            T_W_torso=T_org,
            lio_age_ms=10.0,
            vision_det=None,
            has_new_vision_frame=False,
            key_pressed="enter",
        )
        self.assertEqual(fsm_r10.state, "GROUND_VERIFY")
        self.assertIsNotNone(fsm_r10._geofence_origin_xy_w)
        self.assertTrue(np.allclose(fsm_r10._geofence_origin_xy_w, T_org[:2, 3], atol=1e-6))

        # 17. Round 10 `--manual_start` two-stage keyboard flow: stand-locked until 'g', auto-locks SAFE_STAND on latch!
        fsm_r10.step(
            lowstate=_make_lowstate(q0),
            T_W_torso=T_org,
            lio_age_ms=10.0,
            vision_det=None,
            has_new_vision_frame=False,
            ground_check_result=(True, 0.2, 0.002),
        )
        self.assertEqual(fsm_r10.state, "SEARCH_AND_STAND")
        # Pressing 'g' BEFORE box settled & ARMED MUST be ignored!
        fsm_r10.step(
            lowstate=_make_lowstate(q0),
            T_W_torso=T_org,
            lio_age_ms=10.0,
            vision_det=None,
            has_new_vision_frame=False,
            key_pressed="g",
        )
        self.assertEqual(fsm_r10.state, "SEARCH_AND_STAND")
        self.assertIn("BLOCKED", fsm_r10.last_alert)

        # Max move distance guard (> 2.50 m) MUST refuse arming!
        det_r10 = _make_det((0.90, 0.0, -0.62))
        fsm_r10.cfg.move_xy = (3.20, 0.0)
        for k_s in range(6):
            fsm_r10.step(
                lowstate=_make_lowstate(q0, t_s=2.0 + 0.02 * k_s),
                T_W_torso=T_org,
                lio_age_ms=10.0,
                vision_det=det_r10,
                has_new_vision_frame=True,
            )
        self.assertEqual(fsm_r10.state, "SEARCH_AND_STAND")
        self.assertFalse(fsm_r10._carry_armed)
        self.assertIn("max_move_dist_m", fsm_r10.last_alert)

        # Valid move_xy=(0.90, 0.0) settles -> enters [ARMED] and STAYS stand-locked across 30 steps until 'g'!
        fsm_r10.cfg.move_xy = (0.90, 0.0)
        for k_s in range(30):
            fsm_r10.step(
                lowstate=_make_lowstate(q0, t_s=3.0 + 0.02 * k_s),
                T_W_torso=T_org,
                lio_age_ms=10.0,
                vision_det=det_r10,
                has_new_vision_frame=True,
            )
        self.assertEqual(fsm_r10.state, "SEARCH_AND_STAND")
        self.assertTrue(fsm_r10._carry_armed)
        self.assertIn("[ARMED]", fsm_r10.last_alert)

        # Round 11 R11-1 regression: single/double stereo depth outlier (+8cm / +15cm) and up to 4 transient
        # missing frames while [ARMED] MUST NOT silently disarm 'g'! Only >=3 real shift frames or >=6 misses disarm.
        det_jitter_8cm = _make_det((0.98, 0.0, -0.62))
        det_jitter_15cm = _make_det((1.05, 0.0, -0.62))
        for k_j, d_j in enumerate((det_jitter_8cm, det_jitter_15cm, det_jitter_15cm)):
            fsm_r10.step(
                lowstate=_make_lowstate(q0, t_s=3.70 + 0.02 * k_j),
                T_W_torso=T_org,
                lio_age_ms=10.0,
                vision_det=d_j,
                has_new_vision_frame=True,
            )
            self.assertTrue(fsm_r10._carry_armed)
        for k_m in range(4):
            fsm_r10.step(
                lowstate=_make_lowstate(q0, t_s=3.80 + 0.02 * k_m),
                T_W_torso=T_org,
                lio_age_ms=10.0,
                vision_det=None,
                has_new_vision_frame=True,
            )
            self.assertTrue(fsm_r10._carry_armed)
        # 1 good frame resets miss/shift streaks; then 3 consecutive +15cm real relocation frames MUST disarm explicitly!
        fsm_r10.step(
            lowstate=_make_lowstate(q0, t_s=3.90),
            T_W_torso=T_org,
            lio_age_ms=10.0,
            vision_det=det_r10,
            has_new_vision_frame=True,
        )
        self.assertTrue(fsm_r10._carry_armed)
        for k_sh in range(3):
            fsm_r10.step(
                lowstate=_make_lowstate(q0, t_s=3.92 + 0.02 * k_sh),
                T_W_torso=T_org,
                lio_age_ms=10.0,
                vision_det=det_jitter_15cm,
                has_new_vision_frame=True,
            )
        self.assertFalse(fsm_r10._carry_armed)
        self.assertIn("[DISARMED]", fsm_r10.last_alert)
        # Re-settle at det_r10 so [ARMED] is back for the 'g' test below!
        for k_s2 in range(10):
            fsm_r10.step(
                lowstate=_make_lowstate(q0, t_s=4.00 + 0.02 * k_s2),
                T_W_torso=T_org,
                lio_age_ms=10.0,
                vision_det=det_r10,
                has_new_vision_frame=True,
            )
        self.assertTrue(fsm_r10._carry_armed)

        # Press 'g' -> immediately transitions to CARRY_ACTIVE!
        fsm_r10.step(
            lowstate=_make_lowstate(q0, t_s=4.0),
            T_W_torso=T_org,
            lio_age_ms=10.0,
            vision_det=det_r10,
            has_new_vision_frame=False,
            key_pressed="g",
        )
        self.assertEqual(fsm_r10.state, "CARRY_ACTIVE")
        self.assertFalse(fsm_r10._carry_armed)
        self.assertIn("operator 'g'", fsm_r10.last_alert)

        # LIO geofence (> 3.50 m from origin) MUST soft-stop to SAFE_STAND (never auto-damps)!
        T_far = T_org.copy()
        T_far[0, 3] = T_org[0, 3] + 3.80
        res_geo = fsm_r10.step(
            lowstate=_make_lowstate(q0, t_s=4.02),
            T_W_torso=T_far,
            lio_age_ms=10.0,
            vision_det=None,
            has_new_vision_frame=False,
        )
        self.assertFalse(res_geo.hard_fault)
        self.assertEqual(fsm_r10.state, "SAFE_STAND")
        self.assertIn("geofence", fsm_r10.last_alert)

        # Press 'p' from SAFE_STAND -> returns cleanly to SEARCH_AND_STAND (disarmed)
        fsm_r10.step(
            lowstate=_make_lowstate(q0, t_s=4.04),
            T_W_torso=T_org,
            lio_age_ms=10.0,
            vision_det=None,
            has_new_vision_frame=False,
            key_pressed="p",
        )
        self.assertEqual(fsm_r10.state, "SEARCH_AND_STAND")
        self.assertFalse(fsm_r10._carry_armed)

        # 18. Round 10 motor temperature tiered protection (75C warn, 85C soft SAFE_STAND, 95C hard DAMPING_FAULT)
        self.assertAlmostEqual(_extract_motor_temp_c([62, 78]), 78.0, places=5)
        self.assertAlmostEqual(_extract_motor_temp_c(54.5), 54.5, places=5)
        fsm_r10.state = "CARRY_ACTIVE"
        # 78C warn -> stays CARRY_ACTIVE with [WARN] alert
        res_t78 = fsm_r10.step(
            lowstate=_make_lowstate(q0, t_s=4.06, motor_temp_max_c=78.0, motor_temp_hot_idx=3),
            T_W_torso=T_org,
            lio_age_ms=10.0,
            vision_det=None,
            has_new_vision_frame=False,
        )
        self.assertFalse(res_t78.hard_fault)
        self.assertEqual(fsm_r10.state, "CARRY_ACTIVE")
        self.assertIn("temperature high", fsm_r10.last_alert)
        # 87C soft -> enters SAFE_STAND closed-loop stand (NOT damping!)
        res_t87 = fsm_r10.step(
            lowstate=_make_lowstate(q0, t_s=4.08, motor_temp_max_c=87.0, motor_temp_hot_idx=3),
            T_W_torso=T_org,
            lio_age_ms=10.0,
            vision_det=None,
            has_new_vision_frame=False,
        )
        self.assertFalse(res_t87.hard_fault)
        self.assertEqual(fsm_r10.state, "SAFE_STAND")
        self.assertIn("motor overtemp", fsm_r10.last_alert)
        # 96C hard -> immediate DAMPING_FAULT (kp=0, kd=8.0) + logged in run.npz!
        res_t96 = fsm_r10.step(
            lowstate=_make_lowstate(q0, t_s=4.10, motor_temp_max_c=96.0, motor_temp_hot_idx=3),
            T_W_torso=T_org,
            lio_age_ms=10.0,
            vision_det=None,
            has_new_vision_frame=False,
        )
        self.assertTrue(res_t96.hard_fault)
        self.assertEqual(fsm_r10.state, "DAMPING_FAULT")
        self.assertIn("motor_overtemp_hard", fsm_r10.fault_reason)
        self.assertTrue(np.allclose(res_t96.kp_sdk, 0.0) and np.allclose(res_t96.kd_sdk, 8.0))
        with tempfile.TemporaryDirectory() as td_r10:
            npz_r10 = fsm_r10.save_run_npz(Path(td_r10) / "run.npz")
            with np.load(str(npz_r10)) as d_r10:
                self.assertIn("motor_temp_max_c", d_r10)
                self.assertAlmostEqual(float(np.max(d_r10["motor_temp_max_c"])), 96.0, delta=0.1)
        rt_r10.close()

        # 19. Round 10 sustained joint stall guard (10 transient steps OK; 25 consecutive steps -> DAMPING_FAULT)
        sg_st = SafetyGuard(
            SafetyGuardConfig(
                stall_track_err_rad=1.85,
                stall_vel_thresh_rad_s=0.25,
                stall_max_steps=25,
                max_q_target_step_rad=5.0,
                virtual_pd_headroom_rad=2.5,
            )
        )
        q_st_cmd = np.zeros(29, dtype=np.float64)
        q_st_cmd[3] = 2.00  # 2.00 rad ahead of q_meas=0.0 on active knee joint
        kp_st = np.full(29, 100.0, dtype=np.float64)
        kd_st = np.full(29, 4.0, dtype=np.float64)
        for _ in range(10):
            r_tr = sg_st.filter_command(
                q_cmd_sdk=q_st_cmd,
                kp_sdk=kp_st,
                kd_sdk=kd_st,
                imu_quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0]),
                q_meas_sdk=np.zeros(29),
                qd_meas_sdk=np.full(29, 0.05),
                lowstate_age_ms=2.0,
            )
            self.assertFalse(r_tr.hard_fault)
        # 1 step with normal motion resets stall counter!
        r_mv = sg_st.filter_command(
            q_cmd_sdk=q_st_cmd,
            kp_sdk=kp_st,
            kd_sdk=kd_st,
            imu_quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0]),
            q_meas_sdk=np.zeros(29),
            qd_meas_sdk=np.full(29, 0.60),
            lowstate_age_ms=2.0,
        )
        self.assertFalse(r_mv.hard_fault)
        self.assertEqual(sg_st._stall_steps, 0)
        # 25 consecutive stalled steps MUST trip DAMPING_FAULT (`joint_stall`)!
        r_last = None
        for k_st in range(25):
            r_last = sg_st.filter_command(
                q_cmd_sdk=q_st_cmd,
                kp_sdk=kp_st,
                kd_sdk=kd_st,
                imu_quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0]),
                q_meas_sdk=np.zeros(29),
                qd_meas_sdk=np.full(29, 0.05),
                lowstate_age_ms=2.0,
            )
            if k_st < 24:
                self.assertFalse(r_last.hard_fault)
        self.assertIsNotNone(r_last)
        self.assertTrue(r_last.hard_fault)
        self.assertIn("joint_stall(sdk=3", r_last.fault_reason)

        # 20. Round 10 UnitreeG1LowLevelBridge.ensure_debug_mode (MotionSwitcherClient mock + Sim2Sim lo skip)
        class _FakeMotionSwitcher:
            def __init__(self, release_works: bool = True) -> None:
                self.mode = "ai"
                self.release_calls = 0
                self.release_works = release_works

            def CheckMode(self):
                return 0, {"name": self.mode}

            def ReleaseMode(self):
                self.release_calls += 1
                if self.release_works:
                    self.mode = ""
                return 0

        br_dbg = UnitreeG1LowLevelBridge(transport="dds", dds_interface="eth0")
        mc_ok = _FakeMotionSwitcher(release_works=True)
        ok_m1, msg_m1 = br_dbg.ensure_debug_mode(auto_release=True, timeout_s=1.0, client=mc_ok)
        self.assertTrue(ok_m1)
        self.assertIn("released_from_ai_to_debug_mode", msg_m1)
        self.assertEqual(mc_ok.release_calls, 1)

        mc_stuck = _FakeMotionSwitcher(release_works=False)
        ok_m2, msg_m2 = br_dbg.ensure_debug_mode(auto_release=True, timeout_s=0.35, client=mc_stuck)
        self.assertFalse(ok_m2)
        self.assertIn("release_mode_timeout", msg_m2)

        br_lo = UnitreeG1LowLevelBridge(transport="dds", dds_interface="lo")
        ok_lo, msg_lo = br_lo.ensure_debug_mode(auto_release=True)
        self.assertTrue(ok_lo)
        self.assertEqual(msg_lo, "sim2sim_loopback_skip")

        # 21. Section 22 P0-1 regression: empty-hand standing (`active_carry=False`) MUST feed neutral far-field anchor
        #     (never `[0,0,0]` pelvis phantom box), AND `PRE_HANGING` MUST ramp anti-sag landing stiffness + pitch trim!
        rt_p01 = _load_onnx_runtime(enable_avoidance=False)
        T_st = np.eye(4, dtype=np.float64)
        T_st[2, 3] = 0.76
        rt_p01.init_history_from_measurement(q0, np.zeros(29), np.zeros(3), np.array([0.0, 0.0, -1.0]))
        inp_zero = RuntimeStepInput(
            q_sdk=q0,
            qd_sdk=np.zeros(29),
            base_ang_vel_b=np.zeros(3),
            project_gravity_b=np.array([0.0, 0.0, -1.0]),
            T_W_torso=T_st,
            obj_pos_b=np.zeros(3),
            obj_quat_b=np.array([1.0, 0.0, 0.0, 0.0]),
            gen_obj_pos_b=np.zeros(3),
            gen_obj_quat_b=np.array([1.0, 0.0, 0.0, 0.0]),
            est_obj_z_m=0.14,
            est_obj_speed_mps=0.0,
            pelvis_z_m=0.76,
            max_ankle_z_m=0.04,
            fusion_state="VISION_TRACK",
        )
        out_z0 = rt_p01.step(inp_zero, active_carry=False)
        self.assertLess(float(np.max(np.abs(out_z0.q_target_sdk - q0))), 0.12)
        rt_p01.reset_state()
        rt_p01.init_history_from_measurement(q0, np.zeros(29), np.zeros(3), np.array([0.0, 0.0, -1.0]))
        inp_neut = RuntimeStepInput(
            q_sdk=q0,
            qd_sdk=np.zeros(29),
            base_ang_vel_b=np.zeros(3),
            project_gravity_b=np.array([0.0, 0.0, -1.0]),
            T_W_torso=T_st,
            obj_pos_b=np.array([0.85, 0.0, -0.55]),
            obj_quat_b=np.array([1.0, 0.0, 0.0, 0.0]),
            gen_obj_pos_b=np.array([0.85, 0.0, -0.55]),
            gen_obj_quat_b=np.array([1.0, 0.0, 0.0, 0.0]),
            est_obj_z_m=0.14,
            est_obj_speed_mps=0.0,
            pelvis_z_m=0.76,
            max_ankle_z_m=0.04,
            fusion_state="VISION_TRACK",
        )
        out_n0 = rt_p01.step(inp_neut, active_carry=False)
        self.assertTrue(np.allclose(out_z0.q_target_sdk, out_n0.q_target_sdk, atol=1e-6))

        fsm_hang = OnboardSessionFSM(rt_p01, SafetyGuard(), BoxPoseFusionFSM(), G1NumpyKinematics(), SessionConfig())
        r_hang = None
        for _ in range(126):
            r_hang = fsm_hang.step(
                lowstate=_make_lowstate(q0),
                T_W_torso=T_st,
                lio_age_ms=10.0,
                vision_det=None,
                has_new_vision_frame=False,
            )
        self.assertIsNotNone(r_hang)
        self.assertAlmostEqual(float(r_hang.kp_sdk[4]), 75.0, places=2)
        self.assertAlmostEqual(float(r_hang.kp_sdk[10]), 75.0, places=2)
        self.assertAlmostEqual(float(r_hang.kp_sdk[3]), 175.0, places=2)
        self.assertAlmostEqual(float(r_hang.kp_sdk[14]), 200.0, places=2)
        self.assertAlmostEqual(float(r_hang.q_target_sdk[4] - q0[4]), 0.035, delta=1e-3)
        # Forward torso lean (+5 deg) increases ankle pitch gravity trim smoothly within [+0.035, +0.14] rad
        pit5 = math.radians(5.0)
        q_pit5 = np.array([math.cos(0.5 * pit5), 0.0, math.sin(0.5 * pit5), 0.0], dtype=np.float64)
        r_hang_p = fsm_hang.step(
            lowstate=_make_lowstate(q0, imu_quat=q_pit5),
            T_W_torso=T_st,
            lio_age_ms=10.0,
            vision_det=None,
            has_new_vision_frame=False,
        )
        self.assertGreater(float(r_hang_p.q_target_sdk[4] - q0[4]), 0.08)
        self.assertLessEqual(float(r_hang_p.q_target_sdk[4] - q0[4]), 0.1401)
        rt_p01.close()

        # 22. Section 22 P1-3 regression: FastLioUdpReceiver native 68-byte GLIO (`<4sd7d`) + `R_x(pi)` conjugation!
        import socket
        from scripts.sim2real.deploy_g1_onboard import FastLioUdpReceiver, conjugate_rx_pi_se3
        from scripts.sim2real.kinematics_np import URDF_MID360_POS_TORSO

        lio_test = FastLioUdpReceiver(
            host="127.0.0.1",
            port=0,
            inverted_roll_pi=True,
            lever_arm_in_torso=(0.0, 0.0, 0.0),
        )
        lio_test.bind()
        try:
            assert lio_test._sock is not None
            test_port = int(lio_test._sock.getsockname()[1])
            tx_s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            try:
                # Push forward (+0.113), push left on inverted Mid-360S (-0.112 -> +0.112), CCW yaw +169.3 (-169.3 raw)
                yaw_raw = math.radians(-169.3)
                pkt68 = struct.pack(
                    "<4sd7d",
                    b"GLIO",
                    1234.5,
                    0.113,
                    -0.112,
                    -0.008,
                    math.cos(0.5 * yaw_raw),
                    0.0,
                    0.0,
                    math.sin(0.5 * yaw_raw),
                )
                tx_s.sendto(pkt68, ("127.0.0.1", test_port))
                time.sleep(0.02)
                T_lio_up, age_lio = lio_test.drain()
                self.assertEqual(lio_test.last_packet_format, "glio68")
                self.assertLess(age_lio, 200.0)
                self.assertAlmostEqual(float(T_lio_up[0, 3]), 0.113, delta=1e-4)
                self.assertAlmostEqual(float(T_lio_up[1, 3]), 0.112, delta=1e-4)
                self.assertAlmostEqual(float(T_lio_up[2, 3]), 0.008, delta=1e-4)
                yaw_up_deg = math.degrees(math.atan2(float(T_lio_up[1, 0]), float(T_lio_up[0, 0])))
                self.assertAlmostEqual(yaw_up_deg, 169.3, delta=0.1)

                # Legacy 56-byte Sim2Sim packet MUST stay upright unchanged (`apply_inverted_on_56b=False`)!
                pkt56 = struct.pack("<7d", 0.50, 0.25, 0.76, 1.0, 0.0, 0.0, 0.0)
                tx_s.sendto(pkt56, ("127.0.0.1", test_port))
                time.sleep(0.02)
                T_lio_56, _ = lio_test.drain()
                self.assertEqual(lio_test.last_packet_format, "raw56")
                self.assertAlmostEqual(float(T_lio_56[0, 3]), 0.50, delta=1e-4)
                self.assertAlmostEqual(float(T_lio_56[1, 3]), 0.25, delta=1e-4)
            finally:
                tx_s.close()
        finally:
            lio_test.close()

        # 23. Section 22 P0-2 regression: `--camera_source orbbec` MUST run in an isolated `multiprocessing` child
        #     process (ZERO main-loop GIL contention; non-blocking submit/pop < 5 ms)!
        from scripts.sim2real.deploy_g1_onboard import OrbbecCameraConfig

        ad_proc = GeminiLiveVisionAdapter(
            orbbec_cfg=OrbbecCameraConfig(
                width=848,
                height=480,
                fps=30,
                decode_color_bgr=False,
                reader_factory="builtin:synthetic_ground",
            ),
            use_process_for_orbbec=True,
            min_worker_interval_s=0.02,
        )
        ad_proc.start_async()
        try:
            self.assertIsNotNone(ad_proc._proc)
            self.assertTrue(ad_proc._proc.is_alive())
            self.assertIsNone(ad_proc._async_thread)
            t_sub0 = time.perf_counter()
            ad_proc.submit_async_state(kin_cal, mode="ground", T_W_torso=T_st)
            sub_ms = (time.perf_counter() - t_sub0) * 1000.0
            self.assertLess(sub_ms, 10.0)
            got_g = None
            deadline_p = time.monotonic() + 5.0
            while time.monotonic() < deadline_p:
                _, _, g_chk, _, _, _ = ad_proc.pop_async_result()
                if g_chk is not None:
                    got_g = g_chk
                    break
                time.sleep(0.02)
            self.assertIsNotNone(got_g)
            self.assertTrue(bool(got_g[0]))
            self.assertLess(float(got_g[1]), 0.5)
        finally:
            ad_proc.close()

        # 24. Section 24 P0-4 regression: 60-deg pitch Mid-360S lever-arm invariance (`p_W_torso` & `goal_dist_xy`
        #     drift < 1 cm across pitch 0 -> 60 -> 0 deg with inverted 68B GLIO + zero-origin FAST-LIO2 floor Z)!
        lio_arm = FastLioUdpReceiver(host="127.0.0.1", port=0, inverted_roll_pi=True)
        lio_arm.bind()
        try:
            assert lio_arm._sock is not None
            arm_port = int(lio_arm._sock.getsockname()[1])
            tx_a = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            try:
                p_torso_fixed = np.array([0.80, -0.35, 0.75], dtype=np.float64)
                box_w_fixed = np.array([1.70, -0.35, 0.14], dtype=np.float64)  # exact 0.90 m ahead in XY
                yaw_w0 = math.radians(25.0)
                imu_yaw_bias = math.radians(-18.0)
                p_out_list = []
                gdist_list = []
                for pit_deg in (0.0, 15.0, 30.0, 45.0, 53.0, 60.0, 45.0, 30.0, 15.0, 0.0):
                    R_w_torso = rpy_to_rotmat_np(0.0, math.radians(pit_deg), yaw_w0)
                    R_pel_imu = rpy_to_rotmat_np(0.0, math.radians(pit_deg * 0.6), yaw_w0 + imu_yaw_bias)
                    R_pel_to_torso = rpy_to_rotmat_np(0.0, math.radians(pit_deg * 0.4), 0.0)
                    p_w_mid = p_torso_fixed + R_w_torso @ URDF_MID360_POS_TORSO
                    T_mid_raw = conjugate_rx_pi_se3(make_se3(R_w_torso, p_w_mid))
                    q_mid_raw = rotmat_to_quat_np(T_mid_raw[:3, :3])
                    pkt_a = struct.pack(
                        "<4sd7d",
                        b"GLIO",
                        time.time(),
                        float(T_mid_raw[0, 3]),
                        float(T_mid_raw[1, 3]),
                        float(T_mid_raw[2, 3]),
                        float(q_mid_raw[0]),
                        float(q_mid_raw[1]),
                        float(q_mid_raw[2]),
                        float(q_mid_raw[3]),
                    )
                    tx_a.sendto(pkt_a, ("127.0.0.1", arm_port))
                    time.sleep(0.008)
                    T_out, _ = lio_arm.drain(
                        imu_quat_wxyz=rotmat_to_quat_np(R_pel_imu),
                        R_pelvis_torso=R_pel_to_torso,
                        torso_z_fk_m=float(p_torso_fixed[2]),
                    )
                    p_out_list.append(T_out[:3, 3].copy())
                    gdist_list.append(float(np.linalg.norm(box_w_fixed[:2] - T_out[:2, 3])))
                p_arr = np.stack(p_out_list, axis=0)
                pos_drift_m = float(np.max(np.linalg.norm(p_arr - p_torso_fixed[None, :], axis=1)))
                gd_drift_m = float(np.max(np.abs(np.asarray(gdist_list) - 0.90)))
                self.assertLess(pos_drift_m, 0.01, msg="60-deg pitch lever-arm pos drift=%.4fm >= 1cm" % pos_drift_m)
                self.assertLess(gd_drift_m, 0.01, msg="60-deg pitch goal_dist_xy drift=%.4fm >= 1cm" % gd_drift_m)

                # Also verify real-robot zero-origin FAST-LIO2 (z_mid=0 at start) stays floor-anchored (`z_W=torso_z_fk`)!
                T_zero_raw = conjugate_rx_pi_se3(make_se3(np.eye(3), np.zeros(3)))
                q_z = rotmat_to_quat_np(T_zero_raw[:3, :3])
                pkt_z0 = struct.pack("<4sd7d", b"GLIO", time.time(), 0.0, 0.0, 0.0, q_z[0], q_z[1], q_z[2], q_z[3])
                tx_a.sendto(pkt_z0, ("127.0.0.1", arm_port))
                time.sleep(0.008)
                T_z0, _ = lio_arm.drain(
                    imu_quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0]),
                    R_pelvis_torso=np.eye(3),
                    torso_z_fk_m=0.79,
                )
                self.assertAlmostEqual(float(T_z0[2, 3]), 0.79, delta=1e-4)
            finally:
                tx_a.close()
        finally:
            lio_arm.close()

        # 25. Section 24 P1-5 regression: close-range deep-squat 848x480 full-screen depth MUST run in < 50 ms!
        from scripts.sim2real.depth_box_perception import DepthBoxEstimator, DepthIntrinsics

        q_sq = q0.copy()
        q_sq[0], q_sq[3], q_sq[4] = -0.8, 1.5, -0.7
        q_sq[6], q_sq[9], q_sq[10] = -0.8, 1.5, -0.7
        pit_sq = math.radians(50.0)
        kin_sq = G1NumpyKinematics().compute_state(
            q_sq, pelvis_quat_wxyz=np.array([math.cos(0.5 * pit_sq), 0.0, math.sin(0.5 * pit_sq), 0.0])
        )
        intr_sq = DepthIntrinsics.gemini335_d2c_848x480()
        est_sq = DepthBoxEstimator(extract_obstacles=False)
        uu_s, vv_s = np.meshgrid(np.arange(848, dtype=np.float64), np.arange(480, dtype=np.float64))
        rays_s = np.stack([(uu_s - intr_sq.cx) / intr_sq.fx, (vv_s - intr_sq.cy) / intr_sq.fy, np.ones_like(uu_s)], axis=-1)
        R_go_s = kin_sq.R_g_torso @ est_sq.T_torso_opt[:3, :3]
        cam_s = kin_sq.R_g_torso @ est_sq.T_torso_opt[:3, 3]
        d_dir_s = np.einsum("ij,hwj->hwi", R_go_s, rays_s)
        zf_s = float(kin_sq.z_floor_in_g_torso)
        t_fl_s = (zf_s - cam_s[2]) / np.where(d_dir_s[..., 2] < -1e-4, d_dir_s[..., 2], -1.0)
        depth_sq = np.where((d_dir_s[..., 2] < -1e-4) & (t_fl_s > 0.2) & (t_fl_s < 3.5), t_fl_s, 0.0)
        t_top_s = ((zf_s + 0.28) - cam_s[2]) / np.where(d_dir_s[..., 2] < -1e-4, d_dir_s[..., 2], -1.0)
        p_top_s = cam_s[None, None, :] + t_top_s[..., None] * d_dir_s
        m_top_s = (t_top_s > 0.2) & (t_top_s < 2.0) & (np.abs(p_top_s[..., 0] - 0.45) <= 0.17) & (np.abs(p_top_s[..., 1]) <= 0.15)
        depth_sq = np.where(m_top_s & ((depth_sq == 0.0) | (t_top_s < depth_sq)), t_top_s, depth_sq).astype(np.float32)
        rgb_sq = np.full((480, 848, 3), 120, dtype=np.uint8)
        rgb_sq[m_top_s] = np.array([185, 140, 95], dtype=np.uint8)
        prev_sq_b = kin_sq.R_g_torso.T @ np.array([0.45, 0.0, zf_s + 0.14], dtype=np.float64)
        # Warm cache once then measure 5 close-range squat frames + 3 worst-case full-screen frames
        det_sq = est_sq.detect(depth_sq, intr_sq, kin_sq, prev_obj_pos_b=prev_sq_b, color_rgb=rgb_sq)
        self.assertTrue(det_sq.valid)
        sq_times_ms = []
        for _ in range(5):
            ts0 = time.perf_counter()
            det_sq = est_sq.detect(depth_sq, intr_sq, kin_sq, prev_obj_pos_b=prev_sq_b, color_rgb=rgb_sq)
            sq_times_ms.append((time.perf_counter() - ts0) * 1000.0)
        self.assertTrue(det_sq.valid)
        self.assertLess(float(np.median(sq_times_ms)), 50.0, msg="Close-range squat detect took %.1fms >= 50ms" % float(np.median(sq_times_ms)))
        depth_full_s = np.full((480, 848), 0.55, dtype=np.float32)
        rgb_full_s = np.full((480, 848, 3), [185, 140, 95], dtype=np.uint8)
        full_times_ms = []
        for _ in range(3):
            ts0 = time.perf_counter()
            _ = est_sq.detect(depth_full_s, intr_sq, kin_sq, prev_obj_pos_b=None, color_rgb=rgb_full_s)
            full_times_ms.append((time.perf_counter() - ts0) * 1000.0)
        self.assertLess(float(np.median(full_times_ms)), 50.0, msg="Full-screen close depth took %.1fms >= 50ms" % float(np.median(full_times_ms)))

        # 26. Section 24 P1-6 regression: `GROUND_VERIFY` MUST emit throttled `[WAIT] LIO offline` alert when LIO stalls!
        fsm_lio = OnboardSessionFSM(
            rt,
            SafetyGuard(),
            BoxPoseFusionFSM(),
            G1NumpyKinematics(),
            SessionConfig(require_ramp_complete_for_takeover=False),
        )
        fsm_lio.step(lowstate=_make_lowstate(q0), T_W_torso=T_st, lio_age_ms=9999.0, vision_det=None, has_new_vision_frame=False, key_pressed="enter")
        self.assertEqual(fsm_lio.state, "GROUND_VERIFY")
        fsm_lio.step(
            lowstate=_make_lowstate(q0),
            T_W_torso=T_st,
            lio_age_ms=9999.0,
            vision_det=None,
            has_new_vision_frame=False,
            ground_check_result=(True, 0.20, 0.002),
        )
        self.assertEqual(fsm_lio.state, "GROUND_VERIFY")
        self.assertIn("[WAIT] LIO offline", fsm_lio.last_alert)
        self.assertIn("9999ms", fsm_lio.last_alert)
        # Once LIO recovers, MUST immediately transition to `SEARCH_AND_STAND`
        fsm_lio.step(lowstate=_make_lowstate(q0), T_W_torso=T_st, lio_age_ms=20.0, vision_det=None, has_new_vision_frame=False)
        self.assertEqual(fsm_lio.state, "SEARCH_AND_STAND")
        rt.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
