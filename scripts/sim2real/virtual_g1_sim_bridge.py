"""Dual-Process Virtual Unitree G1 Hardware Simulator Bridge (SDK2 CycloneDDS / UDP + Mid-360S UDP + Gemini 335 SHM).

Runs 500 Hz MuJoCo as an isolated virtual G1 EDU robot process so the **exact unmodified production deployer**
(`scripts/sim2real/deploy_g1_onboard.py`) can be validated end-to-end across real wire protocols before touching
the physical robot:
  1. `LowState` / `LowCmd` (`--transport dds` via real `unitree_sdk2py` CycloneDDS `rt/lowstate` & `rt/lowcmd`,
     or `--transport udp` loopback fallback on machines without CycloneDDS).
  2. `Mid-360S + FAST-LIO2` 10 Hz world pose `T_W_torso` over UDP (`127.0.0.1:28510`, `<7d`).
  3. `Orbbec Gemini 335` 30 Hz calibrated D2C `uint16` depth + `RGB` frames (with optional stereo IR noise and
     synthetic bracket tilt offset to test press-`c` online ground calibration) written atomically to SHM.

Strictly Python 3.8.10 AST compatible (`INV-01`).
"""

from __future__ import annotations

import argparse
from collections import deque
import json
import math
import os
from pathlib import Path
import socket
import struct
import sys
import time
from typing import Any, Deque, Dict, List, Optional, Tuple

import mujoco
import numpy as np

_FUSION_ROOT = Path(__file__).resolve().parents[2]
if str(_FUSION_ROOT) not in sys.path:
    sys.path.insert(0, str(_FUSION_ROOT))

from scripts.sim2real.deploy_g1_onboard import (  # noqa: E402
    ShmGemini335Reader,
    UDP_LOWCMD_FMT,
    UDP_LOWCMD_SIZE,
    UDP_LOWSTATE_FMT,
)
from scripts.sim2real.gemini335_camera import (  # noqa: E402
    Gemini335NoiseConfig,
    meters_to_depth_y16_mm,
    simulate_gemini335_depth_noise,
    simulate_gemini335_rgb_noise,
)
from scripts.sim2real.kinematics_np import (  # noqa: E402
    G1_29DOF_SDK_JOINT_NAMES,
    rotmat_to_quat_np,
    rpy_to_rotmat_np,
)
from scripts.sim2real.safety_guard import compute_damping_kd_sdk  # noqa: E402
from scripts.sim2sim.scene_builder import build_mujoco_scene_xml, g1_joint_actuator_spec  # noqa: E402


PRESET_SCENARIOS: Dict[str, Dict[str, Any]] = {
    "straight": {
        "box_pos": (0.90, 0.00, 0.14),
        "box_yaw_deg": 0.0,
        "target_pos": (1.80, 0.00, 0.14),
        "target_yaw_deg": 0.0,
    },
    "rot90": {
        "box_pos": (0.95, 0.20, 0.14),
        "box_yaw_deg": 90.0,
        "target_pos": (1.85, 0.20, 0.14),
        "target_yaw_deg": 0.0,
    },
    "turnL45": {
        "box_pos": (0.92, 0.30, 0.14),
        "box_yaw_deg": 45.0,
        "target_pos": (1.82, 0.30, 0.14),
        "target_yaw_deg": 0.0,
    },
    "rot30_left": {
        "box_pos": (0.92, 0.25, 0.14),
        "box_yaw_deg": 30.0,
        "target_pos": (1.82, 0.25, 0.14),
        "target_yaw_deg": 0.0,
    },
}


class _LowLevelSimTransport:
    """Dual-backend (`dds` real `unitree_sdk2py` CycloneDDS or `udp` loopback) LowState publisher & LowCmd receiver."""

    def __init__(
        self,
        *,
        transport: str,
        dds_domain_id: int,
        dds_interface: str,
        udp_host: str,
        udp_lowstate_port: int,
        udp_lowcmd_port: int,
    ) -> None:
        self.transport = str(transport).lower()
        self.udp_host = str(udp_host)
        self.udp_lowstate_port = int(udp_lowstate_port)
        self.udp_lowcmd_port = int(udp_lowcmd_port)
        self._seq: int = 0
        self._udp_tx: Optional[socket.socket] = None
        self._udp_rx: Optional[socket.socket] = None
        self._dds_pub: Any = None
        self._dds_reader: Any = None
        self._dds_state_default: Any = None
        self._dds_crc: Any = None

        if self.transport == "udp":
            self._udp_tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            rx.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            rx.bind((self.udp_host, self.udp_lowcmd_port))
            rx.setblocking(False)
            self._udp_rx = rx
        elif self.transport == "dds":
            from cyclonedds.qos import Policy, Qos
            from unitree_sdk2py.core.channel import ChannelFactory, ChannelFactoryInitialize, ChannelPublisher
            from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowState_
            from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
            from unitree_sdk2py.utils.crc import CRC

            ChannelFactoryInitialize(int(dds_domain_id), str(dds_interface))
            factory = ChannelFactory()
            self._dds_pub = ChannelPublisher("rt/lowstate", LowState_)
            self._dds_pub.Init()
            ch = factory.CreateChannel("rt/lowcmd", LowCmd_)
            self._dds_reader = ch.SetReader(Qos(Policy.History.KeepLast(1)), None, 0)
            self._dds_state_default = unitree_hg_msg_dds__LowState_
            self._dds_crc = CRC()
        else:
            raise ValueError("Unsupported transport=%s (use dds or udp)" % transport)

    def publish_lowstate(
        self,
        q_sdk: np.ndarray,
        qd_sdk: np.ndarray,
        imu_quat_wxyz: np.ndarray,
        imu_gyro_b: np.ndarray,
        *,
        mode_machine: int = 5,
        remote_keys: int = 0,
    ) -> None:
        self._seq += 1
        if self.transport == "udp" and self._udp_tx is not None:
            pkt = struct.pack(
                UDP_LOWSTATE_FMT,
                b"GLST",
                self._seq,
                *(float(v) for v in q_sdk),
                *(float(v) for v in qd_sdk),
                *(float(v) for v in imu_quat_wxyz),
                *(float(v) for v in imu_gyro_b),
                int(mode_machine),
                int(remote_keys),
            )
            self._udp_tx.sendto(pkt, (self.udp_host, self.udp_lowstate_port))
        elif self.transport == "dds" and self._dds_pub is not None:
            msg = self._dds_state_default()
            msg.mode_machine = int(mode_machine)
            for i in range(29):
                msg.motor_state[i].q = float(q_sdk[i])
                msg.motor_state[i].dq = float(qd_sdk[i])
            for k in range(4):
                msg.imu_state.quaternion[k] = float(imu_quat_wxyz[k])
            for k in range(3):
                msg.imu_state.gyroscope[k] = float(imu_gyro_b[k])
            rk_bytes = struct.pack("<HH", 0, int(remote_keys) & 0xFFFF)
            for k in range(4):
                msg.wireless_remote[k] = rk_bytes[k]
            msg.crc = self._dds_crc.Crc(msg)
            self._dds_pub.Write(msg)

    def poll_lowcmd(self) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        if self.transport == "udp" and self._udp_rx is not None:
            latest: Optional[bytes] = None
            while True:
                try:
                    data, _ = self._udp_rx.recvfrom(2048)
                    if len(data) >= UDP_LOWCMD_SIZE and data[:4] == b"GCMD":
                        latest = data
                except BlockingIOError:
                    break
                except OSError:
                    break
            if latest is None:
                return None
            vals = struct.unpack(UDP_LOWCMD_FMT, latest[:UDP_LOWCMD_SIZE])
            return (
                np.array(vals[2:31], dtype=np.float64),
                np.array(vals[31:60], dtype=np.float64),
                np.array(vals[60:89], dtype=np.float64),
            )
        if self.transport == "dds" and self._dds_reader is not None:
            samples = self._dds_reader.take(8)
            if not samples:
                return None
            cmd = samples[-1]
            q = np.array([float(cmd.motor_cmd[i].q) for i in range(29)], dtype=np.float64)
            kp = np.array([float(cmd.motor_cmd[i].kp) for i in range(29)], dtype=np.float64)
            kd = np.array([float(cmd.motor_cmd[i].kd) for i in range(29)], dtype=np.float64)
            return q, kp, kd
        return None

    def close(self) -> None:
        for attr in ("_udp_tx", "_udp_rx"):
            s = getattr(self, attr, None)
            if s is not None:
                try:
                    s.close()
                except Exception:
                    pass
                setattr(self, attr, None)


def _write_shm_frame_atomic(
    shm_path: Path,
    frame_index: int,
    depth_u16: np.ndarray,
    rgb_u8: Optional[np.ndarray],
) -> None:
    shm_path.parent.mkdir(parents=True, exist_ok=True)
    h, w = int(depth_u16.shape[0]), int(depth_u16.shape[1])
    has_rgb = 1 if rgb_u8 is not None else 0
    hdr = struct.pack(
        ShmGemini335Reader.HEADER_FMT,
        b"FG35",
        1,
        int(frame_index),
        int(time.time() * 1e9),
        w,
        h,
        1.0,
        has_rgb,
    )
    payload = hdr + np.ascontiguousarray(depth_u16, dtype=np.uint16).tobytes()
    if rgb_u8 is not None:
        payload += np.ascontiguousarray(rgb_u8, dtype=np.uint8).tobytes()
    tmp_p = shm_path.with_suffix(shm_path.suffix + ".tmp")
    tmp_p.write_bytes(payload)
    for _ in range(5):
        try:
            os.replace(str(tmp_p), str(shm_path))
            return
        except PermissionError:
            time.sleep(0.001)


def _c2_yaw_err_deg(q_cur_wxyz: np.ndarray, yaw_tgt_deg: float) -> float:
    w, x, y, z = [float(v) for v in q_cur_wxyz]
    yaw_cur = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    yaw_tgt = math.radians(float(yaw_tgt_deg))
    diff = ((yaw_cur - yaw_tgt + 0.5 * math.pi) % math.pi) - 0.5 * math.pi
    return abs(math.degrees(diff))


def main() -> None:
    parser = argparse.ArgumentParser(description="Virtual Unitree G1 EDU 500Hz MuJoCo Bridge (SDK2 DDS / UDP + LIO + SHM)")
    parser.add_argument("--transport", type=str, choices=("dds", "udp"), default="dds", help="LowState/LowCmd transport")
    parser.add_argument("--dds_domain_id", type=int, default=1, help="DDS domain id (use 1 + lo for local Sim2Sim)")
    parser.add_argument("--dds_interface", type=str, default="lo", help="DDS network interface (lo for local Sim2Sim)")
    parser.add_argument("--udp_host", type=str, default="127.0.0.1")
    parser.add_argument("--udp_lowstate_port", type=int, default=28520)
    parser.add_argument("--udp_lowcmd_port", type=int, default=28521)
    parser.add_argument("--lio_port", type=int, default=28510, help="FAST-LIO2 UDP destination port")
    parser.add_argument("--shm_path", type=str, default="/tmp/fusion-gemini335-1000.v1", help="Gemini 335 SHM output path")
    parser.add_argument("--preset", type=str, choices=tuple(PRESET_SCENARIOS.keys()), default="straight")
    parser.add_argument("--clutter", action="store_true", help="Enable Stage B solid laboratory clutter obstacles")
    parser.add_argument("--box_mass", type=float, default=None, help="Override CarryBox mass (kg), e.g. 0.40")
    parser.add_argument("--noise_scale", type=float, default=1.0, help="Gemini 335 active-IR stereo noise scale (0=clean)")
    parser.add_argument("--imu_gyro_noise", type=float, default=0.05, help="IMU gyro Gaussian std (rad/s)")
    parser.add_argument("--action_delay_ms", type=float, default=12.0, help="Simulated motor command transport delay (ms)")
    parser.add_argument("--calib_err_rpy_deg", type=float, nargs=3, default=(0.0, 0.0, 0.0), help="Inject camera bracket RPY error (deg)")
    parser.add_argument("--render_width", type=int, default=424, help="Rendered Gemini 335 width (424 or 848)")
    parser.add_argument("--render_height", type=int, default=240, help="Rendered Gemini 335 height (240 or 480)")
    parser.add_argument("--no_camera", action="store_true", help="Skip offscreen depth/RGB rendering")
    parser.add_argument("--viewer", action="store_true", help="Launch interactive mujoco.viewer window")
    parser.add_argument("--max_sec", type=float, default=0.0, help="Stop after N wall/sim seconds (0=run until Ctrl+C)")
    parser.add_argument("--summary_json", type=str, default=None, help="Optional JSON path to dump ground-truth metrics")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    xml_path, spec, report = build_mujoco_scene_xml(
        "CarryBox",
        descriptions_dir=_FUSION_ROOT / "descriptions",
        clutter_sim=bool(args.clutter),
        fast_render=True,
    )
    mj_model = mujoco.MjModel.from_xml_path(str(xml_path))
    mj_data = mujoco.MjData(mj_model)
    mujoco.mj_resetData(mj_model, mj_data)

    # Optional bracket tilt injection on `d435_depth` camera to test real press-`c` online ground calibration!
    cam_id = int(mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_CAMERA, "d435_depth"))
    err_rpy = tuple(float(v) for v in args.calib_err_rpy_deg)
    if cam_id >= 0 and any(abs(v) > 1e-6 for v in err_rpy):
        R_err = rpy_to_rotmat_np(math.radians(err_rpy[0]), math.radians(err_rpy[1]), math.radians(err_rpy[2]))
        q_cur = mj_model.cam_quat[cam_id].copy()
        from scripts.sim2real.kinematics_np import quat_to_rotmat_np

        R_new = R_err @ quat_to_rotmat_np(q_cur)
        mj_model.cam_quat[cam_id] = rotmat_to_quat_np(R_new)

    if args.box_mass is not None:
        obj_bid = int(mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "obj"))
        if obj_bid >= 0 and float(mj_model.body_mass[obj_bid]) > 1e-6:
            ratio = float(args.box_mass) / float(mj_model.body_mass[obj_bid])
            mj_model.body_mass[obj_bid] *= ratio
            mj_model.body_inertia[obj_bid] *= ratio

    sdk_qpos_adrs = [int(mj_model.jnt_qposadr[mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, n)]) for n in G1_29DOF_SDK_JOINT_NAMES]
    sdk_dof_adrs = [int(mj_model.jnt_dofadr[mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, n)]) for n in G1_29DOF_SDK_JOINT_NAMES]
    sdk_ctrl_ids = [int(mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_ACTUATOR, n)) for n in G1_29DOF_SDK_JOINT_NAMES]
    pel_q = int(mj_model.jnt_qposadr[mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, "pelvis_freejoint")])
    pel_v = int(mj_model.jnt_dofadr[mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, "pelvis_freejoint")])
    obj_q = int(mj_model.jnt_qposadr[mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, "obj_freejoint")])
    torso_bid = int(mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "torso_link"))

    meta_p = _FUSION_ROOT / "sim2real" / "models" / "v35b_onnx" / "tracker_meta.json"
    if meta_p.exists():
        _meta = json.loads(meta_p.read_text(encoding="utf-8"))
        _pol_names = list(_meta["pol_joint_names"])
        _p_map = {n: i for i, n in enumerate(_pol_names)}
        _sdk_idx = [_p_map[n] for n in G1_29DOF_SDK_JOINT_NAMES]
        default_q_sdk = np.asarray(_meta["default_joint_pos_pol"], dtype=np.float64)[_sdk_idx]
        default_kp_sdk = np.asarray(_meta["kp_sdk"], dtype=np.float64)
        default_kd_sdk = np.asarray(_meta["kd_sdk"], dtype=np.float64)
    else:
        default_q_sdk = np.zeros(29, dtype=np.float64)
        default_kp_sdk = np.array([g1_joint_actuator_spec(n)[1] for n in G1_29DOF_SDK_JOINT_NAMES], dtype=np.float64)
        default_kd_sdk = np.array([g1_joint_actuator_spec(n)[2] for n in G1_29DOF_SDK_JOINT_NAMES], dtype=np.float64)
    damp_kd_sdk = compute_damping_kd_sdk()

    sc = PRESET_SCENARIOS[args.preset]
    byaw = math.radians(float(sc["box_yaw_deg"]))
    tyaw = math.radians(float(sc["target_yaw_deg"]))
    mj_data.qpos[pel_q : pel_q + 3] = [0.0, 0.0, 0.76]
    mj_data.qpos[pel_q + 3 : pel_q + 7] = [1.0, 0.0, 0.0, 0.0]
    mj_data.qpos[sdk_qpos_adrs] = default_q_sdk
    mj_data.qpos[obj_q : obj_q + 3] = list(sc["box_pos"])
    mj_data.qpos[obj_q + 3 : obj_q + 7] = [math.cos(0.5 * byaw), 0.0, 0.0, math.sin(0.5 * byaw)]
    if mj_model.nmocap > 0:
        mj_data.mocap_pos[0] = list(sc["target_pos"])
        mj_data.mocap_quat[0] = [math.cos(0.5 * tyaw), 0.0, 0.0, math.sin(0.5 * tyaw)]
    mj_data.ctrl[sdk_ctrl_ids] = default_q_sdk
    mujoco.mj_forward(mj_model, mj_data)

    # Identify clutter geom IDs for exact collision counting
    clutter_gids = set()
    for gid in range(mj_model.ngeom):
        gname = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
        if gname.startswith("clutter_"):
            clutter_gids.add(gid)

    transport = _LowLevelSimTransport(
        transport=args.transport,
        dds_domain_id=int(args.dds_domain_id),
        dds_interface=str(args.dds_interface),
        udp_host=str(args.udp_host),
        udp_lowstate_port=int(args.udp_lowstate_port),
        udp_lowcmd_port=int(args.udp_lowcmd_port),
    )
    lio_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    renderer = None
    if not args.no_camera and cam_id >= 0:
        renderer = mujoco.Renderer(mj_model, height=int(args.render_height), width=int(args.render_width))

    viewer = None
    if args.viewer:
        from mujoco import viewer as mj_viewer

        viewer = mj_viewer.launch_passive(mj_model, mj_data)

    sim_dt = float(mj_model.opt.timestep)
    delay_substeps = max(0, int(round((float(args.action_delay_ms) * 1e-3) / max(sim_dt, 1e-5))))
    cmd_queue: Deque[Tuple[np.ndarray, np.ndarray, np.ndarray]] = deque(maxlen=max(1, delay_substeps + 1))
    active_cmd = (default_q_sdk.copy(), default_kp_sdk.copy(), default_kd_sdk.copy())
    for _ in range(delay_substeps + 1):
        cmd_queue.append(active_cmd)

    rng = np.random.default_rng(int(args.seed))
    noise_cfg = Gemini335NoiseConfig()
    shm_p = Path(args.shm_path)

    print(
        "[VirtualG1] Started (%s | transport=%s | preset=%s | clutter=%s | shm=%s | lio_udp=%d | cam_err_rpy=%s)"
        % (report["robot_geometry"], args.transport, args.preset, args.clutter, shm_p, args.lio_port, err_rpy),
        flush=True,
    )

    step_idx = 0
    cam_frame_idx = 0
    last_cmd_rx_t = 0.0
    got_any_cmd = False
    hoist_active = True
    min_pelvis_z = 9.0
    min_pelvis_z_active = 9.0
    max_obj_z = 0.0
    clutter_contacts = 0
    t_wall0 = time.monotonic()
    next_tick = t_wall0

    print("[VirtualG1] Virtual gantry hoist ACTIVE during startup/PRE_HANGING (auto-releases on closed-loop Tracker).", flush=True)

    try:
        while True:
            if viewer is not None and not viewer.is_running():
                break
            sim_t = step_idx * sim_dt
            if args.max_sec > 0.0 and sim_t >= float(args.max_sec):
                break

            # 1. Poll incoming LowCmd (100 Hz from deploy_g1_onboard.py); fall back to safe stand before first cmd,
            #    or pure `kd=8.0` damping if controller stalls > 150 ms after connection.
            rx_cmd = transport.poll_lowcmd()
            now_m = time.monotonic()
            if rx_cmd is not None:
                got_any_cmd = True
                last_cmd_rx_t = now_m
                cmd_queue.append(rx_cmd)
                # Auto-release virtual gantry hoist the instant closed-loop Tracker activates (after PRE_HANGING)
                if hoist_active and float(np.max(rx_cmd[1])) > 10.0 and float(np.max(np.abs(rx_cmd[0] - default_q_sdk))) > 0.025:
                    hoist_active = False
                    print("[VirtualG1] Virtual gantry hoist RELEASED at t=%.2fs -> free-standing 500Hz physics!" % sim_t, flush=True)
            elif got_any_cmd and (now_m - last_cmd_rx_t) > 0.150:
                cmd_queue.append((mj_data.qpos[sdk_qpos_adrs].copy(), np.zeros(29), damp_kd_sdk.copy()))
            else:
                cmd_queue.append(cmd_queue[-1])

            q_cmd, kp_cmd, kd_cmd = cmd_queue[0]
            mj_model.actuator_gainprm[sdk_ctrl_ids, 0] = kp_cmd
            mj_model.actuator_biasprm[sdk_ctrl_ids, 1] = -kp_cmd
            mj_model.actuator_biasprm[sdk_ctrl_ids, 2] = -kd_cmd
            mj_data.ctrl[sdk_ctrl_ids] = q_cmd

            if hoist_active:
                mj_data.qpos[pel_q : pel_q + 3] = [0.0, 0.0, 0.76]
                mj_data.qpos[pel_q + 3 : pel_q + 7] = [1.0, 0.0, 0.0, 0.0]
                mj_data.qvel[pel_v : pel_v + 6] = 0.0

            # 2. Advance 500 Hz MuJoCo physics
            mujoco.mj_step(mj_model, mj_data)
            if hoist_active:
                mj_data.qpos[pel_q : pel_q + 3] = [0.0, 0.0, 0.76]
                mj_data.qpos[pel_q + 3 : pel_q + 7] = [1.0, 0.0, 0.0, 0.0]
                mj_data.qvel[pel_v : pel_v + 6] = 0.0
            step_idx += 1

            pz = float(mj_data.qpos[pel_q + 2])
            oz = float(mj_data.qpos[obj_q + 2])
            min_pelvis_z = min(min_pelvis_z, pz)
            if (not hoist_active) and float(np.max(kp_cmd)) > 10.0:
                min_pelvis_z_active = min(min_pelvis_z_active, pz)
            max_obj_z = max(max_obj_z, oz)
            if clutter_gids:
                for ci in range(int(mj_data.ncon)):
                    c = mj_data.contact[ci]
                    if int(c.geom1) in clutter_gids or int(c.geom2) in clutter_gids:
                        clutter_contacts += 1
                        break

            # 3. Publish 500 Hz LowState (every substep)
            q_meas = mj_data.qpos[sdk_qpos_adrs].copy()
            qd_meas = mj_data.qvel[sdk_dof_adrs].copy()
            imu_q = mj_data.qpos[pel_q + 3 : pel_q + 7].copy()
            imu_g = mj_data.qvel[pel_v + 3 : pel_v + 6].copy()
            if float(args.imu_gyro_noise) > 0.0:
                imu_g = imu_g + rng.normal(0.0, float(args.imu_gyro_noise), size=3)
            transport.publish_lowstate(q_meas, qd_meas, imu_q, imu_g)

            # 4. Publish 10 Hz Mid-360S / FAST-LIO2 T_W_torso over UDP 28510
            if step_idx % 50 == 1:
                tp = mj_data.xpos[torso_bid].copy()
                tR = mj_data.xmat[torso_bid].reshape(3, 3).copy()
                tq = rotmat_to_quat_np(tR)
                lio_pkt = struct.pack("<7d", tp[0], tp[1], tp[2], tq[0], tq[1], tq[2], tq[3])
                lio_sock.sendto(lio_pkt, (str(args.udp_host), int(args.lio_port)))

            # 5. Render & publish ~30 Hz Gemini 335 D2C RGB+Depth SHM (every 17 substeps ~ 29.4 Hz)
            if renderer is not None and (step_idx % 17 == 1):
                cam_frame_idx += 1
                renderer.enable_depth_rendering()
                renderer.update_scene(mj_data, camera=cam_id)
                depth_clean = renderer.render().astype(np.float32)
                renderer.disable_depth_rendering()
                renderer.update_scene(mj_data, camera=cam_id)
                rgb_clean = renderer.render().astype(np.uint8)
                if float(args.noise_scale) > 0.0:
                    depth_u16, dropped = simulate_gemini335_depth_noise(depth_clean, rng, noise_cfg, scale=float(args.noise_scale))
                    rgb_u8 = simulate_gemini335_rgb_noise(rgb_clean, rng, noise_cfg, scale=float(args.noise_scale))
                    if dropped:
                        depth_u16 = np.zeros_like(depth_u16)
                else:
                    depth_u16 = meters_to_depth_y16_mm(depth_clean)
                    rgb_u8 = rgb_clean
                _write_shm_frame_atomic(shm_p, cam_frame_idx, depth_u16, rgb_u8)

            if viewer is not None and (step_idx % 10 == 0):
                viewer.sync()

            if step_idx % 500 == 0:
                bxy = mj_data.qpos[obj_q : obj_q + 2]
                dist_cm = float(np.linalg.norm(bxy - np.array(sc["target_pos"][:2]))) * 100.0
                c2_deg = _c2_yaw_err_deg(mj_data.qpos[obj_q + 3 : obj_q + 7], float(sc["target_yaw_deg"]))
                cmd_age = (time.monotonic() - last_cmd_rx_t) * 1000.0 if got_any_cmd else -1.0
                print(
                    "[VirtualG1] t=%.1fs | pelvis_z=%.3fm (min=%.3f) | box_z=%.3fm (max=%.3f) | tgt_err=%.1fcm c2=%.1fdeg | clutter_hits=%d | cmd_age=%.0fms"
                    % (sim_t, pz, min_pelvis_z, oz, max_obj_z, dist_cm, c2_deg, clutter_contacts, cmd_age),
                    flush=True,
                )

            # Real-time pacing at 500 Hz (checked every 10 substeps = 20 ms to keep sleep overhead tiny)
            if step_idx % 10 == 0:
                next_tick += 10.0 * sim_dt
                rem = next_tick - time.monotonic()
                if rem > 0.0:
                    time.sleep(rem)
                else:
                    next_tick = time.monotonic()
    except KeyboardInterrupt:
        pass
    finally:
        bxy_f = mj_data.qpos[obj_q : obj_q + 2].copy()
        summary = {
            "transport": args.transport,
            "preset": args.preset,
            "clutter": bool(args.clutter),
            "sim_sec": round(step_idx * sim_dt, 3),
            "wall_sec": round(time.monotonic() - t_wall0, 3),
            "got_any_cmd": bool(got_any_cmd),
            "min_pelvis_z_m": round(float(min_pelvis_z), 4),
            "min_pelvis_z_active_m": round(float(min_pelvis_z_active if min_pelvis_z_active < 8.0 else min_pelvis_z), 4),
            "max_obj_z_m": round(float(max_obj_z), 4),
            "final_box_pos_w": [round(float(v), 4) for v in mj_data.qpos[obj_q : obj_q + 3]],
            "final_target_xy_err_cm": round(float(np.linalg.norm(bxy_f - np.array(sc["target_pos"][:2]))) * 100.0, 2),
            "final_c2_yaw_err_deg": round(_c2_yaw_err_deg(mj_data.qpos[obj_q + 3 : obj_q + 7], float(sc["target_yaw_deg"])), 2),
            "clutter_contact_substeps": int(clutter_contacts),
            "cam_frames_published": int(cam_frame_idx),
        }
        print("[VirtualG1] Summary:", json.dumps(summary), flush=True)
        if args.summary_json:
            sp = Path(args.summary_json)
            sp.parent.mkdir(parents=True, exist_ok=True)
            sp.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        if viewer is not None:
            viewer.close()
        if renderer is not None:
            renderer.close()
        lio_sock.close()
        transport.close()


if __name__ == "__main__":
    main()
