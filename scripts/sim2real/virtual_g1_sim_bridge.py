"""Dual-Process Virtual Unitree G1 Hardware Simulator Bridge (SDK2 CycloneDDS / UDP + Mid-360S UDP + Gemini 335 SHM).

Runs 500 Hz MuJoCo as an isolated virtual G1 EDU robot process so the **exact unmodified production deployer**
(`scripts/sim2real/deploy_g1_onboard.py`) can be validated end-to-end across real wire protocols before touching
the physical robot:
  1. `LowState` / `LowCmd` (`--transport dds` via real `unitree_sdk2py` CycloneDDS `rt/lowstate` & `rt/lowcmd`
     with automatic `lo` unicast XML + `SetReader -> None` compatibility, or `--transport udp` loopback fallback).
  2. `Mid-360S + FAST-LIO2` 10 Hz world pose `T_W_torso` over UDP (`127.0.0.1:28510`, `<7d`).
  3. `Orbbec Gemini 335` asynchronous background-thread offscreen D2C `uint16` depth + `RGB` renderer (never blocks
     the 500 Hz physics / `rt/lowstate` heartbeat even on software Mesa `llvmpipe`!).

Strictly Python 3.8.10 AST compatible (`INV-01`).
"""

from __future__ import annotations

import argparse
from collections import deque
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import socket
import struct
import sys
import time
from typing import Any, Deque, Dict, Optional, Tuple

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
    configure_cyclonedds_loopback_if_needed,
    drain_sdk_channel_all,
    resolve_sdk_channel_reader,
)
from scripts.sim2real.gemini335_camera import (  # noqa: E402
    Gemini335NoiseConfig,
    meters_to_depth_y16_mm,
    simulate_gemini335_depth_noise,
    simulate_gemini335_rgb_noise,
)
from scripts.sim2real.kinematics_np import (  # noqa: E402
    G1_29DOF_SDK_JOINT_NAMES,
    quat_to_rotmat_np,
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
    "rot90_clutter": {
        # Verified collision-free geometry w.r.t. all 4 solid clutter geoms:
        #   clutter_table_leg_c=(0.72,0.22) is 0.62 m clear of box=(1.30,0.45) on approach lane;
        #   clutter_blue_crate=(1.88,0.42) is 0.58 m from box & 0.71 m clear of target=(2.30,-0.15)!
        # Match deployer CLI: `--move_xy 1.00 -0.60` (or `--target_pos_w 2.30 -0.15 0.14`).
        "box_pos": (1.30, 0.45, 0.14),
        "box_yaw_deg": 90.0,
        "target_pos": (2.30, -0.15, 0.14),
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
        self._dds_channel: Any = None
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

            if configure_cyclonedds_loopback_if_needed(str(dds_interface)):
                ChannelFactoryInitialize(int(dds_domain_id))
            else:
                ChannelFactoryInitialize(int(dds_domain_id), str(dds_interface))
            factory = ChannelFactory()
            self._dds_pub = ChannelPublisher("rt/lowstate", LowState_)
            self._dds_pub.Init()
            ch = factory.CreateChannel("rt/lowcmd", LowCmd_)
            self._dds_channel, self._dds_reader = resolve_sdk_channel_reader(
                ch,
                Qos(Policy.History.KeepLast(1)),
                domain_id=int(dds_domain_id),
                topic_name="rt/lowcmd",
                msg_type=LowCmd_,
            )
            if self._dds_reader is None:
                raise RuntimeError("Failed to resolve non-blocking KeepLast(1) CycloneDDS DataReader for rt/lowcmd!")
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

    def poll_lowcmd_all(self) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        out: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        if self.transport == "udp" and self._udp_rx is not None:
            while True:
                try:
                    data, _ = self._udp_rx.recvfrom(2048)
                    if len(data) >= UDP_LOWCMD_SIZE and data[:4] == b"GCMD":
                        vals = struct.unpack(UDP_LOWCMD_FMT, data[:UDP_LOWCMD_SIZE])
                        out.append(
                            (
                                np.array(vals[2:31], dtype=np.float64),
                                np.array(vals[31:60], dtype=np.float64),
                                np.array(vals[60:89], dtype=np.float64),
                            )
                        )
                except BlockingIOError:
                    break
                except OSError:
                    break
            return out
        if self.transport == "dds" and (self._dds_reader is not None or self._dds_channel is not None):
            for cmd in drain_sdk_channel_all(self._dds_channel, self._dds_reader, max_samples=16):
                q = np.array([float(cmd.motor_cmd[i].q) for i in range(29)], dtype=np.float64)
                kp = np.array([float(cmd.motor_cmd[i].kp) for i in range(29)], dtype=np.float64)
                kd = np.array([float(cmd.motor_cmd[i].kd) for i in range(29)], dtype=np.float64)
                out.append((q, kp, kd))
            return out
        return out

    def poll_lowcmd(self) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        items = self.poll_lowcmd_all()
        return items[-1] if items else None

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
    capture_ts_ns: Optional[int] = None,
) -> None:
    shm_path.parent.mkdir(parents=True, exist_ok=True)
    h, w = int(depth_u16.shape[0]), int(depth_u16.shape[1])
    has_rgb = 1 if rgb_u8 is not None else 0
    ts_ns = int(time.time() * 1e9) if (capture_ts_ns is None or int(capture_ts_ns) <= 0) else int(capture_ts_ns)
    hdr = struct.pack(
        ShmGemini335Reader.HEADER_FMT,
        b"FG35",
        1,
        int(frame_index),
        ts_ns,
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


def _sim_camera_worker_proc(
    xml_path_str: str,
    width: int,
    height: int,
    shm_path_str: str,
    noise_scale: float,
    calib_err_rpy_deg: Tuple[float, float, float],
    seed: int,
    nq: int,
    nmocap: int,
    pose_buf: Any,
    pose_seq: Any,
    pose_ts_ns: Any,
    stop_evt: Any,
    frames_pub: Any,
    last_render_ms: Any,
) -> None:
    """Isolated child process for offscreen MuJoCo RGB-D rendering -> ZERO GIL contention with 500 Hz LowState!"""
    # Prevent software Mesa `llvmpipe` / OpenMP from spawning 8 threads and starving the 50 Hz Tracker on 4-core CPUs!
    os.environ.setdefault("LP_NUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    renderer = None
    try:
        cam_model = mujoco.MjModel.from_xml_path(xml_path_str)
        cam_data = mujoco.MjData(cam_model)
        cam_id = int(mujoco.mj_name2id(cam_model, mujoco.mjtObj.mjOBJ_CAMERA, "d435_depth"))
        if cam_id < 0:
            return
        if any(abs(v) > 1e-6 for v in calib_err_rpy_deg):
            R_err = rpy_to_rotmat_np(
                math.radians(calib_err_rpy_deg[0]),
                math.radians(calib_err_rpy_deg[1]),
                math.radians(calib_err_rpy_deg[2]),
            )
            R_new = R_err @ quat_to_rotmat_np(cam_model.cam_quat[cam_id].copy())
            cam_model.cam_quat[cam_id] = rotmat_to_quat_np(R_new)

        renderer = mujoco.Renderer(cam_model, height=height, width=width)
        scene_opt = mujoco.MjvOption()
        # Hide group=2 visualization markers (e.g. translucent green `target_vis` ghost box) from the
        # simulated Gemini 335 camera so they are NEVER misclassified as solid world obstacles!
        scene_opt.geomgroup[2] = 0
        rng = np.random.default_rng(seed + 1009)
        noise_cfg = Gemini335NoiseConfig()
        shm_p = Path(shm_path_str)
        last_seq = 0
        f_idx = 0

        while not stop_evt.is_set():
            cur_seq = int(pose_seq.value)
            if cur_seq == last_seq:
                time.sleep(0.004)
                continue
            last_seq = cur_seq
            tr0 = time.perf_counter()
            cap_ts_ns = int(pose_ts_ns.value)
            raw = np.frombuffer(pose_buf.get_obj(), dtype=np.float64).copy()
            cam_data.qpos[:] = raw[:nq]
            if nmocap > 0:
                cam_data.mocap_pos[:] = raw[nq : nq + 3 * nmocap].reshape(nmocap, 3)
                cam_data.mocap_pos[:, 2] = -10.0  # Belt-and-suspenders: keep mocap ghost markers below floor
                cam_data.mocap_quat[:] = raw[nq + 3 * nmocap : nq + 7 * nmocap].reshape(nmocap, 4)
            mujoco.mj_forward(cam_model, cam_data)
            renderer.enable_depth_rendering()
            renderer.update_scene(cam_data, camera=cam_id, scene_option=scene_opt)
            depth_clean = renderer.render().astype(np.float32)
            renderer.disable_depth_rendering()
            renderer.update_scene(cam_data, camera=cam_id, scene_option=scene_opt)
            rgb_clean = renderer.render().astype(np.uint8)
            if noise_scale > 0.0:
                depth_u16, dropped = simulate_gemini335_depth_noise(depth_clean, rng, noise_cfg, scale=noise_scale)
                rgb_u8 = simulate_gemini335_rgb_noise(rgb_clean, rng, noise_cfg, scale=noise_scale)
                if dropped:
                    depth_u16 = np.zeros_like(depth_u16)
            else:
                depth_u16 = meters_to_depth_y16_mm(depth_clean)
                rgb_u8 = rgb_clean
            f_idx += 1
            _write_shm_frame_atomic(shm_p, f_idx, depth_u16, rgb_u8, capture_ts_ns=cap_ts_ns)
            frames_pub.value = f_idx
            last_render_ms.value = (time.perf_counter() - tr0) * 1000.0
    except Exception:
        pass
    finally:
        if renderer is not None:
            try:
                renderer.close()
            except Exception:
                pass


class _AsyncSimCameraRenderer:
    """Isolated multiprocessing offscreen MuJoCo render worker: ZERO Python GIL impact on 500 Hz LowState!"""

    def __init__(
        self,
        *,
        xml_path: Path,
        nq: int,
        nmocap: int,
        width: int,
        height: int,
        shm_path: Path,
        noise_scale: float,
        calib_err_rpy_deg: Tuple[float, float, float],
        seed: int,
    ) -> None:
        self.xml_path = Path(xml_path)
        self.nq = int(nq)
        self.nmocap = int(nmocap)
        self.width = int(width)
        self.height = int(height)
        self.shm_path = Path(shm_path)
        self.noise_scale = float(noise_scale)
        self.calib_err_rpy_deg = tuple(float(v) for v in calib_err_rpy_deg)
        self.seed = int(seed)

        ctx = mp.get_context("spawn")
        self._pose_buf = ctx.Array("d", self.nq + 7 * self.nmocap)
        self._pose_seq = ctx.Value("i", 0)
        self._pose_ts_ns = ctx.Value("q", 0)
        self._stop_evt = ctx.Event()
        self._frames_pub = ctx.Value("i", 0)
        self._last_render_ms = ctx.Value("d", 0.0)
        self._proc = ctx.Process(
            target=_sim_camera_worker_proc,
            name="sim_camera_renderer",
            args=(
                str(self.xml_path),
                self.width,
                self.height,
                str(self.shm_path),
                self.noise_scale,
                self.calib_err_rpy_deg,
                self.seed,
                self.nq,
                self.nmocap,
                self._pose_buf,
                self._pose_seq,
                self._pose_ts_ns,
                self._stop_evt,
                self._frames_pub,
                self._last_render_ms,
            ),
            daemon=True,
        )

    @property
    def frames_published(self) -> int:
        return int(self._frames_pub.value)

    @property
    def last_render_ms(self) -> float:
        return float(self._last_render_ms.value)

    def start(self) -> None:
        self._proc.start()

    def submit_pose(self, qpos: np.ndarray, mocap_pos: np.ndarray, mocap_quat: np.ndarray) -> None:
        buf = np.frombuffer(self._pose_buf.get_obj(), dtype=np.float64)
        buf[: self.nq] = qpos
        if self.nmocap > 0:
            buf[self.nq : self.nq + 3 * self.nmocap] = mocap_pos.ravel()
            buf[self.nq + 3 * self.nmocap : self.nq + 7 * self.nmocap] = mocap_quat.ravel()
        # Stamp exact exposure moment BEFORE 40-80 ms offscreen RGB-D render so controller aligns with LIO history!
        self._pose_ts_ns.value = int(time.time_ns())
        self._pose_seq.value = int(self._pose_seq.value) + 1

    def stop(self) -> None:
        self._stop_evt.set()
        if self._proc.is_alive():
            self._proc.join(timeout=2.0)
        if self._proc.is_alive():
            self._proc.terminate()


def _c2_yaw_err_deg(q_cur_wxyz: np.ndarray, yaw_tgt_deg: float) -> float:
    w, x, y, z = [float(v) for v in q_cur_wxyz]
    yaw_cur = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    yaw_tgt = math.radians(float(yaw_tgt_deg))
    diff = ((yaw_cur - yaw_tgt + 0.5 * math.pi) % math.pi) - 0.5 * math.pi
    return abs(math.degrees(diff))


def _resolve_box_motion_folder() -> Optional[Path]:
    for cand in (
        _FUSION_ROOT / "data" / "CarryBoxUnified",
        _FUSION_ROOT / "data" / "OmniCarryBox",
        _FUSION_ROOT / "sim2real" / "assets" / "CarryBoxUnified",
    ):
        if (cand / "box_spec.json").is_file():
            return cand
    return None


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
    parser.add_argument("--box_pos", type=float, nargs=3, default=None, help="Optional box start XYZ override (m)")
    parser.add_argument("--target_pos", type=float, nargs=3, default=None, help="Optional target marker XYZ override (m)")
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
    parser.add_argument("--max_sec", type=float, default=0.0, help="Stop after N sim seconds (0=run until Ctrl+C)")
    parser.add_argument("--summary_json", type=str, default=None, help="Optional JSON path to dump ground-truth metrics")
    parser.add_argument("--no_stl", action="store_true", help="Force built-in CAD primitive robot geometry (ignore STL meshes)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    eff_preset = "rot90_clutter" if (args.clutter and args.preset == "rot90" and args.box_pos is None) else args.preset
    sc = dict(PRESET_SCENARIOS[eff_preset])
    if args.box_pos is not None:
        sc["box_pos"] = tuple(float(v) for v in args.box_pos)
    if args.target_pos is not None:
        sc["target_pos"] = tuple(float(v) for v in args.target_pos)

    xml_path, _spec, report = build_mujoco_scene_xml(
        "CarryBox",
        descriptions_dir=_FUSION_ROOT / "descriptions",
        motion_folder=_resolve_box_motion_folder(),
        clutter_sim=bool(args.clutter),
        fast_render=True,
        use_stl_robot=(not bool(args.no_stl)),
    )
    mj_model = mujoco.MjModel.from_xml_path(str(xml_path))
    mj_data = mujoco.MjData(mj_model)
    mujoco.mj_resetData(mj_model, mj_data)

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

    # Identify clutter geom IDs and verify target clearance at startup (`5.5`)
    clutter_gids = set()
    target_min_clutter_gap_m = 999.0
    for gid in range(mj_model.ngeom):
        gname = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
        if gname.startswith("clutter_"):
            clutter_gids.add(gid)
            c_xy = mj_data.geom_xpos[gid, :2]
            c_r = float(math.hypot(float(mj_model.geom_size[gid, 0]), float(mj_model.geom_size[gid, 1])))
            gap = float(np.linalg.norm(c_xy - np.array(sc["target_pos"][:2]))) - c_r - 0.17
            target_min_clutter_gap_m = min(target_min_clutter_gap_m, gap)

    transport = _LowLevelSimTransport(
        transport=args.transport,
        dds_domain_id=int(args.dds_domain_id),
        dds_interface=str(args.dds_interface),
        udp_host=str(args.udp_host),
        udp_lowstate_port=int(args.udp_lowstate_port),
        udp_lowcmd_port=int(args.udp_lowcmd_port),
    )
    lio_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    err_rpy = tuple(float(v) for v in args.calib_err_rpy_deg)
    shm_p = Path(args.shm_path)
    async_cam: Optional[_AsyncSimCameraRenderer] = None
    if not args.no_camera:
        async_cam = _AsyncSimCameraRenderer(
            xml_path=xml_path,
            nq=int(mj_model.nq),
            nmocap=int(mj_model.nmocap),
            width=int(args.render_width),
            height=int(args.render_height),
            shm_path=shm_p,
            noise_scale=float(args.noise_scale),
            calib_err_rpy_deg=err_rpy,
            seed=int(args.seed),
        )
        async_cam.start()
        time.sleep(0.15)  # Let isolated render process initialize before 500 Hz LowState timing begins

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
    print(
        "[VirtualG1] Started (%s | transport=%s | preset=%s | box=%s | target=%s | clutter=%s (tgt_gap=%.2fm) | shm=%s | cam_err_rpy=%s)"
        % (
            report["robot_geometry"],
            args.transport,
            eff_preset,
            sc["box_pos"],
            sc["target_pos"],
            args.clutter,
            target_min_clutter_gap_m if clutter_gids else 9.99,
            shm_p,
            err_rpy,
        ),
        flush=True,
    )

    step_idx = 0
    last_cmd_rx_t = 0.0
    got_any_cmd = False
    hoist_active = True
    min_pelvis_z = 9.0
    min_pelvis_z_active = 9.0
    max_obj_z = 0.0
    clutter_contacts = 0
    max_lowstate_dt_ms = 0.0
    rx_watchdog_latched = False
    rx_watchdog_latch_sim_t: Optional[float] = None
    rx_rejected_stale_kp_cmds = 0
    rx_post_latch_applied_nonzero_kp_steps = 0
    t_wall0 = time.perf_counter()
    last_ls_pub_t = t_wall0
    next_tick = t_wall0

    print("[VirtualG1] Virtual gantry hoist ACTIVE during startup/PRE_HANGING (auto-releases on closed-loop Tracker).", flush=True)

    # Publish initial `LowState` immediately BEFORE polling `LowCmd` so controller never waits for a circular handshake!
    transport.publish_lowstate(
        mj_data.qpos[sdk_qpos_adrs].copy(),
        mj_data.qvel[sdk_dof_adrs].copy(),
        mj_data.qpos[pel_q + 3 : pel_q + 7].copy(),
        mj_data.qvel[pel_v + 3 : pel_v + 6].copy(),
    )

    try:
        while True:
            if viewer is not None and not viewer.is_running():
                break
            sim_t = step_idx * sim_dt
            if args.max_sec > 0.0 and sim_t >= float(args.max_sec):
                break

            rx_cmds = transport.poll_lowcmd_all()
            now_m = time.monotonic()
            if rx_cmds:
                got_any_cmd = True
                if rx_watchdog_latched:
                    # Inspect EVERY arrived sample (prevents `KeepLast(1)` overwrite hiding stale `kp > 0` packets!)
                    for sample_cmd in rx_cmds:
                        if float(np.max(sample_cmd[1])) > 0.0:
                            rx_rejected_stale_kp_cmds += 1
                    cmd_queue.append((mj_data.qpos[sdk_qpos_adrs].copy(), np.zeros(29), damp_kd_sdk.copy()))
                else:
                    rx_cmd = rx_cmds[-1]
                    last_cmd_rx_t = now_m
                    cmd_queue.append(rx_cmd)
                    if hoist_active and float(np.max(rx_cmd[1])) > 10.0 and float(np.max(np.abs(rx_cmd[0] - default_q_sdk))) > 0.025:
                        hoist_active = False
                        print("[VirtualG1] Virtual gantry hoist RELEASED at t=%.2fs -> free-standing 500Hz physics!" % sim_t, flush=True)
            elif got_any_cmd and (now_m - last_cmd_rx_t) > 0.150:
                if (not hoist_active) and (not rx_watchdog_latched):
                    rx_watchdog_latched = True
                    rx_watchdog_latch_sim_t = float(sim_t)
                    damp_tuple = (mj_data.qpos[sdk_qpos_adrs].copy(), np.zeros(29), damp_kd_sdk.copy())
                    for _ in range(len(cmd_queue)):
                        cmd_queue.append(damp_tuple)
                else:
                    cmd_queue.append((mj_data.qpos[sdk_qpos_adrs].copy(), np.zeros(29), damp_kd_sdk.copy()))
            else:
                cmd_queue.append(cmd_queue[-1])

            q_cmd, kp_cmd, kd_cmd = cmd_queue[0]
            if rx_watchdog_latched and float(np.max(kp_cmd)) > 0.0:
                rx_post_latch_applied_nonzero_kp_steps += 1
            mj_model.actuator_gainprm[sdk_ctrl_ids, 0] = kp_cmd
            mj_model.actuator_biasprm[sdk_ctrl_ids, 1] = -kp_cmd
            mj_model.actuator_biasprm[sdk_ctrl_ids, 2] = -kd_cmd
            mj_data.ctrl[sdk_ctrl_ids] = q_cmd

            if hoist_active:
                mj_data.qpos[pel_q : pel_q + 3] = [0.0, 0.0, 0.76]
                mj_data.qpos[pel_q + 3 : pel_q + 7] = [1.0, 0.0, 0.0, 0.0]
                mj_data.qvel[pel_v : pel_v + 6] = 0.0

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

            # Publish 10 Hz Mid-360S / FAST-LIO2 T_W_torso over UDP 28510
            if step_idx % 50 == 1:
                tp = mj_data.xpos[torso_bid].copy()
                tR = mj_data.xmat[torso_bid].reshape(3, 3).copy()
                tq = rotmat_to_quat_np(tR)
                lio_pkt = struct.pack("<7d", tp[0], tp[1], tp[2], tq[0], tq[1], tq[2], tq[3])
                lio_sock.sendto(lio_pkt, (str(args.udp_host), int(args.lio_port)))

            # Submit non-blocking pose snapshot (< 0.01 ms) to isolated Gemini 335 render process (~20 Hz)
            if async_cam is not None and (step_idx % 25 == 1):
                async_cam.submit_pose(mj_data.qpos, mj_data.mocap_pos, mj_data.mocap_quat)

            if viewer is not None and (step_idx % 20 == 0):
                viewer.sync()

            if step_idx % 500 == 0:
                bxy = mj_data.qpos[obj_q : obj_q + 2]
                dist_cm = float(np.linalg.norm(bxy - np.array(sc["target_pos"][:2]))) * 100.0
                c2_deg = _c2_yaw_err_deg(mj_data.qpos[obj_q + 3 : obj_q + 7], float(sc["target_yaw_deg"]))
                cmd_age = (time.monotonic() - last_cmd_rx_t) * 1000.0 if got_any_cmd else -1.0
                cam_n = async_cam.frames_published if async_cam is not None else 0
                print(
                    "[VirtualG1] t=%.1fs | pelvis_z=%.3fm (act_min=%.3f) | box_z=%.3fm (max=%.3f) | tgt_err=%.1fcm c2=%.1fdeg | clutter=%d | cam=%d | max_ls_dt=%.1fms | cmd_age=%.0fms"
                    % (sim_t, pz, min_pelvis_z_active if min_pelvis_z_active < 8.0 else pz, oz, max_obj_z, dist_cm, c2_deg, clutter_contacts, cam_n, max_lowstate_dt_ms, cmd_age),
                    flush=True,
                )

            # Balanced 10 ms (5-substep / 100 Hz) real-time pacing aligned with 100 Hz LowState publish:
            # Publish fresh LowState IMMEDIATELY after 5 physics substeps (BEFORE sleeping ~8.5 ms), so:
            #  1) DDS serialization & RX-thread wakeups drop 80% vs 500 Hz on 4-core CPUs;
            #  2) Controller ONNX Tracker executes while bridge is asleep (minimal 4-core CPU overlap);
            #  3) Fresh LowCmd arrives during bridge sleep and is applied immediately upon wakeup!
            if step_idx % 5 == 0:
                q_meas = mj_data.qpos[sdk_qpos_adrs].copy()
                qd_meas = mj_data.qvel[sdk_dof_adrs].copy()
                imu_q = mj_data.qpos[pel_q + 3 : pel_q + 7].copy()
                imu_g = mj_data.qvel[pel_v + 3 : pel_v + 6].copy()
                if float(args.imu_gyro_noise) > 0.0:
                    imu_g = imu_g + rng.normal(0.0, float(args.imu_gyro_noise), size=3)
                transport.publish_lowstate(q_meas, qd_meas, imu_q, imu_g)
                t_pub = time.perf_counter()
                max_lowstate_dt_ms = max(max_lowstate_dt_ms, (t_pub - last_ls_pub_t) * 1000.0)
                last_ls_pub_t = t_pub
                next_tick += 5.0 * sim_dt
                rem = next_tick - time.perf_counter()
                if rem > 0.0:
                    time.sleep(rem)
                elif rem < -0.020:
                    next_tick = time.perf_counter()
    except KeyboardInterrupt:
        pass
    finally:
        bxy_f = mj_data.qpos[obj_q : obj_q + 2].copy()
        cam_n = async_cam.frames_published if async_cam is not None else 0
        cam_ms = async_cam.last_render_ms if async_cam is not None else 0.0
        summary = {
            "transport": args.transport,
            "preset": eff_preset,
            "clutter": bool(args.clutter),
            "sim_sec": round(step_idx * sim_dt, 3),
            "wall_sec": round(time.perf_counter() - t_wall0, 3),
            "got_any_cmd": bool(got_any_cmd),
            "min_pelvis_z_m": round(float(min_pelvis_z), 4),
            "min_pelvis_z_active_m": round(float(min_pelvis_z_active if min_pelvis_z_active < 8.0 else min_pelvis_z), 4),
            "max_obj_z_m": round(float(max_obj_z), 4),
            "final_box_pos_w": [round(float(v), 4) for v in mj_data.qpos[obj_q : obj_q + 3]],
            "final_target_xy_err_cm": round(float(np.linalg.norm(bxy_f - np.array(sc["target_pos"][:2]))) * 100.0, 2),
            "final_c2_yaw_err_deg": round(_c2_yaw_err_deg(mj_data.qpos[obj_q + 3 : obj_q + 7], float(sc["target_yaw_deg"])), 2),
            "clutter_contact_substeps": int(clutter_contacts),
            "target_min_clutter_gap_m": round(float(target_min_clutter_gap_m), 3) if clutter_gids else 9.99,
            "cam_frames_published": int(cam_n),
            "cam_last_render_ms": round(float(cam_ms), 2),
            "max_lowstate_dt_ms": round(float(max_lowstate_dt_ms), 2),
            "rx_watchdog_latched": bool(rx_watchdog_latched),
            "rx_watchdog_latch_sim_t": (None if rx_watchdog_latch_sim_t is None else round(float(rx_watchdog_latch_sim_t), 3)),
            "rx_rejected_stale_kp_cmds": int(rx_rejected_stale_kp_cmds),
            "rx_post_latch_applied_nonzero_kp_steps": int(rx_post_latch_applied_nonzero_kp_steps),
        }
        print("[VirtualG1] Summary:", json.dumps(summary), flush=True)
        if args.summary_json:
            sp = Path(args.summary_json)
            sp.parent.mkdir(parents=True, exist_ok=True)
            sp.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        if viewer is not None:
            viewer.close()
        if async_cam is not None:
            async_cam.stop()
        lio_sock.close()
        transport.close()


if __name__ == "__main__":
    main()
