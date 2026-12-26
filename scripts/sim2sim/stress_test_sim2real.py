"""Stage 1A Sim2Sim Real-Robot Degradation Stress Suite for Unitree G1 EDU + Gemini 335 + v3.5b.

Validates policy & perception robustness under realistic onboard hardware degradation BEFORE PC2 deployment:
  1. `r3_direct_bend_0.40kg`    : R3 zero-walk bend (0.48 m, +0.90 m relative target, 0.40 kg light box, 24ms+80ms delay)
  2. `open_rot90_real_delay`    : Open-space rot90 under 24ms action delay + 80ms async gen + 0.10 IMU + 1.2x depth + 40ms cam
  3. `open_rot90_worst120ms`    : Worst-case Orin NX 120ms (`6-step`) async planner delay (`INV-11`)
  4. `soft_hand_lowfric_0.40kg` : Soft low-friction passive rubber hands (`mu=0.70`, soft solimp) + 0.40 kg light box
  5. `tall_box_35cm_ood`        : Real-lab 35 cm tall box (`center_z=0.175 m`, +3.5 cm OOD vs 28 cm training prior, `RISK-01`)
  6. `clutter_rot90_real_delay` : Solid-collision clutter avoidance under full 24ms+80ms delay + 1.2x stereo IR noise
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import mujoco
import numpy as np
import torch

_FUSION_ROOT = Path(__file__).resolve().parents[2]
if str(_FUSION_ROOT) not in sys.path:
    sys.path.insert(0, str(_FUSION_ROOT))

from scripts.sim2sim.policy_runner import MuJoCoSim2SimRunner  # noqa: E402


def _q_yaw(deg: float) -> tuple[float, float, float, float]:
    r = math.radians(deg)
    return (math.cos(0.5 * r), 0.0, 0.0, math.sin(0.5 * r))


def _apply_soft_lowfric_hands(runner: MuJoCoSim2SimRunner, mu: float = 0.70) -> int:
    """Degrade rubber-hand collision friction & contact compliance in-memory to mimic soft hollow rubber fingers."""
    m = runner.mj_model
    n_mod = 0
    for gid in range(int(m.ngeom)):
        bid = int(m.geom_bodyid[gid])
        bname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
        if bname in ("left_rubber_hand", "right_rubber_hand") and int(m.geom_contype[gid]) > 0:
            m.geom_friction[gid] = np.array([float(mu), 0.015, 0.001], dtype=np.float64)
            m.geom_solref[gid] = np.array([0.024, 1.10], dtype=np.float64)
            m.geom_solimp[gid] = np.array([0.65, 0.92, 0.010, 0.5, 2.0], dtype=np.float64)
            n_mod += 1
    mujoco.mj_setConst(m, runner.mj_data)
    return n_mod


def _apply_tall_box_z_scale(runner: MuJoCoSim2SimRunner, target_height_m: float = 0.35) -> float:
    """Scale CarryBox collision & visual geometry vertically to `target_height_m` (e.g. 0.35m real lab box)."""
    m = runner.mj_model
    scale_z = float(target_height_m) / 0.28
    for gid in range(int(m.ngeom)):
        if int(m.geom_bodyid[gid]) == int(runner.obj_body_id):
            if int(m.geom_type[gid]) == int(mujoco.mjtGeom.mjGEOM_BOX):
                m.geom_size[gid, 2] *= scale_z
            elif int(m.geom_type[gid]) == int(mujoco.mjtGeom.mjGEOM_MESH):
                mid = int(m.geom_dataid[gid])
                if mid >= 0:
                    v_adr = int(m.mesh_vertadr[mid])
                    v_num = int(m.mesh_vertnum[mid])
                    m.mesh_vert[v_adr : v_adr + v_num, 2] *= scale_z
    mujoco.mj_setConst(m, runner.mj_data)
    return 0.5 * float(target_height_m)


def _compute_hf_jitter_deg(series_rad: list[float]) -> float:
    """High-pass (~>4 Hz at 50 Hz) RMS via second-difference filter to detect 6-7 Hz leg chatter (`ISS-05`)."""
    if len(series_rad) < 10:
        return 0.0
    arr = np.asarray(series_rad, dtype=np.float64)
    # Second finite difference `x[t] - 2*x[t-1] + x[t-2]` isolates high-frequency oscillation cleanly
    d2 = arr[2:] - 2.0 * arr[1:-1] + arr[:-2]
    return float(math.degrees(float(np.sqrt(np.mean(d2 * d2))) / 2.0))


def run_stress_case(
    name: str,
    *,
    tracker_ckpt: Path,
    generator_ckpt: Path,
    descriptions_dir: Path,
    obj_pos: tuple[float, float, float],
    obj_quat: tuple[float, float, float, float],
    target_pos: tuple[float, float, float],
    target_quat: tuple[float, float, float, float],
    max_steps: int = 3000,
    action_delay_ms: float = 24.0,
    gen_async_delay_steps: int = 4,
    cam_delay_steps: int = 2,
    depth_noise_scale: float = 1.2,
    imu_ang_vel_noise_std: float = 0.10,
    obj_mass_kg: float | None = 0.50,
    clutter_sim: bool = False,
    soft_hand_mu: float | None = None,
    tall_box_height_m: float | None = None,
    ddim_steps: int = 4,
    seed: int = 0,
) -> dict[str, Any]:
    runner = MuJoCoSim2SimRunner(
        task_name="CarryBox",
        mode="autonomous",
        tracker_ckpt=tracker_ckpt,
        generator_ckpt=generator_ckpt,
        descriptions_dir=descriptions_dir,
        device="cpu",
        canonicalize_box_c4=True,
        onboard_depth_sim=True,
        action_delay_ms=action_delay_ms,
        gen_async_delay_steps=gen_async_delay_steps,
        cam_delay_steps=cam_delay_steps,
        depth_noise_scale=depth_noise_scale,
        imu_ang_vel_noise_std=imu_ang_vel_noise_std,
        obj_mass_kg=obj_mass_kg,
        use_rgb_prior=True,
        clutter_sim=clutter_sim,
        ddim_steps=ddim_steps,
        crossfade_steps=8,
        generator_call_interval=24,
        fast_render=True,
        seed=seed,
    )
    if soft_hand_mu is not None:
        _apply_soft_lowfric_hands(runner, mu=soft_hand_mu)

    eff_obj_pos = obj_pos
    eff_tgt_pos = target_pos
    if tall_box_height_m is not None:
        cz = _apply_tall_box_z_scale(runner, target_height_m=tall_box_height_m)
        eff_obj_pos = (obj_pos[0], obj_pos[1], cz)
        eff_tgt_pos = (target_pos[0], target_pos[1], cz)

    # Locate left_ankle_pitch_joint qpos address directly from MuJoCo model for 6-7 Hz leg-chatter diagnostic
    ank_jid = mujoco.mj_name2id(runner.mj_model, mujoco.mjtObj.mjOBJ_JOINT, "left_ankle_pitch_joint")
    ank_qpos_adr = int(runner.mj_model.jnt_qposadr[ank_jid])
    ank_q_hist: list[float] = []

    runner.reset(
        custom_obj_pos=eff_obj_pos,
        custom_obj_quat=obj_quat,
        custom_target_pos=eff_tgt_pos,
        custom_target_quat=target_quat,
    )

    min_pz = 999.0
    max_obj_z = 0.0
    max_cmd_jump = 0.0
    first_contact = -1
    face_switches = 0
    prev_face = None
    t0 = time.perf_counter()
    info: dict[str, float] = {}

    for s in range(max_steps):
        info = runner.step()
        min_pz = min(min_pz, float(info["pelvis_z"]))
        max_obj_z = max(max_obj_z, float(info["obj_z"]))
        max_cmd_jump = max(max_cmd_jump, float(info["cmd_jump_rad"]))
        ank_q_hist.append(float(runner.mj_data.qpos[ank_qpos_adr]))
        if first_contact < 0 and int(info["clutter_contacts"]) > 0:
            first_contact = s + 1
        cur_face = runner._empty_grasp_face_k
        if cur_face is not None and prev_face is not None and cur_face != prev_face:
            face_switches += 1
        if cur_face is not None:
            prev_face = cur_face
        if float(info["is_latched"]) > 0.5:
            break

    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / max(1, s + 1)
    ank_hf_deg = _compute_hf_jitter_deg(ank_q_hist)
    latched = bool(float(info.get("is_latched", 0.0)) > 0.5)
    contacts = int(info.get("clutter_contacts", 0))
    pos_cm = float(info.get("goal_dist_xy_m", 9.99)) * 100.0
    c2_deg = float(info.get("goal_yaw_err_c2_deg", 99.9))
    passed = latched and (min_pz >= 0.38) and ((not clutter_sim) or contacts == 0)
    runner.close()

    res = {
        "name": name,
        "pass": passed,
        "steps": s + 1,
        "ms_per_step": round(elapsed_ms, 1),
        "latch": int(latched),
        "lifted": int(max_obj_z > eff_obj_pos[2] + 0.12),
        "max_obj_z_m": round(max_obj_z, 3),
        "min_pz_m": round(min_pz, 3),
        "contacts": contacts,
        "first_contact": first_contact,
        "pos_cm": round(pos_cm, 1),
        "c2_deg": round(c2_deg, 1),
        "max_cmd_jump_rad": round(max_cmd_jump, 3),
        "ankle_hf_rms_deg": round(ank_hf_deg, 2),
        "face_switches": face_switches,
    }
    print(
        f"  {'PASS' if passed else 'FAIL'} {name:26s} | end@{s+1:4d} ({elapsed_ms:4.1f}ms) "
        f"| lift={res['lifted']} latch={res['latch']} | min_pz={min_pz:.2f} | cont={contacts:5d} "
        f"| pos={pos_cm:5.1f}cm C2={c2_deg:4.1f}deg | ank_hf={ank_hf_deg:4.2f}deg jmp={max_cmd_jump:.2f} fsw={face_switches}",
        flush=True,
    )
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1A Sim2Sim Real-Robot Degradation Stress Suite")
    parser.add_argument("--cases", type=str, default="all", help="Comma-separated subset of case names or 'all'")
    parser.add_argument("--max_steps", type=int, default=3000)
    parser.add_argument("--ddim_steps", type=int, default=4)
    parser.add_argument("--json_out", type=str, default="")
    args = parser.parse_args()

    torch.set_num_threads(2)
    ckpt_dir = _FUSION_ROOT / "outputs" / "CarryBox_sm_v3_5_omni" / "ckpts"
    tracker_ckpt = ckpt_dir / "tracker.pt"
    generator_ckpt = ckpt_dir / "generator_54d_v3_5b_c2ori.ckpt"
    descriptions_dir = _FUSION_ROOT / "descriptions"

    suite: list[tuple[str, dict[str, Any]]] = [
        (
            "r3_direct_bend_0.40kg",
            dict(
                obj_pos=(0.48, 0.00, 0.14),
                obj_quat=_q_yaw(0.0),
                target_pos=(1.38, 0.00, 0.14),
                target_quat=_q_yaw(0.0),
                obj_mass_kg=0.40,
                action_delay_ms=24.0,
                gen_async_delay_steps=4,
                cam_delay_steps=2,
                depth_noise_scale=1.2,
                imu_ang_vel_noise_std=0.10,
                clutter_sim=False,
            ),
        ),
        (
            "open_rot90_real_delay",
            dict(
                obj_pos=(1.30, 0.45, 0.14),
                obj_quat=_q_yaw(90.0),
                target_pos=(2.45, 0.35, 0.14),
                target_quat=_q_yaw(0.0),
                obj_mass_kg=0.50,
                action_delay_ms=24.0,
                gen_async_delay_steps=4,
                cam_delay_steps=2,
                depth_noise_scale=1.2,
                imu_ang_vel_noise_std=0.10,
                clutter_sim=False,
            ),
        ),
        (
            "open_rot90_worst120ms",
            dict(
                obj_pos=(1.30, 0.45, 0.14),
                obj_quat=_q_yaw(90.0),
                target_pos=(2.45, 0.35, 0.14),
                target_quat=_q_yaw(0.0),
                obj_mass_kg=0.50,
                action_delay_ms=24.0,
                gen_async_delay_steps=6,
                cam_delay_steps=2,
                depth_noise_scale=1.2,
                imu_ang_vel_noise_std=0.10,
                clutter_sim=False,
            ),
        ),
        (
            "soft_hand_lowfric_0.40kg",
            dict(
                obj_pos=(1.10, 0.00, 0.14),
                obj_quat=_q_yaw(0.0),
                target_pos=(2.10, 0.00, 0.14),
                target_quat=_q_yaw(0.0),
                obj_mass_kg=0.40,
                soft_hand_mu=0.70,
                action_delay_ms=24.0,
                gen_async_delay_steps=4,
                cam_delay_steps=2,
                depth_noise_scale=1.2,
                imu_ang_vel_noise_std=0.10,
                clutter_sim=False,
            ),
        ),
        (
            "tall_box_35cm_ood",
            dict(
                obj_pos=(1.05, 0.00, 0.14),
                obj_quat=_q_yaw(0.0),
                target_pos=(2.05, 0.00, 0.14),
                target_quat=_q_yaw(0.0),
                obj_mass_kg=0.50,
                tall_box_height_m=0.35,
                action_delay_ms=24.0,
                gen_async_delay_steps=4,
                cam_delay_steps=2,
                depth_noise_scale=1.0,
                imu_ang_vel_noise_std=0.08,
                clutter_sim=False,
            ),
        ),
        (
            "clutter_rot90_real_delay",
            dict(
                obj_pos=(1.30, 0.45, 0.14),
                obj_quat=_q_yaw(90.0),
                target_pos=(2.45, 0.35, 0.14),
                target_quat=_q_yaw(0.0),
                obj_mass_kg=0.50,
                action_delay_ms=24.0,
                gen_async_delay_steps=4,
                cam_delay_steps=2,
                depth_noise_scale=1.2,
                imu_ang_vel_noise_std=0.10,
                clutter_sim=True,
            ),
        ),
    ]

    selected = None if args.cases == "all" else {c.strip() for c in args.cases.split(",") if c.strip()}
    print("=== Stage 1A: Sim2Sim Real-Robot Degradation Stress Suite ===", flush=True)
    results: list[dict[str, Any]] = []
    for cname, kw in suite:
        if selected is not None and cname not in selected:
            continue
        results.append(
            run_stress_case(
                cname,
                tracker_ckpt=tracker_ckpt,
                generator_ckpt=generator_ckpt,
                descriptions_dir=descriptions_dir,
                max_steps=args.max_steps,
                ddim_steps=args.ddim_steps,
                **kw,
            )
        )

    n_pass = sum(int(r["pass"]) for r in results)
    print(f"SUMMARY Stage 1A Stress Suite: {n_pass}/{len(results)} pass", flush=True)
    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
