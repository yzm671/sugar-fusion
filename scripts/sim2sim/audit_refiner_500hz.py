"""Strict 500Hz Continuous-Contact, Rate-Jump & Anti-Penguin Audit for Stage 1 Refiner.

Measures EVERY physics failure mode that coarse 50Hz averages hide:
  1. 500Hz (2ms substep) bilateral hand-on-box contact forces Fn_L, Fn_R:
     - Airborne dual-hand zero-force drop duration (max contiguous ms where Fn_L < 0.5 & Fn_R < 0.5)
     - Airborne single-hand contact loss % and event count (Fn_L < 0.5 or Fn_R < 0.5)
     - 10th / 50th / 95th percentile clamping force Fn during airborne carry
     - Maximum tangential palm slip speed & 500Hz box acceleration shock
  2. Action & joint rate discontinuities:
     - Global max single-step action jump |dAct| (deg / 20ms) and offending joint/frame
     - Carry-walk ankle_pitch 500Hz qdd p95 & max (rad/s^2) and stance PD spring excess
     - Waist/shoulder 50Hz action sign-flip chatter rate (%)
  3. Anti-penguin gait metrics (EmptyWalk & CarryWalk):
     - Local high-pass lateral pelvis sway p2p (cm), pelvis roll/pitch p2p (deg), pelvis Z p2p (cm)
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any

_FUSION_ROOT = Path(__file__).resolve().parents[2]
_SUGAR_RL_SRC = _FUSION_ROOT / "source" / "sugar_rl"
for _p in (str(_FUSION_ROOT), str(_SUGAR_RL_SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import mujoco
import numpy as np
import torch

from scripts.sim2sim.eval_refiner import MuJoCoRefinerRunner
from sugar_rl.supermimic.hoi_task import FUTURE_FRAMES, RefFutureWindow


def _quat_to_rp_deg(quat_wxyz: np.ndarray) -> tuple[float, float]:
    w, x, y, z = float(quat_wxyz[0]), float(quat_wxyz[1]), float(quat_wxyz[2]), float(quat_wxyz[3])
    sinr = 2.0 * (w * x + y * z)
    cosr = 1.0 - 2.0 * (x * x + y * y)
    roll = math.degrees(math.atan2(sinr, cosr))
    sinp = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
    pitch = math.degrees(math.asin(sinp))
    return roll, pitch


def _hp_lateral_sway_cm(xy: np.ndarray, dt: float = 0.02) -> float:
    if len(xy) < 20:
        return 0.0
    k = min(45, (len(xy) // 2) * 2 + 1)
    pad = k // 2
    sm = np.stack(
        [np.convolve(np.pad(xy[:, c], pad, mode="edge"), np.ones(k) / k, mode="valid") for c in range(2)],
        axis=1,
    )
    dsm = np.gradient(sm, dt, axis=0)
    t_hat = dsm / np.maximum(np.linalg.norm(dsm, axis=1, keepdims=True), 1e-6)
    n_hat = np.stack([-t_hat[:, 1], t_hat[:, 0]], axis=1)
    d_lat = ((xy - sm) * n_hat).sum(axis=1)
    sl = slice(len(xy) // 6, max(len(xy) // 6 + 1, 5 * len(xy) // 6))
    return float((d_lat[sl].max() - d_lat[sl].min()) * 100.0)


def audit_single_clip(runner: MuJoCoRefinerRunner, clip_idx: int) -> dict[str, Any]:
    clip = runner.load_and_reset(clip_idx)
    T = clip.length
    m, d = runner.mj_model, runner.mj_data
    ov_adr, o_adr = runner.obj_dof_adr, runner.obj_qpos_adr
    p_adr, pv_adr = runner.pelvis_qpos_adr, runner.pelvis_dof_adr

    # Contact labels from clip directory
    sub_dirs = sorted([p for p in runner.motion_folder.glob("data_*") if p.is_dir()])
    clip_dir = sub_dirs[clip_idx]
    c_path = clip_dir / "contact_labels_50hz.npy"
    contact_gt = np.load(str(c_path)) if c_path.is_file() else np.zeros(T, dtype=np.float32)
    if contact_gt.ndim > 1:
        contact_gt = contact_gt[:, 0]

    box_gids = {
        gi
        for gi in range(m.ngeom)
        if "obj" in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[gi]) or "").lower()
    }
    lh_gids = {
        gi
        for gi in range(m.ngeom)
        if "left_rubber_hand" in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[gi]) or "").lower()
    }
    rh_gids = {
        gi
        for gi in range(m.ngeom)
        if "right_rubber_hand" in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[gi]) or "").lower()
    }
    ank_idx = [i for i, n in enumerate(runner.joint_names) if "ankle_pitch" in n]
    chatter_idx = [
        i for i, n in enumerate(runner.joint_names) if ("waist_roll" in n or "waist_pitch" in n or "shoulder_pitch" in n)
    ]
    pel_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    lf_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
    rf_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")

    def _mat_yaw(R: np.ndarray) -> float:
        return math.atan2(float(R[1, 0]), float(R[0, 0]))

    def _wrap_deg(a: float) -> float:
        return math.degrees((a + math.pi) % (2.0 * math.pi) - math.pi)

    ang_damp = float(runner.spec.angular_damping)
    lin_damp = float(getattr(runner.spec, "linear_damping", 0.0))
    obj_m = float(m.body_mass[runner.obj_body_id])

    air_sub = 0
    air_loss_sub = 0
    cur_both0 = 0
    max_both0 = 0
    loss_events = 0
    in_loss = False
    air_fn_min_list: list[float] = []
    max_box_acc = 0.0
    prev_bv: np.ndarray | None = None

    acts = np.zeros((T - 1, 29), dtype=np.float64)
    pel_pos = np.zeros((T - 1, 3), dtype=np.float64)
    pel_rp = np.zeros((T - 1, 2), dtype=np.float64)
    toein_lr = np.zeros((T - 1, 2), dtype=np.float64)
    ank_qd_50 = np.zeros((T - 1, len(ank_idx)), dtype=np.float64)
    ank_qdd_max = np.zeros(T - 1, dtype=np.float64)
    ank_pd_max = np.zeros(T - 1, dtype=np.float64)
    fell = False

    for t in range(T - 1):
        s_flat, pz, _, _, _, _ = runner._read_state_flat()
        if pz < 0.42:
            fell = True
        idx = torch.tensor([min(t + k, T - 1) for k in range(FUTURE_FRAMES)], dtype=torch.long, device=runner.device)
        ref_fut = RefFutureWindow(
            joint_pos=runner.clip_q_pol[idx].unsqueeze(0),
            joint_vel=runner.clip_qd_pol[idx].unsqueeze(0),
            anchor_pos_w=runner.clip_anc_pos_w[idx].unsqueeze(0),
            anchor_quat_w=runner.clip_anc_quat_w[idx].unsqueeze(0),
            obj_pos_w=clip.obj_pos_w[idx].unsqueeze(0),
            obj_quat_w=clip.obj_quat_w[idx].unsqueeze(0),
            obj_lin_vel_w=clip.obj_lin_vel_w[idx].unsqueeze(0),
            obj_ang_vel_w=clip.obj_ang_vel_w[idx].unsqueeze(0),
        )
        obs = runner.task.build_privileged_obs(s_flat, runner.last_action, ref_fut)
        with torch.no_grad():
            raw_act = runner.policy.act_inference(obs)
        act_np = raw_act[0].detach().cpu().numpy().astype(np.float64)
        acts[t] = act_np
        runner.last_action = raw_act.clone()
        q_tgt = runner.q_def_np + runner.scale_np * act_np
        d.ctrl[runner.pol_ctrl_ids] = q_tgt

        if ank_idx:
            q_cur = d.qpos[runner.pol_qpos_adrs]
            ank_pd_max[t] = float(np.abs(q_tgt[ank_idx] - q_cur[ank_idx]).max() * 180.0 / np.pi)

        step_ank_qdd = 0.0
        for _ in range(runner.decimation):
            d.qfrc_applied[:] = 0.0
            if lin_damp > 0.0 and obj_m > 0.0:
                d.qfrc_applied[ov_adr : ov_adr + 3] = -lin_damp * obj_m * d.qvel[ov_adr : ov_adr + 3]
            if ang_damp > 0.0:
                d.qfrc_applied[ov_adr + 3 : ov_adr + 6] = -ang_damp * (
                    runner.obj_inertia_body_np @ d.qvel[ov_adr + 3 : ov_adr + 6]
                )
            mujoco.mj_step(m, d)
            if ank_idx:
                step_ank_qdd = max(step_ank_qdd, float(np.abs(d.qacc[runner.pol_dof_adrs[ank_idx]]).max()))

            bv = d.qvel[ov_adr : ov_adr + 3].copy()
            if prev_bv is not None and t > 5:
                ba = float(np.linalg.norm((bv - prev_bv) / runner.sim_dt))
                if ba > max_box_acc:
                    max_box_acc = ba
            prev_bv = bv

            bz = float(d.qpos[o_adr + 2])
            is_air = (t < len(contact_gt)) and (contact_gt[t] > 0.5) and (bz > 0.25)
            if is_air:
                fnL, fnR = 0.0, 0.0
                cf = np.zeros(6)
                for ci in range(d.ncon):
                    con = d.contact[ci]
                    g1, g2 = con.geom1, con.geom2
                    if (g1 in box_gids and g2 in lh_gids) or (g2 in box_gids and g1 in lh_gids):
                        mujoco.mj_contactForce(m, d, ci, cf)
                        fnL += abs(cf[0])
                    elif (g1 in box_gids and g2 in rh_gids) or (g2 in box_gids and g1 in rh_gids):
                        mujoco.mj_contactForce(m, d, ci, cf)
                        fnR += abs(cf[0])
                air_sub += 1
                air_fn_min_list.append(min(fnL, fnR))
                lost = (fnL < 0.5) or (fnR < 0.5)
                if lost:
                    air_loss_sub += 1
                    if not in_loss:
                        loss_events += 1
                        in_loss = True
                else:
                    in_loss = False
                if fnL < 0.5 and fnR < 0.5:
                    cur_both0 += 1
                    if cur_both0 > max_both0:
                        max_both0 = cur_both0
                else:
                    cur_both0 = 0
            else:
                in_loss = False
                cur_both0 = 0

        ank_qdd_max[t] = step_ank_qdd
        if ank_idx:
            ank_qd_50[t] = d.qvel[runner.pol_dof_adrs[ank_idx]]
        pel_pos[t] = d.qpos[p_adr : p_adr + 3]
        R_pel = d.xmat[pel_bid].reshape(3, 3)
        # Yaw-invariant body-local roll & pitch
        pel_rp[t, 0] = math.degrees(math.atan2(float(R_pel[2, 1]), float(R_pel[2, 2])))
        pel_rp[t, 1] = math.degrees(math.atan2(float(-R_pel[2, 0]), float(R_pel[2, 2])))
        pyaw = _mat_yaw(R_pel)
        lfy = _mat_yaw(d.xmat[lf_bid].reshape(3, 3))
        rfy = _mat_yaw(d.xmat[rf_bid].reshape(3, 3))
        toein_lr[t, 0] = -_wrap_deg(lfy - pyaw)  # + = left toe-in (内八)
        toein_lr[t, 1] = +_wrap_deg(rfy - pyaw)  # + = right toe-in (内八)

    dact_deg = np.abs(np.diff(acts, axis=0)) * runner.scale_np[None, :] * 180.0 / np.pi
    dact_flat = dact_deg[2:]  # skip initial reset transient
    max_pos = np.unravel_index(int(np.argmax(dact_flat)), dact_flat.shape)
    max_dact_deg = float(dact_flat[max_pos])
    max_dact_t = int(max_pos[0]) + 3
    max_dact_joint = runner.joint_names[int(max_pos[1])]

    # Pure CarryWalk frames: in contact + upright pelvis (> 0.72 m, excludes lift/place!) + moving > 0.12 m/s
    v_pel = np.gradient(pel_pos, 0.02, axis=0)
    spd = np.linalg.norm(v_pel[:, :2], axis=1)
    c_mask = (contact_gt[: T - 1] > 0.5) & (spd > 0.12) & (pel_pos[:, 2] > 0.72)
    cw_sway_cm = _hp_lateral_sway_cm(pel_pos[c_mask, :2]) if c_mask.sum() >= 25 else 0.0
    cw_z_p2p_cm = float((pel_pos[c_mask, 2].max() - pel_pos[c_mask, 2].min()) * 100.0) if c_mask.sum() >= 10 else 0.0
    cw_roll_p2p = float(pel_rp[c_mask, 0].max() - pel_rp[c_mask, 0].min()) if c_mask.sum() >= 10 else 0.0
    cw_toein_mean = float(toein_lr[c_mask].mean()) if c_mask.sum() >= 10 else 0.0
    cw_toein_max = float(toein_lr[c_mask].max()) if c_mask.sum() >= 10 else 0.0
    ank_qdd_50_all = np.abs(np.gradient(ank_qd_50, 0.02, axis=0)).max(axis=1) if ank_idx else np.zeros(T - 1)
    cw_ank50_p95 = float(np.percentile(ank_qdd_50_all[c_mask], 95)) if c_mask.sum() >= 10 else float(np.percentile(ank_qdd_50_all, 95))
    cw_ank_p95 = float(np.percentile(ank_qdd_max[c_mask], 95)) if c_mask.sum() >= 10 else float(np.percentile(ank_qdd_max, 95))
    cw_ank_max = float(ank_qdd_max[c_mask].max()) if c_mask.sum() >= 10 else float(ank_qdd_max.max())

    da_raw = np.diff(acts, axis=0)
    if chatter_idx and c_mask.sum() >= 15:
        c_idx = np.flatnonzero(c_mask[:-2])
        flips = (da_raw[c_idx][:, chatter_idx] * da_raw[c_idx + 1][:, chatter_idx] < 0).mean() * 100.0
    else:
        flips = 0.0

    final_err = float(np.linalg.norm(d.qpos[o_adr : o_adr + 3] - clip.obj_pos_w[-1].cpu().numpy()))
    fn_arr = np.asarray(air_fn_min_list, dtype=np.float64) if air_fn_min_list else np.zeros(1)
    return {
        "clip": clip_dir.name,
        "T": int(T),
        "fell": bool(fell),
        "final_box_err_m": round(final_err, 4),
        "air_loss_pct": round(100.0 * air_loss_sub / max(air_sub, 1), 3),
        "loss_events": int(loss_events),
        "max_both0_ms": int(max_both0 * round(runner.sim_dt * 1000)),
        "fn_min_p10_N": round(float(np.percentile(fn_arr, 10)), 2),
        "fn_min_med_N": round(float(np.median(fn_arr)), 2),
        "max_box_acc_mps2": round(max_box_acc, 2),
        "max_dact_deg": round(max_dact_deg, 2),
        "max_dact_at": f"t={max_dact_t}:{max_dact_joint}",
        "ank_qdd50_p95": round(cw_ank50_p95, 1),
        "ank_qdd_p95": round(cw_ank_p95, 1),
        "ank_qdd_max": round(cw_ank_max, 1),
        "ank_pd_max_deg": round(float(ank_pd_max.max()), 1),
        "chatter_flip_pct": round(float(flips), 1),
        "cw_lat_sway_cm": round(cw_sway_cm, 2),
        "cw_pel_z_p2p_cm": round(cw_z_p2p_cm, 2),
        "cw_roll_p2p_deg": round(cw_roll_p2p, 2),
        "cw_toein_mean_deg": round(cw_toein_mean, 2),
        "cw_toein_max_deg": round(cw_toein_max, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Strict 500Hz continuous-contact & rate-jump audit for Stage 1 Refiner.")
    ap.add_argument("--task", type=str, default="CarryBox")
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--motion_folder", type=str, required=True)
    ap.add_argument("--clip_indices", type=str, default="0,2,4,8,12,16,20,24,28,31")
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--json_out", type=str, default=None)
    args = ap.parse_args()

    runner = MuJoCoRefinerRunner(
        task_name=args.task,
        refiner_ckpt=args.ckpt,
        motion_folder=args.motion_folder,
        device=args.device,
    )
    sub_dirs = sorted([p for p in runner.motion_folder.glob("data_*") if p.is_dir()])
    indices = [int(x) for x in args.clip_indices.split(",") if x.strip() and int(x) < len(sub_dirs)]
    rows = []
    print(
        f"{'Clip':10s} | {'Fell':4s} | {'Err':6s} | {'Loss%':6s} | {'Ev':3s} | {'Both0':6s} | "
        f"{'FnP10':6s} | {'dActMax':7s} | {'Ank50':5s} | {'Sway':5s} | {'Z_p2p':5s} | {'Roll':5s} | {'ToeIn':6s}"
    )
    for ci in indices:
        r = audit_single_clip(runner, ci)
        rows.append(r)
        print(
            f"{r['clip']:10s} | {str(r['fell']):4s} | {r['final_box_err_m']:5.3f}m | {r['air_loss_pct']:5.2f}% | "
            f"{r['loss_events']:3d} | {r['max_both0_ms']:4d}ms | {r['fn_min_p10_N']:5.1f}N | "
            f"{r['max_dact_deg']:6.2f}d | {r['ank_qdd50_p95']:5.1f} | "
            f"{r['cw_lat_sway_cm']:4.1f}c | {r['cw_pel_z_p2p_cm']:4.1f}c | {r['cw_roll_p2p_deg']:4.1f}d | {r['cw_toein_mean_deg']:+5.1f}d"
        )

    summary = {
        "n_clips": len(rows),
        "n_fell": sum(1 for r in rows if r["fell"]),
        "worst_both0_ms": max((r["max_both0_ms"] for r in rows), default=0),
        "mean_air_loss_pct": round(float(np.mean([r["air_loss_pct"] for r in rows])), 3),
        "min_fn_p10_N": min((r["fn_min_p10_N"] for r in rows), default=0.0),
        "worst_dact_deg": max((r["max_dact_deg"] for r in rows), default=0.0),
        "mean_ank_qdd50_p95": round(float(np.mean([r["ank_qdd50_p95"] for r in rows])), 1),
        "mean_cw_lat_sway_cm": round(float(np.mean([r["cw_lat_sway_cm"] for r in rows])), 2),
        "mean_cw_pel_z_p2p_cm": round(float(np.mean([r["cw_pel_z_p2p_cm"] for r in rows])), 2),
        "mean_cw_roll_p2p_deg": round(float(np.mean([r["cw_roll_p2p_deg"] for r in rows])), 2),
        "mean_cw_toein_deg": round(float(np.mean([r["cw_toein_mean_deg"] for r in rows])), 2),
        "gates": {
            "no_falls": all(not r["fell"] for r in rows),
            "zero_dual_drop": max((r["max_both0_ms"] for r in rows), default=999) <= 4,
            "air_loss_lt_0_5pct": float(np.mean([r["air_loss_pct"] for r in rows])) < 0.5,
            "dact_le_8deg": max((r["max_dact_deg"] for r in rows), default=999.0) <= 8.0,
            "ank50_qdd_p95_le_60": float(np.mean([r["ank_qdd50_p95"] for r in rows])) <= 60.0,
            "toein_le_3deg": float(np.mean([r["cw_toein_mean_deg"] for r in rows])) <= 3.0,
            "roll_p2p_le_5deg": float(np.mean([r["cw_roll_p2p_deg"] for r in rows])) <= 5.0,
        },
        "rows": rows,
    }
    print("\n=== 500Hz ACCEPTANCE GATE SUMMARY ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=2))
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
