"""500 Hz MuJoCo Sim2Sim Generalization Acceptance Suite for CarryBox v3.5.

Evaluates 4 stress suites matching the v3.5 acceptance matrix:
  1. `baseline` (10 cases): straight/mild carry -> target: 100% pass, 0 falls, err < 8 cm
  2. `rotated_start` (16 cases): initial lateral shift + arbitrary box yaw {0, +-45, +-90, +-135, 180 deg}
  3. `four_quadrant_roundtrip` (16 cases): post-placement far relocation (1.5-2.0m) across all 4 quadrants + random yaw
  4. `mid_approach_shift` (8 cases): dynamic 35-50 cm slide + 45 deg spin mid-approach (t=1.6-2.4s)
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from scripts.sim2sim.policy_runner import MuJoCoSim2SimRunner


def _yaw_quat(deg: float) -> tuple[float, float, float, float]:
    r = math.radians(deg)
    return (math.cos(0.5 * r), 0.0, 0.0, math.sin(0.5 * r))


def _quat_yaw_deg(q: np.ndarray) -> float:
    return math.degrees(math.atan2(2.0 * (q[0] * q[3] + q[1] * q[2]), 1.0 - 2.0 * (q[2] ** 2 + q[3] ** 2)))


def _smoothstep(u: float) -> float:
    u = max(0.0, min(1.0, u))
    return u * u * (3.0 - 2.0 * u)


def _bezier2(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, u: float) -> np.ndarray:
    return ((1.0 - u) ** 2) * p0 + 2.0 * (1.0 - u) * u * p1 + (u ** 2) * p2


def build_eval_suites() -> dict[str, list[dict[str, Any]]]:
    suites: dict[str, list[dict[str, Any]]] = {
        "baseline": [],
        "rotated_start": [],
        "four_quadrant_roundtrip": [],
        "mid_approach_shift": [],
    }

    # 1. Baseline (10 cases)
    for i, (by0, ty, tyaw) in enumerate(
        [
            (0.0, 0.0, 0.0),
            (0.25, 0.30, 10.0),
            (-0.25, -0.30, -10.0),
            (0.15, -0.35, -18.0),
            (-0.15, 0.35, 18.0),
            (0.35, 0.50, 22.0),
            (-0.35, -0.50, -22.0),
            (0.0, 0.40, 15.0),
            (0.0, -0.40, -15.0),
            (0.20, 0.0, 0.0),
        ]
    ):
        suites["baseline"].append(
            dict(
                name=f"base_{i:02d}",
                obj0=(1.25, by0),
                obj0_yaw=0.0,
                tgt=(2.45, ty),
                tgt_yaw=tyaw,
                seed=i % 3,
                max_steps=1600,
            )
        )

    # 2. Rotated start + initial lateral shift (16 cases covering 0..360 deg!)
    yaws = [0.0, 45.0, -45.0, 90.0, -90.0, 135.0, -135.0, 180.0]
    for side_idx, shift_y in enumerate((+0.45, -0.45)):
        for y_idx, b_yaw in enumerate(yaws):
            suites["rotated_start"].append(
                dict(
                    name=f"rot_s{side_idx}_y{int(b_yaw):+04d}",
                    obj0=(1.30, -0.15 * (1 if shift_y > 0 else -1)),
                    obj0_yaw=0.0,
                    s1_start=20,
                    s1_end=60,
                    obj1=(1.30, shift_y),
                    obj1_yaw=b_yaw,
                    tgt=(2.50, 0.30 if shift_y > 0 else -0.30),
                    tgt_yaw=0.0,
                    seed=(side_idx + y_idx) % 2,
                    max_steps=2000,
                )
            )

    # 3. Four-quadrant post-placement far relocation round-trip (16 cases: 4 quadrants x 4 yaw/dist combos)
    quad_specs = [
        # (tag, far_dx, far_dy, ctrl_dx, ctrl_dy, far_yaw)
        ("FL_0", 0.35, +1.60, 0.85, +0.75, 85.0),
        ("FL_1", 0.65, +1.55, 0.95, +0.70, 0.0),
        ("FL_2", 0.15, +1.75, 0.80, +0.85, -45.0),
        ("FL_3", 0.90, +1.45, 1.05, +0.60, 135.0),
        ("FR_0", 0.35, -1.60, 0.85, -0.75, -85.0),
        ("FR_1", 0.65, -1.55, 0.95, -0.70, 0.0),
        ("FR_2", 0.15, -1.75, 0.80, -0.85, 45.0),
        ("FR_3", 0.90, -1.45, 1.05, -0.60, -135.0),
        ("BL_0", -1.15, +1.25, 0.55, +1.15, 150.0),
        ("BL_1", -1.40, +1.00, 0.45, +1.10, 90.0),
        ("BL_2", -0.85, +1.45, 0.65, +1.15, 45.0),
        ("BL_3", -1.55, +0.75, 0.40, +1.05, -30.0),
        ("BR_0", -1.15, -1.25, 0.55, -1.15, -150.0),
        ("BR_1", -1.40, -1.00, 0.45, -1.10, -90.0),
        ("BR_2", -0.85, -1.45, 0.65, -1.15, -45.0),
        ("BR_3", -1.55, -0.75, 0.40, -1.05, 30.0),
    ]
    for q_i, (qtag, fdx, fdy, cdx, cdy, fyaw) in enumerate(quad_specs):
        tx, ty = 2.45, 0.0
        suites["four_quadrant_roundtrip"].append(
            dict(
                name=f"rt_{qtag}",
                obj0=(1.25, 0.0),
                obj0_yaw=0.0,
                tgt=(tx, ty),
                tgt_yaw=0.0,
                roundtrip=True,
                ctrl=(tx + cdx, ty + cdy),
                far=(tx + fdx, ty + fdy),
                far_yaw=fyaw,
                seed=q_i % 2,
                max_steps=3400,
            )
        )

    # 4. Mid-approach dynamic box shift + 45 deg spin (8 cases)
    for m_i, (dy, spin) in enumerate(
        [
            (+0.40, 45.0),
            (-0.40, -45.0),
            (+0.50, -45.0),
            (-0.50, 45.0),
            (+0.35, 90.0),
            (-0.35, -90.0),
            (+0.45, 135.0),
            (-0.45, -135.0),
        ]
    ):
        suites["mid_approach_shift"].append(
            dict(
                name=f"mid_{m_i:02d}",
                obj0=(1.40, 0.0),
                obj0_yaw=0.0,
                s1_start=80,
                s1_end=120,
                obj1=(1.40, dy),
                obj1_yaw=spin,
                tgt=(2.55, 0.25 if dy > 0 else -0.25),
                tgt_yaw=0.0,
                seed=m_i % 2,
                max_steps=2100,
            )
        )

    return suites


def run_case(runner: MuJoCoSim2SimRunner, cfg: dict[str, Any]) -> dict[str, Any]:
    rest_z = float(runner.rest_obj_z)
    o_adr, ov_adr = runner.obj_qpos_adr, runner.obj_dof_adr

    obj0 = np.array([cfg["obj0"][0], cfg["obj0"][1], rest_z], dtype=np.float64)
    tgt = np.array([cfg["tgt"][0], cfg["tgt"][1], rest_z], dtype=np.float64)
    has_s1 = "s1_start" in cfg
    obj1 = np.array([cfg["obj1"][0], cfg["obj1"][1], rest_z], dtype=np.float64) if has_s1 else obj0
    is_rt = bool(cfg.get("roundtrip", False))
    far_xy = np.array([cfg["far"][0], cfg["far"][1], rest_z], dtype=np.float64) if is_rt else None
    ctrl_xy = np.array([cfg["ctrl"][0], cfg["ctrl"][1], rest_z], dtype=np.float64) if is_rt else None

    runner.reset(
        custom_obj_pos=tuple(obj0),
        custom_obj_quat=_yaw_quat(cfg["obj0_yaw"]),
        custom_target_pos=tuple(tgt),
        custom_target_quat=_yaw_quat(cfg["tgt_yaw"]),
        seed=int(cfg["seed"]),
    )

    fell = False
    min_pz = 9.0
    r1_s, r1_err = -1, 999.0
    s2_start, s2_end = -1, -1
    s2_from_pos, s2_from_q = None, None
    r2_lifted = False
    r2_s, r2_err = -1, 999.0
    max_steps = int(cfg["max_steps"])

    for s in range(max_steps):
        if has_s1 and cfg["s1_start"] <= s <= cfg["s1_end"]:
            u = _smoothstep((s - cfg["s1_start"]) / float(max(1, cfg["s1_end"] - cfg["s1_start"])))
            runner.mj_data.qpos[o_adr : o_adr + 3] = (1.0 - u) * obj0 + u * obj1
            dy1 = ((cfg["obj1_yaw"] - cfg["obj0_yaw"] + 180.0) % 360.0) - 180.0
            runner.mj_data.qpos[o_adr + 3 : o_adr + 7] = _yaw_quat(cfg["obj0_yaw"] + u * dy1)
            runner.mj_data.qvel[ov_adr : ov_adr + 6] = 0.0

        if is_rt and s2_start > 0 and s == s2_start - 1:
            s2_from_pos = runner.mj_data.qpos[o_adr : o_adr + 3].copy()
            s2_from_pos[2] = rest_z
            s2_from_q = runner.mj_data.qpos[o_adr + 3 : o_adr + 7].copy()
        if is_rt and s2_start > 0 and s2_start <= s <= s2_end:
            u = _smoothstep((s - s2_start) / float(max(1, s2_end - s2_start)))
            runner.mj_data.qpos[o_adr : o_adr + 3] = _bezier2(s2_from_pos, ctrl_xy, far_xy, u)
            y0 = _quat_yaw_deg(s2_from_q)
            dy2 = ((cfg["far_yaw"] - y0 + 180.0) % 360.0) - 180.0
            runner.mj_data.qpos[o_adr + 3 : o_adr + 7] = _yaw_quat(y0 + u * dy2)
            runner.mj_data.qvel[ov_adr : ov_adr + 6] = 0.0

        info = runner.step()
        min_pz = min(min_pz, info["pelvis_z"])
        if info["pelvis_z"] < 0.35:
            fell = True
            break

        if r1_s < 0 and info["is_latched"] > 0.5:
            r1_s = s + 1
            r1_err = info["goal_dist_xy_m"]
            if not is_rt:
                break
            s2_start = r1_s + 60
            s2_end = s2_start + 65

        if is_rt and s2_end > 0 and s > s2_end + 20:
            if info["obj_z"] > rest_z + 0.35:
                r2_lifted = True
            if r2_lifted and r2_s < 0 and info["is_latched"] > 0.5:
                r2_s = s + 1
                r2_err = info["goal_dist_xy_m"]
                break

    if is_rt:
        passed = (not fell) and (r1_s > 0) and (r2_s > 0) and (r1_err < 0.20) and (r2_err < 0.20)
    else:
        passed = (not fell) and (r1_s > 0) and (r1_err < 0.20)

    return dict(
        name=cfg["name"],
        passed=passed,
        fell=fell,
        min_pz=round(min_pz, 3),
        r1_t=round(r1_s * 0.02, 2) if r1_s > 0 else -1.0,
        r1_err_cm=round(r1_err * 100.0, 2) if r1_s > 0 else -1.0,
        r2_lifted=r2_lifted,
        r2_t=round(r2_s * 0.02, 2) if r2_s > 0 else -1.0,
        r2_err_cm=round(r2_err * 100.0, 2) if r2_s > 0 else -1.0,
    )


def main() -> None:
    torch.set_num_threads(4)
    p = argparse.ArgumentParser(description="500 Hz MuJoCo Sim2Sim Generalization Acceptance Suite for CarryBox v3.5.")
    p.add_argument("--tracker_ckpt", type=str, required=True)
    p.add_argument("--generator_ckpt", type=str, required=True)
    p.add_argument(
        "--suite",
        type=str,
        default="all",
        choices=["all", "baseline", "rotated_start", "four_quadrant_roundtrip", "mid_approach_shift"],
    )
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--fast_render", action="store_true", default=False)
    p.add_argument("--json_out", type=str, default=None)
    args = p.parse_args()

    runner = MuJoCoSim2SimRunner(
        task_name="CarryBox",
        tracker_ckpt=args.tracker_ckpt,
        mode="autonomous",
        generator_ckpt=args.generator_ckpt,
        descriptions_dir="descriptions",
        device=args.device,
        seed=0,
        fast_render=bool(args.fast_render),
        canonicalize_box_upright=True,
        guard_tracker_empty_obj_pos=True,
    )

    all_suites = build_eval_suites()
    target_names = list(all_suites.keys()) if args.suite == "all" else [args.suite]

    t0 = time.perf_counter()
    report: dict[str, Any] = {
        "tracker_ckpt": args.tracker_ckpt,
        "generator_ckpt": args.generator_ckpt,
        "suites": {},
    }

    for sname in target_names:
        cases = all_suites[sname]
        print(f"\n=== Suite: {sname} ({len(cases)} cases) ===", flush=True)
        results = []
        for cfg in cases:
            res = run_case(runner, cfg)
            results.append(res)
            tag = "PASS" if res["passed"] else ("FALL" if res["fell"] else "FAIL")
            if cfg.get("roundtrip"):
                print(
                    f"  [{tag}] {res['name']:12s} | R1={res['r1_err_cm']:5.1f}cm@{res['r1_t']:4.1f}s | "
                    f"R2={res['r2_err_cm']:5.1f}cm@{res['r2_t']:4.1f}s | min_pz={res['min_pz']:.2f}",
                    flush=True,
                )
            else:
                print(
                    f"  [{tag}] {res['name']:18s} | R1={res['r1_err_cm']:5.1f}cm@{res['r1_t']:4.1f}s | min_pz={res['min_pz']:.2f}",
                    flush=True,
                )

        n_pass = sum(1 for r in results if r["passed"])
        n_fall = sum(1 for r in results if r["fell"])
        r1_errs = [r["r1_err_cm"] for r in results if r["r1_err_cm"] >= 0]
        r2_errs = [r["r2_err_cm"] for r in results if r["r2_err_cm"] >= 0]
        summary = dict(
            total=len(results),
            passed=n_pass,
            pass_rate=round(100.0 * n_pass / max(1, len(results)), 1),
            falls=n_fall,
            mean_r1_err_cm=round(float(np.mean(r1_errs)), 2) if r1_errs else -1.0,
            mean_r2_err_cm=round(float(np.mean(r2_errs)), 2) if r2_errs else -1.0,
            cases=results,
        )
        report["suites"][sname] = summary
        print(
            f"--> [{sname}] PASS {n_pass}/{len(results)} ({summary['pass_rate']:.1f}%) | "
            f"FALLS={n_fall} | mean_R1={summary['mean_r1_err_cm']}cm | mean_R2={summary['mean_r2_err_cm']}cm",
            flush=True,
        )

    runner.close()
    report["wall_sec"] = round(time.perf_counter() - t0, 1)
    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nSaved report -> {out_p}")


if __name__ == "__main__":
    main()
