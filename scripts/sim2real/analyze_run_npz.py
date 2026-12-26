"""Black-Box `run.npz` Analyzer & Markdown Report Generator for SUGAR G1 Sim2Sim / Sim2Real Runs.

Parses `logs/sim2real/session_*/run.npz` (and optional `sim_truth.json` from `virtual_g1_sim_bridge.py`),
computes timing/tracking/safety/chatter diagnostics, and prints a clean Markdown table ready to paste into
`docs/TEST_RESULTS_REPORT.md` for remote feedback & tuning.

Strictly Python 3.8.10 AST compatible (`INV-01`).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np


def analyze_run_npz(npz_path: Path, sim_truth_path: Optional[Path] = None) -> Dict[str, Any]:
    with np.load(str(npz_path), allow_pickle=False) as d:
        t_s = np.asarray(d["t_s"], dtype=np.float64)
        states = [str(s) for s in d["fsm_state"]]
        q_sdk = np.asarray(d["q_sdk"], dtype=np.float64)
        qd_sdk = np.asarray(d["qd_sdk"], dtype=np.float64)
        q_cmd = np.asarray(d["q_cmd_sdk"], dtype=np.float64)
        gdist = np.asarray(d["goal_dist_xy_m"], dtype=np.float64)
        contact = np.asarray(d["contact_intent"], dtype=np.float64)
        comp_ms = np.asarray(d["compute_ms"], dtype=np.float64)
        known_obs = np.asarray(d["known_obstacles"], dtype=np.int32)
        fault = str(d["fault_reason"].item()) if "fault_reason" in d else ""
        p_req = int(d["planner_req"].item()) if "planner_req" in d else 0
        p_del = int(d["planner_delivered"].item()) if "planner_delivered" in d else 0

    n = int(len(states))
    dur_s = float(t_s[-1] - t_s[0]) if n >= 2 else 0.0
    state_seq: List[str] = []
    for s in states:
        if not state_seq or state_seq[-1] != s:
            state_seq.append(s)

    # High-frequency ankle pitch jitter (SDK indices 4=L_ankle_pitch, 10=R_ankle_pitch)
    ank_hf_deg = 0.0
    if q_sdk.shape[0] >= 5 and q_sdk.shape[1] >= 11:
        ank = q_sdk[:, [4, 10]]
        dd = np.diff(ank, n=2, axis=0)
        ank_hf_deg = float(np.degrees(np.std(dd) / 2.0))

    track_err_rad = float(np.max(np.abs(q_cmd - q_sdk))) if n > 0 else 0.0
    max_qd = float(np.max(np.abs(qd_sdk))) if n > 0 else 0.0

    carry_mask = np.array([s == "CARRY_ACTIVE" for s in states], dtype=bool)
    min_gdist_cm = float(np.min(gdist[carry_mask]) * 100.0) if np.any(carry_mask) else -1.0

    rep: Dict[str, Any] = {
        "npz_path": str(npz_path),
        "steps": n,
        "duration_s": round(dur_s, 2),
        "state_sequence": state_seq,
        "final_state": (states[-1] if states else "EMPTY"),
        "fault_reason": fault,
        "compute_p50_ms": round(float(np.percentile(comp_ms, 50.0)), 3) if n > 0 else 0.0,
        "compute_p95_ms": round(float(np.percentile(comp_ms, 95.0)), 3) if n > 0 else 0.0,
        "compute_p99_ms": round(float(np.percentile(comp_ms, 99.0)), 3) if n > 0 else 0.0,
        "compute_max_ms": round(float(np.max(comp_ms)), 3) if n > 0 else 0.0,
        "planner_req": p_req,
        "planner_delivered": p_del,
        "max_joint_vel_rad_s": round(max_qd, 3),
        "max_q_track_err_rad": round(track_err_rad, 3),
        "ankle_hf_jitter_deg": round(ank_hf_deg, 3),
        "carry_steps": int(np.sum(carry_mask)),
        "max_contact_intent": round(float(np.max(contact)), 2) if n > 0 else 0.0,
        "min_carry_goal_dist_cm": round(min_gdist_cm, 2),
        "max_known_obstacles": int(np.max(known_obs)) if n > 0 else 0,
    }
    if sim_truth_path is not None and sim_truth_path.exists():
        rep["sim_truth"] = json.loads(sim_truth_path.read_text(encoding="utf-8"))
    return rep


def format_markdown(rep: Dict[str, Any]) -> str:
    lines = [
        "### Run Diagnostics (`%s`)" % Path(rep["npz_path"]).name,
        "",
        "| Metric | Value | Budget / Target |",
        "| :--- | :--- | :--- |",
        "| Steps / Duration | `%d` steps (`%.2f s`) | 50 Hz continuous |",
        "| State Sequence | `%s` | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SAFE_STAND` |",
        "| Fault / Exit Reason | `%s` | Empty or operator `o`/`L2+B` |",
        "| Loop Compute (`p50 / p99 / max`) | `%.2f / %.2f / %.2f ms` | `p99 < 14.0 ms` (`INV-11`) |",
        "| Async Planner (`req / delivered`) | `%d / %d` | Non-zero in `CARRY_ACTIVE` |",
        "| Max Joint Speed / Track Err | `%.2f rad/s` / `%.3f rad` | `< 28.0 rad/s` |",
        "| Ankle High-Freq Jitter | `%.3f deg` | `< 0.50 deg` (no chatter) |",
        "| Min Carry Goal Dist / Max Contact | `%.1f cm` / `%.2f` | `< 15 cm`, `contact ~ 1.0` |",
        "| Confirmed World Obstacles | `%d` | `0` (Stage A) / `>=1` (Stage B) |",
    ]
    md = "\n".join(lines) % (
        rep["steps"],
        rep["duration_s"],
        " -> ".join(rep["state_sequence"]),
        rep["fault_reason"] or "none",
        rep["compute_p50_ms"],
        rep["compute_p99_ms"],
        rep["compute_max_ms"],
        rep["planner_req"],
        rep["planner_delivered"],
        rep["max_joint_vel_rad_s"],
        rep["max_q_track_err_rad"],
        rep["ankle_hf_jitter_deg"],
        rep["min_carry_goal_dist_cm"],
        rep["max_contact_intent"],
        rep["max_known_obstacles"],
    )
    if "sim_truth" in rep:
        st = rep["sim_truth"]
        md += (
            "\n\n**Sim Truth**: `min_pelvis_z=%.3fm`, `max_obj_z=%.3fm`, `final_err=%.1fcm`, "
            "`c2_err=%.1fdeg`, `clutter_contacts=%d`\n"
            % (
                st.get("min_pelvis_z_m", -1.0),
                st.get("max_obj_z_m", -1.0),
                st.get("final_target_xy_err_cm", -1.0),
                st.get("final_c2_yaw_err_deg", -1.0),
                st.get("clutter_contact_substeps", 0),
            )
        )
    return md


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze deploy_g1_onboard run.npz and print Markdown diagnostics")
    parser.add_argument("npz_path", type=str, help="Path to run.npz")
    parser.add_argument("--sim_truth", type=str, default=None, help="Optional sim_truth.json from virtual_g1_sim_bridge.py")
    parser.add_argument("--json", action="store_true", help="Print JSON instead of Markdown")
    args = parser.parse_args()

    rep = analyze_run_npz(Path(args.npz_path), Path(args.sim_truth) if args.sim_truth else None)
    if args.json:
        print(json.dumps(rep, indent=2))
    else:
        print(format_markdown(rep))


if __name__ == "__main__":
    main()
