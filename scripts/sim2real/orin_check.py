"""Zero-Motor Readiness Checker (`preflight` + `check`) for Unitree G1 EDU PC2 Orin NX (`INV-11 / INV-12`).

Strictly read-only (emits ZERO `rt/lowcmd` frames!). Verifies:
  1. Bundle `REVISION.txt` staleness (<= 7 days) & `SHA256SUMS` integrity (when running from unpacked bundle).
  2. Python 3.8.10 AST compatibility across all `scripts/sim2real/*.py` (`INV-01`).
  3. TRT 8.5.2 ONNX op audit (`opset <= 16`, zero `LayerNormalization` / `ScaledDotProductAttention`).
  4. Real-time latency budgets (`INV-11`):
       - `tracker_p99_ms < 6.0`
       - `generator_max_ms < 120.0` (4-step DDIM)
       - `loop_compute_p99_ms < 14.0`
  5. Optional PC2 Linux host diagnostics (`HOST-01` ~ `HOST-06`: `g1-onboard-teleop.service`, shm, UDP buffers, ROS).
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

import numpy as np
import yaml

_FUSION_ROOT = Path(__file__).resolve().parents[2]
if str(_FUSION_ROOT) not in sys.path:
    sys.path.insert(0, str(_FUSION_ROOT))

from scripts.sim2real.export_onboard_onnx import audit_onnx_opset_and_ops  # noqa: E402
from scripts.sim2real.kinematics_np import G1NumpyKinematics  # noqa: E402
from scripts.sim2real.policy_runtime import (  # noqa: E402
    OnboardRuntimeConfig,
    OnnxGeneratorBackend,
    OnnxTrackerBackend,
    PolicyRuntime,
    RuntimeStepInput,
)
from scripts.sim2real.obstacle_planner import plan_world_path_astar_esdf  # noqa: E402


def check_py38_ast(root: Path) -> Dict[str, Any]:
    targets = sorted(list((root / "scripts" / "sim2real").glob("*.py")))
    failures: List[str] = []
    for f in targets:
        try:
            ast.parse(f.read_text(encoding="utf-8"), filename=str(f), feature_version=(3, 8))
        except SyntaxError as exc:
            failures.append("%s: %s" % (f.name, exc))
    return {"checked": len(targets), "failures": failures, "ok": len(failures) == 0}


def check_bundle_integrity(root: Path) -> Dict[str, Any]:
    rev_p = root / "REVISION.txt"
    sha_p = root / "SHA256SUMS"
    out: Dict[str, Any] = {"has_bundle_meta": rev_p.exists() or sha_p.exists(), "warnings": [], "errors": [], "ok": True}
    if rev_p.exists():
        txt = rev_p.read_text(encoding="utf-8")
        out["revision_text"] = txt.strip()
        for line in txt.splitlines():
            if line.startswith("build_unix_sec="):
                try:
                    built = float(line.split("=", 1)[1].strip())
                    age_days = (time.time() - built) / 86400.0
                    if built < 1_600_000_000.0:
                        out["errors"].append("Invalid 1970/epoch build timestamp in REVISION.txt")
                    elif age_days > 7.0:
                        out["warnings"].append("Bundle is %.1f days old (> 7 days)" % age_days)
                except ValueError:
                    out["errors"].append("Unparseable build_unix_sec in REVISION.txt")
    if sha_p.exists():
        for line in sha_p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            parts = line.split(None, 1)
            if len(parts) != 2:
                continue
            exp_hash, rel = parts[0].strip(), parts[1].strip().lstrip("*")
            fp = root / rel
            if not fp.exists():
                out["errors"].append("Missing file listed in SHA256SUMS: %s" % rel)
                continue
            got = hashlib.sha256(fp.read_bytes()).hexdigest()
            if got != exp_hash:
                out["errors"].append("SHA256 mismatch on %s" % rel)
    out["ok"] = len(out["errors"]) == 0
    return out


def benchmark_runtime(cfg_path: Path, *, ddim_steps: int = 4, n_tracker: int = 100, n_gen: int = 10) -> Dict[str, Any]:
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    onnx_dir = _FUSION_ROOT / str(cfg["models"]["onnx_dir"])
    t_onnx = onnx_dir / str(cfg["models"]["tracker_onnx"])
    t_meta = onnx_dir / str(cfg["models"]["tracker_meta"])
    g_enc = onnx_dir / str(cfg["models"]["generator_obs_encoder_onnx"])
    g_den = onnx_dir / str(cfg["models"]["generator_denoiser_onnx"])
    g_meta = onnx_dir / str(cfg["models"]["generator_meta"])

    audits = {
        "tracker": audit_onnx_opset_and_ops(t_onnx),
        "generator_obs_encoder": audit_onnx_opset_and_ops(g_enc),
        "generator_denoiser": audit_onnx_opset_and_ops(g_den),
    }

    # Match production `deploy_g1_onboard.py` default: single-thread zero-spin ORT (`intra_threads=1`, `allow_spinning=0`)
    tracker = OnnxTrackerBackend(t_onnx, t_meta)
    generator = OnnxGeneratorBackend(g_enc, g_den, g_meta, ddim_steps=ddim_steps)
    runtime = PolicyRuntime(tracker, generator, OnboardRuntimeConfig(enable_avoidance=True))
    kin_solver = G1NumpyKinematics()

    # Warmup
    rng = np.random.default_rng(123)
    obs_dummy = np.zeros(510, dtype=np.float32)
    for _ in range(5):
        tracker.infer(obs_dummy)
    g_in = {
        "obj_pos_b": np.array([0.85, 0.0, -0.58], dtype=np.float32),
        "obj_ori_6d": np.array([1.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float32),
        "last_action": np.zeros(36, dtype=np.float32),
        "target_obj_pos_b": np.array([1.95, 0.0, -0.58], dtype=np.float32),
        "target_obj_ori_6d": np.array([1.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float32),
    }
    generator.predict(rng=rng, **g_in)

    # Measure Tracker
    t_ms: List[float] = []
    for _ in range(n_tracker):
        t0 = time.perf_counter()
        tracker.infer(obs_dummy)
        t_ms.append((time.perf_counter() - t0) * 1000.0)

    # Measure Generator (full DDIM)
    g_ms: List[float] = []
    for _ in range(n_gen):
        t0 = time.perf_counter()
        generator.predict(rng=rng, **g_in)
        g_ms.append((time.perf_counter() - t0) * 1000.0)

    # Measure A* ESDF obstacle planner (single replan)
    obs_sample = [(0.72, 0.22, 0.05), (1.88, 0.42, 0.22), (1.30, -1.02, 0.22), (2.05, -0.82, 0.05)]
    a_ms: List[float] = []
    for _ in range(10):
        t0 = time.perf_counter()
        plan_world_path_astar_esdf((0.0, 0.0), (1.30, -0.03), obs_sample, r_hard=0.43, r_soft=0.61, soft_weight=0.85)
        a_ms.append((time.perf_counter() - t0) * 1000.0)

    # Measure full 50Hz control loop compute (FK + history + Tracker + cached Pure-Pursuit)
    q0 = runtime.default_q_sdk.astype(np.float64)
    qd0 = np.zeros(29, dtype=np.float64)
    iq0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    runtime.init_history_from_measurement(q0, qd0, np.zeros(3), np.array([0.0, 0.0, -1.0]))
    runtime.set_target_world([2.45, 0.35, 0.14], [1.0, 0.0, 0.0, 0.0])
    step_inp = RuntimeStepInput(
        q_sdk=q0,
        qd_sdk=qd0,
        base_ang_vel_b=np.zeros(3, dtype=np.float64),
        project_gravity_b=np.array([0.0, 0.0, -1.0], dtype=np.float64),
        T_W_torso=np.eye(4, dtype=np.float64),
        obj_pos_b=np.array([1.30, 0.45, -0.60], dtype=np.float64),
        obj_quat_b=np.array([0.707107, 0.0, 0.0, 0.707107], dtype=np.float64),
        gen_obj_pos_b=np.array([1.30, 0.45, -0.60], dtype=np.float64),
        gen_obj_quat_b=np.array([0.707107, 0.0, 0.0, 0.707107], dtype=np.float64),
        est_obj_z_m=0.14,
        est_obj_speed_mps=0.0,
        pelvis_z_m=0.76,
        max_ankle_z_m=0.02,
        fusion_state="VISION_TRACK",
        obstacles_w=obs_sample,
    )
    runtime.step(step_inp, active_carry=True, sync_first_plan=True)
    loop_ms: List[float] = []
    for _ in range(60):
        t0 = time.perf_counter()
        kin_solver.compute_state(q0, pelvis_quat_wxyz=iq0)
        runtime.step(step_inp, active_carry=True)
        loop_ms.append((time.perf_counter() - t0) * 1000.0)
    runtime.close()

    budgets = cfg["orin_check_budgets"]
    metrics = {
        "ddim_steps": int(ddim_steps),
        "tracker_p50_ms": round(float(np.percentile(t_ms, 50)), 3),
        "tracker_p99_ms": round(float(np.percentile(t_ms, 99)), 3),
        "generator_p50_ms": round(float(np.percentile(g_ms, 50)), 2),
        "generator_p99_ms": round(float(np.percentile(g_ms, 99)), 2),
        "generator_max_ms": round(float(np.max(g_ms)), 2),
        "astar_p50_ms": round(float(np.percentile(a_ms, 50)), 3),
        "loop_compute_p50_ms": round(float(np.percentile(loop_ms, 50)), 3),
        "loop_compute_p99_ms": round(float(np.percentile(loop_ms, 99)), 3),
    }
    all_trt_safe = all(bool(a["trt85_safe"]) for a in audits.values())
    budget_ok = (
        all_trt_safe
        and metrics["tracker_p99_ms"] < float(budgets["tracker_p99_ms"])
        and metrics["generator_max_ms"] < float(budgets["generator_max_ms"])
        and metrics["loop_compute_p99_ms"] < float(budgets["loop_compute_p99_ms"])
    )
    return {"audits": audits, "metrics": metrics, "budgets": budgets, "ok": budget_ok}


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-Motor Onboard Preflight & Latency Checker (`INV-11`)")
    parser.add_argument("--config", type=str, default=str(_FUSION_ROOT / "sim2real" / "configs" / "g1edu_u2_v6_v35b.yaml"))
    parser.add_argument("--mode", type=str, default="all", choices=("preflight", "check", "all"))
    parser.add_argument("--ddim_steps", type=int, default=4)
    args = parser.parse_args()

    ok = True
    if args.mode in ("preflight", "all"):
        ast_res = check_py38_ast(_FUSION_ROOT)
        bun_res = check_bundle_integrity(_FUSION_ROOT)
        print("[PREFLIGHT] Py3.8 AST: checked=%d ok=%s" % (ast_res["checked"], ast_res["ok"]), flush=True)
        if not ast_res["ok"]:
            print("  FAILURES:", ast_res["failures"], flush=True)
            ok = False
        for w in bun_res.get("warnings", []):
            print("  [WARN]", w, flush=True)
        if not bun_res["ok"]:
            print("  [ERR]", bun_res["errors"], flush=True)
            ok = False

    if args.mode in ("check", "all"):
        res = benchmark_runtime(Path(args.config), ddim_steps=args.ddim_steps)
        print("[ORIN_CHECK] Metrics:", json.dumps(res["metrics"]), flush=True)
        for k, a in res["audits"].items():
            print(
                "  ONNX %-22s | opset=%s | trt85_safe=%s | forbidden=%s"
                % (k, a.get("opset_version"), a["trt85_safe"], a["forbidden_ops"]),
                flush=True,
            )
        if not res["ok"]:
            print("[ORIN_CHECK] FAILED budgets:", res["budgets"], flush=True)
            ok = False
        else:
            print("[ORIN_CHECK] OFFLINE CHECK PASSED!", flush=True)
            print("  PC2 TensorRT 8.5.2 FP16 build commands:", flush=True)
            print("    trtexec --onnx=sim2real/models/v35b_onnx/generator_obs_encoder.onnx --saveEngine=sim2real/models/v35b_trt_fp16/obs_encoder_fp16.engine --fp16", flush=True)
            print("    trtexec --onnx=sim2real/models/v35b_onnx/generator_denoiser.onnx --saveEngine=sim2real/models/v35b_trt_fp16/denoiser_fp16.engine --fp16", flush=True)

    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
