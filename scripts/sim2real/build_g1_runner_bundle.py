"""Self-Verifying Onboard Deployment Bundle Builder (`INV-01 / INV-12 / ISS-13`).

Creates `fusion-g1-runner-v35b.tar.gz` containing all Python 3.8.10 verified onboard scripts,
configs, opset-16 ONNX models, regression unit tests, real UTC build timestamp (`REVISION.txt`),
and `SHA256SUMS` for every packaged file.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
from pathlib import Path
import subprocess
import sys
import tarfile
import time
from typing import List, Tuple

_FUSION_ROOT = Path(__file__).resolve().parents[2]


def _git_head_short(root: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "--short=12", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "unknown"


def collect_bundle_files(root: Path) -> List[Path]:
    """Return sorted relative file paths to include in the PC2 deployment bundle (`INV-12`)."""
    rels: List[str] = [
        "scripts/sim2real/__init__.py",
        "scripts/sim2real/gemini335_camera.py",
        "scripts/sim2real/kinematics_np.py",
        "scripts/sim2real/depth_box_perception.py",
        "scripts/sim2real/pose_fusion_fsm.py",
        "scripts/sim2real/safety_guard.py",
        "scripts/sim2real/obstacle_planner.py",
        "scripts/sim2real/export_onboard_onnx.py",
        "scripts/sim2real/policy_runtime.py",
        "scripts/sim2real/deploy_g1_onboard.py",
        "scripts/sim2real/analyze_run_npz.py",
        "scripts/sim2real/orin_check.py",
        "scripts/sim2real/build_g1_runner_bundle.py",
        "sim2real/configs/g1edu_u2_v6_v35b.yaml",
        "sim2real/models/v35b_onnx/tracker.onnx",
        "sim2real/models/v35b_onnx/tracker_meta.json",
        "sim2real/models/v35b_onnx/generator_obs_encoder.onnx",
        "sim2real/models/v35b_onnx/generator_denoiser.onnx",
        "sim2real/models/v35b_onnx/generator_meta.json",
        "tests/test_sim2real_deployment.py",
    ]
    out: List[Path] = []
    missing: List[str] = []
    for r in rels:
        p = root / r
        if not p.exists():
            missing.append(r)
        else:
            out.append(Path(r))
    if missing:
        raise FileNotFoundError("Missing required bundle files: %s" % missing)
    return out


def _build_run_real_sh() -> str:
    return """#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
PY="${FUSION_PY:-$HOME/fusion-venv/bin/python}"
CMD="${1:-preflight}"
shift || true

case "$CMD" in
  preflight)
    "$PY" "$ROOT/scripts/sim2real/orin_check.py" --mode preflight "$@"
    ;;
  check)
    "$PY" "$ROOT/scripts/sim2real/orin_check.py" --mode check "$@"
    ;;
  session)
    # Stage A default: open-space R1~R6 (`--move_xy 0.90 0 --manual_start`, press Enter->stand-lock, g->carry, o->damp)
    "$PY" "$ROOT/scripts/sim2real/deploy_g1_onboard.py" --move_xy 0.90 0 --manual_start "$@"
    ;;
  session-clutter)
    # Stage B: solid-clutter world-frame A* ESDF obstacle avoidance (manual 'g' start enabled by default)
    "$PY" "$ROOT/scripts/sim2real/deploy_g1_onboard.py" --move_xy 0.90 0 --enable_avoidance --manual_start "$@"
    ;;
  *)
    echo "Usage: bash run_real.sh {preflight|check|session|session-clutter} [extra args...]"
    exit 2
    ;;
esac
"""


def build_bundle(out_dir: Path, *, root: Path = _FUSION_ROOT) -> Tuple[Path, str, int]:
    """Verify Py3.8 AST, generate `REVISION.txt` + `SHA256SUMS`, and archive `fusion-g1-runner-v35b.tar.gz`."""
    rels = collect_bundle_files(root)

    # Gate 1: Enforce Python 3.8.10 AST compatibility on every packaged `.py` file (`INV-01`)
    for rel in rels:
        if rel.suffix == ".py":
            src = (root / rel).read_text(encoding="utf-8")
            ast.parse(src, filename=str(rel), feature_version=(3, 8))

    out_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = out_dir / "fusion-g1-runner-v35b.tar.gz"
    now_unix = time.time()
    now_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now_unix))
    git_rev = _git_head_short(root)

    rev_content = (
        "bundle=fusion-g1-runner-v35b\n"
        "git_head=%s\n"
        "build_utc=%s\n"
        "build_unix_sec=%.2f\n"
        "python_target=3.8.10\n"
        "trt_target=8.5.2.2\n"
    ) % (git_rev, now_utc, now_unix)
    run_real_bytes = _build_run_real_sh().encode("utf-8")
    rev_bytes = rev_content.encode("utf-8")

    sha_lines: List[str] = []
    for rel in rels:
        digest = hashlib.sha256((root / rel).read_bytes()).hexdigest()
        sha_lines.append("%s  %s" % (digest, rel.as_posix()))
    sha_lines.append("%s  run_real.sh" % hashlib.sha256(run_real_bytes).hexdigest())
    sha_lines.append("%s  REVISION.txt" % hashlib.sha256(rev_bytes).hexdigest())
    sha_bytes = ("\n".join(sha_lines) + "\n").encode("utf-8")

    prefix = "fusion-g1-runner"
    with tarfile.open(str(bundle_path), "w:gz") as tf:
        for rel in rels:
            fp = root / rel
            ti = tf.gettarinfo(str(fp), arcname="%s/%s" % (prefix, rel.as_posix()))
            ti.mtime = int(now_unix)
            with fp.open("rb") as fh:
                tf.addfile(ti, fh)
        for name, raw, mode in (
            ("run_real.sh", run_real_bytes, 0o755),
            ("REVISION.txt", rev_bytes, 0o644),
            ("SHA256SUMS", sha_bytes, 0o644),
        ):
            import io

            ti = tarfile.TarInfo(name="%s/%s" % (prefix, name))
            ti.size = len(raw)
            ti.mtime = int(now_unix)
            ti.mode = mode
            tf.addfile(ti, io.BytesIO(raw))

    bundle_sha = hashlib.sha256(bundle_path.read_bytes()).hexdigest()
    return bundle_path, bundle_sha, len(rels) + 3


def main() -> None:
    parser = argparse.ArgumentParser(description="Build self-verifying PC2 G1 deployment bundle")
    parser.add_argument("--out_dir", type=str, default=str(_FUSION_ROOT / "sim2real" / "dist"))
    args = parser.parse_args()
    bundle_path, sha, n_files = build_bundle(Path(args.out_dir))
    size_mb = bundle_path.stat().st_size / (1024.0 * 1024.0)
    print(
        "[BUNDLE OK] %s | %d files | %.2f MiB | SHA256=%s" % (bundle_path, n_files, size_mb, sha),
        flush=True,
    )


if __name__ == "__main__":
    main()
