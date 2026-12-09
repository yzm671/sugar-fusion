#!/usr/bin/env python3
"""Convert `SUGAR-main` `CarryBoxUnified` dataset into `fusion` (SuperMimic x SUGAR) format.

Performs exact, verified schema & physics alignment:
1. Joint order conversion: Unitree SDK 29-DoF (`left_knee` @ 3, `right_knee` @ 9)
   -> IsaacLab BFS 29-DoF (`left_knee` @ 9, `right_knee` @ 10).
2. Full 35-body URDF forward kinematics (`FastTreeKinematics` on `g1_29dof_rev_1_0_with_rubber_hand.urdf`)
   for `body_pos_w`, `body_quat_w`, `body_lin_vel_w`, `body_ang_vel_w`, cross-checked against
   the source 14 tracked bodies.
3. Exact box geometry & mass companion assets (`obj_aligned.obj`, `obj_aligned.usda`, `box_spec.json`)
   built from `CarryBoxUnified/box_spec.json` (`size_m` & `mass_kg`) so both Isaac Sim
   (`apply_dataset_box_spec`) and MuJoCo (`scene_builder.py`) load the exact box with zero mismatch.
4. Clean metadata completion (`fps=50`, `obj_scale=1.0`, `contact_labels_50hz.npy` bool, `clip_meta.json`).
5. Optional split filtering (`--splits train val` vs `--splits test`) so unseen test clips stay strictly held out.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import pickle
import shutil
import sys
import time

import numpy as np
import torch
import trimesh

_FUSION_ROOT = Path(__file__).resolve().parents[2]
_SUGAR_RL_SRC = _FUSION_ROOT / "source" / "sugar_rl"
for _p in (_FUSION_ROOT, _SUGAR_RL_SRC):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from scripts.sim2sim.scene_builder import G1_ISAACLAB_BFS_JOINT_NAMES  # noqa: E402
from scripts.sugar_rl.convert_omniretarget_to_sugar import (  # noqa: E402
    SUGAR_RAW_35_BODY_NAMES,
    _write_usda_convex_hull,
)
from sugar_rl.supermimic.urdf_kinematics import (  # noqa: E402
    FastTreeKinematics,
    G1_29DOF_SDK_JOINT_NAMES,
)

TRACKED_14_BODY_NAMES: tuple[str, ...] = (
    "pelvis",
    "left_hip_roll_link",
    "left_knee_link",
    "left_ankle_roll_link",
    "right_hip_roll_link",
    "right_knee_link",
    "right_ankle_roll_link",
    "torso_link",
    "left_shoulder_roll_link",
    "left_elbow_link",
    "left_wrist_yaw_link",
    "right_shoulder_roll_link",
    "right_elbow_link",
    "right_wrist_yaw_link",
)


def _export_box_assets(src_box_spec: dict, out_root: Path, dataset_tag: str) -> None:
    size_xyz = np.asarray(src_box_spec.get("size_m", [0.34, 0.30, 0.28]), dtype=np.float64)
    mass_kg = float(src_box_spec.get("mass_kg", 0.75))

    box_mesh = trimesh.creation.box(extents=size_xyz)
    trimesh.repair.fix_normals(box_mesh)
    box_mesh.export(str(out_root / "obj_aligned.obj"))
    _write_usda_convex_hull(box_mesh, out_root / "obj_aligned.usda", mass_kg=mass_kg)

    box_spec = {
        "dataset": dataset_tag,
        "task": "CarryBox",
        "box_size_xyz": [round(float(x), 5) for x in size_xyz],
        "box_center_xyz": [0.0, 0.0, 0.0],
        "mass_kg": mass_kg,
        "static_friction": float(src_box_spec.get("static_friction", 0.8)),
        "dynamic_friction": float(src_box_spec.get("dynamic_friction", 0.7)),
        "mujoco_friction": src_box_spec.get("mujoco_friction", [0.8, 0.02, 0.001]),
        "hull_vertices": int(len(box_mesh.vertices)),
        "hull_faces": int(len(box_mesh.faces)),
        "mesh_file": "obj_aligned.obj",
        "usd_file": "obj_aligned.usda",
    }
    (out_root / "box_spec.json").write_text(json.dumps(box_spec, indent=2), encoding="utf-8")


def convert_dataset(
    src_dir: Path,
    out_dir: Path,
    splits: list[str] | None,
    dataset_tag: str,
    verify_only: bool = False,
) -> dict[str, float]:
    t0 = time.perf_counter()
    torch.set_num_threads(1)

    src_spec_path = src_dir / "box_spec.json"
    if not src_spec_path.is_file():
        raise FileNotFoundError(f"Missing source box_spec.json: {src_spec_path}")
    src_box_spec = json.loads(src_spec_path.read_text(encoding="utf-8"))

    clip_dirs = sorted([d for d in src_dir.glob("data_*") if d.is_dir()])
    if not clip_dirs:
        raise FileNotFoundError(f"No data_* clip directories under: {src_dir}")

    selected_dirs: list[tuple[Path, dict]] = []
    for cdir in clip_dirs:
        meta_path = cdir / "clip_meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {"split": "unknown"}
        if splits is not None and meta.get("split") not in splits:
            continue
        selected_dirs.append((cdir, meta))

    if not selected_dirs:
        raise RuntimeError(f"No clips matched splits={splits} under {src_dir}")

    sdk_to_idx = {n: i for i, n in enumerate(G1_29DOF_SDK_JOINT_NAMES)}
    sdk_for_bfs = np.array([sdk_to_idx[n] for n in G1_ISAACLAB_BFS_JOINT_NAMES], dtype=np.int64)
    tracked_in_35 = np.array([SUGAR_RAW_35_BODY_NAMES.index(n) for n in TRACKED_14_BODY_NAMES], dtype=np.int64)

    urdf_path = _FUSION_ROOT / "descriptions" / "robots" / "g1" / "g1_29dof_rev_1_0_with_rubber_hand.urdf"
    fk_35 = FastTreeKinematics(
        urdf_or_xml_path=urdf_path,
        env_joint_names=G1_ISAACLAB_BFS_JOINT_NAMES,
        tracked_body_names=SUGAR_RAW_35_BODY_NAMES,
        device="cpu",
    )

    if not verify_only:
        if out_dir.exists():
            shutil.rmtree(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        _export_box_assets(src_box_spec, out_dir, dataset_tag=dataset_tag)

    max_fk_pos_err_m = 0.0
    mean_fk_pos_errs: list[float] = []
    per_body_max_errs = np.zeros(len(TRACKED_14_BODY_NAMES), dtype=np.float64)
    total_frames = 0
    clip_map: list[dict[str, str | int]] = []

    for out_idx, (cdir, meta) in enumerate(selected_dirs):
        rob = np.load(cdir / "robot_50hz.npz")
        with open(cdir / "obj_motion_global_50hz.pkl", "rb") as f:
            obj = pickle.load(f)
        contact = np.load(cdir / "contact_labels_50hz.npy").astype(bool)

        q_sdk = np.asarray(rob["joint_pos"], dtype=np.float32)
        qd_sdk = np.asarray(rob["joint_vel"], dtype=np.float32)
        src_bpos = np.asarray(rob["body_pos_w"], dtype=np.float32)
        src_bquat = np.asarray(rob["body_quat_w"], dtype=np.float32)
        src_blin = np.asarray(rob["body_lin_vel_w"], dtype=np.float32)
        src_bang = np.asarray(rob["body_ang_vel_w"], dtype=np.float32)

        q_bfs = q_sdk[:, sdk_for_bfs].copy()
        qd_bfs = qd_sdk[:, sdk_for_bfs].copy()

        # Pelvis is index 0 in TRACKED_14_BODY_NAMES
        root_pos = src_bpos[:, 0]
        root_quat = src_bquat[:, 0]
        root_quat = root_quat / np.maximum(np.linalg.norm(root_quat, axis=-1, keepdims=True), 1e-8)
        root_lin = src_blin[:, 0]
        root_ang = src_bang[:, 0]

        with torch.no_grad():
            fk_out = fk_35(
                torch.from_numpy(root_pos),
                torch.from_numpy(root_quat),
                torch.from_numpy(q_bfs),
                torch.from_numpy(root_lin),
                torch.from_numpy(root_ang),
                torch.from_numpy(qd_bfs),
                root_vel_is_com=False,
            )

        bpos_35 = fk_out.tracked_pos_w.numpy().astype(np.float32)
        bquat_35 = fk_out.tracked_quat_w.numpy().astype(np.float32)
        blin_35 = fk_out.tracked_lin_vel_w.numpy().astype(np.float32)
        bang_35 = fk_out.tracked_ang_vel_w.numpy().astype(np.float32)

        if src_bpos.shape[1] == len(TRACKED_14_BODY_NAMES):
            fk_14_pos = bpos_35[:, tracked_in_35]
            diff_m = np.linalg.norm(fk_14_pos - src_bpos, axis=-1)  # (T, 14)
            clip_max = float(diff_m.max())
            clip_mean = float(diff_m.mean())
            max_fk_pos_err_m = max(max_fk_pos_err_m, clip_max)
            mean_fk_pos_errs.append(clip_mean)
            per_body_max_errs = np.maximum(per_body_max_errs, diff_m.max(axis=0))

        total_frames += int(q_bfs.shape[0])
        out_name = f"data_{out_idx:03d}"
        clip_map.append(
            {
                "out_clip": out_name,
                "src_clip": cdir.name,
                "split": str(meta.get("split", "unknown")),
                "num_frames": int(q_bfs.shape[0]),
            }
        )

        if not verify_only:
            clip_out = out_dir / out_name
            clip_out.mkdir(parents=True, exist_ok=True)
            np.savez(
                clip_out / "robot_50hz.npz",
                fps=np.array([50], dtype=np.int32),
                joint_pos=q_bfs,
                joint_vel=qd_bfs,
                body_pos_w=bpos_35,
                body_quat_w=bquat_35,
                body_lin_vel_w=blin_35,
                body_ang_vel_w=bang_35,
            )
            obj_out = {
                "obj_trans": np.asarray(obj["obj_trans"], dtype=np.float32),
                "obj_rot": np.asarray(obj["obj_rot"], dtype=np.float32),
                "obj_scale": float(obj.get("obj_scale", 1.0)),
                "obj_lin_vel": np.asarray(obj["obj_lin_vel"], dtype=np.float32),
                "obj_ang_vel": np.asarray(obj["obj_ang_vel"], dtype=np.float32),
            }
            with open(clip_out / "obj_motion_global_50hz.pkl", "wb") as f:
                pickle.dump(obj_out, f)
            np.save(clip_out / "contact_labels_50hz.npy", contact)
            if (cdir / "clip_meta.json").is_file():
                shutil.copy2(cdir / "clip_meta.json", clip_out / "clip_meta.json")

    elapsed = time.perf_counter() - t0
    mean_err = float(np.mean(mean_fk_pos_errs)) if mean_fk_pos_errs else 0.0
    print("=" * 78)
    print(f"[CarryBoxUnified -> Fusion] splits={splits or 'ALL'} | clips={len(selected_dirs)} | frames={total_frames}")
    print(f"  Output dir        : {out_dir} (verify_only={verify_only})")
    print(f"  Box spec          : size={src_box_spec.get('size_m')} m | mass={src_box_spec.get('mass_kg')} kg")
    print(f"  14-body FK check  : mean={mean_err * 1000.0:.2f} mm | max={max_fk_pos_err_m * 1000.0:.2f} mm")
    for b_idx, b_name in enumerate(TRACKED_14_BODY_NAMES):
        if per_body_max_errs[b_idx] > 0.005:
            print(f"    - {b_name:24s}: max_diff={per_body_max_errs[b_idx] * 1000.0:.2f} mm")
    print(f"  Elapsed           : {elapsed:.2f}s")
    print("=" * 78)

    if not verify_only:
        (out_dir / "conversion_manifest.json").write_text(
            json.dumps(
                {
                    "dataset": dataset_tag,
                    "source_dir": str(src_dir),
                    "splits": splits,
                    "num_clips": len(selected_dirs),
                    "total_frames": total_frames,
                    "fk_14body_mean_err_mm": round(mean_err * 1000.0, 3),
                    "fk_14body_max_err_mm": round(max_fk_pos_err_m * 1000.0, 3),
                    "clips": clip_map,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    return {
        "num_clips": float(len(selected_dirs)),
        "fk_mean_err_mm": mean_err * 1000.0,
        "fk_max_err_mm": max_fk_pos_err_m * 1000.0,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src_dir", type=str, required=True, help="Source `CarryBoxUnified` folder.")
    ap.add_argument("--out_dir", type=str, required=True, help="Target fusion-compatible motion folder.")
    ap.add_argument("--splits", type=str, nargs="*", default=None, help="Optional splits to include (e.g. train val).")
    ap.add_argument("--dataset_tag", type=str, default="carrybox_unified_v4_fusion")
    ap.add_argument("--verify_only", action="store_true", help="Only run FK/schema check without writing files.")
    args = ap.parse_args()

    convert_dataset(
        src_dir=Path(args.src_dir).resolve(),
        out_dir=Path(args.out_dir).resolve(),
        splits=args.splits if args.splits else None,
        dataset_tag=args.dataset_tag,
        verify_only=args.verify_only,
    )


if __name__ == "__main__":
    main()
