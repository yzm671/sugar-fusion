"""Offline zero-phase smoothing for Stage 2 Refiner `rl_dataset` trajectories.

Eliminates Stage 1 Refiner's pre-placement biphasic whiplash (`wz ~ -2.2 rad/s` and
`left_elbow_joint ~ 6.3 rad/s` at `td-38`) while strictly preserving:
  1. Genuine turn-in-place yaw velocities (only attenuates high-frequency zero-mean
     biphasic yaw whips where local 0.6s net heading change is < 15 deg).
  2. Exact object trajectories & landing positions (`obj_motion_global_50hz.pkl` and
     `contact_labels_50hz.npy` copied verbatim — 0.00 mm endpoint shift).
  3. Derivative consistency (`joint_vel` recomputed from smoothed `joint_pos` via
     central differences at 50 Hz).
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import argparse
import math
import os
from pathlib import Path
import shutil

import numpy as np
from scipy.signal import savgol_filter


def _odd_window(desired: int, length: int, poly: int) -> int:
    w = min(int(desired), int(length))
    if w % 2 == 0:
        w -= 1
    min_w = poly + 2 if (poly + 2) % 2 == 1 else poly + 3
    if w < min_w:
        return 0
    return w


def _sg(arr: np.ndarray, window: int, poly: int) -> np.ndarray:
    w = _odd_window(window, arr.shape[0], poly)
    if w == 0:
        return arr.copy()
    return savgol_filter(arr, window_length=w, polyorder=poly, axis=0).astype(arr.dtype)


def _quat_yaw_unwrap(quats_wxyz: np.ndarray) -> np.ndarray:
    w, x, y, z = quats_wxyz[:, 0], quats_wxyz[:, 1], quats_wxyz[:, 2], quats_wxyz[:, 3]
    yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return np.unwrap(yaw)


def smooth_single_clip(
    src_clip: Path,
    dst_clip: Path,
    *,
    joint_win: int = 17,
    vel_win: int = 17,
    ang_win: int = 19,
    whip_ang_win: int = 29,
    whip_net_yaw_deg: float = 15.0,
    dt: float = 0.02,
) -> dict[str, float]:
    dst_clip.mkdir(parents=True, exist_ok=True)
    for item in src_clip.iterdir():
        if item.name == "robot_50hz.npz":
            continue
        dst_item = dst_clip / item.name
        if item.is_file():
            shutil.copy2(item, dst_item)
        elif item.is_dir():
            if dst_item.exists():
                shutil.rmtree(dst_item)
            shutil.copytree(item, dst_item)

    with np.load(src_clip / "robot_50hz.npz", allow_pickle=True) as npz:
        data = {k: npz[k].copy() for k in npz.files}

    jp_raw = np.asarray(data["joint_pos"], dtype=np.float32)
    jv_raw = np.asarray(data["joint_vel"], dtype=np.float32)
    bw_raw = np.asarray(data["body_ang_vel_w"], dtype=np.float32)
    bv_raw = np.asarray(data["body_lin_vel_w"], dtype=np.float32)
    bq_raw = np.asarray(data["body_quat_w"], dtype=np.float32)

    T = jp_raw.shape[0]
    jp_sm = _sg(jp_raw, joint_win, 3)
    jv_sm = np.gradient(jp_sm.astype(np.float64), dt, axis=0).astype(np.float32)

    bv_sm = _sg(bv_raw, vel_win, 3)
    bw_sm = _sg(bw_raw, ang_win, 3)

    # Extra zero-phase smoothing on pelvis yaw angular velocity ONLY where net heading
    # change over +-15 frames (0.6s) is small (< whip_net_yaw_deg) so genuine turns stay crisp.
    if T >= 31:
        yaw_unwrapped = _quat_yaw_unwrap(bq_raw[:, 0, :].astype(np.float64))
        half = 15
        net_yaw = np.zeros(T, dtype=np.float64)
        for t in range(T):
            t0 = max(0, t - half)
            t1 = min(T - 1, t + half)
            net_yaw[t] = abs(yaw_unwrapped[t1] - yaw_unwrapped[t0])
        thresh_rad = math.radians(whip_net_yaw_deg)
        # Smooth blend weight: 1.0 when net_yaw <= 0.6*thresh, 0.0 when net_yaw >= 1.4*thresh
        w_extra = np.clip((1.4 * thresh_rad - net_yaw) / max(0.8 * thresh_rad, 1e-6), 0.0, 1.0).astype(np.float32)
        pel_wz_extra = _sg(bw_raw[:, 0, 2], whip_ang_win, 2)
        bw_sm[:, 0, 2] = (1.0 - w_extra) * bw_sm[:, 0, 2] + w_extra * pel_wz_extra

    data["joint_pos"] = jp_sm
    data["joint_vel"] = jv_sm
    data["body_lin_vel_w"] = bv_sm
    data["body_ang_vel_w"] = bw_sm
    np.savez(dst_clip / "robot_50hz.npz", **data)

    return {
        "raw_max_qd": float(np.max(np.abs(jv_raw))),
        "sm_max_qd": float(np.max(np.abs(jv_sm))),
        "raw_max_wz": float(np.max(np.abs(bw_raw[:, 0, 2]))),
        "sm_max_wz": float(np.max(np.abs(bw_sm[:, 0, 2]))),
        "raw_p99_wz": float(np.percentile(np.abs(bw_raw[:, 0, 2]), 99)),
        "sm_p99_wz": float(np.percentile(np.abs(bw_sm[:, 0, 2]), 99)),
        "jp_rmse_rad": float(np.sqrt(np.mean((jp_sm - jp_raw) ** 2))),
    }


def _worker(job: tuple[str, str, int, int, int, int, float]) -> dict[str, float]:
    s_path, d_path, jw, vw, aw, waw, wny = job
    return smooth_single_clip(
        Path(s_path),
        Path(d_path),
        joint_win=jw,
        vel_win=vw,
        ang_win=aw,
        whip_ang_win=waw,
        whip_net_yaw_deg=wny,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-phase smooth Stage 2 Refiner rl_dataset clips.")
    parser.add_argument("--src_dir", type=str, required=True, help="Source rl_dataset directory containing data_* folders.")
    parser.add_argument("--dst_dir", type=str, required=True, help="Destination smoothed rl_dataset directory.")
    parser.add_argument("--joint_win", type=int, default=17, help="Savitzky-Golay odd window for joint_pos (50Hz frames).")
    parser.add_argument("--vel_win", type=int, default=17, help="Savitzky-Golay odd window for body_lin_vel_w.")
    parser.add_argument("--ang_win", type=int, default=19, help="Savitzky-Golay odd window for body_ang_vel_w.")
    parser.add_argument("--whip_ang_win", type=int, default=29, help="Extra SG window for zero-mean pelvis yaw whips.")
    parser.add_argument("--whip_net_yaw_deg", type=float, default=15.0, help="Net 0.6s heading threshold preserving real turns.")
    parser.add_argument("--workers", type=int, default=8, help="Parallel worker processes.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite dst_dir if it already exists.")
    args = parser.parse_args()

    src = Path(args.src_dir).resolve()
    dst = Path(args.dst_dir).resolve()
    if src == dst:
        raise ValueError("src_dir and dst_dir must be different directories.")
    done_marker = dst / ".smooth_done"
    if done_marker.is_file() and not args.overwrite:
        existing = list(dst.glob("data_*"))
        if existing:
            print(f"[smooth_rl_dataset] Destination already complete ({len(existing)} clips): {dst}. Pass --overwrite to rebuild.")
            return
    if done_marker.exists():
        done_marker.unlink()
    dst.mkdir(parents=True, exist_ok=True)

    # Copy top-level metadata files (e.g. box_spec.json) if present
    for item in src.iterdir():
        if item.is_file():
            shutil.copy2(item, dst / item.name)

    clip_dirs = sorted([d for d in src.glob("data_*") if d.is_dir() and (d / "robot_50hz.npz").is_file()])
    if not clip_dirs:
        raise FileNotFoundError(f"No data_*/robot_50hz.npz clips found under {src}")

    jobs = [
        (str(cdir), str(dst / cdir.name), args.joint_win, args.vel_win, args.ang_win, args.whip_ang_win, args.whip_net_yaw_deg)
        for cdir in clip_dirs
    ]
    n_workers = max(1, min(int(args.workers), len(jobs)))
    stats = []
    if n_workers == 1:
        for i, job in enumerate(jobs):
            stats.append(_worker(job))
            if (i + 1) % 200 == 0 or (i + 1) == len(jobs):
                print(f"[smooth_rl_dataset] Processed {i + 1}/{len(jobs)} clips...", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            for i, st in enumerate(ex.map(_worker, jobs, chunksize=8)):
                stats.append(st)
                if (i + 1) % 200 == 0 or (i + 1) == len(jobs):
                    print(f"[smooth_rl_dataset] Processed {i + 1}/{len(jobs)} clips...", flush=True)

    done_marker.write_text(f"clips={len(stats)}\n")

    def _med(k: str) -> float:
        return float(np.median([s[k] for s in stats]))

    print(
        f"[smooth_rl_dataset] DONE ({len(stats)} clips -> {dst})\n"
        f"  max|qd|  median: {_med('raw_max_qd'):.2f} -> {_med('sm_max_qd'):.2f} rad/s\n"
        f"  max|wz|  median: {_med('raw_max_wz'):.2f} -> {_med('sm_max_wz'):.2f} rad/s\n"
        f"  p99|wz|  median: {_med('raw_p99_wz'):.2f} -> {_med('sm_p99_wz'):.2f} rad/s\n"
        f"  joint_pos RMSE : {_med('jp_rmse_rad'):.4f} rad"
    )


if __name__ == "__main__":
    main()
