"""Calibrated Orbbec Gemini 335 D2C 3D Box Pose Estimator, Ground Self-Checker & Mid-360 LIO Mapper.

Zero `cv2` / PyTorch / ROS runtime requirement (uses pure NumPy + `scipy.spatial.ConvexHull` / `cKDTree`):
1. `DepthIntrinsics`:
   - `gemini335_d2c_848x480()` (`fx=459.826782, fy=460.041077, cx=425.798218, cy=239.922607`, `85.36°x55.10°`)
   - `gemini335_d2c_640x480()` (`fx=459.826782, fy=460.041077, cx=321.798218, cy=239.922607`, `69.69°x55.10°`)
   - Supports both raw `Y16` (`uint16`, `1 mm/unit`, `0` = invalid) and `float32` meter depth maps.
2. `DepthBoxEstimator`:
   - Projects D2C depth directly into `torso_link` via calibrated `T_TORSO_GEMINI335_COLOR` (35° head bracket).
   - Filters ground plane (`500Hz IMU + support-leg FK`) and self-occluding robot forearms/palms/knees.
   - Fits `0.34 x 0.30 x 0.28 m` rectangular CarryBox in 2.5D gravity-aligned `torso_link`, disambiguating the
     `0.34 m` major `+X_box` axis vs `0.30 m` clamped `+Y_box` axis up to C2 (`0° == 180°`), with frustum-border
     clipping compensation (anchoring off the unclipped far edge down to `x ~ 0.35 m`) and automatic full-FOV
     re-acquisition whenever the box is moved/relocated in front of the robot.
3. `Mid360WorldMapper`:
   - Maps 10Hz LiDAR/odometry (`T_W_torso`) relative goal coordinates `(x_goal, y_goal, yaw_goal)` into `torso_link`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Sequence

import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull, cKDTree

from .gemini335_camera import (
    GEMINI335_D2C_640X480,
    GEMINI335_D2C_848X480,
    PinholeIntrinsicsSpec,
    T_TORSO_GEMINI335_COLOR,
    depth_y16_mm_to_meters,
)
from .kinematics_np import (
    LIVOX_MID360_EXT_T_IMU,
    OnboardKinematicsState,
    T_TORSO_MID360_LINK,
    T_TORSO_MID360_RAW_INVERTED,
    build_gemini335_optical_to_torso,
    gravity_alignment_rotmat,
    invert_se3,
    make_se3,
    rotmat_to_quat_np,
    rpy_to_rotmat_np,
    subtract_frame_transforms_np,
    sugar_rot6d_from_rotmat_np,
)


# -----------------------------------------------------------------------------
# 1. Calibrated Camera Intrinsics & Rotating-Calipers 2D minAreaRect (cv2-free!)
# -----------------------------------------------------------------------------

@dataclass(frozen=True)
class DepthIntrinsics:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float

    @classmethod
    def from_spec(cls, spec: PinholeIntrinsicsSpec) -> "DepthIntrinsics":
        return cls(
            width=int(spec.width),
            height=int(spec.height),
            fx=float(spec.fx),
            fy=float(spec.fy),
            cx=float(spec.cx),
            cy=float(spec.cy),
        )

    @classmethod
    def gemini335_d2c_848x480(cls) -> "DepthIntrinsics":
        """Lab-calibrated G1 EDU Orbbec Gemini 335 848x480 D2C intrinsics (`85.360° x 55.101°`, distortion=0)."""
        return cls.from_spec(GEMINI335_D2C_848X480)

    @classmethod
    def gemini335_d2c_640x480(cls) -> "DepthIntrinsics":
        """Lab-calibrated G1 EDU Orbbec Gemini 335 640x480 D2C intrinsics (`69.690° x 55.101°`, distortion=0)."""
        return cls.from_spec(GEMINI335_D2C_640X480)

    def scaled(self, scale: float) -> "DepthIntrinsics":
        """Exact pixel-center-preserving scaled intrinsics (e.g. `scale=0.5` -> `424x240` exact Gemini 335 D2C frustum)."""
        sc = float(scale)
        return DepthIntrinsics(
            width=max(1, int(round(self.width * sc))),
            height=max(1, int(round(self.height * sc))),
            fx=self.fx * sc,
            fy=self.fy * sc,
            cx=sc * (self.cx + 0.5) - 0.5,
            cy=sc * (self.cy + 0.5) - 0.5,
        )

    @classmethod
    def from_fovy(cls, width: int = 848, height: int = 480, fovy_deg: float = 55.101) -> "DepthIntrinsics":
        """Fallback symmetric pinhole intrinsics from vertical FOV."""
        fy = (0.5 * float(height)) / math.tan(0.5 * math.radians(float(fovy_deg)))
        fx = fy
        cx = 0.5 * (float(width) - 1.0)
        cy = 0.5 * (float(height) - 1.0)
        return cls(width=int(width), height=int(height), fx=fx, fy=fy, cx=cx, cy=cy)


def _convex_hull_2d_indices(pts: np.ndarray) -> np.ndarray:
    """Fast Andrew's monotone-chain 2D convex hull indices (zero `qhull` / `tempfile.mkstemp` disk I/O!)."""
    n = int(pts.shape[0])
    if n <= 3:
        return np.arange(n, dtype=np.int64)
    order = np.lexsort((pts[:, 1], pts[:, 0]))
    xs = pts[:, 0]
    ys = pts[:, 1]
    lower: list[int] = []
    for idx_i in order:
        i = int(idx_i)
        xi = float(xs[i])
        yi = float(ys[i])
        if lower and abs(xi - float(xs[lower[-1]])) <= 1e-12 and abs(yi - float(ys[lower[-1]])) <= 1e-12:
            continue
        while len(lower) >= 2:
            a, b = lower[-2], lower[-1]
            if (float(xs[b]) - float(xs[a])) * (yi - float(ys[a])) - (float(ys[b]) - float(ys[a])) * (xi - float(xs[a])) <= 0.0:
                lower.pop()
            else:
                break
        lower.append(i)
    upper: list[int] = []
    for idx_i in order[::-1]:
        i = int(idx_i)
        xi = float(xs[i])
        yi = float(ys[i])
        if upper and abs(xi - float(xs[upper[-1]])) <= 1e-12 and abs(yi - float(ys[upper[-1]])) <= 1e-12:
            continue
        while len(upper) >= 2:
            a, b = upper[-2], upper[-1]
            if (float(xs[b]) - float(xs[a])) * (yi - float(ys[a])) - (float(ys[b]) - float(ys[a])) * (xi - float(xs[a])) <= 0.0:
                upper.pop()
            else:
                break
        upper.append(i)
    hull_idx = lower[:-1] + upper[:-1]
    if len(hull_idx) < 3:
        return np.asarray(lower if len(lower) >= 2 else order[:2], dtype=np.int64)
    return np.asarray(hull_idx, dtype=np.int64)


def min_area_rect_2d(xy: np.ndarray) -> tuple[tuple[float, float], tuple[float, float], float]:
    """Pure NumPy rotating-calipers minimum-area bounding rectangle (`cv2`-free, zero `qhull` tempfile I/O).

    Returns `((cx, cy), (w_u, w_v), theta_rad)` where `w_u` is the span along `[cos(theta), sin(theta)]`
    and `w_v` is the span along `[-sin(theta), cos(theta)]` (`theta in [0, pi/2)`).
    """
    pts = np.asarray(xy, dtype=np.float64)
    n = pts.shape[0]
    if n == 0:
        return (0.0, 0.0), (0.0, 0.0), 0.0
    if n < 4:
        lo = np.min(pts, axis=0)
        hi = np.max(pts, axis=0)
        mid = 0.5 * (lo + hi)
        sp = hi - lo
        return (float(mid[0]), float(mid[1])), (float(sp[0]), float(sp[1])), 0.0

    h_idx = _convex_hull_2d_indices(pts)
    if h_idx.size < 3:
        # Degenerate collinear points: fall back to PCA angle
        c0 = np.mean(pts, axis=0)
        _, _, vh = np.linalg.svd(pts - c0, full_matrices=False)
        th = float(math.atan2(vh[0, 1], vh[0, 0])) % (0.5 * math.pi)
        c, s = math.cos(th), math.sin(th)
        u = c * pts[:, 0] + s * pts[:, 1]
        v = -s * pts[:, 0] + c * pts[:, 1]
        uc = 0.5 * float(np.min(u) + np.max(u))
        vc = 0.5 * float(np.min(v) + np.max(v))
        return (c * uc - s * vc, s * uc + c * vc), (float(np.ptp(u)), float(np.ptp(v))), th
    verts = pts[h_idx]

    edges = np.roll(verts, -1, axis=0) - verts
    norms = np.linalg.norm(edges, axis=1)
    valid_e = norms > 1e-9
    if not np.any(valid_e):
        mid = np.mean(verts, axis=0)
        return (float(mid[0]), float(mid[1])), (0.0, 0.0), 0.0
    edges = edges[valid_e]
    thetas = np.mod(np.arctan2(edges[:, 1], edges[:, 0]), 0.5 * math.pi)

    cos_t = np.cos(thetas)  # (E,)
    sin_t = np.sin(thetas)  # (E,)
    U = np.outer(cos_t, verts[:, 0]) + np.outer(sin_t, verts[:, 1])   # (E, V)
    V = np.outer(-sin_t, verts[:, 0]) + np.outer(cos_t, verts[:, 1])  # (E, V)

    u_min, u_max = np.min(U, axis=1), np.max(U, axis=1)
    v_min, v_max = np.min(V, axis=1), np.max(V, axis=1)
    w_u = u_max - u_min
    w_v = v_max - v_min
    k = int(np.argmin(w_u * w_v))

    th_best = float(thetas[k])
    uc = 0.5 * float(u_min[k] + u_max[k])
    vc = 0.5 * float(v_min[k] + v_max[k])
    c, s = math.cos(th_best), math.sin(th_best)
    cx = c * uc - s * vc
    cy = s * uc + c * vc
    return (cx, cy), (float(w_u[k]), float(w_v[k])), th_best


_DEPROJECT_GRID_CACHE: dict[tuple[int, int, int, int], tuple[np.ndarray, np.ndarray]] = {}


def filter_depth_flying_pixels(
    sub_depth_m: np.ndarray,
    *,
    base_tol_m: float = 0.038,
    rel_tol: float = 0.034,
    bridge_span_m: float = 0.10,
    min_agree_neighbors: int = 2,
) -> np.ndarray:
    """Fast vectorized 4-neighbor stereo edge-veil (flying-pixel) & isolated-spike rejection (`< 0.15 ms` on subgrid).

    Scrubs pixels to `0.0` whenever:
    1. Fewer than `min_agree_neighbors` of the 4 cardinal neighbors are valid and within `base_tol_m + rel_tol * z`, OR
    2. Opposing neighbors (`N-S` or `W-E`) jump by `> bridge_span_m` and `z` sits strictly in the interpolated veil gap.
    """
    z = np.asarray(sub_depth_m, dtype=np.float32)
    if z.shape[0] < 3 or z.shape[1] < 3:
        return z
    out = z.copy()
    z_c = z[1:-1, 1:-1]
    val_c = z_c > 0.05
    if not np.any(val_c):
        return out

    z_n = z[:-2, 1:-1]
    z_s = z[2:, 1:-1]
    z_w = z[1:-1, :-2]
    z_e = z[1:-1, 2:]
    tol = base_tol_m + rel_tol * z_c

    ag_n = (z_n > 0.05) & (np.abs(z_n - z_c) <= tol)
    ag_s = (z_s > 0.05) & (np.abs(z_s - z_c) <= tol)
    ag_w = (z_w > 0.05) & (np.abs(z_w - z_c) <= tol)
    ag_e = (z_e > 0.05) & (np.abs(z_e - z_c) <= tol)
    n_agree = ag_n.astype(np.int8) + ag_s.astype(np.int8) + ag_w.astype(np.int8) + ag_e.astype(np.int8)

    # Opposing-neighbor bridge / edge-veil check (vertical N-S and horizontal W-E)
    ns_valid = (z_n > 0.05) & (z_s > 0.05)
    ns_lo = np.minimum(z_n, z_s)
    ns_hi = np.maximum(z_n, z_s)
    veil_ns = ns_valid & ((ns_hi - ns_lo) > bridge_span_m) & (z_c > (ns_lo + 0.032)) & (z_c < (ns_hi - 0.032))

    we_valid = (z_w > 0.05) & (z_e > 0.05)
    we_lo = np.minimum(z_w, z_e)
    we_hi = np.maximum(z_w, z_e)
    veil_we = we_valid & ((we_hi - we_lo) > bridge_span_m) & (z_c > (we_lo + 0.032)) & (z_c < (we_hi - 0.032))

    bad = val_c & ((n_agree < int(min_agree_neighbors)) | veil_ns | veil_we)
    out[1:-1, 1:-1][bad] = 0.0
    return out


@dataclass(frozen=True)
class ColorPriorSpec:
    """Illumination-invariant HSV chromaticity prior for D2C RGB+Depth target box segmentation."""

    hue_min_deg: float = 6.0
    hue_max_deg: float = 54.0
    sat_min: float = 0.15
    sat_max: float = 0.92
    val_min: float = 0.12
    val_max: float = 0.99
    require_warm_rb: bool = True  # Enforce R > B + 0.04 (kraft/brown/tan cardboard vs gray/blue/cool clutter)


CARDBOARD_COLOR_PRIOR = ColorPriorSpec()


def compute_color_prior_mask(rgb_pts_u8: np.ndarray, prior: ColorPriorSpec = CARDBOARD_COLOR_PRIOR) -> np.ndarray:
    """Evaluate `ColorPriorSpec` on sparse `(N, 3)` `uint8` RGB samples (`< 0.08 ms` for 2000 3D points)."""
    if rgb_pts_u8.shape[0] == 0:
        return np.zeros((0,), dtype=bool)
    rgb = np.asarray(rgb_pts_u8, dtype=np.float32) * (1.0 / 255.0)
    r, g, b = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    c_max = np.maximum(np.maximum(r, g), b)
    c_min = np.minimum(np.minimum(r, g), b)
    delta = c_max - c_min

    sat = delta / np.maximum(c_max, 1e-4)
    hue = np.zeros_like(c_max)
    nz = delta > 1e-4
    m_r = nz & (c_max == r)
    m_g = nz & (~m_r) & (c_max == g)
    m_b = nz & (~m_r) & (~m_g)
    hue[m_r] = (60.0 * ((g[m_r] - b[m_r]) / delta[m_r])) % 360.0
    hue[m_g] = 60.0 * (((b[m_g] - r[m_g]) / delta[m_g]) + 2.0)
    hue[m_b] = 60.0 * (((r[m_b] - g[m_b]) / delta[m_b]) + 4.0)

    if prior.hue_min_deg <= prior.hue_max_deg:
        h_ok = (hue >= prior.hue_min_deg) & (hue <= prior.hue_max_deg)
    else:
        h_ok = (hue >= prior.hue_min_deg) | (hue <= prior.hue_max_deg)

    ok = (
        h_ok
        & (sat >= prior.sat_min)
        & (sat <= prior.sat_max)
        & (c_max >= prior.val_min)
        & (c_max <= prior.val_max)
    )
    if prior.require_warm_rb:
        ok = ok & ((r - b) >= 0.04) & (r >= (g - 0.02))
    return ok


def deproject_depth_to_optical_points(
    depth_in: np.ndarray,
    intr: DepthIntrinsics,
    *,
    stride: int = 3,
    min_depth_m: float = 0.20,
    max_depth_m: float = 3.80,
    border_crop_px: int = 3,
    return_uv: bool = False,
    filter_flying_pixels: bool = True,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Deproject D2C `depth_in` (`uint16` mm or `float32` m) into optical 3D points `(N, 3)` (`+X right, +Y down, +Z fwd`)."""
    H, W = depth_in.shape[:2]
    b = max(0, int(border_crop_px))
    s = max(1, int(stride))
    # Slice subsampled grid BEFORE float/meter conversion (9x fewer pixels touched!)
    sub = depth_y16_mm_to_meters(depth_in[b : H - b : s, b : W - b : s])
    if filter_flying_pixels:
        sub = filter_depth_flying_pixels(sub)
    valid = (sub >= float(min_depth_m)) & (sub <= float(max_depth_m))
    if not np.any(valid):
        pts0 = np.zeros((0, 3), dtype=np.float64)
        return (pts0, np.zeros((0, 2), dtype=np.float64)) if return_uv else pts0

    cache_key = (H, W, b, s)
    grid = _DEPROJECT_GRID_CACHE.get(cache_key)
    if grid is None:
        vs = np.arange(b, H - b, s, dtype=np.float64)
        us = np.arange(b, W - b, s, dtype=np.float64)
        grid = np.meshgrid(us, vs)
        _DEPROJECT_GRID_CACHE[cache_key] = grid
    uu, vv = grid

    u_val = uu[valid]
    v_val = vv[valid]
    z = sub[valid].astype(np.float64)
    x = (u_val - intr.cx) * z / intr.fx
    y = (v_val - intr.cy) * z / intr.fy
    pts = np.column_stack([x, y, z])
    if return_uv:
        return pts, np.column_stack([u_val, v_val])
    return pts


# -----------------------------------------------------------------------------
# 2. Zero-Tool Ground Plane Extrinsic Self-Check
# -----------------------------------------------------------------------------

@dataclass
class GroundCalibrationReport:
    valid: bool
    num_inliers: int
    measured_floor_z_in_g_torso: float
    fk_floor_z_in_g_torso: float
    height_error_m: float
    tilt_error_deg: float
    suggested_delta_roll_rad: float
    suggested_delta_pitch_rad: float


def calibrate_gemini335_from_ground_plane(
    depth_in: np.ndarray,
    intr: DepthIntrinsics,
    kin: OnboardKinematicsState,
    T_torso_from_opt: np.ndarray | None = None,
    *,
    ransac_iters: int = 80,
    inlier_thresh_m: float = 0.015,
    seed: int = 42,
) -> GroundCalibrationReport:
    """Verify RANSAC ground plane from Gemini 335 D2C depth against 500Hz `pelvis IMU + leg/waist FK` floor height."""
    T_t_opt = T_TORSO_GEMINI335_COLOR if T_torso_from_opt is None else np.asarray(T_torso_from_opt, dtype=np.float64)
    pts_opt = deproject_depth_to_optical_points(depth_in, intr, stride=4, min_depth_m=0.40, max_depth_m=3.00)
    if pts_opt.shape[0] < 100:
        return GroundCalibrationReport(False, 0, 0.0, kin.z_floor_in_g_torso, 0.0, 999.0, 0.0, 0.0)

    pts_torso = (pts_opt @ T_t_opt[:3, :3].T) + T_t_opt[:3, 3]
    pts_gt = pts_torso @ kin.R_g_torso.T

    cand_mask = np.abs(pts_gt[:, 2] - kin.z_floor_in_g_torso) < 0.12
    cand = pts_gt[cand_mask]
    if cand.shape[0] < 350:
        # Large uncalibrated bracket pitch/roll error (e.g. +5.5 deg + standing sway -> -0.15..-0.28 m at 1.5..2.5 m)
        # pushes true floor points below `z_floor - 0.12 m`; widen asymmetrically while still excluding the 0.28 m box top!
        wide_mask = (pts_gt[:, 2] >= (kin.z_floor_in_g_torso - 0.34)) & (pts_gt[:, 2] <= (kin.z_floor_in_g_torso + 0.16))
        cand_wide = pts_gt[wide_mask]
        if cand_wide.shape[0] > cand.shape[0]:
            cand = cand_wide
    if cand.shape[0] < 80:
        return GroundCalibrationReport(False, int(cand.shape[0]), 0.0, kin.z_floor_in_g_torso, 0.0, 999.0, 0.0, 0.0)

    rng = np.random.default_rng(seed)
    best_inliers = np.zeros(0, dtype=np.int64)
    n_pts = cand.shape[0]

    for _ in range(ransac_iters):
        idx = rng.choice(n_pts, size=3, replace=False)
        p0, p1, p2 = cand[idx[0]], cand[idx[1]], cand[idx[2]]
        n_vec = np.cross(p1 - p0, p2 - p0)
        nn = float(np.linalg.norm(n_vec))
        if nn < 1e-8:
            continue
        n_vec /= nn
        if n_vec[2] < 0.0:
            n_vec = -n_vec
        if n_vec[2] < 0.82:
            continue
        dists = np.abs((cand - p0) @ n_vec)
        inl = np.flatnonzero(dists < inlier_thresh_m)
        if inl.size > best_inliers.size:
            best_inliers = inl

    if best_inliers.size < 60:
        return GroundCalibrationReport(False, int(best_inliers.size), 0.0, kin.z_floor_in_g_torso, 0.0, 999.0, 0.0, 0.0)

    inl_pts = cand[best_inliers]
    centroid = np.mean(inl_pts, axis=0)
    _, _, vh = np.linalg.svd(inl_pts - centroid, full_matrices=False)
    normal = vh[-1]
    if normal[2] < 0.0:
        normal = -normal

    tilt_err_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(normal[2])))))
    meas_z = float(centroid[2])
    h_err = meas_z - kin.z_floor_in_g_torso
    d_pitch = float(math.atan2(normal[0], normal[2]))
    d_roll = float(-math.atan2(normal[1], normal[2]))
    return GroundCalibrationReport(
        valid=True,
        num_inliers=int(best_inliers.size),
        measured_floor_z_in_g_torso=meas_z,
        fk_floor_z_in_g_torso=kin.z_floor_in_g_torso,
        height_error_m=h_err,
        tilt_error_deg=tilt_err_deg,
        suggested_delta_roll_rad=d_roll,
        suggested_delta_pitch_rad=d_pitch,
    )


# Backward-compatible alias
calibrate_d435_from_ground_plane = calibrate_gemini335_from_ground_plane


# -----------------------------------------------------------------------------
# 3. Calibrated Gemini 335 D2C 3D Box Estimator (C2-Consistent `0.34x0.30x0.28 m`)
# -----------------------------------------------------------------------------

@dataclass
class BoxDetectionResult:
    valid: bool
    obj_pos_b: np.ndarray        # (3,) in `torso_link` at capture instant
    obj_quat_b: np.ndarray       # (4,) `wxyz` in `torso_link` at capture instant
    obj_ori_6d: np.ndarray       # (6,) SUGAR column-6D in `torso_link`
    confidence: float            # [0, 1]
    num_cluster_points: int
    mode: str                    # "top_rect" | "top_clipped" | "side_lshape" | "none"
    R_g_torso_at_capture: np.ndarray | None = None
    capture_sec: float | None = None
    side_rest_center_z_m: float | None = None
    color_inlier_ratio: float = 1.0
    obstacles_b: list[tuple[float, float, float]] = field(default_factory=list)  # (x_b, y_b, radius_m) in `torso_link`


def _c2_angle_dist(yaw_a: float, yaw_b: float) -> float:
    """Minimum angular distance modulo `pi` (180-deg C2 box equivalence) in `[0, pi/2]`."""
    d = (float(yaw_a) - float(yaw_b) + 0.5 * math.pi) % math.pi - 0.5 * math.pi
    return abs(d)


class DepthBoxEstimator:
    """Calibrated Gemini 335 D2C 3D box pose estimator directly in `torso_link` frame."""

    def __init__(
        self,
        box_dims_xyz: tuple[float, float, float] = (0.34, 0.30, 0.28),
        T_torso_from_opt: np.ndarray | None = None,
        *,
        stride: int | None = None,
        arm_filter_radius_m: float = 0.088,
        work_x_range: tuple[float, float] = (0.16, 3.40),
        work_y_limit: float = 2.20,
        filter_flying_pixels: bool = True,
        color_prior: ColorPriorSpec | None = CARDBOARD_COLOR_PRIOR,
        min_color_inlier_ratio: float = 0.25,
        extract_obstacles: bool = True,
    ) -> None:
        self.lx = float(box_dims_xyz[0])  # 0.34 m (+X_box major axis)
        self.ly = float(box_dims_xyz[1])  # 0.30 m (+Y_box bilateral palm clamping axis)
        self.lz = float(box_dims_xyz[2])  # 0.28 m (+Z_box vertical height)
        self.T_torso_opt = (
            build_gemini335_optical_to_torso()
            if T_torso_from_opt is None
            else np.asarray(T_torso_from_opt, dtype=np.float64)
        )
        self.stride = stride  # Auto-selects 3 for 848x480/640x480, 2 for <=424x240
        self.arm_filter_radius_sq = float(arm_filter_radius_m) ** 2
        self.work_x_range = (float(work_x_range[0]), float(work_x_range[1]))
        self.work_y_limit = float(work_y_limit)
        self.filter_flying_pixels = bool(filter_flying_pixels)
        self.color_prior = color_prior
        self.min_color_inlier_ratio = float(min_color_inlier_ratio)
        self.extract_obstacles = bool(extract_obstacles)

    def side_rest_center_z(self, top_height: float, face_xy: np.ndarray) -> float | None:
        """Detect if a released box tipped onto its `0.34m` or `0.30m` side."""
        for height, width in ((self.lx, self.ly), (self.ly, self.lx)):
            if abs(top_height - height) > 0.014 or abs(height - self.lz) < 0.015:
                continue
            spans = sorted(min_area_rect_2d(face_xy)[1])
            if max(abs(a - b) for a, b in zip(spans, sorted((width, self.lz)))) <= 0.020:
                return top_height - 0.5 * height
        return None

    def _filter_self_arms_in_torso(
        self,
        pts_torso: np.ndarray,
        uv_px: np.ndarray,
        arm_spheres_torso: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Remove points belonging to the robot's own arms/wrists/rubber hands/knees + torso chest column."""
        if pts_torso.shape[0] == 0:
            return pts_torso, uv_px
        keep = ~((pts_torso[:, 0] < 0.13) & (np.abs(pts_torso[:, 1]) < 0.17))
        pts = pts_torso[keep]
        uv = uv_px[keep]
        if pts.shape[0] == 0 or arm_spheres_torso.shape[0] == 0:
            return pts, uv

        centers = [arm_spheres_torso]
        if arm_spheres_torso.shape[0] >= 10:
            l_chain = arm_spheres_torso[[0, 1, 2, 3, 8]]
            r_chain = arm_spheres_torso[[4, 5, 6, 7, 9]]
            centers.append(0.5 * (l_chain[:-1] + l_chain[1:]))
            centers.append(0.5 * (r_chain[:-1] + r_chain[1:]))
        all_c = np.vstack(centers).astype(np.float32)

        # Fast AABB pre-filter: only points near the robot's arm/knee reach envelope need sphere distance checks (~15x speedup!)
        rad = math.sqrt(self.arm_filter_radius_sq)
        c_lo = np.min(all_c, axis=0) - float(rad)
        c_hi = np.max(all_c, axis=0) + float(rad)
        pts32 = pts.astype(np.float32, copy=False)
        in_aabb = (
            (pts32[:, 0] >= c_lo[0]) & (pts32[:, 0] <= c_hi[0])
            & (pts32[:, 1] >= c_lo[1]) & (pts32[:, 1] <= c_hi[1])
            & (pts32[:, 2] >= c_lo[2]) & (pts32[:, 2] <= c_hi[2])
        )
        if not np.any(in_aabb):
            return pts, uv
        m_arm = np.ones(pts.shape[0], dtype=bool)
        near_idx = np.flatnonzero(in_aabb)
        near_pts = pts32[near_idx]
        r2_thr = float(self.arm_filter_radius_sq)
        keep_near = np.ones(near_pts.shape[0], dtype=bool)
        # Iterate over the ~18 arm/knee spheres (shrinking active mask in-place -> 5x faster & zero (N,K,3) temp bloat!)
        for k_c in range(all_c.shape[0]):
            if not np.any(keep_near):
                break
            c = all_c[k_c]
            active_p = near_pts[keep_near]
            dx = active_p[:, 0] - c[0]
            dy = active_p[:, 1] - c[1]
            dz = active_p[:, 2] - c[2]
            d2 = dx * dx + dy * dy + dz * dz
            if np.any(d2 <= r2_thr):
                act_idx = np.flatnonzero(keep_near)
                keep_near[act_idx[d2 <= r2_thr]] = False
        m_arm[near_idx] = keep_near
        return pts[m_arm], uv[m_arm]

    def _fit_known_box_xy(
        self,
        xy: np.ndarray,
        uv: np.ndarray,
        intr: DepthIntrinsics,
        cam_xy_gt: np.ndarray,
        *,
        is_top_face: bool,
        prev_yaw_gt: float | None = None,
    ) -> tuple[np.ndarray, float, float, bool]:
        """Fit known `(lx=0.34, ly=0.30)` rectangle in gravity-aligned XY plane with C2 orientation & border-clip compensation.

        Returns `(center_xy, yaw_rad, confidence, is_clipped)`.
        """
        margin_px = 10.0
        is_border_pt = (
            (uv[:, 0] <= margin_px)
            | (uv[:, 0] >= (intr.width - margin_px))
            | (uv[:, 1] <= margin_px)
            | (uv[:, 1] >= (intr.height - margin_px))
        )
        frustum_clipped = bool(np.any(is_border_pt))

        # Cap dense close-range squat point clouds BEFORE rotating calipers & (90, N) search (`P1-5`: 33ms -> <2ms!)
        if xy.shape[0] > 320:
            step_f = (xy.shape[0] + 319) // 320
            keep_f = np.zeros(xy.shape[0], dtype=bool)
            keep_f[::step_f] = True
            if frustum_clipped:
                b_idx = np.flatnonzero(is_border_pt)
                if b_idx.size > 0:
                    b_step = max(1, (b_idx.size + 79) // 80)
                    keep_f[b_idx[::b_step]] = True
            xy = xy[keep_f]
            is_border_pt = is_border_pt[keep_f]

        (cx_r, cy_r), (w_u, w_v), th_base = min_area_rect_2d(xy)
        w_max = max(w_u, w_v)
        w_min = min(w_u, w_v)

        # Reject tiny corner slivers exiting the frustum border (< 15 cm max visible span on BOTH axes)
        # so `_world_hold_pos_w` keeps the last clean full-box measurement during wide walk-around turns!
        if frustum_clipped and w_max < 0.16:
            return np.array([cx_r, cy_r], dtype=np.float64), (0.0 if prev_yaw_gt is None else prev_yaw_gt), 0.15, True

        # Fast path: unclipped complete top rectangle cleanly visible (`0.34 x 0.30 m`)!
        if (
            is_top_face
            and (not frustum_clipped)
            and (0.295 <= w_max <= 0.395)
            and (0.255 <= w_min <= 0.345)
        ):
            yaw_long = th_base if w_u >= w_v else (th_base + 0.5 * math.pi)
            if (w_max - w_min) < 0.015 and prev_yaw_gt is not None:
                yaw_alt = yaw_long + 0.5 * math.pi
                yaw = yaw_long if _c2_angle_dist(yaw_long, prev_yaw_gt) <= _c2_angle_dist(yaw_alt, prev_yaw_gt) else yaw_alt
            else:
                yaw = yaw_long
            c, s = math.cos(yaw), math.sin(yaw)
            u = c * xy[:, 0] + s * xy[:, 1]
            v = -s * xy[:, 0] + c * xy[:, 1]
            uc = 0.5 * float(np.percentile(u, 1.5) + np.percentile(u, 98.5))
            vc = 0.5 * float(np.percentile(v, 1.5) + np.percentile(v, 98.5))
            xc = c * uc - s * vc
            yc = s * uc + c * vc
            size_err = abs(w_max - self.lx) + abs(w_min - self.ly)
            conf = max(0.60, min(1.0, 1.0 - 2.5 * size_err))
            return np.array([xc, yc], dtype=np.float64), yaw, conf, False

        # Vectorized 1-deg search over theta in [0, pi/2) with exact per-axis border-clipping vs unclipped anchoring
        thetas = np.linspace(0.0, 0.5 * math.pi, 90, endpoint=False)
        cos_t = np.cos(thetas)  # (K,)
        sin_t = np.sin(thetas)  # (K,)
        U = np.outer(cos_t, xy[:, 0]) + np.outer(sin_t, xy[:, 1])   # (K, N)
        V = np.outer(-sin_t, xy[:, 0]) + np.outer(cos_t, xy[:, 1])  # (K, N)

        u_lo = np.percentile(U, 2.0, axis=1)
        u_hi = np.percentile(U, 98.0, axis=1)
        v_lo = np.percentile(V, 2.0, axis=1)
        v_hi = np.percentile(V, 98.0, axis=1)
        span_u = u_hi - u_lo
        span_v = v_hi - v_lo

        u_cam = cos_t * cam_xy_gt[0] + sin_t * cam_xy_gt[1]
        v_cam = -sin_t * cam_xy_gt[0] + cos_t * cam_xy_gt[1]
        u_mid = 0.5 * (u_lo + u_hi)
        v_mid = 0.5 * (v_lo + v_hi)

        if frustum_clipped:
            xy_b = xy[is_border_pt]
            Ub = np.outer(cos_t, xy_b[:, 0]) + np.outer(sin_t, xy_b[:, 1])
            Vb = np.outer(-sin_t, xy_b[:, 0]) + np.outer(cos_t, xy_b[:, 1])
            u_lo_clip = np.min(Ub, axis=1) <= (u_lo + 0.022)
            u_hi_clip = np.max(Ub, axis=1) >= (u_hi - 0.022)
            v_lo_clip = np.min(Vb, axis=1) <= (v_lo + 0.022)
            v_hi_clip = np.max(Vb, axis=1) >= (v_hi - 0.022)
        else:
            u_lo_clip = np.zeros_like(u_lo, dtype=bool)
            u_hi_clip = np.zeros_like(u_lo, dtype=bool)
            v_lo_clip = np.zeros_like(v_lo, dtype=bool)
            v_hi_clip = np.zeros_like(v_lo, dtype=bool)

        h_idx = _convex_hull_2d_indices(xy)
        if h_idx.size < 3:
            h_idx = np.arange(xy.shape[0], dtype=np.int64)
        not_border_h = ~is_border_pt[h_idx]
        use_h = h_idx[not_border_h] if int(np.sum(not_border_h)) >= 5 else h_idx
        Uh = U[:, use_h]
        Vh = V[:, use_h]

        best_loss = 1e9
        best_center = np.array([cx_r, cy_r], dtype=np.float64)
        best_yaw = 0.0

        for Lu, Lv, yaw_offset in ((self.lx, self.ly, 0.0), (self.ly, self.lx, 0.5 * math.pi)):
            over_pen = np.maximum(0.0, span_u - (Lu + 0.035)) + np.maximum(0.0, span_v - (Lv + 0.035))

            if is_top_face:
                # Per-axis exact anchoring:
                # - neither side border-clipped -> midpoint `u_mid` + full dimension match `|span_u - Lu|`!
                # - `u_lo` border-clipped only -> anchor off unclipped `u_hi - 0.5 * Lu`!
                # - `u_hi` border-clipped only -> anchor off unclipped `u_lo + 0.5 * Lu`!
                u_unclipped = (~u_lo_clip) & (~u_hi_clip)
                v_unclipped = (~v_lo_clip) & (~v_hi_clip)
                uc = np.where(
                    u_unclipped,
                    u_mid,
                    np.where(u_lo_clip & (~u_hi_clip), u_hi - 0.5 * Lu, np.where(u_hi_clip & (~u_lo_clip), u_lo + 0.5 * Lu, u_mid)),
                )
                vc = np.where(
                    v_unclipped,
                    v_mid,
                    np.where(v_lo_clip & (~v_hi_clip), v_hi - 0.5 * Lv, np.where(v_hi_clip & (~v_lo_clip), v_lo + 0.5 * Lv, v_mid)),
                )
                out_u = np.maximum(0.0, np.abs(Uh - uc[:, None]) - 0.5 * Lu)
                out_v = np.maximum(0.0, np.abs(Vh - vc[:, None]) - 0.5 * Lv)
                du_h = np.abs(np.abs(Uh - uc[:, None]) - 0.5 * Lu)
                dv_h = np.abs(np.abs(Vh - vc[:, None]) - 0.5 * Lv)
                perim_err = np.mean(np.minimum(du_h, dv_h), axis=1)
                dim_err = np.where(u_unclipped, np.abs(span_u - Lu), 0.0) + np.where(v_unclipped, np.abs(span_v - Lv), 0.0)
                loss = 1.5 * np.mean(out_u + out_v, axis=1) + 1.0 * perim_err + 0.85 * dim_err + 2.5 * over_pen
            else:
                full_u = (span_u >= 0.88 * Lu) & (~u_lo_clip) & (~u_hi_clip)
                full_v = (span_v >= 0.88 * Lv) & (~v_lo_clip) & (~v_hi_clip)
                uc_from_near = np.where(u_cam <= u_mid, u_lo + 0.5 * Lu, u_hi - 0.5 * Lu)
                vc_from_near = np.where(v_cam <= v_mid, v_lo + 0.5 * Lv, v_hi - 0.5 * Lv)
                uc = np.where(full_u, u_mid, uc_from_near)
                vc = np.where(full_v, v_mid, vc_from_near)

                du = np.abs(np.abs(U - uc[:, None]) - 0.5 * Lu)
                dv = np.abs(np.abs(V - vc[:, None]) - 0.5 * Lv)
                on_u_wall = np.abs(V - vc[:, None]) <= (0.5 * Lv + 0.03)
                on_v_wall = np.abs(U - uc[:, None]) <= (0.5 * Lu + 0.03)
                d_edge = np.minimum(
                    np.where(on_u_wall, du, du + 0.2),
                    np.where(on_v_wall, dv, dv + 0.2),
                )
                span_match = np.minimum(np.abs(span_u - Lu), np.abs(span_v - Lv))
                loss = np.mean(d_edge, axis=1) + 0.35 * span_match + 2.0 * over_pen

            if prev_yaw_gt is not None:
                cand_yaws = thetas + yaw_offset
                c2_diffs = np.abs(((cand_yaws - prev_yaw_gt + 0.5 * math.pi) % math.pi) - 0.5 * math.pi)
                loss = loss + 0.012 * c2_diffs

            k_best = int(np.argmin(loss))
            if float(loss[k_best]) < best_loss:
                best_loss = float(loss[k_best])
                th = float(thetas[k_best])
                c, s = math.cos(th), math.sin(th)
                best_center = np.array(
                    [c * float(uc[k_best]) - s * float(vc[k_best]), s * float(uc[k_best]) + c * float(vc[k_best])],
                    dtype=np.float64,
                )
                best_yaw = th + yaw_offset

        conf = max(0.0, min(0.92, 1.0 - 4.0 * best_loss))
        return best_center, best_yaw, conf, frustum_clipped

    def detect(
        self,
        depth_in: np.ndarray,
        intr: DepthIntrinsics,
        kin: OnboardKinematicsState,
        *,
        prev_obj_pos_b: np.ndarray | None = None,
        prev_obj_quat_b: np.ndarray | None = None,
        color_rgb: np.ndarray | None = None,
    ) -> BoxDetectionResult:
        """Estimate `(obj_pos_b, obj_quat_b, obj_ori_6d)` directly in `torso_link` from D2C depth (+ optional D2C RGB)."""
        empty = BoxDetectionResult(
            valid=False,
            obj_pos_b=np.zeros(3, dtype=np.float64),
            obj_quat_b=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
            obj_ori_6d=np.array([1.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float64),
            confidence=0.0,
            num_cluster_points=0,
            mode="none",
        )

        eff_stride = int(self.stride) if self.stride is not None else (3 if intr.width >= 640 else 2)
        min_cluster_pts = 20 if eff_stride >= 3 else 28

        pts_opt, uv_px = deproject_depth_to_optical_points(
            depth_in,
            intr,
            stride=eff_stride,
            return_uv=True,
            filter_flying_pixels=self.filter_flying_pixels,
        )
        if pts_opt.shape[0] < min_cluster_pts:
            return empty

        # Single composed matmul `opt -> g_torso` on full point cloud (2x faster than `opt -> torso -> g_torso`!)
        R_gt_opt = kin.R_g_torso @ self.T_torso_opt[:3, :3]
        t_gt_opt = kin.R_g_torso @ self.T_torso_opt[:3, 3]
        pts_gt_all = (pts_opt @ R_gt_opt.T) + t_gt_opt
        z_above_all = pts_gt_all[:, 2] - kin.z_floor_in_g_torso

        # Fast O(N) floor + workspace pre-filter BEFORE O(N * M_spheres) arm self-occlusion filtering (30x speedup!)
        in_work = (
            (z_above_all >= 0.042)
            & (z_above_all <= 1.10)
            & (pts_gt_all[:, 0] >= self.work_x_range[0])
            & (pts_gt_all[:, 0] <= self.work_x_range[1])
            & (np.abs(pts_gt_all[:, 1]) <= self.work_y_limit)
        )
        pts_gt_w = pts_gt_all[in_work]
        uv_px = uv_px[in_work]
        if pts_gt_w.shape[0] < min_cluster_pts:
            return empty
        # Cap full-screen close-range squat workspace cloud (`P1-5`) BEFORE arm filter / RGB / clustering:
        # far-range frames (<2000 pts) are completely untouched; close-range 15,000-pt squat frames stay <=5mm dense!
        if pts_gt_w.shape[0] > 4000:
            step_w = (pts_gt_w.shape[0] + 3999) // 4000
            pts_gt_w = pts_gt_w[::step_w]
            uv_px = uv_px[::step_w]
        pts_torso = pts_gt_w @ kin.R_g_torso

        pts_torso, uv_px = self._filter_self_arms_in_torso(pts_torso, uv_px, kin.arm_sphere_centers_torso)
        if pts_torso.shape[0] < min_cluster_pts:
            return empty

        # Optional D2C-aligned RGB chromaticity mask on remaining sparse workspace points (< 0.08 ms):
        # cleanly slices off touching non-cardboard background clutter (table legs, blue/gray crates, walls)!
        has_color = (
            color_rgb is not None
            and self.color_prior is not None
            and color_rgb.shape[0] == depth_in.shape[0]
            and color_rgb.shape[1] == depth_in.shape[1]
        )
        color_mask_all: np.ndarray | None = None
        if has_color:
            u_idx = np.clip(uv_px[:, 0].astype(np.int64), 0, color_rgb.shape[1] - 1)
            v_idx = np.clip(uv_px[:, 1].astype(np.int64), 0, color_rgb.shape[0] - 1)
            rgb_samples = color_rgb[v_idx, u_idx]
            color_mask_all = compute_color_prior_mask(rgb_samples, self.color_prior)

        pts_gt = pts_torso @ kin.R_g_torso.T
        z_above = pts_gt[:, 2] - kin.z_floor_in_g_torso

        # Camera optical origin projected into gravity-aligned torso XY (for true line-of-sight near/far wall check)
        cam_pos_gt = kin.R_g_torso @ self.T_torso_opt[:3, 3]
        cam_xy_gt = cam_pos_gt[:2]

        prev_gt = (kin.R_g_torso @ np.asarray(prev_obj_pos_b, dtype=np.float64)) if prev_obj_pos_b is not None else None
        prev_xy_gt = prev_gt[:2] if prev_gt is not None else None
        prev_yaw_gt: float | None = None
        if prev_obj_quat_b is not None:
            from .kinematics_np import quat_to_rotmat_np

            R_gt_prev = kin.R_g_torso @ quat_to_rotmat_np(np.asarray(prev_obj_quat_b, dtype=np.float64))
            prev_yaw_gt = math.atan2(float(R_gt_prev[1, 0]), float(R_gt_prev[0, 0]))

        def _pick_best_cluster_3d(
            pts_sub: np.ndarray,
            uv_sub: np.ndarray,
            col_sub: np.ndarray | None,
            ref_xy: np.ndarray | None,
            *,
            min_pts: int = min_cluster_pts,
            max_span: float = 0.54,
            link_dist: float = 0.065,
        ) -> tuple[np.ndarray, np.ndarray, float] | None:
            # First pass: when D2C RGB is active, cluster strictly on color-verified points with crisp `0.065m`
            # first (zero outlier gluing during tracking!); only fall back to `0.24m` during global acquisition
            # if a foreground pole/table-leg shadow sliced the cardboard box into two halves!
            if col_sub is not None and int(np.sum(col_sub)) >= min_pts:
                res_col = _pick_best_cluster_3d(
                    pts_sub[col_sub], uv_sub[col_sub], None, ref_xy, min_pts=min_pts, max_span=max_span, link_dist=0.065
                )
                if res_col is not None:
                    # Verify full-box span when doing global acquisition (`ref_xy is None`): if a foreground pole
                    # split the 0.34x0.30m box in half (min span < 0.26m), retry with `0.24m` to bridge across the shadow!
                    if ref_xy is None and float(np.min(np.ptp(res_col[0][:, :2], axis=0))) < 0.26:
                        res_bridge = _pick_best_cluster_3d(
                            pts_sub[col_sub], uv_sub[col_sub], None, ref_xy, min_pts=min_pts, max_span=max_span, link_dist=0.24
                        )
                        if res_bridge is not None:
                            return res_bridge[0], res_bridge[1], 1.0
                    return res_col[0], res_col[1], 1.0
                if ref_xy is None:
                    res_bridge = _pick_best_cluster_3d(
                        pts_sub[col_sub], uv_sub[col_sub], None, ref_xy, min_pts=min_pts, max_span=max_span, link_dist=0.24
                    )
                    if res_bridge is not None:
                        return res_bridge[0], res_bridge[1], 1.0

            if pts_sub.shape[0] < min_pts:
                return None
            if pts_sub.shape[0] > 1600:
                step = (pts_sub.shape[0] + 1599) // 1600
                pts_sub = pts_sub[::step]
                uv_sub = uv_sub[::step]
                if col_sub is not None:
                    col_sub = col_sub[::step]
            # 3D voxel-grid deduplication BEFORE `cKDTree.sparse_distance_matrix` (`P1-5`):
            # eliminates O(N^2) dense-edge blowup (1M+ COO edges -> <5k edges, 107ms -> <1ms) on close-range squats
            # while mapping `vox_labels[inv_idx]` back to exact original points for zero loss of accuracy!
            vox_sz = max(0.020, 0.30 * float(link_dist))
            inv_vox = 1.0 / vox_sz
            q_xyz = np.floor(pts_sub * inv_vox).astype(np.int64)
            keys = (q_xyz[:, 0] + 10000) * 100000000 + (q_xyz[:, 1] + 10000) * 10000 + (q_xyz[:, 2] + 10000)
            _, vox_first_idx, inv_idx = np.unique(keys, return_index=True, return_inverse=True)
            n_vox = int(vox_first_idx.size)
            if n_vox < pts_sub.shape[0]:
                vox_cnt = np.bincount(inv_idx, minlength=n_vox).astype(np.float64)
                vox_pts = np.empty((n_vox, 3), dtype=np.float64)
                vox_pts[:, 0] = np.bincount(inv_idx, weights=pts_sub[:, 0], minlength=n_vox) / vox_cnt
                vox_pts[:, 1] = np.bincount(inv_idx, weights=pts_sub[:, 1], minlength=n_vox) / vox_cnt
                vox_pts[:, 2] = np.bincount(inv_idx, weights=pts_sub[:, 2], minlength=n_vox) / vox_cnt
                tree = cKDTree(vox_pts)
                adj = tree.sparse_distance_matrix(tree, max_distance=link_dist + 0.25 * vox_sz, output_type="coo_matrix")
                n_comp, vox_labels = connected_components(adj, directed=False)
                labels = vox_labels[inv_idx]
            else:
                tree = cKDTree(pts_sub)
                adj = tree.sparse_distance_matrix(tree, max_distance=link_dist, output_type="coo_matrix")
                n_comp, labels = connected_components(adj, directed=False)
            counts = np.bincount(labels, minlength=n_comp)

            valid_c: list[tuple[float, np.ndarray, np.ndarray, float]] = []
            for cid in np.flatnonzero(counts >= min_pts):
                m_c = labels == cid
                cl = pts_sub[m_c]
                cl_uv = uv_sub[m_c]
                c_ratio = float(np.mean(col_sub[m_c])) if col_sub is not None else 1.0
                if col_sub is not None and c_ratio < self.min_color_inlier_ratio:
                    continue
                ext_xy = np.ptp(cl[:, :2], axis=0)
                if float(np.max(ext_xy)) > max_span or float(np.max(ext_xy)) < 0.08:
                    continue
                cen_xy = np.mean(cl[:, :2], axis=0)
                if ref_xy is not None:
                    dist_cost = float(np.linalg.norm(cen_xy - ref_xy))
                    if dist_cost > 0.48:
                        continue
                    score = -dist_cost + 0.0005 * cl.shape[0] + (0.30 * c_ratio if col_sub is not None else 0.0)
                else:
                    # Full-FOV acquisition / relocated box search: verify box-like top height above floor!
                    z_top_c = float(np.percentile(cl[:, 2], 95.0)) - kin.z_floor_in_g_torso
                    if not (0.18 <= z_top_c <= 0.42):
                        continue
                    score = float(cl.shape[0]) - 0.12 * float(np.linalg.norm(cen_xy)) + (
                        40.0 * c_ratio if col_sub is not None else 0.0
                    )
                valid_c.append((score, cl, cl_uv, c_ratio))
            if not valid_c:
                return None
            valid_c.sort(key=lambda item: item[0], reverse=True)
            return valid_c[0][1], valid_c[0][2], valid_c[0][3]

        # Extract 3D non-target obstacle clusters (cylinders, blue/gray crates, table legs) from remaining workspace points
        def _extract_non_box_obstacles_b(box_center_xy_gt: np.ndarray | None) -> list[tuple[float, float, float]]:
            r_xy_all = np.hypot(pts_gt[:, 0], pts_gt[:, 1])
            # Distance-scaled floor margin prevents 2-3 deg walking pitch/roll latency from lifting the far floor
            # into phantom obstacles at 1.5-2.5 m range while keeping full sensitivity to real obstacles >= 14 cm tall!
            z_floor_margin = 0.055 + 0.032 * np.maximum(0.0, r_xy_all - 0.70)
            m_obs = (z_above >= z_floor_margin) & (z_above <= 0.95) & (r_xy_all >= 0.38) & (r_xy_all <= 2.85)
            if color_mask_all is not None:
                m_obs = m_obs & (~color_mask_all)
            if box_center_xy_gt is not None:
                d_box = np.hypot(pts_gt[:, 0] - float(box_center_xy_gt[0]), pts_gt[:, 1] - float(box_center_xy_gt[1]))
                m_obs = m_obs & (d_box > 0.29)
            obs_pts = pts_gt[m_obs]
            obs_z_ab = z_above[m_obs]
            if obs_pts.shape[0] < 8:
                return []
            if obs_pts.shape[0] > 500:
                step_o = (obs_pts.shape[0] + 499) // 500
                obs_pts = obs_pts[::step_o]
                obs_z_ab = obs_z_ab[::step_o]
            q_xy = np.floor(obs_pts[:, :2] * (1.0 / 0.035)).astype(np.int64)
            keys_o = (q_xy[:, 0] + 10000) * 100000 + (q_xy[:, 1] + 10000)
            _, v_idx_o, inv_o = np.unique(keys_o, return_index=True, return_inverse=True)
            n_vo = int(v_idx_o.size)
            if n_vo < obs_pts.shape[0]:
                vc_o = np.bincount(inv_o, minlength=n_vo).astype(np.float64)
                vp_o = np.empty((n_vo, 2), dtype=np.float64)
                vp_o[:, 0] = np.bincount(inv_o, weights=obs_pts[:, 0], minlength=n_vo) / vc_o
                vp_o[:, 1] = np.bincount(inv_o, weights=obs_pts[:, 1], minlength=n_vo) / vc_o
                tree_o = cKDTree(vp_o)
                adj_o = tree_o.sparse_distance_matrix(tree_o, max_distance=0.11 + 0.01, output_type="coo_matrix")
                n_co, lbl_vo = connected_components(adj_o, directed=False)
                lbl_o = lbl_vo[inv_o]
            else:
                tree_o = cKDTree(obs_pts[:, :2])
                adj_o = tree_o.sparse_distance_matrix(tree_o, max_distance=0.11, output_type="coo_matrix")
                n_co, lbl_o = connected_components(adj_o, directed=False)
            cnt_o = np.bincount(lbl_o, minlength=n_co)
            out_obs: list[tuple[float, float, float]] = []
            for cid_o in np.flatnonzero(cnt_o >= 8):
                m_co = lbl_o == cid_o
                cl_xy = obs_pts[m_co, :2]
                z_min_co = float(np.percentile(obs_z_ab[m_co], 10.0))
                z_max_co = float(np.percentile(obs_z_ab[m_co], 90.0))
                # Reject low floor-tilt/noise ghosts (< 13.5 cm peak height)
                if z_max_co < 0.135:
                    continue
                lo_xy = np.percentile(cl_xy, 5.0, axis=0)
                hi_xy = np.percentile(cl_xy, 95.0, axis=0)
                mid_gt = 0.5 * (lo_xy + hi_xy)
                # Reject floating chest-height slivers right in front of torso (carried box rim / hands under heavy noise)
                if math.hypot(float(mid_gt[0]), float(mid_gt[1])) < 0.65 and z_min_co > 0.40:
                    continue
                span_xy = hi_xy - lo_xy
                rad_m = float(min(0.42, max(0.055, 0.5 * math.hypot(float(span_xy[0]), float(span_xy[1])) + 0.02)))
                p_b_obs = kin.R_g_torso.T @ np.array([float(mid_gt[0]), float(mid_gt[1]), 0.20], dtype=np.float64)
                out_obs.append((float(p_b_obs[0]), float(p_b_obs[1]), rad_m))
            return out_obs

        # 1. Local tracking window around `prev_gt` (both grounded & lifted)
        picked: tuple[np.ndarray, np.ndarray, float] | None = None
        relocated_search = False
        if prev_gt is not None:
            exp_z_above = max(0.5 * self.lz, float(prev_gt[2] - kin.z_floor_in_g_torso))
            z_lo = max(0.045, exp_z_above - 0.5 * self.lz - 0.14)
            z_hi = min(1.05, exp_z_above + 0.5 * self.lz + 0.16)
            m_z = (z_above >= z_lo) & (z_above <= z_hi)
            col_z = color_mask_all[m_z] if color_mask_all is not None else None
            picked = _pick_best_cluster_3d(pts_gt[m_z], uv_px[m_z], col_z, prev_xy_gt)

        # 2. Global full-frustum grounded box acquisition (startup OR when box was moved >0.48m in front of robot!)
        if picked is None:
            relocated_search = prev_gt is not None
            m_floor_box = (z_above >= 0.045) & (z_above <= max(self.lx, self.lz) + 0.08)
            col_fb = color_mask_all[m_floor_box] if color_mask_all is not None else None
            picked = _pick_best_cluster_3d(pts_gt[m_floor_box], uv_px[m_floor_box], col_fb, None)
        if picked is None:
            empty.obstacles_b = _extract_non_box_obstacles_b(None) if self.extract_obstacles else []
            return empty

        box_3d, box_uv, picked_c_ratio = picked
        z_top_95 = float(np.percentile(box_3d[:, 2], 95.0))
        m_top = box_3d[:, 2] >= (z_top_95 - 0.045)
        top_slice = box_3d[m_top]
        top_uv = box_uv[m_top]

        if top_slice.shape[0] >= max(16, min_cluster_pts - 4):
            is_top = True
            fit_xy = top_slice[:, :2]
            fit_uv = top_uv
            z_center_gt = float(np.median(top_slice[:, 2])) - 0.5 * self.lz
        else:
            is_top = False
            fit_xy = box_3d[:, :2]
            fit_uv = box_uv
            z_center_gt = max(kin.z_floor_in_g_torso + 0.5 * self.lz, z_top_95 - 0.5 * self.lz)

        eff_prev_yaw = None if relocated_search else prev_yaw_gt
        center_xy_gt, yaw_gt, conf, is_clipped = self._fit_known_box_xy(
            fit_xy, fit_uv, intr, cam_xy_gt, is_top_face=is_top, prev_yaw_gt=eff_prev_yaw
        )
        if (prev_gt is None or relocated_search) and (not is_clipped):
            spans = sorted(min_area_rect_2d(fit_xy)[1])
            if (
                abs(z_center_gt - kin.z_floor_in_g_torso - 0.5 * self.lz) > 0.065
                or max(abs(a - b) for a, b in zip(spans, sorted((self.lx, self.ly)))) > 0.095
            ):
                if not is_top or conf < 0.45:
                    return empty

        center_gt = np.array([center_xy_gt[0], center_xy_gt[1], z_center_gt], dtype=np.float64)
        R_gt_box = rpy_to_rotmat_np(0.0, 0.0, yaw_gt)

        pos_b = kin.R_g_torso.T @ center_gt
        R_b_box = kin.R_g_torso.T @ R_gt_box
        quat_b = rotmat_to_quat_np(R_b_box)
        ori_6d = sugar_rot6d_from_rotmat_np(R_b_box)

        mode_str = ("top_clipped" if is_clipped else "top_rect") if is_top else "side_lshape"
        obs_list_b = _extract_non_box_obstacles_b(center_xy_gt) if self.extract_obstacles else []
        return BoxDetectionResult(
            valid=True,
            obj_pos_b=pos_b,
            obj_quat_b=quat_b,
            obj_ori_6d=ori_6d,
            confidence=conf,
            num_cluster_points=int(fit_xy.shape[0]),
            mode=mode_str,
            R_g_torso_at_capture=kin.R_g_torso.copy(),
            side_rest_center_z_m=(
                self.side_rest_center_z(z_center_gt + 0.5 * self.lz - kin.z_floor_in_g_torso, fit_xy)
                if is_top and prev_gt is not None
                else None
            ),
            color_inlier_ratio=float(picked_c_ratio),
            obstacles_b=obs_list_b,
        )


# -----------------------------------------------------------------------------
# 4. Mid-360 / Odometry Relative Goal Coordinate Mapper (`T_W_torso -> target_b`)
# -----------------------------------------------------------------------------

class Mid360WorldMapper:
    """Complete `FAST-LIO2` / onboard odometry frame -> level ground world `W` (`z_W=0`) -> `torso_link` mapper."""

    def __init__(self, inverted_roll_pi: bool = True) -> None:
        self.inverted_roll_pi = bool(inverted_roll_pi)
        self.T_torso_mid_raw = T_TORSO_MID360_RAW_INVERTED if self.inverted_roll_pi else T_TORSO_MID360_LINK
        self.T_mid_raw_torso = invert_se3(self.T_torso_mid_raw)
        self.T_W_from_Wlio = np.eye(4, dtype=np.float64)
        self.is_calibrated = False
        self.livox_imu_ext_t = LIVOX_MID360_EXT_T_IMU.copy()

    def calibrate_startup_world(
        self,
        gravity_vec_in_wlio: np.ndarray,
        kin_init: OnboardKinematicsState,
        T_wlio_mid_raw_init: np.ndarray | None = None,
    ) -> np.ndarray:
        """Align `W_lio` to level ground world `W` (`+Z_W` up, `z_W=0`, `+X_W` initial torso forward)."""
        T_init = np.eye(4, dtype=np.float64) if T_wlio_mid_raw_init is None else np.asarray(T_wlio_mid_raw_init, dtype=np.float64)
        g_lio = np.asarray(gravity_vec_in_wlio, dtype=np.float64).reshape(3)
        up_in_wlio = -g_lio

        T_wlio_torso0 = T_init @ self.T_mid_raw_torso
        torso_fwd_in_wlio = T_wlio_torso0[:3, :3] @ np.array([1.0, 0.0, 0.0], dtype=np.float64)
        R_align = gravity_alignment_rotmat(up_in_wlio, forward_hint_in_frame=torso_fwd_in_wlio)

        p_torso0_w = R_align @ T_wlio_torso0[:3, 3]
        torso_height_above_floor = -float(kin_init.z_floor_in_g_torso)
        offset_w = np.array(
            [-p_torso0_w[0], -p_torso0_w[1], torso_height_above_floor - p_torso0_w[2]],
            dtype=np.float64,
        )
        self.T_W_from_Wlio = make_se3(R_align, offset_w)
        self.is_calibrated = True
        return self.T_W_from_Wlio.copy()

    def map_lio_pose_to_torso_world(self, T_wlio_from_mid_raw: np.ndarray) -> np.ndarray:
        """Convert 10Hz `FAST-LIO2` raw odometry `T_{W_lio <- mid_raw}` into `T_{W <- torso}`."""
        return self.T_W_from_Wlio @ np.asarray(T_wlio_from_mid_raw, dtype=np.float64) @ self.T_mid_raw_torso

    @staticmethod
    def project_world_target_to_torso(
        T_W_torso: np.ndarray,
        target_pos_w: Sequence[float] | np.ndarray,
        target_quat_w_wxyz: Sequence[float] | np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Project LiDAR/odometry relative target `(x_goal, y_goal, z_goal, q_goal)` into `torso_link`."""
        torso_pos_w = T_W_torso[:3, 3]
        torso_quat_w = rotmat_to_quat_np(T_W_torso[:3, :3])
        return subtract_frame_transforms_np(
            torso_pos_w,
            torso_quat_w,
            np.asarray(target_pos_w, dtype=np.float64),
            np.asarray(target_quat_w_wxyz, dtype=np.float64),
        )
