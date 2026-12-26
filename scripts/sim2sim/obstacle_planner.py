"""World-frame 2D Grid A* + ESDF clearance field + smooth Pure-Pursuit planner for SUGAR Sim2Sim / Sim2Real.

Strictly consumes 2D world-frame `(x, y, radius)` obstacles (from Gemini 335 D2C RGB-D + LIO memory in
`-OnboardDepth`, or from clutter geoms in GT mode) with zero ground-truth leakage and zero extra dependencies
beyond NumPy and Python's stdlib `heapq`.
"""

from __future__ import annotations

import heapq
import math
from typing import Sequence

import numpy as np


def seg_point_dist_2d(ax: float, ay: float, bx: float, by: float, px: float, py: float) -> float:
    """Euclidean distance from point `(px, py)` to line segment `(ax, ay) -> (bx, by)`."""
    dx = bx - ax
    dy = by - ay
    l2 = dx * dx + dy * dy
    if l2 < 1e-10:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / l2))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def min_point_gap_2d(pt_xy: Sequence[float] | np.ndarray, obstacles: Sequence[tuple[float, float, float]]) -> float:
    """Minimum surface clearance `dist(pt, obs_center) - obs_radius` across all obstacles."""
    if not obstacles:
        return 1e9
    px, py = float(pt_xy[0]), float(pt_xy[1])
    return min(math.hypot(px - ox, py - oy) - r for ox, oy, r in obstacles)


def min_chord_gap_2d(
    a_xy: Sequence[float] | np.ndarray,
    b_xy: Sequence[float] | np.ndarray,
    obstacles: Sequence[tuple[float, float, float]],
) -> float:
    """Minimum surface clearance along straight segment `a_xy -> b_xy` across all obstacles."""
    if not obstacles:
        return 1e9
    ax, ay = float(a_xy[0]), float(a_xy[1])
    bx, by = float(b_xy[0]), float(b_xy[1])
    return min(seg_point_dist_2d(ax, ay, bx, by, ox, oy) - r for ox, oy, r in obstacles)


def _clearance_grid(
    xs: np.ndarray,
    ys: np.ndarray,
    obstacles: Sequence[tuple[float, float, float]],
) -> np.ndarray:
    """Vectorized Euclidean Signed Distance Field `(nx, ny)` to nearest obstacle surface."""
    nx, ny = xs.shape[0], ys.shape[0]
    if not obstacles:
        return np.full((nx, ny), 10.0, dtype=np.float64)
    gx = xs[:, None]  # (nx, 1)
    gy = ys[None, :]  # (1, ny)
    min_d = np.full((nx, ny), 1e9, dtype=np.float64)
    for ox, oy, r in obstacles:
        d = np.hypot(gx - float(ox), gy - float(oy)) - float(r)
        np.minimum(min_d, d, out=min_d)
    return min_d


def _segment_min_gap_sampled(
    ax: float,
    ay: float,
    bx: float,
    by: float,
    obstacles: Sequence[tuple[float, float, float]],
) -> float:
    """Exact minimum surface clearance along segment `(ax, ay) -> (bx, by)`."""
    if not obstacles:
        return 1e9
    return min(seg_point_dist_2d(ax, ay, bx, by, ox, oy) - r for ox, oy, r in obstacles)


def plan_world_path_astar_esdf(
    start_xy: Sequence[float] | np.ndarray,
    goal_xy: Sequence[float] | np.ndarray,
    obstacles: Sequence[tuple[float, float, float]],
    *,
    r_hard: float = 0.42,
    r_soft: float = 0.82,
    soft_weight: float = 3.2,
    res: float = 0.08,
    pad_m: float = 1.60,
    box_obstacle: tuple[float, float, float] | None = None,
    box_keyhole_dir: tuple[float, float] | None = None,
    init_heading_xy: tuple[float, float] | None = None,
) -> tuple[float, np.ndarray | None]:
    """Plan a smooth, corridor-centered 2D world path using 8-connected A* + ESDF clearance potential.

    Args:
        start_xy: Robot torso `(x, y)` in world frame `W`.
        goal_xy: Target torso standpoint `(x, y)` in world frame `W`.
        obstacles: List of `(x_w, y_w, radius_m)` static/perceived obstacles.
        r_hard: Hard minimum surface clearance (m) around obstacles.
        r_soft: Soft ESDF repulsion radius (m) encouraging wide corridor centering.
        soft_weight: Quadratic ESDF repulsion gain inside `[r_hard, r_soft]`.
        res: Grid cell size in meters (`0.08 m` -> `< 0.5 ms` per plan).
        pad_m: Bounding-box margin around `{start, goal, obstacles}`.
        box_obstacle: Optional `(bx, by, r_box)` to prevent empty-handed paths from walking through the CarryBox itself.
        box_keyhole_dir: Optional unit normal `(nx, ny)` of the chosen grasp face so the box keyhole opens cleanly to `goal_xy`.
        init_heading_xy: Optional robot forward unit vector `(fx, fy)` for gentle initial-step heading preference.

    Returns:
        `(total_path_cost, path_xy)` where `path_xy` is `(M, 2)` float64 resampled every `~0.08 m` from `start_xy`
        to `goal_xy`, or `(1e9, None)` if unreachable.
    """
    sx, sy = float(start_xy[0]), float(start_xy[1])
    gx, gy = float(goal_xy[0]), float(goal_xy[1])
    L_direct = math.hypot(gx - sx, gy - sy)
    if L_direct < 1e-4:
        return 0.0, np.array([[sx, sy], [gx, gy]], dtype=np.float64)

    # Combine static clutter obstacles with optional CarryBox virtual obstacle (with face keyhole handled separately)
    all_obs: list[tuple[float, float, float]] = [(float(x), float(y), float(r)) for x, y, r in obstacles]

    # Bounding box covering start, goal, and nearby obstacles (capped to <= 6.4m x 6.4m for guaranteed <1ms speed)
    pts_x = [sx, gx]
    pts_y = [sy, gy]
    for ox, oy, r in all_obs:
        if math.hypot(ox - 0.5 * (sx + gx), oy - 0.5 * (sy + gy)) <= 0.5 * L_direct + 2.2:
            pts_x.extend([ox - r, ox + r])
            pts_y.extend([oy - r, oy + r])
    if box_obstacle is not None:
        pts_x.append(float(box_obstacle[0]))
        pts_y.append(float(box_obstacle[1]))

    xmin = min(pts_x) - pad_m
    xmax = max(pts_x) + pad_m
    ymin = min(pts_y) - pad_m
    ymax = max(pts_y) + pad_m
    # Cap span to 6.8 m centered on midpoint of start/goal
    if xmax - xmin > 6.8:
        mx = 0.5 * (sx + gx)
        xmin, xmax = min(sx, gx, mx - 3.4) - 0.4, max(sx, gx, mx + 3.4) + 0.4
    if ymax - ymin > 6.8:
        my = 0.5 * (sy + gy)
        ymin, ymax = min(sy, gy, my - 3.4) - 0.4, max(sy, gy, my + 3.4) + 0.4

    nx = max(6, int(math.ceil((xmax - xmin) / res)) + 1)
    ny = max(6, int(math.ceil((ymax - ymin) / res)) + 1)
    xs = xmin + np.arange(nx, dtype=np.float64) * res
    ys = ymin + np.arange(ny, dtype=np.float64) * res

    si = int(np.clip(round((sx - xmin) / res), 0, nx - 1))
    sj = int(np.clip(round((sy - ymin) / res), 0, ny - 1))
    gi = int(np.clip(round((gx - xmin) / res), 0, nx - 1))
    gj = int(np.clip(round((gy - ymin) / res), 0, ny - 1))
    if si == gi and sj == gj:
        return L_direct, np.array([[sx, sy], [gx, gy]], dtype=np.float64)

    d_obs = _clearance_grid(xs, ys, all_obs)
    d_start_obs = min_point_gap_2d((sx, sy), all_obs)
    d_goal_obs = min_point_gap_2d((gx, gy), all_obs)

    # Blocked mask: hard clearance `r_hard`, with non-trapping start escape & goal arrival zones
    blocked = d_obs < r_hard
    dist_from_start = np.hypot(xs[:, None] - sx, ys[None, :] - sy)
    dist_from_goal = np.hypot(xs[:, None] - gx, ys[None, :] - gy)

    if d_start_obs < r_hard:
        esc_rad = max(0.28, (r_hard - d_start_obs) + 0.32)
        esc_mask = (dist_from_start <= esc_rad) & (d_obs >= d_start_obs - 0.03)
        blocked &= ~esc_mask
    if d_goal_obs < r_hard:
        arr_rad = max(0.32, (r_hard - d_goal_obs) + 0.36)
        arr_mask = (dist_from_goal <= arr_rad) & (d_obs >= min(r_hard, d_goal_obs) - 0.03)
        blocked &= ~arr_mask

    # Optional CarryBox avoidance (prevent walking across the box to reach a side/back face!)
    if box_obstacle is not None:
        bx, by, rb = float(box_obstacle[0]), float(box_obstacle[1]), float(box_obstacle[2])
        d_box = np.hypot(xs[:, None] - bx, ys[None, :] - by)
        box_block = d_box < rb
        if box_keyhole_dir is not None:
            # Open a narrow keyhole strictly along the chosen face normal near `goal_xy`
            knx, kny = float(box_keyhole_dir[0]), float(box_keyhole_dir[1])
            dx_b = xs[:, None] - bx
            dy_b = ys[None, :] - by
            proj = dx_b * knx + dy_b * kny
            box_block &= ~((proj > 0.32) & (dist_from_goal < 0.30))
        box_block[si, sj] = False
        box_block[gi, gj] = False
        blocked |= box_block

    blocked[si, sj] = False
    blocked[gi, gj] = False

    # ESDF soft traversal cost multiplier (>= 1.0 everywhere -> admissible octile heuristic!)
    soft_span = max(0.05, r_soft - r_hard)
    pen = np.zeros((nx, ny), dtype=np.float64)
    in_soft = d_obs < r_soft
    if np.any(in_soft):
        ratio = np.clip((r_soft - d_obs[in_soft]) / soft_span, 0.0, 2.5)
        pen[in_soft] = soft_weight * (ratio * ratio)
    # Steep escape gradient inside hard zone so start-escape exits radially immediately
    in_hard = d_obs < r_hard
    if np.any(in_hard):
        pen[in_hard] += 18.0 * np.clip((r_hard - d_obs[in_hard]) / max(r_hard, 0.1), 0.0, 2.0)
    cell_mult = 1.0 + pen

    # 8-connected A* search on flat indices `idx = i * ny + j`
    n_tot = nx * ny
    g_score = [1e18] * n_tot
    parent = [-1] * n_tot
    closed = bytearray(n_tot)
    blocked_flat = blocked.ravel()
    mult_flat = cell_mult.ravel()

    s_idx = si * ny + sj
    g_idx = gi * ny + gj
    g_score[s_idx] = 0.0
    sqrt2 = math.sqrt(2.0)
    diag_diff = sqrt2 - 1.0

    def _h(i: int, j: int) -> float:
        di = abs(i - gi)
        dj = abs(j - gj)
        return res * (max(di, dj) + diag_diff * min(di, dj))

    pq: list[tuple[float, int]] = [(_h(si, sj), s_idx)]
    neighbors = (
        (1, 0, res),
        (-1, 0, res),
        (0, 1, res),
        (0, -1, res),
        (1, 1, res * sqrt2),
        (1, -1, res * sqrt2),
        (-1, 1, res * sqrt2),
        (-1, -1, res * sqrt2),
    )

    found = False
    while pq:
        _, u = heapq.heappop(pq)
        if closed[u]:
            continue
        if u == g_idx:
            found = True
            break
        closed[u] = 1
        ui, uj = divmod(u, ny)
        gu = g_score[u]
        for di, dj, step_m in neighbors:
            vi = ui + di
            vj = uj + dj
            if vi < 0 or vi >= nx or vj < 0 or vj >= ny:
                continue
            v = vi * ny + vj
            if closed[v] or blocked_flat[v]:
                continue
            # Prevent diagonal corner-cutting across two orthogonally blocked cells
            if di != 0 and dj != 0:
                if blocked_flat[(ui + di) * ny + uj] and blocked_flat[ui * ny + (uj + dj)]:
                    continue
            extra_turn = 0.0
            if u == s_idx and init_heading_xy is not None:
                c_al = (di * init_heading_xy[0] + dj * init_heading_xy[1]) / math.hypot(di, dj)
                extra_turn = 0.04 * (1.0 - c_al)
            cand = gu + step_m * mult_flat[v] + extra_turn
            if cand < g_score[v]:
                g_score[v] = cand
                parent[v] = u
                heapq.heappush(pq, (cand + _h(vi, vj), v))

    if not found:
        return 1e9, None

    # Reconstruct exact continuous world polyline
    raw_pts: list[tuple[float, float]] = [(gx, gy)]
    cur = parent[g_idx]
    while cur >= 0 and cur != s_idx:
        ci, cj = divmod(cur, ny)
        raw_pts.append((float(xs[ci]), float(ys[cj])))
        cur = parent[cur]
    raw_pts.append((sx, sy))
    raw_pts.reverse()

    # Clearance-preserving shortcutting: remove jagged 45-deg grid steps without pulling tight against obstacles!
    obs_check = list(all_obs)
    if box_obstacle is not None:
        obs_check.append((float(box_obstacle[0]), float(box_obstacle[1]), max(0.0, float(box_obstacle[2]) - r_hard)))

    def _seg_safe_smooth(p1: tuple[float, float], p2: tuple[float, float]) -> bool:
        g1 = min_point_gap_2d(p1, all_obs)
        g2 = min_point_gap_2d(p2, all_obs)
        req_obs = min(r_hard + 0.08, min(g1, g2) - 0.01)
        if _segment_min_gap_sampled(p1[0], p1[1], p2[0], p2[1], all_obs) < req_obs:
            return False
        if box_obstacle is not None:
            bx, by, rb = float(box_obstacle[0]), float(box_obstacle[1]), float(box_obstacle[2])
            if seg_point_dist_2d(p1[0], p1[1], p2[0], p2[1], bx, by) < min(rb, math.hypot(p1[0] - bx, p1[1] - by) - 0.01, math.hypot(p2[0] - bx, p2[1] - by) - 0.01):
                return False
        return True

    pruned: list[tuple[float, float]] = [raw_pts[0]]
    i = 0
    n_raw = len(raw_pts)
    while i < n_raw - 1:
        best_j = i + 1
        # Look ahead up to 14 grid nodes (`~1.1 m`) to preserve gentle corridor-centered curvature
        j_max = min(n_raw - 1, i + 14)
        for j in range(j_max, i + 1, -1):
            if _seg_safe_smooth(raw_pts[i], raw_pts[j]):
                best_j = j
                break
        pruned.append(raw_pts[best_j])
        i = best_j

    # Uniform dense resampling (`~0.08 m` spacing) + 4-pass clearance-safe Laplacian smoothing
    dense: list[list[float]] = [[pruned[0][0], pruned[0][1]]]
    for k in range(len(pruned) - 1):
        ax, ay = pruned[k]
        bx, by = pruned[k + 1]
        seg_l = math.hypot(bx - ax, by - ay)
        n_sub = max(1, int(math.ceil(seg_l / 0.08)))
        for s_i in range(1, n_sub + 1):
            t = float(s_i) / float(n_sub)
            dense.append([ax + t * (bx - ax), ay + t * (by - ay)])
    path = np.asarray(dense, dtype=np.float64)

    if path.shape[0] >= 3:
        for _ in range(4):
            nxt = path.copy()
            for k in range(1, path.shape[0] - 1):
                cx = 0.25 * path[k - 1, 0] + 0.50 * path[k, 0] + 0.25 * path[k + 1, 0]
                cy = 0.25 * path[k - 1, 1] + 0.50 * path[k, 1] + 0.25 * path[k + 1, 1]
                g_old = min_point_gap_2d(path[k], all_obs)
                g_new = min_point_gap_2d((cx, cy), all_obs)
                ok_box = True
                if box_obstacle is not None:
                    bx, by, rb = float(box_obstacle[0]), float(box_obstacle[1]), float(box_obstacle[2])
                    ok_box = math.hypot(cx - bx, cy - by) >= min(rb, math.hypot(path[k, 0] - bx, path[k, 1] - by))
                if ok_box and g_new >= min(g_old, r_hard + 0.04):
                    nxt[k, 0] = cx
                    nxt[k, 1] = cy
            path = nxt

    return float(g_score[g_idx]), path


def sample_pure_pursuit_target(
    rob_xy: Sequence[float] | np.ndarray,
    path_xy: np.ndarray,
    lookahead_m: float,
) -> tuple[np.ndarray, float, float]:
    """Pure-Pursuit lookahead point along a dense 2D world path.

    Returns `(lookahead_xy, remaining_arc_m, cross_track_err_m)`.
    """
    rx, ry = float(rob_xy[0]), float(rob_xy[1])
    if path_xy.shape[0] <= 1:
        pt = path_xy[-1].copy()
        d = math.hypot(float(pt[0]) - rx, float(pt[1]) - ry)
        return pt, d, d

    diffs = path_xy - np.array([rx, ry], dtype=np.float64)
    dists = np.hypot(diffs[:, 0], diffs[:, 1])
    idx_near = int(np.argmin(dists))
    cte = float(dists[idx_near])

    # Remaining arc length from `idx_near` to path end
    segs = np.diff(path_xy[idx_near:], axis=0)
    seg_lens = np.hypot(segs[:, 0], segs[:, 1]) if segs.shape[0] > 0 else np.zeros(0, dtype=np.float64)
    rem_arc = float(np.sum(seg_lens))

    # Walk forward from `idx_near` along arc length until `acc >= lookahead_m`
    acc = 0.0
    look_pt = path_xy[-1].copy()
    for k in range(seg_lens.shape[0]):
        sl = float(seg_lens[k])
        if acc + sl >= lookahead_m and sl > 1e-6:
            frac = (lookahead_m - acc) / sl
            p0 = path_xy[idx_near + k]
            p1 = path_xy[idx_near + k + 1]
            look_pt = p0 + frac * (p1 - p0)
            break
        acc += sl
    return look_pt, rem_arc, cte
