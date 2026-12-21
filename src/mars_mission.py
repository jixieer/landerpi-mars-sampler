#!/usr/bin/env python3
"""Autonomous frontier exploration and return-home mission for LanderPi_Acker."""

import argparse
from collections import deque
from dataclasses import dataclass
import math
import signal
import sys
import time
import numpy as np


@dataclass(frozen=True)
class GridMap:
    """2D occupancy grid wrapper matching nav_msgs/OccupancyGrid metadata."""

    width: int
    height: int
    resolution: float
    origin_x: float
    origin_y: float
    origin_yaw: float
    grid: np.ndarray


@dataclass(frozen=True)
class FrontierCandidate:
    """Navigable frontier or visual viewpoint goal pulled safely into known free space."""

    gx: float
    gy: float
    gyaw: float
    anchor_x: float
    anchor_y: float
    size: int
    clearance_m: float
    dist_m: float
    bearing_rad: float
    cost: float
    kind: str = "frontier"


def wrap_angle(rad: float) -> float:
    """Wrap an angle in radians to [-pi, pi]."""
    return math.atan2(math.sin(rad), math.cos(rad))


def yaw_from_quat(x: float, y: float, z: float, w: float) -> float:
    """Extract planar yaw from a quaternion."""
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def quat_from_yaw(yaw: float) -> tuple[float, float, float, float]:
    """Convert planar yaw to (x, y, z, w) quaternion."""
    half = 0.5 * yaw
    return (0.0, 0.0, math.sin(half), math.cos(half))


def grid_to_world(gmap: GridMap, col: int, row: int) -> tuple[float, float]:
    """Convert grid (col, row) cell center to world (x, y) in meters."""
    lx = (col + 0.5) * gmap.resolution
    ly = (row + 0.5) * gmap.resolution
    c = math.cos(gmap.origin_yaw)
    s = math.sin(gmap.origin_yaw)
    return (
        gmap.origin_x + c * lx - s * ly,
        gmap.origin_y + s * lx + c * ly,
    )


def world_to_grid(gmap: GridMap, wx: float, wy: float) -> tuple[int, int]:
    """Convert world (x, y) in meters to grid (col, row)."""
    dx = wx - gmap.origin_x
    dy = wy - gmap.origin_y
    c = math.cos(-gmap.origin_yaw)
    s = math.sin(-gmap.origin_yaw)
    lx = c * dx - s * dy
    ly = s * dx + c * dy
    return (
        int(math.floor(lx / gmap.resolution + 1e-9)),
        int(math.floor(ly / gmap.resolution + 1e-9)),
    )


def compute_obstacle_clearance_cells(occupied: np.ndarray, max_cells: int) -> np.ndarray:
    """Compute Chebyshev (8-connected) distance in cells up to max_cells + 1."""
    clear = np.full(occupied.shape, max_cells + 1, dtype=np.int16)
    clear[occupied] = 0
    cur = occupied.copy()
    for d in range(1, max_cells + 1):
        padded = np.pad(cur, 1, mode="constant", constant_values=False)
        dilated = (
            padded[:-2, :-2] | padded[:-2, 1:-1] | padded[:-2, 2:]
            | padded[1:-1, :-2] | padded[1:-1, 1:-1] | padded[1:-1, 2:]
            | padded[2:, :-2] | padded[2:, 1:-1] | padded[2:, 2:]
        )
        newly = dilated & ~cur
        if not np.any(newly):
            break
        clear[newly] = d
        cur = dilated
    return clear


def _cluster_frontier_cells(frontier_mask: np.ndarray) -> list[list[tuple[int, int]]]:
    """Group boolean frontier cells into 8-connected components via BFS."""
    rows, cols = np.nonzero(frontier_mask)
    remaining = {(int(r), int(c)) for r, c in zip(rows, cols)}
    clusters: list[list[tuple[int, int]]] = []
    neighbors = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
    while remaining:
        seed = remaining.pop()
        queue = deque([seed])
        comp = [seed]
        while queue:
            cr, cc = queue.popleft()
            for dr, dc in neighbors:
                nb = (cr + dr, cc + dc)
                if nb in remaining:
                    remaining.remove(nb)
                    queue.append(nb)
                    comp.append(nb)
        clusters.append(comp)
    return clusters


def _outward_unknown_vector(
    gmap: GridMap,
    cluster: list[tuple[int, int]],
    unknown: np.ndarray,
    robot_xy: tuple[float, float],
    anchor_xy: tuple[float, float],
) -> tuple[float, float]:
    """Estimate unit world vector pointing from the frontier into unknown space."""
    gx_sum = 0.0
    gy_sum = 0.0
    h, w = unknown.shape
    for r, c in cluster:
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w and unknown[nr, nc]:
                gx_sum += float(dc)
                gy_sum += float(dr)

    gnorm = math.hypot(gx_sum, gy_sum)
    if gnorm > 1e-6:
        lx = gx_sum / gnorm
        ly = gy_sum / gnorm
        c_yaw = math.cos(gmap.origin_yaw)
        s_yaw = math.sin(gmap.origin_yaw)
        return (c_yaw * lx - s_yaw * ly, s_yaw * lx + c_yaw * ly)

    dx = anchor_xy[0] - robot_xy[0]
    dy = anchor_xy[1] - robot_xy[1]
    fnorm = math.hypot(dx, dy)
    if fnorm > 1e-6:
        return (dx / fnorm, dy / fnorm)
    return (1.0, 0.0)


def _pull_goal_into_safe_free(
    gmap: GridMap,
    ar: int,
    ac: int,
    anchor_xy: tuple[float, float],
    ux: float,
    uy: float,
    safe_free: np.ndarray,
    clear_cells: np.ndarray,
) -> tuple[float, float, float]:
    """Select a nearby safe free cell stepped slightly back from the unknown boundary."""
    res = gmap.resolution
    h, w = safe_free.shape
    pull_rad = max(1, int(round(0.25 / res)))
    best_score = -1e9
    best_xy = anchor_xy
    best_clear = float(clear_cells[ar, ac]) * res

    for nr in range(max(0, ar - pull_rad), min(h, ar + pull_rad + 1)):
        for nc in range(max(0, ac - pull_rad), min(w, ac + pull_rad + 1)):
            if not safe_free[nr, nc]:
                continue
            if (nr - ar) ** 2 + (nc - ac) ** 2 > pull_rad ** 2:
                continue
            cwx, cwy = grid_to_world(gmap, nc, nr)
            dx = cwx - anchor_xy[0]
            dy = cwy - anchor_xy[1]
            dist_from_anchor = math.hypot(dx, dy)
            align_back = -(dx * ux + dy * uy) / dist_from_anchor if dist_from_anchor > 1e-6 else 0.0
            clear_m = float(clear_cells[nr, nc]) * res
            score = clear_m + 0.25 * align_back - 0.35 * dist_from_anchor
            if score > best_score:
                best_score = score
                best_xy = (cwx, cwy)
                best_clear = clear_m

    return best_xy[0], best_xy[1], best_clear


def downsample_grid_map(gmap: GridMap, max_cells: int = 120000) -> GridMap:
    """Conservatively downsample a large occupancy grid while preserving thin obstacles."""
    if gmap.width <= 0 or gmap.height <= 0 or gmap.width * gmap.height <= max_cells:
        return gmap
    stride = max(2, int(math.ceil(math.sqrt((gmap.width * gmap.height) / float(max_cells)))))
    nh = gmap.height // stride
    nw = gmap.width // stride
    if nh < 3 or nw < 3:
        return gmap
    cropped = gmap.grid[: nh * stride, : nw * stride]
    blocks = cropped.reshape((nh, stride, nw, stride))
    has_occ = np.any(blocks >= 50, axis=(1, 3))
    has_free = np.any((blocks >= 0) & (blocks < 50), axis=(1, 3))
    out = np.full((nh, nw), -1, dtype=np.int8)
    out[has_free] = 0
    out[has_occ] = 100
    return GridMap(
        width=nw,
        height=nh,
        resolution=gmap.resolution * stride,
        origin_x=gmap.origin_x,
        origin_y=gmap.origin_y,
        origin_yaw=gmap.origin_yaw,
        grid=out,
    )


def has_line_of_sight(
    gmap: GridMap,
    p0: tuple[float, float],
    p1: tuple[float, float],
    occ_thresh: int = 50,
) -> bool:
    """Return True if segment p0->p1 stays in bounds and does not hit an occupied cell."""
    if gmap.resolution <= 0.0 or gmap.width <= 0 or gmap.height <= 0:
        return False
    dx = p1[0] - p0[0]
    dy = p1[1] - p0[1]
    dist = math.hypot(dx, dy)
    if dist < 1e-6:
        col, row = world_to_grid(gmap, p0[0], p0[1])
        return 0 <= row < gmap.height and 0 <= col < gmap.width and int(gmap.grid[row, col]) < occ_thresh
    step = max(0.03, 0.5 * gmap.resolution)
    n_steps = max(1, int(math.ceil(dist / step)))
    for i in range(n_steps + 1):
        t = i / n_steps
        wx = p0[0] + t * dx
        wy = p0[1] + t * dy
        col, row = world_to_grid(gmap, wx, wy)
        if not (0 <= row < gmap.height and 0 <= col < gmap.width):
            return False
        if int(gmap.grid[row, col]) >= occ_thresh:
            return False
    return True


def pan_deg_to_pulse(
    deg: float,
    home_pan: int,
    deg_per_pulse: float = 0.24,
    min_pulse: int = 100,
    max_pulse: int = 900,
) -> int:
    """Convert pan angle (+deg = left/CCW) to ID 1 servo pulse clamped to safe limits."""
    pulse = int(home_pan) + int(round(deg / deg_per_pulse))
    return max(min_pulse, min(max_pulse, pulse))


def pulse_to_pan_deg(pulse: float, home_pan: int, deg_per_pulse: float = 0.24) -> float:
    """Convert ID 1 servo pulse back to pan angle relative to home_pan (+deg = left/CCW)."""
    return (float(pulse) - float(home_pan)) * deg_per_pulse


def is_point_in_mission_sector(
    wx: float,
    wy: float,
    home_pose: tuple[float, float, float] | None,
    max_radius_m: float,
    forward_half_angle_deg: float,
) -> bool:
    """Return True if world point (wx, wy) is inside the allowed initial-heading sector and radius."""
    if home_pose is None:
        return True
    hx, hy, hyaw = home_pose
    dx_h = wx - hx
    dy_h = wy - hy
    dist_home = math.hypot(dx_h, dy_h)
    if max_radius_m > 0.0 and dist_home > max_radius_m:
        return False
    if 0.0 < forward_half_angle_deg < 180.0:
        along_home = dx_h * math.cos(hyaw) + dy_h * math.sin(hyaw)
        home_bearing = abs(wrap_angle(math.atan2(dy_h, dx_h) - hyaw)) if dist_home > 1e-6 else math.pi
        if along_home <= 0.05 or home_bearing > math.radians(forward_half_angle_deg):
            return False
    return True


class VisualCoverageGrid:
    """World-aligned coarse grid tracking which free-space cells the camera has seen."""

    def __init__(self, res: float = 0.10) -> None:
        self.res = float(res)
        self.seen: set[tuple[int, int]] = set()

    def _cell(self, wx: float, wy: float) -> tuple[int, int]:
        return (int(math.floor(wx / self.res)), int(math.floor(wy / self.res)))

    def is_seen(self, wx: float, wy: float) -> bool:
        return self._cell(wx, wy) in self.seen

    def mark_footprint(
        self,
        gmap: GridMap,
        robot_xy: tuple[float, float],
        radius_m: float = 0.20,
        free_thresh: int = 25,
    ) -> int:
        """Mark free cells underneath the robot chassis during a stationary sweep."""
        if gmap.resolution <= 0.0 or gmap.height <= 0 or gmap.width <= 0:
            return 0
        rx, ry = robot_xy
        rc, rr = world_to_grid(gmap, rx, ry)
        r_cells = max(1, math.ceil(radius_m / gmap.resolution))
        before = len(self.seen)
        for row in range(max(0, rr - r_cells), min(gmap.height, rr + r_cells + 1)):
            for col in range(max(0, rc - r_cells), min(gmap.width, rc + r_cells + 1)):
                val = int(gmap.grid[row, col])
                if 0 <= val <= free_thresh:
                    wx, wy = grid_to_world(gmap, col, row)
                    if math.hypot(wx - rx, wy - ry) <= radius_m:
                        self.seen.add(self._cell(wx, wy))
        return len(self.seen) - before

    def _raycast_fov_cells(
        self,
        gmap: GridMap,
        robot_pose: tuple[float, float, float],
        pan_rad: float,
        min_range_m: float,
        max_range_m: float,
        half_fov_deg: float,
        num_rays: int,
        free_thresh: int = 25,
        occ_thresh: int = 50,
    ) -> set[tuple[int, int]]:
        if gmap.resolution <= 0.0 or gmap.width <= 0 or gmap.height <= 0:
            return set()
        rx, ry, ryaw = robot_pose
        base_yaw = ryaw + pan_rad
        half_fov = math.radians(half_fov_deg)
        step = max(0.02, min(self.res * 0.5, gmap.resolution * 0.5))
        visible: set[tuple[int, int]] = set()
        n = max(1, int(num_rays))
        for i in range(n):
            frac = 0.0 if n == 1 else (i / (n - 1)) * 2.0 - 1.0
            ray_yaw = base_yaw + frac * half_fov
            cos_y = math.cos(ray_yaw)
            sin_y = math.sin(ray_yaw)
            d = step
            while d <= max_range_m + 1e-6:
                wx = rx + d * cos_y
                wy = ry + d * sin_y
                col, row = world_to_grid(gmap, wx, wy)
                if not (0 <= row < gmap.height and 0 <= col < gmap.width):
                    break
                val = int(gmap.grid[row, col])
                if val == -1 or val >= occ_thresh:
                    break
                if val <= free_thresh and d >= min_range_m:
                    visible.add(self._cell(wx, wy))
                d += step
        return visible

    def mark_fov(
        self,
        gmap: GridMap,
        robot_pose: tuple[float, float, float],
        pan_rad: float = 0.0,
        min_range_m: float = 0.30,
        max_range_m: float = 1.50,
        half_fov_deg: float = 26.0,
        num_rays: int = 17,
    ) -> int:
        visible = self._raycast_fov_cells(
            gmap, robot_pose, pan_rad, min_range_m, max_range_m, half_fov_deg, num_rays
        )
        before = len(self.seen)
        self.seen.update(visible)
        return len(self.seen) - before

    def score_pan_angle(
        self,
        gmap: GridMap,
        robot_pose: tuple[float, float, float],
        pan_rad: float,
        home_pose: tuple[float, float, float] | None = None,
        max_radius_m: float = 10.0,
        forward_half_angle_deg: float = 90.0,
        min_range_m: float = 0.30,
        max_range_m: float = 1.50,
        half_fov_deg: float = 26.0,
        num_rays: int = 11,
    ) -> int:
        visible = self._raycast_fov_cells(
            gmap, robot_pose, pan_rad, min_range_m, max_range_m, half_fov_deg, num_rays
        )
        count = 0
        for cx, cy in visible:
            if (cx, cy) in self.seen:
                continue
            wx = (cx + 0.5) * self.res
            wy = (cy + 0.5) * self.res
            if is_point_in_mission_sector(wx, wy, home_pose, max_radius_m, forward_half_angle_deg):
                count += 1
        return count


def plan_smart_pan_angles(
    coverage: VisualCoverageGrid,
    gmap: GridMap,
    robot_pose: tuple[float, float, float],
    home_pose: tuple[float, float, float] | None = None,
    max_radius_m: float = 10.0,
    forward_half_angle_deg: float = 90.0,
    cam_range_m: float = 1.50,
    min_range_m: float = 0.30,
    candidate_degs: tuple[float, ...] = (0.0, 40.0, 80.0, -40.0, -80.0),
    min_new_cells: int = 6,
    always_include_center: bool = False,
    center_min_new_cells: int = 4,
    force_full_sweep: bool = False,
) -> list[float]:
    """Select only arm-pan angles that reveal unseen in-sector free space."""
    if force_full_sweep:
        center = [0.0] if any(abs(deg) < 1e-6 for deg in candidate_degs) else []
        pos_all = sorted(deg for deg in candidate_degs if deg > 1e-6)
        neg_all = sorted((deg for deg in candidate_degs if deg < -1e-6), reverse=True)
        return center + pos_all + neg_all
    chosen: list[float] = []
    pos_angles: list[float] = []
    neg_angles: list[float] = []
    for deg in candidate_degs:
        score = coverage.score_pan_angle(
            gmap,
            robot_pose,
            math.radians(deg),
            home_pose=home_pose,
            max_radius_m=max_radius_m,
            forward_half_angle_deg=forward_half_angle_deg,
            min_range_m=min_range_m,
            max_range_m=cam_range_m,
        )
        if abs(deg) < 1e-6:
            if always_include_center or score >= center_min_new_cells:
                chosen.append(0.0)
            continue
        if score >= min_new_cells:
            if deg > 0.0:
                pos_angles.append(deg)
            else:
                neg_angles.append(deg)
    pos_angles.sort()
    neg_angles.sort(reverse=True)
    chosen.extend(pos_angles)
    chosen.extend(neg_angles)
    return chosen


def find_visual_viewpoints(
    gmap: GridMap,
    coverage: VisualCoverageGrid,
    robot_pose: tuple[float, float, float],
    blacklist: list[tuple[float, float]],
    min_clearance_m: float = 0.20,
    cam_range_m: float = 1.50,
    min_unseen_cells: int = 5,
    min_goal_dist_m: float = 0.35,
    blacklist_radius_m: float = 0.30,
    home_pose: tuple[float, float, float] | None = None,
    max_radius_m: float = 10.0,
    forward_half_angle_deg: float = 90.0,
    free_thresh: int = 25,
    occ_thresh: int = 50,
) -> list[FrontierCandidate]:
    """Plan safe line-of-sight observation poses for unseen free-space pockets."""
    gmap = downsample_grid_map(gmap)
    if gmap.height < 3 or gmap.width < 3 or gmap.resolution <= 0.0:
        return []

    grid = gmap.grid
    free = (grid >= 0) & (grid <= free_thresh)
    occupied = grid >= occ_thresh
    max_cells = max(12, math.ceil(0.6 / gmap.resolution))
    clear_cells = compute_obstacle_clearance_cells(occupied, max_cells=max_cells)
    wall_margin_cells = max(1, math.ceil(0.10 / gmap.resolution))
    inspectable = free & (clear_cells >= wall_margin_cells)

    rows, cols = np.nonzero(inspectable)
    unseen_coarse: set[tuple[int, int]] = set()
    for r, c in zip(rows, cols):
        wx, wy = grid_to_world(gmap, int(c), int(r))
        if not is_point_in_mission_sector(wx, wy, home_pose, max_radius_m, forward_half_angle_deg):
            continue
        cell = coverage._cell(wx, wy)
        if cell not in coverage.seen:
            unseen_coarse.add(cell)

    if len(unseen_coarse) < min_unseen_cells:
        return []

    min_cx = min(c[0] for c in unseen_coarse)
    min_cy = min(c[1] for c in unseen_coarse)
    max_cx = max(c[0] for c in unseen_coarse)
    max_cy = max(c[1] for c in unseen_coarse)
    mask = np.zeros((max_cy - min_cy + 1, max_cx - min_cx + 1), dtype=bool)
    for cx, cy in unseen_coarse:
        mask[cy - min_cy, cx - min_cx] = True

    clusters = _cluster_frontier_cells(mask)
    rx, ry, ryaw = robot_pose
    radii = (0.70 * cam_range_m, 0.50 * cam_range_m, 0.35 * cam_range_m, 0.22 * cam_range_m)
    stand_tiers = (
        (max(min_clearance_m, 0.25), max(min_goal_dist_m, 0.45)),
        (min_clearance_m, min_goal_dist_m),
    )
    candidates: list[FrontierCandidate] = []

    def _stand_pose_in_bounds(vx: float, vy: float) -> bool:
        if home_pose is None:
            return True
        hx, hy, hyaw = home_pose
        dx_h = vx - hx
        dy_h = vy - hy
        if max_radius_m > 0.0 and math.hypot(dx_h, dy_h) > max_radius_m:
            return False
        if 0.0 < forward_half_angle_deg < 180.0:
            along_home = dx_h * math.cos(hyaw) + dy_h * math.sin(hyaw)
            if along_home < -0.10:
                return False
        return True

    def _estimate_sweep_gain(vx: float, vy: float, gyaw: float) -> int:
        seen_est: set[tuple[int, int]] = set()
        for pan_deg in (-80.0, -40.0, 0.0, 40.0, 80.0):
            vis = coverage._raycast_fov_cells(
                gmap,
                (vx, vy, gyaw),
                math.radians(pan_deg),
                min_range_m=0.20,
                max_range_m=cam_range_m,
                half_fov_deg=26.0,
                num_rays=5,
                free_thresh=free_thresh,
                occ_thresh=occ_thresh,
            )
            for cell in vis:
                if cell not in coverage.seen and cell not in seen_est:
                    wx = (cell[0] + 0.5) * coverage.res
                    wy = (cell[1] + 0.5) * coverage.res
                    if is_point_in_mission_sector(wx, wy, home_pose, max_radius_m, forward_half_angle_deg):
                        seen_est.add(cell)
        return len(seen_est)

    for cluster in clusters:
        if len(cluster) < min_unseen_cells:
            continue
        mean_r = sum(r for r, _ in cluster) / len(cluster)
        mean_c = sum(c for _, c in cluster) / len(cluster)
        ar, ac = min(cluster, key=lambda rc: (rc[0] - mean_r) ** 2 + (rc[1] - mean_c) ** 2)
        ux = (min_cx + ac + 0.5) * coverage.res
        uy = (min_cy + ar + 0.5) * coverage.res

        if any(math.hypot(ux - bx, uy - by) <= blacklist_radius_m for bx, by in blacklist):
            continue

        best_pose: tuple[float, float, float, float, float, float] | None = None
        for tier_clear, tier_min_dist in stand_tiers:
            min_clear_cells = max(1, math.ceil(tier_clear / gmap.resolution))
            safe_free = free & (clear_cells >= min_clear_cells)
            for rad in radii:
                for k in range(16):
                    ang = (2.0 * math.pi * k) / 16.0
                    vx = ux + rad * math.cos(ang)
                    vy = uy + rad * math.sin(ang)
                    if not _stand_pose_in_bounds(vx, vy):
                        continue
                    vc, vr = world_to_grid(gmap, vx, vy)
                    if not (0 <= vr < gmap.height and 0 <= vc < gmap.width):
                        continue
                    if not safe_free[vr, vc]:
                        continue
                    dist_m = math.hypot(vx - rx, vy - ry)
                    if dist_m < tier_min_dist:
                        continue
                    if any(math.hypot(vx - bx, vy - by) <= blacklist_radius_m for bx, by in blacklist):
                        continue
                    if not has_line_of_sight(gmap, (vx, vy), (ux, uy), occ_thresh=occ_thresh):
                        continue
                    gyaw = math.atan2(uy - vy, ux - vx)
                    bearing_rad = abs(wrap_angle(math.atan2(vy - ry, vx - rx) - ryaw))
                    clearance_m = float(clear_cells[vr, vc]) * gmap.resolution
                    gain = _estimate_sweep_gain(vx, vy, gyaw)
                    score = (
                        dist_m
                        + 1.00 * (bearing_rad / math.pi)
                        - 0.35 * min(clearance_m, 0.50)
                        - 0.02 * min(gain, 40)
                    )
                    if best_pose is None or score < best_pose[0]:
                        best_pose = (score, vx, vy, gyaw, clearance_m, dist_m)
            if best_pose is not None:
                break

        if best_pose is None:
            continue
        score, vx, vy, gyaw, clearance_m, dist_m = best_pose
        bearing_rad = abs(wrap_angle(math.atan2(vy - ry, vx - rx) - ryaw))
        cost = score - 0.015 * min(len(cluster), 30)
        candidates.append(
            FrontierCandidate(
                gx=vx,
                gy=vy,
                gyaw=gyaw,
                anchor_x=ux,
                anchor_y=uy,
                size=len(cluster),
                clearance_m=clearance_m,
                dist_m=dist_m,
                bearing_rad=bearing_rad,
                cost=cost,
                kind="viewpoint",
            )
        )

    candidates.sort(key=lambda c: (0 if c.bearing_rad <= math.radians(105.0) else 1, c.cost))
    return candidates


def is_patrol_red_detection(
    detection,
    image_height: int,
    min_bottom_frac: float = 0.05,
    min_dim_px: int = 10,
    min_aspect: float = 0.40,
) -> bool:
    """Filter patrol-time red sightings to floor-level, compact block candidates."""
    if detection is None or image_height <= 0:
        return False
    _, bounds = detection
    if len(bounds) != 4:
        return False
    _, y, w, h = bounds
    if w <= 0 or h <= 0:
        return False
    if min(w, h) < min_dim_px:
        return False
    if (y + h) < min_bottom_frac * image_height:
        return False
    if (min(w, h) / float(max(w, h))) < min_aspect:
        return False
    return True


def should_trigger_patrol_stop(
    detection,
    image_height: int,
    streak: int,
    big_dim_px: int = 22,
    min_streak: int = 2,
    min_bottom_frac: float = 0.18,
) -> bool:
    """Trigger fast patrol braking on 1 large red candidate or min_streak consecutive frames."""
    if not is_patrol_red_detection(detection, image_height, min_bottom_frac=min_bottom_frac):
        return False
    _, (_, _, w, h) = detection
    return min(w, h) >= big_dim_px or streak >= min_streak


def plan_brake_confirm_pan_order(
    last_det,
    image_width: int = 640,
    deadband_frac: float = 0.08,
) -> tuple[float, ...]:
    """Return arm pan angles (+deg = left, -deg = right) prioritized toward where last_det exited."""
    if last_det is None or image_width <= 0:
        return (0.0, 35.0, -35.0, 65.0, -65.0, 90.0, -90.0)
    cx = 0.5 * float(image_width)
    dx = float(last_det[0][0]) - cx
    deadband = deadband_frac * float(image_width)
    if dx < -deadband:
        return (0.0, 35.0, 65.0, 90.0, -35.0, -65.0)
    if dx > deadband:
        return (0.0, -35.0, -65.0, -90.0, 35.0, 65.0)
    return (0.0, 35.0, -35.0, 65.0, -65.0, 90.0, -90.0)


def estimate_red_target_world(
    gmap: GridMap,
    robot_pose: tuple[float, float, float],
    detection,
    pan_deg: float = 0.0,
    image_width: int = 640,
    fx: float = 473.4507,
    cx: float = 323.5512,
    block_width_m: float = 0.04,
    occ_thresh: int = 50,
) -> tuple[float, float, float, float]:
    """Estimate red block world pose (tx, ty, dist_m, world_yaw) via pinhole size + wall clip."""
    rx, ry, ryaw = robot_pose
    center, bounds = detection
    target_x = float(center[0])
    box_w = max(1.0, float(bounds[2]))
    _ = image_width  # fx/cx are expected in image_width pixel coordinates
    cam_bearing = math.atan2(cx - target_x, fx)
    world_yaw = wrap_angle(ryaw + math.radians(pan_deg) + cam_bearing)

    d_est = max(0.30, min(1.80, (fx * block_width_m) / box_w))
    d_final = d_est
    if gmap.resolution > 0.0 and gmap.width > 0 and gmap.height > 0:
        step = max(0.02, 0.5 * gmap.resolution)
        cos_y = math.cos(world_yaw)
        sin_y = math.sin(world_yaw)
        d = 0.15
        while d <= d_est:
            wx = rx + d * cos_y
            wy = ry + d * sin_y
            col, row = world_to_grid(gmap, wx, wy)
            if not (0 <= row < gmap.height and 0 <= col < gmap.width) or int(gmap.grid[row, col]) >= occ_thresh:
                d_final = max(0.15, d - 0.10)
                break
            d += step

    tx = rx + d_final * math.cos(world_yaw)
    ty = ry + d_final * math.sin(world_yaw)
    return (tx, ty, d_final, world_yaw)


class TargetMemory:
    """Multi-view bearing ray memory with 2D least-squares triangulation and recovery state."""

    def __init__(self, max_rays: int = 12) -> None:
        self.max_rays = int(max_rays)
        self.rays: list[tuple[float, float, float, float, float]] = []  # (ox, oy, world_yaw, px, py)
        self.est_xy: tuple[float, float] | None = None
        self.method: str = "none"  # "none" | "pinhole" | "triangulated"
        self.parallax_deg: float = 0.0
        self.failed_pick_attempts: int = 0
        self.failed_poses: list[tuple[float, float]] = []
        self.cooldown_until: float = 0.0
        self.abandoned: bool = False

    def clear(self) -> None:
        self.rays.clear()
        self.est_xy = None
        self.method = "none"
        self.parallax_deg = 0.0
        self.failed_pick_attempts = 0
        self.failed_poses.clear()
        self.cooldown_until = 0.0
        self.abandoned = False

    def has_target(self) -> bool:
        return self.est_xy is not None and not self.abandoned

    def add_observation(
        self,
        gmap: GridMap,
        robot_pose: tuple[float, float, float],
        detection,
        pan_deg: float = 0.0,
        image_width: int = 640,
        fx: float = 473.4507,
        cx: float = 323.5512,
    ) -> tuple[float, float, str]:
        rx, ry, _ = robot_pose
        px, py, dist_m, world_yaw = estimate_red_target_world(
            gmap, robot_pose, detection, pan_deg=pan_deg, image_width=image_width, fx=fx, cx=cx
        )
        # If new bearing ray disagrees sharply with remembered position (> 0.55m), target moved -> reset
        if self.est_xy is not None:
            nx = -math.sin(world_yaw)
            ny = math.cos(world_yaw)
            perp = abs(nx * (self.est_xy[0] - rx) + ny * (self.est_xy[1] - ry))
            if perp > 0.55:
                self.clear()

        should_append = not self.rays
        if not should_append:
            lox, loy, lyaw, _, _ = self.rays[-1]
            if math.hypot(rx - lox, ry - loy) >= 0.10 or abs(wrap_angle(world_yaw - lyaw)) >= math.radians(4.0):
                should_append = True
        if should_append:
            self.rays.append((rx, ry, world_yaw, px, py))
            if len(self.rays) > self.max_rays:
                self.rays = self.rays[-self.max_rays :]
        else:
            # Refresh last ray pinhole estimate if closer view
            lox, loy, lyaw, lpx, lpy = self.rays[-1]
            if dist_m < math.hypot(lpx - lox, lpy - loy):
                self.rays[-1] = (rx, ry, world_yaw, px, py)

        self._recompute()
        assert self.est_xy is not None
        return (self.est_xy[0], self.est_xy[1], self.method)

    def _recompute(self) -> None:
        if not self.rays:
            self.est_xy = None
            self.method = "none"
            self.parallax_deg = 0.0
            return

        # Compute max pairwise parallax among rays separated by baseline >= 0.12m
        max_sin = 0.0
        for i in range(len(self.rays)):
            ox1, oy1, y1, _, _ = self.rays[i]
            for j in range(i + 1, len(self.rays)):
                ox2, oy2, y2, _, _ = self.rays[j]
                if math.hypot(ox2 - ox1, oy2 - oy1) >= 0.12:
                    s = abs(math.sin(y1 - y2))
                    if s > max_sin:
                        max_sin = s

        if len(self.rays) >= 2 and max_sin >= math.sin(math.radians(10.0)):
            a00 = a01 = a11 = b0 = b1 = 0.0
            for ox, oy, yaw, _, _ in self.rays:
                nx = -math.sin(yaw)
                ny = math.cos(yaw)
                c = nx * ox + ny * oy
                a00 += nx * nx
                a01 += nx * ny
                a11 += ny * ny
                b0 += nx * c
                b1 += ny * c
            det = a00 * a11 - a01 * a01
            if det > 1e-6:
                tx = (a11 * b0 - a01 * b1) / det
                ty = (a00 * b1 - a01 * b0) / det
                lox, loy, lyaw, _, _ = self.rays[-1]
                fwd_latest = (tx - lox) * math.cos(lyaw) + (ty - loy) * math.sin(lyaw)
                dist_latest = math.hypot(tx - lox, ty - loy)
                in_front = sum(
                    1
                    for ox, oy, yaw, _, _ in self.rays
                    if (tx - ox) * math.cos(yaw) + (ty - oy) * math.sin(yaw) > 0.08
                )
                if fwd_latest > 0.08 and 0.15 <= dist_latest <= 2.50 and in_front * 2 >= len(self.rays):
                    self.est_xy = (tx, ty)
                    self.method = "triangulated"
                    self.parallax_deg = math.degrees(math.asin(min(1.0, max_sin)))
                    return

        # Fallback: inverse-distance-weighted average of pinhole estimates
        w_sum = sx = sy = 0.0
        for ox, oy, _, px, py in self.rays:
            d = max(0.25, math.hypot(px - ox, py - oy))
            w = 1.0 / d
            w_sum += w
            sx += w * px
            sy += w * py
        self.est_xy = (sx / w_sum, sy / w_sum)
        self.method = "pinhole"
        self.parallax_deg = 0.0

    def record_failure(
        self,
        now_s: float,
        failed_pose: tuple[float, float] | None = None,
        cooldown_s: float = 3.0,
        max_failures: int = 3,
    ) -> bool:
        self.failed_pick_attempts += 1
        if failed_pose is not None:
            self.failed_poses.append((float(failed_pose[0]), float(failed_pose[1])))
        self.cooldown_until = now_s + cooldown_s
        if self.failed_pick_attempts >= max_failures:
            self.abandoned = True
        return self.abandoned


def is_direct_approach_clear(
    gmap: GridMap,
    robot_pose: tuple[float, float, float],
    target_xy: tuple[float, float],
    front_scan_dist: float = math.inf,
    half_width_m: float = 0.14,
    max_direct_dist_m: float = 0.70,
    max_direct_bearing_deg: float = 25.0,
    occ_thresh: int = 50,
) -> tuple[bool, str]:
    """Check whether robot can drive straight to target_xy for visual pick safely."""
    rx, ry, ryaw = robot_pose
    tx, ty = target_xy
    dx = tx - rx
    dy = ty - ry
    dist = math.hypot(dx, dy)
    if dist > max_direct_dist_m:
        return (False, "too_far")
    if dist > 1e-6:
        bearing = abs(wrap_angle(math.atan2(dy, dx) - ryaw))
        if bearing > math.radians(max_direct_bearing_deg):
            return (False, "off_angle")
    if front_scan_dist < max(0.20, dist - 0.12):
        return (False, "scan_obstacle")
    if gmap.resolution > 0.0 and gmap.width > 0 and gmap.height > 0 and dist > 0.08:
        seg_len = max(0.05, dist - 0.10)
        ux = dx / dist
        uy = dy / dist
        lx = -uy
        ly = ux
        for off in (-half_width_m, -0.5 * half_width_m, 0.0, 0.5 * half_width_m, half_width_m):
            p0 = (rx + off * lx, ry + off * ly)
            p1 = (rx + seg_len * ux + off * lx, ry + seg_len * uy + off * ly)
            if not has_line_of_sight(gmap, p0, p1, occ_thresh=occ_thresh):
                return (False, "map_obstacle")
    return (True, "clear")


def plan_pregrasp_pose(
    gmap: GridMap,
    robot_pose: tuple[float, float, float],
    target_xy: tuple[float, float],
    blacklist: list[tuple[float, float]],
    min_clearance_m: float = 0.20,
    free_thresh: int = 25,
    occ_thresh: int = 50,
    blacklist_radius_m: float = 0.22,
    home_pose: tuple[float, float, float] | None = None,
    max_radius_m: float = 0.0,
    forward_half_angle_deg: float = 180.0,
    edge_margin_m: float = 0.14,
) -> tuple[float, float, float, float] | None:
    """Find an obstacle-free staging pose (gx, gy, gyaw, clearance_m) facing target_xy."""
    gmap = downsample_grid_map(gmap)
    if gmap.height < 3 or gmap.width < 3 or gmap.resolution <= 0.0:
        return None
    grid = gmap.grid
    free = (grid >= 0) & (grid <= free_thresh)
    occupied = grid >= occ_thresh
    max_cells = max(12, math.ceil(0.6 / gmap.resolution))
    clear_cells = compute_obstacle_clearance_cells(occupied, max_cells=max_cells)

    rx, ry, ryaw = robot_pose
    tx, ty = target_xy
    tiers = (max(min_clearance_m, 0.24), max(min_clearance_m - 0.02, 0.18))
    radii = (0.48, 0.60, 0.72, 0.38)
    half_w = 0.13

    for tier_clear in tiers:
        min_clear_cells = max(1, math.ceil(tier_clear / gmap.resolution))
        safe_free = free & (clear_cells >= min_clear_cells)
        best: tuple[float, tuple[float, float, float, float]] | None = None
        for rad in radii:
            seg_len = max(0.05, rad - 0.10)
            for k in range(24):
                ang = (2.0 * math.pi * k) / 24.0
                vx = tx + rad * math.cos(ang)
                vy = ty + rad * math.sin(ang)
                vc, vr = world_to_grid(gmap, vx, vy)
                if not (0 <= vr < gmap.height and 0 <= vc < gmap.width):
                    continue
                if not safe_free[vr, vc]:
                    continue
                if any(math.hypot(vx - bx, vy - by) <= blacklist_radius_m for bx, by in blacklist):
                    continue
                if not is_point_in_mission_sector(vx, vy, home_pose, max_radius_m, forward_half_angle_deg):
                    continue
                if edge_margin_m > 0.0 and is_pose_near_map_edge(gmap, (vx, vy, 0.0), margin_m=edge_margin_m)[0]:
                    continue
                gyaw = math.atan2(ty - vy, tx - vx)
                ux = math.cos(gyaw)
                uy = math.sin(gyaw)
                lx = -uy
                ly = ux
                corridor_ok = True
                for off in (-half_w, -0.5 * half_w, 0.0, 0.5 * half_w, half_w):
                    p0 = (vx + off * lx, vy + off * ly)
                    p1 = (vx + seg_len * ux + off * lx, vy + seg_len * uy + off * ly)
                    if not has_line_of_sight(gmap, p0, p1, occ_thresh=occ_thresh):
                        corridor_ok = False
                        break
                if not corridor_ok:
                    continue
                dist_from_robot = math.hypot(vx - rx, vy - ry)
                bearing = abs(wrap_angle(math.atan2(vy - ry, vx - rx) - ryaw))
                clearance_m = float(clear_cells[vr, vc]) * gmap.resolution
                score = (
                    dist_from_robot
                    + 0.85 * (bearing / math.pi)
                    + 0.50 * abs(rad - 0.50)
                    - 0.40 * min(clearance_m, 0.50)
                )
                if best is None or score < best[0]:
                    best = (score, (vx, vy, gyaw, clearance_m))
        if best is not None:
            return best[1]
    return None


def find_frontier_candidates(
    gmap: GridMap,
    robot_pose: tuple[float, float, float],
    blacklist: list[tuple[float, float]],
    min_clearance_m: float = 0.20,
    min_frontier_cells: int = 5,
    min_goal_dist_m: float = 0.35,
    blacklist_radius_m: float = 0.25,
    free_thresh: int = 25,
    occ_thresh: int = 50,
    home_pose: tuple[float, float, float] | None = None,
    max_radius_m: float = 0.0,
    forward_half_angle_deg: float = 90.0,
) -> list[FrontierCandidate]:
    """Find and rank Ackermann-friendly frontier candidates from an occupancy grid."""
    gmap = downsample_grid_map(gmap)
    if gmap.height < 3 or gmap.width < 3 or gmap.resolution <= 0.0:
        return []

    grid = gmap.grid
    free = (grid >= 0) & (grid <= free_thresh)
    unknown = grid == -1
    occupied = grid >= occ_thresh

    max_cells = max(12, math.ceil(0.6 / gmap.resolution))
    clear_cells = compute_obstacle_clearance_cells(occupied, max_cells=max_cells)
    min_clear_cells = max(1, math.ceil(min_clearance_m / gmap.resolution))
    safe_free = free & (clear_cells >= min_clear_cells)

    unknown_neighbor = (
        unknown[:-2, 1:-1] | unknown[2:, 1:-1] | unknown[1:-1, :-2] | unknown[1:-1, 2:]
    )
    frontier_mask = np.zeros_like(safe_free, dtype=bool)
    frontier_mask[1:-1, 1:-1] = safe_free[1:-1, 1:-1] & unknown_neighbor

    clusters = _cluster_frontier_cells(frontier_mask)
    rx, ry, ryaw = robot_pose
    candidates: list[FrontierCandidate] = []

    for cluster in clusters:
        if len(cluster) < min_frontier_cells:
            continue
        mean_r = sum(r for r, _ in cluster) / len(cluster)
        mean_c = sum(c for _, c in cluster) / len(cluster)
        ar, ac = min(cluster, key=lambda rc: (rc[0] - mean_r) ** 2 + (rc[1] - mean_c) ** 2)
        anchor_x, anchor_y = grid_to_world(gmap, ac, ar)

        ux, uy = _outward_unknown_vector(gmap, cluster, unknown, (rx, ry), (anchor_x, anchor_y))
        gx, gy, clearance_m = _pull_goal_into_safe_free(
            gmap, ar, ac, (anchor_x, anchor_y), ux, uy, safe_free, clear_cells
        )
        gyaw = math.atan2(uy, ux)
        probe_x = gx + 0.40 * math.cos(gyaw)
        probe_y = gy + 0.40 * math.sin(gyaw)
        if not has_line_of_sight(gmap, (gx, gy), (probe_x, probe_y), occ_thresh=occ_thresh):
            gyaw = math.atan2(gy - ry, gx - rx)

        dist_m = math.hypot(gx - rx, gy - ry)
        if dist_m < min_goal_dist_m:
            continue
        if not is_point_in_mission_sector(gx, gy, home_pose, max_radius_m, forward_half_angle_deg):
            continue
        bearing_rad = abs(wrap_angle(math.atan2(gy - ry, gx - rx) - ryaw))
        if bearing_rad > math.radians(120.0) and dist_m < 0.85:
            continue
        if any(
            math.hypot(gx - bx, gy - by) <= blacklist_radius_m
            or math.hypot(anchor_x - bx, anchor_y - by) <= blacklist_radius_m
            for bx, by in blacklist
        ):
            continue

        cost = (
            dist_m
            + 1.20 * (bearing_rad / math.pi)
            - 0.02 * min(len(cluster), 25)
            - 0.35 * min(clearance_m, 0.50)
        )
        candidates.append(
            FrontierCandidate(
                gx=gx,
                gy=gy,
                gyaw=gyaw,
                anchor_x=anchor_x,
                anchor_y=anchor_y,
                size=len(cluster),
                clearance_m=clearance_m,
                dist_m=dist_m,
                bearing_rad=bearing_rad,
                cost=cost,
            )
        )

    candidates.sort(key=lambda c: (0 if c.bearing_rad <= math.radians(105.0) else 1, c.cost))
    return candidates


def is_rear_unsafe_to_reverse(
    gmap: GridMap,
    robot_pose: tuple[float, float, float],
    check_min_m: float = 0.16,
    check_max_m: float = 0.26,
    half_width_m: float = 0.08,
) -> tuple[bool, str]:
    """Check if the corridor behind the robot is unknown (-1/out-of-bounds) or occupied."""
    if gmap.resolution <= 0.0 or gmap.height == 0 or gmap.width == 0:
        return (True, "unknown")
    rx, ry, ryaw = robot_pose
    bx, by = -math.cos(ryaw), -math.sin(ryaw)
    lx, ly = -math.sin(ryaw), math.cos(ryaw)
    step = 0.05
    n_long = max(1, int(round((check_max_m - check_min_m) / step)) + 1)
    n_lat = max(1, int(round((2.0 * half_width_m) / step)) + 1)
    saw_unknown = False

    for i in range(n_long):
        d = check_min_m + i * step
        for j in range(n_lat):
            s = -half_width_m + j * step
            wx = rx + d * bx + s * lx
            wy = ry + d * by + s * ly
            col, row = world_to_grid(gmap, wx, wy)
            if not (0 <= row < gmap.height and 0 <= col < gmap.width):
                saw_unknown = True
                continue
            val = int(gmap.grid[row, col])
            if val >= 50:
                return (True, "obstacle")
            if val == -1:
                saw_unknown = True

    if saw_unknown:
        return (True, "unknown")
    return (False, "free")


def is_corridor_unsafe(
    gmap: GridMap,
    robot_pose: tuple[float, float, float],
    direction: int,
    check_min_m: float = 0.16,
    check_max_m: float = 0.32,
    half_width_m: float = 0.15,
) -> tuple[bool, str]:
    """Check forward (direction=+1) or reverse (direction=-1) corridor for obstacle or unknown cells."""
    if gmap.resolution <= 0.0 or gmap.height == 0 or gmap.width == 0:
        return (True, "unknown")
    rx, ry, ryaw = robot_pose
    sign = 1.0 if direction >= 0 else -1.0
    dx, dy = sign * math.cos(ryaw), sign * math.sin(ryaw)
    lx, ly = -math.sin(ryaw), math.cos(ryaw)
    step = 0.05
    n_long = max(1, int(round((check_max_m - check_min_m) / step)) + 1)
    n_lat = max(1, int(round((2.0 * half_width_m) / step)) + 1)
    saw_unknown = False

    for i in range(n_long):
        d = check_min_m + i * step
        for j in range(n_lat):
            s = -half_width_m + j * step
            wx = rx + d * dx + s * lx
            wy = ry + d * dy + s * ly
            col, row = world_to_grid(gmap, wx, wy)
            if not (0 <= row < gmap.height and 0 <= col < gmap.width):
                saw_unknown = True
                continue
            val = int(gmap.grid[row, col])
            if val >= 50:
                return (True, "obstacle")
            if val == -1:
                saw_unknown = True

    if saw_unknown:
        return (True, "unknown")
    return (False, "free")


def choose_multipoint_leg(
    gmap: GridMap,
    cur_pose: tuple[float, float, float],
    target_yaw: float,
    prev_direction: int = 0,
    front_scan_dist: float = math.inf,
    lin_speed: float = 0.11,
    ang_speed: float = 0.55,
    forward_clear_m: float = 0.24,
) -> tuple[int, float, float] | None:
    """Choose the next alternating reverse/forward Ackermann lock leg toward target_yaw."""
    yaw_err = wrap_angle(target_yaw - cur_pose[2])
    turn_sign = 1.0 if yaw_err >= 0.0 else -1.0

    # Tier 1: normal clearance
    rev_ok = not is_corridor_unsafe(
        gmap, cur_pose, direction=-1, check_min_m=0.16, check_max_m=0.30, half_width_m=0.14
    )[0]
    fwd_ok = (front_scan_dist >= forward_clear_m) and (
        not is_corridor_unsafe(
            gmap, cur_pose, direction=1, check_min_m=0.16, check_max_m=0.30, half_width_m=0.14
        )[0]
    )

    # Tier 2: tight wall-graze escape fallback (only when Tier 1 blocks both directions)
    if not rev_ok and not fwd_ok:
        rev_unsafe, _ = is_corridor_unsafe(
            gmap, cur_pose, direction=-1, check_min_m=0.14, check_max_m=0.25, half_width_m=0.10
        )
        rev_ok = not rev_unsafe
        fwd_unsafe, fwd_reason = is_corridor_unsafe(
            gmap, cur_pose, direction=1, check_min_m=0.14, check_max_m=0.22, half_width_m=0.10
        )
        fwd_ok = (front_scan_dist >= min(forward_clear_m, 0.20)) and not (
            fwd_unsafe and fwd_reason == "obstacle"
        )

    if prev_direction == -1:
        order = (1, -1)
    elif prev_direction == 1:
        order = (-1, 1)
    else:
        order = (-1, 1)

    direction = 0
    for cand in order:
        if (cand == -1 and rev_ok) or (cand == 1 and fwd_ok):
            direction = cand
            break
    if direction == 0:
        return None
    return (direction, float(direction) * lin_speed, turn_sign * ang_speed)


def compute_return_approach_yaw(
    cur_pose: tuple[float, float, float],
    home_pose: tuple[float, float, float],
) -> float:
    """Return direct arrival heading from cur_pose toward home_pose (no forced end U-turn)."""
    hx, hy = home_pose[0], home_pose[1]
    cx, cy, cyaw = cur_pose
    if math.hypot(hx - cx, hy - cy) > 0.05:
        return math.atan2(hy - cy, hx - cx)
    return cyaw


def compute_home_crawl_cmd(
    gmap: GridMap,
    cur_pose: tuple[float, float, float],
    home_xy: tuple[float, float],
    front_scan_dist: float = math.inf,
    arrive_dist_m: float = 0.08,
    front_stop_m: float = 0.22,
) -> tuple[float, float, str]:
    """Compute a collision-safe final low-speed forward command to close into home_xy."""
    cx, cy, cyaw = cur_pose
    hx, hy = home_xy
    dist = math.hypot(hx - cx, hy - cy)
    if dist <= arrive_dist_m:
        return (0.0, 0.0, "arrived")
    yaw_err = wrap_angle(math.atan2(hy - cy, hx - cx) - cyaw)
    if abs(yaw_err) > math.radians(40.0):
        return (0.0, 0.0, "need_turn")
    if front_scan_dist < front_stop_m:
        return (0.0, 0.0, "scan_blocked")
    unsafe, reason = is_corridor_unsafe(
        gmap, cur_pose, direction=1, check_min_m=0.14, check_max_m=0.22, half_width_m=0.12
    )
    if unsafe and reason == "obstacle":
        return (0.0, 0.0, "map_blocked")
    vx = 0.12 if dist > 0.45 else (0.10 if dist > 0.25 else 0.08)
    return (vx, max(-0.45, min(0.45, 1.2 * yaw_err)), "crawl")


def is_direct_home_corridor_clear(
    gmap: GridMap,
    cur_pose: tuple[float, float, float],
    home_xy: tuple[float, float],
    front_scan_dist: float = math.inf,
    max_dist_m: float = 1.60,
    half_width_m: float = 0.13,
    max_angle_deg: float = 45.0,
    occ_thresh: int = 50,
) -> bool:
    """Return True if home_xy is ahead, within max_dist_m, and the straight corridor is obstacle-free."""
    cx, cy, cyaw = cur_pose
    hx, hy = home_xy
    dist = math.hypot(hx - cx, hy - cy)
    if dist <= 0.08 or dist > max_dist_m:
        return False
    to_home = math.atan2(hy - cy, hx - cx)
    if abs(wrap_angle(to_home - cyaw)) > math.radians(max_angle_deg):
        return False
    if front_scan_dist < min(0.24, dist):
        return False
    ux = math.cos(to_home)
    uy = math.sin(to_home)
    lx = -uy
    ly = ux
    seg_len = max(0.05, dist - 0.10)
    for off in (-half_width_m, -0.5 * half_width_m, 0.0, 0.5 * half_width_m, half_width_m):
        p0 = (cx + off * lx, cy + off * ly)
        p1 = (cx + seg_len * ux + off * lx, cy + seg_len * uy + off * ly)
        if not has_line_of_sight(gmap, p0, p1, occ_thresh=occ_thresh):
            return False
    return True


def is_frontier_cleared(
    gmap: GridMap, anchor_x: float, anchor_y: float, check_radius_m: float = 0.35
) -> bool:
    """Return True if no unknown (-1) cells remain within check_radius_m of anchor."""
    if gmap.resolution <= 0.0 or gmap.height == 0 or gmap.width == 0:
        return False
    ac, ar = world_to_grid(gmap, anchor_x, anchor_y)
    r_cells = max(1, math.ceil(check_radius_m / gmap.resolution))
    r0 = max(0, ar - r_cells)
    r1 = min(gmap.height, ar + r_cells + 1)
    c0 = max(0, ac - r_cells)
    c1 = min(gmap.width, ac + r_cells + 1)
    for row in range(r0, r1):
        for col in range(c0, c1):
            wx, wy = grid_to_world(gmap, col, row)
            if math.hypot(wx - anchor_x, wy - anchor_y) <= check_radius_m:
                if gmap.grid[row, col] == -1:
                    return False
    return True


def record_breadcrumb(
    trail: list[tuple[float, float]], pose_xy: tuple[float, float], min_step_m: float = 0.45
) -> bool:
    """Append pose_xy to trail if empty or at least min_step_m from the last sample."""
    if not trail or math.hypot(pose_xy[0] - trail[-1][0], pose_xy[1] - trail[-1][1]) >= min_step_m:
        trail.append((float(pose_xy[0]), float(pose_xy[1])))
        return True
    return False


def compute_pullout_angular_z(
    cur_pose: tuple[float, float, float],
    target_xy: tuple[float, float],
    speed_rad_s: float = 0.45,
) -> float:
    """Choose reverse angular.z sign so the car nose swings toward target_xy."""
    yaw_err = wrap_angle(math.atan2(target_xy[1] - cur_pose[1], target_xy[0] - cur_pose[0]) - cur_pose[2])
    return speed_rad_s if yaw_err >= 0.0 else -speed_rad_s


def build_return_waypoints(
    trail: list[tuple[float, float]],
    cur_xy: tuple[float, float],
    home_xy: tuple[float, float],
    min_spacing_m: float = 0.50,
) -> list[tuple[float, float]]:
    """Build intermediate safe return waypoints walking trail in reverse from current progress."""
    if not trail:
        return []
    cut_idx: int | None = None
    best_idx = 0
    best_d = math.inf
    for i, (tx, ty) in enumerate(trail):
        d = math.hypot(tx - cur_xy[0], ty - cur_xy[1])
        if d <= 0.40:
            cut_idx = i
            break
        if d < best_d:
            best_d = d
            best_idx = i
    if cut_idx is None:
        cut_idx = best_idx
    active_trail = trail[: cut_idx + 1]

    waypoints: list[tuple[float, float]] = []
    for wx, wy in reversed(active_trail):
        if math.hypot(wx - cur_xy[0], wy - cur_xy[1]) <= 0.35:
            continue
        if math.hypot(wx - home_xy[0], wy - home_xy[1]) <= 0.45:
            continue
        if waypoints and math.hypot(wx - waypoints[-1][0], wy - waypoints[-1][1]) < min_spacing_m:
            continue
        waypoints.append((wx, wy))
    return waypoints


def choose_return_turn_target(
    gmap: GridMap,
    cur_pose: tuple[float, float, float],
    home_xy: tuple[float, float],
    trail: list[tuple[float, float]],
    occ_thresh: int = 50,
) -> tuple[float, float]:
    """Pick a visible exit point to turn toward when returning home (avoids turning into walls)."""
    rx, ry, _ = cur_pose
    if gmap.resolution > 0.0 and has_line_of_sight(gmap, (rx, ry), home_xy, occ_thresh=occ_thresh):
        return home_xy
    recent_candidates = [
        (wx, wy) for wx, wy in reversed(trail) if math.hypot(wx - rx, wy - ry) >= 0.25
    ]
    best_vis: tuple[float, float] | None = None
    if gmap.resolution > 0.0:
        for wx, wy in recent_candidates:
            if has_line_of_sight(gmap, (rx, ry), (wx, wy), occ_thresh=occ_thresh):
                best_vis = (wx, wy)
            elif best_vis is not None:
                break
    if best_vis is not None:
        return best_vis
    if recent_candidates:
        return recent_candidates[0]
    return home_xy


def is_turn_space_tight(
    gmap: GridMap,
    robot_pose: tuple[float, float, float],
    front_scan_dist: float = math.inf,
    min_open_radius_m: float = 0.62,
    occ_thresh: int = 50,
) -> bool:
    """Return True if an obstacle, wall, or map boundary sits within min_open_radius_m."""
    if front_scan_dist < min_open_radius_m:
        return True
    if gmap.resolution <= 0.0 or gmap.height <= 0 or gmap.width <= 0:
        return True
    rx, ry, _ = robot_pose
    rc, rr = world_to_grid(gmap, rx, ry)
    r_cells = max(1, math.ceil(min_open_radius_m / gmap.resolution))
    for row in range(rr - r_cells, rr + r_cells + 1):
        for col in range(rc - r_cells, rc + r_cells + 1):
            wx, wy = grid_to_world(gmap, col, row)
            if math.hypot(wx - rx, wy - ry) > min_open_radius_m:
                continue
            if not (0 <= row < gmap.height and 0 <= col < gmap.width):
                return True
            if int(gmap.grid[row, col]) >= occ_thresh:
                return True
    return False


def is_pose_near_map_edge(
    gmap: GridMap,
    pose: tuple[float, float, float],
    margin_m: float = 0.06,
) -> tuple[bool, float]:
    """Return (is_near_or_outside, min_distance_to_map_edge_m); negative when outside."""
    if gmap.resolution <= 0.0 or gmap.width <= 0 or gmap.height <= 0:
        return (True, -1.0)
    rx, ry, _ = pose
    dx = rx - gmap.origin_x
    dy = ry - gmap.origin_y
    cos_y = math.cos(gmap.origin_yaw)
    sin_y = math.sin(gmap.origin_yaw)
    lx = dx * cos_y + dy * sin_y
    ly = -dx * sin_y + dy * cos_y
    map_w = gmap.width * gmap.resolution
    map_h = gmap.height * gmap.resolution
    min_edge_dist = min(lx, map_w - lx, ly, map_h - ly)
    return (min_edge_dist < margin_m, min_edge_dist)


def snap_point_inside_map(
    gmap: GridMap,
    xy: tuple[float, float],
    margin_m: float = 0.14,
    min_clearance_m: float = 0.0,
) -> tuple[float, float]:
    """Clamp xy inside map margins (and nearest cleared free cell if invalid) for Nav2 planning."""
    if gmap.width == 0 or gmap.height == 0 or gmap.resolution <= 0.0:
        return xy
    dx = xy[0] - gmap.origin_x
    dy = xy[1] - gmap.origin_y
    cos_y = math.cos(gmap.origin_yaw)
    sin_y = math.sin(gmap.origin_yaw)
    lx = dx * cos_y + dy * sin_y
    ly = -dx * sin_y + dy * cos_y
    w_m = gmap.width * gmap.resolution
    h_m = gmap.height * gmap.resolution
    mx = min(margin_m, 0.45 * w_m)
    my = min(margin_m, 0.45 * h_m)
    clx = min(max(lx, mx), w_m - mx)
    cly = min(max(ly, my), h_m - my)
    wx = gmap.origin_x + clx * cos_y - cly * sin_y
    wy = gmap.origin_y + clx * sin_y + cly * cos_y
    col, row = world_to_grid(gmap, wx, wy)
    in_bounds = 0 <= row < gmap.height and 0 <= col < gmap.width

    clear_cells: np.ndarray | None = None
    min_clear_cells = 0
    if min_clearance_m > 0.0:
        max_cells = max(6, math.ceil(min_clearance_m / gmap.resolution) + 1)
        clear_cells = compute_obstacle_clearance_cells(gmap.grid >= 50, max_cells=max_cells)
        min_clear_cells = max(1, math.ceil(min_clearance_m / gmap.resolution))

    cell_free = in_bounds and int(gmap.grid[row, col]) == 0
    cell_clear = cell_free and (clear_cells is None or int(clear_cells[row, col]) >= min_clear_cells)
    if abs(clx - lx) < 1e-6 and abs(cly - ly) < 1e-6 and cell_clear:
        return xy
    if cell_clear:
        return (wx, wy)

    search_rad = 0.55 if min_clearance_m > 0.0 else 0.35
    r_cells = max(1, math.ceil(search_rad / gmap.resolution))
    r0 = max(0, row - r_cells)
    r1 = min(gmap.height, row + r_cells + 1)
    c0 = max(0, col - r_cells)
    c1 = min(gmap.width, col + r_cells + 1)
    best_cleared: tuple[float, float] | None = None
    best_cleared_dist = math.inf
    best_free: tuple[float, float] | None = None
    best_free_dist = math.inf
    for rr in range(r0, r1):
        for cc in range(c0, c1):
            if int(gmap.grid[rr, cc]) != 0:
                continue
            cx, cy = grid_to_world(gmap, cc, rr)
            if math.hypot(cx - wx, cy - wy) > search_rad:
                continue
            cdx = cx - gmap.origin_x
            cdy = cy - gmap.origin_y
            cell_lx = cdx * cos_y + cdy * sin_y
            cell_ly = -cdx * sin_y + cdy * cos_y
            if not (mx <= cell_lx <= w_m - mx and my <= cell_ly <= h_m - my):
                continue
            d_orig = math.hypot(cx - xy[0], cy - xy[1])
            if clear_cells is None or int(clear_cells[rr, cc]) >= min_clear_cells:
                if d_orig < best_cleared_dist:
                    best_cleared_dist = d_orig
                    best_cleared = (cx, cy)
            elif d_orig < best_free_dist:
                best_free_dist = d_orig
                best_free = (cx, cy)
    if best_cleared is not None:
        return best_cleared
    return best_free if best_free is not None else (wx, wy)



class RobotIO:
    """Hardware/simulator abstraction layer consumed by MissionBrain."""

    def now(self) -> float:
        return time.monotonic()

    def sleep_step(self, dt_s: float) -> None:
        time.sleep(max(0.0, dt_s))

    def is_ok(self) -> bool:
        return True

    def is_stop_requested(self) -> bool:
        return False

    def get_pose(self) -> tuple[float, float, float] | None:
        return None

    def get_map(self) -> GridMap | None:
        return None

    def get_front_scan(self) -> tuple[float, float, float]:
        return (math.inf, math.inf, math.inf)

    def publish_cmd_vel(self, vx: float, wz: float) -> None:
        _ = (vx, wz)

    def stop_chassis(self) -> None:
        self.publish_cmd_vel(0.0, 0.0)

    def send_nav_goal(self, gx: float, gy: float, gyaw: float) -> object | None:
        _ = (gx, gy, gyaw)
        return None

    def poll_nav_goal(self, handle: object) -> tuple[bool, str]:
        _ = handle
        return (True, "rejected")

    def cancel_nav_goal(self, handle: object) -> None:
        _ = handle

    def has_vision(self) -> bool:
        return False

    def get_camera_info(self) -> tuple[int, int, float, float, int]:
        return (640, 480, 473.4507, 323.5512, 640)

    def get_pan_home(self) -> tuple[int, int, int]:
        return (510, 100, 204)

    def get_latest_frame_time(self) -> float:
        return 0.0

    def detect_red_frame(self, last_frame_at: float) -> tuple[object | None, float]:
        return (None, last_frame_at)

    def set_arm_pan(self, pan_pulse: int, pitch_pulse: int, speed_scale: float = 0.7) -> float:
        _ = (pan_pulse, pitch_pulse, speed_scale)
        return self.now()

    def restore_patrol_arm(self) -> None:
        pass

    def run_pick_task(
        self,
        initial_detection,
        initial_pan_pulse: int | None,
        initial_pitch_pulse: int | None,
        timeout_s: float,
        d_emergency: float,
        front_dist_fn,
        rear_safe_fn,
    ) -> tuple[str, str]:
        _ = (
            initial_detection,
            initial_pan_pulse,
            initial_pitch_pulse,
            timeout_s,
            d_emergency,
            front_dist_fn,
            rear_safe_fn,
        )
        return ("failed", "vision unavailable")

    def move_to_carry_pose(self, duration: float = 1.0) -> float:
        _ = duration
        return 0.0

    def place_held_target(self) -> bool:
        return False

    def show_preview(
        self,
        status_text: str,
        det=None,
        pan_deg: float = 0.0,
        force: bool = False,
        pitch_label: str = "",
        min_bottom_frac: float = 0.05,
    ) -> None:
        _ = (status_text, det, pan_deg, force, pitch_label, min_bottom_frac)

    def close_preview(self) -> None:
        pass

    def log(self, msg: str) -> None:
        print(msg)


class MissionBrain:
    """Single source of truth mission state machine shared by real robot and simulator."""

    def __init__(self, io: RobotIO, args: argparse.Namespace) -> None:
        self.io = io
        self.args = args
        self.trail: list[tuple[float, float]] = []
        self.pick_ignore_zones: list[tuple[float, float, float]] = []
        self.false_stop_zones: list[tuple[float, float, float]] = []
        self.target_mem = TargetMemory()
        self.last_spotted_det = None
        self.last_spotted_pan: int | None = None
        self.last_spotted_pitch: int | None = None
        self.near_cam_range = min(0.85, args.cam_range)
        self.coverage = VisualCoverageGrid(res=0.10)
        self.phase: str = "IDLE"
        self.active_goal: tuple[float, float, float] | None = None
        self.home_pose: tuple[float, float, float] | None = None
        self.completed_goals: int = 0
        self.target_acquired: bool = False
        self.placed: bool = False
        self.last_return_outcome: str = "none"
        self.return_kturns: int = 0

    def _is_pick_ignored(self, pose: tuple[float, float, float] | None) -> bool:
        if pose is None:
            return False
        now = self.io.now()
        self.pick_ignore_zones[:] = [z for z in self.pick_ignore_zones if z[2] > now]
        return any(math.hypot(pose[0] - zx, pose[1] - zy) <= 0.55 for zx, zy, _ in self.pick_ignore_zones)

    def _is_false_stop_cooled(self, pose: tuple[float, float, float] | None) -> bool:
        if pose is None:
            return False
        now = self.io.now()
        self.false_stop_zones[:] = [z for z in self.false_stop_zones if z[2] > now]
        return any(math.hypot(pose[0] - zx, pose[1] - zy) <= 0.35 for zx, zy, _ in self.false_stop_zones)

    def _spin_sleep(self, seconds: float) -> None:
        end_t = self.io.now() + max(0.0, seconds)
        while self.io.is_ok() and not self.io.is_stop_requested() and self.io.now() < end_t:
            self.io.sleep_step(0.05)
            if self.io.has_vision():
                self.io.show_preview("WAIT", None, 0.0)

    def _nudge_into_map_bounds(self, target_margin_m: float = 0.16, max_dist_m: float = 0.25) -> float:
        """Gently step forward into the interior of /map when spawn/reverse left robot at costmap edge."""
        cur = self.io.get_pose()
        latest_map = self.io.get_map()
        if cur is None or latest_map is None:
            return 0.0
        near_edge, init_edge_d = is_pose_near_map_edge(latest_map, cur, margin_m=0.07)
        if not near_edge:
            return 0.0
        lc_x = 0.5 * latest_map.width * latest_map.resolution
        lc_y = 0.5 * latest_map.height * latest_map.resolution
        cos_o = math.cos(latest_map.origin_yaw)
        sin_o = math.sin(latest_map.origin_yaw)
        cx_map = latest_map.origin_x + lc_x * cos_o - lc_y * sin_o
        cy_map = latest_map.origin_y + lc_x * sin_o + lc_y * cos_o
        rx, ry, ryaw = cur
        d_center = math.hypot(cx_map - rx, cy_map - ry)
        if d_center < 1e-4:
            return 0.0
        inward_dot = ((cx_map - rx) / d_center) * math.cos(ryaw) + ((cy_map - ry) / d_center) * math.sin(ryaw)
        front_scan_dist, _, _ = self.io.get_front_scan()
        if inward_dot < 0.20 or front_scan_dist <= 0.22:
            return 0.0

        start_x, start_y = rx, ry
        moved = 0.0
        deadline = self.io.now() + 2.8
        try:
            while self.io.is_ok() and not self.io.is_stop_requested() and self.io.now() < deadline:
                front_scan_dist, front_left_dist, front_right_dist = self.io.get_front_scan()
                if front_scan_dist <= 0.22:
                    break
                vx = 0.11
                wz = 0.0
                if min(front_left_dist, front_right_dist) < 0.55:
                    if front_left_dist + 0.08 < front_right_dist:
                        wz = -0.35
                    elif front_right_dist + 0.08 < front_left_dist:
                        wz = 0.35
                self.io.publish_cmd_vel(vx, wz)
                self.io.sleep_step(0.08)
                live = self.io.get_pose()
                latest_map = self.io.get_map()
                if live is None or latest_map is None:
                    break
                moved = math.hypot(live[0] - start_x, live[1] - start_y)
                _, edge_d = is_pose_near_map_edge(latest_map, live, margin_m=target_margin_m)
                if edge_d >= target_margin_m or moved >= max_dist_m:
                    break
        finally:
            self.io.stop_chassis()
        if moved > 0.01:
            self._spin_sleep(0.35)
            self.io.log(
                f"[地图边界脱出] 原位贴近地图边缘(edge={init_edge_d * 100.0:.1f}cm)，"
                f"已安全前移 {moved * 100.0:.1f} cm 进入代价地图内部。"
            )
        return moved

    def _pull_away_from_wall(self, max_dist_m: float = 0.22) -> float:
        """Gently pull forward away from a close side wall to exit global_costmap inflation."""
        cur = self.io.get_pose()
        latest_map = self.io.get_map()
        front_scan_dist, _, _ = self.io.get_front_scan()
        if cur is None or latest_map is None or front_scan_dist < 0.22:
            return 0.0
        fwd_u, fwd_r = is_corridor_unsafe(
            latest_map, cur, direction=1, check_min_m=0.14, check_max_m=0.22, half_width_m=0.10
        )
        if fwd_u and fwd_r == "obstacle":
            return 0.0
        start_x, start_y = cur[0], cur[1]
        moved = 0.0
        deadline = self.io.now() + 2.8
        try:
            while self.io.is_ok() and not self.io.is_stop_requested() and self.io.now() < deadline:
                front_scan_dist, front_left_dist, front_right_dist = self.io.get_front_scan()
                if front_scan_dist < 0.20:
                    break
                live = self.io.get_pose()
                latest_map = self.io.get_map()
                if live is None or latest_map is None:
                    break
                live_u, live_r = is_corridor_unsafe(
                    latest_map, live, direction=1, check_min_m=0.14, check_max_m=0.22, half_width_m=0.10
                )
                if live_u and live_r == "obstacle":
                    break
                vx = 0.10
                wz = 0.0
                if min(front_left_dist, front_right_dist) < 0.45:
                    if front_left_dist + 0.06 < front_right_dist:
                        wz = -0.40
                    elif front_right_dist + 0.06 < front_left_dist:
                        wz = 0.40
                self.io.publish_cmd_vel(vx, wz)
                self.io.sleep_step(0.08)
                if self.io.has_vision():
                    self.io.show_preview("WALL PULL-OUT", None, 0.0)
                live = self.io.get_pose()
                if live is None:
                    break
                record_breadcrumb(self.trail, (live[0], live[1]))
                moved = math.hypot(live[0] - start_x, live[1] - start_y)
                if moved >= max_dist_m:
                    break
        finally:
            self.io.stop_chassis()
        if moved > 0.02:
            self._spin_sleep(0.30)
        return moved

    def _safe_pullback_from_wall(
        self, max_dist_m: float = 0.35, target_xy: tuple[float, float] | None = None
    ) -> float:
        """Gently reverse (turning toward target_xy if given) ONLY if rear corridor is free."""
        cur = self.io.get_pose()
        latest_map = self.io.get_map()
        if cur is None or latest_map is None or max_dist_m <= 0.0:
            return 0.0
        unsafe, _ = is_rear_unsafe_to_reverse(
            latest_map, cur, check_min_m=0.16, check_max_m=0.35, half_width_m=0.14
        )
        if unsafe:
            return 0.0
        start_x, start_y = cur[0], cur[1]
        rev_vx = -0.12
        rev_wz = compute_pullout_angular_z(cur, target_xy, 0.45) if target_xy is not None else 0.0
        deadline = self.io.now() + 4.0
        moved = 0.0
        try:
            while self.io.is_ok() and not self.io.is_stop_requested() and self.io.now() < deadline:
                self.io.publish_cmd_vel(rev_vx, rev_wz)
                self.io.sleep_step(0.1)
                cur = self.io.get_pose()
                latest_map = self.io.get_map()
                if cur is None or latest_map is None:
                    break
                moved = math.hypot(cur[0] - start_x, cur[1] - start_y)
                if moved >= max_dist_m:
                    break
                if target_xy is not None:
                    bearing = abs(wrap_angle(math.atan2(target_xy[1] - cur[1], target_xy[0] - cur[0]) - cur[2]))
                    if bearing <= math.radians(75.0):
                        break
                unsafe, _ = is_rear_unsafe_to_reverse(
                    latest_map, cur, check_min_m=0.16, check_max_m=0.35, half_width_m=0.14
                )
                if unsafe:
                    break
        finally:
            self.io.stop_chassis()
        return moved

    def _multi_point_turn(
        self,
        target_xy: tuple[float, float],
        max_legs: int | None = None,
        leg_dist_m: float = 0.28,
        done_angle_deg: float = 45.0,
    ) -> tuple[float, bool]:
        """Execute alternating reverse/forward lock-to-lock legs to turn inside tight spaces."""
        legs_limit = self.args.max_turn_legs if max_legs is None else max_legs
        latest_map = self.io.get_map()
        if legs_limit == 0 or latest_map is None:
            return (0.0, False)
        unlimited = legs_limit < 0
        start_pose = self.io.get_pose()
        if start_pose is None:
            return (0.0, False)
        tx, ty = target_xy
        init_err = abs(wrap_angle(math.atan2(ty - start_pose[1], tx - start_pose[0]) - start_pose[2]))
        done_rad = math.radians(done_angle_deg)
        if init_err <= done_rad:
            return (0.0, True)

        if self.phase in ("RETURN", "CRAWL"):
            self.return_kturns += 1
        prev_phase = self.phase
        self.phase = "K-TURN"
        self.io.log(
            f"[多点揉库] 空间受限，开始交替前后打死调头"
            f"（当前夹角 {math.degrees(init_err):.0f}° -> 目标 ≤{done_angle_deg:.0f}°）..."
        )
        prev_dir = 0
        recent_reductions: list[float] = []
        final_err = init_err
        aligned = False
        turn_deadline = self.io.now() + (45.0 if unlimited else max(20.0, legs_limit * 5.0))
        leg_idx = 0

        try:
            while self.io.is_ok() and not self.io.is_stop_requested() and self.io.now() < turn_deadline:
                if not unlimited and leg_idx >= legs_limit:
                    break
                leg_idx += 1
                cur = self.io.get_pose()
                latest_map = self.io.get_map()
                if cur is None or latest_map is None:
                    break
                target_yaw = math.atan2(ty - cur[1], tx - cur[0])
                cur_err = abs(wrap_angle(target_yaw - cur[2]))
                final_err = cur_err
                if cur_err <= done_rad:
                    aligned = True
                    break

                front_scan_dist, _, _ = self.io.get_front_scan()
                leg = choose_multipoint_leg(
                    latest_map,
                    cur,
                    target_yaw,
                    prev_direction=prev_dir,
                    front_scan_dist=front_scan_dist,
                )
                if leg is None:
                    self.io.log("[多点揉库] 前后方向均临近障碍/未知区，安全停止揉库。")
                    break

                direction, vx, wz = leg
                prev_dir = direction
                tier1_blocked = is_corridor_unsafe(
                    latest_map, cur, direction=direction, check_min_m=0.16, check_max_m=0.30, half_width_m=0.14
                )[0] or (direction > 0 and front_scan_dist < 0.24)
                if direction < 0 and wz > 0.0:
                    action_desc = "后退右打死"
                elif direction > 0 and wz > 0.0:
                    action_desc = "前进左打死"
                elif direction < 0 and wz < 0.0:
                    action_desc = "后退左打死"
                else:
                    action_desc = "前进右打死"

                leg_label = f"{leg_idx}" if unlimited else f"{leg_idx}/{legs_limit}"
                leg_start_x, leg_start_y, leg_start_yaw = cur
                leg_start_t = self.io.now()
                leg_deadline = leg_start_t + 3.2
                moved = 0.0
                try:
                    while self.io.is_ok() and not self.io.is_stop_requested() and self.io.now() < leg_deadline:
                        self.io.publish_cmd_vel(vx, wz)
                        self.io.sleep_step(0.08)
                        if self.io.has_vision():
                            self.io.show_preview(f"K-TURN {leg_label}", None, 0.0)
                        live = self.io.get_pose()
                        latest_map = self.io.get_map()
                        if live is None or latest_map is None:
                            break
                        front_scan_dist, _, _ = self.io.get_front_scan()
                        record_breadcrumb(self.trail, (live[0], live[1]))
                        moved = math.hypot(live[0] - leg_start_x, live[1] - leg_start_y)
                        live_err = abs(wrap_angle(math.atan2(ty - live[1], tx - live[0]) - live[2]))
                        final_err = live_err
                        if live_err <= done_rad:
                            aligned = True
                            break
                        if moved >= leg_dist_m:
                            break
                        if tier1_blocked:
                            mid_unsafe, mid_reason = is_corridor_unsafe(
                                latest_map,
                                live,
                                direction=direction,
                                check_min_m=0.14,
                                check_max_m=0.22 if direction > 0 else 0.25,
                                half_width_m=0.10,
                            )
                            if direction > 0:
                                if (mid_unsafe and mid_reason == "obstacle") or front_scan_dist < 0.20:
                                    break
                            elif mid_unsafe:
                                break
                        else:
                            if is_corridor_unsafe(
                                latest_map,
                                live,
                                direction=direction,
                                check_min_m=0.16,
                                check_max_m=0.30,
                                half_width_m=0.14,
                            )[0]:
                                break
                            if direction > 0 and front_scan_dist < 0.24:
                                break
                        leg_elapsed = self.io.now() - leg_start_t
                        if (
                            leg_elapsed >= 1.0
                            and moved < 0.015
                            and abs(wrap_angle(live[2] - leg_start_yaw)) < math.radians(4.0)
                        ):
                            break
                finally:
                    self.io.stop_chassis()

                self._spin_sleep(0.25)
                after_pose = self.io.get_pose()
                if after_pose is not None:
                    final_err = abs(wrap_angle(math.atan2(ty - after_pose[1], tx - after_pose[0]) - after_pose[2]))
                reduction = cur_err - final_err
                recent_reductions.append(reduction)
                self.io.log(
                    f"[多点揉库 #{leg_label}] {action_desc} -> "
                    f"移动 {moved * 100.0:.0f}cm, 剩余夹角 {math.degrees(final_err):.0f}°"
                )
                if final_err <= done_rad:
                    aligned = True
                    break
                if len(recent_reductions) >= 3 and sum(recent_reductions[-3:]) < math.radians(6.0):
                    self.io.log("[多点揉库] 连续三步角度无明显改善，停止揉库。")
                    break
        finally:
            self.phase = prev_phase

        turned_deg = math.degrees(max(0.0, init_err - final_err))
        return (turned_deg, aligned or final_err <= done_rad)

    def _sweep_here(
        self,
        cur_pose: tuple[float, float, float],
        home_pose: tuple[float, float, float],
        is_startup: bool = False,
    ):
        """Run 2-level slow stationary arm-pan sweep (near factory pitch, then raised far pitch)."""
        latest_map = self.io.get_map()
        if not self.io.has_vision() or latest_map is None:
            return None
        home_pan, near_pitch, raised_pitch = self.io.get_pan_home()
        _, img_h, _, _, _ = self.io.get_camera_info()
        prev_phase = self.phase
        self.phase = "SWEEP"
        try:
            self.coverage.mark_footprint(latest_map, (cur_pose[0], cur_pose[1]), radius_m=0.20)
            passes: list[tuple[str, str, int, float, float, float]] = [
                ("近距", "near", near_pitch, 0.20, self.near_cam_range, 0.18),
            ]
            if self.args.cam_range > self.near_cam_range + 0.05 and abs(raised_pitch - near_pitch) >= 10:
                passes.append(
                    ("远距抬头", "far", raised_pitch, max(0.55, self.near_cam_range - 0.20), self.args.cam_range, 0.15)
                )

            sweep_speed = max(0.2, min(1.0, self.args.sweep_speed))
            dwell_min_s = 0.60
            any_swept = False
            for pass_name, pitch_label, pitch_pulse, min_r, max_r, min_bot in passes:
                latest_map = self.io.get_map()
                if latest_map is None:
                    break
                angles = plan_smart_pan_angles(
                    self.coverage,
                    latest_map,
                    cur_pose,
                    home_pose=home_pose,
                    max_radius_m=self.args.max_radius,
                    forward_half_angle_deg=self.args.forward_half_angle,
                    cam_range_m=max_r,
                    min_range_m=min_r,
                    always_include_center=is_startup,
                    force_full_sweep=is_startup,
                )
                if not angles:
                    continue
                any_swept = True
                self.io.log(
                    f"[智能扫视-{pass_name}] ID4={pitch_pulse} 速度={sweep_speed:.2f}x 角度={[int(a) for a in angles]}°"
                )
                for deg in angles:
                    if self.io.is_stop_requested() or not self.io.is_ok():
                        return None
                    pan_pulse = pan_deg_to_pulse(deg, home_pan)
                    ready_at = self.io.set_arm_pan(pan_pulse, pitch_pulse, speed_scale=sweep_speed)
                    while self.io.is_ok() and not self.io.is_stop_requested() and self.io.now() < ready_at:
                        self.io.sleep_step(0.04)
                        self.io.show_preview(
                            f"SWEEP({pitch_label}) move",
                            None,
                            deg,
                            pitch_label=pitch_label,
                            min_bottom_frac=min_bot,
                        )
                    dwell_start = self.io.now()
                    end_t = dwell_start + 1.50
                    last_f = self.io.get_latest_frame_time()
                    hits = 0
                    last_det = None
                    frames_seen = 0
                    while (
                        self.io.is_ok()
                        and not self.io.is_stop_requested()
                        and self.io.now() < end_t
                        and not (frames_seen >= 4 and (self.io.now() - dwell_start) >= dwell_min_s)
                    ):
                        self.io.sleep_step(0.04)
                        det, frame_at = self.io.detect_red_frame(last_f)
                        if frame_at > last_f:
                            last_f = frame_at
                            if frame_at < ready_at:
                                continue
                            frames_seen += 1
                            live_pose = self.io.get_pose() or cur_pose
                            latest_map = self.io.get_map()
                            if latest_map is not None:
                                self.coverage.mark_fov(
                                    latest_map,
                                    live_pose,
                                    pan_rad=math.radians(deg),
                                    min_range_m=min_r,
                                    max_range_m=max_r,
                                )
                            if is_patrol_red_detection(det, img_h, min_bottom_frac=min_bot) and not self._is_pick_ignored(live_pose):
                                hits += 1
                                last_det = det
                                self.io.log(f"[视觉检测] ({pass_name}) pan={deg:+.0f}° box={det[1]} hits={hits}/3")
                                self.io.show_preview(
                                    f"SWEEP({pitch_label}) hits={hits}/3",
                                    det,
                                    deg,
                                    force=True,
                                    pitch_label=pitch_label,
                                    min_bottom_frac=min_bot,
                                )
                                if hits >= 3:
                                    self.io.log(
                                        f"[发现目标] ({pass_name}) 在偏角 {deg:+.0f}°(ID1={pan_pulse}, ID4={pitch_pulse}) 连续3帧确认红块！"
                                    )
                                    return (last_det, pan_pulse, pitch_pulse)
                            else:
                                if det is not None:
                                    self.io.log(f"[视觉过滤] ({pass_name}) pan={deg:+.0f}° box={det[1]} 被过滤")
                                hits = 0
                                last_det = None
                                self.io.show_preview(
                                    f"SWEEP({pitch_label}) hits=0/3",
                                    det,
                                    deg,
                                    pitch_label=pitch_label,
                                    min_bottom_frac=min_bot,
                                )
            if not any_swept:
                self.io.log("[智能扫视] 当前点位近/远四周均已扫视或为墙面，跳过转臂。")
                return None
            self.io.set_arm_pan(home_pan, near_pitch, speed_scale=sweep_speed)
            self._spin_sleep(0.45)
            return None
        finally:
            self.phase = prev_phase

    def _record_target_sighting(
        self,
        cur_pose: tuple[float, float, float] | None,
        det,
        pan_pulse: int | None,
    ) -> tuple[float, float] | None:
        latest_map = self.io.get_map()
        if not self.io.has_vision() or cur_pose is None or latest_map is None or det is None:
            return self.target_mem.est_xy
        img_w, _, fx_cal, cx_cal, cal_w = self.io.get_camera_info()
        home_pan, _, _ = self.io.get_pan_home()
        scale_x = img_w / float(cal_w) if cal_w else 1.0
        pan_deg_est = pulse_to_pan_deg(pan_pulse, home_pan) if pan_pulse is not None else 0.0
        prev_n = len(self.target_mem.rays)
        prev_method = self.target_mem.method
        tx, ty, method = self.target_mem.add_observation(
            latest_map,
            cur_pose,
            det,
            pan_deg=pan_deg_est,
            image_width=img_w,
            fx=float(fx_cal) * scale_x,
            cx=float(cx_cal) * scale_x,
        )
        if method == "triangulated" and (prev_method != "triangulated" or len(self.target_mem.rays) > prev_n):
            self.io.log(
                f"[三角定位] 已融合 {len(self.target_mem.rays)} 条视角射线（视差 {self.target_mem.parallax_deg:.1f}°），"
                f"目标坐标≈({tx:.2f}, {ty:.2f})"
            )
        elif prev_n == 0 or len(self.target_mem.rays) > prev_n:
            self.io.log(f"[目标记忆] 记录视角射线 #{len(self.target_mem.rays)}，单目估点≈({tx:.2f}, {ty:.2f})")
        return (tx, ty)

    def _reacquire_target(
        self,
        pan_angles: tuple[float, ...] = (0.0, 35.0, -35.0),
        include_far: bool = False,
        speed_scale: float | None = None,
        dwell_s: float = 0.75,
        far_only: bool = False,
    ) -> tuple[object, int, int] | None:
        if not self.io.has_vision():
            return None
        home_pan, near_pitch, raised_p = self.io.get_pan_home()
        _, img_h, _, _, _ = self.io.get_camera_info()
        spd = max(0.45, min(0.65, self.args.sweep_speed * 1.1)) if speed_scale is None else speed_scale
        pitches: list[tuple[int, float]] = []
        if not far_only:
            pitches.append((near_pitch, 0.18))
        if (include_far or far_only) and abs(raised_p - near_pitch) >= 10:
            pitches.append((raised_p, 0.15))
        if not pitches:
            return None
        for pitch_p, min_bot in pitches:
            for deg in pan_angles:
                if self.io.is_stop_requested() or not self.io.is_ok():
                    return None
                pan_p = pan_deg_to_pulse(deg, home_pan)
                ready_at = self.io.set_arm_pan(pan_p, pitch_p, speed_scale=spd)
                while self.io.is_ok() and not self.io.is_stop_requested() and self.io.now() < ready_at:
                    self.io.sleep_step(0.04)
                end_t = self.io.now() + dwell_s
                last_f = self.io.get_latest_frame_time()
                hits = 0
                found_det = None
                while self.io.is_ok() and not self.io.is_stop_requested() and self.io.now() < end_t:
                    self.io.sleep_step(0.04)
                    det, frame_at = self.io.detect_red_frame(last_f)
                    if frame_at > last_f:
                        last_f = frame_at
                        if frame_at < ready_at:
                            continue
                        if is_patrol_red_detection(det, img_h, min_bottom_frac=min_bot):
                            hits += 1
                            found_det = det
                            self.io.show_preview(
                                f"REACQUIRE hits={hits}/2",
                                det,
                                deg,
                                force=True,
                                pitch_label="near" if pitch_p == near_pitch else "far",
                            )
                            if hits >= 2:
                                return (found_det, pan_p, pitch_p)
                        else:
                            hits = 0
        return None

    def _handle_target_spotted(
        self,
        initial_det,
        initial_pan_pulse: int | None,
        initial_pitch_pulse: int | None = None,
        home_pose: tuple[float, float, float] | None = None,
    ) -> str:
        """Confirm static target, triangulate, stage via Nav2 around obstacles if needed, pick, and lift."""
        if not self.io.has_vision():
            return "retry_explore"
        home_pan, near_pitch, _ = self.io.get_pan_home()
        img_w, img_h, _, _, _ = self.io.get_camera_info()
        det_to_use = initial_det
        pan_to_use = initial_pan_pulse
        pitch_to_use = initial_pitch_pulse
        if pan_to_use is None:
            self.phase = "CONFIRM"
            self.io.stop_chassis()
            self._spin_sleep(0.20)
            last_f = self.io.get_latest_frame_time()
            hits = 0
            confirm_end = self.io.now() + 0.45
            while self.io.is_ok() and not self.io.is_stop_requested() and self.io.now() < confirm_end:
                self.io.sleep_step(0.04)
                det, frame_at = self.io.detect_red_frame(last_f)
                if frame_at > last_f:
                    last_f = frame_at
                    if is_patrol_red_detection(det, img_h, min_bottom_frac=0.18):
                        hits += 1
                        det_to_use = det
                        if hits >= 2:
                            break
                    else:
                        hits = 0
            if hits >= 2:
                pan_to_use = home_pan
                pitch_to_use = near_pitch
            else:
                pan_order = plan_brake_confirm_pan_order(initial_det, img_w)
                side_near = tuple(a for a in pan_order if a != 0.0)
                self.io.log(
                    f"[刹车复核] 正前方未见目标（可能因惯性滑至侧方），"
                    f"按偏出方向摆臂复核 {[int(a) for a in side_near]}°..."
                )
                reacq = self._reacquire_target(pan_angles=side_near, include_far=False, dwell_s=0.75)
                if reacq is None and self.args.cam_range > self.near_cam_range + 0.05:
                    reacq = self._reacquire_target(
                        pan_angles=pan_order[:4], include_far=True, far_only=True, dwell_s=0.75
                    )
                if reacq is not None:
                    det_to_use, pan_to_use, pitch_to_use = reacq
                    self.io.log(
                        f"[摆臂锁定] 停车后在偏角 {pulse_to_pan_deg(pan_to_use, home_pan):+.0f}° "
                        "重新锁定红块，记录方位并规划接近！"
                    )
                else:
                    self.io.set_arm_pan(home_pan, near_pitch, speed_scale=0.6)
                    self._spin_sleep(0.35)
                    cur_fs = self.io.get_pose()
                    if cur_fs is not None:
                        self.false_stop_zones.append((cur_fs[0], cur_fs[1], self.io.now() + 4.0))
                    self.io.log("[误检过滤] 停车摆臂复核未再检测到红块，已回正机械臂继续探索。")
                    return "false_positive"

        def _restore_patrol_arm() -> None:
            self.io.restore_patrol_arm()
            self._spin_sleep(0.35)

        cur_pose = self.io.get_pose()
        latest_map = self.io.get_map()
        front_scan_dist, _, _ = self.io.get_front_scan()
        target_xy: tuple[float, float] | None = None
        staging_blocked_reason: str | None = None
        if cur_pose is not None and latest_map is not None and det_to_use is not None:
            target_xy = self._record_target_sighting(cur_pose, det_to_use, pan_to_use)
            assert target_xy is not None
            tx, ty = target_xy
            est_dist = math.hypot(tx - cur_pose[0], ty - cur_pose[1])
            direct_ok, direct_reason = is_direct_approach_clear(
                latest_map, cur_pose, target_xy, front_scan_dist=front_scan_dist
            )
            if not direct_ok:
                self.phase = "PREGRASP"
                self.io.log(
                    f"[预抓取规划] 目标≈({tx:.2f}, {ty:.2f}) [{self.target_mem.method}] 估距={est_dist:.2f}m，"
                    f"直行受阻({direct_reason})，启动 Nav2 避障绕行至预抓取位（最多 2 次）..."
                )
                stage_blacklist: list[tuple[float, float]] = list(self.target_mem.failed_poses)
                staging_ready = False
                moved_during_staging = False

                def _reacquire_angles_for(pose_now: tuple[float, float, float] | None, tgt: tuple[float, float]) -> tuple[float, ...]:
                    base = (0.0, 40.0, -40.0, 80.0, -80.0)
                    if pose_now is None:
                        return base
                    exp_deg = math.degrees(wrap_angle(math.atan2(tgt[1] - pose_now[1], tgt[0] - pose_now[0]) - pose_now[2]))
                    raw: list[float] = []
                    if abs(exp_deg) <= 92.0:
                        raw.extend([
                            max(-90.0, min(90.0, exp_deg)),
                            max(-90.0, min(90.0, exp_deg + 25.0)),
                            max(-90.0, min(90.0, exp_deg - 25.0)),
                        ])
                    raw.extend(base)
                    dedup: list[float] = []
                    for a in raw:
                        if all(abs(a - prev) >= 10.0 for prev in dedup):
                            dedup.append(a)
                    return tuple(dedup)

                for attempt in range(1, 3):
                    if self.io.is_stop_requested() or not self.io.is_ok():
                        return "stopped"
                    cur_stage = self.io.get_pose()
                    latest_map = self.io.get_map()
                    front_scan_dist, _, _ = self.io.get_front_scan()
                    if cur_stage is None or latest_map is None:
                        break
                    chk_ok, _ = is_direct_approach_clear(
                        latest_map, cur_stage, target_xy, front_scan_dist=front_scan_dist
                    )
                    if chk_ok:
                        reacq = self._reacquire_target(
                            pan_angles=_reacquire_angles_for(cur_stage, target_xy),
                            include_far=True,
                        )
                        if reacq is not None:
                            det_to_use, pan_to_use, pitch_to_use = reacq
                            target_xy = self._record_target_sighting(self.io.get_pose(), det_to_use, pan_to_use) or target_xy
                            staging_ready = True
                            break
                    stage = plan_pregrasp_pose(
                        latest_map,
                        cur_stage,
                        target_xy,
                        stage_blacklist,
                        min_clearance_m=self.args.clearance,
                        home_pose=home_pose,
                        max_radius_m=self.args.max_radius,
                        forward_half_angle_deg=self.args.forward_half_angle,
                        edge_margin_m=0.14,
                    )
                    if stage is None:
                        self.io.log(f"[预抓取规划] 第 {attempt}/2 次未找到安全绕行位姿。")
                        break
                    sgx, sgy, sgyaw, sclear = stage
                    self.io.log(
                        f"[预抓取绕行 #{attempt}/2] 目标位=({sgx:.2f}, {sgy:.2f}, "
                        f"{math.degrees(sgyaw):.0f}°) 净空={sclear:.2f}m"
                    )
                    ready_at = self.io.set_arm_pan(home_pan, near_pitch, speed_scale=0.7)
                    while self.io.is_ok() and not self.io.is_stop_requested() and self.io.now() < ready_at:
                        self.io.sleep_step(0.04)
                    moved_during_staging = True
                    stage_res = self._navigate_to(
                        sgx,
                        sgy,
                        sgyaw,
                        min(self.args.goal_timeout, 25.0),
                        watch_camera=True,
                        pregrasp_target=target_xy,
                        preview_label="PREGRASP",
                        stuck_timeout_s=10.0,
                    )
                    self.io.log(f"[预抓取结果 #{attempt}/2] {stage_res}")
                    if stage_res == "stopped":
                        return "stopped"
                    if stage_res == "pregrasp_ready":
                        if self.last_spotted_det is not None:
                            det_to_use = self.last_spotted_det
                            pan_to_use = home_pan
                            pitch_to_use = near_pitch
                            target_xy = self._record_target_sighting(self.io.get_pose(), det_to_use, pan_to_use) or target_xy
                        self.last_spotted_det = None
                        self.last_spotted_pan = None
                        self.last_spotted_pitch = None
                        staging_ready = True
                        break
                    if stage_res == "succeeded":
                        cur_arr = self.io.get_pose()
                        reacq = self._reacquire_target(
                            pan_angles=_reacquire_angles_for(cur_arr, target_xy),
                            include_far=True,
                        )
                        if reacq is not None:
                            det_to_use, pan_to_use, pitch_to_use = reacq
                            target_xy = self._record_target_sighting(self.io.get_pose(), det_to_use, pan_to_use) or target_xy
                            staging_ready = True
                            break
                        stage_blacklist.append((sgx, sgy))
                        continue
                    stage_blacklist.append((sgx, sgy))
                    cur_fail = self.io.get_pose()
                    if cur_fail is not None and self.args.max_turn_legs != 0:
                        d_tgt = math.hypot(target_xy[0] - cur_fail[0], target_xy[1] - cur_fail[1])
                        b_tgt = abs(wrap_angle(math.atan2(target_xy[1] - cur_fail[1], target_xy[0] - cur_fail[0]) - cur_fail[2]))
                        if d_tgt <= 1.20 and b_tgt > math.radians(55.0):
                            self.io.log(
                                f"[预抓取揉库] 绕行失败且目标夹角 {math.degrees(b_tgt):.0f}°，"
                                "执行小步多点调头朝向目标..."
                            )
                            self._multi_point_turn(target_xy, done_angle_deg=35.0)
                if not staging_ready:
                    cur_after = self.io.get_pose()
                    latest_map = self.io.get_map()
                    front_scan_dist, _, _ = self.io.get_front_scan()
                    if moved_during_staging and cur_after is not None:
                        reacq = self._reacquire_target(
                            pan_angles=_reacquire_angles_for(cur_after, target_xy),
                            include_far=True,
                        )
                        if reacq is not None:
                            det_to_use, pan_to_use, pitch_to_use = reacq
                            target_xy = self._record_target_sighting(self.io.get_pose(), det_to_use, pan_to_use) or target_xy
                            staging_ready = True
                    if not staging_ready and cur_after is not None and latest_map is not None:
                        ok_after, reason_after = is_direct_approach_clear(
                            latest_map, cur_after, target_xy, front_scan_dist=front_scan_dist
                        )
                        if not ok_after and reason_after in ("map_obstacle", "scan_obstacle"):
                            staging_blocked_reason = reason_after
                    if not staging_ready and moved_during_staging and staging_blocked_reason is None:
                        staging_blocked_reason = "reacquire_missed"

        if staging_blocked_reason is not None:
            cur_skip = self.io.get_pose()
            abandoned = self.target_mem.record_failure(
                self.io.now(),
                failed_pose=(cur_skip[0], cur_skip[1]) if cur_skip is not None else None,
                cooldown_s=6.0,
                max_failures=3,
            )
            if abandoned and cur_skip is not None:
                self.io.log(f"[目标记忆放弃] 绕行受阻({staging_blocked_reason})且达 3 次上限，暂避 20s 继续探索。")
                self.pick_ignore_zones.append((cur_skip[0], cur_skip[1], self.io.now() + 20.0))
            else:
                self.io.log(
                    f"[保留目标记忆] 绕行受阻({staging_blocked_reason})，"
                    f"已记录失败角度 ({self.target_mem.failed_pick_attempts}/3)，稍后换角度重试。"
                )
            _restore_patrol_arm()
            return "retry_explore"

        def _rear_safe_during_pick() -> bool:
            live = self.io.get_pose()
            lmap = self.io.get_map()
            if live is None or lmap is None:
                return True
            unsafe, reason = is_corridor_unsafe(
                lmap, live, direction=-1, check_min_m=0.15, check_max_m=0.28, half_width_m=0.14
            )
            return not (unsafe and reason == "obstacle")

        self.phase = "PICK"
        self.io.log("[控制权交接] 暂停 Nav2，启动视觉接近与抓取（含前向雷达/后方地图保护）...")
        self.io.close_preview()
        result, fail_msg = self.io.run_pick_task(
            initial_detection=det_to_use,
            initial_pan_pulse=pan_to_use,
            initial_pitch_pulse=pitch_to_use,
            timeout_s=self.args.pick_timeout,
            d_emergency=self.args.d_emergency,
            front_dist_fn=lambda: self.io.get_front_scan()[0],
            rear_safe_fn=_rear_safe_during_pick,
        )
        self.io.log(f"[抓取结果] {result} | {fail_msg}")
        if result in ("grasped", "grip_uncertain"):
            self.target_mem.clear()
            wait_s = self.io.move_to_carry_pose(duration=1.0)
            self._spin_sleep(wait_s)
            if result == "grip_uncertain":
                self.io.log("[安全提示] 夹爪状态不确定，保持夹紧默认姿态直接返航（不松爪）。")
            else:
                self.io.log("[携带返航] 已确认抓稳红块，机械臂回默认姿态（ID 10 保持夹紧）并准备返航。")
            return result

        _restore_patrol_arm()
        cur = self.io.get_pose()
        if (
            "oscillated" in fail_msg
            or "search phase timed out" in fail_msg
            or "Search complete without target" in fail_msg
        ):
            self.target_mem.clear()
            if cur is not None:
                self.pick_ignore_zones.append((cur[0], cur[1], self.io.now() + 20.0))
            self.io.log("[疑似误检放弃] 视觉追踪反复震荡/未锁定，清空目标记忆并暂避 20s 继续探索。")
            return "retry_explore"
        abandoned = self.target_mem.record_failure(
            self.io.now(),
            failed_pose=(cur[0], cur[1]) if cur is not None else None,
            cooldown_s=6.0,
            max_failures=3,
        )
        if abandoned and cur is not None:
            self.io.log("[目标记忆放弃] 连续 3 次抓取/重寻失败，暂避 20s 继续探索其余区域。")
            self.pick_ignore_zones.append((cur[0], cur[1], self.io.now() + 20.0))
        elif self.target_mem.est_xy is not None:
            self.io.log(
                f"[保留目标记忆] 抓取未成功({self.target_mem.failed_pick_attempts}/3)，"
                f"记住目标 ({self.target_mem.est_xy[0]:.2f}, {self.target_mem.est_xy[1]:.2f}) [{self.target_mem.method}]，将换角度重寻！"
            )
        return "retry_explore"

    def _navigate_to(
        self,
        gx: float,
        gy: float,
        gyaw: float,
        timeout_s: float,
        frontier_anchor: tuple[float, float] | None = None,
        viewpoint_target: tuple[float, float] | None = None,
        watch_camera: bool = False,
        preview_label: str = "",
        stuck_timeout_s: float = 12.0,
        max_reverse_override: float | None = None,
        pregrasp_target: tuple[float, float] | None = None,
        no_progress_timeout_s: float = 0.0,
    ) -> str:
        _ = viewpoint_target
        goal_handle = self.io.send_nav_goal(gx, gy, gyaw)
        if goal_handle is None:
            self.io.log("[导航警告] Nav2 拒绝目标(rejected)，请确认 Nav2 已激活且机器人位于地图内。")
            return "rejected"

        self.active_goal = (gx, gy, gyaw)
        start_t = self.io.now()
        live_init = self.io.get_pose()
        init_pose = live_init or (gx, gy, gyaw)
        ref_x, ref_y, ref_yaw = init_pose
        ref_t = start_t
        best_goal_dist = math.hypot(gx - init_pose[0], gy - init_pose[1])
        best_goal_t = start_t
        prev_xy: tuple[float, float] | None = (live_init[0], live_init[1]) if live_init is not None else None
        reverse_dist_m = 0.0
        rev_cap = self.args.max_reverse_dist if max_reverse_override is None else max_reverse_override
        last_patrol_frame_at = self.io.get_latest_frame_time() if self.io.has_vision() else 0.0
        patrol_streak = 0
        patrol_misses = 0
        last_cam_check_t = 0.0
        _, img_h, _, _, _ = self.io.get_camera_info()
        home_pan, near_pitch, _ = self.io.get_pan_home()

        try:
            while self.io.is_ok():
                if self.io.is_stop_requested():
                    self.io.cancel_nav_goal(goal_handle)
                    self.io.stop_chassis()
                    return "stopped"

                done, status_str = self.io.poll_nav_goal(goal_handle)
                if done:
                    return status_str

                now = self.io.now()
                elapsed = now - start_t
                if elapsed >= timeout_s:
                    self.io.cancel_nav_goal(goal_handle)
                    return "timeout"

                cur_pose = self.io.get_pose()
                latest_map = self.io.get_map()
                front_scan_dist, _, _ = self.io.get_front_scan()
                if cur_pose is not None:
                    cx, cy, cyaw = cur_pose
                    record_breadcrumb(self.trail, (cx, cy))
                    if prev_xy is None:
                        prev_xy = (cx, cy)
                    else:
                        forward_proj = (cx - prev_xy[0]) * math.cos(cyaw) + (cy - prev_xy[1]) * math.sin(cyaw)
                        if forward_proj < -0.02:
                            reverse_dist_m += -forward_proj
                            prev_xy = (cx, cy)
                        elif forward_proj > 0.03:
                            reverse_dist_m = 0.0
                            prev_xy = (cx, cy)

                    if reverse_dist_m >= 0.015 and latest_map is not None:
                        near_edge, _ = is_pose_near_map_edge(latest_map, cur_pose, margin_m=0.06)
                        if near_edge:
                            self.io.cancel_nav_goal(goal_handle)
                            self.io.stop_chassis()
                            return "map_edge_reverse"

                    if self.args.block_blind_reverse and reverse_dist_m >= 0.04 and latest_map is not None:
                        unsafe, reason = is_rear_unsafe_to_reverse(
                            latest_map, cur_pose, check_min_m=0.14, check_max_m=0.30, half_width_m=0.12
                        )
                        if unsafe and reason == "unknown":
                            self.io.cancel_nav_goal(goal_handle)
                            self.io.stop_chassis()
                            return f"reverse_blocked:{reason}"

                    if rev_cap > 0.0 and reverse_dist_m >= rev_cap:
                        self.io.cancel_nav_goal(goal_handle)
                        self.io.stop_chassis()
                        return "reverse_limit"

                    if math.hypot(cx - ref_x, cy - ref_y) >= 0.06 or abs(wrap_angle(cyaw - ref_yaw)) >= math.radians(15.0):
                        ref_x, ref_y, ref_yaw = cx, cy, cyaw
                        ref_t = now
                    elif now - ref_t >= stuck_timeout_s:
                        self.io.cancel_nav_goal(goal_handle)
                        return "stuck"

                    cur_goal_dist = math.hypot(gx - cx, gy - cy)
                    if cur_goal_dist < best_goal_dist - 0.08:
                        best_goal_dist = cur_goal_dist
                        best_goal_t = now
                    elif no_progress_timeout_s > 0.0 and (now - best_goal_t) >= no_progress_timeout_s:
                        self.io.cancel_nav_goal(goal_handle)
                        self.io.stop_chassis()
                        return "no_progress"

                    if (
                        frontier_anchor is not None
                        and elapsed >= 2.5
                        and latest_map is not None
                        and math.hypot(cx - gx, cy - gy) <= 0.65
                        and is_frontier_cleared(latest_map, frontier_anchor[0], frontier_anchor[1])
                    ):
                        self.io.cancel_nav_goal(goal_handle)
                        return "cleared"

                if watch_camera and self.io.has_vision():
                    if (now - last_cam_check_t) >= 0.08:
                        det, frame_at = self.io.detect_red_frame(last_patrol_frame_at)
                        if frame_at > last_patrol_frame_at:
                            last_patrol_frame_at = frame_at
                            last_cam_check_t = now
                            allow_sight = (pregrasp_target is not None) or (
                                (not self._is_pick_ignored(cur_pose))
                                and (not self._is_false_stop_cooled(cur_pose))
                                and (now >= self.target_mem.cooldown_until)
                            )
                            if is_patrol_red_detection(det, img_h, min_bottom_frac=0.18) and allow_sight:
                                patrol_streak += 1
                                patrol_misses = 0
                                self.last_spotted_det = det
                                if pregrasp_target is not None:
                                    self.io.show_preview(f"PREGRASP hits={patrol_streak}/2", det, 0.0, pitch_label="near")
                                    if patrol_streak >= 2 and cur_pose is not None and latest_map is not None:
                                        clr_ok, _ = is_direct_approach_clear(
                                            latest_map, cur_pose, pregrasp_target, front_scan_dist=front_scan_dist
                                        )
                                        if clr_ok:
                                            self.io.log("[预抓取提前交接] 通道已净空且连续2帧确认红块，立即切换视觉抓取！")
                                            self.last_spotted_pan = home_pan
                                            self.last_spotted_pitch = near_pitch
                                            self.io.cancel_nav_goal(goal_handle)
                                            self.io.stop_chassis()
                                            self._spin_sleep(self.args.preempt_settle)
                                            return "pregrasp_ready"
                                else:
                                    if patrol_streak == 1:
                                        self.io.log(f"[视觉初检] 行进巡检发现红块候选 box={det[1]}")
                                    self.io.show_preview(f"PATROL hits={patrol_streak}/2", det, 0.0, pitch_label="near")
                                    if should_trigger_patrol_stop(det, img_h, patrol_streak):
                                        why = "单帧大目标" if patrol_streak == 1 else f"连续{patrol_streak}帧"
                                        self.io.log(f"[发现目标] 行进巡检({why})检测到红块，立即取消导航并停车摆臂复核！")
                                        self.last_spotted_pan = None
                                        self.last_spotted_pitch = None
                                        self.io.cancel_nav_goal(goal_handle)
                                        self.io.stop_chassis()
                                        self._spin_sleep(min(0.35, self.args.preempt_settle))
                                        return "target_spotted"
                            else:
                                if patrol_streak > 0 and patrol_misses < 1:
                                    patrol_misses += 1
                                else:
                                    patrol_streak = 0
                                    patrol_misses = 0
                                self.io.show_preview(preview_label or "PATROL", det, 0.0, pitch_label="near")
                elif preview_label and self.io.has_vision():
                    if (now - last_cam_check_t) >= 0.18:
                        last_cam_check_t = now
                        self.io.show_preview(preview_label, None, 0.0)

                self.io.sleep_step(0.05 if watch_camera else 0.10)
        except Exception:
            self.io.cancel_nav_goal(goal_handle)
            self.io.stop_chassis()
            raise
        finally:
            self.active_goal = None

        return "stopped"

    def _crawl_to_home(self, home_xy: tuple[float, float], max_dist_m: float, timeout_s: float) -> str:
        hx, hy = home_xy
        cur_c = self.io.get_pose()
        latest_map = self.io.get_map()
        if (
            cur_c is None
            or latest_map is None
            or self.io.is_stop_requested()
            or not (0.08 < math.hypot(cur_c[0] - hx, cur_c[1] - hy) <= max_dist_m)
        ):
            return "skip"
        prev_phase = self.phase
        self.phase = "CRAWL"
        try:
            if (
                abs(wrap_angle(math.atan2(hy - cur_c[1], hx - cur_c[0]) - cur_c[2])) > math.radians(35.0)
                and self.args.max_turn_legs != 0
            ):
                self._multi_point_turn((hx, hy), done_angle_deg=30.0)
            min_dist = math.inf
            crawl_reason = "timeout"
            realign_tries = 0
            crawl_deadline = self.io.now() + timeout_s
            try:
                while self.io.is_ok() and not self.io.is_stop_requested() and self.io.now() < crawl_deadline:
                    live = self.io.get_pose()
                    latest_map = self.io.get_map()
                    front_scan_dist, _, _ = self.io.get_front_scan()
                    if live is None or latest_map is None:
                        break
                    dist = math.hypot(hx - live[0], hy - live[1])
                    if dist < min_dist:
                        min_dist = dist
                    elif dist > min_dist + 0.04:
                        crawl_reason = "overshoot"
                        break
                    vx, wz, crawl_reason = compute_home_crawl_cmd(
                        latest_map, live, (hx, hy), front_scan_dist=front_scan_dist, arrive_dist_m=0.08
                    )
                    if crawl_reason == "need_turn" and realign_tries < 2 and self.args.max_turn_legs != 0:
                        self.io.stop_chassis()
                        self._multi_point_turn((hx, hy), done_angle_deg=25.0)
                        realign_tries += 1
                        min_dist = math.inf
                        continue
                    if crawl_reason != "crawl":
                        break
                    self.io.publish_cmd_vel(vx, wz)
                    self.io.sleep_step(0.08)
                    if self.io.has_vision():
                        self.io.show_preview("RETURN CRAWL", None, 0.0)
            finally:
                self.io.stop_chassis()
            after_crawl = self.io.get_pose()
            if crawl_reason == "arrived":
                return "arrived"
            if after_crawl is not None and math.hypot(after_crawl[0] - hx, after_crawl[1] - hy) <= 0.15:
                return "close"
            return crawl_reason
        finally:
            self.phase = prev_phase

    def run_round(self, round_num: int, initial_home: tuple[float, float, float]) -> dict:
        """Execute one full mission round: explore -> sweep -> pick -> return -> place."""
        cur_home = initial_home
        if round_num > 1:
            wait_pose_end = self.io.now() + 3.0
            fresh_home = None
            while self.io.is_ok() and not self.io.is_stop_requested() and self.io.now() < wait_pose_end:
                self.io.sleep_step(0.1)
                fresh_home = self.io.get_pose()
                if fresh_home is not None:
                    break
            if fresh_home is not None:
                cur_home = fresh_home
            if self.io.has_vision():
                self.io.restore_patrol_arm()
                self._spin_sleep(0.35)

        self.home_pose = cur_home
        hx, hy, hyaw = cur_home
        self.trail.clear()
        self.trail.append((hx, hy))
        self.pick_ignore_zones.clear()
        self.false_stop_zones.clear()
        self.target_mem.clear()
        self.coverage = VisualCoverageGrid(res=0.10)
        self.last_spotted_det = None
        self.last_spotted_pan = None
        self.last_spotted_pitch = None
        self.completed_goals = 0
        self.target_acquired = False
        self.placed = False
        self.last_return_outcome = "none"
        self.return_kturns = 0
        self.phase = "EXPLORE"

        radius_str = f"{self.args.max_radius:.2f}m" if self.args.max_radius > 0.0 else "不限"
        sector_str = (
            f"初始朝向{2.0 * self.args.forward_half_angle:.0f}°(±{self.args.forward_half_angle:.0f}°)"
            if 0.0 < self.args.forward_half_angle < 180.0
            else "全向"
        )
        mode_str = "纯探索返航" if self.args.explore_only else "探索+视觉覆盖+拾取+返航+放置"
        self.io.log(
            f"[第 {round_num} 轮开始] 模式={mode_str} home=({hx:.2f}, {hy:.2f}, {math.degrees(hyaw):.1f}°) "
            f"探索半径={radius_str} 方向={sector_str}"
        )

        empty_streak = 0
        blacklist: list[tuple[float, float]] = []
        last_sweep_pose: tuple[float, float, float] | None = None
        force_sweep_next = True
        init_map = self.io.get_map()
        last_map_shape = (init_map.width, init_map.height) if init_map is not None else (0, 0)
        explore_start = self.io.now()

        while self.io.is_ok() and not self.io.is_stop_requested():
            if self.completed_goals >= self.args.max_goals:
                self.io.log(f"[探索结束] 已完成目标数上限 {self.args.max_goals}。")
                break
            if self.args.max_time > 0.0 and (self.io.now() - explore_start) >= self.args.max_time:
                self.io.log(f"[探索结束] 已达到探索时间上限 {self.args.max_time:.0f}s。")
                break

            pose = self.io.get_pose()
            latest_map = self.io.get_map()
            if pose is None or latest_map is None:
                self.io.sleep_step(0.2)
                continue

            if not self.args.explore_only and self.target_mem.has_target() and self.io.now() >= self.target_mem.cooldown_until:
                self.phase = "RECOVER"
                assert self.target_mem.est_xy is not None
                mtx, mty = self.target_mem.est_xy
                self.io.log(
                    f"[目标记忆重寻 #{self.target_mem.failed_pick_attempts + 1}/3] "
                    f"前往记忆目标 ({mtx:.2f}, {mty:.2f}) [{self.target_mem.method}, {len(self.target_mem.rays)}线] 的新观察角..."
                )
                rec_pose = plan_pregrasp_pose(
                    latest_map,
                    pose,
                    self.target_mem.est_xy,
                    self.target_mem.failed_poses,
                    min_clearance_m=self.args.clearance,
                    home_pose=cur_home,
                    max_radius_m=self.args.max_radius,
                    forward_half_angle_deg=self.args.forward_half_angle,
                    edge_margin_m=0.14,
                )
                rec_res = "no_pose"
                if rec_pose is not None:
                    rgx, rgy, rgyaw, _ = rec_pose
                    home_pan, near_pitch, _ = self.io.get_pan_home()
                    ready_at = self.io.set_arm_pan(home_pan, near_pitch, speed_scale=0.7)
                    while self.io.is_ok() and not self.io.is_stop_requested() and self.io.now() < ready_at:
                        self.io.sleep_step(0.04)
                    rec_res = self._navigate_to(
                        rgx,
                        rgy,
                        rgyaw,
                        min(self.args.goal_timeout, 25.0),
                        watch_camera=True,
                        pregrasp_target=self.target_mem.est_xy,
                        preview_label="RECOVER",
                        stuck_timeout_s=10.0,
                    )
                if rec_res == "stopped":
                    break
                if rec_res == "pregrasp_ready":
                    outcome_pick = self._handle_target_spotted(
                        self.last_spotted_det, self.last_spotted_pan, self.last_spotted_pitch, home_pose=cur_home
                    )
                    self.last_spotted_det = None
                    self.last_spotted_pan = None
                    self.last_spotted_pitch = None
                    if outcome_pick in ("grasped", "grip_uncertain"):
                        self.target_acquired = True
                        break
                    continue
                cur_rec = self.io.get_pose() or pose
                if rec_res == "succeeded" or math.hypot(cur_rec[0] - mtx, cur_rec[1] - mty) <= 0.85:
                    reacq = self._reacquire_target(pan_angles=(0.0, 35.0, -35.0, 70.0, -70.0), include_far=True)
                    if reacq is not None:
                        outcome_pick = self._handle_target_spotted(reacq[0], reacq[1], reacq[2], home_pose=cur_home)
                        if outcome_pick in ("grasped", "grip_uncertain"):
                            self.target_acquired = True
                            break
                        continue
                abandoned = self.target_mem.record_failure(
                    self.io.now(),
                    failed_pose=(rec_pose[0], rec_pose[1]) if rec_pose is not None else (cur_rec[0], cur_rec[1]),
                    cooldown_s=3.0,
                    max_failures=3,
                )
                if abandoned:
                    self.io.log("[目标记忆放弃] 连续 3 次不同角度重寻未果，继续探索其余区域。")
                    self.pick_ignore_zones.append((cur_rec[0], cur_rec[1], self.io.now() + 15.0))
                continue

            if not self.args.explore_only and (
                force_sweep_next
                or last_sweep_pose is None
                or math.hypot(pose[0] - last_sweep_pose[0], pose[1] - last_sweep_pose[1]) >= 0.25
                or abs(wrap_angle(pose[2] - last_sweep_pose[2])) >= math.radians(35.0)
            ):
                is_startup_sweep = last_sweep_pose is None
                last_sweep_pose = pose
                force_sweep_next = False
                spotted = self._sweep_here(pose, cur_home, is_startup=is_startup_sweep)
                if spotted is not None:
                    outcome_pick = self._handle_target_spotted(spotted[0], spotted[1], spotted[2], home_pose=cur_home)
                    if outcome_pick in ("grasped", "grip_uncertain"):
                        self.target_acquired = True
                        break
                    continue

            self.phase = "EXPLORE"
            latest_map = self.io.get_map()
            pose = self.io.get_pose() or pose
            if latest_map is None:
                continue
            frontiers = find_frontier_candidates(
                latest_map,
                pose,
                blacklist,
                min_clearance_m=self.args.clearance,
                min_frontier_cells=self.args.min_frontier,
                min_goal_dist_m=self.args.min_goal_dist,
                home_pose=cur_home,
                max_radius_m=self.args.max_radius,
                forward_half_angle_deg=self.args.forward_half_angle,
            )
            cand: FrontierCandidate | None = None
            if frontiers:
                cand = frontiers[0]
            elif not self.args.explore_only:
                viewpoints = find_visual_viewpoints(
                    latest_map,
                    self.coverage,
                    pose,
                    blacklist,
                    min_clearance_m=self.args.clearance,
                    cam_range_m=self.args.cam_range,
                    min_goal_dist_m=self.args.min_goal_dist,
                    home_pose=cur_home,
                    max_radius_m=self.args.max_radius,
                    forward_half_angle_deg=self.args.forward_half_angle,
                )
                if viewpoints:
                    cand = viewpoints[0]

            if cand is None:
                cur_shape = (latest_map.width, latest_map.height)
                if cur_shape != last_map_shape:
                    last_map_shape = cur_shape
                    empty_streak = 0
                    self.io.log("[搜索检查] 检测到地图仍在扩展，继续等待新前沿...")
                    self._spin_sleep(1.5)
                    continue
                empty_streak += 1
                msg = "无可用前沿" if self.args.explore_only else "无可用前沿或未扫视区域"
                self.io.log(f"[搜索检查] 当前{msg} ({empty_streak}/3)...")
                if empty_streak >= 3:
                    self.io.log("[探索结束] 场地已探索并扫视完毕。")
                    break
                self._spin_sleep(1.5)
                continue

            last_map_shape = (latest_map.width, latest_map.height)
            empty_streak = 0
            label = "雷达前沿" if cand.kind == "frontier" else "视觉扫视点"
            if is_pose_near_map_edge(latest_map, pose, margin_m=0.06)[0]:
                self._nudge_into_map_bounds()

            self.io.log(
                f"[前往{label} #{self.completed_goals + 1}] 目标=({cand.gx:.2f}, {cand.gy:.2f}, "
                f"{math.degrees(cand.gyaw):.0f}°) 距离={cand.dist_m:.2f}m "
                f"夹角={math.degrees(cand.bearing_rad):.0f}° 规模={cand.size} 净空={cand.clearance_m:.2f}m"
            )
            outcome = self._navigate_to(
                cand.gx,
                cand.gy,
                cand.gyaw,
                self.args.goal_timeout,
                frontier_anchor=(cand.anchor_x, cand.anchor_y) if cand.kind == "frontier" else None,
                viewpoint_target=(cand.anchor_x, cand.anchor_y) if cand.kind == "viewpoint" else None,
                watch_camera=not self.args.explore_only,
            )
            self.io.log(f"[{label}结果] {outcome}")

            latest_map = self.io.get_map()
            if outcome in ("map_edge_reverse", "failed:6", "rejected") and latest_map is not None and not self.io.is_stop_requested():
                cur_e = self.io.get_pose()
                if cur_e is not None and is_pose_near_map_edge(latest_map, cur_e, margin_m=0.08)[0]:
                    nudged = self._nudge_into_map_bounds()
                    if nudged >= 0.04 and not self.io.is_stop_requested():
                        outcome = self._navigate_to(
                            cand.gx,
                            cand.gy,
                            cand.gyaw,
                            self.args.goal_timeout,
                            frontier_anchor=(cand.anchor_x, cand.anchor_y) if cand.kind == "frontier" else None,
                            viewpoint_target=(cand.anchor_x, cand.anchor_y) if cand.kind == "viewpoint" else None,
                            watch_camera=not self.args.explore_only,
                        )
                        self.io.log(f"[入图重试{label}结果] {outcome}")

            if outcome in ("reverse_blocked:unknown", "reverse_limit") and not self.io.is_stop_requested():
                self._pull_away_from_wall(0.18)
                cur_rb = self.io.get_pose()
                direct_yaw = (
                    math.atan2(cand.gy - cur_rb[1], cand.gx - cur_rb[0])
                    if cur_rb is not None and math.hypot(cand.gx - cur_rb[0], cand.gy - cur_rb[1]) > 0.05
                    else cand.gyaw
                )
                outcome = self._navigate_to(
                    cand.gx,
                    cand.gy,
                    direct_yaw,
                    self.args.goal_timeout,
                    frontier_anchor=(cand.anchor_x, cand.anchor_y) if cand.kind == "frontier" else None,
                    viewpoint_target=(cand.anchor_x, cand.anchor_y) if cand.kind == "viewpoint" else None,
                    watch_camera=not self.args.explore_only,
                )
                self.io.log(f"[防盲倒重试{label}结果] {outcome}")

            if outcome not in ("succeeded", "cleared", "stopped", "target_spotted") and self.args.max_turn_legs != 0:
                cur_fail = self.io.get_pose()
                if cur_fail is not None:
                    fail_bearing = abs(wrap_angle(math.atan2(cand.gy - cur_fail[1], cand.gx - cur_fail[0]) - cur_fail[2]))
                    if fail_bearing > math.radians(60.0):
                        self.io.log(
                            f"[受限脱困] 前往{label}失败({outcome})且目标夹角 "
                            f"{math.degrees(fail_bearing):.0f}°，尝试多点揉库转向后重试..."
                        )
                        turned_deg, aligned = self._multi_point_turn((cand.gx, cand.gy), done_angle_deg=45.0)
                        if not self.io.is_stop_requested() and (aligned or turned_deg >= 18.0):
                            outcome = self._navigate_to(
                                cand.gx,
                                cand.gy,
                                cand.gyaw,
                                self.args.goal_timeout,
                                frontier_anchor=(cand.anchor_x, cand.anchor_y) if cand.kind == "frontier" else None,
                                viewpoint_target=(cand.anchor_x, cand.anchor_y) if cand.kind == "viewpoint" else None,
                                watch_camera=not self.args.explore_only,
                            )
                            self.io.log(f"[重试{label}结果] {outcome}")

            if outcome == "stopped":
                break
            if outcome == "target_spotted":
                outcome_pick = self._handle_target_spotted(
                    self.last_spotted_det, self.last_spotted_pan, self.last_spotted_pitch, home_pose=cur_home
                )
                self.last_spotted_det = None
                self.last_spotted_pan = None
                self.last_spotted_pitch = None
                if outcome_pick in ("grasped", "grip_uncertain"):
                    self.target_acquired = True
                    break
                continue
            if outcome in ("succeeded", "cleared"):
                self.completed_goals += 1
                force_sweep_next = True
            else:
                blacklist.append((cand.gx, cand.gy))
                if cand.kind == "frontier":
                    blacklist.append((cand.anchor_x, cand.anchor_y))

            self._spin_sleep(self.args.pause)

        home_err_m = math.inf
        if not self.args.no_return and not self.io.is_stop_requested():
            self.phase = "RETURN"
            ret_max_rev = max(0.80, self.args.max_reverse_dist) if self.args.max_reverse_dist > 0.0 else 0.0
            ret_mode = "携带红块" if self.target_acquired else "空手"
            self.io.log(f"[开始返航] ({ret_mode}) 目标起点=({hx:.2f}, {hy:.2f})（不限终态朝向，优先贴近起点）")
            cur_pre = self.io.get_pose()
            latest_map = self.io.get_map()
            if cur_pre is not None and latest_map is not None and is_pose_near_map_edge(latest_map, cur_pre, margin_m=0.06)[0]:
                self._nudge_into_map_bounds()
                cur_pre = self.io.get_pose()
                latest_map = self.io.get_map()
            front_scan_dist, _, _ = self.io.get_front_scan()
            if cur_pre is not None and math.hypot(hx - cur_pre[0], hy - cur_pre[1]) > 0.35:
                turn_tgt = (
                    choose_return_turn_target(latest_map, cur_pre, (hx, hy), self.trail)
                    if latest_map is not None
                    else (hx, hy)
                )
                turn_bearing = abs(wrap_angle(math.atan2(turn_tgt[1] - cur_pre[1], turn_tgt[0] - cur_pre[0]) - cur_pre[2]))
                need_pre_turn = turn_bearing > math.radians(85.0) and (
                    turn_tgt != (hx, hy)
                    or latest_map is None
                    or is_turn_space_tight(latest_map, cur_pre, front_scan_dist=front_scan_dist)
                )
                if need_pre_turn:
                    tgt_label = "起点" if turn_tgt == (hx, hy) else "来路出口"
                    if self.args.max_turn_legs != 0:
                        turned_pre, aligned_pre = self._multi_point_turn(turn_tgt, done_angle_deg=50.0)
                        if turned_pre > 1.0 or aligned_pre:
                            self.io.log(
                                f"[返航预调头] {tgt_label}在车后({math.degrees(turn_bearing):.0f}°)，"
                                f"多点揉库转正 {turned_pre:.0f}°（aligned={aligned_pre}）。"
                            )
                    else:
                        backed_pre = self._safe_pullback_from_wall(0.35, target_xy=turn_tgt)
                        if backed_pre > 0.01:
                            self.io.log(f"[返航预调头] {tgt_label}在车后({math.degrees(turn_bearing):.0f}°)，已安全倒转脱壁 {backed_pre * 100.0:.1f} cm。")
            cur_first = self.io.get_pose() or cur_home
            latest_map = self.io.get_map()
            first_yaw = compute_return_approach_yaw(cur_first, cur_home)
            nav_hx, nav_hy = (
                snap_point_inside_map(latest_map, (hx, hy), margin_m=0.14, min_clearance_m=0.22)
                if latest_map is not None
                else (hx, hy)
            )
            ret_outcome = self._navigate_to(
                nav_hx,
                nav_hy,
                first_yaw,
                40.0,
                preview_label="RETURN HOME",
                stuck_timeout_s=14.0,
                max_reverse_override=ret_max_rev,
                no_progress_timeout_s=15.0,
            )
            if ret_outcome != "succeeded" and not self.io.is_stop_requested():
                cur_r = self.io.get_pose()
                latest_map = self.io.get_map()
                turn_tgt_r = (
                    choose_return_turn_target(latest_map, cur_r, (hx, hy), self.trail)
                    if cur_r is not None and latest_map is not None
                    else (hx, hy)
                )
                if self.args.max_turn_legs != 0:
                    turned_ret, aligned_ret = self._multi_point_turn(turn_tgt_r, done_angle_deg=45.0)
                    self.io.log(
                        f"[返航揉库脱困] 朝向{'起点' if turn_tgt_r == (hx, hy) else '来路出口'}累计转正 {turned_ret:.0f}°（aligned={aligned_ret}）。"
                    )
                    if turned_ret < 12.0 and not self.io.is_stop_requested():
                        pulled = self._pull_away_from_wall(0.22)
                        if pulled > 0.02:
                            self.io.log(f"[返航脱壁前移] 已沿空旷侧前移 {pulled * 100.0:.1f} cm 脱离障碍膨胀区。")
                            cur_p = self.io.get_pose()
                            if cur_p is not None:
                                b_after = abs(
                                    wrap_angle(math.atan2(turn_tgt_r[1] - cur_p[1], turn_tgt_r[0] - cur_p[0]) - cur_p[2])
                                )
                                if b_after > math.radians(45.0) and not self.io.is_stop_requested():
                                    turned_ret2, aligned_ret2 = self._multi_point_turn(turn_tgt_r, done_angle_deg=45.0)
                                    self.io.log(f"[返航揉库复试] 累计转正 {turned_ret2:.0f}°（aligned={aligned_ret2}）。")
                else:
                    backed = self._safe_pullback_from_wall(0.25, target_xy=turn_tgt_r)
                    if backed > 0.01:
                        self.io.log(f"[返航脱困] 确认车尾空旷，已安全后退转向 {backed * 100.0:.1f} cm 远离障碍。")
                    else:
                        self.io.log("[返航脱困] 跳过直退（车尾未确认为已知空地）。")

                cur_dir = self.io.get_pose()
                latest_map = self.io.get_map()
                front_scan_dist, _, _ = self.io.get_front_scan()
                if (
                    cur_dir is not None
                    and latest_map is not None
                    and not self.io.is_stop_requested()
                    and is_direct_home_corridor_clear(
                        latest_map, cur_dir, (hx, hy), front_scan_dist=front_scan_dist, max_dist_m=1.60
                    )
                ):
                    d_dir = math.hypot(hx - cur_dir[0], hy - cur_dir[1])
                    self.io.log(f"[直行返航] 距起点 {d_dir:.2f}m 且前方通道净空，跳过 Nav2 震荡直接安全驶回起点！")
                    dir_res = self._crawl_to_home((hx, hy), max_dist_m=1.60, timeout_s=22.0)
                    self.io.log(f"[直行返航结果] {dir_res}")
                    if dir_res in ("arrived", "close"):
                        ret_outcome = "succeeded"

                if ret_outcome != "succeeded" and not self.io.is_stop_requested():
                    cur = self.io.get_pose() or cur_home
                    latest_map = self.io.get_map()
                    approach_yaw = compute_return_approach_yaw(cur, cur_home)
                    nav_hx, nav_hy = (
                        snap_point_inside_map(latest_map, (hx, hy), margin_m=0.14, min_clearance_m=0.22)
                        if latest_map is not None
                        else (hx, hy)
                    )
                    self.io.log(f"[返航重试] 首次未成功({ret_outcome})，沿直线朝向 {math.degrees(approach_yaw):.0f}° 贴近起点")
                    ret_outcome = self._navigate_to(
                        nav_hx,
                        nav_hy,
                        approach_yaw,
                        40.0,
                        preview_label="RETURN RETRY",
                        stuck_timeout_s=14.0,
                        max_reverse_override=ret_max_rev,
                        no_progress_timeout_s=15.0,
                    )

            if ret_outcome != "succeeded" and not self.io.is_stop_requested():
                cur = self.io.get_pose()
                if cur is not None and math.hypot(cur[0] - hx, cur[1] - hy) > 0.45:
                    wps = build_return_waypoints(self.trail, (cur[0], cur[1]), (hx, hy))
                    if wps:
                        self.io.log(f"[返航面包屑回退] 沿来路 {len(wps)} 个安全途经点分段返航...")
                        for idx, (wx, wy) in enumerate(wps):
                            if self.io.is_stop_requested():
                                break
                            cur_wp = self.io.get_pose()
                            latest_map = self.io.get_map()
                            front_scan_dist, _, _ = self.io.get_front_scan()
                            if (
                                cur_wp is not None
                                and self.args.max_turn_legs != 0
                                and (
                                    latest_map is None
                                    or is_turn_space_tight(latest_map, cur_wp, front_scan_dist=front_scan_dist)
                                )
                            ):
                                wp_b = abs(wrap_angle(math.atan2(wy - cur_wp[1], wx - cur_wp[0]) - cur_wp[2]))
                                if wp_b > math.radians(70.0):
                                    self._multi_point_turn((wx, wy), done_angle_deg=45.0)
                            nx, ny = wps[idx + 1] if idx + 1 < len(wps) else (hx, hy)
                            wyaw = math.atan2(ny - wy, nx - wx) if math.hypot(nx - wx, ny - wy) > 0.05 else hyaw
                            wp_res = self._navigate_to(
                                wx,
                                wy,
                                wyaw,
                                30.0,
                                preview_label="RETURN WP",
                                stuck_timeout_s=14.0,
                                max_reverse_override=ret_max_rev,
                                no_progress_timeout_s=14.0,
                            )
                            if wp_res != "succeeded" and not self.io.is_stop_requested() and self.args.max_turn_legs != 0:
                                cur_wp2 = self.io.get_pose()
                                if cur_wp2 is not None:
                                    wp_b2 = abs(wrap_angle(math.atan2(wy - cur_wp2[1], wx - cur_wp2[0]) - cur_wp2[2]))
                                    if wp_b2 > math.radians(50.0):
                                        self._multi_point_turn((wx, wy), done_angle_deg=40.0)
                                        wp_res = self._navigate_to(
                                            wx,
                                            wy,
                                            wyaw,
                                            30.0,
                                            preview_label="RETURN WP RETRY",
                                            stuck_timeout_s=14.0,
                                            max_reverse_override=ret_max_rev,
                                            no_progress_timeout_s=14.0,
                                        )
                            self.io.log(f"[返航途经点 {idx + 1}/{len(wps)}] ({wx:.2f}, {wy:.2f}) -> {wp_res}")
                    if not self.io.is_stop_requested():
                        cur = self.io.get_pose() or cur_home
                        latest_map = self.io.get_map()
                        approach_yaw = compute_return_approach_yaw(cur, cur_home)
                        nav_hx, nav_hy = (
                            snap_point_inside_map(latest_map, (hx, hy), margin_m=0.14, min_clearance_m=0.22)
                            if latest_map is not None
                            else (hx, hy)
                        )
                        ret_outcome = self._navigate_to(
                            nav_hx,
                            nav_hy,
                            approach_yaw,
                            40.0,
                            preview_label="RETURN FINAL",
                            stuck_timeout_s=14.0,
                            max_reverse_override=ret_max_rev,
                            no_progress_timeout_s=15.0,
                        )

            final_crawl_res = self._crawl_to_home(
                (hx, hy),
                max_dist_m=0.65 if ret_outcome == "succeeded" else 1.40,
                timeout_s=6.0 if ret_outcome == "succeeded" else 20.0,
            )
            if final_crawl_res != "skip":
                self.io.log(f"[返航末段缓进] 结束({final_crawl_res})")
                if final_crawl_res in ("arrived", "close"):
                    ret_outcome = "succeeded"

            final_pose = self.io.get_pose()
            if final_pose is not None:
                err_cm = math.hypot(final_pose[0] - hx, final_pose[1] - hy) * 100.0
                self.io.log(
                    f"[返航完成] ({ret_mode}) 状态={ret_outcome}，最终位姿=({final_pose[0]:.2f}, {final_pose[1]:.2f})，距起点误差: {err_cm:.1f} cm"
                )
                home_err_m = math.hypot(final_pose[0] - hx, final_pose[1] - hy)
            else:
                self.io.log(f"[返航完成] ({ret_mode}) 状态={ret_outcome}，未能读取最终 TF 位姿。")
                home_err_m = 0.0 if ret_outcome == "succeeded" else math.inf
            self.last_return_outcome = ret_outcome

            if self.target_acquired and not self.io.is_stop_requested() and self.io.has_vision():
                if home_err_m <= 0.60:
                    self.phase = "PLACE"
                    self.io.stop_chassis()
                    self._spin_sleep(0.30)
                    self.io.log("[放置目标] 已回到起点，正在执行仿抓取动作放下红块并松开夹爪...")
                    self.io.show_preview("PLACING TARGET...", None, 0.0, force=True)
                    self.placed = self.io.place_held_target()
                    if self.placed:
                        self.io.log("[放置完成] 目标已放下，机械臂已回到默认姿态。")
                    else:
                        self.io.log("[放置中止] 放置动作被中断。")
                else:
                    self.io.log(
                        f"[暂不放置] 当前距起点 {home_err_m * 100.0:.1f} cm（> 60 cm），"
                        "未靠近起点保持夹紧不松爪。"
                    )
        elif self.args.no_return:
            self.io.log("[跳过返航] 已指定 --no-return。")

        self.phase = "STOPPED" if self.io.is_stop_requested() else "DONE"
        return {
            "target_acquired": self.target_acquired,
            "placed": self.placed,
            "return_outcome": self.last_return_outcome,
            "home_err_m": home_err_m,
            "return_kturns": self.return_kturns,
            "completed_goals": self.completed_goals,
        }


def run_ros_mission(args: argparse.Namespace) -> int:
    """Run online frontier + visual coverage exploration, red-block pick, and return-home via RosRobotIO."""
    from pathlib import Path
    import rclpy
    from action_msgs.msg import GoalStatus
    from geometry_msgs.msg import PoseStamped, Twist
    from nav2_msgs.action import NavigateToPose
    from nav_msgs.msg import OccupancyGrid
    from rclpy.action import ActionClient
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
    from rclpy.signals import SignalHandlerOptions
    from rclpy.time import Time
    from rclpy.utilities import remove_ros_args
    from sensor_msgs.msg import LaserScan
    import tf2_ros

    stop_requested = False

    def _on_signal(_signum, _frame):
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    rclpy.init(args=remove_ros_args(sys.argv), signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node("mars_mission_explorer")

    latest_map: GridMap | None = None
    front_scan_dist = math.inf
    front_left_dist = math.inf
    front_right_dist = math.inf
    demo = None
    pick_mod = None
    search_home: tuple[int, int] | None = None
    brain_ref: list[MissionBrain] = []
    cv2_mod = None
    camera_ui_ok = False
    preview_win_name = "Mars Mission - Camera"
    last_preview_t = 0.0

    def _close_patrol_preview() -> None:
        if cv2_mod is not None and camera_ui_ok:
            try:
                cv2_mod.destroyWindow(preview_win_name)
            except Exception:
                pass

    def _show_patrol_frame(
        status_text: str,
        det=None,
        pan_deg: float = 0.0,
        force: bool = False,
        pitch_label: str = "",
        min_bottom_frac: float = 0.05,
    ) -> str | None:
        nonlocal cv2_mod, camera_ui_ok, last_preview_t
        if not args.show_camera or demo is None or demo.frame is None:
            return None
        now = time.monotonic()
        if not force and (now - last_preview_t) < 0.15:
            return None
        if cv2_mod is None:
            try:
                import cv2 as _cv2  # noqa: PLC0415

                cv2_mod = _cv2
                cv2_mod.namedWindow(preview_win_name, cv2_mod.WINDOW_NORMAL)
                cv2_mod.resizeWindow(preview_win_name, 480, 360)
                camera_ui_ok = True
                print(f'[相机预览] 已打开实时画面窗口 "{preview_win_name}"')
            except Exception as exc:
                print(f"[相机预览] OpenCV 窗口不可用，已自动关闭预览: {exc}")
                camera_ui_ok = False
                return None
        if not camera_ui_ok:
            return None
        last_preview_t = now
        try:
            vis = demo.frame.copy()
            h, w = vis.shape[:2]
            floor_y = int(min_bottom_frac * h)
            cv2_mod.line(vis, (0, floor_y), (w - 1, floor_y), (180, 180, 0), 1)
            if det is not None:
                center, (bx, by, bw, bh) = det
                cv2_mod.rectangle(vis, (bx, by), (bx + bw - 1, by + bh - 1), (0, 255, 255), 2)
                cv2_mod.circle(vis, center, 4, (0, 255, 255), -1)
            cv2_mod.rectangle(vis, (0, 0), (w - 1, 28), (24, 24, 24), -1)
            pitch_txt = f" pitch={pitch_label}" if pitch_label else ""
            seen_n = len(brain_ref[0].coverage.seen) if brain_ref else 0
            cv2_mod.putText(
                vis,
                f"{status_text} | pan={pan_deg:+.0f} deg{pitch_txt} | seen={seen_n}",
                (8, 19),
                cv2_mod.FONT_HERSHEY_SIMPLEX,
                0.48,
                (255, 255, 255),
                1,
            )
            cv2_mod.imshow(preview_win_name, vis)
            k = cv2_mod.waitKey(1) & 0xFF
            return chr(k).lower() if 0 < k < 256 else None
        except Exception as exc:
            print(f"[相机预览] 显示失败，已自动关闭预览: {exc}")
            camera_ui_ok = False
            return None

    class _TerminalKeyReader:
        """Non-blocking single-key terminal reader preserving Ctrl+C SIGINT."""

        def __init__(self) -> None:
            self._fd: int | None = None
            self._old_attrs = None
            self._select = None
            self._termios = None
            self._os = None

        def __enter__(self) -> "_TerminalKeyReader":
            try:
                import os as _os  # noqa: PLC0415
                import select as _select  # noqa: PLC0415
                import termios as _termios  # noqa: PLC0415
                import tty as _tty  # noqa: PLC0415

                if sys.stdin.isatty():
                    fd = sys.stdin.fileno()
                    self._old_attrs = _termios.tcgetattr(fd)
                    _tty.setcbreak(fd)
                    self._fd = fd
                    self._select = _select
                    self._termios = _termios
                    self._os = _os
            except Exception:
                self._fd = None
                self._old_attrs = None
            return self

        def poll(self) -> str | None:
            if self._fd is None or self._select is None or self._os is None:
                return None
            try:
                ready, _, _ = self._select.select([self._fd], [], [], 0.0)
                if not ready:
                    return None
                raw = self._os.read(self._fd, 1)
                return raw.decode("utf-8", "ignore").lower() if raw else None
            except Exception:
                return None

        def __exit__(self, _exc_type, _exc, _tb) -> None:
            if self._fd is not None and self._old_attrs is not None and self._termios is not None:
                try:
                    self._termios.tcsetattr(self._fd, self._termios.TCSADRAIN, self._old_attrs)
                except Exception:
                    pass

    def _wait_for_key(valid_keys: tuple[str, ...], prompt_text: str, overlay_text: str) -> str | None:
        print(prompt_text)
        sys.stdout.flush()
        with _TerminalKeyReader() as reader:
            while rclpy.ok() and not stop_requested:
                rclpy.spin_once(node, timeout_sec=0.05)
                if demo is not None:
                    rclpy.spin_once(demo, timeout_sec=0.0)
                cv_key = _show_patrol_frame(overlay_text, None, 0.0)
                if cv_key in valid_keys:
                    return cv_key
                term_key = reader.poll()
                if term_key in valid_keys:
                    return term_key
        return None

    def _on_map(msg: OccupancyGrid) -> None:
        nonlocal latest_map
        info = msg.info
        if info.width <= 0 or info.height <= 0 or info.resolution <= 0.0:
            return
        arr = np.asarray(msg.data, dtype=np.int8).reshape((info.height, info.width))
        q = info.origin.orientation
        latest_map = GridMap(
            width=int(info.width),
            height=int(info.height),
            resolution=float(info.resolution),
            origin_x=float(info.origin.position.x),
            origin_y=float(info.origin.position.y),
            origin_yaw=yaw_from_quat(q.x, q.y, q.z, q.w),
            grid=arr,
        )

    def _on_scan(msg: LaserScan) -> None:
        nonlocal front_scan_dist, front_left_dist, front_right_dist
        best = math.inf
        best_l = math.inf
        best_r = math.inf
        angle = msg.angle_min
        half_cone = math.radians(35.0)
        for dist in msg.ranges:
            if math.isfinite(dist) and msg.range_min < dist < msg.range_max:
                rel = wrap_angle(angle)
                if abs(rel) <= half_cone and dist < best:
                    best = dist
                if math.radians(5.0) <= rel <= math.radians(45.0) and dist < best_l:
                    best_l = dist
                if math.radians(-45.0) <= rel <= math.radians(-5.0) and dist < best_r:
                    best_r = dist
            angle += msg.angle_increment
        front_scan_dist = best
        front_left_dist = best_l
        front_right_dist = best_r

    map_qos = QoSProfile(
        depth=1,
        durability=DurabilityPolicy.TRANSIENT_LOCAL,
        reliability=ReliabilityPolicy.RELIABLE,
    )
    node.create_subscription(OccupancyGrid, "/map", _on_map, map_qos)
    node.create_subscription(LaserScan, "/scan", _on_scan, qos_profile_sensor_data)
    cmd_pub = node.create_publisher(Twist, "/controller/cmd_vel", 1)
    tf_buffer = tf2_ros.Buffer()
    tf_listener = tf2_ros.TransformListener(tf_buffer, node)
    nav_client = ActionClient(node, NavigateToPose, "navigate_to_pose")

    def _lookup_pose() -> tuple[float, float, float] | None:
        try:
            tf = tf_buffer.lookup_transform("map", "base_footprint", Time())
        except Exception:
            return None
        t = tf.transform.translation
        q = tf.transform.rotation
        return (float(t.x), float(t.y), yaw_from_quat(q.x, q.y, q.z, q.w))

    def _stop_chassis() -> None:
        zero = Twist()
        for _ in range(3):
            cmd_pub.publish(zero)
            time.sleep(0.05)

    class RosRobotIO(RobotIO):
        """Real-robot ROS2 Humble implementation of RobotIO."""

        def now(self) -> float:
            return time.monotonic()

        def sleep_step(self, dt_s: float) -> None:
            rclpy.spin_once(node, timeout_sec=max(0.0, dt_s))
            if demo is not None:
                rclpy.spin_once(demo, timeout_sec=0.0)

        def is_ok(self) -> bool:
            return rclpy.ok()

        def is_stop_requested(self) -> bool:
            return stop_requested

        def get_pose(self) -> tuple[float, float, float] | None:
            return _lookup_pose()

        def get_map(self) -> GridMap | None:
            return latest_map

        def get_front_scan(self) -> tuple[float, float, float]:
            return (front_scan_dist, front_left_dist, front_right_dist)

        def publish_cmd_vel(self, vx: float, wz: float) -> None:
            msg = Twist()
            msg.linear.x = float(vx)
            msg.angular.z = float(wz)
            cmd_pub.publish(msg)

        def stop_chassis(self) -> None:
            _stop_chassis()

        def send_nav_goal(self, gx: float, gy: float, gyaw: float) -> object | None:
            goal_msg = NavigateToPose.Goal()
            pose = PoseStamped()
            pose.header.frame_id = "map"
            pose.header.stamp = node.get_clock().now().to_msg()
            pose.pose.position.x = float(gx)
            pose.pose.position.y = float(gy)
            qx, qy, qz, qw = quat_from_yaw(gyaw)
            pose.pose.orientation.x = qx
            pose.pose.orientation.y = qy
            pose.pose.orientation.z = qz
            pose.pose.orientation.w = qw
            goal_msg.pose = pose
            send_fut = nav_client.send_goal_async(goal_msg)
            while rclpy.ok() and not send_fut.done():
                if stop_requested:
                    return None
                rclpy.spin_once(node, timeout_sec=0.1)
            goal_handle = send_fut.result()
            if goal_handle is None or not goal_handle.accepted:
                return None
            return (goal_handle, goal_handle.get_result_async())

        def poll_nav_goal(self, handle: object) -> tuple[bool, str]:
            _, result_fut = handle
            if not result_fut.done():
                return (False, "running")
            res = result_fut.result()
            status = res.status if res is not None else GoalStatus.STATUS_UNKNOWN
            return (True, "succeeded" if status == GoalStatus.STATUS_SUCCEEDED else f"failed:{status}")

        def cancel_nav_goal(self, handle: object) -> None:
            if handle is None:
                return
            goal_handle, _ = handle
            try:
                cancel_fut = goal_handle.cancel_goal_async()
                deadline = time.monotonic() + 2.0
                while rclpy.ok() and not cancel_fut.done() and time.monotonic() < deadline:
                    rclpy.spin_once(node, timeout_sec=0.1)
            except Exception:
                pass

        def has_vision(self) -> bool:
            return demo is not None and pick_mod is not None and search_home is not None

        def get_camera_info(self) -> tuple[int, int, float, float, int]:
            if demo is None:
                return (640, 480, 473.4507, 323.5512, 640)
            fx_cal, cx_cal, cal_w = getattr(demo, "camera_intrinsics", (473.4507, 323.5512, 640))
            return (demo.image_width, demo.image_height, float(fx_cal), float(cx_cal), int(cal_w))

        def get_pan_home(self) -> tuple[int, int, int]:
            if search_home is None:
                return (510, 100, 204)
            raised_p = getattr(demo, "search_raised_pulse", None) or search_home[1]
            return (int(search_home[0]), int(search_home[1]), int(raised_p))

        def get_latest_frame_time(self) -> float:
            return float(demo.frame_at) if demo is not None else 0.0

        def detect_red_frame(self, last_frame_at: float) -> tuple[object | None, float]:
            if demo is None or pick_mod is None:
                return (None, last_frame_at)
            rclpy.spin_once(demo, timeout_sec=0.0)
            if demo.frame is not None and demo.frame_at > last_frame_at:
                return (pick_mod.find_red_block(demo.frame, far=True), float(demo.frame_at))
            return (None, last_frame_at)

        def set_arm_pan(self, pan_pulse: int, pitch_pulse: int, speed_scale: float = 0.7) -> float:
            if demo is None:
                return time.monotonic()
            return float(demo.set_patrol_pan(pan_pulse, pitch_pulse=pitch_pulse, speed_scale=speed_scale))

        def restore_patrol_arm(self) -> None:
            if demo is not None and pick_mod is not None and search_home is not None:
                demo.play(pick_mod.FAR_OBSERVE)
                demo.set_patrol_pan(search_home[0], pitch_pulse=search_home[1])

        def run_pick_task(
            self,
            initial_detection,
            initial_pan_pulse: int | None,
            initial_pitch_pulse: int | None,
            timeout_s: float,
            d_emergency: float,
            front_dist_fn,
            rear_safe_fn,
        ) -> tuple[str, str]:
            if demo is None:
                return ("failed", "vision unavailable")
            result = demo.run_pick_task(
                initial_detection=initial_detection,
                initial_pan_pulse=initial_pan_pulse,
                initial_pitch_pulse=initial_pitch_pulse,
                timeout_s=timeout_s,
                show_window=camera_ui_ok,
                stop_check=lambda: stop_requested,
                front_dist_fn=front_dist_fn,
                emergency_dist_m=d_emergency,
                rear_safe_fn=rear_safe_fn,
                near_emergency_dist_m=0.16,
                spin_extra_fn=lambda: rclpy.spin_once(node, timeout_sec=0.0),
            )
            return (result, getattr(demo, "message", ""))

        def move_to_carry_pose(self, duration: float = 1.0) -> float:
            return float(demo.move_to_carry_pose(duration=duration)) if demo is not None else 0.0

        def place_held_target(self) -> bool:
            if demo is None:
                return False
            return bool(demo.place_held_target(stop_check=lambda: stop_requested))

        def show_preview(
            self,
            status_text: str,
            det=None,
            pan_deg: float = 0.0,
            force: bool = False,
            pitch_label: str = "",
            min_bottom_frac: float = 0.05,
        ) -> None:
            _show_patrol_frame(
                status_text, det, pan_deg, force=force, pitch_label=pitch_label, min_bottom_frac=min_bottom_frac
            )

        def close_preview(self) -> None:
            _close_patrol_preview()

    try:
        print("[初始化] 等待 /map、TF(map -> base_footprint) 与 /navigate_to_pose...")
        wait_deadline = time.monotonic() + 20.0
        home_pose: tuple[float, float, float] | None = None
        server_ready = False
        while rclpy.ok() and not stop_requested and time.monotonic() < wait_deadline:
            rclpy.spin_once(node, timeout_sec=0.2)
            if home_pose is None:
                home_pose = _lookup_pose()
            if not server_ready:
                server_ready = nav_client.wait_for_server(timeout_sec=0.1)
            if latest_map is not None and home_pose is not None and server_ready:
                break

        if stop_requested:
            print("[中止] 收到退出信号。")
            return 0
        if latest_map is None or home_pose is None or not server_ready:
            print(
                f"[错误] 就绪超时: map={'OK' if latest_map else 'MISSING'}, "
                f"tf={'OK' if home_pose else 'MISSING'}, "
                f"nav2={'OK' if server_ready else 'MISSING'}。"
                "请确认桌面 SLAM 与 Nav2 bringup 已启动。"
            )
            return 1

        near_cam_range = min(0.85, args.cam_range)
        if not args.explore_only:
            script_dir = str(Path(__file__).resolve().parent)
            if script_dir not in sys.path:
                sys.path.insert(0, script_dir)
            import straight_pick_demo as pick_mod  # noqa: PLC0415

            print("[初始化] 准备相机与机械臂（切换 init 远视姿态并测量空爪 ID 10 基准）...")
            demo = pick_mod.Demo(allow_reverse=not args.no_pick_reverse, allow_search_advance=False)
            search_home = demo.init_far_pose_and_empty_ref(stop_check=lambda: stop_requested)
            raised_p = getattr(demo, "search_raised_pulse", search_home[1])
            print(
                f"[初始化完成] 远视基准 ID1={search_home[0]}, ID4={search_home[1]}, "
                f"抬头ID4={raised_p}, 空爪参考={demo.grip_empty}, 近/远扫视={near_cam_range:.2f}m/{args.cam_range:.2f}m"
            )
            _show_patrol_frame("INIT READY", None, 0.0, force=True, pitch_label="near")

        ros_io = RosRobotIO()
        brain = MissionBrain(ros_io, args)
        brain_ref.append(brain)

        if not args.auto_start:
            start_key = _wait_for_key(
                ("g", "q"),
                "[系统就绪] 按 g 启动任务 | 按 q 退出 | 运行中随时按 Ctrl+C 中止",
                "READY [G: start | Q: quit]",
            )
            if start_key != "g":
                print("[已退出] 未启动任务。")
                return 0

        round_num = 1
        while rclpy.ok() and not stop_requested:
            brain.run_round(round_num, home_pose)
            if stop_requested or args.auto_start:
                break
            next_key = _wait_for_key(
                ("r", "q"),
                f"[第 {round_num} 轮结束] 按 r 再来一遍 | 按 q 退出 | Ctrl+C 关闭",
                "DONE [R: restart | Q: quit]",
            )
            if next_key == "r":
                round_num += 1
                continue
            print("[已退出] 任务结束。")
            break

    finally:
        _stop_chassis()
        if cv2_mod is not None:
            try:
                cv2_mod.destroyAllWindows()
            except Exception:
                pass
        if demo is not None:
            demo.cancel_grip_read()
            demo.stop()
            demo.center_wheels(time.monotonic())
            demo.destroy_node()
        tf_listener.unregister()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

    return 0


def _make_explored_box(width: int = 80, height: int = 80, res: float = 0.05) -> tuple[GridMap, np.ndarray]:
    """Create an unknown grid with an explored central room bounded by walls."""
    grid = np.full((height, width), -1, dtype=np.int8)
    grid[20:60, 20:60] = 0
    grid[19, 19:61] = 100
    grid[60, 19:61] = 100
    grid[19:61, 19] = 100
    grid[19:61, 60] = 100
    gmap = GridMap(width=width, height=height, resolution=res, origin_x=0.0, origin_y=0.0, origin_yaw=0.0, grid=grid)
    return gmap, grid


def run_self_tests() -> None:
    """Run offline unit tests for frontier detection, clearance, and scoring."""
    # 1. Forward vs rear frontier bias (smaller forward frontier beats wider closer rear one)
    gmap, grid = _make_explored_box()
    grid[32:48, 60] = -1  # smaller forward frontier (+x, ~0.95m ahead)
    grid[22:58, 19] = -1  # wider rear frontier (-x, ~0.88-0.92m behind, >=0.85m)
    cands = find_frontier_candidates(gmap, (2.0, 2.0, 0.0), [], min_clearance_m=0.25)
    assert len(cands) >= 2, f"Expected >=2 candidates, got {len(cands)}"
    assert cands[0].gx > 2.0, f"Expected forward frontier first, got gx={cands[0].gx:.2f}"

    # 2. Obstacle clearance filtering + safe pullback
    gmap, grid = _make_explored_box()
    # Narrow 3-cell gap (0.15m) near bottom wall: clearance <= 2 cells (0.10m) < 0.25m -> rejected
    grid[20:23, 60] = -1
    # Wide opening near middle-right (rows 34..46, well away from top/bottom walls) -> kept
    grid[34:46, 60] = -1
    cands = find_frontier_candidates(gmap, (2.0, 2.0, 0.0), [], min_clearance_m=0.25, min_frontier_cells=3)
    assert len(cands) == 1, f"Expected 1 safe frontier, got {len(cands)}: {cands}"
    assert cands[0].clearance_m >= 0.25 - 1e-6
    assert cands[0].gx <= cands[0].anchor_x, "Goal should be in/stepped back into known free space"

    # 3. Tiny noise cluster rejection (< min_frontier_cells)
    gmap, grid = _make_explored_box()
    grid[39:42, 60] = -1  # only 3 frontier cells
    cands = find_frontier_candidates(gmap, (2.0, 2.0, 0.0), [], min_clearance_m=0.25, min_frontier_cells=5)
    assert len(cands) == 0, f"Expected tiny cluster rejected, got {len(cands)}"

    # 4. Outward unknown heading points into unknown region
    gmap, grid = _make_explored_box()
    grid[60, 32:48] = -1  # opening on +y wall
    cands = find_frontier_candidates(gmap, (2.0, 1.5, math.pi / 2), [], min_clearance_m=0.25)
    assert len(cands) == 1
    assert abs(wrap_angle(cands[0].gyaw - math.pi / 2)) < 0.35, f"Expected +y heading, got {cands[0].gyaw}"

    # 5. Blacklist filtering
    gmap, grid = _make_explored_box()
    grid[32:48, 60] = -1
    cands = find_frontier_candidates(gmap, (2.0, 2.0, 0.0), [], min_clearance_m=0.25)
    assert len(cands) == 1
    bl = [(cands[0].gx, cands[0].gy)]
    cands_after = find_frontier_candidates(gmap, (2.0, 2.0, 0.0), bl, min_clearance_m=0.25)
    assert len(cands_after) == 0, "Blacklisted frontier should be filtered out"

    # 6. min_goal_dist filtering
    gmap, grid = _make_explored_box()
    grid[32:48, 60] = -1  # frontier around x=2.95m
    assert len(find_frontier_candidates(gmap, (2.0, 2.0, 0.0), [], min_clearance_m=0.25)) == 1
    cands_close = find_frontier_candidates(
        gmap, (2.85, 2.0, 0.0), [], min_clearance_m=0.25, min_goal_dist_m=0.50
    )
    assert len(cands_close) == 0, "Frontier inside min_goal_dist should be skipped"

    # 7. is_frontier_cleared before and after unknown cells become free
    gmap, grid = _make_explored_box()
    grid[34:46, 60:68] = -1
    anchor_x, anchor_y = grid_to_world(gmap, 59, 40)
    assert not is_frontier_cleared(gmap, anchor_x, anchor_y, check_radius_m=0.30)
    grid[30:50, 58:69] = 0
    assert is_frontier_cleared(gmap, anchor_x, anchor_y, check_radius_m=0.30)

    # 8. Fully explored enclosed room returns empty list
    gmap, _ = _make_explored_box()
    assert find_frontier_candidates(gmap, (2.0, 2.0, 0.0), [], min_clearance_m=0.25) == []

    # 9. Reverse guard checks unknown, obstacle, and scanned free behind the robot (0.16-0.26m)
    gmap, grid = _make_explored_box()
    grid[38:42, 34:37] = -1  # unknown behind robot at (2.0, 2.0, 0.0) -> x in [1.70, 1.85]
    assert is_rear_unsafe_to_reverse(gmap, (2.0, 2.0, 0.0)) == (True, "unknown")
    grid[38:42, 34:37] = 0
    assert is_rear_unsafe_to_reverse(gmap, (2.0, 2.0, 0.0)) == (False, "free")
    grid[39:41, 35] = 100  # obstacle behind robot (~0.225m rear)
    assert is_rear_unsafe_to_reverse(gmap, (2.0, 2.0, 0.0)) == (True, "obstacle")

    # 10. Rear blind-spot frontier (<0.85m, >120 deg) is filtered out while forward frontier stays
    gmap, grid = _make_explored_box()
    grid[28:52, 18:28] = -1  # artificial rear blind-spot arc ~0.55m behind (2.0, 2.0, 0.0)
    grid[32:48, 60] = -1     # valid forward frontier ~0.95m ahead
    cands = find_frontier_candidates(gmap, (2.0, 2.0, 0.0), [], min_clearance_m=0.25)
    assert len(cands) == 1, f"Expected only forward frontier, got {cands}"
    assert cands[0].gx > 2.0

    # 11. Max exploration radius around home_xy filters out far frontiers
    big_grid = np.full((80, 100), -1, dtype=np.int8)
    big_grid[20:60, 20:80] = 0
    big_grid[19, 19:81] = 100
    big_grid[60, 19:81] = 100
    big_grid[19:61, 19] = 100
    big_grid[19:61, 80] = 100
    big_grid[52:61, 32:48] = -1  # inner frontier ~0.6m north of (2.0, 2.0)
    big_grid[32:48, 68:81] = -1  # outer frontier ~1.4m east of (2.0, 2.0)
    big_map = GridMap(width=100, height=80, resolution=0.05, origin_x=0.0, origin_y=0.0, origin_yaw=0.0, grid=big_grid)
    cands_unbounded = find_frontier_candidates(
        big_map, (2.0, 2.0, 0.0), [], min_clearance_m=0.25, home_pose=(2.0, 2.0, 0.0), max_radius_m=0.0, forward_half_angle_deg=180.0
    )
    assert len(cands_unbounded) == 2, f"Expected 2 frontiers without radius cap, got {cands_unbounded}"
    cands_bounded = find_frontier_candidates(
        big_map, (2.0, 2.0, 0.0), [], min_clearance_m=0.25, home_pose=(2.0, 2.0, 0.0), max_radius_m=1.0, forward_half_angle_deg=180.0
    )
    assert len(cands_bounded) == 1, f"Expected 1 bounded frontier, got {cands_bounded}"
    assert math.hypot(cands_bounded[0].gx - 2.0, cands_bounded[0].gy - 2.0) <= 1.0

    # 12. Initial heading forward sector only (+x ahead kept; -x rear and +y 90-deg side rejected even after turning)
    sec_map, sec_grid = _make_explored_box()
    sec_grid[32:48, 60] = -1  # ahead of initial +x heading (~0.95m)
    sec_grid[32:48, 19] = -1  # behind initial +x heading (~0.95m)
    sec_grid[60, 32:48] = -1  # +y side (~90 deg > 80 deg from initial +x)
    cands_sector = find_frontier_candidates(
        sec_map, (2.0, 2.0, math.pi / 2), [], min_clearance_m=0.25, home_pose=(2.0, 2.0, 0.0), forward_half_angle_deg=80.0
    )
    assert len(cands_sector) == 1, f"Expected only initial-heading frontier, got {cands_sector}"
    assert cands_sector[0].gx > 2.0
    # With 180-deg total sector (half-angle=90 deg), front-side +x/+y is kept while rear -x and on-line stay filtered
    sec_grid[60, 44:56] = -1  # front-left (~61 deg ahead of +x, x ~ 2.5m)
    cands_halfplane = find_frontier_candidates(
        sec_map, (2.0, 2.0, math.pi / 2), [], min_clearance_m=0.25, home_pose=(2.0, 2.0, 0.0), forward_half_angle_deg=90.0
    )
    assert len(cands_halfplane) == 2 and all(c.gx > 2.05 for c in cands_halfplane), cands_halfplane

    # 13. Breadcrumb recording spacing and reverse return waypoint filtering
    bc_trail: list[tuple[float, float]] = []
    assert record_breadcrumb(bc_trail, (0.0, 0.0), min_step_m=0.45) is True
    assert record_breadcrumb(bc_trail, (0.2, 0.0), min_step_m=0.45) is False
    assert record_breadcrumb(bc_trail, (0.5, 0.0), min_step_m=0.45) is True
    assert record_breadcrumb(bc_trail, (1.1, 0.0), min_step_m=0.45) is True
    assert record_breadcrumb(bc_trail, (1.6, 0.0), min_step_m=0.45) is True
    assert record_breadcrumb(bc_trail, (2.2, 0.0), min_step_m=0.45) is True
    wps = build_return_waypoints(bc_trail, cur_xy=(2.3, 0.0), home_xy=(0.0, 0.0), min_spacing_m=0.50)
    assert wps == [(1.6, 0.0), (1.1, 0.0), (0.5, 0.0)], f"Unexpected return waypoints: {wps}"

    # 14. Reverse pull-out turn direction swings nose toward target_xy
    assert compute_pullout_angular_z((0.0, 0.0, 0.0), (-1.0, 0.5), 0.45) > 0.0
    assert compute_pullout_angular_z((0.0, 0.0, 0.0), (-1.0, -0.5), 0.45) < 0.0

    # 15. Conservative map downsampling preserves thin walls and updates resolution
    ds_grid = np.zeros((100, 100), dtype=np.int8)
    ds_grid[50, :] = 100  # 1-cell horizontal obstacle wall
    ds_map = GridMap(width=100, height=100, resolution=0.05, origin_x=0.0, origin_y=0.0, origin_yaw=0.0, grid=ds_grid)
    ds_out = downsample_grid_map(ds_map, max_cells=2500)
    assert ds_out.width == 50 and ds_out.height == 50
    assert abs(ds_out.resolution - 0.10) < 1e-6
    assert np.all(ds_out.grid[25, :] == 100), "Thin wall must be preserved when downsampling"

    # 16. VisualCoverageGrid.mark_fov marks unobstructed free cone and stops at obstacle wall
    cov_map, cov_grid = _make_explored_box(80, 80, 0.05)
    cov_grid[36:44, 48] = 100  # wall at x=2.40..2.45m ahead of robot at (2.0, 2.0, 0.0)
    cov = VisualCoverageGrid(res=0.10)
    added = cov.mark_fov(cov_map, (2.0, 2.0, 0.0), pan_rad=0.0, max_range_m=1.50)
    assert added > 0
    assert cov.is_seen(2.35, 2.0) is True, "Free cell in front of wall should be marked seen"
    assert cov.is_seen(2.75, 2.0) is False, "Cell behind obstacle must remain unseen"

    # 17. score_pan_angle & plan_smart_pan_angles skip walled/already-seen directions
    pan_map, pan_grid = _make_explored_box(80, 80, 0.05)
    pan_grid[20:34, 20:60] = 100  # block right side (-y, negative pan) near robot
    pan_cov = VisualCoverageGrid(res=0.10)
    # Mark straight-ahead seen already
    pan_cov.mark_fov(pan_map, (2.0, 2.0, 0.0), pan_rad=0.0, max_range_m=1.50)
    score_left = pan_cov.score_pan_angle(
        pan_map, (2.0, 2.0, 0.0), math.radians(80.0), home_pose=(2.0, 2.0, 0.0), max_radius_m=10.0, forward_half_angle_deg=90.0
    )
    score_right = pan_cov.score_pan_angle(
        pan_map, (2.0, 2.0, 0.0), math.radians(-80.0), home_pose=(2.0, 2.0, 0.0), max_radius_m=10.0, forward_half_angle_deg=90.0
    )
    assert score_left > score_right, f"Expected left > right, got {score_left} vs {score_right}"
    smart_angles = plan_smart_pan_angles(
        pan_cov,
        pan_map,
        (2.0, 2.0, 0.0),
        home_pose=(2.0, 2.0, 0.0),
        max_radius_m=10.0,
        forward_half_angle_deg=90.0,
        cam_range_m=1.50,
    )
    assert 0.0 not in smart_angles, f"Already-seen center 0.0 should be skipped, got {smart_angles}"
    assert 80.0 in smart_angles
    assert -80.0 not in smart_angles, f"Walled right angle should be skipped, got {smart_angles}"
    smart_angles_startup = plan_smart_pan_angles(
        pan_cov,
        pan_map,
        (2.0, 2.0, 0.0),
        home_pose=(2.0, 2.0, 0.0),
        max_radius_m=10.0,
        forward_half_angle_deg=90.0,
        cam_range_m=1.50,
        always_include_center=True,
    )
    assert 0.0 in smart_angles_startup
    full_startup = plan_smart_pan_angles(
        pan_cov,
        pan_map,
        (2.0, 2.0, 0.0),
        home_pose=(2.0, 2.0, 0.0),
        max_radius_m=10.0,
        forward_half_angle_deg=90.0,
        cam_range_m=1.50,
        force_full_sweep=True,
    )
    assert full_startup == [0.0, 40.0, 80.0, -40.0, -80.0], full_startup

    # 18. find_visual_viewpoints finds safe line-of-sight pose for unseen pocket behind obstacle
    vp_map, vp_grid = _make_explored_box(80, 80, 0.05)
    vp_grid[36:44, 46] = 100  # obstacle pillar ahead of (2.0, 2.0)
    vp_cov = VisualCoverageGrid(res=0.10)
    # Mark everything outside a pocket behind the pillar as seen
    for r in range(20, 60):
        for c in range(20, 60):
            wx, wy = grid_to_world(vp_map, c, r)
            if not (2.45 <= wx <= 2.95 and 1.75 <= wy <= 2.25):
                vp_cov.seen.add(vp_cov._cell(wx, wy))
    vps = find_visual_viewpoints(
        vp_map,
        vp_cov,
        (2.0, 2.0, 0.0),
        [],
        min_clearance_m=0.20,
        cam_range_m=1.50,
        min_unseen_cells=4,
        home_pose=(2.0, 2.0, 0.0),
        max_radius_m=10.0,
        forward_half_angle_deg=90.0,
    )
    assert len(vps) >= 1, "Expected at least one visual viewpoint for unseen pocket"
    assert vps[0].kind == "viewpoint"
    assert has_line_of_sight(vp_map, (vps[0].gx, vps[0].gy), (vps[0].anchor_x, vps[0].anchor_y))
    # Mark the pocket seen -> viewpoint list becomes empty
    for r in range(20, 60):
        for c in range(20, 60):
            wx, wy = grid_to_world(vp_map, c, r)
            vp_cov.seen.add(vp_cov._cell(wx, wy))
    assert find_visual_viewpoints(
        vp_map, vp_cov, (2.0, 2.0, 0.0), [], home_pose=(2.0, 2.0, 0.0), max_radius_m=10.0, forward_half_angle_deg=90.0
    ) == []

    # 19. has_line_of_sight returns True on clear segment and False when occluded
    los_map, los_grid = _make_explored_box(80, 80, 0.05)
    assert has_line_of_sight(los_map, (1.5, 2.0), (2.5, 2.0)) is True
    los_grid[39:41, 40] = 100
    assert has_line_of_sight(los_map, (1.5, 2.0), (2.5, 2.0)) is False

    # 20. pan_deg_to_pulse / pulse_to_pan_deg sign convention and [100, 900] clamping
    p_left = pan_deg_to_pulse(40.0, 510)
    p_right = pan_deg_to_pulse(-40.0, 510)
    assert p_left > 510 and p_right < 510
    assert abs(pulse_to_pan_deg(p_left, 510) - 40.0) < 0.5
    assert abs(pulse_to_pan_deg(p_right, 510) + 40.0) < 0.5
    assert pan_deg_to_pulse(200.0, 510) == 900
    assert pan_deg_to_pulse(-200.0, 510) == 100

    # 21. is_patrol_red_detection accepts far-floor blocks in init view (0.05), filters raised high clutter (0.15) & thin strips
    assert is_patrol_red_detection(((320, 260), (300, 240, 40, 40)), 480) is True
    assert is_patrol_red_detection(((320, 40), (300, 20, 40, 40)), 480) is True
    assert is_patrol_red_detection(((320, 40), (300, 20, 40, 40)), 480, min_bottom_frac=0.15) is False
    assert is_patrol_red_detection(((320, 300), (310, 200, 6, 120)), 480) is False
    assert is_patrol_red_detection(((506, 82), (501, 72, 8, 20)), 480) is False
    assert is_patrol_red_detection(None, 480) is False

    # 22. is_corridor_unsafe checks both forward (+1) and reverse (-1) corridors
    cor_map, cor_grid = _make_explored_box(80, 80, 0.05)
    assert is_corridor_unsafe(cor_map, (2.0, 2.0, 0.0), direction=1) == (False, "free")
    assert is_corridor_unsafe(cor_map, (2.0, 2.0, 0.0), direction=-1) == (False, "free")
    cor_grid[39:41, 45] = 100  # obstacle ahead at x=2.25..2.30m
    assert is_corridor_unsafe(cor_map, (2.0, 2.0, 0.0), direction=1) == (True, "obstacle")
    assert is_corridor_unsafe(cor_map, (2.0, 2.0, 0.0), direction=-1) == (False, "free")
    cor_grid[39:41, 35] = -1  # unknown behind at x=1.75..1.80m
    assert is_corridor_unsafe(cor_map, (2.0, 2.0, 0.0), direction=-1) == (True, "unknown")

    # 23. choose_multipoint_leg alternates -1 -> +1 -> -1, respects /scan, falls back, stops when boxed in
    mp_map, mp_grid = _make_explored_box(80, 80, 0.05)
    leg1 = choose_multipoint_leg(mp_map, (2.0, 2.0, 0.0), math.pi / 2, prev_direction=0)
    assert leg1 is not None and leg1[0] == -1 and leg1[1] < 0.0 and leg1[2] > 0.0, leg1
    leg2 = choose_multipoint_leg(mp_map, (2.0, 2.0, 0.0), math.pi / 2, prev_direction=leg1[0])
    assert leg2 is not None and leg2[0] == 1 and leg2[1] > 0.0 and leg2[2] > 0.0, leg2
    leg3 = choose_multipoint_leg(mp_map, (2.0, 2.0, 0.0), math.pi / 2, prev_direction=leg2[0])
    assert leg3 is not None and leg3[0] == -1 and leg3[1] < 0.0 and leg3[2] > 0.0, leg3
    leg_right = choose_multipoint_leg(mp_map, (2.0, 2.0, 0.0), -math.pi / 2, prev_direction=0)
    assert leg_right is not None and leg_right[0] == -1 and leg_right[2] < 0.0, leg_right
    # Front scan blocks forward -> falls back to reverse
    leg_scan_blk = choose_multipoint_leg(
        mp_map, (2.0, 2.0, 0.0), math.pi / 2, prev_direction=-1, front_scan_dist=0.18
    )
    assert leg_scan_blk is not None and leg_scan_blk[0] == -1, leg_scan_blk
    # Both front and rear blocked -> returns None
    mp_grid[37:43, 35] = 100
    assert choose_multipoint_leg(
        mp_map, (2.0, 2.0, 0.0), math.pi / 2, prev_direction=0, front_scan_dist=0.18
    ) is None

    # 24. Closed-loop Ackermann K-turn simulation in a 1.1m wide corridor
    sim_grid = np.full((80, 100), -1, dtype=np.int8)
    sim_grid[29:51, 10:90] = 0   # y in [1.45, 2.55] -> 1.1m wide corridor
    sim_grid[28, 9:91] = 100
    sim_grid[51, 9:91] = 100
    sim_grid[28:52, 9] = 100
    sim_grid[28:52, 90] = 100
    sim_map = GridMap(width=100, height=80, resolution=0.05, origin_x=0.0, origin_y=0.0, origin_yaw=0.0, grid=sim_grid)
    sx, sy, syaw = 2.0, 2.0, 0.0
    tx, ty = -1.0, 2.0
    prev_dir = 0
    dt = 0.05
    aligned_sim = False
    legs_used = 0
    for leg_idx in range(1, 7):
        t_yaw = math.atan2(ty - sy, tx - sx)
        if abs(wrap_angle(t_yaw - syaw)) <= math.radians(45.0):
            aligned_sim = True
            break
        leg = choose_multipoint_leg(sim_map, (sx, sy, syaw), t_yaw, prev_direction=prev_dir)
        assert leg is not None, f"Boxed in unexpectedly at leg {leg_idx}: {(sx, sy, syaw)}"
        direction, vx, wz = leg
        prev_dir = direction
        legs_used += 1
        lsx, lsy = sx, sy
        for _ in range(80):
            sx += vx * math.cos(syaw) * dt
            sy += vx * math.sin(syaw) * dt
            syaw = wrap_angle(syaw + wz * dt)
            sc, sr = world_to_grid(sim_map, sx, sy)
            assert sim_grid[sr, sc] == 0, f"Collision at {(sx, sy)}"
            if abs(wrap_angle(math.atan2(ty - sy, tx - sx) - syaw)) <= math.radians(45.0):
                aligned_sim = True
                break
            if math.hypot(sx - lsx, sy - lsy) >= 0.28:
                break
            if is_corridor_unsafe(
                sim_map, (sx, sy, syaw), direction=direction, check_min_m=0.16, check_max_m=0.30, half_width_m=0.15
            )[0]:
                break
        if aligned_sim:
            break
    assert aligned_sim and legs_used <= 6, f"K-turn did not align: aligned={aligned_sim}, legs={legs_used}, yaw={math.degrees(syaw):.1f}"

    # 25. find_frontier_candidates falls back gyaw to travel direction if outward vector hits a close wall
    fw_map, fw_grid = _make_explored_box(80, 80, 0.05)
    fw_grid[32:48, 60] = -1  # opening along +x edge
    fw_grid[36:44, 59] = 100  # close blocking obstacle right in front of pulled-back goal
    # Make a thin unknown pocket right behind a nearby wall so outward vector points into it
    fw2_map, fw2_grid = _make_explored_box(80, 80, 0.05)
    fw2_grid[48:55, 50:55] = -1   # unknown pocket near top-right corner
    fw2_grid[55:57, 45:58] = 100  # wall directly behind it
    cands_fw = find_frontier_candidates(fw2_map, (2.0, 2.0, 0.0), [], min_clearance_m=0.20, min_frontier_cells=4)
    assert len(cands_fw) >= 1
    assert has_line_of_sight(
        fw2_map,
        (cands_fw[0].gx, cands_fw[0].gy),
        (cands_fw[0].gx + 0.35 * math.cos(cands_fw[0].gyaw), cands_fw[0].gy + 0.35 * math.sin(cands_fw[0].gyaw)),
    ) or abs(wrap_angle(cands_fw[0].gyaw - math.atan2(cands_fw[0].gy - 2.0, cands_fw[0].gx - 2.0))) < 1e-6

    # 26. compute_home_crawl_cmd safety and steering checks (default arrive_dist_m=0.08)
    hc_map, hc_grid = _make_explored_box(80, 80, 0.05)
    vx, wz, rsn = compute_home_crawl_cmd(hc_map, (2.0, 2.0, 0.0), (2.40, 2.10))
    assert rsn == "crawl" and vx > 0.0 and wz > 0.0, (vx, wz, rsn)
    assert compute_home_crawl_cmd(hc_map, (2.0, 2.0, 0.0), (2.10, 2.05))[2] == "crawl"
    assert compute_home_crawl_cmd(hc_map, (2.0, 2.0, 0.0), (2.05, 2.03))[2] == "arrived"
    assert compute_home_crawl_cmd(hc_map, (2.0, 2.0, 0.0), (1.60, 2.0))[2] == "need_turn"
    assert compute_home_crawl_cmd(hc_map, (2.0, 2.0, 0.0), (2.40, 2.0), front_scan_dist=0.18)[2] == "scan_blocked"
    hc_grid[39:41, 44] = 100  # obstacle at x=2.20m (0.20m ahead)
    assert compute_home_crawl_cmd(hc_map, (2.0, 2.0, 0.0), (2.40, 2.0))[2] == "map_blocked"

    # 27. 2-level near vs far coverage: marking near cone (0.30-0.85m) skips Pass 1 0 deg but keeps Pass 2 (0.65-1.50m) 0 deg
    lvl_map, _ = _make_explored_box(80, 80, 0.05)
    lvl_cov = VisualCoverageGrid(res=0.10)
    lvl_cov.mark_fov(lvl_map, (2.0, 2.0, 0.0), pan_rad=0.0, min_range_m=0.30, max_range_m=0.85)
    near_angles = plan_smart_pan_angles(
        lvl_cov,
        lvl_map,
        (2.0, 2.0, 0.0),
        home_pose=(2.0, 2.0, 0.0),
        max_radius_m=10.0,
        forward_half_angle_deg=90.0,
        cam_range_m=0.85,
        min_range_m=0.30,
    )
    far_angles = plan_smart_pan_angles(
        lvl_cov,
        lvl_map,
        (2.0, 2.0, 0.0),
        home_pose=(2.0, 2.0, 0.0),
        max_radius_m=10.0,
        forward_half_angle_deg=90.0,
        cam_range_m=1.50,
        min_range_m=0.65,
    )
    assert 0.0 not in near_angles, f"Near 0 deg should be skipped once 0.30-0.85m seen, got {near_angles}"
    assert 0.0 in far_angles, f"Far raised 0 deg must still sweep unseen 0.85-1.50m floor, got {far_angles}"

    # 28. Stationary-only full-map coverage simulation (ZERO driving coverage!)
    cov_sim_map, cov_sim_grid = _make_explored_box(80, 80, 0.05)
    cov_sim_grid[37:43, 42:46] = 100  # internal obstacle pillar inside the 2m x 2m room
    sim_home = (1.20, 2.00, 0.0)
    sim_pose = sim_home
    sim_cov = VisualCoverageGrid(res=0.10)
    sim_bl: list[tuple[float, float]] = []
    for step in range(15):
        sim_cov.mark_footprint(cov_sim_map, (sim_pose[0], sim_pose[1]), radius_m=0.20)
        for deg in (0.0, 40.0, 80.0, -40.0, -80.0):
            sim_cov.mark_fov(cov_sim_map, sim_pose, math.radians(deg), min_range_m=0.20, max_range_m=0.85)
            sim_cov.mark_fov(cov_sim_map, sim_pose, math.radians(deg), min_range_m=0.65, max_range_m=1.50)
        vps_sim = find_visual_viewpoints(
            cov_sim_map,
            sim_cov,
            sim_pose,
            sim_bl,
            min_clearance_m=0.20,
            cam_range_m=1.50,
            home_pose=sim_home,
            max_radius_m=10.0,
            forward_half_angle_deg=90.0,
        )
        if not vps_sim:
            break
        nxt = vps_sim[0]
        sim_pose = (nxt.gx, nxt.gy, nxt.gyaw)
    occ_sim = cov_sim_grid >= 50
    clear_sim = compute_obstacle_clearance_cells(occ_sim, max_cells=12)
    wall_m = max(1, math.ceil(0.10 / cov_sim_map.resolution))
    insp_rows, insp_cols = np.nonzero((cov_sim_grid >= 0) & (cov_sim_grid <= 25) & (clear_sim >= wall_m))
    coarse_all: set[tuple[int, int]] = set()
    for r, c in zip(insp_rows, insp_cols):
        wx, wy = grid_to_world(cov_sim_map, int(c), int(r))
        if is_point_in_mission_sector(wx, wy, sim_home, 10.0, 90.0):
            coarse_all.add(sim_cov._cell(wx, wy))
    covered_ratio = len(coarse_all & sim_cov.seen) / float(len(coarse_all))
    assert covered_ratio >= 0.95, f"Stationary-only coverage {covered_ratio:.1%} < 95%"

    # 29. compute_return_approach_yaw ignores home_pose heading and points directly toward home
    ret_yaw_1 = compute_return_approach_yaw((1.0, 0.0, math.pi), (0.0, 0.0, 0.0))
    ret_yaw_2 = compute_return_approach_yaw((1.0, 0.0, math.pi), (0.0, 0.0, math.pi / 2))
    assert abs(wrap_angle(ret_yaw_1 - math.pi)) < 1e-6
    assert abs(ret_yaw_1 - ret_yaw_2) < 1e-6
    assert abs(compute_return_approach_yaw((0.01, 0.0, 1.23), (0.0, 0.0, 0.0)) - 1.23) < 1e-6

    # 30. estimate_red_target_world: bearing direction, pinhole range, and wall-clipping
    est_map, est_grid = _make_explored_box(80, 80, 0.05)
    tx0, ty0, d0, y0 = estimate_red_target_world(
        est_map, (2.0, 2.0, 0.0), ((323, 240), (303, 220, 40, 40)), pan_deg=0.0
    )
    assert abs(y0) < 0.02 and 0.40 <= d0 <= 0.60 and tx0 > 2.35 and abs(ty0 - 2.0) < 0.05, (tx0, ty0, d0, y0)
    tx_l, ty_l, _, y_l = estimate_red_target_world(
        est_map, (2.0, 2.0, 0.0), ((200, 240), (185, 225, 30, 30)), pan_deg=20.0
    )
    assert y_l > math.radians(20.0) and ty_l > 2.05, (tx_l, ty_l, y_l)
    est_grid[37:43, 52] = 100  # wall at x=2.60m (0.60m ahead of robot)
    tx_w, _, d_w, _ = estimate_red_target_world(
        est_map, (2.0, 2.0, 0.0), ((323, 240), (316, 233, 14, 14)), pan_deg=0.0
    )
    assert d_w <= 0.53 and tx_w <= 2.53, (tx_w, d_w)

    # 31. is_direct_approach_clear covers all 5 return reasons
    dir_map, dir_grid = _make_explored_box(80, 80, 0.05)
    assert is_direct_approach_clear(dir_map, (2.0, 2.0, 0.0), (2.55, 2.0)) == (True, "clear")
    assert is_direct_approach_clear(dir_map, (2.0, 2.0, 0.0), (2.95, 2.0)) == (False, "too_far")
    assert is_direct_approach_clear(dir_map, (2.0, 2.0, 0.0), (2.40, 2.40)) == (False, "off_angle")
    assert is_direct_approach_clear(dir_map, (2.0, 2.0, 0.0), (2.60, 2.0), front_scan_dist=0.30) == (False, "scan_obstacle")
    dir_grid[39:41, 46] = 100  # obstacle at x=2.30m directly in front of target at 2.60m
    assert is_direct_approach_clear(dir_map, (2.0, 2.0, 0.0), (2.60, 2.0)) == (False, "map_obstacle")

    # 32. plan_pregrasp_pose routes around blocking obstacle and handles block 10cm from wall
    pg_map, pg_grid = _make_explored_box(80, 80, 0.05)
    pg_grid[38:42, 44:46] = 100  # obstacle pillar at x=2.20..2.30 blocking straight path from (1.80, 2.0) to (2.65, 2.0)
    pg = plan_pregrasp_pose(pg_map, (1.80, 2.0, 0.0), (2.65, 2.0), [], min_clearance_m=0.20)
    assert pg is not None, "Expected valid pre-grasp pose around blocking pillar"
    assert is_direct_approach_clear(pg_map, (pg[0], pg[1], pg[2]), (2.65, 2.0)) == (True, "clear"), pg
    # Block sitting 10cm from a wall at x=2.50 (col 50), target at (2.40, 2.0)
    pw_map, pw_grid = _make_explored_box(80, 80, 0.05)
    pw_grid[20:60, 50] = 100
    pg_wall = plan_pregrasp_pose(pw_map, (1.70, 2.0, 0.0), (2.40, 2.0), [], min_clearance_m=0.20)
    assert pg_wall is not None and pg_wall[0] < 2.25, f"Expected staging pose in front of wall-side block, got {pg_wall}"
    assert is_direct_approach_clear(pw_map, (pg_wall[0], pg_wall[1], pg_wall[2]), (2.40, 2.0)) == (True, "clear"), pg_wall

    # 33. choose_return_turn_target steers out U-pocket along visible breadcrumb instead of into blocking wall
    up_map, up_grid = _make_explored_box(80, 80, 0.05)
    assert choose_return_turn_target(up_map, (2.70, 2.25, 0.0), (1.20, 2.00), [(1.20, 2.00), (2.00, 2.60)]) == (1.20, 2.00)
    # Build U-pocket: left wall x=2.20..2.30 (col 44..45) y=1.55..2.50 (row 31..49), bottom wall row 31..32
    up_grid[31:50, 44:46] = 100
    up_grid[31:33, 44:64] = 100
    up_trail = [(1.20, 2.00), (1.90, 2.75), (2.55, 2.70), (2.65, 2.40)]
    exit_tgt = choose_return_turn_target(up_map, (2.70, 2.25, -math.pi), (1.20, 2.00), up_trail)
    assert exit_tgt != (1.20, 2.00), f"Should not aim through U-pocket left wall at home, got {exit_tgt}"
    assert exit_tgt[1] > 2.45 and has_line_of_sight(up_map, (2.70, 2.25), exit_tgt), exit_tgt

    # 34. is_turn_space_tight distinguishes open rooms from narrow corridors / close obstacles
    ts_map, ts_grid = _make_explored_box(80, 80, 0.05)
    assert is_turn_space_tight(ts_map, (2.0, 2.0, 0.0)) is False
    assert is_turn_space_tight(ts_map, (2.0, 2.0, 0.0), front_scan_dist=0.45) is True
    ts_grid[39:41, 48] = 100  # obstacle 0.40m ahead
    assert is_turn_space_tight(ts_map, (2.0, 2.0, 0.0)) is True
    nc_grid = np.full((80, 100), -1, dtype=np.int8)
    nc_grid[29:51, 10:90] = 0
    nc_grid[28, 9:91] = 100
    nc_grid[51, 9:91] = 100
    nc_map = GridMap(width=100, height=80, resolution=0.05, origin_x=0.0, origin_y=0.0, origin_yaw=0.0, grid=nc_grid)
    assert is_turn_space_tight(nc_map, (2.0, 2.0, 0.0)) is True

    # 35. TargetMemory 2-view triangulation recovers exact (2.80, 2.30) despite +-35% noisy pinhole widths
    tri_map, _ = _make_explored_box(80, 80, 0.05)
    tm = TargetMemory()
    true_tx, true_ty = 2.80, 2.30
    yaw_a = math.atan2(true_ty - 1.80, true_tx - 1.80)
    yaw_b = math.atan2(true_ty - 1.30, true_tx - 2.30)
    # Deliberately corrupt pinhole box_w by +35% and -35%
    true_d_a = math.hypot(true_tx - 1.80, true_ty - 1.80)
    true_d_b = math.hypot(true_tx - 2.30, true_ty - 1.30)
    bw_a = max(4, round((473.4507 * 0.04 / true_d_a) * 1.35))
    bw_b = max(4, round((473.4507 * 0.04 / true_d_b) * 0.65))
    _, _, m1 = tm.add_observation(tri_map, (1.80, 1.80, yaw_a), ((323.5512, 240.0), (300, 220, bw_a, bw_a)))
    assert m1 == "pinhole", m1
    tx_t, ty_t, m2 = tm.add_observation(tri_map, (2.30, 1.30, yaw_b), ((323.5512, 240.0), (300, 220, bw_b, bw_b)))
    assert m2 == "triangulated", (m2, tm.parallax_deg)
    assert math.hypot(tx_t - true_tx, ty_t - true_ty) < 0.04, (tx_t, ty_t)

    # 36. Collinear rays stay pinhole; moved target > 0.55m off-ray resets memory
    tm2 = TargetMemory()
    tm2.add_observation(tri_map, (1.50, 2.00, 0.0), ((323.5512, 240.0), (300, 220, 20, 20)))
    _, _, mc = tm2.add_observation(tri_map, (1.75, 2.00, 0.0), ((323.5512, 240.0), (300, 220, 25, 25)))
    assert mc == "pinhole", mc
    tm2.add_observation(tri_map, (1.75, 2.00, math.pi / 2), ((323.5512, 240.0), (300, 220, 20, 20)))
    assert len(tm2.rays) == 1 and tm2.method == "pinhole", (len(tm2.rays), tm2.method)

    # 37. record_failure caps at max_failures=3 and marks abandoned
    tm3 = TargetMemory()
    tm3.add_observation(tri_map, (1.80, 1.80, yaw_a), ((323.5512, 240.0), (300, 220, 20, 20)))
    assert tm3.has_target()
    assert tm3.record_failure(10.0, (1.80, 1.80), cooldown_s=3.0, max_failures=3) is False
    assert tm3.record_failure(15.0, (2.10, 1.50), cooldown_s=3.0, max_failures=3) is False
    assert tm3.has_target() and len(tm3.failed_poses) == 2
    assert tm3.record_failure(20.0, (2.40, 1.40), cooldown_s=3.0, max_failures=3) is True
    assert not tm3.has_target() and tm3.abandoned

    # 38. is_pose_near_map_edge matches exact real-robot SLAM map bounds (-0.02, -0.98)
    edge_map = GridMap(
        width=28,
        height=33,
        resolution=0.05,
        origin_x=-0.02,
        origin_y=-0.98,
        origin_yaw=0.0,
        grid=np.zeros((33, 28), dtype=np.int8),
    )
    near_out, d_out = is_pose_near_map_edge(edge_map, (-0.09, 0.0, 0.0), margin_m=0.06)
    assert near_out is True and d_out < 0.0, (near_out, d_out)
    near_spawn, d_spawn = is_pose_near_map_edge(edge_map, (0.00, 0.0, 0.0), margin_m=0.06)
    assert near_spawn is True and abs(d_spawn - 0.02) < 1e-6, (near_spawn, d_spawn)
    near_in, d_in = is_pose_near_map_edge(edge_map, (0.20, 0.0, 0.0), margin_m=0.06)
    assert near_in is False and d_in >= 0.20, (near_in, d_in)

    # 39. choose_multipoint_leg Tier-2 wall-graze escape & blind-reverse refusal
    wg_map, wg_grid = _make_explored_box(80, 80, 0.05)
    wg_grid[37:43, 35] = 100  # obstacle behind robot at x=1.75..1.80
    wg_grid[37, 35:60] = 100  # side wall grazing right side at y=1.85..1.90
    leg_wg = choose_multipoint_leg(
        wg_map, (2.0, 2.0, 0.0), math.pi / 2, prev_direction=0, front_scan_dist=0.80
    )
    assert leg_wg is not None and leg_wg[0] == 1, leg_wg
    unk_rear_map, unk_rear_grid = _make_explored_box(80, 80, 0.05)
    unk_rear_grid[:, :38] = -1  # unknown (-1) rear blind spot
    assert choose_multipoint_leg(
        unk_rear_map, (2.0, 2.0, 0.0), math.pi / 2, prev_direction=0, front_scan_dist=0.18
    ) is None

    # 40. snap_point_inside_map shifts border points inward and avoids occupied cells
    sx, sy = snap_point_inside_map(edge_map, (-0.02, 0.00), margin_m=0.14)
    assert sx >= 0.119 and abs(sy) < 1e-6, (sx, sy)
    assert not is_pose_near_map_edge(edge_map, (sx, sy, 0.0), margin_m=0.12)[0], (sx, sy)
    assert snap_point_inside_map(edge_map, (0.60, -0.20), margin_m=0.14) == (0.60, -0.20)
    occ_grid = np.zeros((33, 28), dtype=np.int8)
    occ_map = GridMap(
        width=28, height=33, resolution=0.05, origin_x=-0.02, origin_y=-0.98, origin_yaw=0.0, grid=occ_grid
    )
    sc, sr = world_to_grid(occ_map, sx, sy)
    occ_grid[sr, sc] = 100
    fx, fy = snap_point_inside_map(occ_map, (-0.02, 0.00), margin_m=0.14)
    fc, fr = world_to_grid(occ_map, fx, fy)
    assert 0 <= fr < occ_map.height and 0 <= fc < occ_map.width and int(occ_grid[fr, fc]) == 0, (fx, fy)
    assert not is_pose_near_map_edge(occ_map, (fx, fy, 0.0), margin_m=0.12)[0], (fx, fy)

    # 41. should_trigger_patrol_stop: 1 large frame or 2 consecutive frames, still filters tiny glare
    assert should_trigger_patrol_stop(((320, 240), (308, 228, 24, 24)), 480, streak=1) is True
    assert should_trigger_patrol_stop(((320, 240), (313, 233, 14, 14)), 480, streak=1) is False
    assert should_trigger_patrol_stop(((320, 240), (313, 233, 14, 14)), 480, streak=2) is True
    assert should_trigger_patrol_stop(((506, 82), (502, 72, 8, 20)), 480, streak=3) is False

    # 42. plan_brake_confirm_pan_order prioritizes exit side (+deg=left, -deg=right)
    assert plan_brake_confirm_pan_order(((150, 240), (135, 225, 30, 30)), image_width=640) == (
        0.0, 35.0, 65.0, 90.0, -35.0, -65.0
    )
    assert plan_brake_confirm_pan_order(((500, 240), (485, 225, 30, 30)), image_width=640) == (
        0.0, -35.0, -65.0, -90.0, 35.0, 65.0
    )
    assert plan_brake_confirm_pan_order(((320, 240), (305, 225, 30, 30)), image_width=640) == (
        0.0, 35.0, -35.0, 65.0, -65.0, 90.0, -90.0
    )

    # 43. plan_pregrasp_pose stays inside forward mission sector and map edge margin
    sec_grid = np.zeros((33, 28), dtype=np.int8)
    sec_map = GridMap(
        width=28, height=33, resolution=0.05, origin_x=-0.02, origin_y=-0.98, origin_yaw=0.0, grid=sec_grid
    )
    pg_sec = plan_pregrasp_pose(
        sec_map,
        (0.15, 0.0, 0.0),
        (0.38, 0.02),
        [],
        min_clearance_m=0.20,
        home_pose=(0.0, 0.0, 0.0),
        max_radius_m=10.0,
        forward_half_angle_deg=90.0,
        edge_margin_m=0.14,
    )
    if pg_sec is not None:
        assert pg_sec[0] >= 0.12 - 1e-6, pg_sec

    # 44. should_trigger_patrol_stop rejects top-of-frame red noise & blind reverse is blocked by default
    assert should_trigger_patrol_stop(((496, 24), (486, 19, 20, 11)), 480, streak=3) is False
    assert parse_args([]).block_blind_reverse is True
    assert parse_args(["--allow-blind-reverse"]).block_blind_reverse is False

    # 45. build_return_waypoints truncates at current progress (no backtracking) while preserving U-pocket exits
    bt_trail = [(0.0, 0.0), (0.50, 0.0), (1.22, -0.05)]
    assert build_return_waypoints(bt_trail, cur_xy=(0.75, -0.10), home_xy=(0.0, 0.0)) == []
    bt_trail2 = [(0.0, 0.0), (0.55, 0.0), (1.15, 0.0), (1.80, 0.0)]
    assert build_return_waypoints(bt_trail2, cur_xy=(1.25, -0.05), home_xy=(0.0, 0.0)) == [(0.55, 0.0)]
    up_bt = [(1.20, 2.00), (1.90, 2.75), (2.55, 2.70), (2.65, 2.40)]
    assert build_return_waypoints(up_bt, cur_xy=(2.70, 2.25), home_xy=(1.20, 2.00)) == [
        (2.55, 2.70), (1.90, 2.75)
    ]

    # 46. is_direct_home_corridor_clear & snap_point_inside_map(min_clearance_m=0.22)
    dh_map, dh_grid = _make_explored_box(80, 80, 0.05)
    assert is_direct_home_corridor_clear(dh_map, (2.00, 2.00, math.pi), (1.00, 2.00)) is True
    assert is_direct_home_corridor_clear(dh_map, (2.00, 2.00, 0.0), (1.00, 2.00)) is False
    dh_grid[39:41, 30] = 100  # block direct line at x=1.50m
    assert is_direct_home_corridor_clear(dh_map, (2.00, 2.00, math.pi), (1.00, 2.00)) is False
    cl_map, cl_grid = _make_explored_box(80, 80, 0.05)
    cl_grid[20, :] = 100  # wall at y=1.00..1.05m
    cl_x, cl_y = snap_point_inside_map(cl_map, (1.50, 1.10), margin_m=0.14, min_clearance_m=0.22)
    assert cl_y - 1.05 >= 0.20, (cl_x, cl_y)
    cc_c, cc_r = world_to_grid(cl_map, cl_x, cl_y)
    assert int(cl_grid[cc_r, cc_c]) == 0, (cl_x, cl_y)

    # 47. MissionBrain executes cleanly against a minimal MockRobotIO (unified RobotIO contract)
    class _MockRobotIO(RobotIO):
        def __init__(self, gmap: GridMap) -> None:
            self.t = 0.0
            self.gmap = gmap
            self.logs: list[str] = []

        def now(self) -> float:
            return self.t

        def sleep_step(self, dt_s: float) -> None:
            self.t += max(0.01, dt_s)

        def get_pose(self) -> tuple[float, float, float] | None:
            return (2.0, 2.0, 0.0)

        def get_map(self) -> GridMap | None:
            return self.gmap

        def send_nav_goal(self, gx: float, gy: float, gyaw: float) -> object | None:
            _ = (gx, gy, gyaw)
            return object()

        def poll_nav_goal(self, handle: object) -> tuple[bool, str]:
            _ = handle
            return (True, "succeeded")

        def log(self, msg: str) -> None:
            self.logs.append(msg)

    mock_map, _ = _make_explored_box(80, 80, 0.05)
    mock_io = _MockRobotIO(mock_map)
    mock_brain = MissionBrain(mock_io, parse_args(["--explore-only", "--auto-start"]))
    mock_res = mock_brain.run_round(1, (2.0, 2.0, 0.0))
    assert mock_res["return_outcome"] == "succeeded", mock_res
    assert mock_res["home_err_m"] < 0.05, mock_res
    assert mock_brain.phase == "DONE", mock_brain.phase

    print(f"ALL 47 SELF-TESTS PASSED (stationary-only coverage={covered_ratio:.1%})")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="LanderPi_Acker autonomous frontier explorer.")
    parser.add_argument("--max-goals", type=int, default=20, help="Max frontier/viewpoint goals before returning home.")
    parser.add_argument("--max-radius", type=float, default=10.0, help="Max exploration radius (m) from home pose, 0 = unlimited.")
    parser.add_argument("--forward-half-angle", type=float, default=90.0, help="Forward exploration half-angle (deg) around initial heading (90 = 180 deg total, 180 = all directions).")
    parser.add_argument("--clearance", type=float, default=0.20, help="Min obstacle clearance (m) for frontiers and viewpoints.")
    parser.add_argument("--min-frontier", type=int, default=5, help="Min connected frontier cells.")
    parser.add_argument("--min-goal-dist", type=float, default=0.35, help="Min distance (m) from robot to goal.")
    parser.add_argument("--goal-timeout", type=float, default=45.0, help="Per-goal Nav2 timeout (s).")
    parser.add_argument("--pause", type=float, default=0.8, help="Settle pause (s) after each goal.")
    parser.add_argument("--max-time", type=float, default=0.0, help="Max exploration time (s), 0 = unlimited.")
    parser.add_argument("--max-reverse-dist", type=float, default=0.40, help="Max continuous reverse distance (m), 0 = unlimited.")
    parser.add_argument("--max-turn-legs", type=int, default=-1, help="Max alternating reverse/forward legs for tight-space multi-point turn (-1 = unlimited, 0 = disabled).")
    parser.add_argument("--block-blind-reverse", dest="block_blind_reverse", action="store_true", help="Block reversing into unscanned (-1) rear cells (enabled by default).")
    parser.add_argument("--allow-blind-reverse", dest="block_blind_reverse", action="store_false", help="Allow reversing into unscanned (-1) rear cells.")
    parser.set_defaults(block_blind_reverse=True)
    parser.add_argument("--no-return", action="store_true", help="Skip returning to recorded home pose.")
    parser.add_argument("--explore-only", action="store_true", help="Run Stage A exploration + return-home without camera/arm/pick.")
    parser.add_argument("--cam-range", type=float, default=1.5, help="Effective camera visual sweep range (m).")
    parser.add_argument("--sweep-speed", type=float, default=0.5, help="Arm pan/tilt sweep speed scale relative to 120 deg/s (0.2-1.0, default 0.5).")
    parser.add_argument("--preempt-settle", type=float, default=0.6, help="Settle wait (s) after cancelling Nav2 before visual pick.")
    parser.add_argument("--d-emergency", type=float, default=0.22, help="Front LiDAR emergency stop distance (m) during far visual approach/track (0 = disabled).")
    parser.add_argument("--pick-timeout", type=float, default=75.0, help="Max seconds per visual pick attempt.")
    parser.add_argument("--no-pick-reverse", action="store_true", help="Disable short reverse alignment during visual pick.")
    parser.add_argument("--show-camera", dest="show_camera", action="store_true", help="Show live OpenCV camera preview window (enabled by default).")
    parser.add_argument("--no-camera-window", dest="show_camera", action="store_false", help="Disable live OpenCV camera preview window.")
    parser.set_defaults(show_camera=True)
    parser.add_argument("--auto-start", action="store_true", help="Start immediately without waiting for 'g' and exit after one round.")
    parser.add_argument("--self-test", action="store_true", help="Run offline unit tests and exit.")
    return parser.parse_args(argv)


def main() -> int:
    """Entry point."""
    args = parse_args()
    if args.self_test:
        run_self_tests()
        return 0
    return run_ros_mission(args)


if __name__ == "__main__":
    raise SystemExit(main())
