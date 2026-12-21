"""High-fidelity 2D/2.5D local simulator & visualizer for LanderPi_Acker.

Executes the EXACT SAME MissionBrain state machine from mars_mission.py through
a realistic SimRobotIO backend featuring:
  - True LanderPi_Acker Ackermann geometry (wheelbase=0.14m, radius=0.11m,
    min turning radius=0.22m) with accel/brake inertia and braking coast.
  - 2.5D obstacle heights: LiDAR plane at 0.093m (210 deg FOV, 150 deg rear
    blind spot), camera height 0.26m/0.30m (sees over 0.18m bottles).
  - Dynamic growing SLAM bounding box (reproduces origin_x=-0.02 spawn border).
  - Costmap-inflated SimNav2 (robot_radius 0.11m + inflation 0.16m) that returns
    real failed:6 on border/inflated starts or goals, plus TEB-style reversing.
  - 10 Hz camera with 1-frame latency, motion-blur drops, and glare injection.
  - Strictly sensor-isolated visual pick model using pixel detections only.

Usage (Windows PowerShell):
    python src/mars_sim_viz.py
    python src/mars_sim_viz.py --scenario bottle_edge_return
    python src/mars_sim_viz.py --test
"""

from __future__ import annotations

import argparse
import ast
from collections import deque
from dataclasses import dataclass, field
import heapq
import inspect
import math
from pathlib import Path
import sys
import textwrap
import threading
import time
import numpy as np

SCRIPT_DIR = str(Path(__file__).resolve().parent)
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import mars_mission as mm  # noqa: E402

# ---------------------------------------------------------------------------
# Hardware & Sensor Constants (derived from LanderPi_Acker URDF & Nav2 YAML)
# ---------------------------------------------------------------------------

WORLD_W = 100  # cells
WORLD_H = 80   # cells
RES = 0.05     # m / cell (5.0 m x 4.0 m arena)

WHEELBASE_M = 0.14
ROBOT_RADIUS_M = 0.11
INFLATION_RADIUS_M = 0.16
MIN_TURNING_RADIUS_M = 0.22
MAX_STEER_RAD = math.atan(WHEELBASE_M / MIN_TURNING_RADIUS_M)  # ~32.5 deg
MAX_LIN_SPEED = 0.26
TAU_ACCEL = 0.12
TAU_BRAKE = 0.22

LIDAR_HEIGHT_M = 0.093
LIDAR_RANGE_M = 3.50
LIDAR_HALF_FOV_RAD = math.radians(105.0)  # MS200 210 deg front FOV (~150 deg rear blind spot)
LIDAR_SCAN_CONE_RAD = math.radians(35.0)

CAM_HEIGHT_NEAR_M = 0.26
CAM_HEIGHT_FAR_M = 0.30
BLOCK_HEIGHT_M = 0.04
BLOCK_WIDTH_M = 0.04
CAM_HALF_FOV_DEG = 26.0
NEAR_CAM_RANGE_M = 0.85
FAR_CAM_RANGE_M = 1.50
CAM_FX = 473.4507
CAM_CX = 323.5512
CAM_IMG_W = 640
CAM_IMG_H = 480
CAM_FRAME_PERIOD_S = 0.10  # 10 Hz
CAM_LATENCY_S = 0.05

COLLISION_HEIGHT_M = 0.02
MAX_HEADLESS_SIM_S = 240.0


@dataclass
class ScenarioSpec:
    key: str
    title: str
    description: str
    home_pose: tuple[float, float, float]
    red_target: tuple[float, float] | None
    room_bounds: tuple[int, int, int, int]  # (r0, r1, c0, c1) interior free rect
    # (r0, r1, c0, c1, height_m)
    obstacles: list[tuple[int, int, int, int, float]] = field(default_factory=list)
    tight_rear_spawn_border: bool = False
    # (wx, wy, (x0, y0, w, h)) glare noise injected when looking toward (wx, wy)
    glare_boxes: list[tuple[float, float, tuple[int, int, int, int]]] = field(default_factory=list)


PRESET_SCENARIOS: dict[str, ScenarioSpec] = {
    "bottle_edge_return": ScenarioSpec(
        key="bottle_edge_return",
        title="1. 瓶后藏块+压边起点",
        description="复现真实压边起点(origin_x≈-0.02)+0.18m瓶子(相机可越过,雷达阻挡)+右侧墙返航",
        home_pose=(0.85, 2.00, 0.0),
        red_target=(2.20, 1.98),
        room_bounds=(18, 62, 12, 76),
        obstacles=[
            (37, 41, 31, 35, 0.18),  # 0.18m bottle ahead-right/center
            (25, 28, 42, 62, 0.50),  # right-side wall near return zone
        ],
        tight_rear_spawn_border=True,
    ),
    "moving_passby": ScenarioSpec(
        key="moving_passby",
        title="2. 行进侧边滑过目标",
        description="红块偏在通道侧方，模拟行进中触发快停并因刹车滑行偏出视野，考验摆臂复核",
        home_pose=(0.85, 2.00, 0.0),
        red_target=(2.35, 2.42),
        room_bounds=(18, 62, 10, 78),
        obstacles=[(30, 34, 48, 52, 0.50)],
    ),
    "wall_glare_noise": ScenarioSpec(
        key="wall_glare_noise",
        title="3. 顶部杂物/反光干扰",
        description="注入实车出现的顶部噪点(486,19,20,11)与边缘反光(506,82,8,20)，验证抗误检与真目标抓取",
        home_pose=(0.85, 2.00, 0.0),
        red_target=(2.70, 1.95),
        room_bounds=(16, 64, 10, 78),
        obstacles=[(34, 42, 34, 38, 0.50)],
        glare_boxes=[
            (2.20, 2.35, (486, 19, 20, 11)),
            (2.20, 1.65, (506, 82, 8, 20)),
        ],
    ),
    "obstacle_block": ScenarioSpec(
        key="obstacle_block",
        title="4. 高障后藏红块",
        description="0.50m中央高障碍遮挡视线，验证前沿探索 -> 估点 -> Nav2绕障预抓取 -> 拾取返航",
        home_pose=(0.85, 2.00, 0.0),
        red_target=(2.50, 2.05),
        room_bounds=(13, 67, 7, 79),
        obstacles=[(34, 47, 36, 41, 0.50)],
    ),
    "wall_block": ScenarioSpec(
        key="wall_block",
        title="5. 贴墙红块",
        description="红块紧贴右墙约10cm，验证射线裁墙估点与贴墙安全预抓取",
        home_pose=(0.85, 2.00, 0.0),
        red_target=(3.78, 2.00),
        room_bounds=(13, 67, 7, 78),
        obstacles=[(25, 35, 37, 42, 0.50)],
    ),
    "narrow_corridor": ScenarioSpec(
        key="narrow_corridor",
        title="6. 窄廊多点揉库",
        description="1.10m窄廊拾取红块后掉头返航，验证阿克曼不限次受限揉库调头",
        home_pose=(0.85, 2.00, 0.0),
        red_target=(2.75, 2.00),
        room_bounds=(29, 51, 7, 69),
        obstacles=[],
    ),
    "empty_coverage": ScenarioSpec(
        key="empty_coverage",
        title="7. 无目标全覆盖",
        description="双障碍无目标场地，验证两档静止扫视全图覆盖后空手返航",
        home_pose=(0.85, 2.00, 0.0),
        red_target=None,
        room_bounds=(17, 63, 7, 73),
        obstacles=[(24, 31, 32, 36, 0.50), (46, 53, 44, 48, 0.50)],
    ),
    "u_pocket": ScenarioSpec(
        key="u_pocket",
        title="8. U形口袋脱困",
        description="复现U形挡墙口袋：经上方开口进入抓取后，沿来路调头脱困返航",
        home_pose=(0.85, 2.00, 0.0),
        red_target=(2.75, 2.25),
        room_bounds=(13, 67, 7, 79),
        obstacles=[
            (31, 50, 44, 46, 0.50),  # left wall
            (31, 33, 44, 67, 0.50),  # bottom wall
            (31, 59, 65, 67, 0.50),  # right wall
            (57, 59, 57, 67, 0.50),  # top-right wall (top-left opening)
        ],
    ),
    "custom_arena": ScenarioSpec(
        key="custom_arena",
        title="9. 自定义空场（手动放红块）",
        description="无预设障碍与红块，自由画墙并在任意空地放置/随机生成红块",
        home_pose=(0.85, 2.00, 0.0),
        red_target=None,
        room_bounds=(13, 67, 7, 79),
        obstacles=[],
    ),
}


# ---------------------------------------------------------------------------
# 2.5D SimWorld with Dynamic Growing SLAM Map & Height-Aware Sensors
# ---------------------------------------------------------------------------

class SimWorld:
    """2.5D arena with height grid, dynamic growing SLAM bounding box, and sensor noise."""

    def __init__(
        self,
        spec: ScenarioSpec,
        seed: int = 42,
        preserve_heights: np.ndarray | None = None,
        preserve_target: tuple[float, float] | None = None,
        has_preserved_target: bool = False,
    ) -> None:
        self.spec = spec
        self.width = WORLD_W
        self.height = WORLD_H
        self.resolution = RES
        self.rng = np.random.default_rng(seed)
        self.height_grid = np.zeros((WORLD_H, WORLD_W), dtype=np.float32)
        self.true_grid = np.zeros((WORLD_H, WORLD_W), dtype=np.int8)
        self.slam_grid = np.full((WORLD_H, WORLD_W), -1, dtype=np.int8)
        self.red_target: tuple[float, float] | None = spec.red_target
        self.glare_boxes = list(spec.glare_boxes)
        self.front_scan_dist = math.inf
        self.front_left_dist = math.inf
        self.front_right_dist = math.inf
        self.last_lidar_rays: list[tuple[float, float, float, float]] = []
        self._frame_seq = 0

        if preserve_heights is not None:
            self.height_grid[:] = preserve_heights
            self._sync_true_grid()
            if has_preserved_target:
                self.red_target = preserve_target
        else:
            self._build_from_spec(spec)

        # Dynamic SLAM bounding box reproducing slam_toolbox map expansion
        sc = max(0, min(WORLD_W - 1, int(math.floor(spec.home_pose[0] / RES))))
        sr = max(0, min(WORLD_H - 1, int(math.floor(spec.home_pose[1] / RES))))
        if spec.tight_rear_spawn_border:
            # Start map left edge right at spawn cell (origin_x ~ home_x - 0.02m)
            self.obs_c0 = sc
            self.obs_c1 = min(WORLD_W, sc + 4)
        else:
            self.obs_c0 = max(0, sc - 2)
            self.obs_c1 = min(WORLD_W, sc + 4)
        self.obs_r0 = max(0, sr - 3)
        self.obs_r1 = min(WORLD_H, sr + 4)

    def _sync_true_grid(self) -> None:
        self.true_grid = np.where(self.height_grid >= LIDAR_HEIGHT_M, 100, 0).astype(np.int8)

    def _build_from_spec(self, spec: ScenarioSpec) -> None:
        self.height_grid.fill(0.50)
        r0, r1, c0, c1 = spec.room_bounds
        self.height_grid[r0:r1, c0:c1] = 0.0
        for or0, or1, oc0, oc1, h_m in spec.obstacles:
            self.height_grid[or0:or1, oc0:oc1] = float(h_m)
        self._sync_true_grid()

    def _expand_slam_bounds(self, row: int, col: int) -> None:
        if self.spec.tight_rear_spawn_border:
            # Keep rear edge tight to home_x until robot genuinely drives behind home
            min_allowed_c = max(0, int(math.floor(self.spec.home_pose[0] / RES)))
            if col >= min_allowed_c:
                self.obs_c0 = min(self.obs_c0, col)
        else:
            self.obs_c0 = min(self.obs_c0, col)
        self.obs_c1 = max(self.obs_c1, col + 1)
        self.obs_r0 = min(self.obs_r0, row)
        self.obs_r1 = max(self.obs_r1, row + 1)

    @property
    def true_map(self) -> mm.GridMap:
        return mm.GridMap(
            width=self.width,
            height=self.height,
            resolution=self.resolution,
            origin_x=0.0,
            origin_y=0.0,
            origin_yaw=0.0,
            grid=self.true_grid,
        )

    @property
    def slam_map(self) -> mm.GridMap:
        c0 = max(0, min(self.width - 1, self.obs_c0))
        c1 = max(c0 + 1, min(self.width, self.obs_c1))
        r0 = max(0, min(self.height - 1, self.obs_r0))
        r1 = max(r0 + 1, min(self.height, self.obs_r1))
        return mm.GridMap(
            width=c1 - c0,
            height=r1 - r0,
            resolution=self.resolution,
            origin_x=c0 * self.resolution,
            origin_y=r0 * self.resolution,
            origin_yaw=0.0,
            grid=self.slam_grid[r0:r1, c0:c1].copy(),
        )

    def paint_obstacle(self, wx: float, wy: float, occupied: bool, height_m: float = 0.50, brush_cells: int = 1) -> None:
        col, row = mm.world_to_grid(self.true_map, wx, wy)
        val = float(height_m) if occupied else 0.0
        for dr in range(-brush_cells + 1, brush_cells):
            for dc in range(-brush_cells + 1, brush_cells):
                rr, cc = row + dr, col + dc
                if 1 <= rr < self.height - 1 and 1 <= cc < self.width - 1:
                    self.height_grid[rr, cc] = val
        self._sync_true_grid()

    def set_red_target(self, wx: float, wy: float) -> bool:
        col, row = mm.world_to_grid(self.true_map, wx, wy)
        if not (0 <= row < self.height and 0 <= col < self.width):
            return False
        if float(self.height_grid[row, col]) > COLLISION_HEIGHT_M:
            return False
        self.red_target = (float(wx), float(wy))
        return True

    def place_random_red_target(
        self,
        robot_pose: tuple[float, float, float] | None = None,
        min_robot_dist_m: float = 0.70,
        min_wall_dist_m: float = 0.16,
    ) -> tuple[float, float] | None:
        occ = self.height_grid > COLLISION_HEIGHT_M
        clear = mm.compute_obstacle_clearance_cells(occ, max_cells=max(4, math.ceil(min_wall_dist_m / self.resolution)))
        min_c = max(1, math.ceil(min_wall_dist_m / self.resolution))
        r0, r1, c0, c1 = self.spec.room_bounds
        candidates: list[tuple[float, float]] = []
        for row in range(r0, r1):
            for col in range(c0, c1):
                if occ[row, col] or int(clear[row, col]) < min_c:
                    continue
                wx, wy = mm.grid_to_world(self.true_map, col, row)
                if robot_pose is not None:
                    rx, ry, ryaw = robot_pose
                    if math.hypot(wx - rx, wy - ry) < min_robot_dist_m:
                        continue
                    if math.cos(ryaw) * (wx - rx) + math.sin(ryaw) * (wy - ry) < 0.0:
                        continue
                candidates.append((wx, wy))
        if not candidates:
            return None
        chosen = candidates[int(self.rng.integers(0, len(candidates)))]
        self.red_target = chosen
        return chosen

    def try_physical_grasp(self, robot_pose: tuple[float, float, float]) -> bool:
        """Gripper physical contact check: succeeds only if red block sits in gripper envelope."""
        if self.red_target is None:
            return False
        rx, ry, ryaw = robot_pose
        gx = rx + 0.19 * math.cos(ryaw)
        gy = ry + 0.19 * math.sin(ryaw)
        tx, ty = self.red_target
        d_grip = math.hypot(tx - gx, ty - gy)
        d_body = math.hypot(tx - rx, ty - ry)
        bearing = abs(mm.wrap_angle(math.atan2(ty - ry, tx - rx) - ryaw))
        if d_grip <= 0.14 or (d_body <= 0.34 and bearing <= math.radians(24.0)):
            self.red_target = None
            return True
        return False

    def drop_block_at(self, robot_pose: tuple[float, float, float]) -> tuple[float, float]:
        rx, ry, ryaw = robot_pose
        for d in (0.18, 0.14, 0.10, 0.06, 0.0):
            wx = rx + d * math.cos(ryaw)
            wy = ry + d * math.sin(ryaw)
            col, row = mm.world_to_grid(self.true_map, wx, wy)
            if 0 <= row < self.height and 0 <= col < self.width and float(self.height_grid[row, col]) <= COLLISION_HEIGHT_M:
                self.red_target = (wx, wy)
                return self.red_target
        self.red_target = (rx, ry)
        return self.red_target

    def is_colliding(self, x: float, y: float, radius_m: float = ROBOT_RADIUS_M) -> bool:
        """Check chassis overlap against ALL obstacles above COLLISION_HEIGHT_M (including low obstacles)."""
        rc, rr = mm.world_to_grid(self.true_map, x, y)
        r_cells = max(1, math.ceil(radius_m / self.resolution))
        for row in range(rr - r_cells, rr + r_cells + 1):
            for col in range(rc - r_cells, rc + r_cells + 1):
                if not (0 <= row < self.height and 0 <= col < self.width):
                    return True
                if float(self.height_grid[row, col]) > COLLISION_HEIGHT_M:
                    cx, cy = mm.grid_to_world(self.true_map, col, row)
                    if math.hypot(cx - x, cy - y) <= radius_m + 0.012:
                        return True
        return False

    def update_lidar_scan(self, robot_pose: tuple[float, float, float]) -> float:
        """2.5D MS200 LiDAR raycast at LIDAR_HEIGHT_M=0.093m updating dynamic slam_map."""
        rx, ry, ryaw = robot_pose
        n_rays = 281
        step = 0.025
        best_front = math.inf
        best_left = math.inf
        best_right = math.inf
        rays: list[tuple[float, float, float, float]] = []

        # Mark cells directly under footprint free (only if no LiDAR obstacle)
        rc, rr = mm.world_to_grid(self.true_map, rx, ry)
        for dr in range(-1, 2):
            for dc in range(-1, 2):
                nr, nc = rr + dr, rc + dc
                if 0 <= nr < self.height and 0 <= nc < self.width and self.true_grid[nr, nc] == 0:
                    if not self.spec.tight_rear_spawn_border or nc >= self.obs_c0:
                        self.slam_grid[nr, nc] = 0
                        self._expand_slam_bounds(nr, nc)

        for i in range(n_rays):
            rel = -LIDAR_HALF_FOV_RAD + (2.0 * LIDAR_HALF_FOV_RAD) * (i / (n_rays - 1))
            ray_yaw = ryaw + rel
            cos_y = math.cos(ray_yaw)
            sin_y = math.sin(ray_yaw)
            hit_d = LIDAR_RANGE_M
            hit_wall = False
            d = step
            while d <= LIDAR_RANGE_M:
                wx = rx + d * cos_y
                wy = ry + d * sin_y
                col, row = mm.world_to_grid(self.true_map, wx, wy)
                if not (0 <= row < self.height and 0 <= col < self.width):
                    hit_d = d
                    break
                val = int(self.true_grid[row, col])  # 100 iff height >= LIDAR_HEIGHT_M (0.093m)
                if val >= 50:
                    self.slam_grid[row, col] = 100
                    self._expand_slam_bounds(row, col)
                    hit_d = d
                    hit_wall = True
                    break
                if val == 0:
                    self.slam_grid[row, col] = 0
                    self._expand_slam_bounds(row, col)
                d += step
            if hit_wall:
                noisy_d = max(0.05, hit_d + float(self.rng.uniform(-0.005, 0.005)))
                if abs(rel) <= LIDAR_SCAN_CONE_RAD and noisy_d < best_front:
                    best_front = noisy_d
                if math.radians(5.0) <= rel <= math.radians(45.0) and noisy_d < best_left:
                    best_left = noisy_d
                if math.radians(-45.0) <= rel <= math.radians(-5.0) and noisy_d < best_right:
                    best_right = noisy_d
            if i % 7 == 0:
                rays.append((rx, ry, rx + hit_d * cos_y, ry + hit_d * sin_y))

        self.front_scan_dist = best_front
        self.front_left_dist = best_left
        self.front_right_dist = best_right
        self.last_lidar_rays = rays
        return best_front

    def _has_3d_line_of_sight(
        self,
        rx: float,
        ry: float,
        cam_z: float,
        tx: float,
        ty: float,
        tgt_z: float,
    ) -> bool:
        dist = math.hypot(tx - rx, ty - ry)
        if dist <= 0.09:
            return True
        step = 0.025
        end_d = max(step, dist - 0.06)
        d = step
        while d <= end_d:
            t = d / dist
            wx = rx + (tx - rx) * t
            wy = ry + (ty - ry) * t
            ray_z = cam_z + (tgt_z - cam_z) * t
            col, row = mm.world_to_grid(self.true_map, wx, wy)
            if not (0 <= row < self.height and 0 <= col < self.width):
                return False
            if float(self.height_grid[row, col]) >= ray_z:
                return False
            d += step
        return True

    def sim_detect_red_block(
        self,
        robot_pose: tuple[float, float, float],
        pan_deg: float,
        pitch_mode: str = "near",
        cur_vx: float = 0.0,
        cur_wz: float = 0.0,
    ) -> tuple[tuple[int, int], tuple[int, int, int, int]] | None:
        """2.5D camera synthesis with height occlusion, blur drop, and glare noise."""
        self._frame_seq += 1
        rx, ry, ryaw = robot_pose
        cam_yaw = mm.wrap_angle(ryaw + math.radians(pan_deg))
        cam_z = CAM_HEIGHT_NEAR_M if pitch_mode == "near" else CAM_HEIGHT_FAR_M

        if self.red_target is not None:
            tx, ty = self.red_target
            dx = tx - rx
            dy = ty - ry
            dist = math.hypot(dx, dy)
            min_r, max_r = (0.14, NEAR_CAM_RANGE_M) if pitch_mode == "near" else (0.55, FAR_CAM_RANGE_M)
            if min_r <= dist <= max_r:
                rel_angle = mm.wrap_angle(math.atan2(dy, dx) - cam_yaw)
                if abs(rel_angle) <= math.radians(CAM_HALF_FOV_DEG):
                    if self._has_3d_line_of_sight(rx, ry, cam_z, tx, ty, BLOCK_HEIGHT_M):
                        px_noise = float(self.rng.uniform(-2.0, 2.0))
                        scale_noise = float(self.rng.uniform(0.95, 1.05))
                        px = int(round(CAM_CX - CAM_FX * math.tan(rel_angle) + px_noise))
                        box_w = max(8, min(180, int(round(((CAM_FX * BLOCK_WIDTH_M) / max(0.20, dist)) * scale_noise))))
                        box_h = max(8, int(round(box_w * 0.92)))
                        # Realistic motion blur miss on fast travel with small distant target
                        if (abs(cur_vx) > 0.16 or abs(cur_wz) > 0.65) and box_w < 18 and (self._frame_seq % 3 == 0):
                            return None
                        if px + box_w // 2 >= 0 and px - box_w // 2 < CAM_IMG_W:
                            frac_y = 0.28 + 0.58 * max(0.0, min(1.0, 1.0 - (dist - 0.20) / 1.35))
                            py = int(round(CAM_IMG_H * frac_y))
                            x0 = max(0, min(CAM_IMG_W - box_w, px - box_w // 2))
                            y0 = max(0, min(CAM_IMG_H - box_h, py - box_h // 2))
                            return ((x0 + box_w // 2, y0 + box_h // 2), (x0, y0, box_w, box_h))

        # Background glare noise when looking toward a configured glare spot
        for gx, gy, (bx, by, bw, bh) in self.glare_boxes:
            dist = math.hypot(gx - rx, gy - ry)
            if 0.35 <= dist <= 2.20:
                rel = mm.wrap_angle(math.atan2(gy - ry, gx - rx) - cam_yaw)
                if abs(rel) <= math.radians(CAM_HALF_FOV_DEG):
                    return ((bx + bw // 2, by + bh // 2), (bx, by, bw, bh))
        return None


# ---------------------------------------------------------------------------
# Realistic Kinematics & Costmap-Inflated SimNav2 (TEB-style reversing)
# ---------------------------------------------------------------------------

def ackermann_step(
    pose: tuple[float, float, float],
    vx: float,
    wz: float,
    dt: float,
) -> tuple[tuple[float, float, float], float]:
    """Advance Ackermann chassis using real LanderPi_Acker wheelbase=0.14m."""
    x, y, yaw = pose
    vx = max(-0.22, min(MAX_LIN_SPEED, vx))
    if abs(vx) < 1e-4:
        return (pose, 0.0)
    max_wz = abs(vx) / MIN_TURNING_RADIUS_M
    wz = max(-max_wz, min(max_wz, wz))
    steer = max(-MAX_STEER_RAD, min(MAX_STEER_RAD, math.atan((WHEELBASE_M * wz) / vx)))
    eff_wz = (vx / WHEELBASE_M) * math.tan(steer)
    nyaw = mm.wrap_angle(yaw + eff_wz * dt)
    mid_yaw = yaw + 0.5 * eff_wz * dt
    return ((x + vx * math.cos(mid_yaw) * dt, y + vx * math.sin(mid_yaw) * dt, nyaw), steer)


def _build_costmap_plan(
    gmap: mm.GridMap,
    start_xy: tuple[float, float],
    goal_xy: tuple[float, float],
) -> tuple[list[tuple[float, float]] | None, str]:
    """Global costmap planner mirroring NavfnPlanner (radius=0.11m + inflation=0.16m)."""
    h, w = gmap.height, gmap.width
    if h < 3 or w < 3 or gmap.resolution <= 0.0:
        return (None, "invalid_map")
    sc, sr = mm.world_to_grid(gmap, start_xy[0], start_xy[1])
    gc, gr = mm.world_to_grid(gmap, goal_xy[0], goal_xy[1])
    if not (0 <= sr < h and 0 <= sc < w):
        return (None, "start_outside_map")
    if not (0 <= gr < h and 0 <= gc < w):
        return (None, "goal_outside_map")
    if int(gmap.grid[gr, gc]) != 0:
        return (None, "goal_not_free")

    max_cells = max(8, math.ceil((ROBOT_RADIUS_M + INFLATION_RADIUS_M) / gmap.resolution) + 1)
    clear = mm.compute_obstacle_clearance_cells(gmap.grid >= 50, max_cells=max_cells)
    inscribed_cells = max(2, math.floor(ROBOT_RADIUS_M / gmap.resolution))
    inflated_cells = math.ceil((ROBOT_RADIUS_M + INFLATION_RADIUS_M) / gmap.resolution)

    if int(clear[sr, sc]) < inscribed_cells:
        return (None, "start_inscribed")
    if int(clear[gr, gc]) < inscribed_cells:
        return (None, "goal_inscribed")

    def _traversable(r: int, c: int, allow_start: bool = False) -> bool:
        if not (0 <= r < h and 0 <= c < w):
            return False
        if allow_start and r == sr and c == sc:
            return True
        return int(gmap.grid[r, c]) == 0 and int(clear[r, c]) >= inscribed_cells

    pq: list[tuple[float, float, int, int]] = [(math.hypot(gc - sc, gr - sr), 0.0, sr, sc)]
    came_from: dict[tuple[int, int], tuple[int, int] | None] = {(sr, sc): None}
    g_score: dict[tuple[int, int], float] = {(sr, sc): 0.0}
    neighbors = ((-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
                 (-1, -1, 1.414), (-1, 1, 1.414), (1, -1, 1.414), (1, 1, 1.414))

    while pq:
        _, g_cur, r, c = heapq.heappop(pq)
        if (r, c) == (gr, gc):
            path: list[tuple[float, float]] = []
            node: tuple[int, int] | None = (r, c)
            while node is not None:
                path.append(mm.grid_to_world(gmap, node[1], node[0]))
                node = came_from[node]
            path.reverse()
            return (path, "ok")
        if g_cur > g_score.get((r, c), math.inf) + 1e-6:
            continue
        for dr, dc, step_cost in neighbors:
            nr, nc = r + dr, c + dc
            if not _traversable(nr, nc, allow_start=(nr == sr and nc == sc)):
                continue
            clr = int(clear[nr, nc])
            penalty = 0.0
            if clr < inflated_cells:
                penalty = 3.5 * ((inflated_cells - clr) / max(1.0, inflated_cells - inscribed_cells))
            ng = g_cur + step_cost + penalty
            if ng < g_score.get((nr, nc), math.inf):
                g_score[(nr, nc)] = ng
                came_from[(nr, nc)] = (r, c)
                heapq.heappush(pq, (ng + math.hypot(gc - nc, gr - nr), ng, nr, nc))
    return (None, "no_path")


@dataclass
class _SimNavHandle:
    gx: float
    gy: float
    gyaw: float
    done: bool = False
    status: str = "running"
    path: list[tuple[float, float]] = field(default_factory=list)
    replan_timer: float = 0.0
    fail_reason: str = ""


class SimNav2:
    """Simulated Nav2 action server with costmap inflation, failed:6, and TEB-style reverse."""

    def __init__(self, world: SimWorld) -> None:
        self.world = world
        self.active: _SimNavHandle | None = None

    def send_goal(self, pose: tuple[float, float, float], gx: float, gy: float, gyaw: float) -> _SimNavHandle:
        handle = _SimNavHandle(gx=gx, gy=gy, gyaw=gyaw)
        path, reason = _build_costmap_plan(self.world.slam_map, (pose[0], pose[1]), (gx, gy))
        if path is None:
            handle.done = True
            handle.status = "failed:6"
            handle.fail_reason = reason
            self.active = None
            return handle
        handle.path = path
        self.active = handle
        return handle

    def cancel(self, handle: object) -> None:
        if isinstance(handle, _SimNavHandle):
            handle.done = True
            if handle.status == "running":
                handle.status = "canceled"
        if self.active is handle:
            self.active = None

    def step_cmd(self, pose: tuple[float, float, float], dt: float) -> tuple[float, float]:
        h = self.active
        if h is None or h.done:
            return (0.0, 0.0)
        rx, ry, ryaw = pose
        dist_goal = math.hypot(h.gx - rx, h.gy - ry)
        if dist_goal <= 0.18:
            h.done = True
            h.status = "succeeded"
            self.active = None
            return (0.0, 0.0)

        h.replan_timer += dt
        if h.replan_timer >= 0.8 or not h.path:
            h.replan_timer = 0.0
            new_path, reason = _build_costmap_plan(self.world.slam_map, (rx, ry), (h.gx, h.gy))
            if new_path is None:
                h.done = True
                h.status = "failed:6"
                h.fail_reason = reason
                self.active = None
                return (0.0, 0.0)
            h.path = new_path

        # Find closest path index and lookahead point
        closest_idx = min(range(len(h.path)), key=lambda i: math.hypot(h.path[i][0] - rx, h.path[i][1] - ry))
        target = h.path[-1]
        for wx, wy in h.path[closest_idx:]:
            if math.hypot(wx - rx, wy - ry) >= 0.24:
                target = (wx, wy)
                break
        tx, ty = target
        bearing = mm.wrap_angle(math.atan2(ty - ry, tx - rx) - ryaw)
        final_yaw_err = abs(mm.wrap_angle(h.gyaw - ryaw))

        # TEB-style reverse behavior when target is behind or arrival orientation conflicts
        if abs(bearing) > math.radians(78.0) or (dist_goal <= 0.55 and final_yaw_err > math.radians(75.0) and abs(bearing) > math.radians(55.0)):
            vx = -0.14
            wz = max(-0.55, min(0.55, 0.55 if bearing >= 0.0 else -0.55))
            return (vx, wz)

        vx = 0.22 if dist_goal > 0.45 else 0.14
        if abs(bearing) > math.radians(38.0):
            vx *= 0.65
        dist_t = max(0.14, math.hypot(tx - rx, ty - ry))
        curvature = (2.0 * math.sin(bearing)) / dist_t
        wz = max(-vx / MIN_TURNING_RADIUS_M, min(vx / MIN_TURNING_RADIUS_M, vx * curvature))
        return (vx, wz)


# ---------------------------------------------------------------------------
# SimRobotIO: Faithful Sensor-Isolated RobotIO Backend for mm.MissionBrain
# ---------------------------------------------------------------------------

class SimRobotIO(mm.RobotIO):
    """High-fidelity RobotIO driving mm.MissionBrain with zero ground-truth leaks."""

    def __init__(
        self,
        world: SimWorld,
        gui_mode: bool = False,
        max_sim_time_s: float = MAX_HEADLESS_SIM_S,
        log_sink=None,
    ) -> None:
        self.world = world
        self.nav2 = SimNav2(world)
        self.gui_mode = gui_mode
        self.max_sim_time_s = max_sim_time_s
        self.log_sink = log_sink

        self.sim_time: float = 0.0
        self.stop_flag: bool = False
        self.paused: bool = False
        self.speed_scale: float = 5.0
        self._step_event = threading.Event()

        self.robot_pose: tuple[float, float, float] = world.spec.home_pose
        self.cmd_vx: float = 0.0
        self.cmd_wz: float = 0.0
        self.cur_vx: float = 0.0
        self.cur_wz: float = 0.0
        self.wheel_steer: float = 0.0

        self.home_pan: int = 510
        self.near_pitch: int = 100
        self.raised_pitch: int = 204
        self.cur_pan_deg: float = 0.0
        self.target_pan_deg: float = 0.0
        self.cur_pitch_mode: str = "near"
        self.pan_speed_dps: float = 60.0
        self.arm_ready_at: float = 0.0

        # 10 Hz camera with 1-frame latency pipeline
        self._next_cam_t: float = 0.0
        self._pending_frame: tuple[float, object | None] | None = None
        self.latest_frame_at: float = 0.0
        self.latest_det: object | None = None

        self.holding_block: bool = False
        self.collisions: int = 0
        self._in_collision: bool = False
        self._last_lidar_pose: tuple[float, float, float] | None = self.robot_pose
        self._next_lidar_t: float = 0.10
        self.traj: list[tuple[float, float]] = [(self.robot_pose[0], self.robot_pose[1])]
        self.logs: list[str] = []
        self._last_wall_t: float = time.monotonic()

        self.world.update_lidar_scan(self.robot_pose)
        self._push_camera_frame(immediate=True)

    @property
    def active_path(self) -> list[tuple[float, float]]:
        return list(self.nav2.active.path) if self.nav2.active is not None else []

    def log(self, msg: str) -> None:
        line = f"[{self.sim_time:5.1f}s] {msg}"
        self.logs.append(line)
        if self.log_sink is not None:
            self.log_sink(line)

    def now(self) -> float:
        return self.sim_time

    def is_ok(self) -> bool:
        if self.sim_time >= self.max_sim_time_s:
            return False
        return True

    def is_stop_requested(self) -> bool:
        return self.stop_flag

    def _wait_if_paused(self) -> None:
        while self.gui_mode and self.paused and not self.stop_flag:
            if self._step_event.wait(timeout=0.05):
                self._step_event.clear()
                break

    def _push_camera_frame(self, immediate: bool = False) -> None:
        det = self.world.sim_detect_red_block(
            self.robot_pose,
            self.cur_pan_deg,
            self.cur_pitch_mode,
            cur_vx=self.cur_vx,
            cur_wz=self.cur_wz,
        )
        if immediate:
            self.latest_det = det
            self.latest_frame_at = self.sim_time + 1e-6
            self._next_cam_t = self.sim_time + CAM_FRAME_PERIOD_S
        else:
            self._pending_frame = (self.sim_time + CAM_LATENCY_S, det)
            self._next_cam_t = self.sim_time + CAM_FRAME_PERIOD_S

    def _physics_substep(self, dt: float) -> None:
        # Advance arm pan servo smoothly at commanded speed
        if abs(self.target_pan_deg - self.cur_pan_deg) > 1e-3:
            delta = self.target_pan_deg - self.cur_pan_deg
            step = self.pan_speed_dps * dt
            if abs(delta) <= step:
                self.cur_pan_deg = self.target_pan_deg
            else:
                self.cur_pan_deg += math.copysign(step, delta)

        # Compute target velocity from Nav2 if active, else direct cmd_vel
        if self.nav2.active is not None and not self.nav2.active.done:
            tvx, twz = self.nav2.step_cmd(self.robot_pose, dt)
        else:
            tvx, twz = self.cmd_vx, self.cmd_wz

        # First-order accel / brake inertia (reproduces real braking coast ~10-14cm)
        tau = TAU_BRAKE if abs(tvx) < abs(self.cur_vx) else TAU_ACCEL
        alpha = min(1.0, dt / tau)
        self.cur_vx += alpha * (tvx - self.cur_vx)
        self.cur_wz += alpha * (twz - self.cur_wz)

        new_pose, steer = ackermann_step(self.robot_pose, self.cur_vx, self.cur_wz, dt)
        self.wheel_steer = steer
        if self.world.is_colliding(new_pose[0], new_pose[1]):
            if not self._in_collision:
                self.collisions += 1
                self._in_collision = True
            self.cur_vx = 0.0
            self.cur_wz = 0.0
        else:
            self._in_collision = False
            self.robot_pose = new_pose
            if math.hypot(new_pose[0] - self.traj[-1][0], new_pose[1] - self.traj[-1][1]) >= 0.03:
                self.traj.append((new_pose[0], new_pose[1]))

        self.sim_time += dt
        if self.robot_pose != self._last_lidar_pose and self.sim_time >= self._next_lidar_t:
            self.world.update_lidar_scan(self.robot_pose)
            self._last_lidar_pose = self.robot_pose
            self._next_lidar_t = self.sim_time + 0.10

        # Deliver delayed camera frame
        if self._pending_frame is not None and self.sim_time >= self._pending_frame[0]:
            self.latest_frame_at = self.sim_time
            self.latest_det = self._pending_frame[1]
            self._pending_frame = None
        if self.sim_time >= self._next_cam_t:
            self._push_camera_frame(immediate=False)

    def sleep_step(self, dt_s: float) -> None:
        self._wait_if_paused()
        if self.stop_flag:
            return
        rem = max(0.02, float(dt_s))
        while rem > 1e-6 and not self.stop_flag and self.sim_time < self.max_sim_time_s:
            sub = min(0.05, rem)
            self._physics_substep(sub)
            rem -= sub
        if self.gui_mode and not self.stop_flag:
            target_wall = dt_s / max(0.5, float(self.speed_scale))
            time.sleep(min(0.08, max(0.001, target_wall)))

    def get_pose(self) -> tuple[float, float, float] | None:
        return self.robot_pose

    def get_map(self) -> mm.GridMap | None:
        return self.world.slam_map

    def get_front_scan(self) -> tuple[float, float, float]:
        return (self.world.front_scan_dist, self.world.front_left_dist, self.world.front_right_dist)

    def publish_cmd_vel(self, vx: float, wz: float) -> None:
        self.cmd_vx = float(vx)
        self.cmd_wz = float(wz)

    def stop_chassis(self) -> None:
        self.cmd_vx = 0.0
        self.cmd_wz = 0.0

    def send_nav_goal(self, gx: float, gy: float, gyaw: float) -> object | None:
        self.cmd_vx = 0.0
        self.cmd_wz = 0.0
        return self.nav2.send_goal(self.robot_pose, gx, gy, gyaw)

    def poll_nav_goal(self, handle: object) -> tuple[bool, str]:
        if isinstance(handle, _SimNavHandle):
            return (handle.done, handle.status)
        return (True, "rejected")

    def cancel_nav_goal(self, handle: object) -> None:
        self.nav2.cancel(handle)

    def has_vision(self) -> bool:
        return True

    def get_camera_info(self) -> tuple[int, int, float, float, int]:
        return (CAM_IMG_W, CAM_IMG_H, CAM_FX, CAM_CX, CAM_IMG_W)

    def get_pan_home(self) -> tuple[int, int, int]:
        return (self.home_pan, self.near_pitch, self.raised_pitch)

    def get_latest_frame_time(self) -> float:
        return self.latest_frame_at

    def detect_red_frame(self, last_frame_at: float) -> tuple[object | None, float]:
        if self.latest_frame_at > last_frame_at:
            return (self.latest_det, self.latest_frame_at)
        return (None, last_frame_at)

    def set_arm_pan(self, pan_pulse: int, pitch_pulse: int, speed_scale: float = 0.7) -> float:
        target_deg = mm.pulse_to_pan_deg(pan_pulse, self.home_pan)
        self.target_pan_deg = max(-95.0, min(95.0, target_deg))
        self.cur_pitch_mode = "far" if abs(pitch_pulse - self.raised_pitch) < abs(pitch_pulse - self.near_pitch) else "near"
        self.pan_speed_dps = max(24.0, 120.0 * max(0.2, min(1.0, speed_scale)))
        travel_s = abs(self.target_pan_deg - self.cur_pan_deg) / self.pan_speed_dps
        self.arm_ready_at = self.sim_time + travel_s + 0.08
        return self.arm_ready_at

    def restore_patrol_arm(self) -> None:
        self.set_arm_pan(self.home_pan, self.near_pitch, speed_scale=0.7)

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
        """Strictly sensor-isolated visual servoing pick (reads ONLY pixel detections + gripper contact)."""
        _ = (initial_detection, initial_pitch_pulse)
        deadline = self.sim_time + min(timeout_s, 30.0)
        pan_deg = mm.pulse_to_pan_deg(initial_pan_pulse, self.home_pan) if initial_pan_pulse is not None else self.cur_pan_deg
        self.set_arm_pan(self.home_pan, self.near_pitch, speed_scale=0.8)
        last_f = self.latest_frame_at
        lost_count = 0
        reverse_used = 0
        try:
            while self.is_ok() and not self.stop_flag and self.sim_time < deadline:
                self.sleep_step(0.06)
                det, f_at = self.detect_red_frame(last_f)
                if f_at > last_f:
                    last_f = f_at
                front_d = front_dist_fn()
                if det is None:
                    lost_count += 1
                    # Keep gentle search wiggle using previous known pan sign
                    if lost_count >= 18:
                        return ("failed", "Search complete without target (blind advance disabled).")
                    if lost_count == 6:
                        pan_p = mm.pan_deg_to_pulse(pan_deg, self.home_pan)
                        self.set_arm_pan(pan_p, self.near_pitch, speed_scale=0.7)
                    self.stop_chassis()
                    continue

                lost_count = 0
                (cx_px, _), (_, _, bw, _) = det
                # Estimate visual bearing purely from pixel center + current arm pan
                cam_bearing = math.atan2(CAM_CX - float(cx_px), CAM_FX)
                total_bearing = mm.wrap_angle(math.radians(self.cur_pan_deg) + cam_bearing)
                # Center arm gradually toward straight ahead while steering chassis
                self.target_pan_deg = max(-45.0, min(45.0, math.degrees(cam_bearing) * 0.5))

                # Emergency LiDAR protection when target still far (matches real straight_pick_demo)
                if bw < 68 and d_emergency > 0.0 and front_d < d_emergency:
                    return ("failed", f"Stopped: front LiDAR obstacle at {front_d:.2f} m.")

                # Reverse alignment if close and heavily off-axis
                if bw >= 52 and abs(total_bearing) > math.radians(24.0):
                    if rear_safe_fn() and reverse_used < 2:
                        reverse_used += 1
                        rev_wz = 0.50 if total_bearing > 0.0 else -0.50
                        for _ in range(8):
                            if self.stop_flag or not rear_safe_fn():
                                break
                            self.publish_cmd_vel(-0.11, rev_wz)
                            self.sleep_step(0.05)
                        self.stop_chassis()
                        continue

                # Close & centered -> attempt physical gripper close & ID 10 check
                if bw >= 76 and abs(math.degrees(total_bearing)) <= 22.0:
                    self.stop_chassis()
                    self.sleep_step(0.25)
                    if self.world.try_physical_grasp(self.robot_pose):
                        self.holding_block = True
                        return ("grasped", "Grip detected. Holding. ID 10=380 ref=498 diff=-118.")
                    return ("failed", "Grasp missed (empty claw).")

                vx = 0.14 if bw < 45 else 0.09
                wz = max(-0.55, min(0.55, 1.5 * total_bearing))
                self.publish_cmd_vel(vx, wz)
            return ("failed", "Pick task timed out.")
        finally:
            self.stop_chassis()

    def move_to_carry_pose(self, duration: float = 1.0) -> float:
        self.set_arm_pan(self.home_pan, self.near_pitch, speed_scale=0.8)
        return duration

    def place_held_target(self) -> bool:
        if not self.holding_block:
            return False
        self.sleep_step(0.5)
        self.world.drop_block_at(self.robot_pose)
        self.holding_block = False
        return True


# ---------------------------------------------------------------------------
# Tkinter Visualizer Running mm.MissionBrain on a Worker Thread
# ---------------------------------------------------------------------------

class MarsSimApp:
    """Interactive Tkinter GUI hosting the real mm.MissionBrain."""

    CANVAS_W = 700
    CANVAS_H = 560

    def __init__(self, initial_scenario: str = "bottle_edge_return") -> None:
        import tkinter as tk
        from tkinter import ttk

        self.tk = tk
        self.root = tk.Tk()
        self.root.title("LanderPi_Acker 统一内核高还原仿真 (MissionBrain + SimRobotIO)")
        self.root.configure(bg="#1e2228")
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        self.scenario_key = initial_scenario if initial_scenario in PRESET_SCENARIOS else "bottle_edge_return"
        self.paint_mode = "obstacle"
        self.show_true = tk.BooleanVar(value=True)
        self.show_target = tk.BooleanVar(value=True)
        self.show_cov = tk.BooleanVar(value=True)
        self.show_path = tk.BooleanVar(value=True)
        self.speed_var = tk.DoubleVar(value=5.0)
        self.scen_var = tk.StringVar(value=self.scenario_key)

        self._log_queue: deque[str] = deque(maxlen=400)
        self._worker: threading.Thread | None = None
        self.sim_io: SimRobotIO | None = None
        self.brain: mm.MissionBrain | None = None
        self.world: SimWorld | None = None
        self.running_started = False
        self._map_photo = None
        self._cell_px = min(self.CANVAS_W / WORLD_W, self.CANVAS_H / WORLD_H)

        # Layout
        left = tk.Frame(self.root, bg="#1e2228")
        left.pack(side=tk.LEFT, padx=8, pady=8)
        self.canvas = tk.Canvas(left, width=self.CANVAS_W, height=self.CANVAS_H, bg="#252932", highlightthickness=1, highlightbackground="#3a404c")
        self.canvas.pack()
        self.canvas.bind("<Button-1>", self._on_left_mouse)
        self.canvas.bind("<B1-Motion>", self._on_left_mouse)
        self.canvas.bind("<Button-3>", self._on_right_mouse)

        right = tk.Frame(self.root, bg="#252932", width=360)
        right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(0, 8), pady=8)

        tk.Label(right, text="场景选择（运行真实 MissionBrain）", bg="#252932", fg="#e6edf3", font=("Microsoft YaHei", 10, "bold")).pack(anchor="w", padx=8, pady=(8, 2))
        for k, spec in PRESET_SCENARIOS.items():
            rb = tk.Radiobutton(
                right, text=spec.title, variable=self.scen_var, value=k,
                command=lambda key=k: self._select_scenario(key),
                bg="#252932", fg="#c9d1d9", selectcolor="#1e2228", activebackground="#252932",
                anchor="w", font=("Microsoft YaHei", 9),
            )
            rb.pack(fill=tk.X, padx=8)

        btn_row = tk.Frame(right, bg="#252932")
        btn_row.pack(fill=tk.X, padx=8, pady=(8, 4))
        self.btn_run = tk.Button(btn_row, text="开始 (G/Space)", command=self.toggle_run, bg="#2563eb", fg="white", width=13)
        self.btn_run.pack(side=tk.LEFT, padx=2)
        tk.Button(btn_row, text="单步 (S)", command=self.step_once, bg="#475569", fg="white", width=9).pack(side=tk.LEFT, padx=2)
        tk.Button(btn_row, text="重跑本图(R)", command=self.reset_keep_layout, bg="#475569", fg="white", width=11).pack(side=tk.LEFT, padx=2)

        edit_row = tk.Frame(right, bg="#252932")
        edit_row.pack(fill=tk.X, padx=8, pady=2)
        self._paint_btns: dict[str, tk.Button] = {}
        for mode, label in (("obstacle", "画墙"), ("erase", "擦墙"), ("target", "放红块")):
            b = tk.Button(edit_row, text=label, command=lambda m=mode: self._set_paint_mode(m), width=8, bg="#334155", fg="white")
            b.pack(side=tk.LEFT, padx=2)
            self._paint_btns[mode] = b
        tk.Button(edit_row, text="随机红块", command=self._randomize_target, bg="#c2410c", fg="white", width=9).pack(side=tk.LEFT, padx=2)

        edit_row2 = tk.Frame(right, bg="#252932")
        edit_row2.pack(fill=tk.X, padx=8, pady=2)
        tk.Button(edit_row2, text="清除红块", command=self._clear_target, bg="#7f1d1d", fg="white", width=10).pack(side=tk.LEFT, padx=2)
        tk.Button(edit_row2, text="恢复默认", command=self.reset_default, bg="#334155", fg="white", width=10).pack(side=tk.LEFT, padx=2)

        spd_row = tk.Frame(right, bg="#252932")
        spd_row.pack(fill=tk.X, padx=8, pady=4)
        tk.Label(spd_row, text="倍速:", bg="#252932", fg="#c9d1d9").pack(side=tk.LEFT)
        ttk.Scale(spd_row, from_=1.0, to=10.0, variable=self.speed_var, orient=tk.HORIZONTAL).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=4)

        chk_row = tk.Frame(right, bg="#252932")
        chk_row.pack(fill=tk.X, padx=8, pady=2)
        for text, var in (("真值墙", self.show_true), ("真实红块", self.show_target), ("覆盖区", self.show_cov), ("路径", self.show_path)):
            tk.Checkbutton(chk_row, text=text, variable=var, bg="#252932", fg="#c9d1d9", selectcolor="#1e2228", activebackground="#252932").pack(side=tk.LEFT)

        self.status_lbl = tk.Label(right, text="", justify=tk.LEFT, anchor="w", bg="#1e2228", fg="#e6edf3", font=("Consolas", 9), padx=6, pady=4)
        self.status_lbl.pack(fill=tk.X, padx=8, pady=4)

        self.log_box = tk.Text(right, height=16, bg="#16191f", fg="#cbd5e1", font=("Consolas", 8), wrap=tk.WORD)
        self.log_box.pack(fill=tk.BOTH, expand=True, padx=8, pady=(0, 8))

        self.root.bind("<space>", lambda _e: self.toggle_run())
        self.root.bind("g", lambda _e: self.toggle_run())
        self.root.bind("s", lambda _e: self.step_once())
        self.root.bind("r", lambda _e: self.reset_keep_layout())

        self._set_paint_mode("obstacle")
        self._load_world(preserve=False)
        self._loop()

    def _on_close(self) -> None:
        if self.sim_io is not None:
            self.sim_io.stop_flag = True
        self.root.destroy()

    def _stop_worker(self) -> None:
        if self.sim_io is not None:
            self.sim_io.stop_flag = True
            self.sim_io.paused = False
            self.sim_io._step_event.set()
        if self._worker is not None and self._worker.is_alive():
            self._worker.join(timeout=1.0)
        self._worker = None

    def _load_world(self, preserve: bool = False) -> None:
        self._stop_worker()
        spec = PRESET_SCENARIOS[self.scenario_key]
        prev_h = self.world.height_grid.copy() if preserve and self.world is not None else None
        prev_t = self.world.red_target if preserve and self.world is not None else None
        self.world = SimWorld(spec, seed=42, preserve_heights=prev_h, preserve_target=prev_t, has_preserved_target=preserve)
        self.sim_io = SimRobotIO(self.world, gui_mode=True, max_sim_time_s=360.0, log_sink=self._log_queue.append)
        args = mm.parse_args(["--auto-start"])
        self.brain = mm.MissionBrain(self.sim_io, args)
        self.running_started = False
        self.log_box.delete("1.0", self.tk.END)
        self._log_queue.clear()
        self._log_queue.append(f"[就绪] {spec.title} — {spec.description}")
        self.btn_run.config(text="开始 (G/Space)")

    def _select_scenario(self, key: str) -> None:
        self.scenario_key = key
        self._load_world(preserve=False)

    def _set_paint_mode(self, mode: str) -> None:
        self.paint_mode = mode
        for m, b in self._paint_btns.items():
            b.config(bg="#0d9488" if m == mode else "#334155")

    def _w2c(self, wx: float, wy: float) -> tuple[float, float]:
        px = (wx / RES) * self._cell_px
        py = self.CANVAS_H - (wy / RES) * self._cell_px
        return (px, py)

    def _c2w(self, px: float, py: float) -> tuple[float, float]:
        wx = (px / self._cell_px) * RES
        wy = ((self.CANVAS_H - py) / self._cell_px) * RES
        return (wx, wy)

    def _on_left_mouse(self, event) -> None:
        if self.world is None:
            return
        wx, wy = self._c2w(event.x, event.y)
        if self.paint_mode == "obstacle":
            self.world.paint_obstacle(wx, wy, True, height_m=0.50)
        elif self.paint_mode == "erase":
            self.world.paint_obstacle(wx, wy, False)
        elif self.paint_mode == "target":
            if self.world.set_red_target(wx, wy):
                self._log_queue.append(f"[编辑] 红块已放置到 ({wx:.2f}, {wy:.2f})")

    def _on_right_mouse(self, event) -> None:
        if self.world is None:
            return
        wx, wy = self._c2w(event.x, event.y)
        if self.world.set_red_target(wx, wy):
            self._log_queue.append(f"[编辑] 红块已放置到 ({wx:.2f}, {wy:.2f})")

    def _randomize_target(self) -> None:
        if self.world is None or self.sim_io is None:
            return
        pt = self.world.place_random_red_target(self.sim_io.robot_pose)
        if pt is not None:
            self._log_queue.append(f"[编辑] 随机红块: ({pt[0]:.2f}, {pt[1]:.2f})")

    def _clear_target(self) -> None:
        if self.world is not None:
            self.world.red_target = None
            self._log_queue.append("[编辑] 已清除红块")

    def toggle_run(self) -> None:
        if self.sim_io is None or self.brain is None or self.world is None:
            return
        if not self.running_started:
            self.running_started = True
            self.sim_io.paused = False
            self.btn_run.config(text="暂停 (Space)")
            io, br, hp = self.sim_io, self.brain, self.world.spec.home_pose
            self._worker = threading.Thread(target=lambda: br.run_round(1, hp), daemon=True)
            self._worker.start()
        elif self.brain.phase in ("DONE", "STOPPED"):
            self.reset_keep_layout()
            self.toggle_run()
        else:
            self.sim_io.paused = not self.sim_io.paused
            self.btn_run.config(text="继续 (Space)" if self.sim_io.paused else "暂停 (Space)")

    def step_once(self) -> None:
        if self.sim_io is None:
            return
        if not self.running_started:
            self.toggle_run()
            self.sim_io.paused = True
            self.btn_run.config(text="继续 (Space)")
        self.sim_io._step_event.set()

    def reset_keep_layout(self) -> None:
        self._load_world(preserve=True)

    def reset_default(self) -> None:
        self._load_world(preserve=False)

    def _build_map_image(self) -> bytes:
        assert self.world is not None
        img = np.full((WORLD_H, WORLD_W, 3), (48, 52, 62), dtype=np.uint8)
        slam = self.world.slam_grid
        free_mask = slam == 0
        occ_mask = slam >= 50
        img[free_mask] = (224, 228, 234)
        img[occ_mask] = (24, 28, 34)
        if self.show_true.get():
            th = self.world.height_grid
            low_obs = (th > COLLISION_HEIGHT_M) & (th < LIDAR_HEIGHT_M)
            med_obs = (th >= LIDAR_HEIGHT_M) & (th < 0.30) & ~occ_mask
            hi_obs = (th >= 0.30) & ~occ_mask
            img[low_obs] = (180, 120, 40)
            img[med_obs] = (90, 62, 62)
            img[hi_obs] = (72, 56, 56)
        if self.show_cov.get() and self.brain is not None:
            for cx_i, cy_i in list(self.brain.coverage.seen):
                wx = (cx_i + 0.5) * self.brain.coverage.res
                wy = (cy_i + 0.5) * self.brain.coverage.res
                c, r = int(wx / RES), int(wy / RES)
                if 0 <= r < WORLD_H and 0 <= c < WORLD_W and free_mask[r, c]:
                    img[r, c] = (155, 198, 240)
        img = img[::-1]
        header = f"P6\n{WORLD_W} {WORLD_H}\n255\n".encode("ascii")
        return header + img.tobytes()

    def render(self) -> None:
        if self.world is None or self.sim_io is None or self.brain is None:
            return
        self._map_photo = self.tk.PhotoImage(data=self._build_map_image()).zoom(7, 7)
        c = self.canvas
        c.delete("all")
        c.create_image(0, 0, anchor="nw", image=self._map_photo)

        # Dynamic SLAM bounding box (yellow dashed)
        sm = self.world.slam_map
        bx0, by0 = self._w2c(sm.origin_x, sm.origin_y)
        bx1, by1 = self._w2c(sm.origin_x + sm.width * sm.resolution, sm.origin_y + sm.height * sm.resolution)
        c.create_rectangle(bx0, by1, bx1, by0, outline="#facc15", width=2, dash=(4, 3))

        # Home pose marker
        hx, hy, _ = self.world.spec.home_pose
        hpx, hpy = self._w2c(hx, hy)
        c.create_oval(hpx - 7, hpy - 7, hpx + 7, hpy + 7, outline="#f59e0b", width=2)
        c.create_text(hpx, hpy - 12, text="起点", fill="#f59e0b", font=("Microsoft YaHei", 8))

        # Trajectory & Nav2 path
        if self.show_path.get() and len(self.sim_io.traj) >= 2:
            pts = [coord for xy in self.sim_io.traj for coord in self._w2c(xy[0], xy[1])]
            c.create_line(*pts, fill="#64748b", width=1.5)
        ap = self.sim_io.active_path
        if self.show_path.get() and len(ap) >= 2:
            pts = [coord for xy in ap for coord in self._w2c(xy[0], xy[1])]
            c.create_line(*pts, fill="#22c55e", width=2)

        # TargetMemory rays & estimate (robot's own belief)
        for ox, oy, yaw, _, _ in self.brain.target_mem.rays:
            p0 = self._w2c(ox, oy)
            p1 = self._w2c(ox + 1.8 * math.cos(yaw), oy + 1.8 * math.sin(yaw))
            c.create_line(*p0, *p1, fill="#fb923c", width=1.5, dash=(4, 3))
        if self.brain.target_mem.est_xy is not None:
            ex, ey = self._w2c(*self.brain.target_mem.est_xy)
            c.create_oval(ex - 5, ey - 5, ex + 5, ey + 5, outline="#fb923c", width=2)

        # True red block
        if self.show_target.get() and self.world.red_target is not None:
            tx, ty = self._w2c(*self.world.red_target)
            c.create_rectangle(tx - 6, ty - 6, tx + 6, ty + 6, fill="#ef4444", outline="#fecaca", width=1)

        # Robot body + arm pan FOV cone
        rx, ry, ryaw = self.sim_io.robot_pose
        rpx, rpy = self._w2c(rx, ry)
        r_px = ROBOT_RADIUS_M / RES * self._cell_px
        c.create_oval(rpx - r_px, rpy - r_px, rpx + r_px, rpy + r_px, fill="#2563eb", outline="#bfdbfe", width=2)
        cam_yaw = ryaw + math.radians(self.sim_io.cur_pan_deg)
        rng_m = NEAR_CAM_RANGE_M if self.sim_io.cur_pitch_mode == "near" else FAR_CAM_RANGE_M
        fov = math.radians(CAM_HALF_FOV_DEG)
        p_l = self._w2c(rx + rng_m * math.cos(cam_yaw + fov), ry + rng_m * math.sin(cam_yaw + fov))
        p_r = self._w2c(rx + rng_m * math.cos(cam_yaw - fov), ry + rng_m * math.sin(cam_yaw - fov))
        c.create_line(rpx, rpy, *p_l, fill="#38bdf8", dash=(2, 2))
        c.create_line(rpx, rpy, *p_r, fill="#38bdf8", dash=(2, 2))
        head = self._w2c(rx + 0.16 * math.cos(ryaw), ry + 0.16 * math.sin(ryaw))
        c.create_line(rpx, rpy, *head, fill="#fde047", width=2)

        dist_home_cm = math.hypot(rx - hx, ry - hy) * 100.0
        self.status_lbl.config(
            text=(
                f"阶段: {self.brain.phase:<8s} 时间: {self.sim_io.sim_time:5.1f}s  碰撞: {self.sim_io.collisions}\n"
                f"位姿: ({rx:.2f}, {ry:.2f}, {math.degrees(ryaw):+4.0f}°) 距起点: {dist_home_cm:5.1f}cm\n"
                f"云台: {self.sim_io.cur_pan_deg:+4.0f}° ({self.sim_io.cur_pitch_mode})  "
                f"前雷达: {self.world.front_scan_dist:.2f}m  夹爪: {'持块' if self.sim_io.holding_block else '空'}"
            )
        )
        while self._log_queue:
            self.log_box.insert(self.tk.END, self._log_queue.popleft() + "\n")
            self.log_box.see(self.tk.END)

    def _loop(self) -> None:
        if self.sim_io is not None:
            self.sim_io.speed_scale = float(self.speed_var.get())
        self.render()
        self.root.after(50, self._loop)

    def run(self) -> None:
        self.root.mainloop()


# ---------------------------------------------------------------------------
# Headless Real-Failure Regression Suite (executes exact mm.MissionBrain)
# ---------------------------------------------------------------------------

def _check_isolation() -> None:
    """Verify neither MissionBrain nor SimRobotIO.run_pick_task touches ground-truth red_target."""
    src_brain = inspect.getsource(mm.MissionBrain)
    src_pick = inspect.getsource(SimRobotIO.run_pick_task)
    for name, src in (("MissionBrain", src_brain), ("SimRobotIO.run_pick_task", src_pick)):
        tree = ast.parse(textwrap.dedent(src))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr == "red_target":
                raise AssertionError(f"Sensor isolation violation: {name} accesses .red_target!")


def _run_one_scenario(key: str) -> tuple[bool, str]:
    spec = PRESET_SCENARIOS[key]
    world = SimWorld(spec, seed=42)
    io = SimRobotIO(world, gui_mode=False, max_sim_time_s=MAX_HEADLESS_SIM_S)
    args = mm.parse_args(["--auto-start"])
    brain = mm.MissionBrain(io, args)
    res = brain.run_round(1, spec.home_pose)
    err_cm = res["home_err_m"] * 100.0
    free_cells = int(np.sum(world.height_grid <= COLLISION_HEIGHT_M))
    # Approximate interior coverage ratio
    r0, r1, c0, c1 = spec.room_bounds
    int_free = np.sum(world.height_grid[r0:r1, c0:c1] <= COLLISION_HEIGHT_M)
    seen_in_room = 0
    if int_free > 0:
        for row in range(r0, r1):
            for col in range(c0, c1):
                if world.height_grid[row, col] <= COLLISION_HEIGHT_M:
                    wx, wy = mm.grid_to_world(world.true_map, col, row)
                    if brain.coverage.is_seen(wx, wy):
                        seen_in_room += 1
    cov = seen_in_room / max(1, int(int_free))

    ok = True
    notes: list[str] = []
    if io.collisions > 0:
        ok = False
        notes.append(f"coll={io.collisions}")
    if spec.red_target is not None:
        if not res["placed"]:
            ok = False
            notes.append("not_placed")
        if err_cm > 25.0:
            ok = False
            notes.append(f"err={err_cm:.1f}cm>25")
    else:
        if res["placed"]:
            ok = False
            notes.append("unexpected_place")
        if err_cm > 25.0:
            ok = False
            notes.append(f"err={err_cm:.1f}cm>25")
        if key == "empty_coverage" and cov < 0.85:
            ok = False
            notes.append(f"cov={cov:.1%}<85%")

    status = "PASS" if ok else "FAIL"
    detail = (
        f"[{status}] {key:<18s} phase={brain.phase:<6s} t={io.sim_time:5.1f}s "
        f"placed={str(res['placed']):<5s} err={err_cm:5.1f}cm cov={cov:5.1%} "
        f"kturns={res['return_kturns']} coll={io.collisions}"
    )
    if notes:
        detail += " (" + ", ".join(notes) + ")"
        for line in io.logs[-8:]:
            detail += "\n    " + line
    return (ok, detail)


def run_headless_tests() -> int:
    _check_isolation()
    all_ok = True
    for key in (
        "bottle_edge_return",
        "moving_passby",
        "wall_glare_noise",
        "obstacle_block",
        "wall_block",
        "narrow_corridor",
        "empty_coverage",
        "u_pocket",
    ):
        ok, detail = _run_one_scenario(key)
        print(detail)
        if not ok:
            all_ok = False

    # 9. Blind custom_arena check
    spec = PRESET_SCENARIOS["custom_arena"]
    world = SimWorld(spec, seed=7)
    chosen = world.place_random_red_target(spec.home_pose)
    io = SimRobotIO(world, gui_mode=False, max_sim_time_s=MAX_HEADLESS_SIM_S)
    brain = mm.MissionBrain(io, mm.parse_args(["--auto-start"]))
    assert not brain.target_mem.has_target()
    print(f"[PASS] {'custom_blind':<18s} random_target=({chosen[0]:.2f}, {chosen[1]:.2f}) has_target_at_spawn=False")
    return 0 if all_ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="High-fidelity 2.5D simulator running mm.MissionBrain.")
    parser.add_argument("--scenario", type=str, default="bottle_edge_return", choices=list(PRESET_SCENARIOS.keys()))
    parser.add_argument("--test", action="store_true", help="Run headless regression suite on exact mm.MissionBrain.")
    args = parser.parse_args()
    if args.test:
        return run_headless_tests()
    MarsSimApp(initial_scenario=args.scenario).run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
