"""Boundary and regression tests for the mission's ROS-independent code."""

import math
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import mars_mission as mission
import mars_sim_viz as sim


class PatrolTests(unittest.TestCase):
    def test_recorded_detection_stops_even_on_the_first_frame(self):
        # smart_car.mp4 at 00:24
        detection = ((185, 114), (170, 99, 30, 31))
        self.assertTrue(mission.should_trigger_patrol_stop(detection, 480, 1))
        angles = mission.plan_brake_confirm_pan_order(detection)
        self.assertEqual(angles[0], 0)
        self.assertGreater(angles[1], 0)

    def test_small_detection_requires_confirmation(self):
        detection = ((421, 224), (412, 216, 18, 16))
        self.assertFalse(mission.should_trigger_patrol_stop(detection, 480, 1))
        self.assertTrue(mission.should_trigger_patrol_stop(detection, 480, 2))
        self.assertLess(mission.plan_brake_confirm_pan_order(detection)[1], 0)

    def test_overhead_and_reflection_do_not_trigger_a_stop(self):
        for box in [(486, 19, 20, 11), (506, 82, 8, 20), (200, 120, 11, 36)]:
            with self.subTest(box=box):
                self.assertFalse(mission.should_trigger_patrol_stop(((0, 0), box), 480, 5))

    def test_blind_start_and_shared_mission_code(self):
        self.assertIs(sim.mm.MissionBrain, mission.MissionBrain)
        args = mission.parse_args([])
        self.assertTrue(args.block_blind_reverse)
        self.assertFalse(args.auto_start)
        spec = sim.PRESET_SCENARIOS["custom_arena"]
        world = sim.SimWorld(spec, seed=71)
        target = world.place_random_red_target(spec.home_pose)
        self.assertIsNotNone(target)
        io = sim.SimRobotIO(world, gui_mode=False, max_sim_time_s=20)
        self.assertFalse(mission.MissionBrain(io, args).target_mem.has_target())


class NavigationTests(unittest.TestCase):
    def setUp(self):
        self.grid = np.zeros((80, 100), dtype=np.int8)
        self.map = mission.GridMap(100, 80, 0.05, 0, 0, 0, self.grid)

    def test_rotated_map_coordinate_roundtrip(self):
        for angle in (0.0, math.pi / 2, -math.pi / 3):
            m = mission.GridMap(100, 80, 0.05, -1.02, 0.09, angle, self.grid)
            for cell in [(0, 0), (2, 18), (99, 79)]:
                self.assertEqual(mission.world_to_grid(m, *mission.grid_to_world(m, *cell)), cell)

    def test_rear_unknown_and_physical_obstacle_are_distinct(self):
        pose = (1.0, 1.0, 0.0)
        self.assertFalse(mission.is_rear_unsafe_to_reverse(self.map, pose)[0])
        self.grid[16:25, 14:18] = -1
        self.assertEqual(mission.is_rear_unsafe_to_reverse(self.map, pose), (True, "unknown"))
        self.grid[16:25, 14:18] = 100
        self.assertEqual(mission.is_rear_unsafe_to_reverse(self.map, pose), (True, "obstacle"))

    def test_direct_return_requires_both_map_and_lidar_clearance(self):
        pose, home = (1.0, 1.0, 0.0), (2.0, 1.0)
        clear = mission.is_direct_home_corridor_clear
        self.assertTrue(clear(self.map, pose, home, front_scan_dist=1.5))
        self.assertFalse(clear(self.map, pose, home, front_scan_dist=0.20))
        self.assertFalse(clear(self.map, pose, (0.6, 1.0)))
        self.assertFalse(clear(self.map, pose, (2.7, 1.0)))
        self.grid[16:25, 30] = 100
        self.assertFalse(clear(self.map, pose, home, front_scan_dist=1.5))

    def test_return_does_not_backtrack_to_the_farthest_waypoint(self):
        path = [(x, 0.0) for x in (0.0, 0.6, 1.2, 1.8, 2.4, 3.0)]
        waypoints = mission.build_return_waypoints(path, (1.24, 0.0), path[0])
        self.assertEqual(waypoints, [(0.6, 0.0)])


if __name__ == "__main__":
    unittest.main()
