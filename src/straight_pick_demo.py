#!/usr/bin/env python3
"""Run the LanderPi red-sample demo from the robot's ROS 2 terminal."""

import argparse
import json
import sqlite3
import time
from collections import deque
from contextlib import closing
from functools import lru_cache
from math import atan2, ceil, cos, degrees, hypot, radians, sin, tan
from pathlib import Path
from statistics import median
from tempfile import NamedTemporaryFile

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import QoSProfile, qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from rclpy.utilities import remove_ros_args
from ros_robot_controller_msgs.msg import PWMServoState, SetPWMServoState
from sensor_msgs.msg import CameraInfo, Image
from servo_controller.action_group_controller import ActionGroupController
from servo_controller_msgs.msg import ServoPosition, ServosPosition

try:
    from ros_robot_controller_msgs.msg import GetBusServoCmd
    from ros_robot_controller_msgs.srv import GetBusServoState
except ImportError:
    GetBusServoState = None


IMAGE = "/ascamera/camera_publisher/rgb0/image"
CAMERA_INFO = "/ascamera/camera_publisher/rgb0/camera_info"
VELOCITY = "/controller/cmd_vel"
STEERING = "/ros_robot_controller/pwm_servo/set_state"
ODOMETRY = "/odom"
WINDOW = "LanderPi - Grip v2"
ACTION_DIR = Path("/home/ubuntu/software/arm_pc/ActionGroups")
FAR_OBSERVE = "init"
OBSERVE = "navigation_pick_init"
SHOW_GRASP = "navigation_pick_debug"
GRASP = "navigation_pick"
GRIPPER_SERVICE = "/ros_robot_controller/bus_servo/get_state"
GRIPPER_ID = 10
GRIPPER_MOVE_SECONDS = 0.5
GRIPPER_SETTLE_SECONDS = 0.3
GRIPPER_READ_TIMEOUT = 1.0
GRIPPER_SAMPLE_INTERVAL = 0.09
GRIPPER_SAMPLES = 5
GRIPPER_STABLE_SPAN = 8  # All position thresholds below are servo pulses.
GRIPPER_EMPTY_TOLERANCE = 15  # Relative to measured empty closure, not the close command.
GRIPPER_OPEN_MARGIN = 10
GRIPPER_HELD_GAP = 25
GRIPPER_CHECK_STATES = ("empty reference", "checking grip")
RED_SATURATION_MIN = 145
RED_VALUE_MIN = 75
NOISE_KERNEL = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
NEAR_APPROACH_GAP = 16  # pixels, used only to scale approach motion
STRAIGHT_X_DEADBAND = 8
STEERING_RATE = radians(75)  # radians per second
FACTORY_RGB_INTRINSICS = (473.4507, 323.5512, 640)  # fx, cx, calibration width
LARGE_BEARING = radians(16)
ALIGNED_BEARING = radians(2)
MAX_WHEEL_ANGLE = radians(40)  # factory Ackermann driver limit
FORWARD_PRESTEER_ANGLE = radians(25)
TOP_EDGE_WHEEL_ANGLE = radians(15)
WHEELBASE = 0.145  # meters, from the LanderPi Ackermann driver
STEERING_CENTER_PULSE = 1500
STEERING_CENTER_SECONDS = 0.2
FRAME_PAUSE_AGE = 0.3
CAMERA_RECOVERY_TIMEOUT = 6.0
CAMERA_TOTAL_PAUSE_LIMIT = 18.0
CAMERA_RECOVERY_FRAMES = 3
CAMERA_RECOVERY_GAP = 0.6
CAMERA_REACQUIRE_AFTER = 0.6
APPROACH_SECONDS = 10.0
MIN_PROGRESS_PIXELS = 4
BOOST_AFTER_SECONDS = 0.9
STOP_AFTER_NO_PROGRESS = 2.2
CALIBRATION_WARMUP = 0.35
FAR_HANDOFF_ROW = 0.57
FAR_HANDOFF_WIDTH = 0.08
FAR_HANDOFF_BEARING = radians(10)
FAR_LOW_HANDOFF_BEARING = radians(30)
FAR_HANDOFF_STOP_SECONDS = 0.2
HANDOFF_REACQUIRE_SECONDS = 3.0
APPROACH_STATES = ("far approach", "approach", "reversing", "settling")
SEARCH_MISSING_SECONDS = 0.65
SEARCH_PAN_POSITIONS = tuple(range(900, 99, -100))  # left to right, inside the servo endpoints
SEARCH_SERVO_DEG_PER_PULSE = 0.24
SEARCH_MIN_LIFT_DEGREES = 6.0
SEARCH_LIFT_DEGREES = 25.0
SEARCH_RAISED_PITCH = -3.0
SEARCH_FRAME_COUNT = 3
SEARCH_DRIVE_SPEED = 0.055
SEARCH_STEP_DISTANCE = 0.20
SEARCH_CENTER_ANGLE = radians(7)
SEARCH_PAN_DEADBAND = radians(2)
SEARCH_HOME_ZONE = radians(23)
SEARCH_PAN_STEP = 34
SEARCH_PAN_SECONDS = 0.16
SEARCH_TRACK_LOST_SECONDS = 0.65
SEARCH_HOME_VERIFY_SECONDS = 1.2
ODOMETRY_MAX_AGE = 0.5
SETTLE_SECONDS = 0.5
SETTLE_FRAMES = 3
SETTLE_TIMEOUT = 4.0
SETTLE_FRAME_WINDOW = 1.4
SETTLE_FRAME_GAP = 0.75
GRASP_REGION_PERCENT = 40
SETTLE_EDGE_MARGIN = 5  # Repositioning margin only, outside the grasp region.
SETTLE_NUDGE_ATTEMPTS = 2
SETTLE_NUDGE_SECONDS = 0.38
SETTLE_NUDGE_OBSERVE_SECONDS = 0.25
SETTLE_NUDGE_BEARING = radians(9)
SETTLE_NUDGE_WHEEL_LIMIT = radians(15)
REVERSE_SPEED = 0.065  # m/s on a cleared test floor
REVERSE_REST_SECONDS = 0.25
REVERSE_MAX_ARC = 0.20
EDGE_REVERSE_DISTANCE = 0.07
BOTTOM_CLIP = 2
EDGE_FORWARD_SECONDS = 0.8
RETRY_TOTAL_SECONDS = 28.0
AUTO_RETRY_WAIT_SECONDS = 0.8
AUTO_RETRY_APPROACH_SECONDS = 12.0
TASK_TIMEOUT_SECONDS = 55.0
ARM_BASE_PRESETS = (-25, 0, 25)  # ID 1 pulse offsets, about 6 degrees per step
DEFAULT_GRASP_POINT = (300, 372)
DEFAULT_GRASP_IMAGE_SIZE = (640, 480)
CALIBRATION_FILE = Path.home() / ".landerpi_pick_calibration.json"
WRIST_DEGREES_PER_PULSE = 0.24
WRIST_TOLERANCE_DEGREES = 7
WRIST_MAX_CORRECTION_DEGREES = 20
WRIST_PREPOSITION_SECONDS = 0.4
FINE_APPROACH_SECONDS = 0.65
FINE_APPROACH_SPEED = 0.04


def find_red_block(frame, previous=None, recovering=False, require_dominant=False, far=False):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    # Red spans both ends of OpenCV's 0–179 hue range.
    lower_red = cv2.inRange(hsv, (0, RED_SATURATION_MIN, RED_VALUE_MIN), (10, 255, 255))
    upper_red = cv2.inRange(hsv, (170, RED_SATURATION_MIN, RED_VALUE_MIN), (179, 255, 255))
    mask = cv2.morphologyEx(cv2.bitwise_or(lower_red, upper_red), cv2.MORPH_OPEN, NOISE_KERNEL)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    height, width = frame.shape[:2]
    min_area = max(36, height * width * 0.00020) if far else max(70, height * width * 0.00065)
    best_detection = None
    best_score = float("-inf")
    second_score = float("-inf")
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_area:
            continue
        moments = cv2.moments(contour)
        center = (round(moments["m10"] / moments["m00"]), round(moments["m01"] / moments["m00"]))
        bounds = cv2.boundingRect(contour)
        score = area
        if previous is not None:
            previous_center, (_, _, previous_width, previous_height) = previous
            shift_squared = (center[0] - previous_center[0]) ** 2 + (center[1] - previous_center[1]) ** 2
            search_radius = max(28, 0.6 * max(previous_width, previous_height))
            if recovering:
                search_radius *= 1.7
            area_ratio = bounds[2] * bounds[3] / (previous_width * previous_height)
            regular_match = shift_squared <= search_radius ** 2 and 0.5 <= area_ratio <= 2.0
            if (not regular_match and not matches_side_clip(previous, bounds, width, height)
                    and not matches_bottom_clip(previous, bounds, height)):
                continue
            score = -shift_squared
        if score > best_score:
            second_score = best_score
            best_score = score
            best_detection = center, bounds
        elif score > second_score:
            second_score = score
    if require_dominant and best_score < 2 * second_score:
        return None
    return best_detection


def grasp_region(bounds):
    x, y, width, height = bounds
    inset = (100 - GRASP_REGION_PERCENT) / 200
    return (x + inset * width, y + inset * height,
            x + (1 - inset) * width, y + (1 - inset) * height)


def grasp_point_in_box(goal, bounds, margin=0):
    left, top, right, bottom = grasp_region(bounds)
    return left - margin <= goal[0] < right + margin and top - margin <= goal[1] < bottom + margin


def prefer_closer_alignment(detection, goal):
    center, (_, _, width, height) = detection
    return (abs(center[0] - goal[0]) <= max(8, 0.16 * width)
            and goal[1] - center[1] > max(8, 0.12 * height))


def decide_motion(detection, goal):
    if detection is None:
        return "target lost"
    center, bounds = detection
    if grasp_point_in_box(goal, bounds):
        return "aligned"
    left, top, right, bottom = grasp_region(bounds)
    if goal[1] < top or (goal[1] < bottom and not left <= goal[0] < right):
        return "needs room"

    side_error = abs(center[0] - goal[0])
    distance_error = goal[1] - center[1]
    # Leave more room to turn when the target is farther off the centerline.
    turn_gap = NEAR_APPROACH_GAP + min(38.0, 0.27 * side_error)
    if not left <= goal[0] < right and distance_error < turn_gap:
        return "needs room"
    return "forward"


def target_bearing(target_x, goal_x, image_width, intrinsics=FACTORY_RGB_INTRINSICS):
    """Positive bearing is left of the calibrated grasp ray."""
    focal_x, principal_x, calibrated_width = intrinsics
    scale = image_width / calibrated_width
    fx, cx = focal_x * scale, principal_x * scale
    return atan2(goal_x - cx, fx) - atan2(target_x - cx, fx)


def wrap_angle(angle):
    return atan2(sin(angle), cos(angle))


def raised_camera_pulse(joint2, joint3, joint4):
    pitch = 90.0 + SEARCH_SERVO_DEG_PER_PULSE * (joint2 + joint3 + joint4 - 1500.0)
    lift = max(SEARCH_MIN_LIFT_DEGREES, min(SEARCH_LIFT_DEGREES, SEARCH_RAISED_PITCH - pitch))
    return min(1000, round(joint4 + lift / SEARCH_SERVO_DEG_PER_PULSE))


def approach_command(center, goal, bearing, boost=False, *, fine=False):
    """Return the desired speed and wheel angle for the next Ackermann arc."""
    side_error = center[0] - goal[0]
    distance_error = goal[1] - center[1]
    # Turn earlier while there is room, then reduce the gain near the grasp point.
    strength = 0.0 if fine else max(0.0, min(1.0, (distance_error - 45.0) / 55.0))
    max_steering = radians(max(10.0, min(
        36.0 + 4.0 * strength,
        14.0 + 0.21 * distance_error + 7.0 * strength,
    )))
    angle = 0.0
    if abs(side_error) > STRAIGHT_X_DEADBAND:
        angle = max(-max_steering, min(max_steering, (2.25 + 1.15 * strength) * bearing))
    speed = min(0.06, 0.035 + 0.00025 * max(0, distance_error - NEAR_APPROACH_GAP))
    return speed + (0.015 if boost else 0.0), angle


def near_reverse_top(bounds):
    _, y, _, height = bounds
    return y <= max(16, 0.27 * height)


def near_reverse_image_edge(bounds, image_width, side_padding=0):
    x, _, width, _ = bounds
    side_margin = max(12, 0.25 * width) + side_padding
    return near_reverse_top(bounds) or x <= side_margin or x + width >= image_width - side_margin


def clipped_at_image_edge(bounds, image_width, image_height):
    x, y, width, height = bounds
    return (x <= 1 or y <= 1
            or x + width >= image_width - 1 or y + height >= image_height - 1)


def clipped_at_bottom(bounds, image_height):
    _, y, width, height = bounds
    return y > 1 and width >= 8 and height >= 6 and y + height >= image_height - 1


def matches_bottom_clip(previous, bounds, image_height):
    _, old_bounds = previous
    if not (clipped_at_bottom(old_bounds, image_height) or clipped_at_bottom(bounds, image_height)):
        return False
    x, y, width, height = bounds
    old_x, old_y, old_width, old_height = old_bounds
    return (
        min(y, old_y) > 1
        and max(image_height - y - height, image_height - old_y - old_height)
        <= max(32, 0.8 * max(height, old_height))
        and abs(x + width / 2 - old_x - old_width / 2) <= max(16, 0.45 * max(width, old_width))
        and 0.5 <= width / old_width <= 2.0
    )


def clipped_side(bounds, image_width, image_height):
    x, _, width, _ = bounds
    left, right = x <= 1, x + width >= image_width - 1
    if left == right or not side_clip_height_ok(bounds, image_height):
        return 0
    return -1 if left else 1


def side_clip_height_ok(bounds, image_height):
    _, y, width, height = bounds
    return not near_reverse_top(bounds) and y + height < image_height - 1 and width >= 6


def matches_side_clip(previous, bounds, image_width, image_height):
    _, previous_bounds = previous
    old_side = clipped_side(previous_bounds, image_width, image_height)
    side = clipped_side(bounds, image_width, image_height)
    if old_side == side == 0 or (old_side and side and old_side != side):
        return False
    x, y, width, height = bounds
    old_x, old_y, old_width, old_height = previous_bounds
    edge = old_side or side
    gap = x if edge < 0 else image_width - x - width
    old_gap = old_x if edge < 0 else image_width - old_x - old_width
    return (
        side_clip_height_ok(bounds, image_height) and side_clip_height_ok(previous_bounds, image_height)
        and max(gap, old_gap) <= max(28, 0.65 * max(old_width, width))
        and abs(y + height / 2 - old_y - old_height / 2) <= max(15, 0.45 * max(height, old_height))
        and 0.5 <= height / old_height <= 2.0
    )


def reverse_wheel_angle(bearing):
    # With negative speed the front wheels point opposite the desired chassis yaw.
    return max(-MAX_WHEEL_ANGLE, min(MAX_WHEEL_ANGLE, -2.9 * bearing))


def read_action_frames(path):
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as database:
        frames = database.execute("SELECT * FROM ActionGroup").fetchall()
    if not frames:
        raise ValueError("the action has no frames")
    # The factory player maps the sixth servo column to gripper ID 10.
    if any(len(frame) < 8 or frame[7] is None for frame in frames):
        raise ValueError("a frame is missing the gripper ID 10 position")
    return frames


def gripper_targets(frames):
    """The stock claw closes toward higher pulses and holds during the lift."""
    pulses = [int(frame[7]) for frame in frames]
    opened, closed = min(pulses), pulses[-1]
    if not (0 <= opened < closed <= 1000 and closed == max(pulses)
            and closed - opened > 2 * GRIPPER_HELD_GAP):
        raise ValueError("pick action does not finish holding the claw closed")
    return opened, closed


def grip_result(samples, empty, opened):
    """Only a stable return to the measured empty closure permits reopening."""
    if len(samples) != GRIPPER_SAMPLES or max(samples) - min(samples) > GRIPPER_STABLE_SPAN:
        return "uncertain"
    if all(abs(pulse - empty) <= GRIPPER_EMPTY_TOLERANCE for pulse in samples):
        return "empty"
    if opened + GRIPPER_OPEN_MARGIN < min(samples) and max(samples) <= empty - GRIPPER_HELD_GAP:
        return "held"
    return "uncertain"


def build_carry_arm_settings(frame):
    """Return servo ID 1–5 target pulses for the carry pose, never touching ID 10."""
    if frame is None or len(frame) < 8:
        raise ValueError("action frame is missing arm servo positions")
    settings = []
    for servo_id, index in ((1, 2), (2, 3), (3, 4), (4, 5), (5, 6)):
        value = frame[index]
        if value is None:
            raise ValueError(f"action frame is missing servo ID {servo_id} position")
        pulse = float(value)
        if not 0.0 <= pulse <= 1000.0:
            raise ValueError(f"servo ID {servo_id} pulse {pulse} is outside [0, 1000]")
        settings.append((servo_id, pulse))
    return tuple(settings)


def build_place_sequence_from_pick(frames):
    """Build a gentle place sequence from pick frames: lower closed, release at floor, lift open."""
    opened, closed = gripper_targets(frames)
    close_idx = next(
        (i for i, frame in enumerate(frames) if int(frame[7]) >= closed - GRIPPER_HELD_GAP),
        len(frames) - 1,
    )

    def _frame_settings(frame, gripper_pulse):
        arm = build_carry_arm_settings(frame)
        return arm + ((GRIPPER_ID, float(gripper_pulse)),)

    steps = []
    for frame in frames[: close_idx + 1]:
        duration_s = max(0.35, float(frame[1]) / 1000.0)
        steps.append((duration_s, _frame_settings(frame, closed)))

    steps.append((0.65, _frame_settings(frames[close_idx], opened)))

    lift_source = frames[close_idx + 1 :] if close_idx + 1 < len(frames) else list(reversed(frames[:close_idx]))
    for frame in lift_source:
        duration_s = max(0.35, float(frame[1]) / 1000.0)
        steps.append((duration_s, _frame_settings(frame, opened)))

    return tuple(steps)


class ArmActionPublisher:
    def __init__(self, publisher):
        self.publisher = publisher
        self.offsets = {}

    def publish(self, message):
        for position in message.position:
            if position.id in self.offsets:
                position.position = float(position.position + self.offsets[position.id])
        self.publisher.publish(message)


def validate_arm_offsets(frames, offsets):
    for servo, index in ((1, 2), (5, 6)):
        if servo in offsets and any(
            not 0 <= float(frame[index]) + offsets[servo] <= 1000 for frame in frames
        ):
            raise ValueError(f"ID {servo} offset exceeds the action's pulse range")


@lru_cache(maxsize=1)
def wrist_marker_detector():
    aruco = getattr(cv2, "aruco", None)
    if aruco is None:
        return None
    if hasattr(aruco, "getPredefinedDictionary"):
        dictionary = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)
    else:
        dictionary = aruco.Dictionary_get(aruco.DICT_4X4_50)
    if hasattr(aruco, "ArucoDetector"):
        return aruco.ArucoDetector(dictionary).detectMarkers
    return lambda image: aruco.detectMarkers(image, dictionary)


def wrist_marker_corners(frame, bounds):
    """Find the unique DICT_4X4_50 ID 0 in the detected red block's bounds."""
    detector = wrist_marker_detector()
    if detector is None or bounds is None:
        return None
    x, y, width, height = bounds
    height_limit, width_limit = frame.shape[:2]
    left, top = max(0, x - 3), max(0, y - 3)
    right, bottom = min(width_limit, x + width + 3), min(height_limit, y + height + 3)
    if right - left < 9 or bottom - top < 9:
        return None
    gray = cv2.cvtColor(frame[top:bottom, left:right], cv2.COLOR_BGR2GRAY)
    markers, ids, _ = detector(gray)
    if ids is None:
        return None
    matches = []
    for marker_corners, marker_id in zip(markers, ids.flatten()):
        if marker_id != 0:
            continue
        corners = np.asarray(marker_corners, dtype=np.float32).reshape(4, 2)
        corners = corners + np.array((left, top), dtype=np.float32)
        if not (
            np.isfinite(corners).all()
            and (corners[:, 0] >= x).all() and (corners[:, 0] < x + width).all()
            and (corners[:, 1] >= y).all() and (corners[:, 1] < y + height).all()
            and cv2.isContourConvex(corners) and cv2.contourArea(corners) >= 36
        ):
            continue
        matches.append(corners)
    return matches[0] if len(matches) == 1 else None


def wrist_yaw_degrees(reference, current):
    """Return clockwise yaw modulo 90 degrees for a square on the same plane."""
    if reference is None or current is None:
        return None
    reference = np.asarray(reference, dtype=np.float32)
    current = np.asarray(current, dtype=np.float32)
    for corners in (reference, current):
        if corners.shape != (4, 2) or not np.isfinite(corners).all() or not cv2.isContourConvex(corners):
            return None
    square = np.array(((0, 0), (1, 0), (1, 1), (0, 1)), dtype=np.float32)
    homography = cv2.getPerspectiveTransform(reference, square)
    points = cv2.perspectiveTransform(current[None, :, :], homography)[0]
    if not np.isfinite(points).all() or not cv2.isContourConvex(points):
        return None
    edges = np.roll(points, -1, axis=0) - points
    lengths = np.linalg.norm(edges, axis=1)
    if min(lengths) < 0.25 or max(lengths) / min(lengths) > 1.5:
        return None
    unit_edges = edges / lengths[:, None]
    adjacent_cosines = (unit_edges * np.roll(unit_edges, -1, axis=0)).sum(axis=1)
    if max(abs(adjacent_cosines)) > 0.30:
        return None
    x_axis = unit_edges[0] - unit_edges[2]
    angle = degrees(atan2(x_axis[1], x_axis[0]))
    return (angle + 45.0) % 90.0 - 45.0


class Demo(Node):
    def __init__(self, allow_reverse=True, wrist_sign=None, allow_search_advance=True):
        super().__init__("straight_pick_demo")
        self.bridge = CvBridge()
        self.drive = self.create_publisher(Twist, VELOCITY, 1)
        self.steering = self.create_publisher(SetPWMServoState, STEERING, 1)
        self.arm = self.create_publisher(ServosPosition, "/servo_controller", 1)
        self.arm_actions = ArmActionPublisher(self.arm)
        self.actions = ActionGroupController(self.arm_actions, str(ACTION_DIR))
        self.grip_client = (self.create_client(GetBusServoState, GRIPPER_SERVICE)
                            if GetBusServoState is not None else None)
        self.grip_future = None
        self.grip_samples = deque(maxlen=GRIPPER_SAMPLES)
        self.grip_empty = None
        self.grip_targets = None
        self.grip_restore = None
        self.grip_automatic = False
        self.grip_next_read = 0.0
        self.grip_read_deadline = 0.0
        self.grip_check_deadline = 0.0
        camera_qos = QoSProfile(depth=1, reliability=qos_profile_sensor_data.reliability)
        self.create_subscription(Image, IMAGE, self.on_image, camera_qos)
        self.create_subscription(CameraInfo, CAMERA_INFO, self.on_camera_info, camera_qos)
        self.create_subscription(Odometry, ODOMETRY, self.on_odometry, camera_qos)
        self.image_width = 640
        self.image_height = 480
        self.camera_intrinsics = FACTORY_RGB_INTRINSICS
        self.frame = None
        self.frame_at = 0.0
        self.previous_frame_at = 0.0
        self.camera_stamp = None
        self.processed_at = 0.0
        self.latest_detection = None
        self.tracked_detection = None
        self.state = "idle"
        self.observing = False
        self.arm_action = None
        self.pose_ready_at = 0.0
        self.far_handoff_count = 0
        self.far_handoff_at = None
        self.far_anchor = None
        self.handoff_near_deadline = None
        self.handoff_retried = False
        self.odom_at = 0.0
        self.odom_pose = None
        self.search_missing_at = None
        self.search_missing_frames = 0
        self.search_phase = None
        self.search_home = None
        self.search_raised_pulse = None
        self.search_pan = None
        self.search_pitch = None
        self.search_sweep = 0
        self.search_index = 0
        self.search_blank_frames = 0
        self.search_match_frames = 0
        self.search_candidate = None
        self.search_candidate_pan = None
        self.search_distance = 0.0
        self.search_origin = None
        self.search_command = None
        self.search_pan_motion = None
        self.search_centered = False
        self.search_tracking_gear = 0
        self.search_track_lost_at = None
        self.search_last_seen_pan = None
        self.search_recovery_positions = deque()
        self.search_restore_pose = None
        self.search_restore_at = None
        self.search_restore_width = 0
        self.search_restore_bottom = 0
        self.search_restore_failed = False
        self.allow_reverse = allow_reverse
        self.allow_search_advance = allow_search_advance
        self.auto_start_after_empty_ref = True
        self.wrist_sign = wrist_sign
        self.measured_calibration_points = self.load_calibration_points()
        self.calibration_references = {}
        self.apply_calibration_points()
        self.base_offset = 0
        self.settle_offset = 0
        self.fine_deadline = None
        self.samples = []
        self.calibrate_after = 0.0
        self.deadline = 0.0
        self.task_deadline = 0.0
        self.auto_retries = 0
        self.retry_not_before = 0.0
        self.camera_pause_at = None
        self.camera_pause_used = 0.0
        self.camera_recovery_count = 0
        self.camera_recovery_edge = 0
        self.camera_recovery_at = None
        self.recovery_candidate = None
        self.reverse_attempts = 0
        self.reverse_start_gap = 0.0
        self.reverse_start_bearing = 0.0
        self.reverse_start_distance = 0.0
        self.reverse_arc_limit = 0.0
        self.reverse_moving_at = None
        self.reverse_moving_seconds = 0.0
        self.reverse_attempt_counted = False
        self.reverse_edge_recovery = False
        self.reverse_clipped_edge = 0
        self.reverse_start_extent = 0
        self.reverse_stalls = 0
        self.forward_after_reverse_until = 0.0
        self.reverse_ended_at_edge = False
        self.settle_at = None
        self.settle_deadline = 0.0
        self.settle_outside_frames = 0
        self.settle_nudge_attempts = 0
        self.settle_nudge_until = None
        self.alignment_history = deque(maxlen=7)
        self.best_approach_error = None
        self.progress_at = 0.0
        self.wheels_centered = False
        self.steering_ready_at = 0.0
        self.steering_angle = 0.0
        self.steered_at = 0.0
        self.message = "D: show grasp point"

    def load_calibration_points(self):
        try:
            with CALIBRATION_FILE.open(encoding="utf-8") as handle:
                document = json.load(handle)
            if (not isinstance(document, dict) or document.get("version") != 1
                    or not isinstance(document.get("presets"), dict)):
                raise ValueError("invalid calibration file format")
        except FileNotFoundError:
            return {}
        except (OSError, ValueError) as error:
            self.get_logger().warning(f"Could not load {CALIBRATION_FILE}: {error}. Using the default grasp point.")
            return {}

        points = {}
        for offset in ARM_BASE_PRESETS:
            point = document["presets"].get(str(offset))
            if isinstance(point, list) and len(point) == 2 and all(
                type(axis) in (int, float) and 0 <= axis < 1 for axis in point
            ):
                points[offset] = tuple(point)
        return points

    def apply_calibration_points(self):
        default = tuple(pixel / size for pixel, size in zip(DEFAULT_GRASP_POINT, DEFAULT_GRASP_IMAGE_SIZE))
        positions = {0: default, **self.measured_calibration_points}
        scale = np.array((self.image_width, self.image_height), dtype=np.float32)
        self.calibrations = {}
        for offset, (x, y) in positions.items():
            point = (min(self.image_width - 1, round(x * self.image_width)),
                     min(self.image_height - 1, round(y * self.image_height)))
            reference = self.calibration_references.get(offset)
            self.calibrations[offset] = point, None if reference is None else reference * scale
        self.goal = self.calibrations[0][0]

    def calibration_source(self, offset):
        if offset in self.measured_calibration_points:
            return "measured"
        return "default" if offset == 0 else "uncalibrated"

    def save_calibration_point(self, offset, point, reference):
        self.measured_calibration_points[offset] = point[0] / self.image_width, point[1] / self.image_height
        self.calibration_references.pop(offset, None)
        if reference is not None:
            scale = np.array((self.image_width, self.image_height), dtype=np.float32)
            self.calibration_references[offset] = reference / scale
        self.apply_calibration_points()

        temporary = None
        try:
            with NamedTemporaryFile("w", encoding="utf-8", dir=CALIBRATION_FILE.parent,
                                    prefix=f"{CALIBRATION_FILE.name}.", delete=False) as handle:
                temporary = Path(handle.name)
                json.dump({"version": 1, "presets": self.measured_calibration_points}, handle)
                handle.write("\n")
            temporary.replace(CALIBRATION_FILE)
        except OSError as error:
            self.get_logger().warning(f"Could not save {CALIBRATION_FILE}: {error}. Calibration is active for this run.")
            if temporary is not None:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    pass
            return False
        return True

    def on_camera_info(self, message):
        if message.width > 0 and message.k[0] > 0:
            self.camera_intrinsics = (message.k[0], message.k[2], message.width)

    def on_odometry(self, message):
        pose = message.pose.pose
        self.odom_pose = (pose.position.x, pose.position.y)
        self.odom_at = time.monotonic()

    def on_image(self, message):
        stamp = (message.header.stamp.sec, message.header.stamp.nanosec)
        if stamp != (0, 0) and stamp == self.camera_stamp:
            return
        self.frame = self.bridge.imgmsg_to_cv2(message, "bgr8")
        height, width = self.frame.shape[:2]
        if (width, height) != (self.image_width, self.image_height):
            self.image_width, self.image_height = width, height
            self.apply_calibration_points()
            self.samples.clear()
        self.camera_stamp = stamp
        self.previous_frame_at = self.frame_at
        self.frame_at = time.monotonic()

    def stop(self):
        if self.search_command is not None:
            self.integrate_search_command(time.monotonic())
            self.search_command = None
        if self.reverse_moving_at is not None:
            self.reverse_moving_seconds += time.monotonic() - self.reverse_moving_at
            self.reverse_moving_at = None
        self.drive.publish(Twist())

    def bearing(self, center):
        return target_bearing(center[0], self.goal[0], self.image_width, self.camera_intrinsics)

    def reverse_distance(self, now):
        seconds = self.reverse_moving_seconds
        if self.reverse_moving_at is not None:
            seconds += now - self.reverse_moving_at
        return REVERSE_SPEED * seconds

    def center_wheels(self, now):
        if self.wheels_centered:
            return
        self.position_wheels(0.0, now)

    def position_wheels(self, angle, now):
        # The zero-yaw branch of the factory chassis driver leaves steering as-is.
        wheel = PWMServoState()
        wheel.id = [3]
        wheel.position = [round(STEERING_CENTER_PULSE + degrees(angle) * 500 / 90)]
        command = SetPWMServoState()
        command.state = [wheel]
        command.duration = STEERING_CENTER_SECONDS
        self.steering.publish(command)
        self.wheels_centered = angle == 0.0
        self.steering_angle = angle
        self.steered_at = now
        self.steering_ready_at = now + STEERING_CENTER_SECONDS

    def play(self, action, offsets=None):
        self.stop()
        self.observing = False
        self.arm_action = None
        self.arm_actions.offsets = offsets or {}
        try:
            self.actions.run_action(action)
        finally:
            self.arm_actions.offsets = {}
        self.observing = action == OBSERVE
        self.arm_action = action
        self.frame_at = 0.0  # Wait for a new frame after moving the arm.
        self.latest_detection = None
        self.tracked_detection = None
        self.pose_ready_at = time.monotonic() + CALIBRATION_WARMUP

    def abort(self, reason):
        self.cancel_grip_read()
        self.stop()
        now = time.monotonic()
        self.center_wheels(now)
        if self.state == "search" and self.search_home is not None:
            self.set_search_camera(now, *self.search_home)
        self.search_phase = None
        if self.state == "settling":
            self.cancel_settle_nudge(now)
        self.state = "idle"
        self.camera_pause_at = None
        self.retry_not_before = 0.0
        self.handoff_near_deadline = None
        self.message = reason
        self.get_logger().info(reason)

    def begin_approach(self, now, attempt_seconds):
        self.stop()
        if self.state == "settling":
            self.cancel_settle_nudge(now)
        self.state = "far approach" if self.arm_action == FAR_OBSERVE else "approach"
        self.deadline = now + attempt_seconds
        self.reverse_stalls = 0
        self.forward_after_reverse_until = 0.0
        self.reverse_ended_at_edge = False
        self.settle_nudge_attempts = 0
        self.fine_deadline = None
        self.search_missing_at = None
        self.search_missing_frames = 0
        self.begin_camera_pause(now)
        self.center_wheels(now)

    def retry_approach(self, reason):
        now = time.monotonic()
        if self.camera_pause_at is not None:
            self.camera_pause_used += now - self.camera_pause_at
        if (now + AUTO_RETRY_WAIT_SECONDS >= self.task_deadline
                or self.camera_pause_used >= CAMERA_TOTAL_PAUSE_LIMIT):
            self.abort(f"Stopped: {reason}. Auto retry unavailable. G: start a new run.")
            return
        self.auto_retries += 1
        self.begin_approach(now, AUTO_RETRY_APPROACH_SECONDS)
        self.retry_not_before = now + AUTO_RETRY_WAIT_SECONDS
        self.message = f"Auto retry {self.auto_retries}. Waiting for fresh images. X: stop"
        self.get_logger().info(f"{self.message} Reason: {reason}.")

    def near_target_in_view(self, detection):
        if detection is None:
            return False
        center, bounds = detection
        return (not clipped_at_image_edge(bounds, self.image_width, self.image_height)
                and bounds[2] >= 0.09 * self.image_width
                and center[1] >= 0.50 * self.image_height)

    def far_guide(self):
        _, cx, calibrated_width = self.camera_intrinsics
        return round(cx * self.image_width / calibrated_width), round(0.93 * self.image_height)

    def update_far_approach(self, now, detection):
        center, bounds = detection
        _, y, width, height = bounds
        aim = self.far_guide()
        bearing = target_bearing(center[0], aim[0], self.image_width, self.camera_intrinsics)
        handoff_width = FAR_HANDOFF_WIDTH * (1.28 if self.handoff_retried else 1.0)
        low_in_view = y + height >= 0.90 * self.image_height
        ready = (
            abs(bearing) <= FAR_HANDOFF_BEARING
            and width >= handoff_width * self.image_width
            and center[1] >= FAR_HANDOFF_ROW * self.image_height
        ) or (low_in_view and abs(bearing) <= (
            2 * FAR_HANDOFF_BEARING if self.handoff_retried else FAR_LOW_HANDOFF_BEARING
        ))
        if ready:
            self.stop()
            self.center_wheels(now)
            if self.far_handoff_at is None:
                self.far_handoff_at = now
            self.far_handoff_count += 1
            frames = min(self.far_handoff_count, CAMERA_RECOVERY_FRAMES)
            self.message = f"Far view: confirming handoff {frames}/{CAMERA_RECOVERY_FRAMES}."
            if (self.far_handoff_count >= CAMERA_RECOVERY_FRAMES
                    and now - self.far_handoff_at >= FAR_HANDOFF_STOP_SECONDS
                    and now >= self.steering_ready_at):
                self.far_anchor = detection
                self.switch_approach_view(OBSERVE)
            return

        self.far_handoff_count = 0
        self.far_handoff_at = None
        if low_in_view:
            self.abort("Stopped: target is too low and off-center in the far view.")
            return
        self.drive_forward(now, center, aim=aim)

    def switch_approach_view(self, action):
        if self.camera_pause_at is not None:
            self.camera_pause_used += time.monotonic() - self.camera_pause_at
        self.play(action)
        now = time.monotonic()
        self.state = "far approach" if action == FAR_OBSERVE else "approach"
        self.begin_camera_pause(now)
        if action == OBSERVE:
            self.handoff_near_deadline = self.pose_ready_at + HANDOFF_REACQUIRE_SECONDS
            self.message = "Grasp view. Rechecking the red block before moving."
        else:
            self.tracked_detection = self.far_anchor
            self.handoff_near_deadline = None
            self.message = "Far view restored. Rechecking the red block."
        self.get_logger().info(self.message)

    def maybe_start_search(self, now, new_frame, detection):
        if detection is not None:
            self.search_missing_at = None
            self.search_missing_frames = 0
            return False
        if not new_frame or now - self.frame_at > FRAME_PAUSE_AGE:
            return False
        if (self.search_missing_at is None
                or self.frame_at - self.previous_frame_at > SETTLE_FRAME_GAP):
            self.search_missing_at = now
            self.search_missing_frames = 0
        self.search_missing_frames += 1
        if (self.search_missing_frames < SEARCH_FRAME_COUNT
                or now - self.search_missing_at < SEARCH_MISSING_SECONDS):
            return False

        self.start_search(FAR_OBSERVE)
        return True

    def start_search(self, view):
        """Use the actual observation pose as the pan/tilt origin for this sweep."""
        self.stop()
        self.center_wheels(time.monotonic())
        try:
            frame = read_action_frames(ACTION_DIR / f"{view}.d6a")[-1]
            pan, joint2, joint3, pitch = map(float, frame[2:6])
            if not all(0 <= pulse <= 1000 for pulse in (pan, joint2, joint3, pitch)):
                raise ValueError("observation pose is outside the servo pulse range")
            if self.arm_action != view:
                self.play(view)
        except (sqlite3.Error, TypeError, ValueError) as error:
            self.abort(f"Cannot search: {error}.")
            return
        now = time.monotonic()
        self.search_home = (round(pan), round(pitch))
        self.search_pan, self.search_pitch = self.search_home
        self.search_pan_motion = None
        self.state = "search"
        self.camera_pause_at = None
        if view == OBSERVE:
            self.search_phase = "near center"
            self.set_search_camera(now, *self.search_home)
            self.message = "Retry: checking the floor under the claw first. X: stop"
            self.get_logger().info(self.message)
            return
        self.search_raised_pulse = raised_camera_pulse(joint2, joint3, pitch)
        self.start_search_sweep(now, level=0)
        self.get_logger().info(
            f"Search started. Factory ID 1/4 {self.search_home}; raised ID 4 {self.search_raised_pulse}."
        )

    def set_search_camera(self, now, pan, pitch, speed_scale=1.0):
        pan_start = self.search_pan_at(now)
        if (pan, pitch) != (round(pan_start), self.search_pitch):
            scale = max(0.2, min(1.0, float(speed_scale)))
            travel = max(abs(pan - pan_start), abs(pitch - self.search_pitch))
            duration = max(0.25 / scale, travel * SEARCH_SERVO_DEG_PER_PULSE / (120.0 * scale))
            settle = 0.15 / scale
            self.publish_arm_servos(((1, pan), (4, pitch)), duration)
            self.search_pan, self.search_pitch = pan, pitch
            self.search_pan_motion = (now, now + duration, pan_start)
            self.pose_ready_at = now + duration + settle
        self.latest_detection = None
        self.search_candidate = None
        self.search_candidate_pan = None
        self.search_blank_frames = 0
        self.search_match_frames = 0

    def publish_arm_servos(self, settings, duration):
        positions = []
        for servo_id, pulse in settings:
            servo = ServoPosition()
            servo.id = servo_id
            servo.position = float(pulse)
            positions.append(servo)
        command = ServosPosition()
        command.position_unit = "pulse"
        command.duration = duration
        command.position = positions
        self.arm.publish(command)

    def search_pan_at(self, when):
        if self.search_pan_motion is None:
            return self.search_pan
        started, ends, initial = self.search_pan_motion
        fraction = max(0.0, min(1.0, (when - started) / (ends - started)))
        return initial + fraction * (self.search_pan - initial)

    def move_tracking_pan(self, now, pan):
        if self.search_pan == pan or (self.search_pan_motion is not None and now < self.search_pan_motion[1]):
            return
        initial = self.search_pan_at(now)
        self.publish_arm_servos(((1, pan),), SEARCH_PAN_SECONDS)
        self.search_pan = pan
        self.search_pan_motion = (now, now + SEARCH_PAN_SECONDS, initial)

    def start_search_sweep(self, now, level):
        self.stop()
        self.center_wheels(now)
        self.search_phase = "sweep"
        self.search_sweep = level
        self.search_index = 0
        self.set_search_camera(now, SEARCH_PAN_POSITIONS[0], self.search_scan_pitch())

    def search_scan_pitch(self):
        return self.search_raised_pulse if self.search_sweep else self.search_home[1]

    def search_next_angle(self, now):
        self.search_index += 1
        if self.search_index < len(SEARCH_PAN_POSITIONS):
            self.set_search_camera(now, SEARCH_PAN_POSITIONS[self.search_index], self.search_scan_pitch())
        elif self.observing:
            self.search_phase = "near return"
            self.set_search_camera(now, *self.search_home)
            self.message = "Retry: returning to center before the normal far search."
        elif self.search_sweep == 0:
            self.search_phase = "raise"
            self.set_search_camera(now, *self.search_home)
            self.message = "Search: restoring factory view before raising the camera."
        else:
            if not self.allow_search_advance:
                self.abort("Search complete without target (blind advance disabled).")
                return
            self.begin_search_drive(now)
            self.set_search_camera(now, *self.search_home)
            self.message = "Search: both sweeps complete. Preparing to advance 20 cm."

    def begin_search_drive(self, now):
        self.stop()
        self.center_wheels(now)
        self.search_phase = "advance"
        self.search_distance = 0.0
        self.search_origin = self.fresh_odometry(now)

    def fresh_odometry(self, now):
        return self.odom_pose if now - self.odom_at <= ODOMETRY_MAX_AGE else None

    def integrate_search_command(self, now):
        previous, speed = self.search_command
        duration = max(0.0, now - previous)
        self.search_distance += speed * duration
        self.search_command = now, speed

    def steer_search_chassis(self, now, new_frame):
        if self.search_command is not None:
            self.integrate_search_command(now)
        distance = self.search_distance
        pose = self.fresh_odometry(now)
        if self.search_origin is not None and pose is not None:
            x, y = self.search_origin
            distance = max(distance, hypot(pose[0] - x, pose[1] - y))
        if distance >= SEARCH_STEP_DISTANCE:
            self.start_search_sweep(now, level=0)
            return
        self.message = f"Search: advancing {distance * 100:.0f}/{SEARCH_STEP_DISTANCE * 100:.0f} cm. X: stop"
        if not new_frame or now < self.steering_ready_at:
            return
        velocity = self.steer_and_drive(now, SEARCH_DRIVE_SPEED, 0.0)
        if velocity is not None:
            self.search_command = now, velocity.linear.x

    def search_target_found(self, now, detection):
        if self.search_phase in ("sweep", "raise", "reacquire"):
            if self.search_phase != "reacquire":
                self.search_restore_failed = False
            self.search_phase = "track"
            self.search_centered = False
            self.search_tracking_gear = 0
            self.search_track_lost_at = None
            self.search_candidate = detection
            self.search_candidate_pan = self.search_pan_at(self.frame_at)
            self.search_last_seen_pan = self.search_candidate_pan
            self.message = "Target found. Centering the red block before driving."
            self.get_logger().info(self.message)
            return

        self.start_auto_approach(detection)

    def begin_local_reacquire(self, now):
        self.center_wheels(now)
        anchor = round(self.search_last_seen_pan)
        self.search_recovery_positions = deque(dict.fromkeys(
            max(SEARCH_PAN_POSITIONS[-1], min(SEARCH_PAN_POSITIONS[0], anchor + offset))
            for offset in (0, -60, 60, -120, 120)
        ))
        self.search_phase = "reacquire"
        self.next_local_reacquire(now)

    def next_local_reacquire(self, now):
        if self.search_recovery_positions:
            self.set_search_camera(now, self.search_recovery_positions.popleft(), self.search_pitch)
            self.message = "Tracking lost. Searching around the last target direction."
        else:
            self.start_search_sweep(now, level=0)

    def track_search_target(self, now, detection):
        clipped = detection is not None and clipped_at_image_edge(
            detection[1], self.image_width, self.image_height,
        )
        side = clipped_side(detection[1], self.image_width, self.image_height) if clipped else 0
        if detection is None or (clipped and not side):
            self.stop()
            self.search_tracking_gear = 0
            if self.search_track_lost_at is None:
                self.search_track_lost_at = now
            if now - self.search_track_lost_at >= SEARCH_TRACK_LOST_SECONDS:
                self.begin_local_reacquire(now)
            else:
                self.message = "Tracking paused. Holding the last target direction."
            return

        self.search_track_lost_at = None
        center, bounds = detection
        _, y, width, height = bounds
        bottom = y + height
        pan = self.search_pan_at(self.frame_at)
        self.search_candidate = detection
        self.search_candidate_pan = pan
        self.search_last_seen_pan = pan
        pan_offset = radians((pan - self.search_home[0]) * SEARCH_SERVO_DEG_PER_PULSE)
        aim = self.goal if self.observing else self.far_guide()
        image_bearing = target_bearing(center[0], aim[0], self.image_width, self.camera_intrinsics)
        bearing = wrap_angle(pan_offset + image_bearing)
        centered = not clipped and abs(image_bearing) <= SEARCH_CENTER_ANGLE
        pan_step = round(0.8 * degrees(image_bearing) / SEARCH_SERVO_DEG_PER_PULSE)
        pan_step = max(-SEARCH_PAN_STEP, min(SEARCH_PAN_STEP, pan_step))
        minimum, maximum = SEARCH_PAN_POSITIONS[-1], SEARCH_PAN_POSITIONS[0]
        pan_target = max(minimum, min(maximum, round(pan) + pan_step))
        at_limit = (pan >= maximum - 1 and image_bearing > 0) or (
            pan <= minimum + 1 and image_bearing < 0
        )
        pan_is_moving = self.search_pan_motion is not None and self.frame_at < self.search_pan_motion[1]
        if not self.search_centered and (pan_is_moving or not (centered or at_limit)):
            self.stop()
            self.move_tracking_pan(now, pan_target)
            self.message = "Tracking: centering the target with the arm."
            return
        self.search_centered = True

        view_changed = (not self.search_restore_failed
                        or abs(width - self.search_restore_width) >= max(5, 0.14 * self.search_restore_width)
                        or abs(bottom - self.search_restore_bottom) >= 0.055 * self.image_height)
        if (centered and not pan_is_moving and view_changed
                and abs(pan_offset) <= SEARCH_HOME_ZONE and abs(bearing) <= SEARCH_HOME_ZONE):
            self.stop()
            self.center_wheels(now)
            self.search_restore_pose = (round(pan), self.search_pitch)
            self.search_restore_width = width
            self.search_restore_bottom = bottom
            self.search_phase = "verify home"
            self.set_search_camera(now, *self.search_home)
            self.search_restore_at = max(now, self.pose_ready_at)
            self.message = "Tracking: arm returning to center. Checking the target."
            return

        if abs(image_bearing) > SEARCH_PAN_DEADBAND and not at_limit:
            self.move_tracking_pan(now, pan_target)
        near = bottom >= 0.89 * self.image_height or width >= 0.20 * self.image_width
        if self.search_tracking_gear < 0:
            near = bottom >= 0.81 * self.image_height or width >= 0.16 * self.image_width
        if self.observing and bottom >= self.goal[1]:
            near = True
        if near and not self.allow_reverse:
            self.stop()
            self.message = "Tracking: target close to the car. Reverse is OFF."
            return
        gear = -1 if near else 1
        if gear < 0:
            angle = reverse_wheel_angle(bearing)
        else:
            angle = max(-MAX_WHEEL_ANGLE, min(MAX_WHEEL_ANGLE, 3.4 * bearing))
        if abs(bearing) <= ALIGNED_BEARING:
            angle = 0.0
        if gear != self.search_tracking_gear:
            self.stop()
            self.position_wheels(angle, now)
            self.steering_ready_at = max(self.steering_ready_at, now + REVERSE_REST_SECONDS)
            self.search_tracking_gear = gear
        elif now >= self.steering_ready_at:
            speed = -REVERSE_SPEED if near else SEARCH_DRIVE_SPEED
            self.steer_and_drive(now, speed, angle)
        motion = "reversing for room" if near else "steering toward target"
        self.message = f"Tracking: {motion}. Arm {degrees(pan_offset):+.0f} deg. X: stop"

    def update_search(self, now, new_frame, detection):
        if now < self.pose_ready_at:
            self.stop()
            return
        if now - self.frame_at > FRAME_PAUSE_AGE:
            self.stop()
            self.search_tracking_gear = 0
            self.message = "Search paused: waiting for live camera images. X: stop"
            return
        if self.search_phase == "track":
            if new_frame:
                self.track_search_target(now, detection)
            return
        if not new_frame and self.search_match_frames:
            return
        if new_frame:
            if self.frame_at - self.previous_frame_at > SETTLE_FRAME_GAP:
                self.search_blank_frames = 0
                self.search_match_frames = 0
                self.search_candidate = None
            if detection is not None and self.can_track_search_box(detection[1]):
                self.stop()
                self.search_candidate = detection
                self.search_match_frames += 1
                self.search_blank_frames = 0
                if self.search_match_frames >= SEARCH_FRAME_COUNT:
                    self.search_target_found(now, detection)
                else:
                    self.message = f"Search: confirming red block {self.search_match_frames}/{SEARCH_FRAME_COUNT}."
                return
            self.search_match_frames = 0
            self.search_candidate = None

        if self.search_phase in ("near center", "near return", "sweep"):
            if self.search_phase == "sweep":
                level = "floor" if self.observing else f"sweep {self.search_sweep + 1}/2"
                self.message = f"Search: {level}, view {self.search_index + 1}. X: stop"
            if new_frame:
                self.search_blank_frames += 1
                if self.search_blank_frames >= SEARCH_FRAME_COUNT:
                    if self.search_phase == "near center":
                        self.start_search_sweep(now, level=0)
                    elif self.search_phase == "near return":
                        self.restore_far_search()
                    else:
                        self.search_next_angle(now)
        elif self.search_phase == "raise":
            if new_frame:
                self.start_search_sweep(now, level=1)
        elif self.search_phase == "reacquire":
            if new_frame:
                self.search_blank_frames += 1
                if self.search_blank_frames >= SEARCH_FRAME_COUNT:
                    self.next_local_reacquire(now)
        elif self.search_phase == "verify home":
            if new_frame and now - self.search_restore_at >= SEARCH_HOME_VERIFY_SECONDS:
                self.search_phase = "track"
                self.search_centered = False
                self.search_tracking_gear = 0
                self.search_track_lost_at = None
                self.search_restore_failed = True
                self.set_search_camera(now, *self.search_restore_pose)
                self.message = "Target not visible at home. Restoring the tracking view."
        else:
            self.steer_search_chassis(now, new_frame)

    def can_track_search_box(self, bounds):
        if not clipped_at_image_edge(bounds, self.image_width, self.image_height):
            return True
        # A dropped block can be partly below the camera. Only the centered
        # grasp view can hand it directly to the regular edge recovery logic.
        if not (self.observing and self.allow_reverse
                and self.search_phase in ("near center", "near return", "verify home")):
            return False
        return clipped_at_bottom(bounds, self.image_height) or bool(
            clipped_side(bounds, self.image_width, self.image_height)
        )

    def position_wrist(self, offset):
        observation = read_action_frames(ACTION_DIR / f"{OBSERVE}.d6a")[-1]
        validate_arm_offsets([observation], {5: offset})
        wrist = ServoPosition()
        wrist.id = 5
        wrist.position = float(observation[6]) + offset
        command = ServosPosition()
        command.position_unit = "pulse"
        command.duration = WRIST_PREPOSITION_SECONDS
        command.position = [wrist]
        self.arm.publish(command)

    def on_key(self, key):
        if key == ord("x"):
            self.abort("Stopped. G: retry    D: recalibrate")
            return
        if self.state in APPROACH_STATES + GRIPPER_CHECK_STATES + ("search", "calibrate", "manual grasp"):
            return
        if key == ord("b") and self.state == "idle":
            self.allow_reverse = not self.allow_reverse
            self.message = "Auto reverse ON. G: start" if self.allow_reverse else "Auto reverse OFF. G: start"
            self.get_logger().info(self.message)
        elif key in (ord("1"), ord("2"), ord("3")) and self.state in ("idle", "grasped"):
            self.base_offset = ARM_BASE_PRESETS[key - ord("1")]
            self.message = f"Base {chr(key)} selected. D: show claw position"
        elif key == ord("d"):
            offsets = {1: self.base_offset} if self.base_offset else {}
            try:
                if offsets:
                    validate_arm_offsets(read_action_frames(ACTION_DIR / f"{SHOW_GRASP}.d6a"), offsets)
                self.play(SHOW_GRASP, offsets)
            except (sqlite3.Error, TypeError, ValueError) as error:
                self.abort(f"Grasp preview error: {error}")
                return
            self.state = "grasp position"
            preset = ARM_BASE_PRESETS.index(self.base_offset) + 1
            self.message = f"Base {preset}: put block under open claw. C: save"
        elif key == ord("c") and self.state == "grasp position":
            self.play(OBSERVE)
            self.samples.clear()
            self.state = "calibrate"
            now = time.monotonic()
            self.calibrate_after = now + CALIBRATION_WARMUP
            self.deadline = now + 5.0
            self.message = "Measuring the grasp pixel"
        elif key == ord("r"):
            self.play(FAR_OBSERVE)
            self.state = "idle"
            self.message = "Far view. G: approach and grab   D: calibrate"
        elif (key == ord("t") and self.state == "idle" and self.wrist_sign is not None
              and self.arm_action in (FAR_OBSERVE, OBSERVE)):
            self.stop()
            try:
                if not self.observing:
                    self.play(OBSERVE)
                self.position_wrist(40)
            except (sqlite3.Error, TypeError, ValueError) as error:
                self.abort(f"Wrist direction test unavailable: {error}")
                return
            self.observing = False
            self.arm_action = None
            self.message = "Wrist direction test: ID 5 +40 pulses. R: reset"
        elif key == ord("g") and self.wrist_sign is not None and self.calibrations[0][1] is None:
            self.message = "Wrist mode needs a tagged D/C calibration before G."
        elif key == ord("g") and self.state in ("missed", "grip uncertain"):
            self.start_search(OBSERVE)
        elif key in (ord("p"), ord("g")) and self.arm_action not in (FAR_OBSERVE, OBSERVE):
            self.message = "R: return to the observation pose first."
        elif key == ord("p") and self.state == "idle" and self.base_offset in self.calibrations:
            self.stop()
            if not self.observing:
                self.play(OBSERVE)
            self.prepare_pick(automatic=False)
        elif key == ord("g") and self.state == "idle" and self.goal is not None:
            now = time.monotonic()
            latest = self.latest_detection if now - self.processed_at <= FRAME_PAUSE_AGE else None
            if self.observing and not self.near_target_in_view(latest):
                self.play(FAR_OBSERVE)
            self.prepare_pick(automatic=True)

    def restore_far_search(self):
        try:
            self.play(FAR_OBSERVE)
        except (sqlite3.Error, TypeError, ValueError) as error:
            self.abort(f"Cannot restore far view: {error}")
            return
        self.get_logger().info("No red block in the floor sweep. Resuming the normal far search.")
        self.start_auto_approach(None)

    def start_auto_approach(self, detection):
        now = time.monotonic()
        self.search_phase = None
        self.search_candidate = None
        self.task_deadline = now + TASK_TIMEOUT_SECONDS
        self.auto_retries = 0
        self.retry_not_before = 0.0
        self.camera_pause_used = 0.0
        self.reverse_attempts = 0
        self.reverse_moving_seconds = 0.0
        self.tracked_detection = detection
        self.far_anchor = None
        self.handoff_near_deadline = None
        self.handoff_retried = False
        self.wheels_centered = False
        self.begin_approach(now, RETRY_TOTAL_SECONDS if self.allow_reverse else APPROACH_SECONDS)
        self.message = "G armed. Waiting for a fresh camera frame. X: stop"
        mode = "ON" if self.allow_reverse else "OFF"
        self.get_logger().info(f"Automatic grasp started at {self.goal}. Auto reverse: {mode}.")

    def prepare_pick(self, automatic):
        self.grip_automatic = automatic
        if self.grip_empty is not None:
            self.start_pick()
            return
        if self.grip_client is None or not self.grip_client.service_is_ready():
            self.get_logger().warning(f"{GRIPPER_SERVICE} unavailable. Single pick, check the claw manually.")
            self.start_pick()
            return

        # The observation pose holds the empty claw above the floor. Measure its
        # actual stop once per session, using the same closing pulse as the pick.
        try:
            self.grip_targets = gripper_targets(read_action_frames(ACTION_DIR / f"{GRASP}.d6a"))
            observation = read_action_frames(ACTION_DIR / f"{self.arm_action}.d6a")[-1]
            self.grip_restore = int(observation[7])
            if not 0 <= self.grip_restore <= 1000:
                raise ValueError("invalid observation claw pulse")
        except (sqlite3.Error, TypeError, ValueError) as error:
            self.get_logger().warning(f"Claw verification unavailable: {error}. Single pick only.")
            self.start_pick()
            return
        self.stop()
        self.publish_arm_servos(((GRIPPER_ID, self.grip_targets[1]),), GRIPPER_MOVE_SECONDS)
        self.begin_grip_read("empty reference", GRIPPER_MOVE_SECONDS)

    def start_pick(self):
        now = time.monotonic()
        if self.grip_automatic:
            latest = self.latest_detection if now - self.processed_at <= FRAME_PAUSE_AGE else None
            self.start_auto_approach(latest)
        else:
            self.state = "manual grasp"
            self.settle_at = max(now, self.pose_ready_at)
            self.center_wheels(now)
            self.message = "P: stationary grasp test. X: cancel"

    def begin_grip_read(self, state, motion_seconds=0.0):
        self.state = state
        self.grip_samples.clear()
        self.grip_next_read = time.monotonic() + motion_seconds + GRIPPER_SETTLE_SECONDS
        self.grip_check_deadline = self.grip_next_read + 3.0
        self.message = ("Measuring empty claw. X: cancel" if state == "empty reference"
                        else "Checking grip after lift. X: cancel")
        self.get_logger().info(self.message)

    def cancel_grip_read(self):
        if self.grip_future is not None:
            self.grip_future.cancel()
            self.grip_future = None

    def update_grip_read(self, now):
        # spin_once services this future alongside the camera and stop key.
        if now < self.grip_next_read:
            return
        if now >= self.grip_check_deadline:
            self.get_logger().warning(f"ID 10 {self.state}: last samples={list(self.grip_samples)}")
            self.abort("Claw position unstable. Check claw and controller. R: reset")
            return
        try:
            if self.grip_future is None:
                if not self.grip_client.service_is_ready():
                    self.abort("Claw feedback unavailable. Check the claw. R: reset")
                    return
                cmd = GetBusServoCmd(id=GRIPPER_ID, get_position=1)
                self.grip_future = self.grip_client.call_async(GetBusServoState.Request(cmd=[cmd]))
                self.grip_read_deadline = now + GRIPPER_READ_TIMEOUT
                return
            if not self.grip_future.done():
                if now >= self.grip_read_deadline:
                    self.abort("ID 10 read timed out. Check controller before restarting.")
                return
            reply = self.grip_future.result()
            self.grip_future = None
            # The driver can set success=True with an empty position array.
            positions = reply.state[0].position if reply.success and len(reply.state) == 1 else ()
        except (AttributeError, RuntimeError, ValueError, TypeError) as error:
            self.abort(f"Claw feedback failed: {error}. Check the claw.")
            return
        if len(positions) != 1 or not 0 < positions[0] < 1000:
            self.abort("Invalid ID 10 position. Check the claw. R: reset")
            return
        self.grip_samples.append(int(positions[0]))
        self.grip_next_read = now + GRIPPER_SAMPLE_INTERVAL
        if len(self.grip_samples) < GRIPPER_SAMPLES:
            return
        if max(self.grip_samples) - min(self.grip_samples) > GRIPPER_STABLE_SPAN:
            return
        self.finish_grip_read()

    def finish_grip_read(self):
        pulse = median(self.grip_samples)
        opened, closed = self.grip_targets
        self.get_logger().info(
            f"ID 10 {self.state}: {list(self.grip_samples)}, median={pulse}, close command={closed}."
        )
        if self.state == "empty reference":
            if abs(pulse - closed) > min(50, (closed - opened) * 0.2):
                self.abort("Empty claw did not close as expected. Clear the claw and press R.")
                return
            self.grip_empty = pulse
            if self.grip_restore != closed:
                self.publish_arm_servos(((GRIPPER_ID, self.grip_restore),), GRIPPER_MOVE_SECONDS)
            self.pose_ready_at = time.monotonic() + GRIPPER_MOVE_SECONDS + CALIBRATION_WARMUP
            self.latest_detection = None
            if self.auto_start_after_empty_ref:
                self.start_pick()
            else:
                self.state = "idle"
                self.auto_start_after_empty_ref = True
                self.message = "Empty claw reference recorded."
                self.get_logger().info(self.message)
            return

        result = grip_result(self.grip_samples, self.grip_empty, opened)
        detail = f"ID 10={pulse} ref={self.grip_empty} diff={pulse - self.grip_empty:+d}"
        if result == "held":
            self.state = "grasped"
            self.message = f"Grip detected. Holding. {detail}. R: reset"
        elif result == "empty":
            if self.grip_automatic:
                self.get_logger().info(f"Empty grasp. {detail}. Retrying in grasp view.")
                self.start_search(OBSERVE)
                return
            self.state = "missed"
            self.message = f"P: empty grasp. {detail}. G: retry"
        else:
            self.state = "grip uncertain"
            self.message = f"Grip uncertain. {detail}. G only if empty."
        self.get_logger().info(self.message)

    def begin_camera_pause(self, now):
        self.camera_pause_at = now
        self.reset_camera_confirmation()
        self.best_approach_error = None
        self.far_handoff_count = 0
        self.far_handoff_at = None
        if self.state == "settling":
            self.cancel_settle_nudge(now)
        else:
            self.alignment_history.clear()

    def reset_camera_confirmation(self):
        self.camera_recovery_count = 0
        self.camera_recovery_edge = 0
        self.camera_recovery_at = None
        self.recovery_candidate = None

    def detect_target(self):
        if self.state == "search":
            candidate = self.search_candidate
            tracking = self.search_phase == "track"
            if tracking and candidate is not None and self.search_candidate_pan is not None:
                (u, v), (x, y, width, height) = candidate
                fx, cx, calibrated_width = self.camera_intrinsics
                scale = self.image_width / calibrated_width
                fx, cx = fx * scale, cx * scale
                pan_change = radians(
                    (self.search_pan_at(self.frame_at) - self.search_candidate_pan) * SEARCH_SERVO_DEG_PER_PULSE
                )
                predicted = cx + fx * tan(atan2(u - cx, fx) + pan_change)
                shift = round(predicted - u)
                candidate = (u + shift, v), (x + shift, y, width, height)
            return find_red_block(self.frame, candidate, far=not self.observing, recovering=tracking,
                                  require_dominant=candidate is None)
        far = self.arm_action == FAR_OBSERVE
        if self.state not in APPROACH_STATES:
            return find_red_block(self.frame, far=far)
        if self.camera_pause_at is None:
            return find_red_block(self.frame, self.tracked_detection, far=far)

        if self.camera_recovery_at is not None and self.frame_at - self.camera_recovery_at > CAMERA_RECOVERY_GAP:
            self.reset_camera_confirmation()
        if self.recovery_candidate is not None:
            # Confirm the same candidate across frames before accepting it.
            return find_red_block(self.frame, self.recovery_candidate, far=far)
        match = find_red_block(
            self.frame, self.tracked_detection, recovering=True, far=far,
            require_dominant=self.handoff_near_deadline is not None and self.tracked_detection is None,
        )
        if (match is not None or self.tracked_detection is None
                or self.frame_at - self.camera_pause_at < CAMERA_REACQUIRE_AFTER):
            return match
        # While stopped, reacquire a single clearly dominant red block
        # if its size is compatible with the last tracked block.
        candidate = find_red_block(self.frame, require_dominant=True, far=far)
        if candidate is None:
            return None
        _, (_, _, width, height) = candidate
        _, (_, _, previous_width, previous_height) = self.tracked_detection
        if 0.35 <= width * height / (previous_width * previous_height) <= 3.0:
            return candidate
        return None

    def camera_ready(self, now, new_frame, detection):
        stationary_settling = self.state == "settling" and self.settle_nudge_until is None
        holding_for_handoff = self.state == "far approach" and self.far_handoff_at is not None
        max_gap = SETTLE_FRAME_GAP if stationary_settling or holding_for_handoff else FRAME_PAUSE_AGE
        fresh = now - self.frame_at <= (FRAME_PAUSE_AGE if new_frame else max_gap)
        had_gap = (new_frame and self.previous_frame_at > 0.0
                   and self.frame_at - self.previous_frame_at > max_gap)
        clipped = detection is not None and clipped_at_image_edge(
            detection[1], self.image_width, self.image_height,
        )
        far = self.arm_action == FAR_OBSERVE
        bottom = clipped and clipped_at_bottom(detection[1], self.image_height)
        lower_view = False
        if bottom and far and not self.handoff_retried:
            angle = target_bearing(detection[0][0], self.far_guide()[0], self.image_width, self.camera_intrinsics)
            lower_view = abs(angle) <= FAR_LOW_HANDOFF_BEARING
        if bottom and (lower_view or self.allow_reverse):
            edge = BOTTOM_CLIP
        elif clipped and self.allow_reverse and not far:
            edge = clipped_side(detection[1], self.image_width, self.image_height)
        else:
            edge = 0
        edge_reversing = self.state == "reversing" and self.reverse_clipped_edge != 0
        continuing_edge = edge_reversing and edge == self.reverse_clipped_edge
        reverse_interrupted = self.state == "reversing" and detection is not None and (
            (edge_reversing and not continuing_edge) or (not edge_reversing and clipped)
        )
        if reverse_interrupted:
            self.state = "far approach" if far else "approach"
            self.forward_after_reverse_until = 0.0
        if self.camera_pause_at is None:
            if (fresh and not had_gap and not reverse_interrupted
                    and (not clipped or continuing_edge) and (not new_frame or detection is not None)):
                return True
            if reverse_interrupted and not clipped:
                reason = "full red block back in view"
            elif clipped:
                reason = "red block clipped by image edge"
            else:
                reason = "camera frames delayed" if not fresh or had_gap else "red block temporarily lost"
            self.begin_camera_pause(now)
            self.message = f"Paused: {reason}. Waiting to resume."
            self.get_logger().info(self.message)
        self.stop()
        self.center_wheels(now)
        if reverse_interrupted:
            self.steering_ready_at = max(self.steering_ready_at, now + REVERSE_REST_SECONDS)

        pause_time = now - self.camera_pause_at
        if pause_time >= CAMERA_RECOVERY_TIMEOUT:
            if not fresh:
                self.retry_approach("no fresh camera frames")
            elif clipped:
                self.retry_approach("red block stayed clipped by the image edge")
            else:
                self.retry_approach("red block could not be confirmed")
            return False
        if self.camera_pause_used + pause_time >= CAMERA_TOTAL_PAUSE_LIMIT:
            self.abort("Stopped: repeated camera delays reached the time limit. G: retry.")
            return False
        if not fresh or not new_frame:
            return False
        if detection is None or (clipped and not edge):
            self.reset_camera_confirmation()
            self.message = ("Paused: waiting for the full red block in view." if clipped else
                            "Paused: camera live. Waiting for the same red block.")
            return False

        if self.camera_recovery_edge != edge:
            self.reset_camera_confirmation()
        self.camera_recovery_edge = edge
        self.camera_recovery_at = self.frame_at
        self.recovery_candidate = detection
        self.camera_recovery_count += 1
        if self.camera_recovery_count < CAMERA_RECOVERY_FRAMES:
            label = "bottom-clipped red block" if bottom else ("side-clipped red block" if edge else "red block")
            self.message = f"Paused: confirming {label} {self.camera_recovery_count}/{CAMERA_RECOVERY_FRAMES}."
            return False
        if lower_view and (pause_time < FAR_HANDOFF_STOP_SECONDS or now < self.steering_ready_at):
            return False
        self.deadline += pause_time
        if self.state == "settling":
            self.settle_deadline += pause_time
        self.camera_pause_used += pause_time
        self.camera_pause_at = None
        self.reset_camera_confirmation()
        self.handoff_near_deadline = None
        if lower_view and not continuing_edge:
            self.far_anchor = detection
            self.get_logger().info("Red block at bottom of far view. Switching down while stopped.")
            self.switch_approach_view(OBSERVE)
            return False
        if edge and not continuing_edge:
            self.start_reverse(now, detection, edge=edge)
            return False
        self.message = "Camera and target ready. Continuing automatically."
        self.get_logger().info(self.message)
        return True

    def start_reverse(self, now, detection, edge=0):
        self.stop()
        if not self.allow_reverse:
            self.abort("Stopped: reverse OFF. B toggles reverse while stopped.")
            return
        distance = self.reverse_distance(now)
        center, bounds = detection
        bearing = self.bearing(center)
        self.reverse_edge_recovery = bool(edge) or near_reverse_image_edge(bounds, self.image_width)
        if near_reverse_top(bounds):
            self.abort("Stopped: red block is too close to the top of the image for reverse.")
            return
        self.reverse_attempt_counted = False
        self.reverse_start_distance = distance
        self.reverse_start_gap = self.goal[1] - center[1]
        self.reverse_start_bearing = bearing
        self.reverse_start_extent = bounds[3 if edge == BOTTOM_CLIP else 2]
        self.reverse_clipped_edge = edge
        arc_limit = min(REVERSE_MAX_ARC, 0.09 + 0.004 * abs(degrees(bearing)))
        self.reverse_arc_limit = EDGE_REVERSE_DISTANCE if self.reverse_edge_recovery else arc_limit
        self.state = "reversing"
        turning = not self.reverse_edge_recovery and abs(bearing) > ALIGNED_BEARING
        angle = reverse_wheel_angle(bearing) if turning else 0.0
        self.position_wheels(angle, now)
        self.steering_ready_at = max(self.steering_ready_at, now + REVERSE_REST_SECONDS)
        if edge:
            border = "Bottom" if edge == BOTTOM_CLIP else "Side"
            self.message = f"{border}-clipped red block. Preparing short straight reverse."
        elif self.reverse_edge_recovery:
            self.message = "Red box near image edge. Preparing short straight reverse."
        else:
            self.message = f"Preparing reverse: target {degrees(bearing):+.0f} deg, wheels {degrees(angle):+.0f} deg."
        self.get_logger().info(self.message)

    def update_reverse(self, now, new_frame, detection):
        center, bounds = detection
        bearing = self.bearing(center)
        travel = self.reverse_distance(now) - self.reverse_start_distance
        turned = not self.reverse_edge_recovery and abs(self.reverse_start_bearing) > ALIGNED_BEARING
        gap = self.goal[1] - center[1]
        at_edge = near_reverse_image_edge(bounds, self.image_width)
        reason = None
        aligned_offset = None if self.reverse_clipped_edge else self.aligned_base(detection)
        if self.reverse_clipped_edge:
            if travel >= self.reverse_arc_limit:
                self.stop()
                extent = bounds[3 if self.reverse_clipped_edge == BOTTOM_CLIP else 2]
                if extent < self.reverse_start_extent + 3 and gap < self.reverse_start_gap + 8:
                    self.retry_approach("short straight reverse did not recover the clipped red block")
                    return
                self.state = "far approach" if self.arm_action == FAR_OBSERVE else "approach"
                self.steering_ready_at = now + REVERSE_REST_SECONDS
                self.begin_camera_pause(now)
                self.message = "Edge recovery stopped. Rechecking the red block."
                return
        elif aligned_offset is not None:
            reason = "grasp point reached"
        elif at_edge and not self.reverse_edge_recovery:
            reason = "red box at image edge"
        elif self.reverse_edge_recovery and near_reverse_top(bounds):
            reason = "red box near top of image"
        elif (self.reverse_edge_recovery and travel >= 0.025
              and not near_reverse_image_edge(bounds, self.image_width, side_padding=5)):
            reason = "red box clear of image edge"
        elif turned and (abs(bearing) <= ALIGNED_BEARING or bearing * self.reverse_start_bearing < 0):
            if self.reverse_attempt_counted or decide_motion(detection, self.goal) == "forward":
                reason = "horizontal alignment reached"
            else:
                # The target shifted while the wheels were preparing. Re-aim from rest.
                self.reverse_start_bearing = bearing
                angle = reverse_wheel_angle(bearing) if abs(bearing) > ALIGNED_BEARING else 0.0
                self.position_wheels(angle, now)
                return
        elif travel >= 0.055 and not turned and decide_motion(detection, self.goal) == "forward":
            reason = "room to approach"
        elif travel >= self.reverse_arc_limit:
            reason = "arc distance reached"
            improved = gap - self.reverse_start_gap >= 8 or (
                abs(self.reverse_start_bearing) - abs(bearing) >= radians(2.5)
            )
            self.reverse_stalls = 0 if improved else self.reverse_stalls + 1
            if self.reverse_stalls >= 2:
                self.abort("Stopped: two reverse arcs made no visible progress. Check the wheels.")
                return
        if reason is None:
            if not new_frame or now < self.steering_ready_at:
                return
            angle = reverse_wheel_angle(bearing) if turned else 0.0
            if angle and self.wheels_centered:
                # A camera pause centers the wheels. Set the arc before moving again.
                self.position_wheels(angle, now)
                return
            velocity = self.steer_and_drive(now, -REVERSE_SPEED, angle)
            if velocity is not None and self.reverse_moving_at is None:
                self.reverse_moving_at = now
                if self.reverse_clipped_edge:
                    self.message = "Recovering clipped red block: straight reverse."
                if not self.reverse_attempt_counted:
                    self.reverse_attempts += 1
                    self.reverse_attempt_counted = True
                self.get_logger().info(
                    f"Reverse {self.reverse_attempts}: "
                    f"v={velocity.linear.x:+.3f}, yaw={velocity.angular.z:+.3f} rad/s."
                )
            return

        self.stop()
        if reason != "arc distance reached":
            self.reverse_stalls = 0
        self.center_wheels(now)
        self.steering_ready_at = max(self.steering_ready_at, now + REVERSE_REST_SECONDS)
        self.forward_after_reverse_until = (
            self.steering_ready_at + EDGE_FORWARD_SECONDS if self.reverse_attempt_counted else 0.0
        )
        self.reverse_ended_at_edge = at_edge
        self.best_approach_error = None
        self.state = "approach"
        self.fine_deadline = None
        self.message = f"Reverse stopped: {reason}. Rechecking forward path."
        self.get_logger().info(self.message)
        if aligned_offset is not None:
            self.start_settling(now, aligned_offset, detection)
            self.update_settling(now, new_frame, detection)

    def drive_forward(self, now, center, fine=False, edge_angle_limit=None, aim=None):
        if now < self.steering_ready_at:
            self.stop()
            return
        point = self.goal if aim is None else aim
        side_error = abs(center[0] - point[0])
        gap = point[1] - center[1]
        approach_error = gap + 0.7 * side_error
        if self.best_approach_error is None or approach_error <= self.best_approach_error - MIN_PROGRESS_PIXELS:
            self.best_approach_error = approach_error
            self.progress_at = now

        unchanged_for = now - self.progress_at
        if not fine and unchanged_for >= STOP_AFTER_NO_PROGRESS:
            self.retry_approach("no visible progress while approaching")
            return

        bearing = target_bearing(center[0], point[0], self.image_width, self.camera_intrinsics)
        speed, desired_angle = approach_command(
            center, point, bearing, boost=unchanged_for >= BOOST_AFTER_SECONDS, fine=fine,
        )
        if fine:
            speed = FINE_APPROACH_SPEED
        if edge_angle_limit is not None:
            speed = min(speed, 0.045)
            desired_angle = -reverse_wheel_angle(bearing) if abs(bearing) > ALIGNED_BEARING else 0.0
            desired_angle = max(-edge_angle_limit, min(edge_angle_limit, desired_angle))
        elif not fine and self.wheels_centered and abs(desired_angle) >= FORWARD_PRESTEER_ANGLE:
            self.stop()
            self.position_wheels(desired_angle, now)
            self.message = f"Setting front wheels {degrees(desired_angle):+.0f} deg before moving. X: stop"
            return
        velocity = self.steer_and_drive(now, speed, desired_angle)
        if velocity is None:
            return
        if velocity.angular.z > 0.0:
            direction = "Turning left"
        elif velocity.angular.z < 0.0:
            direction = "Turning right"
        else:
            direction = "Driving straight"
        self.message = ("Fine approach. X: stop" if fine else
                        f"{direction}. Wheels {degrees(self.steering_angle):+.0f} deg. X: stop")

    def steer_and_drive(self, now, speed, desired_angle):
        angle_step = STEERING_RATE * min(now - self.steered_at, 0.15)
        angle_delta = desired_angle - self.steering_angle
        self.steering_angle += max(-angle_step, min(angle_step, angle_delta))
        self.steered_at = now
        velocity = Twist()
        velocity.linear.x = speed
        straight = self.steering_angle == 0.0 or (
            desired_angle == 0.0 and abs(self.steering_angle) < radians(0.5)
        )
        if straight and not self.wheels_centered:
            self.stop()
            self.center_wheels(now)
            self.message = "Centering the front wheels. X: stop"
            return None
        if straight:
            self.steering_angle = 0.0
        else:
            velocity.angular.z = speed * tan(self.steering_angle) / WHEELBASE
            self.wheels_centered = False
        self.drive.publish(velocity)
        return velocity

    def run_grasp(self, trigger, base_offset, wrist_offset=0):
        self.stop()
        offsets = {servo: pulse for servo, pulse in ((1, base_offset), (5, wrist_offset)) if pulse}
        try:
            frames = read_action_frames(ACTION_DIR / f"{GRASP}.d6a")
            validate_arm_offsets(frames, offsets)
            gripper_positions = [float(frame[7]) for frame in frames]
            if wrist_offset:
                self.position_wrist(wrist_offset)
                time.sleep(WRIST_PREPOSITION_SECONDS)
            self.get_logger().info(
                f"Grasp triggered ({trigger}): {GRASP}.d6a, {len(frames)} frames, "
                f"ID 10 commands {min(gripper_positions):g}–{max(gripper_positions):g}, "
                f"ID 1 offset {base_offset:+d}, ID 5 offset {wrist_offset:+d} pulses"
            )
            self.play(GRASP, offsets)
        except (sqlite3.Error, TypeError, ValueError) as error:
            self.abort(f"Grasp file error: {error}")
            return
        self.grip_automatic = trigger == "automatic"
        if self.grip_empty is not None:
            try:
                if gripper_targets(frames) == self.grip_targets:
                    self.begin_grip_read("checking grip")
                    return
            except ValueError as error:
                self.get_logger().warning(str(error))
            self.grip_empty = None
        self.state = "grip uncertain"
        self.message = "Grip unverified. Check claw. G only if empty. R: reset"
        self.get_logger().warning(self.message)

    def start_settling(self, now, offset, detection):
        self.stop()
        self.center_wheels(now)
        self.state = "settling"
        self.settle_offset = offset
        self.settle_deadline = now + SETTLE_TIMEOUT
        self.cancel_settle_nudge(now)
        point = self.calibrations[offset][0]
        self.get_logger().info(
            f"Stopped to check grasp: crosshair {point}, box {detection[1]}, ID 1 offset {offset:+d}."
        )

    def cancel_settle_nudge(self, now):
        self.settle_nudge_until = None
        self.settle_outside_frames = 0
        self.settle_at = now
        self.alignment_history.clear()

    def settle_nudge_angle(self, point, detection):
        center, bounds = detection
        _, top, _, height = bounds
        if (not grasp_point_in_box(point, bounds, SETTLE_EDGE_MARGIN)
                or point[1] <= top + 0.5 * height
                or point[1] - center[1] < max(7, 0.10 * height)):
            return None
        bearing = target_bearing(center[0], point[0], self.image_width, self.camera_intrinsics)
        if abs(bearing) > SETTLE_NUDGE_BEARING:
            return None
        _, angle = approach_command(center, point, bearing, fine=True)
        return max(-SETTLE_NUDGE_WHEEL_LIMIT, min(SETTLE_NUDGE_WHEEL_LIMIT, angle))

    def reposition_for_grasp(self, now, point, detection, frame_gap):
        self.alignment_history.clear()
        self.settle_outside_frames = 1 if frame_gap else self.settle_outside_frames + 1
        if (self.settle_outside_frames < 2 or now < self.steering_ready_at
                or now - self.settle_at < SETTLE_NUDGE_OBSERVE_SECONDS):
            self.message = f"Stopped. Checking the edge of central {GRASP_REGION_PERCENT}%."
            return

        offset = self.aligned_base(detection)
        if offset is not None:
            self.settle_offset = offset
            self.cancel_settle_nudge(now)
            return
        angle = self.settle_nudge_angle(point, detection)
        if angle is not None and self.settle_nudge_attempts < SETTLE_NUDGE_ATTEMPTS:
            if self.steer_and_drive(now, FINE_APPROACH_SPEED, angle) is not None:
                self.settle_nudge_attempts += 1
                self.settle_nudge_until = now + SETTLE_NUDGE_SECONDS
                self.message = f"Fine alignment {self.settle_nudge_attempts}/{SETTLE_NUDGE_ATTEMPTS}. X: stop"
                self.get_logger().info(f"{self.message} Front wheel angle {degrees(angle):+.1f} deg.")
            return

        if (not grasp_point_in_box(point, detection[1], SETTLE_EDGE_MARGIN)
                and decide_motion(detection, self.goal) == "forward"):
            self.state = "approach"
            self.best_approach_error = None
            self.fine_deadline = None
            self.message = "Target shifted. Adjusting the approach. X: stop"
            return
        self.get_logger().info("Fine alignment needs more turning room. Replanning with reverse limits.")
        self.start_reverse(now, detection)

    def update_settling(self, now, new_frame, detection):
        point, reference = self.calibrations[self.settle_offset]
        complete_box = detection is not None and not clipped_at_image_edge(
            detection[1], self.image_width, self.image_height,
        )
        inside = complete_box and grasp_point_in_box(point, detection[1])
        frame_gap = (new_frame and self.previous_frame_at > 0.0
                     and self.frame_at - self.previous_frame_at > FRAME_PAUSE_AGE)
        if now >= self.deadline:
            self.retry_approach("approach timed out")
            return
        if now >= self.settle_deadline:
            self.retry_approach("grasp alignment did not stay stable")
            return

        if self.settle_nudge_until is not None:
            if (complete_box and not inside and not frame_gap and now < self.settle_nudge_until
                    and now - self.frame_at <= FRAME_PAUSE_AGE):
                angle = self.settle_nudge_angle(point, detection)
                if angle is not None and self.steer_and_drive(now, FINE_APPROACH_SPEED, angle) is not None:
                    return
            self.stop()
            self.center_wheels(now)
            self.cancel_settle_nudge(now)
            self.message = "Fine alignment stopped. Checking the new position."
            return

        self.stop()
        if not new_frame:
            return
        if not complete_box:
            self.cancel_settle_nudge(now)
            return
        if not inside:
            evidence_gap = self.previous_frame_at > 0.0 and self.frame_at - self.previous_frame_at > SETTLE_FRAME_GAP
            self.reposition_for_grasp(now, point, detection, evidence_gap)
            return

        self.settle_outside_frames = 0
        elapsed = self.frame_at - self.settle_at
        if elapsed < SETTLE_SECONDS:
            self.message = "Stopped. Waiting for the chassis to settle."
            return
        if self.alignment_history and now - self.alignment_history[-1][0] > SETTLE_FRAME_GAP:
            self.alignment_history.clear()

        angle = None
        if self.wrist_sign is not None:
            angle = wrist_yaw_degrees(reference, wrist_marker_corners(self.frame, detection[1]))
            if angle is None:
                self.alignment_history.clear()
                self.message = "Stopped. Waiting for the wrist marker on the red block."
                return
        self.alignment_history.append((now, angle))
        while self.alignment_history and now - self.alignment_history[0][0] > SETTLE_FRAME_WINDOW:
            self.alignment_history.popleft()
        frames = len(self.alignment_history)
        if frames >= SETTLE_FRAMES:
            wrist_offset = 0
            if angle is not None:
                angles = [sample[1] for sample in list(self.alignment_history)[-SETTLE_FRAMES:]]
                if max(angles) - min(angles) > WRIST_TOLERANCE_DEGREES:
                    self.message = "Stopped. Confirming the block angle."
                    return
                angle = median(angles)
                if abs(angle) > WRIST_MAX_CORRECTION_DEGREES:
                    self.abort(f"Stopped: wrist angle {angle:+.1f} deg exceeds the test range.")
                    return
                if abs(angle) > WRIST_TOLERANCE_DEGREES:
                    wrist_offset = round(self.wrist_sign * angle / WRIST_DEGREES_PER_PULSE)
                self.get_logger().info(f"Block yaw relative to calibration: {angle:+.1f} deg.")
            self.run_grasp("automatic", self.settle_offset, wrist_offset)
            return
        self.message = (
            f"Stopped. Verifying central {GRASP_REGION_PERCENT}%: {frames}/{SETTLE_FRAMES} fresh frames."
        )

    def aligned_base(self, detection, margin=0):
        center, bounds = detection
        matches = [offset for offset, (point, reference) in self.calibrations.items()
                   if (self.wrist_sign is None or reference is not None)
                   and grasp_point_in_box(point, bounds, margin)]
        if not matches:
            return None

        def distance(offset):
            x, y = self.calibrations[offset][0]
            return ((x - center[0]) / bounds[2]) ** 2 + ((y - center[1]) / bounds[3]) ** 2, abs(offset)

        return min(matches, key=distance)

    def update(self, now, new_frame, detection):
        center = detection[0] if detection is not None else None
        if self.state in GRIPPER_CHECK_STATES:
            self.update_grip_read(now)
            return
        if self.state == "calibrate":
            if now >= self.deadline:
                self.abort("Red block not stable. D: recalibrate")
            elif new_frame and now >= self.calibrate_after:
                if center is None:
                    self.samples.clear()
                    return
                if self.samples and max(abs(a - b) for a, b in zip(center, self.samples[0])) > 7:
                    self.samples.clear()
                self.samples.append(center)
                if len(self.samples) >= 5:
                    point = tuple(round(median(axis)) for axis in zip(*self.samples[-5:]))
                    reference = None
                    if self.wrist_sign is not None:
                        reference = wrist_marker_corners(self.frame, detection[1])
                        if reference is None:
                            self.message = "Show the wrist marker on the red block to calibrate."
                            return
                    saved = self.save_calibration_point(self.base_offset, point, reference)
                    self.state = "idle"
                    preset = ARM_BASE_PRESETS.index(self.base_offset) + 1
                    self.message = (f"Base {preset} saved at {point}. P: test" if saved else
                                    f"Base {preset} calibrated for this run. P: test")
                    if self.base_offset and self.goal:
                        dx, dy = (point[0] - self.goal[0], point[1] - self.goal[1])
                        if max(abs(dx), abs(dy)) < 8:
                            self.message = f"Base {preset} is within 8 px of base 2. D: recheck."
                        self.get_logger().info(f"Base {preset} relative to base 2: dx={dx:+d}, dy={dy:+d} px.")
                    self.get_logger().info(f"Base {preset}, ID 1 offset {self.base_offset:+d}, calibrated at {point}.")
            return
        if self.state == "manual grasp":
            self.stop()
            if now - self.settle_at >= SETTLE_SECONDS:
                self.run_grasp("stationary test", self.base_offset)
            return
        if self.state == "search":
            self.update_search(now, new_frame, detection)
            return
        if self.state not in APPROACH_STATES:
            return
        if now < max(self.retry_not_before, self.pose_ready_at):
            self.stop()
            return
        if self.state == "far approach" and self.maybe_start_search(now, new_frame, detection):
            return
        if now >= self.task_deadline:
            self.abort("Stopped: automatic run timed out. G: start a new run.")
            return
        if not self.camera_ready(now, new_frame, detection):
            if (new_frame and self.handoff_near_deadline is not None
                    and now >= self.handoff_near_deadline and self.camera_recovery_edge != BOTTOM_CLIP):
                if self.handoff_retried:
                    self.abort("Stopped: red block not confirmed after both view changes.")
                else:
                    self.handoff_retried = True
                    self.switch_approach_view(FAR_OBSERVE)
            return
        if self.state == "settling":
            self.update_settling(now, new_frame, detection)
            return
        if now >= self.deadline:
            self.retry_approach("approach timed out")
            return
        if self.state == "reversing":
            if detection is not None:
                self.update_reverse(now, new_frame, detection)
            return
        if not new_frame:
            return
        if self.state == "far approach":
            self.update_far_approach(now, detection)
            return
        aligned_offset = self.aligned_base(detection)
        if aligned_offset == 0 and prefer_closer_alignment(detection, self.goal):
            if self.fine_deadline is None and now >= self.steering_ready_at:
                self.fine_deadline = now + FINE_APPROACH_SECONDS
            if self.fine_deadline is None or now < self.fine_deadline:
                self.drive_forward(now, center, fine=True)
                return
        if aligned_offset is None:
            aligned_offset = self.aligned_base(detection, margin=SETTLE_EDGE_MARGIN)
        if aligned_offset is not None:
            self.start_settling(now, aligned_offset, detection)
            self.update_settling(now, True, detection)
            return
        if self.fine_deadline is not None and now < self.fine_deadline:
            self.stop()
            self.fine_deadline = now
            return
        decision = decide_motion(detection, self.goal)
        _, bounds = detection
        _, y, _, height = bounds
        far_enough = y + height + 8 <= self.goal[1]
        at_edge = near_reverse_image_edge(bounds, self.image_width)
        after_reverse = now < self.forward_after_reverse_until and far_enough
        large_near_error = (
            self.allow_reverse and abs(self.bearing(center)) >= LARGE_BEARING
            and self.goal[1] - center[1] < max(95, 1.15 * height)
            and not at_edge
        )
        leaving_edge = far_enough and (at_edge or (after_reverse and self.reverse_ended_at_edge))
        if after_reverse or leaving_edge or (decision == "forward" and not large_near_error):
            edge_angle_limit = None
            if leaving_edge:
                edge_angle_limit = TOP_EDGE_WHEEL_ANGLE if near_reverse_top(bounds) else MAX_WHEEL_ANGLE
            self.drive_forward(now, center, edge_angle_limit=edge_angle_limit)
        elif decision == "needs room" or large_near_error:
            self.stop()
            # Respect the pause after changing direction before requesting another reverse.
            if now >= self.steering_ready_at:
                self.start_reverse(now, detection)

    def init_far_pose_and_empty_ref(self, timeout_s=8.0, stop_check=None):
        """Move to the far observation pose and measure empty ID 10 baseline once."""
        wait_until = time.monotonic() + 6.0
        while time.monotonic() < wait_until:
            if stop_check is not None and stop_check():
                raise RuntimeError("Mission stopped during camera/arm initialization.")
            rclpy.spin_once(self, timeout_sec=0.1)
            if (self.frame is not None and self.drive.get_subscription_count()
                    and self.steering.get_subscription_count() and self.arm.get_subscription_count()):
                break
        else:
            raise RuntimeError("Start the robot's camera and controllers first.")
        self.play(FAR_OBSERVE)
        frame = read_action_frames(ACTION_DIR / f"{FAR_OBSERVE}.d6a")[-1]
        pan, joint2, joint3, pitch = map(float, frame[2:6])
        if not all(0.0 <= pulse <= 1000.0 for pulse in (pan, joint2, joint3, pitch)):
            raise ValueError("far observation pose is outside the servo pulse range")
        self.search_home = (round(pan), round(pitch))
        self.search_raised_pulse = raised_camera_pulse(joint2, joint3, pitch)
        self.search_pan, self.search_pitch = self.search_home
        self.search_pan_motion = None
        self.get_logger().info(
            f"Far pose home ID1/ID4={self.search_home}, raised ID4={self.search_raised_pulse}."
        )
        if self.grip_empty is None and self.grip_client is not None and self.grip_client.service_is_ready():
            self.auto_start_after_empty_ref = False
            try:
                self.prepare_pick(automatic=True)
                deadline = time.monotonic() + timeout_s
                while rclpy.ok() and self.state != "idle" and time.monotonic() < deadline:
                    if stop_check is not None and stop_check():
                        self.cancel_grip_read()
                        break
                    rclpy.spin_once(self, timeout_sec=0.04)
                    if self.state in GRIPPER_CHECK_STATES:
                        self.update_grip_read(time.monotonic())
            finally:
                self.auto_start_after_empty_ref = True
        self.stop()
        self.center_wheels(time.monotonic())
        return self.search_home

    def set_patrol_pan(self, pan_pulse, pitch_pulse=None, speed_scale=1.0):
        """Aim arm base servo ID 1 (and optional tilt ID 4) while keeping claw untouched."""
        if self.search_home is None:
            frame = read_action_frames(ACTION_DIR / f"{FAR_OBSERVE}.d6a")[-1]
            pan, joint2, joint3, pitch = map(float, frame[2:6])
            self.search_home = (round(pan), round(pitch))
            self.search_raised_pulse = raised_camera_pulse(joint2, joint3, pitch)
            self.search_pan, self.search_pitch = self.search_home
            self.search_pan_motion = None
        clamped = max(SEARCH_PAN_POSITIONS[-1], min(SEARCH_PAN_POSITIONS[0], int(round(pan_pulse))))
        target_pitch = (
            self.search_home[1]
            if pitch_pulse is None
            else max(0, min(1000, int(round(pitch_pulse))))
        )
        self.set_search_camera(time.monotonic(), clamped, target_pitch, speed_scale=speed_scale)
        return self.pose_ready_at

    def move_to_carry_pose(self, duration=1.0):
        """Return arm IDs 1–5 to default init pose while leaving gripper ID 10 clamped."""
        frame = read_action_frames(ACTION_DIR / f"{FAR_OBSERVE}.d6a")[-1]
        settings = build_carry_arm_settings(frame)
        self.stop()
        self.center_wheels(time.monotonic())
        self.publish_arm_servos(settings, duration)
        self.observing = False
        self.arm_action = None
        self.pose_ready_at = time.monotonic() + duration + 0.25
        self.get_logger().info(
            f"Carry pose commanded: IDs {[s[0] for s in settings]} -> {FAR_OBSERVE}; ID {GRIPPER_ID} held unchanged."
        )
        return duration + 0.25

    def place_held_target(self, stop_check=None):
        """Replay pick lowering trajectory closed, release ID 10 at floor, lift open, and reset to init."""
        frames = read_action_frames(ACTION_DIR / f"{GRASP}.d6a")
        steps = build_place_sequence_from_pick(frames)
        self.stop()
        self.center_wheels(time.monotonic())
        self.get_logger().info(f"Placing held target using {len(steps)} steps derived from {GRASP}.d6a.")
        for duration_s, settings in steps:
            if stop_check is not None and stop_check():
                return False
            self.publish_arm_servos(settings, duration_s)
            wait_until = time.monotonic() + duration_s + 0.15
            while rclpy.ok() and time.monotonic() < wait_until:
                if stop_check is not None and stop_check():
                    return False
                rclpy.spin_once(self, timeout_sec=0.05)
        if stop_check is not None and stop_check():
            return False
        self.play(FAR_OBSERVE)
        if self.search_home is not None:
            self.search_pan, self.search_pitch = self.search_home
            self.search_pan_motion = None
        self.state = "idle"
        self.message = "Target placed at home."
        self.get_logger().info(self.message)
        return True

    def run_pick_task(
        self,
        initial_detection=None,
        initial_pan_pulse=None,
        initial_pitch_pulse=None,
        timeout_s=75.0,
        show_window=False,
        stop_check=None,
        front_dist_fn=None,
        emergency_dist_m=0.22,
        rear_safe_fn=None,
        near_emergency_dist_m=0.16,
        spin_extra_fn=None,
    ):
        """Execute one autonomous visual approach, grasp, and ID 10 verification cycle."""
        now = time.monotonic()
        if self.search_home is None:
            frame = read_action_frames(ACTION_DIR / f"{FAR_OBSERVE}.d6a")[-1]
            pan, joint2, joint3, pitch = map(float, frame[2:6])
            self.search_home = (round(pan), round(pitch))
            self.search_raised_pulse = raised_camera_pulse(joint2, joint3, pitch)
        off_center = (
            initial_pan_pulse is not None
            and abs(float(initial_pan_pulse) - self.search_home[0]) > 20.0
        )
        raised_pitch = (
            initial_pitch_pulse is not None
            and abs(float(initial_pitch_pulse) - self.search_home[1]) > 15.0
        )
        try:
            if off_center or raised_pitch:
                if self.grip_empty is None and self.grip_client is not None and self.grip_client.service_is_ready():
                    self.grip_targets = gripper_targets(read_action_frames(ACTION_DIR / f"{GRASP}.d6a"))
                pan_val = round(float(initial_pan_pulse)) if initial_pan_pulse is not None else self.search_home[0]
                pitch_val = round(float(initial_pitch_pulse)) if initial_pitch_pulse is not None else self.search_home[1]
                self.arm_action = FAR_OBSERVE
                self.observing = False
                self.state = "search"
                self.search_phase = "track"
                self.search_pan = pan_val
                self.search_pitch = pitch_val
                self.search_pan_motion = None
                self.search_centered = False
                self.search_tracking_gear = 0
                self.search_track_lost_at = None
                self.search_restore_failed = False
                self.search_candidate = initial_detection
                self.search_candidate_pan = float(pan_val)
                self.search_last_seen_pan = float(pan_val)
                self.task_deadline = now + TASK_TIMEOUT_SECONDS
                self.grip_automatic = True
                self.message = "Target spotted off-center/raised. Tracking with arm before driving."
                self.get_logger().info(self.message)
            else:
                need_pan = initial_pan_pulse is not None and round(float(initial_pan_pulse)) != self.search_home[0]
                need_pitch = initial_pitch_pulse is not None and round(float(initial_pitch_pulse)) != self.search_home[1]
                if need_pan or need_pitch:
                    ready_at = self.set_patrol_pan(self.search_home[0], self.search_home[1])
                    while rclpy.ok() and time.monotonic() < ready_at:
                        if stop_check is not None and stop_check():
                            return "stopped"
                        rclpy.spin_once(self, timeout_sec=0.04)
                        if spin_extra_fn is not None:
                            spin_extra_fn()
                self.arm_action = FAR_OBSERVE
                self.observing = False
                self.auto_start_after_empty_ref = True
                self.prepare_pick(automatic=True)

            deadline = time.monotonic() + timeout_s
            displayed_message = None
            rear_block_count = 0
            prev_search_phase = self.search_phase if self.state == "search" else None
            search_reacquire_entries = 0
            search_started_at = time.monotonic() if self.state == "search" else None
            while rclpy.ok() and time.monotonic() < deadline:
                if stop_check is not None and stop_check():
                    self.abort("Stopped: mission interrupted.")
                    return "stopped"
                rclpy.spin_once(self, timeout_sec=0.04)
                if spin_extra_fn is not None:
                    spin_extra_fn()
                if show_window:
                    key = cv2.waitKey(1) & 0xff
                    if key in (ord("q"), ord("x"), 27):
                        self.abort("Stopped by user key.")
                        return "stopped"
                new_frame = self.frame_at > self.processed_at and self.frame_at >= self.pose_ready_at
                if new_frame:
                    self.latest_detection = self.detect_target()
                    self.processed_at = self.frame_at
                now = time.monotonic()
                detection = self.latest_detection if now - self.frame_at <= FRAME_PAUSE_AGE else None
                self.update(now, new_frame, detection)
                cur_search_phase = self.search_phase if self.state == "search" else None
                if self.state == "search":
                    if search_started_at is None:
                        search_started_at = now
                    if cur_search_phase == "reacquire" and prev_search_phase != "reacquire":
                        search_reacquire_entries += 1
                    if search_reacquire_entries >= 3:
                        self.abort("Stopped: search/track oscillated 3 times without locking target.")
                    elif (now - search_started_at) >= 18.0:
                        self.abort("Stopped: search phase timed out without locking target.")
                else:
                    search_started_at = None
                    search_reacquire_entries = 0
                prev_search_phase = self.search_phase if self.state == "search" else None
                if (new_frame and detection is not None and self.camera_pause_at is None
                        and self.state in APPROACH_STATES and self.frame_at > 0.0):
                    self.tracked_detection = detection
                if (front_dist_fn is not None and emergency_dist_m > 0.0
                        and self.state in ("search", "far approach")):
                    front_d = front_dist_fn()
                    if front_d < emergency_dist_m:
                        self.abort(f"Stopped: front LiDAR obstacle at {front_d:.2f} m.")
                if (front_dist_fn is not None and near_emergency_dist_m > 0.0
                        and self.state == "approach"):
                    front_d = front_dist_fn()
                    if front_d < near_emergency_dist_m:
                        self.abort(f"Stopped: front LiDAR obstacle at {front_d:.2f} m during near approach.")
                if self.state in ("settling", "grasped"):
                    rear_block_count = 0
                if rear_safe_fn is not None and self.state == "reversing" and not rear_safe_fn():
                    rear_block_count += 1
                    if rear_block_count >= 2:
                        self.abort("Stopped: rear obstacle blocks reverse alignment.")
                    else:
                        self.stop()
                        self.center_wheels(now)
                        self.state = "approach"
                        self.best_approach_error = None
                        self.fine_deadline = None
                        self.steering_ready_at = now + REVERSE_REST_SECONDS
                        self.message = "Reverse stopped: rear map obstacle reached."
                        self.get_logger().info(self.message)
                if show_window and self.frame is not None and (new_frame or self.message != displayed_message):
                    self.show_frame(self.frame.copy(), detection if self.frame_at > 0.0 else None)
                    displayed_message = self.message
                if self.state == "grasped":
                    return "grasped"
                if self.state == "grip uncertain":
                    return "grip_uncertain"
                if self.state in ("idle", "missed"):
                    return "failed"

            self.abort("Stopped: visual pick timed out.")
            return "timeout"
        finally:
            self.cancel_grip_read()
            self.stop()
            self.center_wheels(time.monotonic())
            if show_window:
                cv2.destroyAllWindows()

    def run(self):
        self.get_logger().info(
            f"{WINDOW} | {Path(__file__).resolve()} | ID 10: empty +/-{GRIPPER_EMPTY_TOLERANCE}, "
            f"held gap >= {GRIPPER_HELD_GAP} pulses, {GRIPPER_SAMPLES} samples."
        )
        wait_until = time.monotonic() + 6.0
        while time.monotonic() < wait_until:
            rclpy.spin_once(self, timeout_sec=0.1)
            if (self.frame is not None and self.drive.get_subscription_count()
                    and self.steering.get_subscription_count() and self.arm.get_subscription_count()):
                break
        else:
            raise SystemExit("Start the robot's camera and controllers first.")
        self.play(FAR_OBSERVE)
        self.message = "Far view. G: approach and grab   D: calibrate"
        self.get_logger().info("Auto reverse ON. Keep the rear and sides clear." if self.allow_reverse else
                               "Auto reverse OFF. B toggles reverse while stopped.")
        displayed_message = None
        while rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.04)
            key = cv2.waitKey(1) & 0xff
            if key in (ord("q"), 27):
                return
            self.on_key(key)
            new_frame = self.frame_at > self.processed_at and self.frame_at >= self.pose_ready_at
            if new_frame:
                self.latest_detection = self.detect_target()
                self.processed_at = self.frame_at
            now = time.monotonic()
            detection = self.latest_detection if now - self.frame_at <= FRAME_PAUSE_AGE else None
            self.update(now, new_frame, detection)
            if (new_frame and detection is not None and self.camera_pause_at is None
                    and self.state in APPROACH_STATES and self.frame_at > 0.0):
                self.tracked_detection = detection
            if new_frame or self.message != displayed_message:
                frame = self.frame.copy()
                self.show_frame(frame, detection if self.frame_at > 0.0 else None)
                displayed_message = self.message

    def show_frame(self, frame, detection):
        point = self.goal
        offset = 0
        far = self.arm_action == FAR_OBSERVE
        if far:
            point = self.far_guide()
        elif self.state not in ("approach", "reversing"):
            offset = self.settle_offset if self.state == "settling" else self.base_offset
            point = self.calibrations.get(offset, (self.goal, None))[0]
        status = "Searching for red block"
        if detection is not None:
            center, (x, y, width, height) = detection
            cv2.rectangle(frame, (x, y), (x + width - 1, y + height - 1), (0, 255, 255), 2)
            if self.observing and self.state != "search":
                left, top, right, bottom = grasp_region(detection[1])
                cv2.rectangle(frame, (ceil(left), ceil(top)), (ceil(right) - 1, ceil(bottom) - 1), (255, 255, 0), 1)
            cv2.circle(frame, center, 4, (0, 255, 255), -1)
            status = f"Red block at {center}"
            if point is not None:
                offset_x = center[0] - point[0]
                remaining_y = point[1] - center[1]
                status += f"  dx={offset_x:+d}  gap={remaining_y:+d} px"
                angle = target_bearing(center[0], point[0], self.image_width, self.camera_intrinsics)
                status += f"  bearing {degrees(angle):+.0f} deg"
        if far and self.state != "search":
            guide_color = (255, 180, 100)
            cv2.line(frame, (point[0], 64), (point[0], frame.shape[0] - 1), guide_color, 1)
            fx, _, calibrated_width = self.camera_intrinsics
            span = round(fx * self.image_width * tan(FAR_HANDOFF_BEARING) / calibrated_width)
            row = round(FAR_HANDOFF_ROW * self.image_height)
            cv2.line(frame, (point[0] - span, row), (point[0] + span, row), guide_color, 1)
        elif self.observing and self.state != "search":
            for index, preset_offset in enumerate(ARM_BASE_PRESETS, start=1):
                if preset_offset not in self.calibrations:
                    continue
                pixel = self.calibrations[preset_offset][0]
                color = (0, 255, 0) if pixel == point else (255, 180, 100)
                cv2.drawMarker(frame, pixel, color, markerSize=16)
                cv2.putText(frame, str(index), (pixel[0] + 8, pixel[1] - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
        mode = "Auto reverse ON" if self.allow_reverse else "Auto reverse OFF"
        preset = ARM_BASE_PRESETS.index(offset) + 1
        base_angle = "center" if offset == 0 else f"{offset * 0.24:+.0f} deg"
        ready = self.calibration_source(offset)
        view = "Search view" if self.state == "search" else ("Far view" if far else "Grasp view")
        cv2.rectangle(frame, (0, 0), (frame.shape[1] - 1, 62), (24, 24, 24), -1)
        cv2.putText(frame, self.message, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(frame, status, (8, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(frame, f"{view}   {mode}   Base {preset} ({base_angle}, {ready})",
                    (8, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.imshow(WINDOW, frame)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    reverse = parser.add_mutually_exclusive_group()
    reverse.add_argument(
        "--no-reverse", dest="allow_reverse", action="store_false",
        help="Disable automatic reverse maneuvers (enabled by default on a clear test floor).",
    )
    reverse.add_argument("--allow-reverse", dest="allow_reverse", action="store_true", help=argparse.SUPPRESS)
    parser.set_defaults(allow_reverse=True)
    parser.add_argument(
        "--wrist-sign", type=int, choices=(-1, 1),
        help="Enable ArUco wrist correction using the verified ID 5 pulse direction (+1 or -1).",
    )
    args = parser.parse_args(remove_ros_args()[1:])
    if args.wrist_sign is not None and wrist_marker_detector() is None:
        raise SystemExit("This OpenCV build has no ArUco detector. Run without --wrist-sign for position-only grasping.")
    missing = [name for name in (FAR_OBSERVE, OBSERVE, SHOW_GRASP, GRASP)
               if not (ACTION_DIR / f"{name}.d6a").is_file()]
    if missing:
        raise SystemExit("Missing factory actions: " + ", ".join(missing))
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    demo = Demo(allow_reverse=args.allow_reverse, wrist_sign=args.wrist_sign)
    try:
        demo.run()
    except KeyboardInterrupt:
        pass
    finally:
        demo.cancel_grip_read()
        demo.stop()
        demo.center_wheels(time.monotonic())
        time.sleep(0.1)
        demo.destroy_node()
        rclpy.shutdown()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
