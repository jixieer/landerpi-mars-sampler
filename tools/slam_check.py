#!/usr/bin/env python3
"""Stationary, read-only check for the LanderPi ROS 2 SLAM graph. No motion topics."""
from collections import Counter, deque
from math import acos, degrees, dist, isfinite, sqrt
from statistics import median
from time import monotonic
import os


def summarize_pose(poses):
    """Largest translation and rotation relative to the first sample, not Euler wrap."""
    origin, q0 = poses[0]
    mm = max(dist(origin, xyz) for xyz, _ in poses) * 1000
    dot = min(abs(sum(a * b for a, b in zip(q0, q))) for _, q in poses)
    return mm, degrees(2 * acos(min(1.0, dot)))


def pose(transform):
    p, q = transform.translation, transform.rotation
    coords, quat = (p.x, p.y, p.z), (q.x, q.y, q.z, q.w)
    norm = sqrt(sum(v * v for v in quat))
    if not norm or not all(map(isfinite, (*coords, norm))):
        raise ValueError("invalid transform")
    return coords, tuple(v / norm for v in quat)


def main():
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from rclpy.time import Time
    from sensor_msgs.msg import LaserScan
    from tf2_ros import Buffer, TransformException, TransformListener

    rclpy.init(args=[])
    node = rclpy.create_node("landerpi_slam_check_" + str(os.getpid()))
    buffer = Buffer()
    listener = TransformListener(buffer, node)
    # First ray for SLAM (odom), last ray for displaying the whole scan (map).
    # The 250 ms checkpoint is for comparing runs, not a ROS timeout setting.
    pending, arrivals, spans, ages, valid = deque(), [], [], [], []
    counts, frames = Counter(), Counter()
    pairs = (("map", "odom"), ("odom", "base_footprint"),
             ("base_footprint", "lidar_frame"), ("base_footprint", "link5"),
             ("base_link", "wheel_left_front_link"))
    samples = {pair: [] for pair in pairs}
    print("Keep still. Listening for 12 s. ROS_DOMAIN_ID=" +
          os.getenv("ROS_DOMAIN_ID", "0"), flush=True)
    start = monotonic() + 2
    end = start + 10

    def scan(msg):
        now = monotonic()
        if not start <= now < end:
            return
        arrivals.append(now)
        frame = msg.header.frame_id.strip("/")
        frames[frame] += 1
        stamp = Time.from_msg(msg.header.stamp)
        valid.append(sum(isfinite(r) and msg.range_min <= r <= msg.range_max
                         for r in msg.ranges))
        if (not frame or not stamp.nanoseconds or not msg.ranges or
                not isfinite(msg.time_increment) or msg.time_increment < 0):
            counts["bad"] += 1
            return
        span = (len(msg.ranges) - 1) * msg.time_increment
        spans.append(span * 1000)
        ages.append((node.get_clock().now().nanoseconds - stamp.nanoseconds) / 1e6)
        last = Time(nanoseconds=stamp.nanoseconds + round(span * 1e9),
                    clock_type=stamp.clock_type)
        pending.append((now, frame, stamp, last))

    node.create_subscription(LaserScan, "/scan_raw", scan, qos_profile_sensor_data)
    next_pose = start
    try:
        while rclpy.ok() and (monotonic() < end or pending):
            rclpy.spin_once(node, timeout_sec=0.02)
            now = monotonic()
            while pending and now - pending[0][0] >= 0.25:
                arrival, frame, first, last = pending.popleft()
                counts["checked"] += 1
                counts["slow_check"] += now - arrival > 0.35
                counts["odom"] += not buffer.can_transform("odom", frame, first)
                counts["base"] += not buffer.can_transform("odom", frame, last)
                counts["map"] += not buffer.can_transform("map", "odom", last)
                counts["full"] += not buffer.can_transform("map", frame, last)
            if next_pose <= now < end:
                next_pose = now + 0.1
                counts["poses"] += 1
                for pair in pairs:
                    try:
                        tf = buffer.lookup_transform(*pair, Time())
                        samples[pair].append(pose(tf.transform))
                    except (TransformException, ValueError):
                        pass

        print("Scan subscribers:", ", ".join(
            s.node_name for s in node.get_subscriptions_info_by_topic("/scan_raw")
            if s.node_name != node.get_name()) or "none")
        for topic in ("/map", "/scan_raw", "/odom", "/joint_states", "/robot_description"):
            pubs = node.get_publishers_info_by_topic(topic)
            print(f"{topic}: {len(pubs)} publisher(s)", ", ".join(p.node_name for p in pubs))
        if arrivals:
            gaps = [b - a for a, b in zip([start] + arrivals, arrivals + [end])]
            print(f"Scan: {len(arrivals)/10:.1f} Hz, max gap {max(gaps)*1000:.0f} ms,"
                  f" median valid rays {median(valid):.0f}", dict(frames))
            if counts["bad"]:
                print("Invalid metadata or empty scan:", counts["bad"])
        else:
            print("NO /scan_raw received")
        if spans:
            print(f"Scan span ms median/max: {median(spans):.1f}/{max(spans):.1f}")
            print(f"Header age ms median/max: {median(ages):.1f}/{max(ages):.1f}")
            print(f"TF missing ~250 ms after receipt, out of {counts['checked']} scans"
                  f" (checks >350 ms: {counts['slow_check']})")
            print(f"  first ray -> odom: {counts['odom']}   last ray -> map: {counts['full']}")
            print(f"  last ray -> odom: {counts['base']}   odom -> map at end: {counts['map']}")
        print("Latest TF - max change from first sample during stationary test:")
        for pair, poses in samples.items():
            status = "MISSING"
            if poses:
                mm, angle = summarize_pose(poses)
                status = f"{mm:.1f} mm, {angle:.2f} deg"
            print(f"  {pair[0]} -> {pair[1]}: {status} ({len(poses)}/{counts['poses']})")
    finally:
        listener.unregister()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
    except ModuleNotFoundError as exc:
        raise SystemExit(f"Missing {exc.name}. Run in the robot's ROS 2 terminal.")
