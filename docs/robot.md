# LanderPi 实车部署

[项目首页](../README.md) · [架构说明](architecture.md) · [实车记录](results.md)

以下步骤对应本项目实际使用的原厂镜像。树莓派宿主机与 ROS 2 容器的文件路径不同。车端部署的两个脚本要放在同一目录。无需把仿真、测试或文档复制上车。

## 1. 核对硬件和原厂环境

| 项目 | 本轮配置 |
| --- | --- |
| 底盘与控制 | LanderPi A1 阿克曼底盘入门版，树莓派 5，RRC Lite，`MACHINE=LanderPi_Acker` |
| 传感器 | MS200 激光雷达（`LIDAR=MS200`）、USB 单目相机（`CAMERA=usb_cam`）、IMU、轮速里程计 |
| 机械臂 | 6 个 HX-06L 总线舵机，1–5 号控制机械臂姿态，10 号控制夹爪 |
| 软件 | 镜像 V1.0.0（2026-05-26），ROS 2 Humble，`ROS_DOMAIN_ID=0` |
| 工作空间 | 容器内 `/home/ubuntu/ros2_ws` |
| 共享目录 | 宿主机 `/home/pi/docker/tmp/` 对应容器内 `~/shared/` |
| 原厂动作组 | 容器内 `/home/ubuntu/software/arm_pc/ActionGroups/` |
| 设备标定 | 容器内当前用户的 `~/.landerpi_pick_calibration.json` |

使用已加载原厂 ROS 2 环境的终端。下列命令仅核对依赖。不要用电脑端的 `requirements.txt` 覆盖镜像内与 OpenCV、cv_bridge 配套的 NumPy。

```bash
printenv MACHINE LIDAR CAMERA ROS_DOMAIN_ID
python3 -c "import numpy, cv2, cv_bridge, rclpy, tf2_ros, nav2_msgs, nav_msgs, action_msgs, geometry_msgs, sensor_msgs, servo_controller, servo_controller_msgs, ros_robot_controller_msgs"
ls -l /home/ubuntu/ros2_ws/src/navigation/config/nav2_params_ack.yaml
ls -l /home/ubuntu/ros2_ws/src/navigation/launch/include/bringup.launch.py
for action in init navigation_pick_init navigation_pick_debug navigation_pick; do
  ls -l "/home/ubuntu/software/arm_pc/ActionGroups/$action.d6a"
done
ls -l ~/.landerpi_pick_calibration.json
```

动作组和标定属于设备端资源。若未找到标定，模块会尝试使用默认抓取点，640 × 480 画面下为 (300, 372)。换车后应先验证实际落点，保留原车标定和舵机中位。项目不提供其他设备的标定值。

## 2. 复制两个文件

先确认宿主机共享目录中是否有需要保留的旧版本。下面的复制会更新同名文件。在电脑的项目根目录运行 PowerShell，按提示输入本次连接地址。

```powershell
$robot = Read-Host '输入树莓派宿主机 IP'
scp ./src/mars_mission.py ./src/straight_pick_demo.py "pi@${robot}:/home/pi/docker/tmp/"
```

也可以在电脑执行 `python scripts/pack_robot.py`，将生成的 `build/robot.zip` 解压后只复制其中两个文件。进入 ROS 2 容器检查共享目录。

```bash
ls -l ~/shared/mars_mission.py ~/shared/straight_pick_demo.py
python3 ~/shared/mars_mission.py --self-test
```

## 3. 依次启动 SLAM、Nav2、主任务

**桌面 SLAM**　通过车端桌面图标启动原厂二维 SLAM，等 RViz 出现地图。确认小车周围留有转弯和机械臂活动空间。不要同时运行其他底盘遥控或抓取程序。

**ROS 2 终端 A**　启动本项目实际使用的 Nav2 配置，保持该终端运行。

```bash
ros2 launch /home/ubuntu/ros2_ws/src/navigation/launch/include/bringup.launch.py \
  rtabmap:=true use_teb:=true \
  params_file:=/home/ubuntu/ros2_ws/src/navigation/config/nav2_params_ack.yaml
```

**ROS 2 终端 B**　先核对接口。最后一条会持续输出坐标变换，查看后用 Ctrl+C 退出该查看命令。

```bash
ros2 topic list
ros2 action list
ros2 service list
ros2 run tf2_ros tf2_echo map base_footprint
```

| 接口 | 用途 |
| --- | --- |
| `/map`、`/scan`、`/odom` | 地图、雷达、里程计 |
| `map → base_footprint` | TF 位姿及返航误差 |
| `/navigate_to_pose` | Nav2 导航动作 |
| `/controller/cmd_vel`、`/ros_robot_controller/pwm_servo/set_state` | 底盘速度与转向 |
| `/ascamera/camera_publisher/rgb0/image`、`/ascamera/camera_publisher/rgb0/camera_info` | 相机图像与内参 |
| `/servo_controller`、`/ros_robot_controller/bus_servo/get_state` | 机械臂控制与夹爪状态读取 |

**启动主任务前清空夹爪，手和线缆离开机械臂行程范围。** 初始化会使机械臂和夹爪动作。车尾有雷达盲区，确保后方无人、无障碍，并保留人工中止条件。

```bash
python3 ~/shared/mars_mission.py
```

就绪后按 `g` 开始，运行时按 Ctrl+C 中止，一轮结束后按 `r` 重跑或 `q` 退出。重跑时程序会尝试读取当前位置作为新起点。比较多轮偏差时，先把车放回同一个地面标记。

## 4. 分段联调与故障排查

| 现象 | 检查顺序 |
| --- | --- |
| 约 20 秒后报告就绪超时 | 日志中分别检查 map、tf、nav2。核对 SLAM、TF、Nav2 与 ROS 域。 |
| 地图有显示，雷达或坐标变换异常 | 检查 `ros2 topic hz /scan`。历史辅助工具使用 `/scan_raw`，两者需要分别确认。 |
| 找不到图像、夹爪读数或原厂动作 | 检查相机话题、控制器、动作组文件、`GetBusServoState` 服务及用户目录。 |
| 红块可见但底盘停车 | 查看是否出现前向雷达近障提示。对照实车检查瓶子与侧向空间，保留换位重试的日志。 |
| 返航失败或贴墙反复前后移动 | 检查地图边界、车尾未知区、目标点净空和最新 TF，记录首次失败与重试结果。 |
| 桌面无法显示预览 | 主任务可加 `--no-camera-window`。该开关只关闭显示，车载视觉仍然运行。 |

`--explore-only` 仅执行探索和返航，底盘仍会移动。仅做静止诊断时可在有 ROS 环境的调试机运行 [slam_check.py](../tools/slam_check.py)，并用 [slam_lite.rviz](../config/slam_lite.rviz) 查看原始雷达与地图。它们不属于常驻车端文件。

若确实需要重新标定，先单独备份现有标定文件，停止主任务，再用 `python3 ~/shared/straight_pick_demo.py` 进入视觉调试。空闲时按 `1`、`2`、`3` 选择底座预设，`d` 展示夹爪落点，待机械臂静止后按画面提示摆放样件，手离开后按 `c` 采集。确认保存结果，`q` 退出。默认任务无需 ArUco 标记。配置中的 [4×4 ID 0 标记](../config/aruco_4x4_50_id0.png) 仅供独立调试腕部方向时参考。
