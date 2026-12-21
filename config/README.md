# 配置与诊断附件

| 文件 | 用途 |
| --- | --- |
| [slam_lite.rviz](slam_lite.rviz) | 轻量 RViz 视图，固定坐标系 map，显示 /map、/scan_raw 和 base_footprint 坐标轴 |
| [aruco_4x4_50_id0.png](aruco_4x4_50_id0.png) | 独立调试腕部方向时可选的 ArUco 4×4 标记，ID 0 |

在已加载 ROS 2 环境且能发现小车节点的调试机上，从仓库根目录执行下列命令。运行诊断时保持车辆静止约 12 秒。

```bash
python3 tools/slam_check.py
rviz2 -d config/slam_lite.rviz
```

诊断工具订阅 `/scan_raw`。主任务订阅 `/scan`。只看到其中一个话题时，应先检查本机的发布与重映射配置。

Nav2 使用设备端 `nav2_params_ack.yaml`。抓取标定和原厂动作组也由本机提供，具体路径见[实车部署](../docs/robot.md)。
