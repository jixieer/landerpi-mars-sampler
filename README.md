# 火星淘金 · LanderPi 自主采样小车

一辆阿克曼小车，在陌生的室内场地寻找红色方块，用机械臂把它夹起，再绕过障碍带回起点。树莓派运行 ROS 2，电脑上的 2.5D 仿真和实车共用同一个任务状态机 `MissionBrain`。

[观看实车演示（2 分 16 秒）](media/demo.mp4) · [查看验收记录](docs/results.md) · [运行仿真](docs/simulation.md) · [部署到小车](docs/robot.md)

| 00:24 发现红块 | 00:51 绕过瓶子 | 02:02 夹持返航 | 02:16 松爪放置 |
|:---:|:---:|:---:|:---:|
| ![瓶子挡在车和红块之间](media/approach.png) | ![小车从右侧经过瓶子](media/detour.png) | ![夹着红块返回起点](media/return.png) | ![红块留在车前地面](media/release.png) |

**本轮实车结果**　前向雷达在 0.20 m 处发现障碍，小车停车换位，再次识别后夹住红块。首次返航导航失败，调整朝向并重试后到达起点。系统根据地图坐标算出的偏差为 **1.9 cm**。这是一轮实车记录，尚无独立尺量结果或多轮成功率。

## 在电脑上运行

从仓库根目录执行。推荐 Python 3.12，代码使用 Python 3.10 及以上语法。离线测试只需 NumPy，无需 ROS、相机或小车。

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/check.py --quick
.\.venv\Scripts\python.exe src/mars_sim_viz.py --scenario bottle_edge_return
```

**Linux / macOS**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python scripts/check.py --quick
.venv/bin/python src/mars_sim_viz.py --scenario bottle_edge_return
```

仿真窗口依赖 Tk 和图形桌面。按空格开始或暂停，按 `s` 单步，按 `r` 重置当前布局。右键可在空地放置红块。没有图形桌面时可直接运行完整测试。

## 验证与部署

以下命令使用已安装依赖的 Python。没有激活环境时，用上面的虚拟环境解释器替换 `python`。

| 命令 | 作用 |
| --- | --- |
| `python scripts/check.py --quick` | 编译检查、8 项回归测试和主程序 47 项自测 |
| `python scripts/check.py` | 继续执行 8 个完整仿真场景和 1 项目标初始状态检查 |
| `python scripts/pack_robot.py` | 生成并核对 `build/robot.zip`，只打包主程序与抓取脚本 |
| `python src/mars_mission.py --help` | 查看主程序参数，不启动 ROS |

上车前请阅读[实车部署步骤](docs/robot.md)。主程序启动时会先让机械臂复位并测量空爪基准，随后才等待按键。车端依赖原厂 ROS 2 环境、动作组和本机标定。

## 项目导览

| 入口 | 内容 |
| --- | --- |
| [任务调度](src/mars_mission.py) | 前沿探索、目标记忆、底盘控制交接、调头、返航和放置 |
| [视觉与机械臂](src/straight_pick_demo.py) | 红块识别、对准、抓取、夹持确认、放置 |
| [桌面仿真](src/mars_sim_viz.py) | 可编辑地图、传感器模型、场景回归 |
| [架构与控制流程](docs/architecture.md) | 实车与仿真接口、关键判据及局限 |
| [实车部署](docs/robot.md) | 设备、ROS 2 接口、启动顺序、标定、故障排查 |
| [仿真与测试](docs/simulation.md) | 场景说明、操作方法、通过标准 |
| [验收记录](docs/results.md) | 录像时间点、夹爪读数、回程日志、离线结果 |
| [调试工具](tools/slam_check.py) 与 [配置](config/) | 静止雷达检查、RViz 视图、可选 ArUco 标记 |
| [开发说明](CONTRIBUTING.md) · [资料说明](NOTICE.md) | 修改与复测流程、外部依赖及发布范围 |

本地工作区另有 `local/README.md`，索引课程原件、未裁剪录像、交接记录和厂商资料。此目录已从 Git 中排除。
