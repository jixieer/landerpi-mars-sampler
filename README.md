# 火星淘金 · LanderPi 自主采样小车

本项目使用 **LanderPi A1 阿克曼底盘入门版**，以红色方块模拟火星岩样。小车在陌生的室内场地自主建图、寻找样件，绕开障碍后用机械臂夹起红块，带回起点并放下。实车与电脑上的 2.5D 仿真共用同一个任务状态机 `MissionBrain`。

[实车从零上手](docs/robot.md) · [四步启动](#实车四步启动) · [观看实车演示（2 分 16 秒）](media/demo.mp4) · [查看验收记录](docs/results.md) · [运行仿真](docs/simulation.md)

> **第一次拿到小车？** 先用电脑[下载并解压项目](https://github.com/jixieer/landerpi-mars-sampler/archive/refs/heads/main.zip)，再按[阿克曼入门版上手指南](docs/robot.md)安装 VNC Viewer、接线开机、上传程序并完成第一次采样。小车热点通常不能上网，建议先把指南保存在电脑上。
>
> **原厂直连**　电脑连接 `HW` 开头的 Wi-Fi，密码 `hiwonder`。VNC 和 SSH 都连接 `192.168.149.1`，用户名 `pi`，默认密码 `raspberrypi`。首次运行先在桌面 `Tool` 里确认底盘为 `LanderPi_Acker`。

| 00:24 发现红块 | 00:51 绕过瓶子 | 02:02 夹持返航 | 02:16 松爪放置 |
|:---:|:---:|:---:|:---:|
| ![瓶子挡在车和红块之间](media/approach.png) | ![小车从右侧经过瓶子](media/detour.png) | ![夹着红块返回起点](media/return.png) | ![红块留在车前地面](media/release.png) |

**本轮实车结果**　前向雷达在 0.20 m 处发现障碍，小车停车换位，再次识别后夹住红块。首次返航导航失败，调整朝向并重试后到达起点。系统根据地图坐标算出的偏差为 **1.9 cm**。这是一轮实车记录，尚无独立尺量结果或多轮成功率。

## 实车四步启动

下面以原厂热点直连为例。首次使用请按[上手指南](docs/robot.md)完成连网和车型设置，上传后先做静止检查。**运行采样时，桌面 SLAM、终端 A 的 Nav2、终端 B 的 mission 三者要同时保持运行。**

**1. 在电脑 PowerShell 同步两个脚本**

用文件资源管理器打开解压后的项目文件夹，确认能同时看到 `README.md` 和 `src`。点击地址栏，输入 `powershell` 并回车。下面的 `.\src\` 表示当前目录下的 `src` 文件夹，**项目放在电脑的哪个盘都可以**。先备份车上需要保留的同名文件。代码没变且已上传过，可以跳到第 2 步。

```powershell
scp .\src\straight_pick_demo.py .\src\mars_mission.py pi@192.168.149.1:/home/pi/docker/tmp/
```

按提示输入板子密码，等两个文件都传到 `100%`。树莓派上的 `/home/pi/docker/tmp/` 对应 ROS 2 容器里的 `~/shared/`。如果脚本单独存放，或小车 IP 有变化，见[如何替换本地路径和小车地址](docs/robot.md#5-把两个脚本传到车上)。

**2. 在小车的 VNC 桌面启动 SLAM**

退出遥控程序，按[建图前的准备步骤](docs/robot.md#7-启动建图和导航)释放硬件。双击桌面上的 **`slam`**，在弹窗点击 **`Execute`**。等 RViz 显示车旁的地图，保留地图和自动打开的终端。桌面上的 `navigation` 图标不用打开。

**3. 新开 ROS 2 终端 A，启动 Nav2**

双击小车桌面上的红色终端图标，把下面一整行复制进去，按回车。等导航节点启动，**让 A 继续运行**。

```bash
ros2 launch /home/ubuntu/ros2_ws/src/navigation/launch/include/bringup.launch.py rtabmap:=true use_teb:=true params_file:=/home/ubuntu/ros2_ws/src/navigation/config/nav2_params_ack.yaml
```

**4. 再开 ROS 2 终端 B，启动 mission**

再次双击红色终端图标。清空夹爪，人员离开机械臂和车轮的活动范围，给车尾留出倒车空间。在 **B** 里执行下面这行。

```bash
python3 ~/shared/mars_mission.py
```

主程序会先让机械臂复位并测量空爪基准。看到 `[系统就绪]` 后，在 B 按 `g` 开始采样。运行中在 B 按 `Ctrl+C` 中止，一轮结束后按 `q` 退出。正常结束时依次停止 mission、Nav2 和 SLAM，详见[收车步骤](docs/robot.md#9-停止和关机)。

## 小车配置

| 模块 | 入门版硬件 | 在采样任务中的作用 |
| --- | --- | --- |
| 底盘 | A1 阿克曼底盘，2 台霍尔编码减速电机驱动，前轮舵机转向 | 沿弧线转弯，空间不足时交替前进和倒车完成调头 |
| 主控 | 树莓派 5，64 GB 存储卡 | 在 Docker 中运行 ROS 2 Humble，负责建图、导航、视觉识别和任务调度 |
| 运动控制 | RRC Lite 控制器（STM32F407），板载 IMU | 控制电机和舵机，回传轮速和惯性数据 |
| 激光雷达 | MS200 飞行时间（ToF）激光雷达 | 扫描周围障碍物，为二维建图、避障和近距离停车提供距离数据 |
| 视觉 | 安装在机械臂末端的 USB 单目相机 | 随机械臂扫视寻找红块，靠近后切换到下视角，用标定好的抓取点对准红块 |
| 机械臂与夹爪 | 六自由度机械臂，6 个 HX-06L 总线舵机 | 夹起样件，通过 10 号夹爪舵机的位置反馈确认夹持，返航后松爪 |
| 供电 | 7.4 V、2200 mAh 锂电池 | 为底盘、主控和机械臂供电 |

入门版的单目相机没有深度图。演示中，相机能看到瓶后的红块，雷达却测到前方有障碍。小车因此先绕到瓶侧，再用相机重新对准红块。

硬件规格参考随车《机器人快速使用指南》中的阿克曼入门版清单（第 13 页）、底盘说明（第 87 页）和硬件介绍（第 1.8 节）。软件版本和接口见[实车部署说明](docs/robot.md)。

## 在电脑上运行仿真（可选）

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
| [阿克曼入门版从零上手](docs/robot.md) | 接线开机、Wi-Fi 和登录、切换底盘、上传、建图、抓取标定、采样与排错 |
| [仿真与测试](docs/simulation.md) | 场景说明、操作方法、通过标准 |
| [验收记录](docs/results.md) | 录像时间点、夹爪读数、回程日志、离线结果 |
| [调试工具](tools/slam_check.py) 与 [配置](config/) | 静止雷达检查、RViz 视图、可选 ArUco 标记 |
| [开发说明](CONTRIBUTING.md) · [资料说明](NOTICE.md) | 修改与复测流程、外部依赖及发布范围 |
