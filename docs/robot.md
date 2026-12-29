# LanderPi A1 阿克曼入门版 · 从开箱到第一次采样

[项目首页](../README.md) · [实车演示](../media/demo.mp4) · [验收记录](results.md) · [控制原理](architecture.md)

这条路线适用于 **Windows 电脑 + 随车预装系统的树莓派 5 + MS200 雷达 + 机械臂末端的 USB 单目相机**。电脑直接连小车热点，用 VNC 操作车载桌面，用 SCP 传两个文件。全程无需路由器、手机 App 或电脑端 ROS 2，也不用先跑仿真。

**第一次使用**　[准备电脑](#1-准备电脑) → [接线开机](#2-接线充电和开机) → [连热点和桌面](#3-连接热点和远程桌面) → [选阿克曼](#4-切换到阿克曼入门版) → [上传](#5-把两个脚本传到车上) → [自测](#6-在车上做静止检查) → [建图和导航](#7-启动建图和导航) → [采样](#8-完成第一次采样) → [收车](#9-停止和关机)

**程序已经传过**　重新开机后从第 3 步连接，确认车型仍正确，代码没变就跳过上传。可直接看首页的[实车四步启动](../README.md#实车四步启动)。遇到问题先看[故障排查](#故障排查)。

## 默认连接信息

| 你在做什么 | 名称或地址 | 用户名 | 出厂密码 |
| --- | --- | --- | --- |
| 在电脑 Wi-Fi 列表里连小车 | 以 `HW` 开头，通常形如 `HW-xxxxxxxx`，后缀看实机 | 无需用户名 | `hiwonder` |
| 在 VNC Viewer 中打开小车桌面 | `192.168.149.1` | `pi` | `raspberrypi` |
| 用 SSH 登录或用 SCP 传文件 | `pi@192.168.149.1` | `pi` | `raspberrypi` |

**这些是原厂直连模式（AP）的默认值。** 见随车《机器人快速使用指南》第 42、70、75 页和[厂商连接说明](https://wiki.hiwonder.com/projects/LanderPi/en/latest/docs/1_LanderPi_User_Manual.html#_1-4-2-connecting-to-the-remote-device)。密码全小写，板子密码末尾还有 `pi`。仅在自己的设备和可信网络上使用。建议首次连接后更改默认密码，后续步骤使用改过的密码。不要把新密码写进代码、截图或公开日志。

如果小车已连上路由器（STA 模式），电脑也连同一个局域网，从路由器的设备列表查询小车当前 IP。把下文的 `192.168.149.1` 换成查到的地址。第一次使用建议保持 AP 直连。

## 1. 准备电脑

**还连着互联网时完成这三件事。** 连上小车热点后，电脑可能暂时打不开 GitHub。

1. [下载项目 ZIP](https://github.com/jixieer/landerpi-mars-sampler/archive/refs/heads/main.zip)，右键选「全部解压」。打开解压后的文件夹，直到能同时看到 `README.md`、`src` 和 `docs`。用文本编辑器打开 `docs/robot.md` 就能离线看本页。
2. 在电脑上安装 **VNC Viewer**。优先用随车资料提供的版本，也可查看 [RealVNC 的 Windows 下载页](https://www.realvnc.com/en/connect/download/viewer/windows/)。提前打开一次，完成客户端初始设置。后面要输入小车 IP 的地方是远程连接地址栏。
3. 在刚才能看到 `src` 的文件夹里，单击文件资源管理器地址栏，输入 `powershell`，按回车。把下方每一行复制到这个窗口，按回车执行。后面上传时保留这个窗口。

```powershell
Get-Command ssh, scp
Get-Item .\src\mars_mission.py, .\src\straight_pick_demo.py
```

应看到 `ssh.exe`、`scp.exe` 和两个 Python 文件。找不到命令时，在 Windows 设置中搜索「可选功能」，添加「OpenSSH 客户端」，再重新打开 PowerShell。详见 [Microsoft 安装说明](https://learn.microsoft.com/zh-cn/windows-server/administration/openssh/openssh_install_firstuse)。找不到文件时先核对解压目录。

## 2. 接线、充电和开机

1. **断电核对硬件。** 整车已装好可直接检查接头。散件请对照随车指南第 13 页清单、第 26–30 页阿克曼装配图和第 38 页接口图，或打开[厂商装配图](https://wiki.hiwonder.com/projects/LanderPi/en/latest/docs/1_LanderPi_User_Manual.html#_1-2-1-assembly-instructions)。先装风扇和预装系统的 SD 卡，再固定树莓派 5 与 RRC Lite 控制器。原装卡已有镜像，正常使用不用格式化或刷机。
2. 按图核对电机、转向舵机、机械臂总线、树莓派供电、STM32 通信线、雷达供电和数据线。入门版按第 29 页末尾开始的「入门版」步骤装 **USB 单目相机**，把线束固定在车轮和关节活动范围外。核对电池接口方向后再接上电池。
3. **开关拨到 OFF**，使用随车充电器接电池充电口。充电时红灯，充满转绿后拔掉充电器。禁止边充边跑。详见[原厂充电说明](https://wiki.hiwonder.com/projects/LanderPi/en/latest/docs/1_LanderPi_User_Manual.html#_1-3-1-charging-instructions)。
4. 把车放在平整开阔的地面上，避开桌边、台阶和线缆。让机械臂有展开空间，夹爪内不放东西，人员退开。打开车身右侧开关，等待蜂鸣器**短鸣一声**，观察雷达是否旋转。刚亮蓝灯时系统可能还没启动完。

## 3. 连接热点和远程桌面

1. 打开 Windows 的 Wi-Fi 列表，找到刚开机的那辆车发出的 `HW` 热点，输入 `hiwonder`。如果附近有多辆同款车，先逐台开机确认后缀。出现「无 Internet」时保持连接。
2. 打开 **VNC Viewer**，在地址栏输入 `192.168.149.1`，按回车。如果出现首次连接提示，先核对所连热点和设备地址。若提示连接未加密，仅在确认是自己的直连设备后继续。
3. 在小车的身份验证框中填 `Username` 为 `pi`、`Password` 为 `raspberrypi`，点 `OK`。成功后应看到树莓派桌面上的 `Tool`、`slam` 等图标。这里用的是小车账户，和 Viewer 客户端自身的账号分开。

**后面会用到三个窗口。** 先认清它们，尤其是桌面上的两个终端。可对照随车指南第 77 页或[厂商终端图示](https://wiki.hiwonder.com/projects/LanderPi/en/latest/docs/1_LanderPi_User_Manual.html#_1-4-4-system-command-line-terminals)。

| 窗口 | 从哪里打开 | 在这里做什么 |
| --- | --- | --- |
| 电脑 PowerShell | 第 1 步打开的 Windows 窗口，提示符以 `PS` 开头 | 运行 `ssh` 和 `scp` |
| 树莓派系统终端 | VNC 桌面顶部工具栏的黑色 `>_` 图标，或通过 SSH 登录 | 用户 `pi`，看上传目录和恢复 App 服务 |
| ROS 2 终端 | 双击 VNC 桌面上的红色分屏终端图标 | 进入原厂 Docker 容器，用户 `ubuntu`，执行自测、导航和采样命令 |

## 4. 切换到阿克曼入门版

**即使实物是阿克曼，原厂镜像也可能预设为麦轮。** 先核对再让车动。参见随车指南第 38、76–77 页和[厂商切换步骤](https://wiki.hiwonder.com/projects/LanderPi/en/latest/docs/1_LanderPi_User_Manual.html#_1-4-3-switching-robot-configurations)。

1. 双击 VNC 桌面的齿轮图标 `Tool`，弹出 `Execute File` 时选 `Execute`。
2. 在「机器人类型」里选 **`LanderPi_Acker`**。核对「雷达」为 `MS200`，相机为 `usb_cam`。部分版本的相机选项叫「深度摄像头」，本车仍选 USB 单目。手册里的麦轮和 `aurora` 是其他配置的截图。
3. 修改后依次点 **保存 → 生效 → 退出**，等蜂鸣器短鸣。若原本就正确，直接退出。关闭旧的 ROS 2 终端，重新双击红色终端图标，让新设置生效。
4. 在新开的 **ROS 2 终端**查看欢迎信息，或执行下面两行。

```bash
whoami
printenv MACHINE_TYPE LIDAR_TYPE DEPTH_CAMERA_TYPE ROS_DOMAIN_ID ROS_DISTRO
```

本项目实车镜像为 V1.0.0（2026-05-26）。对应的输出依次为 `ubuntu`、`LanderPi_Acker`、`MS200`、`usb_cam`、`0`、`humble`。欢迎信息里前三个硬件字段简写为 `MACHINE`、`LIDAR`、`CAMERA`。如果看到 `pi`，请换到红色 ROS 2 终端。如果还是麦轮或其他相机，先检查设置和镜像版本。

## 5. 把两个脚本传到车上

**先在电脑 PowerShell 登录一次。** 如果你用的是局域网，在这里改一次 IP 即可，后面的上传会复用它。只想操作桌面时，保持 VNC 连接即可。

```powershell
$robot = '192.168.149.1'
ssh "pi@$robot"
```

首次出现主机指纹时，先核对设备。可以在 VNC **树莓派系统终端**用下方命令查看这台车的 SSH 公钥指纹，按相同算法比对。确认一致后，回到 PowerShell 输入 `yes` 并回车。若提示已有指纹发生变化，先确认是否换车或重刷过镜像。

```bash
for key in /etc/ssh/ssh_host_*_key.pub; do
  ssh-keygen -lf "$key"
done
```

接着在 PowerShell 的密码提示处输入板子密码 `raspberrypi`，按回车。输入时屏幕上**没有字符或星号**，这是正常现象。登录后，这个窗口里的命令就会在树莓派上运行。

**在刚登录的 SSH 窗口**检查用户和目录。

```bash
whoami
ls -la /home/pi/docker/tmp/
```

应显示 `pi` 和目录内容。若目录不存在，先确认用了同款原厂镜像及其共享目录。若已有同名脚本，先在 VNC 文件管理器里复制一份到别处，下面的上传会覆盖同名文件。检查完输入下面的命令返回 Windows。

```bash
exit
```

**看到 `PS` 提示符后**，在同一个 PowerShell 窗口上传。下面两种写法**只选一种**，再次询问密码时用板子密码。

**方式一 · 下载本仓库后推荐使用相对路径**

按第 1 步在能看到 `README.md` 和 `src` 的文件夹里打开 PowerShell。`.` 代表当前文件夹，所以无论项目解压到 C 盘、D 盘还是其他盘，都可以直接用下方命令。`$robot` 使用本节开头设置的 IP，如果重新打开了 PowerShell，请先重新设置该变量。

```powershell
scp .\src\straight_pick_demo.py .\src\mars_mission.py "pi@${robot}:/home/pi/docker/tmp/"
```

**方式二 · 两个脚本单独存放时使用绝对路径**

下面是原实车开发电脑的示例。**`F:\prj_smartcar\` 只是示例目录，请把两处本地路径都换成自己电脑上对应文件的实际路径。** 可以在文件资源管理器中按住 Shift 右键单击文件，选择「复制文件地址」或「复制为路径」。路径里有空格时保留每个文件路径两侧的英文双引号。

```powershell
scp f:\prj_smartcar\straight_pick_demo.py f:\prj_smartcar\mars_mission.py pi@192.168.149.1:/home/pi/docker/tmp/
```

读这条命令时，`scp` 后面的前两项是**电脑上的两个源文件**，最后一项是**小车上的目标位置**。`pi` 是树莓派用户，`192.168.149.1` 是直连地址，使用局域网时换成小车实际 IP。冒号后的 `/home/pi/docker/tmp/` 是原厂镜像的接收目录，电脑换盘符时这一段保持不变。

两个进度条都到 `100%` 后，切回 VNC。主程序会从同一目录加载抓取脚本，两个都要传。电脑端的仿真、测试与文档不用上传。

| 同一份文件 | 树莓派系统终端或 SSH 中的位置 | ROS 2 终端中的位置 |
| --- | --- | --- |
| 任务主程序 | `/home/pi/docker/tmp/mars_mission.py` | `~/shared/mars_mission.py` |
| 视觉抓取 | `/home/pi/docker/tmp/straight_pick_demo.py` | `~/shared/straight_pick_demo.py` |

## 6. 在车上做静止检查

切到 **VNC 红色 ROS 2 终端**。从这里开始，除特别标明的地方外，命令都在这种终端里执行。

```bash
ls -l ~/shared/mars_mission.py ~/shared/straight_pick_demo.py
python3 ~/shared/mars_mission.py --self-test
```

应列出两个文件，并看到 `ALL 47 SELF-TESTS PASSED`。这个自测不会驱动车轮或机械臂，只检查程序逻辑。再检查车上的软件包、阿克曼导航配置和四个原厂动作文件。

```bash
python3 -c "import numpy, cv2, cv_bridge, rclpy, tf2_ros, nav2_msgs, nav_msgs, action_msgs, geometry_msgs, sensor_msgs, servo_controller, servo_controller_msgs, ros_robot_controller_msgs"
ls -l /home/ubuntu/ros2_ws/src/navigation/config/nav2_params_ack.yaml
ls -l /home/ubuntu/ros2_ws/src/navigation/launch/include/bringup.launch.py
for action in init navigation_pick_init navigation_pick_debug navigation_pick; do
  ls -l "/home/ubuntu/software/arm_pc/ActionGroups/$action.d6a"
done
```

第一行正常时没有输出。后面应列出两个导航文件和四个 `.d6a` 文件。若出现 `ModuleNotFoundError` 或 `No such file or directory`，先排查终端和原厂镜像。**不要在车上安装仓库的 `requirements.txt`**，它给电脑端仿真用，车上使用镜像配套的 NumPy、OpenCV 和 ROS 2。

## 7. 启动建图和导航

**先打开桌面的 `slam`，再用终端 A 运行 Nav2，最后用终端 B 启动 mission。** SLAM 提供地图和车身位置，Nav2 负责规划路线和导航。主程序依赖这两项服务，运行期间三个窗口都要保留。

先准备好试跑场地。把车停在起点，车头朝向开阔区域，用胶带在车旁标记起点和方向。前方地面放一块夹爪能夹住的红色方块，先让它清晰可见，移开其他红色物体和障碍。给车头、两侧和车尾都留出转弯及倒车空间。全程有人看护，确保能及时切断车身电源。

> **从这里开始，机械臂可能动作。** 清空夹爪，手和线缆远离关节与车轮。退出手机遥控和其他控制程序，手柄放在一边。小车会倒车，后方有雷达盲区。不要站在车尾，也不要在自动运行时给 RViz 发送导航目标。

### 7.1 释放硬件并打开地图

1. 原厂镜像默认会启动 App 服务，占用硬件。按随车指南第 112 页，在 **ROS 2 终端**执行下面的停止命令。只在开始建图前做一次。已经关闭该服务的车可跳过。

```bash
~/.stop_ros.sh
```

2. 回到 **VNC 桌面**，双击 `slam`，在 `Execute File` 弹窗点最左边的 **`Execute`**。系统会打开几个终端，保留它们。等 RViz 地图窗口出现，检查车旁是否有与墙面、障碍物相符的轮廓。可对照随车指南第 79 页或[厂商建图界面](https://wiki.hiwonder.com/projects/LanderPi/en/latest/docs/1_LanderPi_User_Manual.html#_1-5-1-mapping)。
3. 本项目用 `slam_toolbox` 在线建图。看到起点周围的局部地图后继续，保持建图运行，无需先走完整个房间、保存地图或再双击桌面的 `navigation`。

### 7.2 在 ROS 2 终端 A 启动 Nav2

重新双击红色终端图标，记作 **A**。复制下面一整行并回车，使用阿克曼专用参数。启动后终端持续打印日志是正常的。保持 A 运行，等待导航节点启动。

```bash
ros2 launch /home/ubuntu/ros2_ws/src/navigation/launch/include/bringup.launch.py rtabmap:=true use_teb:=true params_file:=/home/ubuntu/ros2_ws/src/navigation/config/nav2_params_ack.yaml
```

### 7.3 在 ROS 2 终端 B 确认数据

再开一个红色终端，记作 **B**。执行下面三行，对照表格检查。

```bash
ros2 topic list
ros2 action list
ros2 service list
```

| 在哪里看 | 应找到的名称 | 用途 |
| --- | --- | --- |
| topic | `/map`、`/scan`、`/odom` | 建图、雷达、里程计 |
| topic | `/controller/cmd_vel`、`/ros_robot_controller/pwm_servo/set_state` | 行驶与转向 |
| topic | `/ascamera/camera_publisher/rgb0/image`、`/ascamera/camera_publisher/rgb0/camera_info` | USB 单目画面与相机参数，原厂驱动沿用了 `ascamera` 名称 |
| topic | `/servo_controller` | 机械臂控制 |
| action | `/navigate_to_pose` | Nav2 接收导航目标 |
| service | `/ros_robot_controller/bus_servo/get_state` | 读取 10 号夹爪舵机状态 |

话题存在还要确认有数据。在 **B 中逐条运行**下面的命令。每一条都会持续输出，观察几秒，按 **Ctrl+C** 结束当前查看命令，再输入下一条。前两条应持续显示非零频率，最后一条应反复输出 `Translation` 和 `Rotation`，表示能在地图里定位车身。

```bash
ros2 topic hz /scan
ros2 topic hz /ascamera/camera_publisher/rgb0/image
ros2 run tf2_ros tf2_echo map base_footprint
```

**新车建议先做一次[抓取落点检查](#抓取落点检查与标定)**，尤其是自己安装过单目相机或机械臂时。完成后退出抓取调试窗口，保持建图和 A 运行，再回到 B。

## 8. 完成第一次采样

**先清空夹爪，让所有人离开车和机械臂的活动范围。** 确认红块已摆好，车尾仍然畅通，抓取调试程序已退出。运行下方命令后，程序会记录起点、让机械臂复位并测量空爪基准。**按 `g` 之前机械臂就会动。**

确认桌面 SLAM 和终端 A 的 Nav2 都还在运行。在 **ROS 2 终端 B** 执行下面这行。`~` 代表容器用户的主目录，直接输入 `~/shared/`，前面不要加反斜杠。主程序会自动加载同目录的 `straight_pick_demo.py`，采样时只启动主程序。

```bash
python3 ~/shared/mars_mission.py
```

1. 等待 `[初始化完成]` 和 `[系统就绪]`。此时应能看到相机预览。画面或硬件异常时，按 `q` 退出检查。
2. 点击 B 窗口，切到英文输入法，按小写 `g` 开始。车会扫视、搜索并靠近红块，可能倒车调整方向。不要移动小车、推它转弯或伸手扶正红块。
3. **需要中止时，在 B 按 Ctrl+C。** 观察车轮和机械臂是否停下，遇到失控或断连时由现场人员在安全位置切断电源。关闭 VNC 窗口不会停止车上的进程。
4. 对照下表判断本轮是否成功。先跑通无遮挡的单块任务，再参考[实车录像](../media/demo.mp4)放置高过雷达扫描面的稳定障碍，给侧面留出绕行空间。

| 阶段 | 终端提示 | 现场确认 |
| --- | --- | --- |
| 抓取 | `[抓取结果] grasped` | 红块被夹住并离地。若出现 `grip_uncertain`，需要目视核对 |
| 返航 | `[返航完成]` 及状态、位置偏差 | 车回到起点标记附近，夹爪仍持样。地图偏差和现场尺量分开记录 |
| 放置 | `[放置完成]` | 夹爪松开，红块留在起点附近的车前地面，机械臂复位 |

一轮结束后按 `q` 退出。按 `r` 会**直接开始下一轮**，程序会尝试以当前位置作为新起点。需要重新布置场地时，先按 `q` 退出并确认设备停止。要比较多轮结果，可用[复测表](trial-record.csv)记录。

## 9. 停止和关机

1. 先退出 B 的主任务或抓取调试程序，确认底盘和机械臂已停稳。再到 A 按 `Ctrl+C` 停止 Nav2，等它退出。最后停止 `slam` 打开的建图进程，关闭 RViz 和对应终端。
2. 若还要使用 App 或手柄，在桌面顶部的**树莓派系统终端**执行下方命令恢复原厂服务，保持周围空旷。直接关机可跳过。参见[厂商自启服务说明](https://wiki.hiwonder.com/projects/LanderPi/en/latest/docs/1_LanderPi_User_Manual.html#_1-9-2-enabling-and-disabling-the-auto-start-service)。

```bash
sudo systemctl restart start_app_node.service
```

3. 正常收车时，在树莓派桌面菜单选择关机（`Shutdown`）。等系统完全关机后，再把车身开关拨到 `OFF`。

## 抓取落点检查与标定

新装相机、换过机械臂，或车总是对准后抓偏时做这一步。已验证过的车可保留原有标定。程序从容器内的 `~/.landerpi_pick_calibration.json` 读取本车数据。没有该文件时，中心档默认落点为 640 × 480 画面中的 `(300, 372)`，不保证适合每台车。

1. 完成第 7 步，保留相机、底盘、机械臂驱动和建图，确保没有主任务或导航目标在执行。在 **ROS 2 终端 B** 备份已有标定。若没有旧文件，命令会直接结束。

```bash
cal="$HOME/.landerpi_pick_calibration.json"
if [ -f "$cal" ]; then
  cp -p "$cal" "$cal.bak-$(date +%Y%m%d-%H%M%S)"
fi
```

2. 腾空机械臂活动范围，在 B 启动调试程序。它会先移动到观察姿态。`--no-reverse` 只关闭调试程序的自动倒车，**调试时不要按 `g` 启动车辆**。

```bash
python3 ~/shared/straight_pick_demo.py --no-reverse
```

3. 点击 **`LanderPi - Grip v2` 图像窗口**，使用英文输入法。空闲时按 `2` 选中间档，再按 `d`。机械臂会下探并张开夹爪，显示 `put block under open claw`。仅检查姿态可按 `r` 回到观察姿态，再按 `q` 退出。
4. 需要保存新落点时，等机械臂完全静止，再用工具从侧面把红块放在张开的两爪正中下方。手和工具全部撤离后按 `c`。机械臂会抬起，程序根据画面测量红块中心。
5. 看到 `Base 2 saved at` 才表示已写入文件。若显示 `calibrated for this run`，只在这次调试进程中有效，先查文件写入权限。若显示 `Red block not stable`，检查光照和红块是否被遮挡，重新按 `d`、摆放、撤离、按 `c`。
6. 中心档完成后，可按需对 `1`、`3` 两个偏转档分别重复测量。按 `q` 退出，确认机械臂已停稳，把样件重新摆回试跑位置，再回到[第 8 步](#8-完成第一次采样)。默认采样无需 ArUco 标记，[4×4 ID 0 标记](../config/aruco_4x4_50_id0.png)只供单独调试腕部方向时参考。

## 故障排查

| 现象 | 先做什么 |
| --- | --- |
| 没有 `HW` 热点 | 等开机短鸣，确认供电。若蓝色 LED1 常亮，可能已进局域网模式。确定要切回直连时，按随车指南第 42 页长按扩展板 `KEY1` 约 5–10 秒，等蓝灯闪烁后重新搜热点。切换会断开原网络。若仍异常，关机断电后再检查 SD 卡 |
| 连上 Wi-Fi 但 VNC 或 SSH 超时 | 确认 Windows 没有切回其他 Wi-Fi。直连时在电脑 PowerShell 运行 `Test-NetConnection 192.168.149.1 -Port 5900` 检查 VNC，把 `5900` 换为 `22` 检查 SSH。局域网模式要替换 IP。`TcpTestSucceeded` 为 `True` 表示该端口可连接 |
| 密码不对或 `Permission denied` | Wi-Fi 用 `hiwonder`，板子用户名 `pi`、密码 `raspberrypi`。确认大小写、输入法和实际改密情况。SSH 密码输入没有回显 |
| 上传时报 `stat local` 或本地文件不存在 | 在 PowerShell 执行 `Get-Location` 看当前目录，再执行 `Get-Item .\src\straight_pick_demo.py, .\src\mars_mission.py`。能列出两个文件再用相对路径上传。脚本另存时用第 5 步的绝对路径写法 |
| 上传成功却找不到文件，或 `ros2: command not found` | `whoami` 检查所在窗口。`pi` 看 `/home/pi/docker/tmp/`，红色 ROS 2 终端的 `ubuntu` 看 `~/shared/`。两侧都核对文件名及大小 |
| `Missing factory actions` 或找不到相机、夹爪 | 核对第 6 步的动作文件和第 7 步的图像、控制话题、夹爪服务。确认已退出其他占用硬件的程序。检查接线前先关机断电 |
| 约 20 秒后提示 `就绪超时` | `map=MISSING` 检查桌面建图，`tf=MISSING` 检查 `map → base_footprint`，`nav2=MISSING` 检查终端 A。两个 ROS 2 终端的 `ROS_DOMAIN_ID` 应相同 |
| 没有相机预览或按键没反应 | 先检查图像频率。主程序在 B 里接收按键，标定程序在图像窗口接收按键。仅显示有问题时，主程序可加 `--no-camera-window`，视觉和机械臂仍会运行 |
| 红块可见但车停车、返航失败或反复调头 | 查看近障、地图边界和车尾空间。先中止任务并确认停稳，再清理场地。若显示 `[暂不放置]`，车可能仍夹着红块，别直接启动下一轮 |

需要进一步排查时，[静止雷达检查](../tools/slam_check.py)和 [RViz 配置](../config/slam_lite.rviz)使用 `/scan_raw`，主任务读取 `/scan`。主程序的 `--explore-only` 会让车探索和返航，静止自测请用 `--self-test`。
