# 离线仿真与回归

[项目首页](../README.md) · [架构](architecture.md) · [本次测试输出](offline-run.txt)

## 运行方式

按首页建立虚拟环境并安装 `requirements.txt`，从仓库根目录执行。下面的 `python` 表示该环境使用的解释器。

```bash
python scripts/check.py --quick
python scripts/check.py
python src/mars_sim_viz.py --scenario bottle_edge_return
```

快速检查包括脚本语法、[8 项回归测试](../tests/test_mission.py)和主程序内置自测。完整检查还会启动无界面仿真，运行时间取决于电脑性能。命令返回非零退出码代表有检查未通过。按需单独执行各阶段。

```bash
python -m unittest discover -s tests -v
python src/mars_mission.py --self-test
python src/mars_sim_viz.py --test
```

主程序和仿真内置检查使用 Python 断言。单独运行时不要加 `-O`。缺少 Tk 时可继续运行无界面检查。桌面端可用 `python -m tkinter` 检查图形支持，Linux 发行版可能需另装 `python3-tk`。

## 如何复现瓶子遮挡

在默认场景中观察瓶子、红块和起点的位置。按空格开始，在识别红块时暂停，关闭“真实红块”和“真值墙”，对照地图和日志查看任务程序实际获取的观测。按 `s` 单步执行，检查小车绕行后是否重新锁定红块。按 `r` 保留当前布局并重置，随后按空格重新开始。

自定义场景用 `python src/mars_sim_viz.py --scenario custom_arena`。启动前选择画墙或擦墙，左键拖动编辑，右键在空地放置目标。可清除目标测试空场返航。

## 场景与基准结果

表中误差来自 [Windows 离线检查](offline-run.txt)。八个完整场景均到达 `DONE`，且碰撞计数为零。

| 场景参数 | 主要检查点 | 放置 | 返航误差 |
| --- | --- | :---: | ---: |
| `bottle_edge_return` | 瓶后红块、地图边缘起步与返回 | 是 | 7.9 cm |
| `moving_passby` | 行进中短暂看到侧方红块 | 是 | 7.7 cm |
| `wall_glare_noise` | 红色杂物与反光误检 | 是 | 7.7 cm |
| `obstacle_block` | 绕过障碍后重新锁定 | 是 | 7.5 cm |
| `wall_block` | 墙体遮挡下接近样件 | 是 | 7.8 cm |
| `narrow_corridor` | 窄通道内转向 | 是 | 7.8 cm |
| `empty_coverage` | 无样件时空手返回，覆盖率 88.8% | 否 | 7.9 cm |
| `u_pocket` | U 形区域脱困返航 | 是 | 7.6 cm |

无界面运行对以上场景使用种子 42。每个场景要求无碰撞、返航误差不超过 25 cm。有目标时必须完成放置，空场不得放置，且空场覆盖率至少为 85%。

第九项日志名为 `custom_blind`。它在 `custom_arena` 中用种子 7 随机放置目标，检查初始化时任务程序没有目标记忆。该项只检查启动状态，不计入完整返航次数。程序还会检查调度和模拟抓取代码是否直接访问目标真值属性。

## 模型边界

仿真使用 5 m × 4 m 栅格场地，分辨率为 5 cm。建模包含转弯半径、刹车滑行、雷达盲区、不同物体高度、相机延迟、运动模糊和反光干扰。它以模拟检测框和地图反馈驱动任务程序。相机颜色识别、实际舵机夹持力、轮胎打滑以及原厂 Nav2 的行为仍需实车验证。
