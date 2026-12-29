# 5090 配对验证｜GPT-6.3 用多视角 RGB 定位能改善抓放吗？

**方案 A 可以完成抓放，暂时保留直接 XYZ 主基线。** 在 `stack_bowls` 同一布局的四对首试里，两组均 **4/4 抓起、4/4 持物至松爪、4/4 完成两碗嵌套**。方案 A 的抓点在 T2 和 T3 间更接近，零步规划受阻从两次降到零次。样本只有一个布局，成功率已经到顶，尚无法证明方案 A 能提升完整任务成功率或绝对定位精度。未启动正式矩阵。

[28 秒并排回放](../outputs/robodojo_rgb_triangulation/qa/paired.mp4) · [每次请求的点选和坐标](../outputs/robodojo_rgb_triangulation/qa/points.csv) · [逐试次结果](../outputs/robodojo_rgb_triangulation/qa/trials.csv) · [复现说明](../experiments/robodojo_rgb_triangulation/README.md)

## 物理结果

控制步包含每次 13 步的共同观察动作。点击步数可查看该次的闭夹、试抬、搬运、松爪及末帧。视频按控制步同步，左为直接 XYZ，右为方案 A。

| 分组与方向 | 直接 XYZ 步数 | 方案 A 步数 | 原生得分 XYZ / A | 回放起点 |
|---|---:|---:|---:|---:|
| S3_T2 左 → 中 | [132](../outputs/robodojo_rgb_triangulation/qa/left_T2_xyz_review.jpg) | [146](../outputs/robodojo_rgb_triangulation/qa/left_T2_rgb_review.jpg) | 15 / 15 | 0.00 s |
| S3_T2 右 → 中 | [152](../outputs/robodojo_rgb_triangulation/qa/right_T2_xyz_review.jpg) | [129](../outputs/robodojo_rgb_triangulation/qa/right_T2_rgb_review.jpg) | 15 / 15 | 7.04 s |
| S3_T3 左 → 中 | [146](../outputs/robodojo_rgb_triangulation/qa/left_T3_xyz_review.jpg) | [135](../outputs/robodojo_rgb_triangulation/qa/left_T3_rgb_review.jpg) | 15 / 15 | 14.32 s |
| S3_T3 右 → 中 | [145](../outputs/robodojo_rgb_triangulation/qa/right_T3_xyz_review.jpg) | [131](../outputs/robodojo_rgb_triangulation/qa/right_T3_rgb_review.jpg) | 15 / 15 | 21.36 s |
| **合计** | **575** | **541** | **各 4 次嵌套** | |

本次只让模型搬一只外碗。原生 15 分表示两只碗正确嵌套且夹爪张开。完整任务还要求三碗稳定嵌套并回位，因此 8 次原生完整成功标志均为 false。逐次核对三视角关键帧和[闭夹至松爪前的开度记录](../outputs/robodojo_rgb_triangulation/qa/retention.csv)，均看见碗跟随夹爪抬升并到达中碗，未观察到被动滑脱。开度只能辅助判断。这里的 4/4 是一次搬运的物理结果。

**直接 XYZ 有两次零步受阻，均由原执行器恢复。**

- [左臂 T2](../outputs/robodojo_rgb_triangulation/qa/left_T2_xyz_motion.csv) 的放置接近高度 0.962 m 未找到路径，改试 0.932 m 后成功。该次直接组总步数反而少 14 步，零步受阻次数与总步数并不等价。
- [右臂 T2](../outputs/robodojo_rgb_triangulation/qa/right_T2_xyz_motion.csv) 在第 98 步试抬后，0.944 m 抬升目标规划失败，首个 `grasp_at` 返回 TIMEOUT。下一次 `place_at` 在实测 XY 原地补抬至约 0.905 m，再横移和释放。方案 A 四次都未出现零步受阻。这里只计零步且 blocked 的回执，常规 20 步分段执行不算。两组抓点和高度不同，不能把规划差异全部归因于定位方法。

![左臂 T2 同步 RGB 点选和抓放结果](../outputs/robodojo_rgb_triangulation/qa/example.jpg)

## 能说得多精确？

**不同工具等级下，方案 A 请求的抓取坐标更接近。** 表中为同侧 T2 与 T3 各一次世界系 TCP 请求的三维欧氏距离，单位 mm。[分轴明细](../outputs/robodojo_rgb_triangulation/qa/t2_vs_t3.csv)

| 同侧两次请求的间距 | 直接 XYZ | 方案 A |
|---|---:|---:|
| 左臂抓取 | 5.39 | 2.83 |
| 右臂抓取 | 18.63 | 2.10 |
| 左臂摆放 | 18.81 | 12.35 |
| 右臂摆放 | 24.70 | 13.53 |

右臂首抓的 Y 坐标，直接组分别为 −5 和 −22 mm，方案 A 为 −41.36 和 −41.30 mm。两个 T 条件各只有一次观测，这个差距描述跨条件一致性，不足以估计重复试验方差。没有物体真值，无法据此判断谁更接近最优抓点。**放置仍需要模型判断高度**。例如左臂两次选出的支撑锚点 Z 只差约 0.18 mm，但 GPT 给出的竖直偏移分别为 +32 和 +20 mm，最终释放高度相差约 12.18 mm。

方案 A 共 4 个抓取点和 4 个放置点，8/8 通过预设几何检查，未使用单视图估计或 XYZ 兜底。两射线夹角为 26.50°–45.18°，射线间最短距离的最大值为 7.53 mm。16 个视图重投影残差的中位数为 0.45 px，最大 3.33 px，发生在[右臂 T2 放置](../outputs/robodojo_rgb_triangulation/qa/right_T2_rgb_place.jpg)。残差衡量两视图几何一致性，错配到相似特征仍可能通过。

另外做了两项独立于任务评分的检查。

1. 用公开机器人几何和人工标记的夹指角点验证标定。16 个[单视图投影](../outputs/robodojo_rgb_triangulation/calibration/projection.json)偏差最大 1.16 px，8 对[指尖三角定位](../outputs/robodojo_rgb_triangulation/qa/fingertip_check.csv)相对本体推算的偏差中位数 0.65 mm、最大 1.44 mm。标记来自近场指尖，不能外推为碗沿精度。
2. 将 4 个抓取锚点投到模型可见、但没有参与该点几何求解的另一台腕相机。事后在 RGB 三通道都高于 190 的亮轮廓中测最近距离，人工确认对应外碗碗沿，结果为 0.53–2.13 px。阈值 175 和 205 的复核也保留在[第三视角记录](../outputs/robodojo_rgb_triangulation/qa/third_view.csv)。最近轮廓不能验证沿碗沿方向的误差。可对照[左侧](../outputs/robodojo_rgb_triangulation/qa/left_T2_rgb_other.png)和[右侧](../outputs/robodojo_rgb_triangulation/qa/right_T3_rgb_other.png)。这些图像分析没有回传给策略。

## 实验边界

在同一台 RTX 5090 上用 GPT-6.3（`gpt-6.3-astra`，medium）做了四对独立仿真。每对同时启动两个进程，方向和工具等级固定。每个试次只尝试一次搬运，主动停止、无解、滑脱和失败均保留。这个子任务把“先搬哪只碗”固定下来，便于比较定位和抓放。T2 使用原 `grasp_at`，若仍可能持物则允许一次 `place_at`。T3 使用原 `pick_place_at`。相同侧的 T2 与 T3 仍有信息差，T2 放置前能再看一帧，T3 必须在首帧同时指定抓放点。

- **为什么两组都增加观察动作**　[复位头视](../outputs/robodojo_rgb_triangulation/calibration/home/head.png)可见三只碗，[左腕](../outputs/robodojo_rgb_triangulation/calibration/home/left_wrist.png)和[右腕](../outputs/robodojo_rgb_triangulation/calibration/home/right_wrist.png)各自只能看清一只外碗。双方都通过 CuRobo 让空闲臂第一关节向内转 35°，使[中碗进入另一台腕相机](../outputs/robodojo_rgb_triangulation/calibration/right35/right_wrist.png)。移动每次实耗 13 步，计入 800 步，模型首次决策时余 787 步。没有跳转位姿、预存其他集图像或给模型新增观察动作。结论仅适用于这套共同起姿。
- **唯一的处理差异**　直接组使用原 S3 系统提示和世界坐标。方案 A 在独立进程替换抓放参数格式与说明，GPT 从头视和自行选择的一台腕视中点同一可见物理特征，给出沿世界轴的局部毫米偏移和偏航角。求得表面锚点，加偏移得到 TCP，再交给原动作门禁、执行器和恢复逻辑。没有给模型提供物体尺寸或手写碗沿夹取偏移。偏移长度上限 100 mm，两个条件共用 TCP 范围检查。对照测量的是整套定位接口的效果，不能单独分离提示格式与三角算法的贡献。
- **观测与预算**　同一 `stack_bowls` 布局 0、seed 0、ARX X5 三路原始 RGB 640 × 480、同一任务指令、本体和本集回执。S3_T2 和 S3_T3 仍各有原来的 30 和 20 轮上限，单集 1200 秒、单次请求 180 秒。双方同样在首个子任务结束时返回。没有传入物体或目标位置真值、渲染深度、分割、隐藏状态或过去试次。评测器只在回调结束后给分，推理和几何模块均不读取分数。此处的公平性限于实际测过的两格，未验证其他 S×T 组合。

## 成本与审计

| 四次首试的合计 | 直接 XYZ | 方案 A |
|---|---:|---:|
| GPT 调用数 | 6 | 6 |
| 控制步，含共同观察 | 575 | 541 |
| 去掉共同观察后的执行步 | 523 | 489 |
| 输入 / 输出 token | 83,122 / 4,404 | 84,242 / 2,023 |
| 客户端请求耗时合计 | 290.47 s | 169.56 s |

方案 A 在四对中三对用步更少，总步数少 34 步，约 5.9%。[调用与执行成本](../outputs/robodojo_rgb_triangulation/qa/aggregate.json)来自实际日志。两组同时运行，客户端时间受网络、排队与生成长度影响，不可把这次的时延差当成固定加速比。四对总墙钟用时 9 分 08 秒，GPU 采样峰值为 19,225 MiB。试验完成后，本次启动的仿真与策略进程均已退出。

- [起始条件](../outputs/robodojo_rgb_triangulation/qa/audit.json)中四对的起始 TCP 位置和关节角差均为 0。各路独立渲染在 0–255 色阶的平均绝对通道差为 0.29–1.41。[首帧三只碗的 RGB 亮轮廓中心](../outputs/robodojo_rgb_triangulation/qa/starts.csv)在每对内最多相差 0.058 px。
- 独立单测 [Mac](../outputs/robodojo_rgb_triangulation/test_mac.txt) 和 [5090](../outputs/robodojo_rgb_triangulation/test_5090.txt) 均 18/18 通过。对 12 次调用、36 张输入图、94 条控制回执和三路共 3,372 张原生视频帧完成核对。两端从原始消息及同帧位姿重新解算所得[审计结果](../outputs/robodojo_rgb_triangulation/qa/verification.json)一致。无基础设施失败、未知执行结果或预算截断。
- [试验计划](../outputs/robodojo_rgb_triangulation/plan.txt)和[执行文件清单](../outputs/robodojo_rgb_triangulation/frozen_pilot.sha256)在首对运行前冻结。[主线 152 个文件](../outputs/robodojo_rgb_triangulation/baseline_after.sha256)在运行前后及 Mac、5090 间的清单哈希均为 `249a1adbda0fe462f8794d9bf4e2e2c12bbce91d050c061309e6988b799897f4`。使用的 RoboDojo 版本为 `d419d611ff7c5541be986c43e63420fa70e792c8`。[相机与本体文件校验](../outputs/robodojo_rgb_triangulation/rig.sha256) · [416 个原始文件校验](../outputs/robodojo_rgb_triangulation/raw.sha256) · [所有试次目录](../outputs/robodojo_rgb_triangulation/trials)

**判断**　方案 A 作为独立 RGB 几何消融可继续保留。当前不建议替换直接 XYZ 主基线。若后续需要验证收益，最有区分力的是固定同样的观察权限，在未用过的布局和更易滑脱的物体上预先分组，同时保留“找不到第二视角”这类失败。此次没有扩跑，也没有启动正式矩阵。
