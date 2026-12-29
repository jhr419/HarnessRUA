# RoboDojo 的三维定位需要深度吗？

**建议先验证标定后的多视角 RGB 定位，另设 RGB-D 上限对照。** 当前没有向模型或执行器提供物体与目标位置真值。深度很可能帮助确定接触面和放置高度，不能据此把滑脱全部归因于缺深度。这里仅分析已有记录和源码，没有为深度分析开启新观测、修改工具或重跑实验。参见[执行器复验报告](robodojo_p05_fix_verification.md)。

## 模型实际获得的观测

在 5090 的迁移、分支预验、任务 2b 和本轮 2c 四个结果目录中，[逐条核查](../outputs/robodojo_p05_verify/qa/position_input_audit.json)了有模型调用记录的 25 个非调试集、299 次请求、897 个图像引用。本轮两版共 4 集 36 次请求。全部为 `obs`，双臂本体数据里的 `xyz`、`quat_xyzw` 只出现在 `tcp_pose_world` 下。历史工具参数均能对应本集更早的模型输出。公开提示中给出工作台高度、底座位置和坐标约定，但不提供物体或目标的真值坐标。

工具中心点（TCP）位姿来自仿真机器人自身读数，模型还会看到初始 TCP、夹爪状态、动作回执和公开任务说明。物理引擎和评测器内部使用场景状态。独立回位和回放探针只重用旧的机械臂读数、模型动作参数，结果不回传给计分策略。[实际入口](../harness/src/harness_rua/runner/robodojo.py) · [观测适配器](../harness/src/harness_rua/adapters/robodojo_adapter.py) · [控制器启用 GT 的条件](../harness/src/harness_rua/tools/tier1_core.py)

|现象|诊断证据|深度可能带来的收益|
|---|---|---|
|抓取接触点不稳定|终版 T3 [第 6 轮](../outputs/robodojo_p05_verify/final/qa/d594/r6.jpg)夹爪在抬升前已闭到零，碗没有随之抬起。|较可能改善选点和插入高度，但需要识别薄缘及其两侧空隙。|
|已经夹到，随后滑脱|T3 [第 1 轮](../outputs/robodojo_p05_verify/final/qa/d594/r1.jpg)开度从 5.72 经 1.62 降到 0 mm，第 62 步离爪，尚未横移。|能帮助选更合适的接触点和方向。仍受夹持几何、接触条件和运动影响。|
|旧 T2 低位斜拉|同样没有深度时，[补抬复测](../outputs/robodojo_p05_verify/closed/t2.jpg)已能让碗跟随夹爪到放置点。|主要修复来自执行顺序。|
|旧 T3 回位和搬运规划失败|[同起点回位](../outputs/robodojo_p05_verify/closed/home.json) 2/2 成功，[同目标换高度](../outputs/robodojo_p05_verify/qa/height_by_request.csv)使 5/6 旧失败点找到稳定路径。|深度无法直接解决已知目标的规划失败，也不能扩大可达空间。|
|放置不齐或下降受阻|终版 T3 第 6 轮下降后相对请求偏差约 15.4 mm，补抬仍失败。[逐段记录](../outputs/robodojo_p05_verify/final/qa/d594/motion.csv)|有助于估计支撑面和上方间隙。实际落点还受物体在夹爪中的偏心、碰撞、弧形夹持面影响。|

## 首帧的几何证据

对两轮 T2/T3 的[头部原图](../outputs/robodojo_p05_verify/final/B/stack_bowls_T2/S3_T2/episodes/20261227_154011_robodojo__taskstack_bowls__ep0_4fa4/llm_frames/call_001_img_0.png)做事后测量。在首帧左侧目标区域，对三个颜色通道均大于 190 的亮轮廓拟合椭圆，四次中心均约为 (188.1, 215.3) px，直径约 60.5 × 44.4 px。此方法仅供比较四张已记录图像，未进入策略。

四次首抓均为左臂、偏航 0°，模型输出 X 跨度 5 mm、Z 跨度 3 mm，**Y 跨度却有 115 mm**，仅看终版两次也相差 75 mm。图中像素是将已有三维请求用公开名义标定正向投影得到，模型原来只输出 XYZ，未记录它想点击哪个像素。选取不同边缘、坐标估计差异和接触偏置都可能造成跨度。这里没有物体真值，不能把跨度当成定位误差。

![四次模型首抓请求在头相机图像上的名义投影](../outputs/robodojo_p05_verify/qa/pixel_geometry.png)

[数据表](../outputs/robodojo_p05_verify/qa/rgb_first_grasps.csv)按公开头相机位置 (0, −0.41, 1.308) m、绕 X 轴 30° 和名义焦距计算。若把每个请求的同一条射线直接与 z = 0.765 m 桌面相交，交点相对该请求的 XY 会移动约 35–45 mm。这只说明射线对所选高度敏感。桌面交点适用于桌面上的点，容器边缘和堆叠面需要自己的高度。

## 仿真相机和观测权限

核对的是本轮 5090 上的 RoboDojo `d419d611ff7c5541be986c43e63420fa70e792c8`，不能由相机型号推断真机提供了什么数据。

- [ARX X5 配置](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/d419d611ff7c5541be986c43e63420fa70e792c8/env_cfg/arx_x5.yml#L9-L19)将 `depth`、`approximate_depth`、`intrinsic_matrix`、`extrinsic_matrix` 都设为 false。[三路采集配置](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/d419d611ff7c5541be986c43e63420fa70e792c8/env_cfg/camera/camera_config.yml#L1-L37)只开 RGB，图像平面距离标注器被注释。头相机为 Gemini_345Lg，X5 资产的腕部相机为 D435，均使用 [640 × 480 针孔模型](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/d419d611ff7c5541be986c43e63420fa70e792c8/env_cfg/camera/template.py#L1-L20)。[当前启动脚本](../harness/robodojo/HarnessRUA_ST/eval.sh)还会清除深度环境变量。适配器默认关闭 DepthPro，深度、内参和外参用 NaN 表示不可用。
- [观测管理器](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/d419d611ff7c5541be986c43e63420fa70e792c8/env/observation_manager/obs_manager.py#L142-L164)支持读取 Isaac 的 `distance_to_image_plane`。其中 `depth` 为 float32 光轴深度，单位米。`approximate_depth` 取同一张图乘 1000、裁剪并转为 uint16，单位毫米。它仍来自渲染几何，没有模拟真实传感器噪声。两者都不能算作基于 RGB 估计的深度。
- [官方 Agent 规则](https://robodojo-benchmark.com/leaderboard/agent-rule)将标准观测中的相机内外参、RGB、本体和控制回执列为可用信息，并限制特权仿真接口与改动评测环境。没有证据表明当前协议允许自行开启该深度标注器。**原生主线保持现状**。公开或标准接口允许的标定可用于几何计算。自行导出的理想深度只适合明确标注的本地上限对照。若将来有正式提供的 RGB-D 观测，再按其协议单列。这里的执行器 Go 仅指本地研究预验，不构成官方榜单合规认证。

## 建议的只读定位工具

建议接口 `locate(frame_id, observations, method)`。一个请求可批量携带同一帧的抓取接触点、第二接触点或方向点，以及目标支撑面参考点。每个观察提供相机名、原始像素 (u, v)、语义角色和跨视角对应编号。以原始 640 × 480、左上为原点、横向 u 和纵向 v 为准。若模型使用归一化点或图像裁剪，先明确缩放和留白变换并映回原图。禁止在混合三视图录像或带字幕画面上直接取像素。

1. **标定 RGB 路线。** GPT-6.3 在头视和可见腕视中点选同一物理特征，沿各相机射线三角化，检查视差、正深度和跨视角重投影残差。腕视常仅覆盖局部，两个近似视图、遮挡或对应不唯一时返回不可用。若必须移动去观察，移动和额外请求都正常计入预算。已知平面可用单视图射线求交，但要明确该点确在这个平面上。
2. **有合规深度时。** 先确认 RGB 和深度同帧、同尺度并对齐。对接触点附近按深度连续性选同一侧表面，拟合局部平面或边缘。薄边混入背景、无效值、抓手遮挡或多层表面无法分开时拒绝输出。若读的是光轴深度 d，则光学坐标为 `p_cv = d · K⁻¹ · [u, v, 1]ᵀ`，再乘对应相机到世界的刚体变换。欧氏射线距离需先转换或使用单位射线。
3. **输出和执行边界。** 返回表面点、局部法向、置信区间或误差估计、有效样本数、重投影残差、数据来源和失败原因。物体中心、接触点、夹爪 TCP 和放置目标分别表达。中空容器中央射线容易落到内底，薄缘处单像素又可能落到背景。结合成对接触点、两侧空间和手指几何确定抓点。放置时还要考虑夹持偏移和释放间隙。工具不自动移动、改写抓点或重抓。

[相机管理器](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/d419d611ff7c5541be986c43e63420fa70e792c8/env/camera_manager/camera_manager.py#L454-L491)输出相机到世界的矩阵，腕相机随手臂运动，必须绑定同一时刻的外参。[相机使用 USD 轴](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/d419d611ff7c5541be986c43e63420fa70e792c8/env/camera_manager/camera_manager.py#L314-L337)，若直接使用该约定，OpenCV 光学点先乘 `diag(1, −1, −1)` 再变换。若接口已经返回光学坐标则无需重复转换。管理器将头视 fx 和 fy 都取约 288 px，但模板竖孔径独立换算得到约 336 px。先用可见夹爪或独立标定物实测重投影，核对渲染裁切、像素中心和坐标系。0.60 m 光轴深度、fx = 288 px 时，横向误差 3–5 px 就约为 6.2–10.4 mm，足以影响薄缘夹持。

本地 [TransformManager](../harness/src/harness_rua/core/transform.py)已有反投影、上表面估计和世界点回投，可复用其几何计算，并先验证相机参数。外部可参考 [Open-RUA 对 pixels 与 triangulate 的区分](https://github.com/Open-RUA/uni-robot-agent/blob/main/docs/running.md)和 [Agent-as-Policy 的 RGB 加公开标定方案](https://github.com/agent-as-policy-2026/agent-as-policy/blob/main/robodojo/AGP/README.md)。这些先例不能替代本机接口验证。

## 最小验证顺序

先在独立标定场景测同一批已知图像点的反投影、跨视图重投影和不确定性，再测 GPT-6.3 能否稳定指向同一接触点。固定像素选择后只更换几何方法，才能把点选误差与深度估计误差拆开。用独立标定物或人工图像标注验收，评价参考不进入策略。

未来将当前直接报 XYZ、RGB 多视角定位、RGB 估深、理想渲染深度上限分别标注为独立条件。先固定执行器、任务、布局与预算，再比较可定位比例、重投影误差、抓取后保持、主动开爪前滑脱、放置偏差、规划阻塞和调用成本。报告拒绝率，避免只统计可定位点。所有 S×T 格共享同一观测权限与计费规则，几何查询不提升 T0/T1 的动作权限。不要把新条件混入本轮结果或正式 RGB 基线。
