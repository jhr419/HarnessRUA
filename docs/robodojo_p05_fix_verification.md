# RoboDojo 任务 2c · 执行器修复与 5090 定向复验

2026-12-27 UTC · **执行器 Go，五项验收通过**。原生分只作记录，单个布局不能估计成功率。**未启动正式矩阵**，未改模型、提示词、工具集、预算、评分或仿真物理参数。

两个旧失败位姿均已回位，低位斜拉未再发生。仍有一次确认的被动滑脱。T3 在目标附近补抬失败时会保持闭爪，同臂无法继续操作。这是保守保护的代价。

## 验收

|门槛|终版证据|判断|
|---|---|---|
|离线全量回归|[Mac](../outputs/robodojo_p05_verify/final/qa/mac-native.log) 557 通过，1 个 Linux 专属用例按平台跳过。[5090](../outputs/robodojo_p05_verify/final/qa/5090-native.log) 558 通过，包括该用例。[Ruff](../outputs/robodojo_p05_verify/final/qa/ruff.log) 通过。|通过|
|旧失败位姿回位|[右 E84、左 E349](../outputs/robodojo_p05_verify/closed/home.json) 均自然触发官方关节规划。闭爪起步，2/2 到位并张爪。|通过|
|真实双进程|[T2](../outputs/robodojo_p05_verify/final/qa/4fa4/gate.json) 和 [T3](../outputs/robodojo_p05_verify/final/qa/d594/gate.json) 共 8 次抓取闭爪。0 次未抬升直接横移，0 次重试高空开爪，0 次基础设施崩溃。|通过|
|高位 0 步阻塞|两集放置接近中目标 z > 1 m 且 0 步的子命令从 13 次降至 0 次。旧 T3 六处失败有五处在较低裕量下稳定可规划。|通过|
|截断与回执|两集均真实触发截断，末条均记 blocked。18 次请求和 18 条决策回执，共 72 条逐臂记录，8 个字段全部存在，逐步计数与 SQLite 一致。|通过|

## 可比结果

[任务 2b 基线](robodojo_p0_fix_verification.md)、本次[初版](../outputs/robodojo_p05_verify/qa/conditions.json)和[终版](../outputs/robodojo_p05_verify/final/qa/conditions.json)均为 `stack_bowls`，GPT-6.3-astra medium、Codex CLI、seed/layout 0、三视角全视频。每版每格 1 集。初版发现 T3 抬升失败后无法主动解除持物保护，补上原位放回后重新双进程跑两集。共 4 集计分预验，全部保留。固定指令和位姿复测不调用模型、不计入分数。

|版本与格子|原生分 / 100|控制步 / 800|决策轮 / 上限|home 成功 / 调用|高位 0 步|终止原因|
|---|---:|---:|---:|---|---:|---|
|2b · S3_T2|0|320|14 / 30|1 / 1|2|连续错误|
|初版 · S3_T2|100|452|10 / 30|1 / 2，另 1 截断|0|原生成功，回位中断|
|**终版 · S3_T2**|**100**|364|6 / 30|1 / 2，另 1 截断|0|原生成功，回位中断|
|2b · S3_T3|15|800|12 / 20|0 / 2|11|耗尽控制步|
|初版 · S3_T3|0|198|8 / 20|无调用|0|左臂受保护，随后连续错误|
|**终版 · S3_T3**|**0**|800|12 / 20|2 / 2|0|第 800 步释放中断|

- **T2** 两次搬运均在实测抬升约 139 mm 后开始。首个放置接近目标 0.972 m 规划失败，改到 0.942 m 后执行 17 步。两次均在放置点开爪，位置误差分别为 0.195、0.127 mm。[左臂回位](../outputs/robodojo_p05_verify/final/qa/4fa4/gate.json)耗 60 步。最后右臂回位执行 39 步时原生评测成功并终止，累计 364 步、剩余 436 步。末条 E127 记为 `blocked / SIMULATOR_END`，`truncated_by_sim_end=true`，未记作回位成功。初版 T2 也发生了同类截断。
- **T3** 左臂关节回退 65 步成功，右臂笛卡尔回位及开爪 42 步成功。第 3、4 轮两档接近均失败，回到抓点附近才释放，两次误差 2.68 和 3.62 mm。第 6 轮已离开抓点，放置下降偏离约 15.4 mm，补抬失败，左臂保持闭合。第 7 轮同臂推扫被拦截，未消耗控制步。第 12 轮右臂到达放置点，E332 开爪只执行了 5 步就用尽 800 步。E333 正确记录 `blocked / SIMULATOR_END`，最后完成阶段为 `place_descend`，未将未完成的释放记作成功。
- 末态 TCP 相对初始姿态的欧氏距离 mm / 夹角 °，T2 左 0.036 / 0.003、右 46.828 / 18.098，T3 左 294.397 / 95.206、右 205.133 / 89.679。零步统计只取放置接近，按子命令计，含备选和重新规划。终版有 6 次低于 1 m 的 0 步放置接近，T2 占 1 次，T3 占 5 次。全部高度合计从 20 / 28 降为 6 / 12，模型请求不同，因果判断以固定请求复核为主。
- **滑脱** 终版 T2 未发现被动掉落。终版 T3 [第 1 轮](../outputs/robodojo_p05_verify/final/qa/d594/r1.jpg)闭爪后开度 5.72 mm，试抬后 1.62 mm，第 62 步在完整抬升中归零，画面可见碗脱离，未发出开爪命令。[第 6 轮](../outputs/robodojo_p05_verify/final/qa/d594/r6.jpg)闭夹时已归零，碗没有随夹爪上升，按空抓迹象记录。两次均触发疑似滑脱标记，只有一次可确认为抬升中被动滑脱。开度归零有空抓、滑脱等多种可能，`suspected_slip` 保留最近一次抓取的信号，直到下一次闭夹更新。统计以逐步指令、开度及画面为依据，不能按标记出现的回合数计次。

## 三项定向复核

### 1. 低位横移与被动滑脱

[上轮 T2 E57](../outputs/robodojo_p05_verify/qa/e085/gate.json) 完整抬升失败后直接斜向搬运，峰值三维位移 38.4 mm/步，开度从 7.08 mm 降至 0。终版在闭爪回位测试后复用上轮首个抓取及首个放置请求[回放](../outputs/robodojo_p05_verify/closed/low.json)，完整抬升再次失败。E62 在实测 XY 处补抬 9 步，累计升高 99.68 mm，终点水平偏差 0.15 mm，之后才开始搬运。两档接近分别为 0.967、0.937 m，第二档成功。放置前开度仍有 3.11 mm，[头部与腕部画面](../outputs/robodojo_p05_verify/closed/t2.jpg)可见碗随夹爪移动到目标后释放。

![相对闭爪位置的 TCP 高度和夹爪开度](../outputs/robodojo_p05_verify/qa/transfer.png)

[逐控制步数据](../outputs/robodojo_p05_verify/qa/transfer.csv)中，新版补抬过程中最大水平偏移 3.53 mm。关节规划会产生弧线，零低位横移指未完成抬升就下发横向搬运目标的次数为零。两次实际转移终点不同，无法单独估计稳定等待、试抬、补抬各自对滑脱的影响。

### 2. 回位与 T3 原位放回

在同一仿真配置中，取旧失败回执的单臂关节读数，经官方关节路径和真实控制步抵达起点。未还原完整物体历史。右、左起点相对旧 TCP 的位置偏差均小于 0.004 mm。笛卡尔规划首次或后续重规划返回 0 步时，使用首帧关节目标调用 `plan_joint`。按原控制器限速和重采样，沿用单段 20 步上限、实测 TCP 8 mm / 5° 容差，禁止瞬移。

|旧位姿|初版空手张爪测试|终版空手闭爪测试，逐段步数含开爪|终版误差 mm / °|终版开度|
|---|---:|---|---:|---:|
|右 E84|75 步|20 + 0 + 20 + 20 + 14 + 6 = 80|0.074 / 0.011|85.34 mm|
|左 E349|31 步|0 + 20 + 10 + 6 = 36|0.098 / 0.062|85.34 mm|

初版 T3 左臂的试抬成功后，完整抬升失败。该档没有独立 `place_at`，再次用同臂推扫被持物保护拦下。终版[同指令复测](../outputs/robodojo_p05_verify/closed/retry_t3/replay.json)复现失败，在抓点正上方从 834.7 降至 807.3 mm，距原抓点 1.31 mm 才释放，随后撤离。回执仍为 `LIFT_BLOCKED`，阶段为 `lift_failed_safe_return`，持物状态恢复为 `EMPTY`。原先被拦的同臂推扫随后用 46 步完成。[关键帧](../outputs/robodojo_p05_verify/closed/retry_t3/t3.jpg) · [动作回执](../outputs/robodojo_p05_verify/closed/retry_t3/events.jsonl)。偏离抓点或下降失败时保持闭爪。

### 3. 高度对照

对旧两集各 10 个首次放置接近请求，固定关节起点、机械臂、XY 和朝向，使用官方 X5 CuRobo `plan_path`，四档裕量各重复 3 次，打乱次序，共 240 次。只检查规划返回有效路径，未执行这些轨迹。下表列出旧 T3 六组首选与备选都失败的请求，每格为 3 次中的成功数。

|旧事件|原首选 z（m）|+0.14 m|+0.19 m|+0.10 m|+0.07 m|
|---|---:|---:|---:|---:|---:|
|E26|1.003|0|0|0|0|
|E139|1.018|0|0|0|3|
|E180|1.005|0|0|3|3|
|E250|1.009|0|0|0|3|
|E288|0.982|0|0|3|3|
|E326|1.007|0|0|3|3|

降低裕量能明显缓解阻塞。E26 四档全失败，E288 在 1 m 以下也失败，右臂 E67 曾在 1.004 m 成功。高度与姿态、水平位置及求解过程共同影响结果，不宜把 1 m 设为硬上限。[全部请求](../outputs/robodojo_p05_verify/qa/height_by_request.csv) · [逐次规划](../outputs/robodojo_p05_verify/qa/heights.csv)

## 修改、审计和复现

- 本轮只改[适配器](../harness/src/harness_rua/adapters/robodojo_adapter.py)与[单测](../harness/tests/test_robodojo_adapter.py)。所有 S×T 格共用闭爪后额外 2 步。T2/T3 宏先试抬 3 cm，再按原语义抬到 14 cm，放置接近和撤离改为 10 cm，受阻改试 7 cm。T2 带低位状态进入后续放置，先在当前 XY 补抬，失败保持闭爪。开度只作诊断。没有自动重抓和任务专用抓法。
- 每臂新增 `holding_phase`、`gripper_width_before_lift`、`gripper_width_after_lift`、`suspected_slip`、`planner_mode`、`fallback_used`、`home_position_error_m`、`home_orientation_error_deg`。只依赖机器人本体、控制历史和规划结果。[终版](../outputs/robodojo_p05_verify/final/qa/conditions.json)两集的系统提示词与 2b 逐字一致，共 54 张 RGB 输入，显存采样峰值 18,938 MiB。16 格离线覆盖，实际模型复验限于 S3_T2、S3_T3。公开任务说明保留，模型未收到物体真值、真值深度、隐藏评分或原生成功信号。
- `research/v0.5` 基线 `e2453da810b89a86e91edc345ed7fb5600bcb275`，保留已有工作区改动，未提交。[本轮前](../outputs/robodojo_p05_verify/final/qa/before.sha256)与[终版 Mac](../outputs/robodojo_p05_verify/final/qa/local.sha256)对比仅上述两项变化。[5090](../outputs/robodojo_p05_verify/final/qa/5090.sha256) 152 个路径逐项匹配，清单 SHA-256 为 `249a1adbda0fe462f8794d9bf4e2e2c12bbce91d050c061309e6988b799897f4`。[两文件哈希](../outputs/robodojo_p05_verify/final/qa/changes.sha256) · [双进程入口](../outputs/robodojo_p05_verify/final/verify.sh) · [显存记录](../outputs/robodojo_p05_verify/final/gpu.csv)。
- [初版 175 个文件](../outputs/robodojo_p05_verify/qa/verified.log)、[补测 21 个文件](../outputs/robodojo_p05_verify/qa/probes-verified.log)及[终版 166 个文件](../outputs/robodojo_p05_verify/final/qa/verified.log)已从 5090 同步并核对 SHA-256。[独立探针审计](../outputs/robodojo_p05_verify/qa/probe_audit.json)发现初版回位探针的两个日志输出指向了同一路径，原文件尾部重复 8,506 字节。保留原件，按 SQLite 的 10 条回执逐条校验并[单列 30 个有效事件](../outputs/robodojo_p05_verify/qa/home_validated.jsonl)。终版探针分离写入，计分集均通过事件连续性与回执核对。

## 视频及原始记录

|版本|原始文件|逐步核对|
|---|---|---|
|终版 S3_T2 · 4fa4|[同屏](../outputs/robodojo_p05_verify/final/B/stack_bowls_T2/S3_T2/episodes/20261227_154011_robodojo__taskstack_bowls__ep0_4fa4/video.mp4) · [原生分](../outputs/robodojo_p05_verify/final/B/stack_bowls_T2/S3_T2/episodes/20261227_154011_robodojo__taskstack_bowls__ep0_4fa4/_result.json) · [模型与动作](../outputs/robodojo_p05_verify/final/B/stack_bowls_T2/S3_T2/episodes/20261227_154011_robodojo__taskstack_bowls__ep0_4fa4/events.jsonl) · [回执](../outputs/robodojo_p05_verify/final/B/stack_bowls_T2/S3_T2/episodes/20261227_154011_robodojo__taskstack_bowls__ep0_4fa4/receipts.sqlite3) · [决策](../outputs/robodojo_p05_verify/final/B/stack_bowls_T2/S3_T2/episodes/20261227_154011_robodojo__taskstack_bowls__ep0_4fa4/decisions.md)|[轨迹](../outputs/robodojo_p05_verify/final/qa/4fa4/motion.csv) · [门槛](../outputs/robodojo_p05_verify/final/qa/4fa4/gate.json) · [开爪帧](../outputs/robodojo_p05_verify/final/qa/4fa4/check.jpg) · [请求](../outputs/robodojo_p05_verify/final/qa/4fa4/audit.json) · [视频](../outputs/robodojo_p05_verify/final/qa/4fa4/film.json)|
|终版 S3_T3 · d594|[同屏](../outputs/robodojo_p05_verify/final/A/stack_bowls_T3/S3_T3/episodes/20261227_154011_robodojo__taskstack_bowls__ep0_d594/video.mp4) · [原生分](../outputs/robodojo_p05_verify/final/A/stack_bowls_T3/S3_T3/episodes/20261227_154011_robodojo__taskstack_bowls__ep0_d594/_result.json) · [模型与动作](../outputs/robodojo_p05_verify/final/A/stack_bowls_T3/S3_T3/episodes/20261227_154011_robodojo__taskstack_bowls__ep0_d594/events.jsonl) · [回执](../outputs/robodojo_p05_verify/final/A/stack_bowls_T3/S3_T3/episodes/20261227_154011_robodojo__taskstack_bowls__ep0_d594/receipts.sqlite3) · [决策](../outputs/robodojo_p05_verify/final/A/stack_bowls_T3/S3_T3/episodes/20261227_154011_robodojo__taskstack_bowls__ep0_d594/decisions.md)|[轨迹](../outputs/robodojo_p05_verify/final/qa/d594/motion.csv) · [门槛](../outputs/robodojo_p05_verify/final/qa/d594/gate.json) · [开爪帧](../outputs/robodojo_p05_verify/final/qa/d594/check.jpg) · [请求](../outputs/robodojo_p05_verify/final/qa/d594/audit.json) · [视频](../outputs/robodojo_p05_verify/final/qa/d594/film.json)|
|初版 S3_T2 · 2274|[同屏](../outputs/robodojo_p05_verify/B/stack_bowls_T2/S3_T2/episodes/20261227_153110_robodojo__taskstack_bowls__ep0_2274/video.mp4) · [原生分](../outputs/robodojo_p05_verify/B/stack_bowls_T2/S3_T2/episodes/20261227_153110_robodojo__taskstack_bowls__ep0_2274/_result.json) · [模型与动作](../outputs/robodojo_p05_verify/B/stack_bowls_T2/S3_T2/episodes/20261227_153110_robodojo__taskstack_bowls__ep0_2274/events.jsonl) · [回执](../outputs/robodojo_p05_verify/B/stack_bowls_T2/S3_T2/episodes/20261227_153110_robodojo__taskstack_bowls__ep0_2274/receipts.sqlite3) · [决策](../outputs/robodojo_p05_verify/B/stack_bowls_T2/S3_T2/episodes/20261227_153110_robodojo__taskstack_bowls__ep0_2274/decisions.md)|[轨迹](../outputs/robodojo_p05_verify/qa/2274/motion.csv) · [门槛](../outputs/robodojo_p05_verify/qa/2274/gate.json) · [开爪帧](../outputs/robodojo_p05_verify/qa/2274/check.jpg) · [请求](../outputs/robodojo_p05_verify/qa/2274/audit.json) · [视频](../outputs/robodojo_p05_verify/qa/2274/film.json)|
|初版 S3_T3 · 2226|[同屏](../outputs/robodojo_p05_verify/A/stack_bowls_T3/S3_T3/episodes/20261227_153110_robodojo__taskstack_bowls__ep0_2226/video.mp4) · [原生分](../outputs/robodojo_p05_verify/A/stack_bowls_T3/S3_T3/episodes/20261227_153110_robodojo__taskstack_bowls__ep0_2226/_result.json) · [模型与动作](../outputs/robodojo_p05_verify/A/stack_bowls_T3/S3_T3/episodes/20261227_153110_robodojo__taskstack_bowls__ep0_2226/events.jsonl) · [回执](../outputs/robodojo_p05_verify/A/stack_bowls_T3/S3_T3/episodes/20261227_153110_robodojo__taskstack_bowls__ep0_2226/receipts.sqlite3) · [决策](../outputs/robodojo_p05_verify/A/stack_bowls_T3/S3_T3/episodes/20261227_153110_robodojo__taskstack_bowls__ep0_2226/decisions.md)|[轨迹](../outputs/robodojo_p05_verify/qa/2226/motion.csv) · [门槛](../outputs/robodojo_p05_verify/qa/2226/gate.json) · [开爪帧](../outputs/robodojo_p05_verify/qa/2226/check.jpg) · [请求](../outputs/robodojo_p05_verify/qa/2226/audit.json) · [视频](../outputs/robodojo_p05_verify/qa/2226/film.json)|

[空手张爪回位](../outputs/robodojo_p05_verify/home/home.json) · [空手闭爪回位和低位补抬视频](../outputs/robodojo_p05_verify/closed/probe_cam_head_unscored.mp4) · [本体轨迹](../outputs/robodojo_p05_verify/closed/proprio.jsonl) · [T3 原位放回视频](../outputs/robodojo_p05_verify/closed/retry_t3/retry_cam_head_unscored.mp4) · [位置 GT 审计](../outputs/robodojo_p05_verify/qa/position_input_audit.json) · [像素与深度分析](robodojo_pixel_depth_analysis.md)
