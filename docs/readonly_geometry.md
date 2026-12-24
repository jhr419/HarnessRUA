# B1 几何工具与候选试算

下列为独立 Python 只读接口。调用方提供冻结的 ObservationSnapshot。注册表仅在进程内显式创建，默认的模型工具清单、状态白名单和 Controller 均不引用它。候选 ID 不能作为 plan_id。每个实例只接受自己的 observation_id。进入另一个场景、相机、机械臂或夹持状态后需要新快照。

## 输入输出约定

快照记录 observation_id、scene_version、timestamp_s、source、calibration、机械臂 TCP、关节和开度，任务步骤及几何证据。统一 world 坐标，长度 m、角度 deg、姿态四元数 xyzw。GT 可读已提供的几何包络。OBS 只接收标定 RGB-D、像素框、机械臂本体与任务引用。单目可见范围、语义区域和实体支撑须区分。输出公共字段为 observation_id、scene_version、source、frame、units、timestamp_s、calibration、evidence、availability、unknown 和 data。缺失项用 null 或明确原因表示。

|名称|参数|data 的主要内容|
|---|---|---|
|perc_get_object_geometry|target_ref, observation_id, features|包络尺寸、可见轮廓、截面、候选抓区、三维轴、水平投影轴与可辨性|
|perc_get_region_geometry|dest_ref, observation_id, features|支撑身份、表面法向、槽轴、开口、挡边与顶盖、可用空间、邻物及未知区|
|plan_manipulation_candidates|step_ref, observation_id, constraints, limit|候选编号、前提、进入、接触、夹持变换、物体姿态、释放与退出，或无解原因|
|check_motion_feasibility|candidate_id, observation_id|verdict、逐段最小间隙、冲突部件和位置、许可接触、未检查项、下一项观测建议|

请求示例，编号为占位符。

```json
[
  {"name":"perc_get_object_geometry","arguments":{"observation_id":"obs-example","target_ref":"part","features":["contour","annotation"]}},
  {"name":"perc_get_region_geometry","arguments":{"observation_id":"obs-example","dest_ref":"support","features":[]}},
  {"name":"plan_manipulation_candidates","arguments":{"observation_id":"obs-example","step_ref":"step","constraints":{},"limit":4}},
  {"name":"check_motion_feasibility","arguments":{"observation_id":"obs-example","candidate_id":"candidate-example"}}
]
```

缺少背面证据时的输出示例，节选如下。

```json
{"source":"obs","frame":"world","availability":"partial","unknown":["occluded volume"],"data":{"verdict":"unknown","next_observation":"additional calibrated view"}}
```

同一快照和同一有效运动产生稳定 ID。发生已知冲突为 blocked，关键覆盖不足为 unknown。feasible 仅对列明部件和快照内几何成立。任何返回值均不授予执行权限。

## 调用与审计

```python
from harness_rua.tools.readonly import ReadOnlyTools
from harness_rua.tools.readonly.snapshot import Step, capture

# adapter 已暂停，boxes 为当前相机上已观测的 BBox2D 字典。
snapshot = capture(
    adapter, camera_id=camera_id, scene_version=version, bundle_root=bundle.root,
    boxes=boxes, regions={"support"},
    steps=[Step(ref="step", target="part", dest="support", action="planar_push")],
)
tools = ReadOnlyTools(snapshot, bundle.root)
observation = {"observation_id": snapshot.observation_id}
plans = tools.call("plan_manipulation_candidates", dict(observation, step_ref="step", limit=3))
for row in plans["data"].get("candidates", []):
    result = tools.call("check_motion_feasibility", dict(observation, candidate_id=row["candidate_id"]))
```

GT 调用方按提供的实体引用绑定步骤。OBS 按同一帧的像素框引用绑定。传入的可选 workspace 由 Workspace.capture(profile, tm) 从已标定的机械臂基座和工作空间提取。使用已知三维测量时，也可直接构造不可变 Body、Arm 和 ObservationSnapshot。Body.size 为沿其局部三个轴的完整长度。surface 的局部正 Z 指向外侧，表面位于局部高度的一半。region 通过 support 引用实体 surface，opening 为向外的单位向量。没有物理面的语义区域不能独立支持放置。GT 默认实体适配器的 AABB 无法推断接触面和真实长轴。测量不足时返回未知或无解。

仅接受 QUERIES 中的四种请求。物体 features 支持 contour、annotation、sections、axes，区域 features 支持 normal、slot、opening、obstacles。基础摘要始终保留，annotation 需要显式请求且有已摄图像。constraints 支持推动 side（direct、left、right）和搬运 roll_deg（±180°），limit 默认 4，范围 1–24。缺乏绑定、超出夹爪跨度或证据不足时返回空候选及原因。错误工具、额外参数、非本观测或未生成的候选在入口拒绝。只读实例不追踪未来的实时场景，不可用来授权执行。

沿用 geometry.footprint、TransformManager 前景深度过滤、实体层的 section/rim 抓区和 Pose3D 变换。OBS 投影点经 SVD 得到可见部分有向界，二维轮廓是有效前景深度像素的边界。OBB 为三维点范围近似，水平 footprint 单独计算。两个最长边之比不到 1.12 时不报告唯一主轴。单视图遮挡、空洞、不可辨厚度及不确定的支撑法向均保留风险。只提供单视图时，未发现冲突仍返回 unknown。

生成器仅做 pick_place 与 planar_push 试算，复用方向和姿态运算，不调用会写入缓存的 plan_motion。以世界系姿态和抓取变换构造候选。抓后要求 Arm.held 和实测 object_in_tcp 与当前物体姿态一致。失败记忆由调用方从同模式、同场景提供，failed_paths 保存 B1 几何指纹，failed_traces 可用 FailedTrace.from_memory 取 A2 的多航点路径。几何指纹忽略计划 ID，四元数转换为旋转矩阵，按 0.0001 量化。A2 连续子路径逐项绝对容差为 0.0005。仅有旧 ID 或孤立端点不能判定路径等价。

每次成功查询追加到 Bundle 的 geometry_queries.jsonl，含参数、结果、边界配置、耗时与字节数。geometry/ 按 SHA-256 保存冻结快照、原始和标注 PNG 以及可见点云、像素、轮廓、相机内外参 NPZ。路径均相对 Bundle 根，使用 read_evidence 校验后读取。请求不含原始像素数组或点云。原有 events.jsonl 与模型工具清单保持原样。B1 不自动向模型发送几何结果。

## 可行性判据与边界

- Bounds 定义夹爪局部包络。默认两根手指各为 16 × 10 × 36 mm，掌部 55 × 105 × 50 mm，手腕 60 × 60 × 70 mm，最大开度 90 mm。这些是可替换的工程近似，未标定到特定机器人网格。持物使用随 TCP 刚性变换的有向包围盒，推动时按每段水平位移更新物体位置。环境按输入的实体包围盒处理。
- TCP 沿线段平移，腕部绕最短旋转轴等速插值，指间距线性变化。每段运动长度上界 L 取平移距离、最大包络半径乘弧度角、半开度变化量及独立物体平移量之和。默认以 1 mm 为目标误差，分成 ceil(L / 2 mm) 个区间，最少 1，最多 1500。每段返回实际单体误差 L / (2N)。相对独立运动采用两倍误差，刚性夹持内部相对间隙固定。达到采样上限后仍按实际误差扣减。
- 每个采样点检查 15 条 OBB 分离轴，最大投影间隙是分离距离下界。gap_m 为整段采样最小投影间隙扣除误差。负值不能解释成实测穿透深度。默认非许可间隙为 1 mm，限定阶段的指尖与目标、负载与指定支撑允许 2 mm 接触容差。掌部、手腕和其他障碍物不共享许可。实际采样越界即 blocked，只有误差带越界则 unknown。t 为该段归一化进度，冲突位置给出 TCP 和冲突部件中心。
- 可选检查基座可达包络，未提供时在 unchecked 标明。feasible 只说明指定运动模型和所列包络通过检查。未做整臂 IK、自碰撞、形变、摩擦、动态稳定性或隐藏空间证明。开爪后的物体按静止估计，推动不模拟滑移。候选数不代表可行数，须逐条查询。
