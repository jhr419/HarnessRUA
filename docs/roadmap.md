## TODO 与 Roadmap

已完成状态门控、双模感知、规划复核、通用 Skill、并行调度和轨迹审计。以下为后续工作。

- [x] v0.4 任务族 Skill 库。实现基于扫掠走廊的 `planar_push`、基于高径比与槽长宽比的 `oriented_rack_place`、基于 OBB 与窄开口的 `narrow_slot_grasp` 和 `compartment_insert`、基于顶盖与立轴力臂的 `side_cavity_insert` 和 `hinged_door_arc`。支持多初态验证与一键消融。
- [ ] 继续验证全臂碰撞、夹持姿态和原点偏移对环境成功率的影响。保留失败包与反例，评估 Skill 半自动和自动进化。
- [ ] sft/ 多随机初态教师采集。联合 DecisionEvent 与 physics.jsonl 剔除意外接触，混入通用 VQA 数据微调 Qwen3.5-4B / 9B，按任务族留出评测。
- [ ] serving/ 提供 vLLM 与 SGLang 一键部署，回接相同任务清单对比成功率与延迟。
- [ ] 鲁棒性与跨具身迁移。接入 LIBERO-Plus、LIBERO-Pro 扰动评测和 Isaac Sim 适配器，标定 Piper 双臂相机外参，扩展 VLN 视觉语言导航与移动操作（Mobile Manipulation）离散状态集。
