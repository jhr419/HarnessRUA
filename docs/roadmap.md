## TODO 与 Roadmap

已完成状态门控、双模感知、规划复核、通用 Skill、并行调度和轨迹审计。以下为后续工作。

- [ ] v0.4 任务族 Skill 库。实现平面绕障推 planar_push、定向上架 oriented_rack_place、隔槽插放 compartment_insert、腔体装入与关门 cavity_and_hinged_door。由失败包提取几何共性，先验证参数化触发条件和反例，再推进半自动和自动进化。
- [ ] sft/ 多随机初态教师采集。联合 DecisionEvent 与 physics.jsonl 剔除意外接触，混入通用 VQA 数据微调 Qwen3.5-4B / 9B，按任务族留出评测。
- [ ] serving/ 提供 vLLM 与 SGLang 一键部署，回接相同任务清单对比成功率与延迟。
- [ ] 鲁棒性与跨具身迁移。接入 LIBERO-Plus、LIBERO-Pro 扰动评测和 Isaac Sim 适配器，标定 Piper 双臂相机外参，扩展 VLN 视觉语言导航与移动操作（Mobile Manipulation）离散状态集。
