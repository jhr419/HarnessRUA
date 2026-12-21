# 轨迹后训练计划

输入为独立 Episode Bundle。按 episode_uid 和 event_index 关联 LLMCallEvent 的 messages、image_refs、公开输出和 DecisionEvent。使用物理时钟检查 physics.jsonl，要求环境判定与内部完成一致、无意外接触、无缺图或无效恢复。正常抓持接触需按动作阶段区分，缺少物理记录时转人工复核。

TODO：多初态教师采集、逐步审计与去重、按任务族划分训练和留出集，再与通用 VQA 混训 Qwen3.5-4B / 9B。目前仅定义数据契约。
