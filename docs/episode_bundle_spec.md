# Episode Bundle

以 episodes/<episode_uid>/ 为移植单元，保留相对目录。manifest.json 标记版本、配置和完整性，summary.json 给出最终判定和计数。事件和帧文件均为逐行 JSON，运行中尾行可能尚未写完。

- events.jsonl 按 event_index 排列。StateEnterEvent 标明阶段，ToolEvent 保存参数与结果，DecisionEvent 描述评估和采纳，LLMThinkingEvent 记录等待或公开摘要，LLMCallEvent 的 image_refs 指向 llm_frames/。decisions.md 用于人工复核。
- frames.jsonl 以 frame_index 对齐 MP4，按事件的 video_frame_idx 定位。wall_clock_elapsed_s 和 simulation_time 均为秒。thinking 段仿真时间可以不动，motion 段对应控制步。active_tool 和 visual_marks 描述当前工具与按相机归一化的投影。
- physics.jsonl 按仿真时钟记录接触，按 sim_time_s 联接事件。接触可能是正常夹持，需要结合提起区间判断。checkpoints/ 为关键图，worker_stderr.log 仅在有记录时存在。
- video.mp4 为 H.264 多机位同屏，录像策略允许删除成功录像。运行中 .peek_until 是观察租约，live_preview.jpg 和 live_state.json 仅为最新快照。

完整视频包可用 python scripts/audit_bundle.py 加单集目录，验证事件序号、时间、图像引用、常见凭证泄漏和解码。文本扫描不覆盖像素里的敏感信息。
