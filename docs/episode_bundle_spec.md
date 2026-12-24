# Episode Bundle

以 episodes/<episode_uid>/ 为移植单元，保留相对目录。manifest.json 标记版本、配置和完整性，summary.json 给出最终判定和计数。事件和帧文件均为逐行 JSON，运行中尾行可能尚未写完。

- events.jsonl 按 event_index 排列。StateEnterEvent 标明阶段，ToolEvent 保存参数与结果，DecisionEvent 描述评估和采纳，LLMThinkingEvent 记录等待或公开摘要，LLMCallEvent 的 image_refs 指向 llm_frames/。decisions.md 用于人工复核。
- frames.jsonl 以 frame_index 对齐 MP4，按事件的 video_frame_idx 定位。wall_clock_elapsed_s 和 simulation_time 均为秒。thinking 段仿真时间可以不动，motion 段对应控制步。active_tool 和 visual_marks 描述当前工具与按相机归一化的投影。
- physics.jsonl 按仿真时钟记录接触，按 sim_time_s 联接事件。接触可能是正常夹持，需要结合提起区间判断。checkpoints/ 为关键图，worker_stderr.log 仅在有记录时存在。
- video.mp4 为 H.264 多机位同屏，录像策略允许删除成功录像。运行中 .peek_until 是观察租约，live_preview.jpg 和 live_state.json 仅为最新快照。

完整视频包可用 python scripts/audit_bundle.py 加单集目录，验证事件序号、时间、图像引用、常见凭证泄漏和解码。文本扫描不覆盖像素里的敏感信息。

## v0.5 的可选事件字段

- 按单集与调用序号关联 `DecisionEvent.skill_context`、`LLMCallEvent`、`skill_read`、`skill_denied` 和 `skill_response`。这里的名称指 DecisionEvent 的 action。正文摘要为装入文本的 SHA-256。实际送达以序列化请求为准。显式引用见 `details.references`，没有引用时记为未观察到。旧 `skill_id` 保留，`controller_id` 表示所选动作控制器，`reasoning_skill_ids` 表示提供给模型的经验。
- `ToolEvent.result.motion_audit` 按 episode UID 与 `action_request_id` 关联。计划记录 `requested`、`effective` 或 `rejected`。常规选择、恢复采纳与重复拒绝分别见 DecisionEvent 的 `select_controller_plan`、`adopt_plan` 和 `reject_repeat`。仅恢复采纳进入历史指标 `adopted_plans`。推动的 `deferred_push` 只记录待核对意图，重观测后才生成动作请求。
- `exec_motion` 的 `dispatched` 表示有无向适配器提交航点，`executed` 只列出已下发的分段目标。发生碰撞时，适配器可能仅完成部分航点。用 `status`、`execution`、`observed` 和物理记录核对实测状态。主路径与单独的退出路径共享请求编号，按 plan_id 分辨。内部单独抬升等没有关联规划请求时标记 `origin=unlinked`。OBS 不附加真值接触。旧包缺字段或无测量时为未知。

## B2 增量字段

保持 bundle_version 1。manifest 的 `action_protocol` 为 `controller-0.5-b2`，另有两个实验开关、`receipt_events` 和可空的 `geometry_queries`。旧包没有这些字段时回放显示“未记录”。无录制时不可把事件推算为某一真实视频帧。

- `DecisionEvent` 记录 skill_context 中分层文档正文、版本及 SHA-256，skill_response 中的明确引用和拒绝意见，skill_read 中的补读语义。query 与 query_denied 按项记账，actor 区分 model 和 harness。candidates、selection_denied、selected 和 materialized 串起各方案、阶段冲突、选择与有效路径。模型公开输出见 LLMCallEvent，公开摘要仅在后端实际返回时存在。
- `ActionEvent` 记录 preview、command、receipt。以 preview_id 连接选中动作和命令，以 request_id 查持久回执。用 candidate_id 与 effective.observation_id 回溯候选。每次物理命令另有当前 observation_id。measured 为适配器实际采样的本体状态序列，before 和 after 为边界状态。空序列说明未收到中间测量。GT 可另有 contacts 与 physics.jsonl，OBS 不生成 GT 接触信息。release_requested 表示发出了张爪请求，最终结果以 VERIFY_DONE 及独立终局校验为准。
- 同帧事件按 event_index 排序。wall_clock_s 为实际等待时间，sim_time_s 为仿真时间。连续双摄只按 video_frame_idx 定位，不能拿仿真秒数换算有模型等待帧的视频时间。
- `geometry_queries.jsonl` 和 `geometry/` 承接 B1 的只读快照、图像与点云证据。诊断包按事件引用校验文件名、路径和内容摘要，JSON 经过脱敏。原始内容摘要用于原包溯源，脱敏改写后不再代表导出内容的摘要。未引用文件和本机回执数据库不导出。
- `receipts.sqlite3` 是本机执行去重记录，和人读的 decisions.md 分开。控制器先持久写入 unknown 再下发。若发生中断，最后一条命令可能没有配对的 receipt 事件，不得从缺失事件推断未执行。终态统计见 decision_metrics.receipts。回执有 executed、blocked、stopped、unknown 四类。
