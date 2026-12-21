# 执行边界

INIT 读取任务、当前场景和可用能力，输出有序 TaskStep。前瞻评估比较直接动作与临时暂存的风险。例如打开柜门会占据后续抓取通道时，可先把障碍移到可达支撑面。temporary 步不代替最终目标，步骤间的 scene_review 使用新观测复核剩余顺序。提示模板位于 prompts/。

FIND_OBJECT 绑定实体，PLAN_GRASP_PATH 生成轨迹，GRASP_EXECUTE 驱动适配器。搬运还经过 VERIFY_GRASP、FIND_PLACE、PLAN_PLACE_PATH、PLACE_EXECUTE；铰接及按钮交互走交互校验。VERIFY_DONE 通过后才能推进。模型建议受状态工具白名单、坐标变换、工作空间及执行预算限制。GT 使用仿真实体，OBS 使用图像、深度与本体感知，比较两者时保持初态和 seed 一致。

局部重试和恢复工具处理定位或接触失败，错误可升级至 LLM_RECOVERY。失败记忆记录目标和策略，供下一次规划避免重复。达到时间或轮次上限即停止。检查最终状态时分别读取 harness_done 和 objective_success，前者反映内部判断，后者来自环境。两者不一致应调查校验或目标绑定。
