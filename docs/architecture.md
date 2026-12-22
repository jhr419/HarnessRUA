# 执行边界

INIT 读取任务、当前场景和可用能力，输出有序 TaskStep。前瞻评估比较直接动作与临时暂存的风险。例如打开柜门会占据后续抓取通道时，可先把障碍移到可达支撑面。temporary 步不代替最终目标，步骤间的 scene_review 使用新观测复核剩余顺序。提示模板位于 prompts/。

FIND_OBJECT 绑定实体，PLAN_GRASP_PATH 生成轨迹，GRASP_EXECUTE 驱动适配器。搬运还经过 VERIFY_GRASP、FIND_PLACE、PLAN_PLACE_PATH、PLACE_EXECUTE；铰接及按钮交互走交互校验。VERIFY_DONE 通过后才能推进。模型建议受状态工具白名单、坐标变换、工作空间及执行预算限制。GT 使用仿真实体，OBS 使用图像、深度与本体感知，比较两者时保持初态和 seed 一致。

局部重试和恢复工具处理定位或接触失败，错误可升级至 LLM_RECOVERY。失败记忆记录目标和策略，供下一次规划避免重复。达到时间或轮次上限即停止。检查最终状态时分别读取 harness_done 和 objective_success，前者反映内部判断，后者来自环境。两者不一致时分别检查物理状态、模型判断和环境判据。

## v0.4.0 任务族 Skill

“特定商品名”在这里指具体仿真资产的名称或实例 ID，例如 `wine_bottle_1` 和 `black_book_1`。指令、感知绑定和事件可以保留这些英文原名。Skill 的触发条件只使用操作语义和可测几何。切换套件、资产名或编号不需要新增分支。

`configs/skills.yaml` 声明策略、阶段、特征与参数。状态机决定何时允许规划，`tools/task_skills.py` 生成轨迹，`SkillRegistry.select` 返回 `skill_id`、`skill_version`、`feature`、`selection_source` 和 `trigger_reason`。可以从 `plan_motion` 的 ToolEvent、内部 `plan_meta` 与两个相机的 `planned_path` 标注核对选择依据。计划生成、运动完成与环境成功分别记录。

|任务族|触发与动作约束|
|---|---|
|Planar Push|明确的 push/slide 意图、带目的地的可移动物体推送，或无法顶抓的宽扁物体。由 FIND_OBJECT 直接进入 FIND_PLACE。先检查物体及推指扫掠路径，再尝试 Dogleg Push。闭爪推送，水平退让，抬升后确认到位与支撑。|
|Oriented Rack Place|物体高径比至少 2.2 且支撑槽长宽比至少 2.4。比较两个相反方向的腕部可达性，倾转 82°，按抓取偏移补偿 TCP。GT 复核横卧方向、槽内位置和稳定接触。|
|Compartment Insert|先绑定命名隔槽。短轴不超过 82 mm、截面能容纳薄体或高出槽深的物体时，以 OBB 短轴确定闭合方向。顶面下 24 mm 抓取，转到隔槽方向后以 50 mm 为目标插入深度并保留至少 15 mm 的 TCP 净空。|
|Side Cavity 与 Hinged Door|同一夹具上方 40–220 mm 内的重叠顶面用于推断顶盖。沿开口法向在外侧 120 mm 预入，水平进出，退到外面才允许抬升。异常时停止，禁止在顶盖下垂直复位。立轴且力臂至少 90 mm 的门按当前角与关节端点生成圆弧。GT 终检要求关节误差不超过 0.12 rad，OBS 同时要求深度变化和视觉确认。|

### 坐标、感知与消融

- 用 `agentview` 的水平视线解释 `front of`、`in front of` 和 `behind`。由参照物半跨度、被移动物体半跨度和 35 mm 余量决定落点。共享支撑面按前序已放物体的实时位置择空闲侧，中心距下限采用两个短边半径之和减 10 mm。
- GT 从属于实际夹具的 site 和碰撞几何获取功能区与 OBB。桌面隐藏区不进入候选集，执行阶段不查原生成功判定。隔槽与侧腔用碰撞几何中心和稳定接触判断放置情况。资产的 Body Origin 不参与放置成败判断。
- OBS 对 RGB-D 前景点求水平最小外接矩形。复杂侧腔和铰链门用 `fixture_landmarks.md` 请求可见地标，再用相机内外参和深度重建。地标不足时拒绝猜测。单视角可能遮挡接触面，观测估计仍需实机或独立 OBS 闭环验证。
- `--no-skills` 或 `HARNESS_RUA_SKILLS=0` 关闭任务族提示与动作路由，并走 baseline。显式 CLI 开关优先于批处理清单。双摄标注可用于复查回退策略。几何可达性不能保证整臂无碰撞或关节可达，最终报告应并列展示 `harness_done` 和 `objective_success`。

## 独立完成判定

1. 执行期的 VERIFY_DONE 检查松爪、撤离、物体几何和支撑或关节状态。多步任务还要检查之前需要保持的目标。全部通过记为 `physical_success=true`，这个字段表示物理门槛通过，不代表独立人工标注。
2. 配备 VLM 的 GT 和 OBS 在整集即将结束时增加一次 `verify_task`。模型对照原始指令、初始画面、当前各相机画面和筛选后的物理读数，核对身份、位置关系和持续目标。模型无法放行未通过物理检查的动作。判定和可观察依据保存在 `semantic_review`、LLMCallEvent 和 DecisionEvent。只有 `satisfied` 可确认完成。`unsatisfied`、`uncertain` 或无效回复触发安全停止，避免在已稳定的场景里重复操作。未进入模型复核或缺少模型的合成测试中 `semantic_review` 为 null。合成测试使用原有物理检查。
3. `harness_done` 在调用环境裁判前确定。仿真结束后单独保存原生 `objective_success`，结果相异时标记 `judge_disagreement`。未能获取有效评分或基础设施失败时该字段为 null。兼容字段 `false_positive` 只描述 Harness 通过而环境未通过这一方向，不自动归因。汇总分别报告分歧数与可比较集数。

对同一回放的离线视觉复核与重新运行的完整 episode 分开存档，原始评测记录保持不变。
