# RoboDojo 四分支预验与十项任务盘点

2026-12-27 · Linux RTX 5090 · Isaac Sim · 内部诊断

**四个分支均进入真实仿真，四集均有原生评分，未取得满分。** 三次叠碗各 15 分，推 T 为 0 分。T0 能到达并搬碗，时间先耗尽。T2、T3 均有带物释放和撤离，T3 持物重试会掉碗。推 T 能推动，但不能稳定对齐。建议先处理持物恢复、终止记账和回位能力，再决定正式实验。单任务单格仅一次，不能比较胜率。

仅执行四集。未修改项目代码，未启动 160 或 864 集主矩阵。[视频和日志逐集索引](#逐集证据) · [GPU 记录](../outputs/robodojo_preflight/gpu.csv) · [分片校验](../outputs/robodojo_preflight/inventory/audit.json)。

## 逐集结果

|路 · 任务|单元|原生分 / 百分制|有效决策 / 请求|控制步 / 上限|输入 / 输出 Token|墙钟秒|终止原因|同屏视频与片长|
|---|---|---:|---:|---:|---:|---:|---|---|
|A · `stack_bowls`|S3_T0|0.15 / 15|90 / 91|332 / 800|1,238,531 / 4,041|1242.36|`Episode wall-clock budget exceeded`|[61d9 · 1182.12 s](../outputs/robodojo_preflight/A/stack_bowls_T0/S3_T0/episodes/20261227_131203_robodojo__taskstack_bowls__ep0_61d9/video.mp4)|
|A · `stack_bowls`|S3_T3|0.15 / 15|10 / 10|566 / 800|137,739 / 1,515|295.92|`Turn budget exceeded`|[e60e · 216.76 s](../outputs/robodojo_preflight/A/stack_bowls_T3/S3_T3/episodes/20261227_133246_robodojo__taskstack_bowls__ep0_e60e/video.mp4)|
|B · `stack_bowls`|S3_T2|0.15 / 15|14 / 14|449 / 800|193,127 / 1,914|328.33|`stop`|[12dc · 255.16 s](../outputs/robodojo_preflight/B/stack_bowls_T2/S3_T2/episodes/20261227_131203_robodojo__taskstack_bowls__ep0_12dc/video.mp4)|
|B · `push_T`|S3_T2|0 / 0|19 / 19|600 / 600|264,387 / 3,514|474.92|`simulator_end`|[281a · 401.56 s](../outputs/robodojo_preflight/B/push_T_T2/S3_T2/episodes/20261227_131732_robodojo__taskpush_T__ep0_281a/video.mp4)|

原生分取单集 `_result.json` 中的 details，百分制取顶层 score，四集 success 均为 false。决策含 stop 和规划失败，不含未返回有效动作的请求。Token 为后端记录。墙钟含启动与收尾，策略超时单独计算。下文时间点标注为视频秒时可按帧复查，停留画面不增加控制步。误差均比较指令和本体 TCP，不能解释为物体定位误差。

## 分支诊断

### 叠碗 T0 · 能到达并套叠两碗，先用完时间

第 30 轮首次闭夹已到碗沿，累计 103 步，策略用时约 380 s。[三视角关键帧](../outputs/robodojo_preflight/qa/61d9/selected.jpg)显示左腕搬起碗，开度从 5.73 mm 降至第 41 轮 2.66 mm，第 47 轮已为 0 mm，第 48 轮可见碗已脱离，早于第 50 轮主动开爪。第 59 轮再夹到 8.65 mm，第 80 轮开度从 3.61 到 85.73 mm，累计 294 步、约 1030 s。终帧左侧套叠、右侧尚有单碗，原生 15 分。

|请求|次数|控制步合计|均值|中位数|单次范围|
|---|---:|---:|---:|---:|---:|
|2 cm 平移|69|234|3.39|3|0–10|
|10° 旋转|17|74|4.35|4|4–8|
|全部 step|86|308|3.58|3|0–10|
|两次开、两次闭|4|24|6|6|6|

平移 X/Y/Z 分别 27/18/24 次、82/92/60 步。旋转 roll/pitch/yaw 为 16/1/0 次。第 43、47 轮均为 X 正向规划失败，0 步、仍差 20 mm。剔除这两次，84 次实际步进平均 3.67 步，位置误差中位数 0.76 mm、最大 3.17 mm，角误差最大 0.303°。单次控制步上限 20 未触发。

策略 1200.06 s 中请求延迟累计约 1116.8 s（93.1%）。第 90 轮完成时约 1191 s，第 91 次请求因整集预算被截断，记录 invalid，无动作。此时还剩 468 步、距 150 轮上限尚远。按前 90 轮 332 步的均值线性估算，150 轮约 553 步，但需约 1985 s。这是同一动作构成下的预算估算。实测否定了“800 步内连碗都够不到”，未证明能在任一预算内完成三碗及双臂复位。

### 叠碗 T2 · 带物释放成立，回位缺失

14 轮包括 5 次抓取、8 次放置和一次主动停止。4 次放置在接近点规划失败，分别是第 4–6、12 轮，均走 0 步，没有提前开爪。另 4 次走完接近、下降、开爪、上撤，分别消耗 44、40、62、54 步。开爪前的 TCP 高度误差依次为 +0.49、+0.11、+0.03、+2.58 mm。四次均略高，仍在适配器 8 mm / 5° 容差内，不能据此推断固定高度补偿量。

- [第 3、7 轮](../outputs/robodojo_preflight/qa/12dc/view02.jpg)左腕可见碗随夹爪搬运。第 7 轮 137.28 s 到位，137.72 s 夹爪从 4.30 张至 85.58 mm，138.40 s 撤至 955.86 mm。三只碗仍分开。第 8 轮右臂闭夹后抬升规划失败，第 9 轮左臂本已张开 88 mm，实际为空手移位。不能将四次执行完成都记为有效放碗。
- 第 10 轮右臂从低位直接进入放置接近段，存在尚未抬离就横移的风险。[第 11 轮](../outputs/robodojo_preflight/qa/12dc/view05.jpg)闭夹 7.71 mm，抬起后 2.90 mm。[第 13 轮](../outputs/robodojo_preflight/qa/12dc/view06.jpg)在 239.68 s 到达 845.58 mm，位置误差 2.70 mm、角误差 0.28°，240.08 s 开度 3.66 → 85.36 mm，241.24 s 撤至 982.91 mm，误差 0.16 mm。右腕见多层碗沿，未见撤离带起碗或明显撞散。
- 第 14 轮模型依据外观判断已套叠并停止。原生 15 分能证明至少达到两碗条件。两臂末姿相对初姿均相差约 90°，已超回位要求。无法单靠部分分判断三碗是否都稳定，也无法排除轻微擦碰。未发现开爪顺序或世界坐标轴颠倒的证据。

### 叠碗 T3 · 完整抓放可执行，失败后重试会松开已持物

10 轮中有 8 次 pick_place_at，另两次高位 push_along（第 4、8 轮）在接近段均为 0 步。第 1 轮抓前不可达。第 2、6、7、9 轮在抬升后无法规划放置接近点。第 3、5、10 轮完整执行，分别耗 130、89、85 步。第 5 轮闭到 0 mm，搬运时仍为 0 mm，不能算有效抓物。

- [第 3 轮右臂](../outputs/robodojo_preflight/qa/e60e/view02.jpg)在 63.32 s 闭至 6.61 mm，从 807.84 抬到 946.72 mm，夹宽 2.28 mm，随后带碗移至放置点上方 1002.94 mm。下降 20 步后仍差 8.15 mm，重规划再走 2 步至 865.42 mm，误差 0.48 mm、0.031°，再开至 85.47 mm。70.24 s 上撤到 999.66 mm，误差 5.65 mm。头部和腕部可见搬运与落碗，未见明显撞散。
- [第 9 → 10 轮](../outputs/robodojo_preflight/qa/e60e/view07.jpg)是主要风险。第 9 轮抬起后夹宽 3.09 mm，下一段走 0 步。第 10 轮重启抓取，在 907.89 mm 的抓前高度就从 3.12 张到 85.58 mm，210.88 s 可见碗落下倾斜。此处是重启抓取导致的提前释放，正常放置段的开爪次序正确。
- [重新抓起](../outputs/robodojo_preflight/qa/e60e/view08.jpg)后开度 8.71 → 2.92 mm，抬至 946.73 mm，转移到 964.91 mm，下探至 825.53 mm 后开爪，位置误差 0.65 mm、角误差 0.105°。[撤离](../outputs/robodojo_preflight/qa/e60e/view09.jpg)至 964.92 mm，误差 0.14 mm。末帧第三只碗仍在已有堆叠旁，余 234 步但已满 10 轮。三次完整放置的高度残差 +0.42、+0.13、+0.53 mm，没有发现足以解释错放的固定高度偏置、晚开爪或坐标变换错误。未使用接触真值，无法排除短暂擦碰。

### 推 T · 能推动，未稳定对齐

[逐轮头部画面](../outputs/robodojo_preflight/qa/281a/head.jpg)与[左右腕对照](../outputs/robodojo_preflight/qa/281a/view10.jpg)显示，前两轮块体变化很小，第 3 轮转动，第 4–5 轮明显平移到灰垫附近。第 6–12 轮虽执行，轮末位置和朝向变化很小。第 13 轮 271.96–272.32 s，左腕可见夹爪靠近横杆、T 块偏转，撤离时已滑离灰垫。第 14 轮改右臂推回一段，终帧仍错位。视觉证据支持部分推扫发生接触，无法证明全程保持接触或测量接触力。

- 19 次调用，第 1–14、17、18 轮共 16 次完成闭爪、下降、推扫和撤离。第 15、16 轮在接近段各耗 19、7 步后失败。第 19 轮仅余 16 步，接近点重规划 12+3+1 步后用尽，仍差 35.78 mm、6.44°，没有下探。末条决策记为 success，E384 回执为 blocked。该轮不能计入完整推扫。
- 宏固定俯视、世界偏航 0°，沿模型给出的两点移动，不随推向转腕。16 次扫段终点开度均为 0 mm，位置误差 0.15–2.47 mm。指令高度 773–775 mm，扫段实测 772.79–777.32 mm，未见持续悬空或穿桌的证据。第 5 轮中途比指令高 4.32 mm。第 18 轮姿态偏差峰值 7.76°，三次扫段末位置误差 42.84 → 12.68 → 2.47 mm。末端能到点，物体仍可能滑转。
- 官方判定同时检查平面位置 7 mm、姿态 7°、回位和不抬离限制（1 cm）。0 分与画面错位、双臂未回位相符。没有物体真值或逐谓词结果，无法报告物体精确误差或断言触发抬离罚则。单集不能估计接触可靠率。

## 最小修复建议（待审阅）

### P0 · 正式比较前

1. **防止持物重试时自动松爪。** [宏执行器](../harness/src/harness_rua/adapters/robodojo_adapter.py#L314-L357)应在闭爪后保留已完成阶段。抬升或转移受阻时显式报告可能持物，允许先安全抬升或续放。无法确认时停止并请求新决策，避免重启抓取在空中开爪。仅依据已有动作历史、RGB 与本体反馈，不能单靠开度判定持物。
2. **区分仿真终止、宏完成和任务成功。** [执行器](../harness/src/harness_rua/adapters/robodojo_adapter.py#L313-L331)因环境停止而短路时，[引擎](../harness/src/harness_rua/core/engine.py#L947-L980)仍可能写 success。保存最后完成阶段和截断原因，以原生分为准。用合成回执覆盖接近、下降、释放、撤离中断四种情况。
3. **统一回位与指令可见性。** 先核对允许使用的官方指令字段，四档采用同一口径，不注入评分脚本、隐藏条件或布局先验。对九项需回位的任务，预先约定各档可用的显式回位方式，用初始本体读数并计入预算，持物时禁止盲目复位。若保持当前动作集，必须单列接口缺失对结果的影响，不能把未回位全部归因于模型。

### P1 · 可选优化

- 同时报告决策轮数、控制步与墙钟三类预算及截断比例。T0 先做离线时延分析，预先确定统一的比较口径。当前结果不支持直接上调环境步数。
- 在独立合成场景中比较推扫中段高度、偏航与视觉位移，评估是否需要可选偏航和分段反馈。放置按到位、开爪、撤离分别记录，不据这四集硬编码高度或抓点。

## 十项任务盘点与分片校验

**两片均通过，160 个组合唯一，矩阵实跑 0 集。** [官方 Agent Track 规则](https://robodojo-benchmark.com/leaderboard/agent-rule)的均分覆盖 Generalization、Precision、Long-Horizon、Memory，排除 Open。本次仅为前两维的内部子集，未含 `general_pickup`，不能据此宣称官方全轨成绩或合规。官方禁止利用 RoboDojo 布局试跑反馈迭代优化参赛系统。

[任务分组](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/d419d611ff7c5541be986c43e63420fa70e792c8/scripts/internal/task_inventory.py)及下表来自 5090 上的 RoboDojo `d419d611ff7c`。配置路径相对 `~/RoboDojo/task/RoboDojo/`，任务名链接到同版实现。每项均通过 YAML 解析、实现文件及 layout 0 文件非空检查，未读取布局内容。短句来自 `gen_instruction`，另存[完整官方细则和评分原文](../outputs/robodojo_preflight/inventory/official_instructions.md)。风险为静态判断，尚无 T1 优势的实测比较。

|分片|任务|配置|官方短指令|控制步上限|评分档位（百分制）|动作适配风险|
|---|---|---|---|---:|---|---|
|A · 泛化|[`stack_bowls`](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/d419d611ff7c5541be986c43e63420fa70e792c8/task/RoboDojo/tasks/stack_bowls.py)|`config/stack_bowls.yml`|Stack the three bowls together.|800|分阶段 0/15/100|中。两次套叠，要求碗口对正、底碗平稳。高处释放或撤离擦碰会破坏已有堆叠。|
|A · 泛化|[`push_T`](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/d419d611ff7c5541be986c43e63420fa70e792c8/task/RoboDojo/tasks/push_T.py)|`config/push_T.yml`|Push the T-shaped block to align it precisely with the gray T-shaped pad.|600|二值 0/100|高。平移与旋转均需对齐，不可抬起。推扫偏航固定为 0°，T1 可改接触角再推。|
|A · 泛化|[`pack_objects_into_box`](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/d419d611ff7c5541be986c43e63420fa70e792c8/task/RoboDojo/tasks/pack_objects_into_box.py)|`config/pack_objects_into_box.yml`|Place all the objects into the box with their front sides facing left.|1300|分阶段 0/10/25/50/100|中高。四件均须朝左且箱体对齐。宏可设偏航，狭窄空间重排和避障困难。|
|A · 泛化|[`hang_mugs`](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/d419d611ff7c5541be986c43e63420fa70e792c8/task/RoboDojo/tasks/hang_mugs.py)|`config/hang_mugs.yml`|Hang all the mugs on the mug rack.|800|分阶段 0/15/40/100|高。三只杯柄依次穿过支架。T1 可侧向进给、倾斜并绕架退出。|
|A · 泛化|[`stack_blocks`](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/d419d611ff7c5541be986c43e63420fa70e792c8/task/RoboDojo/tasks/stack_blocks.py)|`config/stack_blocks.yml`|Stack the three blocks with different textures.|550|分阶段 0/15/100|中。三块居中保持稳定，第二次放置可能扰动底层。|
|B · 精度|[`insert_tubes`](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/d419d611ff7c5541be986c43e63420fa70e792c8/task/RoboDojo/tasks/insert_tubes.py)|`config/insert_tubes.yml`|Insert the three tubes into the rack one by one.|500|分阶段 0/20/40/100|高。三管逐一竖直插入，T1 可持管微调倾角、插深再放手。|
|B · 精度|[`plug_in_charger`](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/d419d611ff7c5541be986c43e63420fa70e792c8/task/RoboDojo/tasks/plug_in_charger.py)|`config/plug_in_charger.yml`|Plug the charger into the power strip.|400|二值 0/100|高。插脚对孔、插到底再放，T1 可在受阻时保持夹持纠偏。|
|B · 精度|[`deposit_coin`](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/d419d611ff7c5541be986c43e63420fa70e792c8/task/RoboDojo/tasks/deposit_coin.py)|`config/deposit_coin.yml`|Pick up the coin from the holder and insert it precisely into the coin bank.|300|分阶段 0/20/100|高。取币后抬高 8 cm 有部分分。狭槽要求精细定向和控深，T1 可分段进给。|
|B · 精度|[`insert_key`](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/d419d611ff7c5541be986c43e63420fa70e792c8/task/RoboDojo/tasks/insert_key.py)|`config/insert_key.yml`|Pick up the key, hand it over to the other hand, insert it into the keyhole, then turn it.|300|分阶段 0/15/100|极高。短句要求双臂交接，详述要求插入后顺时针转约 60°、留钥匙在孔内。T1 可分臂控制，保持夹紧转动。交接本身无独立分。|
|B · 精度|[`build_tower`](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/d419d611ff7c5541be986c43e63420fa70e792c8/task/RoboDojo/tasks/build_tower.py)|`config/build_tower.yml`|Build a tower using the wooden blocks and wooden boards.|1050|分阶段 0/10/30/100|高。八件分层，支撑件须左右配对。T3 默认仅 10 轮，若每件一次抓放，仅余 2 轮纠错或结束。|

[官方评测器](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/d419d611ff7c5541be986c43e63420fa70e792c8/src/eval_client/eval_env.py#L931-L978)将单集分数记录在 0–1，汇总时乘 100。满分要求终判成功，部分分不能代替成功。[适配器](../harness/src/harness_rua/adapters/robodojo_adapter.py#L171-L174)的实时剩余步为 `step_lim − take_action_cnt[0]`。矩阵的 `--horizon 3000` 与 T0/T1/T2/T3 的 150/60/20/10 轮决策预算都不能替代该上限。

**共性风险。** 除 `insert_key` 外，9 项满分均检查双臂回位。[判据](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/d419d611ff7c5541be986c43e63420fa70e792c8/env/reward_manager/func_parser.py#L2677-L2691)按每个目标臂末端逐轴误差 ≤0.15 m、转角 ≤20° 判断。[T2/T3 宏](../harness/src/harness_rua/adapters/robodojo_adapter.py#L342-L357)仅垂直撤离，推后保持闭爪，无独立回位与开爪动作。T1 可指定姿态并开爪。[官方观测](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/d419d611ff7c5541be986c43e63420fa70e792c8/env/observation_manager/obs_manager.py#L110-L111)把详述置于 `extra_info.detailed_instruction`，[当前适配器](../harness/src/harness_rua/adapters/robodojo_adapter.py#L123-L129)仅读短指令，可能漏掉回位、朝向和释放条件。

**验证边界。** 5090 分别运行 [A 片 dry-run](../outputs/robodojo_preflight/inventory/shard_a/matrix_summary.csv) 和 [B 片 dry-run](../outputs/robodojo_preflight/inventory/shard_b/matrix_summary.csv)。[矩阵脚本](../harness/scripts/run_st_matrix.py#L167-L171)在 dry-run 时跳过 rollout，仅生成格表。因此额外捕获各格实际参数，交给 [CLI](../harness/src/harness_rua/cli.py#L270-L318) 校验并构建作业，在内存中用 mock 替代执行器，未启动仿真、渲染或模型。两片均为 16 格 × 5 任务 × 1 集，[A 片 80 项](../outputs/robodojo_preflight/inventory/shard_a/jobs.csv)、[B 片 80 项](../outputs/robodojo_preflight/inventory/shard_b/jobs.csv) 按 `(cell, task_id, episode_idx, seed)` 去重共 160 项。原始 `job_id` 跨格重复，须保留格目录。参数为 seed 0、episode 0、obs、全视频、Codex CLI / gpt-6.3-astra / medium、1200 s / 180 s。脚本与 CLI 哈希同本地。[命令、源码哈希、解析结果](../outputs/robodojo_preflight/inventory/audit.json)可复查。未验证全部任务的资产加载、物理可达性和在线模型可用性。

## 运行与质检

5090 上使用 Codex CLI、gpt-6.3-astra、medium、seed 0、layout 0、obs、全视频、单集 1200 s、单请求 180 s。[启动记录](../outputs/robodojo_preflight/preflight.sh)固定每路单 worker。A 依次使用端口 40073、56193，B 使用 59049、48867。首两集 13:12:03 UTC 同秒启动，B 在 A 的 T0 期间完成两集，T3 随后单独运行。GPU 每 2 秒采样，770 条记录，最大间隔 2.003 s。北京时间 21:17:07.471 采到全卡峰值 18,811 MiB，最低空闲 13,291 MiB。采样不能排除更短的峰值。

本地为 HarnessRUA-v05 的 research/v0.5，基线 e2453da810b8 加既有工作区改动。远端无 Git 元数据，按[116 个运行文件哈希](../outputs/robodojo_preflight/qa/runtime.sha256)核对一致。[925 个文件](../outputs/robodojo_preflight/episodes.sha256)在两端 SHA-256 一致。四次进程退出码均为 0，无基础设施崩溃。逐集核对模型请求，只见官方短指令、历史、预算、本体反馈和头部、左腕、右腕 RGB，未发现物体真值位姿、真值深度或裁判反馈进入策略。评分仅在事后读取。

|集号|左臂末态偏离 mm / °|右臂末态偏离 mm / °|请求延迟合计 s|事件|输入 PNG|每路原片帧|
|---|---:|---:|---:|---:|---:|---:|
|61d9|196.5 / 88.5|0.5 / 68.5|1116.8|728|273|333|
|e60e|214.5 / 120.0|58.4 / 120.0|170.1|237|30|567|
|281a|273.4 / 92.0|188.9 / 89.2|352.5|387|57|601|
|12dc|48.4 / 90.0|202.6 / 90.0|216.7|208|42|450|

共 1560 条事件、402 张 RGB 输入、1947 个控制步。每路原片包含各集初始帧，共 1951 帧。

偏离按首个请求与末次回执的 TCP 最大单轴位移和四元数夹角计算，仅作回位诊断。核对 292 条动作回执与决策文档事件号、控制步和逐步本体记录。四个 SQLite 完整性检查通过，逐帧解码 4 条 1920×520、25 fps 同屏视频，控制帧与 12 条原片逐路对照，未见空白控制画面。关键帧图只显示实际有动作的段末和初始帧，0 步失败请查事件及逐段误差表。

## 逐集证据

### S3_T0 · stack_bowls · 61d9

[同屏](../outputs/robodojo_preflight/A/stack_bowls_T0/S3_T0/episodes/20261227_131203_robodojo__taskstack_bowls__ep0_61d9/video.mp4) · [头部](../outputs/robodojo_preflight/A/stack_bowls_T0/S3_T0/episodes/20261227_131203_robodojo__taskstack_bowls__ep0_61d9/episode_0000000_cam_head_fail.mp4) · [左腕](../outputs/robodojo_preflight/A/stack_bowls_T0/S3_T0/episodes/20261227_131203_robodojo__taskstack_bowls__ep0_61d9/episode_0000000_cam_left_wrist_fail.mp4) · [右腕](../outputs/robodojo_preflight/A/stack_bowls_T0/S3_T0/episodes/20261227_131203_robodojo__taskstack_bowls__ep0_61d9/episode_0000000_cam_right_wrist_fail.mp4) · [事件](../outputs/robodojo_preflight/A/stack_bowls_T0/S3_T0/episodes/20261227_131203_robodojo__taskstack_bowls__ep0_61d9/events.jsonl) · [决策](../outputs/robodojo_preflight/A/stack_bowls_T0/S3_T0/episodes/20261227_131203_robodojo__taskstack_bowls__ep0_61d9/decisions.md) · [回执](../outputs/robodojo_preflight/A/stack_bowls_T0/S3_T0/episodes/20261227_131203_robodojo__taskstack_bowls__ep0_61d9/receipts.sqlite3) · [帧索引](../outputs/robodojo_preflight/A/stack_bowls_T0/S3_T0/episodes/20261227_131203_robodojo__taskstack_bowls__ep0_61d9/frames.jsonl) · [输入](../outputs/robodojo_preflight/A/stack_bowls_T0/S3_T0/episodes/20261227_131203_robodojo__taskstack_bowls__ep0_61d9/llm_frames) · [原生分](../outputs/robodojo_preflight/A/stack_bowls_T0/S3_T0/episodes/20261227_131203_robodojo__taskstack_bowls__ep0_61d9/_result.json) · [摘要](../outputs/robodojo_preflight/A/stack_bowls_T0/S3_T0/episodes/20261227_131203_robodojo__taskstack_bowls__ep0_61d9/summary.json) · [清单](../outputs/robodojo_preflight/A/stack_bowls_T0/S3_T0/episodes/20261227_131203_robodojo__taskstack_bowls__ep0_61d9/manifest.json) · [策略](../outputs/robodojo_preflight/A/stack_bowls_T0/S3_T0/episodes/20261227_131203_robodojo__taskstack_bowls__ep0_61d9/policy.json) · [stdout](../outputs/robodojo_preflight/A/stack_bowls_T0/S3_T0/episodes/20261227_131203_robodojo__taskstack_bowls__ep0_61d9/worker_stdout.log) · [stderr](../outputs/robodojo_preflight/A/stack_bowls_T0/S3_T0/episodes/20261227_131203_robodojo__taskstack_bowls__ep0_61d9/worker_stderr.log) · [启动日志](../outputs/robodojo_preflight/A/stack_bowls_T0/launcher.log) · [逐段误差](../outputs/robodojo_preflight/qa/61d9/motion.csv) · [事件检查](../outputs/robodojo_preflight/qa/61d9/audit.json) · [视频检查](../outputs/robodojo_preflight/qa/61d9/film.json)

三视角关键帧按控制步排列。[1](../outputs/robodojo_preflight/qa/61d9/view00.jpg) · [2](../outputs/robodojo_preflight/qa/61d9/view01.jpg) · [3](../outputs/robodojo_preflight/qa/61d9/view02.jpg) · [4](../outputs/robodojo_preflight/qa/61d9/view03.jpg) · [5](../outputs/robodojo_preflight/qa/61d9/view04.jpg) · [6](../outputs/robodojo_preflight/qa/61d9/view05.jpg) · [7](../outputs/robodojo_preflight/qa/61d9/view06.jpg) · [8](../outputs/robodojo_preflight/qa/61d9/view07.jpg) · [9](../outputs/robodojo_preflight/qa/61d9/view08.jpg) · [10](../outputs/robodojo_preflight/qa/61d9/view09.jpg) · [11](../outputs/robodojo_preflight/qa/61d9/view10.jpg) · [12](../outputs/robodojo_preflight/qa/61d9/view11.jpg) · [13](../outputs/robodojo_preflight/qa/61d9/view12.jpg) · [14](../outputs/robodojo_preflight/qa/61d9/view13.jpg) · [15](../outputs/robodojo_preflight/qa/61d9/view14.jpg)

### S3_T3 · stack_bowls · e60e

[同屏](../outputs/robodojo_preflight/A/stack_bowls_T3/S3_T3/episodes/20261227_133246_robodojo__taskstack_bowls__ep0_e60e/video.mp4) · [头部](../outputs/robodojo_preflight/A/stack_bowls_T3/S3_T3/episodes/20261227_133246_robodojo__taskstack_bowls__ep0_e60e/episode_0000000_cam_head_fail.mp4) · [左腕](../outputs/robodojo_preflight/A/stack_bowls_T3/S3_T3/episodes/20261227_133246_robodojo__taskstack_bowls__ep0_e60e/episode_0000000_cam_left_wrist_fail.mp4) · [右腕](../outputs/robodojo_preflight/A/stack_bowls_T3/S3_T3/episodes/20261227_133246_robodojo__taskstack_bowls__ep0_e60e/episode_0000000_cam_right_wrist_fail.mp4) · [事件](../outputs/robodojo_preflight/A/stack_bowls_T3/S3_T3/episodes/20261227_133246_robodojo__taskstack_bowls__ep0_e60e/events.jsonl) · [决策](../outputs/robodojo_preflight/A/stack_bowls_T3/S3_T3/episodes/20261227_133246_robodojo__taskstack_bowls__ep0_e60e/decisions.md) · [回执](../outputs/robodojo_preflight/A/stack_bowls_T3/S3_T3/episodes/20261227_133246_robodojo__taskstack_bowls__ep0_e60e/receipts.sqlite3) · [帧索引](../outputs/robodojo_preflight/A/stack_bowls_T3/S3_T3/episodes/20261227_133246_robodojo__taskstack_bowls__ep0_e60e/frames.jsonl) · [输入](../outputs/robodojo_preflight/A/stack_bowls_T3/S3_T3/episodes/20261227_133246_robodojo__taskstack_bowls__ep0_e60e/llm_frames) · [原生分](../outputs/robodojo_preflight/A/stack_bowls_T3/S3_T3/episodes/20261227_133246_robodojo__taskstack_bowls__ep0_e60e/_result.json) · [摘要](../outputs/robodojo_preflight/A/stack_bowls_T3/S3_T3/episodes/20261227_133246_robodojo__taskstack_bowls__ep0_e60e/summary.json) · [清单](../outputs/robodojo_preflight/A/stack_bowls_T3/S3_T3/episodes/20261227_133246_robodojo__taskstack_bowls__ep0_e60e/manifest.json) · [策略](../outputs/robodojo_preflight/A/stack_bowls_T3/S3_T3/episodes/20261227_133246_robodojo__taskstack_bowls__ep0_e60e/policy.json) · [stdout](../outputs/robodojo_preflight/A/stack_bowls_T3/S3_T3/episodes/20261227_133246_robodojo__taskstack_bowls__ep0_e60e/worker_stdout.log) · [stderr](../outputs/robodojo_preflight/A/stack_bowls_T3/S3_T3/episodes/20261227_133246_robodojo__taskstack_bowls__ep0_e60e/worker_stderr.log) · [启动日志](../outputs/robodojo_preflight/A/stack_bowls_T3/launcher.log) · [逐段误差](../outputs/robodojo_preflight/qa/e60e/motion.csv) · [事件检查](../outputs/robodojo_preflight/qa/e60e/audit.json) · [视频检查](../outputs/robodojo_preflight/qa/e60e/film.json)

三视角关键帧按控制步排列。[1](../outputs/robodojo_preflight/qa/e60e/view00.jpg) · [2](../outputs/robodojo_preflight/qa/e60e/view01.jpg) · [3](../outputs/robodojo_preflight/qa/e60e/view02.jpg) · [4](../outputs/robodojo_preflight/qa/e60e/view03.jpg) · [5](../outputs/robodojo_preflight/qa/e60e/view04.jpg) · [6](../outputs/robodojo_preflight/qa/e60e/view05.jpg) · [7](../outputs/robodojo_preflight/qa/e60e/view06.jpg) · [8](../outputs/robodojo_preflight/qa/e60e/view07.jpg) · [9](../outputs/robodojo_preflight/qa/e60e/view08.jpg) · [10](../outputs/robodojo_preflight/qa/e60e/view09.jpg)

### S3_T2 · push_T · 281a

[同屏](../outputs/robodojo_preflight/B/push_T_T2/S3_T2/episodes/20261227_131732_robodojo__taskpush_T__ep0_281a/video.mp4) · [头部](../outputs/robodojo_preflight/B/push_T_T2/S3_T2/episodes/20261227_131732_robodojo__taskpush_T__ep0_281a/episode_0000000_cam_head_fail.mp4) · [左腕](../outputs/robodojo_preflight/B/push_T_T2/S3_T2/episodes/20261227_131732_robodojo__taskpush_T__ep0_281a/episode_0000000_cam_left_wrist_fail.mp4) · [右腕](../outputs/robodojo_preflight/B/push_T_T2/S3_T2/episodes/20261227_131732_robodojo__taskpush_T__ep0_281a/episode_0000000_cam_right_wrist_fail.mp4) · [事件](../outputs/robodojo_preflight/B/push_T_T2/S3_T2/episodes/20261227_131732_robodojo__taskpush_T__ep0_281a/events.jsonl) · [决策](../outputs/robodojo_preflight/B/push_T_T2/S3_T2/episodes/20261227_131732_robodojo__taskpush_T__ep0_281a/decisions.md) · [回执](../outputs/robodojo_preflight/B/push_T_T2/S3_T2/episodes/20261227_131732_robodojo__taskpush_T__ep0_281a/receipts.sqlite3) · [帧索引](../outputs/robodojo_preflight/B/push_T_T2/S3_T2/episodes/20261227_131732_robodojo__taskpush_T__ep0_281a/frames.jsonl) · [输入](../outputs/robodojo_preflight/B/push_T_T2/S3_T2/episodes/20261227_131732_robodojo__taskpush_T__ep0_281a/llm_frames) · [原生分](../outputs/robodojo_preflight/B/push_T_T2/S3_T2/episodes/20261227_131732_robodojo__taskpush_T__ep0_281a/_result.json) · [摘要](../outputs/robodojo_preflight/B/push_T_T2/S3_T2/episodes/20261227_131732_robodojo__taskpush_T__ep0_281a/summary.json) · [清单](../outputs/robodojo_preflight/B/push_T_T2/S3_T2/episodes/20261227_131732_robodojo__taskpush_T__ep0_281a/manifest.json) · [策略](../outputs/robodojo_preflight/B/push_T_T2/S3_T2/episodes/20261227_131732_robodojo__taskpush_T__ep0_281a/policy.json) · [stdout](../outputs/robodojo_preflight/B/push_T_T2/S3_T2/episodes/20261227_131732_robodojo__taskpush_T__ep0_281a/worker_stdout.log) · [stderr](../outputs/robodojo_preflight/B/push_T_T2/S3_T2/episodes/20261227_131732_robodojo__taskpush_T__ep0_281a/worker_stderr.log) · [启动日志](../outputs/robodojo_preflight/B/push_T_T2/launcher.log) · [逐段误差](../outputs/robodojo_preflight/qa/281a/motion.csv) · [事件检查](../outputs/robodojo_preflight/qa/281a/audit.json) · [视频检查](../outputs/robodojo_preflight/qa/281a/film.json)

三视角关键帧按控制步排列。[1](../outputs/robodojo_preflight/qa/281a/view00.jpg) · [2](../outputs/robodojo_preflight/qa/281a/view01.jpg) · [3](../outputs/robodojo_preflight/qa/281a/view02.jpg) · [4](../outputs/robodojo_preflight/qa/281a/view03.jpg) · [5](../outputs/robodojo_preflight/qa/281a/view04.jpg) · [6](../outputs/robodojo_preflight/qa/281a/view05.jpg) · [7](../outputs/robodojo_preflight/qa/281a/view06.jpg) · [8](../outputs/robodojo_preflight/qa/281a/view07.jpg) · [9](../outputs/robodojo_preflight/qa/281a/view08.jpg) · [10](../outputs/robodojo_preflight/qa/281a/view09.jpg) · [11](../outputs/robodojo_preflight/qa/281a/view10.jpg) · [12](../outputs/robodojo_preflight/qa/281a/view11.jpg) · [13](../outputs/robodojo_preflight/qa/281a/view12.jpg) · [14](../outputs/robodojo_preflight/qa/281a/view13.jpg) · [15](../outputs/robodojo_preflight/qa/281a/view14.jpg) · [16](../outputs/robodojo_preflight/qa/281a/view15.jpg) · [17](../outputs/robodojo_preflight/qa/281a/view16.jpg)

### S3_T2 · stack_bowls · 12dc

[同屏](../outputs/robodojo_preflight/B/stack_bowls_T2/S3_T2/episodes/20261227_131203_robodojo__taskstack_bowls__ep0_12dc/video.mp4) · [头部](../outputs/robodojo_preflight/B/stack_bowls_T2/S3_T2/episodes/20261227_131203_robodojo__taskstack_bowls__ep0_12dc/episode_0000000_cam_head_fail.mp4) · [左腕](../outputs/robodojo_preflight/B/stack_bowls_T2/S3_T2/episodes/20261227_131203_robodojo__taskstack_bowls__ep0_12dc/episode_0000000_cam_left_wrist_fail.mp4) · [右腕](../outputs/robodojo_preflight/B/stack_bowls_T2/S3_T2/episodes/20261227_131203_robodojo__taskstack_bowls__ep0_12dc/episode_0000000_cam_right_wrist_fail.mp4) · [事件](../outputs/robodojo_preflight/B/stack_bowls_T2/S3_T2/episodes/20261227_131203_robodojo__taskstack_bowls__ep0_12dc/events.jsonl) · [决策](../outputs/robodojo_preflight/B/stack_bowls_T2/S3_T2/episodes/20261227_131203_robodojo__taskstack_bowls__ep0_12dc/decisions.md) · [回执](../outputs/robodojo_preflight/B/stack_bowls_T2/S3_T2/episodes/20261227_131203_robodojo__taskstack_bowls__ep0_12dc/receipts.sqlite3) · [帧索引](../outputs/robodojo_preflight/B/stack_bowls_T2/S3_T2/episodes/20261227_131203_robodojo__taskstack_bowls__ep0_12dc/frames.jsonl) · [输入](../outputs/robodojo_preflight/B/stack_bowls_T2/S3_T2/episodes/20261227_131203_robodojo__taskstack_bowls__ep0_12dc/llm_frames) · [原生分](../outputs/robodojo_preflight/B/stack_bowls_T2/S3_T2/episodes/20261227_131203_robodojo__taskstack_bowls__ep0_12dc/_result.json) · [摘要](../outputs/robodojo_preflight/B/stack_bowls_T2/S3_T2/episodes/20261227_131203_robodojo__taskstack_bowls__ep0_12dc/summary.json) · [清单](../outputs/robodojo_preflight/B/stack_bowls_T2/S3_T2/episodes/20261227_131203_robodojo__taskstack_bowls__ep0_12dc/manifest.json) · [策略](../outputs/robodojo_preflight/B/stack_bowls_T2/S3_T2/episodes/20261227_131203_robodojo__taskstack_bowls__ep0_12dc/policy.json) · [stdout](../outputs/robodojo_preflight/B/stack_bowls_T2/S3_T2/episodes/20261227_131203_robodojo__taskstack_bowls__ep0_12dc/worker_stdout.log) · [stderr](../outputs/robodojo_preflight/B/stack_bowls_T2/S3_T2/episodes/20261227_131203_robodojo__taskstack_bowls__ep0_12dc/worker_stderr.log) · [启动日志](../outputs/robodojo_preflight/B/stack_bowls_T2/launcher.log) · [逐段误差](../outputs/robodojo_preflight/qa/12dc/motion.csv) · [事件检查](../outputs/robodojo_preflight/qa/12dc/audit.json) · [视频检查](../outputs/robodojo_preflight/qa/12dc/film.json)

三视角关键帧按控制步排列。[1](../outputs/robodojo_preflight/qa/12dc/view00.jpg) · [2](../outputs/robodojo_preflight/qa/12dc/view01.jpg) · [3](../outputs/robodojo_preflight/qa/12dc/view02.jpg) · [4](../outputs/robodojo_preflight/qa/12dc/view03.jpg) · [5](../outputs/robodojo_preflight/qa/12dc/view04.jpg) · [6](../outputs/robodojo_preflight/qa/12dc/view05.jpg) · [7](../outputs/robodojo_preflight/qa/12dc/view06.jpg)
