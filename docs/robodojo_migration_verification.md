# RoboDojo 迁移与双模型联调验收

2026-12-27 在 `research/v0.5` 上完成联调。**采用模式 B**，RTX 5090 同时跑两个 Isaac Sim 进程，GPT 由 5090 上的 Codex CLI 调用，Qwen 由 A800 的 vLLM 提供。两条线路均独立于 Mac。未启动全量矩阵，未跑 LIBERO 正式评测。

[逐集视频及日志索引](../outputs/robodojo_migration/INDEX.md) · [16 次启动的明细](../outputs/robodojo_migration/episodes.csv) · [质检统计](../outputs/robodojo_migration/qa/counts.json)。实验文件保存在 Mac 与 5090 各自项目的 `outputs/robodojo_migration/`，不随 Git 同步。

## 结果和评分口径

所有实测均为 `general_pickup`、seed 0、layout 0，目标为将薄荷绿剪刀提起 10 cm。官方 `task/RoboDojo/tasks/general_pickup.py` 和 `env/reward_manager/func_parser.py` 要求目标物体相对初始位置升高 **> 0.10 m**，且其他可移动物体没有被抬高 **> 0.05 m**。本任务只给 0 或 1 分。单集 `_result.json` 中 `details["0"].score=1.0` 对应顶层 `score=100.0`。中途调整抓点、夹空或规划受阻没有独立扣分。以原生 `success` 统计结果，保留 Harness 自报字段。仿真器先结束时可能同时出现 `harness_done=false` 和 `objective_success=true`。

下表每行一集。请求包含无可见输出的 API 请求，决策仅计解析通过的模型 JSON。Token 按后端记录的输入和输出列出，含后端自身开销，不能直接换算为费用。

|版本与运行方式|单元|原生分|请求 / 决策|控制步|输入 / 输出 Token|墙钟秒|同屏 MP4|
|---|---|---:|---:|---:|---:|---:|---|
|修订 GPT 单进程|S3_T1|1.0|9 / 9|86|123,062 / 808|205.04|[d96b · 157.44 s](../outputs/robodojo_migration/stage2_gpt_05/S3_T1/episodes/20261227_082905_robodojo__taskgeneral_pickup__ep0_d96b/video.mp4)|
|修订 GPT 单进程|S3_T2|1.0|4 / 4|63|54,012 / 1,817|193.98|[4030 · 147.36 s](../outputs/robodojo_migration/stage2_gpt_05/S3_T2/episodes/20261227_083230_robodojo__taskgeneral_pickup__ep0_4030/video.mp4)|
|修订 GPT 并行|S3_T2|1.0|2 / 2|79|26,635 / 711|118.34|[3c6d · 70.44 s](../outputs/robodojo_migration/stage3_gpt_v2/S3_T2/episodes/20261227_084233_robodojo__taskgeneral_pickup__ep0_3c6d/video.mp4)|
|修订 Qwen low 并行|S3_T2|0.0|8 / 8|114|25,772 / 20,116|477.36|[937c · 427.6 s](../outputs/robodojo_migration/stage3_qwen_low_v2/S3_T2/episodes/20261227_084233_robodojo__taskgeneral_pickup__ep0_937c/video.mp4)|
|修订 Qwen off|S3_T2|0.0|6 / 6|0|19,145 / 591|59.02|[5fe5 · 19.56 s](../outputs/robodojo_migration/stage3_qwen_off_v2/S3_T2/episodes/20261227_084513_robodojo__taskgeneral_pickup__ep0_5fe5/video.mp4)|
|首版 GPT 单进程|S3_T1|1.0|30 / 30|165|414,848 / 2,616|605.00|[7a67 · 553.72 s](../outputs/robodojo_migration/stage2_gpt_04/S3_T1/episodes/20261227_080200_robodojo__taskgeneral_pickup__ep0_7a67/video.mp4)|
|首版 GPT 单进程|S3_T2|1.0|2 / 2|112|26,337 / 765|121.94|[04d7 · 68.16 s](../outputs/robodojo_migration/stage2_gpt_04/S3_T2/episodes/20261227_081205_robodojo__taskgeneral_pickup__ep0_04d7/video.mp4)|
|首版 GPT 并行|S3_T2|1.0|3 / 3|63|39,933 / 1,169|180.32|[c742 · 98.44 s](../outputs/robodojo_migration/stage3_gpt/S3_T2/episodes/20261227_081755_robodojo__taskgeneral_pickup__ep0_c742/video.mp4)|
|首版 Qwen low 并行|S3_T2|0.0|9 / 6|61|27,271 / 19,449|503.50|[79fa · 408.8 s](../outputs/robodojo_migration/stage3_qwen_low/S3_T2/episodes/20261227_081755_robodojo__taskgeneral_pickup__ep0_79fa/video.mp4)|
|首版 Qwen off|S3_T2|0.0|6 / 6|150|18,210 / 556|81.00|[ecae · 31.64 s](../outputs/robodojo_migration/stage3_qwen_off/S3_T2/episodes/20261227_082359_robodojo__taskgeneral_pickup__ep0_ecae/video.mp4)|

共 10 集获原生评分，GPT 6/6，Qwen 0/4，另有 6 次前期基础设施异常。**同一初态反复联调，不能外推全任务成功率，也不能归因于某一条提示的修改。** 所有完整实测均为三路 RGB 和双臂本体读数，未向模型发送物体真值、真值深度或裁判结果。

## 三路实施与回归

- **5090 环境组**。Ubuntu 22.04.5、RTX 5090 32,607 MiB、驱动 580.196.07、Vulkan 1.4.312、CUDA 12.8、PyTorch 2.7.0+cu128、Python 3.11.18、Isaac Sim 5.1.0.0。安装前可用 378 GiB，验收时 277 GiB。走原生 Conda 安装，主机也有 uv 和 Docker。RoboDojo `d419d611`、XPolicyLab `4ebe9a7d`、IsaacLab `afca7b09`、CuRobo `895c6517`。校园网重新认证后，按官方资产提交 `72891601` 经镜像补齐并运行初始化脚本，[15,018 个文件核验无差异](../outputs/robodojo_migration/qa/env-5090/asset-audit.json)。[官方 doctor](../outputs/robodojo_migration/doctor-slot.log) 19 通过、1 项未指定 checkpoint 的提示、0 失败。官方 debug、三路 640×480 渲染与 [CuRobo GPU 规划](../outputs/robodojo_migration/qa/env-5090/x5-smoke.log) 均通过。
- **适配组**。将 `harness/robodojo/HarnessRUA_ST` 软链接到官方 `XPolicyLab/policy/HarnessRUA_ST`。双臂 ARX X5 复用官方 `eef._planner(task_env)` 与 joint 执行，每次规划最多走 20 步。T0 增量、T1 世界位姿、T2 坐标子技能、T3 坐标宏技能。各档只暴露所属动作与 stop。T0/T1 未收敛回传实测误差，T2/T3 从最新关节状态重规划。DepthPro 默认关闭。S0–S3 由外置模板分级渲染，S3 注入 `bimanual-coordination` 和既有六份 Skill 的通用经验。引擎按 adapter 路由，保留 LIBERO 模板和 `legacy_S3_T3`。[四档 debug](../outputs/robodojo_migration/local/final-debug/matrix_summary.md) 各 2 轮，分别执行 1、1、5、9 步。续跑未重复执行。
- **A800 探测组**。Ubuntu 24.04.4、4×A800-SXM4-80GB、驱动 610.57.04。官方兼容性检查通过。补齐 libGLU 和 libXt 后，在物理 GPU 2 两次探测均于首帧前 SIGSEGV 退出，返回 139，获得 0/3 帧。[最后日志](../outputs/robodojo_migration/a800_probe/probe_status.log) 在 `rtx.scenedb.plugin` 初始化附近，无法据此断定崩溃原因。清理后数据盘可用 173 GiB。GPU 0–1 的 BF16、TP2、vLLM 0.36.0 常驻服务未重启。5090 的隧道脚本 `~/.local/state/rua-robodojo/qwen-link.sh` 仅绑定本机回环端口 8000。

|验收范围|结果|复核说明|
|---|---|---|
|Mac [全量 pytest](../outputs/robodojo_migration/local/full-native-release.log) 和 [Ruff](../outputs/robodojo_migration/local/ruff-final.log)|505 通过，1 跳过，lint 通过|包含 7 项原生 LIBERO 回归，跳过 Linux 独有进程测试。中间一次并行读盘时两项旧测试超时，原预算复验通过。|
|A800 [全量 pytest](../outputs/robodojo_migration/qa/a800/pytest-a800.log)|498 通过，8 跳过|7 项原生 LIBERO 和 1 项 OS 沙箱未在此环境启用。使用项目虚拟环境的 ffprobe 和 tini。|
|5090 [针对性回归](../outputs/robodojo_migration/qa/pytest-5090.log)|66 通过|适配器、CLI 隔离与进程回收。Isaac 环境无 MuJoCo，两项依赖 stub 的测试换到现有 MuJoCo 虚拟环境后整组通过。|
|真实双模型并发|2 轮均完成|修订版 08:42:33 UTC 同秒启动，两个独立端口 45015、41613。策略执行区间重叠约 77 秒。每 2 秒采样，[并行峰值](../outputs/robodojo_migration/stage3_gpt_v2/gpu.csv) 20,215 MiB，最低空闲 11,887 MiB。首版 GPT 与 low 峰值 20,169 MiB。|

A800 的 `test_cancel` 单测独跑能过，整组运行曾留下僵尸进程。[进程轨迹](../outputs/robodojo_migration/qa/a800/children.log) 确认被接管的是 Python `resource_tracker`。Linux CLI 现在在子进程组清理后恢复原 subreaper 标志，并处理重叠调用。该容器直接以 `runsvdir` 为 PID 1 时仍出现过回收超时，用 `tini -s` 作测试父进程后，跟踪和无跟踪两次全量回归均通过，未放宽断言。在 A800 的 `/root/data1/jhr/HarnessRUA-v05/harness` 下可用以下命令复核。

```bash
(export PATH="/root/data1/jhr/venvs/harness-rua/bin:$PATH" TMPDIR=/root/data1/jhr/tmp CUDA_VISIBLE_DEVICES=2,3 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH="$PWD/src" PYTHONDONTWRITEBYTECODE=1 && tini -s -- python -m pytest -q -rs)
```

## 失败、修复与实测差异

1. **启动与线路**。`stage2_gpt_01` 两次启动在相机初始化前因 `--device` 被解析为整数设备编号而退出。切换为官方 `--device_id 0`。`_02` 两次旧版 CLI 返回 HTTP 400 `model_not_in_accessible_catalog`，改用项目已有的 Codex 0.177.3，修正 Linux bwrap 临时主目录的挂载顺序，保留策略异常原文。`_03` 两次在原 7897 线路遭遇 CLI 截止时间，T1 已执行 47 步，T2 未执行。换为 5090 本机订阅的独立 Clash 路由，保持 ChatGPT 登录和 `gpt-6.3-astra` medium。后续 6 集 GPT 均获得原生评分。
2. **GPT S3_T1**。首版右臂第一次夹持开度从 49.46 降至 39.71 再到 0 mm，滑脱后改抓。第 28–30 轮维持约 77 mm 并成功。修订版前三次相同目标按 20、20、6 步接近，位置误差从 146.33 降至 39.49 再到 0.50 mm。最后一次闭夹至抬升为 40.13 → 39.97 mm，末端误差 0.62 mm、0.02°。本次从 30 轮减到 9 轮。
3. **GPT S3_T2**。首版第一次闭到 0 mm，抬升规划失败。第二次调整抓点后以约 24 mm 开度提起。修订版前三个接近位均不可达，实际走 0 步。第四个目标闭夹 16.44 mm，抬升至 16.23 mm 时原生任务已结束。离宏动作预定的 14 cm 抬升终点还差 35.27 mm，末段回执记录为 blocked。另一次并行实测中，模型在已夹持时选了 `push_along`，仅它的接近段就触发原生成功。该集不能作为完整推物或放置成功的证据。`place_at` 在本任务没有被在线调用。
4. **几何修订**。首版 Qwen 两种档位的有效抓取请求都把 TCP 中心置于桌面 z=0.765 m。off 最后数次实际停在约 0.781 m、夹爪仍张开。按官方 Direct EEF 几何说明补充垂直夹持中心最低高度 0.765 + 0.015/2 = 0.7725 m、零偏航夹合轴为世界 X、90° 为 Y、重复抓取会从接近段重新开始。S3 Skill 补充薄物夹持和受阻后调整。没有自动夹紧坐标、注入资产位姿或修改评分。
5. **Qwen 的接口和动作结果分开看**。首版 low 在 2,048 Token 上限下有 3 次 `finish_reason=length` 且无可见内容，均未执行，客户端各重发一次。修订版仅 low 将上限改为 8,192，8/8 请求返回合法 JSON，最长 7,707 Token。它仍选择桌面高度，第二轮完成 85 步但闭合开度为 0，随后多次不可达。off 保留 2,048 上限，6/6 合法，推理 Token 为 0。它采用了 0.7725 m，却一直保留 y=0.05 m，改变 X 和偏航仍无法规划接近段。6 次均为 0 步，视频静止与回执相符。两集都触发连续错误终止，不属于基础设施崩溃。low 同时改变了提示和输出上限，不能据此做单因素推断。

## 数据保留与可复现性

- 复用 LIBERO 的 Episode Bundle 和连续录制器。每集目录含 `events.jsonl`、`decisions.md`、`receipts.sqlite3`、`llm_frames/`、stdout/stderr、`summary.json`、`manifest.json`、`video.mp4`、`frames.jsonl`。获原生评分的集另存 `_result.json` 和三个原机位 MP4。兼容 `trajectories/`、`sft_frames/` 及 `media/<job_id>/continuous.mp4`。同屏视频依次为头部、左腕、右腕，H.264 yuv420p、1920×520、25 fps。推理等待单独标为 `thinking_hold`，不计为控制步，启动和收尾时间不等同于片长。
- 10 个获评分的 Episode 共 893 控制步，每路均为 903 帧，含每集初始帧。已逐帧解码并核对三路同屏画面、控制时间、855 条事件、237 张模型输入 PNG 及引用。原生与同屏画面无空白。另有 4 集异常保留终止前的录像，最早两次无初始帧。合计 14 条同屏和 30 条原片。Mac 与 5090 的 [936 份文件](../outputs/robodojo_migration/qa/episodes.sha256) 经 SHA-256 一致性校验。
- 基线提交 `e2453da810b8` 加本地既有 Phase 2 工作。代码清单 SHA-256 前缀依次为 [首版](../outputs/robodojo_migration/local/s1/snap1.sha256) `bb0d1924001e`、[几何修订版](../outputs/robodojo_migration/local/snap2.sha256) `e62d1da5560d`、[回收修复版](../outputs/robodojo_migration/local/snap3.sha256) `94636350b3f8`。最后的 Linux 回收修复在仿真采样后完成，未改变提示、动作或评分，另用 [真实 CLI 多模态检查](../outputs/robodojo_migration/qa/cli-final-check.json) 复验。同步到 A800 的代码不含运行产物和密钥。
- 5090 已实测的环境仍有 [依赖声明冲突](../outputs/robodojo_migration/qa/env-5090/provenance.txt)。XPolicyLab 局部使用 websockets 15.0.1，Isaac Sim 声明 12.0。安装的 Starlette 为 0.45.3，IsaacLab 声明 0.49.1。保留已实测组合。

## 后续全量矩阵

在 5090 的两个 Bash 终端分别执行。每条命令已在派发前校验 54 个任务（42 个基础任务和 12 个随机变体）×16 格 = 864 个唯一作业，每格每任务仅 layout 0，保留全部视频并允许续跑。两条命令使用独立目录，**本轮未提交这些作业**。隧道断开时 Qwen 命令会按 SSH 配置重新认证。

**GPT 6.3 Astra，medium**

```bash
(cd "$HOME/HarnessRUA-v05" && ST="$HOME/.local/state/rua-robodojo" && (ss -Hlt 'sport = :28224' | grep -q . || /usr/bin/python3 "$ST/routes.py" select 28224 28220) && source "$ST/rua-session.sh" && export EVAL_ENV_TYPE=sim CODEX_HOME="$HOME/HarnessRUA/.auth/codex" && unset OPENAI_API_KEY OPENAI_BASE_URL && "$ROBODOJO_PYTHON" -u harness/scripts/run_st_matrix.py --env robodojo --benchmark robodojo --robodojo-tasks all --s-levels 0,1,2,3 --t-levels 0,1,2,3 --seed 0 --episodes-per-task 1 --num-workers 1 --timeout-s 1200 --llm-timeout-s 180 --resume --llm-backend codex-cli --model gpt-6.3-astra --reasoning-effort medium --output-dir outputs/robodojo_matrix/gpt63_medium)
```

**Qwen3.8-27B，off**

```bash
(cd "$HOME/HarnessRUA-v05" && ST="$HOME/.local/state/rua-robodojo" && bash "$ST/qwen-link.sh" && source "$ST/rua-session.sh" && export EVAL_ENV_TYPE=sim && unset OPENAI_API_KEY OPENAI_BASE_URL CODEX_HOME HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy && "$ROBODOJO_PYTHON" -u harness/scripts/run_st_matrix.py --env robodojo --benchmark robodojo --robodojo-tasks all --s-levels 0,1,2,3 --t-levels 0,1,2,3 --seed 0 --episodes-per-task 1 --num-workers 1 --timeout-s 1200 --llm-timeout-s 180 --resume --llm-backend api --base-url http://127.0.0.1:8000/v1 --model Qwen/Qwen3.8-27B --reasoning-effort off --output-dir outputs/robodojo_matrix/qwen38_off)
```

Qwen 默认选择本次响应较快的 off。若研究 low，另设输出目录，并使用 `--reasoning-effort low --max-completion-tokens 8192`。本轮没有证明任何 Qwen 档位在该任务上具备稳定操作能力。
