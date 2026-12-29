# 4B 实验配置快照

[机器可读配置](experiment_config.json) · [开跑前冻结清单](FROZEN_MANIFEST.json) · [实验结果](../gpt6.3-16矩阵-160实验/README.md) · [校验清单](ARCHIVE.sha256)

## 实验身份

| 项目 | 冻结值 |
| --- | --- |
| 模型 | `gpt-6.3-astra`，`codex-cli`，`medium`，单调用时限 180 秒 |
| 仿真 | RoboDojo，ARX X5 双臂，单张 RTX 5090，`EVAL_ENV_TYPE=sim` |
| 矩阵 | S0–S3 × T0–T3，每格 10 项任务，160 个正式样本 |
| 初值 | seed 0，layout 0，每任务每格 1 集，`obs`，关闭调试 |
| 并行与录像 | 两个独立 tmux 会话，每个 1 个 worker，`--resume`，`video_policy=all` |
| 时间 | 冻结于 2026-12-28T08:27:59+00:00，2a 与 2b 分阶段执行 |
| 开跑前 Mac HEAD | `e2453da810b89a86e91edc345ed7fb5600bcb275` |
| 冻结工作树提交 | `55497cde9f982e6a6f8cd1cae9b6d85f7916b79a` |
| 里程碑 | `exp/gpt63-st16-160ep-locate3d-4dof` · 附注标签 `v0.5-gpt63-st16-160ep-frozen` |
| FROZEN_MANIFEST.json SHA-256 | `bbbada66f6e3ae034ffe4ae17570670d6b02de6208b28daaa57e306a2707dd04` |
| Prompt 文件 SHA-256 | `3fdc53aaec49e9fdd9dc950247258451052d0f2d85b9c64cc6dfd7e5eb813a57` |

开跑时 5090 目录是无 Git 元数据的文件镜像，`remote_mirror_no_git=true`。原清单记录当时 Mac HEAD。实验使用的未提交内容已在冻结工作树提交中保存。两端逐一核验的 156 个核心与测试文件和 6 个配套文件都在 [harness/](harness/) 中，完整路径与 SHA-256 见原清单。4A 在 Mac 上通过 668 项、跳过 1 项 Linux 专用测试，在 5090 上通过全部 669 项。

[mac.sha256](qa/mac.sha256) · [5090.sha256](qa/5090.sha256) · [support.sha256](qa/support.sha256) · [native.sha256](qa/native.sha256) · [provenance.json](qa/provenance.json) · [prompt_compatibility.json](qa/prompt_compatibility.json)

## 任务与分片

- 分片 A 运行 `stack_bowls,push_T,pack_objects_into_box,insert_tubes,plug_in_charger`，其中 3 项泛化、2 项精密。
- 分片 B 运行 `hang_mugs,stack_blocks,deposit_coin,insert_key,build_tower`，其中 2 项泛化、3 项精密。
- Generalization 包含 `stack_bowls, push_T, pack_objects_into_box, hang_mugs, stack_blocks`。
- Precision 包含 `insert_tubes, plug_in_charger, deposit_coin, insert_key, build_tower`。

2a 先跑所有 S 下的 T1–T3，共 120 集，每片 60 集。两片结束后，只允许对存在 `infra_crash=true` 的分片执行一次 `--resume --retry-crashes`。2a 实际只补跑分片 A 的 S2_T1 插管。封存 4×3 快照后，2b 在相同分片目录下补齐 T0 的 40 集，每片 20 集。2b 无中断。正常低分、连续错误或预算耗尽都不可补跑。原生得分按百分制等权汇总，原生成功和满分分别核对。

## 输入、工具与预算

模型读取头部、左腕、右腕三路 640×480 RGB，以及实测本体状态、任务指令和有限历史。物体位置 GT、仿真器深度、分割和裁判反馈均关闭。T1–T3 共用 `--geometry-tool triangulate`。T0 由执行器关闭定位，提示词不暴露该工具。

| 工具档 | 可用动作 | 定位 | 轮次 | 墙钟秒 |
| --- | --- | --- | --- | --- |
| T0 | `step`、`open`、`close`、`stop` | off | 150 | 2400 |
| T1 | `pose`、`open`、`close`、`stop` | triangulate | 60 | 1500 |
| T2 | `grasp_at`、`place_at`、`push_along`、`home`、`stop` | triangulate | 30 | 1200 |
| T3 | `pick_place_at`、`push_along`、`home`、`stop` | triangulate | 20 | 1200 |

T0 相对位移步幅为 0.02 m，转动为 10°。T1 支持绝对 TCP 位置与 xyzw 四元数。T2 和 T3 的抓放宏使用 4-DoF 自上而下抓取，参数为 x、y、z（米）和偏航角（度）。T2 分开抓放，T3 合并抓放。T0 使用决策轮次，T1–T3 按合法运动尝试计轮，零步规划失败也占运动轮。全局 horizon 为 3,000，原生任务可更早结束。运行时不传覆盖分档上限的 `--timeout-s` 或 `--max-turns`。

`locate_3d` 每批 1–4 点，每点使用同一静止观测中的 2–3 路对应像素，按公开标定和实测 TCP 三角化。每段静止观测最多 2 次查询，拒绝也占额度。只有发生实际控制步才刷新额度。一次查询计 1 次模型调用，0 个运动轮、0 个控制步。视差至少 8°，射线间距至多 15 mm，最大重投影误差至多 6 px。几何通过不能保证选点与物体语义对应。

## 提示词、Skill 与执行定义

[Prompt](harness/src/harness_rua/prompts/decide_matrix_robodojo.md) · [加载器](harness/src/harness_rua/llm/prompt_loader.py) · [16 格提示词校验](qa/prompt_compatibility.json) · [全部配置](harness/src/harness_rua/configs/)

S0 提供基础指令，S1 增加理解、执行和复核，S2 再增加子目标与操作指导。S3 进一步加载双臂协同正文及 6 个子技能正文的首句。下列文件均按冻结版本完整保存，参考资料与说明文档一并归档。

- [bimanual-coordination](harness/src/harness_rua/skills/bimanual-coordination/SKILL.md)
- [plan-from-release](harness/src/harness_rua/skills/plan-from-release/SKILL.md)
- [articulated-interaction](harness/src/harness_rua/skills/articulated-interaction/SKILL.md)
- [constrained-placement](harness/src/harness_rua/skills/constrained-placement/SKILL.md)
- [obstacle-relocation](harness/src/harness_rua/skills/obstacle-relocation/SKILL.md)
- [open-and-store](harness/src/harness_rua/skills/open-and-store/SKILL.md)
- [push-access](harness/src/harness_rua/skills/push-access/SKILL.md)

[矩阵入口](harness/scripts/run_st_matrix.py) · [合并脚本](harness/scripts/merge_st_shards.py) · [执行引擎](harness/src/harness_rua/core/engine.py) · [RoboDojo 适配器](harness/src/harness_rua/adapters/robodojo_adapter.py) · [几何求解器](harness/src/harness_rua/core/geometry_solver.py) · [运行与合并辅助文件](ops/)

## 环境与依赖证据

| 来源 | 项目 | 版本 |
| --- | --- | --- |
| 4B 原清单 | RoboDojo | `d419d611ff7c5541be986c43e63420fa70e792c8` |
| 4B 原清单 | XPolicyLab | `4ebe9a7d3ab6574daffcbd368e47e812652b3c20` |
| 4B 原清单 | CuRobo | `895c6517243f8cb091c73c018c8167192d39599a` |
| 5090 迁移验收 | Python / Codex CLI | 3.11.18 / 0.177.3 |
| 5090 迁移验收 | Ubuntu / NVIDIA 驱动 / Vulkan | 22.04.5 / 580.196.07 / 1.4.312 |
| 5090 迁移验收 | CUDA / PyTorch | 12.8 / 2.7.0+cu128 |
| 5090 迁移验收 | Isaac Sim / Isaac Lab | 5.1.0.0 / 0.54.3，Isaac Lab 提交前缀 `afca7b09` |
| 离线测试日志 | Linux 测试解释器 | Python 3.10 系列 |
| Mac 归档时复查 | 本地回归解释器 | Python 3.10.21 |

4B 现场清单固定了 3 个上游 Git 版本和 22 个原生文件哈希，未保存完整的 5090 运行时包锁。[此前的环境证据摘录](qa/5090_environment_excerpt.txt)及当时的迁移报告用于补充版本信息。历史记录中 websockets 为 15.0.1、starlette 为 0.45.3，对应的包依赖声明为 12.0 和 0.49.1。两项历史不匹配均原样记录。归档时未连接远端仿真机器。

[项目依赖声明](harness/pyproject.toml)保留了 Python 和各包的约束。Mac 本地回归环境的实测包版本为 `numpy 1.26.4`、`scipy 1.13.1`、`mujoco 3.1.6`、`pydantic 2.14.4`、`Pillow 12.3.0`、`opencv-python-headless 4.11.0.86`、`httpx 0.29.0`、`openai 3.74.1`、`pyyaml 6.0.5`、`tqdm 4.70.2`、`pytest 9.2.0`、`ruff 0.17.8`。这些值仅描述本地测试环境。仿真器、资产、模型账户、远端原始录像和运行包由各自外部环境提供。

## 脱敏启动模板

以下模板用于在另一个已配置的环境复现。以冻结工作树提交或里程碑标签检出的项目根目录为 `PROJECT_ROOT`，准备独立的新输出目录 `NEW_RUN_ROOT`。模板中的尖括号均为占位符，实际路径、账号授权与环境设置由本机提供。已有的仿真环境需完成 RoboDojo 官方资产、策略目录映射、Python 包路径和 CLI 登录设置。历史 `ops/` 文件仅作原始核验，不要直接对原归档执行。

在两个独立会话中分别完成相同的初始化。每阶段两个分片并行运行，分别使用下列命令。第一阶段完成并留存快照后再运行第二阶段。

```bash
set -e
export PROJECT_ROOT='<PROJECT_ROOT>'
export NEW_RUN_ROOT='<FRESH_ABSOLUTE_RUN_DIRECTORY>'
source '<LOCAL_ROBODOJO_SESSION_SETUP>'
export ROBODOJO_PYTHON='<ROBODOJO_PYTHON_EXECUTABLE>'
export CODEX_HOME='<LOCAL_CODEX_PROFILE_DIRECTORY>'
export EVAL_ENV_TYPE=sim CUDA_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1
unset OPENAI_API_KEY OPENAI_BASE_URL ROBODOJO_ENABLE_METRIC_DEPTH ROBODOJO_RUN_ID RUA_ROBODOJO_JOB
cd "$PROJECT_ROOT"
```

#### 2a · 分片 A · 60 集 · `gpt63-l3d-a`

```bash
"$ROBODOJO_PYTHON" -u harness/scripts/run_st_matrix.py --env robodojo --benchmark robodojo --geometry-tool triangulate --seed 0 --episodes-per-task 1 --num-workers 1 --llm-timeout-s 180 --llm-backend codex-cli --model gpt-6.3-astra --reasoning-effort medium --resume --robodojo-tasks stack_bowls,push_T,pack_objects_into_box,insert_tubes,plug_in_charger --output-dir "$NEW_RUN_ROOT/shard_a" --s-levels 0,1,2,3 --t-levels 1,2,3
```

#### 2a · 分片 B · 60 集 · `gpt63-l3d-b`

```bash
"$ROBODOJO_PYTHON" -u harness/scripts/run_st_matrix.py --env robodojo --benchmark robodojo --geometry-tool triangulate --seed 0 --episodes-per-task 1 --num-workers 1 --llm-timeout-s 180 --llm-backend codex-cli --model gpt-6.3-astra --reasoning-effort medium --resume --robodojo-tasks hang_mugs,stack_blocks,deposit_coin,insert_key,build_tower --output-dir "$NEW_RUN_ROOT/shard_b" --s-levels 0,1,2,3 --t-levels 1,2,3
```

#### 2b · 分片 A · 20 集 · `gpt63-l3d-a`

```bash
"$ROBODOJO_PYTHON" -u harness/scripts/run_st_matrix.py --env robodojo --benchmark robodojo --geometry-tool triangulate --seed 0 --episodes-per-task 1 --num-workers 1 --llm-timeout-s 180 --llm-backend codex-cli --model gpt-6.3-astra --reasoning-effort medium --resume --robodojo-tasks stack_bowls,push_T,pack_objects_into_box,insert_tubes,plug_in_charger --output-dir "$NEW_RUN_ROOT/shard_a" --s-levels 0,1,2,3 --t-levels 0
```

#### 2b · 分片 B · 20 集 · `gpt63-l3d-b`

```bash
"$ROBODOJO_PYTHON" -u harness/scripts/run_st_matrix.py --env robodojo --benchmark robodojo --geometry-tool triangulate --seed 0 --episodes-per-task 1 --num-workers 1 --llm-timeout-s 180 --llm-backend codex-cli --model gpt-6.3-astra --reasoning-effort medium --resume --robodojo-tasks hang_mugs,stack_blocks,deposit_coin,insert_key,build_tower --output-dir "$NEW_RUN_ROOT/shard_b" --s-levels 0,1,2,3 --t-levels 0
```

补跑仅在对应阶段的基础设施中断清单确认后进行，给原分片命令另加一次 `--retry-crashes`。合并脚本需要新运行目录中与当次参数、文件对应的 `FROZEN_MANIFEST.json`。2a 与全量的合并入口如下，历史增强统计的实现见 [rollup.py](ops/rollup.py)。

```bash
"$ROBODOJO_PYTHON" harness/scripts/merge_st_shards.py "$NEW_RUN_ROOT" --phase phase2a
"$ROBODOJO_PYTHON" harness/scripts/merge_st_shards.py "$NEW_RUN_ROOT" --phase full
```

## 离线核验

在本配置目录执行以下只读校验。原生文件清单使用 RoboDojo 目录作为校验根，已在 4B 运行时核验。原始清单和逐文件哈希保留在 [FROZEN_MANIFEST.json](FROZEN_MANIFEST.json)。

```bash
shasum -a 256 -c ARCHIVE.sha256
(cd harness && shasum -a 256 -c ../qa/mac.sha256 && shasum -a 256 -c ../qa/support.sha256)
```
