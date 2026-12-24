# HarnessRUA

> **exp/04-infra** · 版本校验、Worker 回收与 CLI 异常隔离。见[研究版本、改动及逐集实验数据](docs/research/README.md)。后续研究使用 [research/v0.5](https://github.com/jhr419/HarnessRUA/tree/research/v0.5)。
> 本实验采用自主决策循环。以下历史安装文档中的九状态流程与旧参数仅供参考，参数以此快照 CLI 为准。

> `main` 分支为纯 CLI 轻量内核，零前端或 Web 服务依赖。如需可视化运行台、多任务实时画面监控、帧级回放透视和一键失败诊断包导出，请执行 `git checkout workbench`。

HarnessRUA 面向 Robot-Use Agents。模型负责评估场景、编排步骤和解释失败，有限状态机限制每个阶段能调用的工具。前瞻评估允许安排临时暂存（Temporary Staging），动态复核可在步骤之间调整剩余计划。支持 GT 真值和 OBS 视觉深度感知、分级恢复与预算熔断。连续录像从第 0 秒的规划等待开始，Episode Bundle 将模型公开判断与执行结果按帧关联。

| 路径 | 内容 |
|---|---|
| `harness/src/harness_rua` | adapters 设备接口、core 状态机、tools 原语、llm 模型接入、prompts 模板、runner 调度与记录 |
| `harness/configs` | 指向包内唯一配置目录，含 embodiments、tasks 与 skills.yaml |
| `harness/tests` | 核心和可选 LIBERO 集成测试 |
| `scripts` 和 `examples` | 安装、自检、消融、归档审计、任务清单与设备模板 |
| `sft` 和 `serving` | 后训练和推理服务规划，尚未实现训练或托管 |
| `docs` | [设计](docs/architecture.md) · [命令行](docs/cli_guide.md) · [归档](docs/episode_bundle_spec.md) · [路线图](docs/roadmap.md) |

## 1. 安装内核

在 macOS 或 Linux 的仓库根目录运行。需要 Python 3.10+，录像和审计需 PATH 中有 ffmpeg、ffprobe 及 H.264 编码器。macOS 可用 `brew install ffmpeg`，Debian/Ubuntu 可用 `sudo apt install ffmpeg`。三种环境任选一种。

```sh
uv venv --seed --python 3.12 harness/.venv
source harness/.venv/bin/activate
pip install -e "./harness[dev]"
```

```sh
python3 -m venv harness/.venv
source harness/.venv/bin/activate
pip install -e "./harness[dev]"
```

```sh
conda create -n harness-rua python=3.12 pip -y
conda activate harness-rua
pip install -e "./harness[dev]"
```

若 Python 忽略隐藏目录中的 .pth 文件导致导入失败，执行 `pip install --force-reinstall --no-deps ./harness`。非编辑安装在修改源码后需重新安装。

### 离线自检

```sh
harness-rua --env mujoco_stub --llm-backend scripted --output-dir outputs/demo --save-video
harness-rua --list-tasks-json
pytest harness/tests
```

## 2. 可选安装 LIBERO

使用独立 Python 3.10 环境，避免污染普通 MuJoCo 环境。已装 uv 时运行 `./scripts/install_libero.sh`。也可手动按下列顺序安装固定提交及 robosuite 1.4.0。

```sh
mkdir -p harness/vendor
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git harness/vendor/LIBERO
git -C harness/vendor/LIBERO checkout 8f1084e3132a39270c3a13ebe37270a43ece2a01
python3.10 -m venv harness/.venv-libero
source harness/.venv-libero/bin/activate
pip install -r harness/requirements/libero-py310.txt -e "./harness[dev]"
pip install --no-deps -e harness/vendor/LIBERO
./scripts/install_libero.sh --config-only
```

两种方式都在仓库内配置资产和初态目录。Linux 无头 GPU 渲染可先 `export MUJOCO_GL=egl`，无 GPU 时安装 Mesa OSMesa 后改用 `export MUJOCO_GL=osmesa`。macOS 保持默认。

```sh
source harness/.venv-libero/bin/activate
export LIBERO_CONFIG_PATH="$PWD/harness/.libero"
export PYTHONPATH="$PWD/harness/src:$PWD/harness/vendor/LIBERO"
python scripts/verify_libero_env.py
harness-rua --list-tasks-json
HARNESS_RUA_RUN_LIBERO_TESTS=1 pytest harness/tests
```

自检会在 outputs/libero_sanity 保存离屏 RGB、米制深度和预览，并检查末端移动。

## 3. 配置多模态模型

API 模式使用 OpenAI 兼容地址，可连接本地 vLLM。将地址与模型改为实际部署值。密钥只从终端或密钥管理器注入，不写入任务文件。

```sh
export OPENAI_BASE_URL=http://127.0.0.1:8000/v1
export MODEL_NAME=local-vision
read -rs OPENAI_API_KEY
export OPENAI_API_KEY
harness-rua --check-llm --llm-backend api --model "$MODEL_NAME"
```

本地 Agent CLI 先安装供应商客户端并完成授权，例如 `codex login` 或启动 `gemini` 登录。探针输出可执行文件、版本、授权状态和沙箱可用性。检查 macOS sandbox-exec 或 Linux bwrap。custom-cli 用 HARNESS_RUA_LLM_CLI_CMD 配置受信任的命令。可用 --model 指定账户可用模型，支持的后端可选 low、medium、high、xhigh 推理档位。自检发送一次 64×64 图像定位请求，可能计费。

```sh
harness-rua --probe-backends-json
harness-rua --check-llm --llm-backend codex-cli --reasoning-effort medium
```

新配置 HARNESS_RUA_* 优先，兼容读取同名旧 RUA_* 环境变量。

## 4. 运行与对照

以下 LIBERO 示例使用已授权的 Codex CLI。换成 API 时显式指定 `--llm-backend api --model "$MODEL_NAME"`。OBS 运行需模型支持图像输入。按清单运行时每行代表一个初态，先核对模型和预算。

```sh
harness-rua --env libero --benchmark libero_spatial --task-id 0 --llm-backend codex-cli --perception-mode gt --foresight --dynamic-review --save-video --video-policy all --output-dir outputs/gt
harness-rua --env libero --benchmark libero_spatial --task-id 0 --llm-backend codex-cli --perception-mode obs --no-foresight --no-dynamic-review --video-policy failures_or_recovery --output-dir outputs/obs
harness-rua --jobs-file examples/single_task_libero.json
harness-rua --jobs-file examples/parallel_cross_suite.json --progress-file outputs/cross/progress.jsonl
harness-rua --jobs-file examples/parallel_cross_suite.json --progress-file outputs/cross/progress.jsonl --resume
python scripts/run_ablation.py
```

消融脚本默认仅打印前瞻与复核的 2×2 清单，显式 --execute 才运行。录像策略 all 保留全部，failures_or_recovery 保留失败或恢复，none 不保留 MP4。

## 5. 查看结果

每集在输出目录的 episodes 下独立归档。manifest.json 描述身份和产物，events.jsonl 记录事件，video.mp4 保存同屏录像，frames.jsonl 对齐时钟和标记，physics.jsonl 记录接触，decisions.md 汇总决策，checkpoints/ 保存关键帧。仅对完整带视频的单个目录运行 `python scripts/audit_bundle.py outputs/demo/episodes/<UID>`。

## TODO 与 Roadmap

已完成状态门控、双模感知、规划复核、通用 Skill、并行调度和轨迹审计。以下为后续工作。

- [x] v0.4 任务族 Skill 库。实现基于扫掠走廊的 `planar_push`、基于高径比与槽长宽比的 `oriented_rack_place`、基于 OBB 与窄开口的 `narrow_slot_grasp` 和 `compartment_insert`、基于顶盖与立轴力臂的 `side_cavity_insert` 和 `hinged_door_arc`。支持多初态验证与一键消融。
- [ ] 继续验证全臂碰撞、夹持姿态和原点偏移对环境成功率的影响。保留失败包与反例，评估 Skill 半自动和自动进化。
- [ ] sft/ 多随机初态教师采集。联合 DecisionEvent 与 physics.jsonl 剔除意外接触，混入通用 VQA 数据微调 Qwen3.5-4B / 9B，按任务族留出评测。
- [ ] serving/ 提供 vLLM 与 SGLang 一键部署，回接相同任务清单对比成功率与延迟。
- [ ] 鲁棒性与跨具身迁移。接入 LIBERO-Plus、LIBERO-Pro 扰动评测和 Isaac Sim 适配器，标定 Piper 双臂相机外参，扩展 VLN 视觉语言导航与移动操作（Mobile Manipulation）离散状态集。

## 协议

采用 [MITNC-1.0](LICENSE)（MIT + NO CLAUDE License），包含排除条款和再分发条件。
