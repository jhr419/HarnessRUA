# CLI 参考

单任务以 --env 选择环境，--benchmark 选择套件，--task-ids 为去重的逗号分隔编号。--episodes-per-task 从初态 0 连续展开，seed 逐集递增。设置 --num-workers 控制并发，--num-gpus 控制设备分配。--timeout-s 是单集预算，--llm-timeout-s 为模型调用预算，单位秒。--max-turns 和 --horizon 分别限制决策轮数和执行步。--live-debug-ipc 仅支持单任务单进程。

## JSON 清单

参见 [跨套件样例](../examples/parallel_cross_suite.json)。jobs 必填，每项至少包含 env、benchmark、task_id，可传唯一 job_id、episode_idx、seed。行内字段覆盖全局默认值。模型参数 llm_backend、model、reasoning_effort、base_url、llm_cli_cmd、llm_cli_bin、llm_cli_extra_args、max_completion_tokens 与界面无关。策略字段为 perception_mode、skills_enabled、foresight、dynamic_review、video_policy、save_video。预算字段为 timeout_s、llm_timeout_s、max_turns、horizon。output_dir、num_workers、num_gpus、resume 和 retry_crashes 属于批次。使用 --jobs-file 时把策略和并发写进清单。不要在清单里写密钥。

使用 --progress-file 追加批次事件或 --progress-jsonl 输出到标准输出。续跑要保持原输出路径、初态与任务标识不变，--resume 跳过已记结果，配合 --retry-crashes 仅重试基础设施崩溃。Linux 可按设备配置 EGL 后从单进程逐步增大并发，同时监测显存、文件描述符、磁盘、模型限流和 API 费用。

## 完整参数表

```text
usage: harness-rua [-h]
                   [--list-tasks-json | --probe-backends-json | --live-debug-ipc | --check-llm | --jobs-file JOBS_FILE]
                   [--progress-file PROGRESS_FILE] [--progress-jsonl]
                   [--skills | --no-skills] [--ipc-port IPC_PORT]
                   [--env {mujoco_stub,libero,all}]
                   [--benchmark {libero_spatial,libero_object,libero_goal,libero_10,libero_90,libero_plus,libero_pro}]
                   [--task-ids TASK_IDS]
                   [--episodes-per-task EPISODES_PER_TASK]
                   [--num-workers NUM_WORKERS] [--num-gpus NUM_GPUS]
                   [--perception-mode {gt,obs}] [--model MODEL]
                   [--foresight | --no-foresight]
                   [--dynamic-review | --no-dynamic-review]
                   [--reasoning-effort {low,medium,high,xhigh}]
                   [--llm-backend {auto,api,scripted,codex-cli,claude-cli,gemini-cli,custom-cli}]
                   [--llm-cli-bin LLM_CLI_BIN] [--llm-cli-cmd LLM_CLI_CMD]
                   [--llm-cli-extra-args LLM_CLI_EXTRA_ARGS]
                   [--base-url BASE_URL] [--output-dir OUTPUT_DIR] [--resume]
                   [--retry-crashes]
                   [--max-completion-tokens MAX_COMPLETION_TOKENS]
                   [--save-video] [--timeout-s TIMEOUT_S]
                   [--llm-timeout-s LLM_TIMEOUT_S] [--max-turns MAX_TURNS]
                   [--horizon HORIZON] [--seed SEED]
                   [--suite-module SUITE_MODULE]
                   [--video-policy {all,failures_or_recovery,none}]

RUA Harness parallel rollout

options:
  -h, --help            show this help message and exit
  --list-tasks-json
  --probe-backends-json
  --live-debug-ipc
  --check-llm
  --jobs-file JOBS_FILE
  --progress-file PROGRESS_FILE
  --progress-jsonl
  --skills, --no-skills
  --ipc-port IPC_PORT
  --env {mujoco_stub,libero,all}
  --benchmark {libero_spatial,libero_object,libero_goal,libero_10,libero_90,libero_plus,libero_pro}
  --task-ids TASK_IDS, --task-id TASK_IDS
                        Comma separated task IDs
  --episodes-per-task EPISODES_PER_TASK
  --num-workers NUM_WORKERS
  --num-gpus NUM_GPUS
  --perception-mode {gt,obs}
  --model MODEL
  --foresight, --no-foresight
  --dynamic-review, --no-dynamic-review
  --reasoning-effort {low,medium,high,xhigh}
  --llm-backend {auto,api,scripted,codex-cli,claude-cli,gemini-cli,custom-cli}
  --llm-cli-bin LLM_CLI_BIN
  --llm-cli-cmd LLM_CLI_CMD
  --llm-cli-extra-args LLM_CLI_EXTRA_ARGS
  --base-url BASE_URL
  --output-dir OUTPUT_DIR
  --resume
  --retry-crashes       With --resume, re-run infrastructure crashes only
  --max-completion-tokens MAX_COMPLETION_TOKENS
  --save-video          Record all LIBERO cameras every control step to H.264
                        MP4 (including stub)
  --timeout-s TIMEOUT_S
  --llm-timeout-s LLM_TIMEOUT_S
  --max-turns MAX_TURNS
  --horizon HORIZON
  --seed SEED
  --suite-module SUITE_MODULE
                        Import extension module registering a LIBERO suite
  --video-policy {all,failures_or_recovery,none}
                        Retention policy (default: all)
```

### 模型经验
`--reasoning-skills` 和 `--no-reasoning-skills` 控制三级经验，默认关闭。显式参数优先于清单行、批次字段 `reasoning_skills_enabled` 及环境变量 `HARNESS_RUA_REASONING_SKILLS=1`。原有 `--skills` 仍控制任务族提示与动作路由。完整关闭时同时使用两个否定开关。旧清单没有新增字段时仍采用默认值。

## B2 自主取证开关

`--autonomous-tools` 开启只读查询与联合选案，`--no-autonomous-tools` 显式关闭。默认关闭，环境变量为 `HARNESS_RUA_AUTONOMOUS_TOOLS=1`。与 `--reasoning-skills`、旧的 `--skills`、foresight 和 dynamic_review 分开配置。jobs 文件及系统调度均接受布尔值 `autonomous_tools_enabled` 和 `reasoning_skills_enabled`。逐 job 覆盖批次默认值，显式 CLI 开关覆盖文件内各行。混合批次按 results 中的每行核对，单一取值也写入顶层摘要。切换实验条件应使用新的输出目录。旧包缺失的两个实验开关在恢复检查中按关闭处理。

在仓库根执行以下离线示例。仅在全新目录使用。

```bash
PYTHONPATH="$PWD/harness/src" harness/.venv/bin/python -m harness_rua.cli \
  --env mujoco_stub --llm-backend scripted --reasoning-skills --autonomous-tools \
  --save-video --output-dir "outputs/v05/B2/example-$(date +%s)"
```

详见 [B2 决策与动作协议](b2_protocol.md)。
