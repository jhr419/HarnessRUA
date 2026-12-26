# Phase 2 统一 S×T 矩阵验收

基线为 research/v0.5 的 `1cc224d`。显式指定 S 时，16 格均在 DECIDE 中逐轮观测并接受一个动作。省略 S 时，T0–T2 延用 S3，T3 保留原九状态机，作为单列 Hard-FSM Reference。T3 在矩阵内只接受 pick_place 和 stop。T0 至 T3 默认轮数依次为 150、60、20、10，参考组 CLI 缺省 80 轮，显式 max-turns 优先。矩阵 horizon 为 3000。

## 回归与故障验证

- 仓库根目录运行 `ruff check .` 与 `git diff --cached --check` 通过。离线 `python -m pytest -q harness/tests -rs` 通过 458 项，跳过的 7 项在安装 LIBERO 的 Python 3.10 环境开启 HARNESS_RUA_RUN_LIBERO_TESTS 后全部通过，合计 465 项。原生测试有 7 条第三方警告，涉及 robosuite 日志和 torch.load。
- 16 个 Prompt 唯一，固定 S 时只切换动作契约，固定 T 时认知指导逐层累加。模型可选提供公开决策摘要 thought，DecisionEvent 保留前 400 字符。历史只保留 10 条动作记录。连续 6 次可恢复错误结束，一次成功清零。原测试中 T2 的 7 次连续错误拆为两组，保留所有拒收断言，另测第 6 次熔断。
- Worker 测试用真实 spawn 进程和离线 PID 函数，5 个作业在上限 2 时分配给 3 个 PID，重建 2 次，设 0 后重建 0 次。验证了调度，没有做长时真实 LIBERO 文件描述符压测。
- 通过离线进程验证 exit 0 伴随 ERROR、失败事件或非零退出时丢弃动作，超时保留已读事件及脱敏 stderr。时间戳 404502Z 不误识别为 HTTP 502。仅干净退出且模型 JSON 不合法才返回格式错误。矩阵不在 CLI 内部重试。旧路径保留 Claude 不支持 stream-json 图像输入时的格式协商，失败调用的内容丢弃。
- 17 个子目录 dry-run、17 个 MuJoCo scripted 作业及恢复检查均完成。resume 加 retry-crashes 后复用 17 项，重跑 0 项。逐项核对 EpisodeEndEvent 的 S、T、模式以及图像引用。scripted 冒烟使用合成场景，T0/T1 只下移后停止，T2/T3 执行方块搬运。该表只检验批处理与统计，不能用于判断认知指导效果。

本机证据位于 `outputs/phase2/` 下的 `offline.log`、`native.log`、`physical.log`、`dry/` 和 `stub/`。输出目录由 Git 忽略。未启动真实模型、付费 API 或在线 Codex CLI 评测。

## LIBERO 单初态物理对照

libero_spatial，task 0，ep 0，seed 0，GT，128×128 双相机。每行独立 reset，控制步包含初始稳定的 10 步。脚本在引擎结束时直接读取原生 objective_success。参考组调用一次脚本生成计划，按九个状态执行。矩阵决策次数包含 stop，stop 的物理增量为零。

| 引擎 | 档位 | 脚本 | 引擎轮数 | 脚本决策 | 控制步 | objective_success |
|---|---|---|---:|---:|---:|---|
| legacy_fsm | S3T3 | 完整搬运 | 9 | 1 | 276 | true |
| decide | S3T3 | 完整搬运 | 2 | 2 | 264 | true |
| decide | S3T2 | 完整搬运 | 3 | 3 | 264 | true |
| decide | S3T1 | 完整搬运 | 12 | 12 | 280 | true |
| decide | S3T0 | 完整搬运 | 56 | 56 | 463 | true |
| decide | S3T3 | 相同源与目标 | 2 | 2 | 10 | false |
| decide | S3T3 | 空抓 | 2 | 2 | 146 | false |
| decide | S3T2 | 仅抓取 | 2 | 2 | 157 | false |
| decide | S3T1 | 下移 | 2 | 2 | 17 | false |
| decide | S3T0 | 下移 | 2 | 2 | 17 | false |

**五组完整搬运都成功**。同引擎 S3T3 一次 pick_place 后 stop，S3T2 两次授权后 stop，均为 264 步。两者的步数一致不能证明全轨迹相同。S3T0 为 56 轮，处于新的 150 轮上限内。物理验证使用固定脚本，未测 S0 至 S3 的模型认知差异。

其余五项未完成放盘，原生 false 符合预期。T3 非法 ID 组合返回 EXC_INVALID_ARGS，除 reset 外零步。仅在空抓负例中，测试脚本将规划高度上调 0.10 m，夹爪实际闭合后宽约 1.00 mm，低于 3 mm 门槛。原验证器返回 EXC_EMPTY_GRASP，仅有抓取运动段，清空缓存、持物及偏移，下一轮可 stop。T2 仅抓取后仍持有 akita_black_bowl_1。T0/T1 等价单步均实际下降 18.234 mm。

## Pilot 命令模板

在仓库根目录、已安装相应模型客户端和 LIBERO 的环境中执行。下列两条为首轮单初态模板，各 16 格加一个独立参考组。每次一格，按顺序运行。并发数限制的是格内 episode 数，单任务单初态不会同时占用多个 Worker。真实后端开启全部录像，使用不同输出目录。T0 的 150 轮只是决策上限，600 秒墙钟可能先耗尽。运行前按预算决定是否调整 timeout-s。

本机复用已有环境。其他机器按实际安装路径设置 L，确保 PYTHONPATH 中的项目源码优先。

```sh
cd /Users/henry/Documents/论文/idea/HarnessRUA-v05
L="$PWD/../RUA-harness-ICML"
export PYTHONPATH="$PWD/harness/src:$L/vendor/LIBERO"
export LIBERO_CONFIG_PATH="$L/.libero"
PY="$L/.venv-libero/bin/python"
```

物理验证可单独复现。

```sh
"$PY" harness/scripts/verify_s3_t_branches_scripted.py
```

### Codex CLI

需已登录且可访问指定模型。

```sh
"$PY" harness/scripts/run_st_matrix.py \
  --s-levels 0,1,2,3 --t-levels 0,1,2,3 --include-legacy-fsm \
  --benchmark libero_spatial --task-ids 0 --episodes-per-task 1 --seed 0 \
  --llm-backend codex-cli --model gpt-6.3-astra --reasoning-effort medium \
  --num-workers 1 --max-episodes-per-worker 5 --timeout-s 600 --llm-timeout-s 120 \
  --output-dir outputs/pilot_codex
```

### OpenAI-compatible API

示例假设本地服务已按下列名称部署支持双图与 JSON 返回的多模态模型。根据服务修改模型名和地址。如需鉴权，通过环境变量 OPENAI_API_KEY 提供。未实测此服务或模型的兼容性。

```sh
"$PY" harness/scripts/run_st_matrix.py \
  --s-levels 0,1,2,3 --t-levels 0,1,2,3 --include-legacy-fsm \
  --benchmark libero_spatial --task-ids 0 --episodes-per-task 1 --seed 0 \
  --llm-backend api --model Qwen/Qwen2.5-VL-7B-Instruct --base-url http://127.0.0.1:8000/v1 \
  --num-workers 1 --max-episodes-per-worker 5 --timeout-s 600 --llm-timeout-s 120 \
  --output-dir outputs/pilot_api
```

加 `--dry-run` 可离线生成目录与空表，不检查服务连通性。续跑时保持模型、任务、初态和预算一致，加 `--resume` 复用已完成条目，另加 `--retry-crashes` 才重跑基础设施异常。切换模型或参数时使用新目录。汇总以每格全部 episode 为分母，包含基础设施异常。平均 Token 为 prompt 与 completion 之和。决策轮数耗尽、墙钟和仿真 horizon 与连续无效动作早停应结合 reason 区分。

## 改动规模

下表由相对 `1cc224d` 的 `git diff --numstat` 生成，不计本文。生产源码与模板净增 344 行。未变更原状态 YAML、Skill 资产、仿真依赖或导航代码。

| 文件 | 增 | 删 | 净增 |
|---|---:|---:|---:|
| `harness/scripts/run_st_matrix.py` | 162 | 0 | +162 |
| `harness/scripts/verify_s3_t_branches_scripted.py` | 29 | 5 | +24 |
| `harness/src/harness_rua/cli.py` | 15 | 2 | +13 |
| `harness/src/harness_rua/core/engine.py` | 76 | 13 | +63 |
| `harness/src/harness_rua/llm/cli_backends.py` | 70 | 23 | +47 |
| `harness/src/harness_rua/llm/cli_diagnostics.py` | 108 | 0 | +108 |
| `harness/src/harness_rua/llm/client.py` | 24 | 6 | +18 |
| `harness/src/harness_rua/llm/prompt_loader.py` | 7 | 3 | +4 |
| `harness/src/harness_rua/prompts/decide_matrix.md` | 16 | 0 | +16 |
| `harness/src/harness_rua/prompts/decide_s3.md` | 0 | 8 | -8 |
| `harness/src/harness_rua/runner/decision_audit.py` | 8 | 4 | +4 |
| `harness/src/harness_rua/runner/episode_runner.py` | 53 | 17 | +36 |
| `harness/src/harness_rua/runner/parallel_runner.py` | 48 | 5 | +43 |
| `harness/tests/test_s3_t_branches.py` | 98 | 2 | +96 |
| `harness/tests/test_st_batch.py` | 175 | 0 | +175 |
| 合计 | 889 | 88 | +801 |
