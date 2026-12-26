# 固定 S3、拆分 T3–T0 的验收记录

基线为 `research/v0.5` 的 `79f2b72`。四档在同一个黑碗放盘初态均能通过 LIBERO 原生评分。**本次只验证物理可达性**。脚本指定对象和动作，未测在线模型的理解、规划、成功率或 Token 成本。未调用付费模型或真实 Codex CLI。

## 物理验证

使用 macOS 本地已安装的 LIBERO，`libero_spatial` task 0，初态 0，seed 0，GT，双视角 128×128，horizon 3000。每行独立 reset。目标为 `akita_black_bowl_1` → `plate_1`。脚本直接运行 HarnessEngine，结束后调用 adapter.evaluate_objective_success()。步数包含 reset 的 10 个稳定步，不包括 episode_runner 可能在 T3 成功后追加的录像停留。

|分支与脚本|原生 objective_success|引擎轮数|脚本决策次数|control steps|
|---|---|---:|---:|---:|
|T3 原版 pick_place|true|9|1|276|
|T2 pick → stop|false（预期）|2|2|157|
|T2 pick → place → stop|true|3|3|264|
|T1 完整搬运|true|12|12|280|
|T1 绝对位姿下移 → stop|false（预期）|2|2|17|
|T0 单步下移 → stop|false（预期）|2|2|17|
|T0 完整搬运|true|56|56|463|

- T3 按九状态运行，一次脚本规划。T0–T2 统计包含 stop，逐轮断言回执成功、累计物理步数与环境一致、stop 增量为零。stop 仅表示请求结束，未伪造 harness_done。三项局部测试没有完成放盘，原生评分为 false。
- T2 单抓后仍在 DECIDE，持物 ID 为 akita_black_bowl_1，夹爪宽 5.779 mm，无放置。完整搬运需要再次授权 place。
- T1 的八个目标采用该初态 T2 运动记录的近似位姿，另有三次夹爪操作。仅验证脚本持有这些数值，模型输入中无参考路径。
- T0 与 T1 的等价下移都实际下降 18.234 mm，距命令 20 mm 差 1.766 mm。两组终点 XYZ 与夹爪宽度相同（绝对容差 1e-6 m）。
- T0 从实测位置每次沿世界单轴平移 20 mm 或旋转 10°。脚本为开爪、+X×9、+Y×9、+yaw×2、−Z×13、闭爪、+Z×6、+X×5、−Z×4、开爪、+Z×4、stop。合计 52 次 step、3 次开合、1 次停止。闭爪后夹爪宽约 9.2 mm，抬升后约 4.7 mm。
- **预算影响**。463 步占 3000 步的 15.4%。该脚本需要 56 轮，原 m11.json 的 40 轮会在闭爪后第 5 次抬升时耗尽。验证脚本按 max(40, 脚本长度含 stop) 分配轮数，只有 T0 完整搬运提高至 56。未调整正式评测配置，未证明 56 为理论最少轮数。

## 离线回归与边界

`ruff check .` 通过。`python -m pytest -q harness/tests -rs` 为 411 passed、7 skipped，7 项均依赖原生 LIBERO。用仿真环境单独补跑这 7 项得到 7 passed、7 warnings。合计 418 项通过。新增测试包括权限互斥、双图字段白名单、工具表隔离、四元数、世界轴增量、ActionGate、持物失败清理、可恢复与终止错误。

默认或显式 3 保持原状态、提示词、工具及完成审核，新增 tool_level 记入 summary 和 EpisodeEndEvent.metrics。T0–T2 使用直接 rollout 的 GT 模式，未扩充 System API 白名单。为防静默退回 T3，明确拒绝与 jobs-file 或经 System API 的 progress 参数混用。CLI 和 API 的 DECIDE 工具表隔离已获批准。普通 ToolError 返回下一轮；若底层 ActionGate 已将一次超时判作授权结果未知，沿用其终止语义。未改状态 YAML、Skill、仿真依赖或评分。

## 变更规模

相对基线的 git diff --numstat，不含本文。生产文件相对 harness/src/harness_rua，测试与脚本相对 harness。生产净增 212 行，含测试和脚本共净增 548 行。

|文件|增加|删除|净增|
|---|---:|---:|---:|
|cli.py|3|0|3|
|core/engine.py|175|18|157|
|llm/cli_backends.py|3|1|2|
|llm/client.py|5|2|3|
|llm/prompt_loader.py|3|0|3|
|prompts/decide_s3.md|8|0|8|
|runner/episode_runner.py|2|0|2|
|tools/tier1_core.py|34|0|34|
|tests/test_s3_t_branches.py|187|0|187|
|scripts/verify_s3_t_branches_scripted.py|149|0|149|
|合计|569|21|548|

## 本机复现

```sh
cd /Users/henry/Documents/论文/idea/HarnessRUA-v05
export PATH="$PWD/../HarnessRUA/harness/.venv/bin:$PATH"
export PYTHONPATH="$PWD/harness/src"
ruff check .
python -m pytest -q harness/tests -rs
L="$PWD/../RUA-harness-ICML"
export PYTHONPATH="$PYTHONPATH:$L/vendor/LIBERO" LIBERO_CONFIG_PATH="$L/.libero"
export HARNESS_RUA_RUN_LIBERO_TESTS=1
"$L/.venv-libero/bin/python" -m pytest -q harness/tests/test_libero_integration.py \
  harness/tests/test_b2_protocol.py::test_native_collision_boundary \
  harness/tests/test_gt_obs_dual_perception.py::test_judge_only_at_end \
  harness/tests/test_readonly_geometry.py::test_native_paused_snapshot
"$L/.venv-libero/bin/python" harness/scripts/verify_s3_t_branches_scripted.py
```
