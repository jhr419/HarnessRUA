# 4C 统一六自由度运行配置

[机器可读配置](experiment_config.json) · [原始冻结清单](FROZEN_MANIFEST.json) · [双端源码哈希](qa/source.sha256) · [逐格 Prompt 哈希](qa/prompt_hashes.json)

| 项目 | 冻结值 |
| --- | --- |
| 模型与后端 | `gpt-6.3-astra`，`codex-cli` 0.177.3，`medium`，单次调用最多 180 秒 |
| 实验输入 | 头部和双腕同步 RGB、相机标定与本体状态。零物体 GT、零仿真深度、无分割与评分反馈 |
| 定位 | `--geometry-tool triangulate`。T1–T3 共享 `locate_3d`，同一帧每轮最多 2 次，每次最多 4 点。计入调用与墙钟，查询不消耗运动轮次与控制步 |
| 设计 | 10 任务 × S0–S3 × T0–T3，seed 0，layout 0，每任务每格 1 集。两分片各 1 个 worker，RTX 5090 |
| 来源 | 4B 的 `v0.5-gpt63-st16-160ep-frozen` 只读复用 T0/T1 共 80 集，4C 仅补跑 T2/T3 共 80 集。前期诊断不并入 |
| 预算 | T0/T1/T2/T3 依次 150/60/30/20 运动轮，2400/1500/1200/1200 秒，仿真上限 3000 步，全量录像 |
| 异常 | 基础设施崩溃最多补跑一次。正常策略失败及预算耗尽保留原始分 |

## 动作定义

`--macro-dof 6` 保留 T0/T1 协议，仅替换两档宏。T0 用 `step(arm, axis, sign)`，沿 xyz 移动 0.02 m 或绕世界轴旋转 10°。T1 使用 8 参 `pose`，传入手臂、绝对 xyz 及非零 xyzw 四元数。T2 使用相同 8 参的 `grasp_at` 和 `place_at`。T3 的 `pick_place_at` 包含手臂及两个独立的 7 维抓取和放置位姿，共 15 参。

接近与撤回点沿 `-R @ [1,0,0]` 偏移 0.10 m。计算偏移点时使用桌面下限 `z >= 0.7725 m`。闭爪试抬 0.03 m，再向抓点上方 0.14 m 抬升。该下限只描述偏移点的保护逻辑。

## 复核

运行时父提交为 `55497cde9f982e6a6f8cd1cae9b6d85f7916b79a`，实际运行代码由该提交和 [9 文件补丁](qa/diagnostic.patch) 确定。归档后代码提交为 `397bea6b9fcf533bd0894ffab67e7ce2ea67929b`，里程碑标签为 `v0.5-gpt63-st16-160ep-6dof-frozen`。快照 `harness/` 中的 164 个文件均与冻结清单和代码提交逐一相符。原清单保留当时 5090 无 Git 镜像的记录。

[Mac](qa/mac_validation.json) 与 [5090](qa/5090_validation.json) 校验文件的 SHA-256 同为 `8f6d89a43f0b9f7dd9682b69ac4ecd260a55a1e82c6bf627b07a3402e956b1a0`。含 T0/T1 一致性、T2/T3 替换、全部 Prompt、Skill 和任务配置的快照。原始测试记录为 [Mac 713 通过，1 项 Linux 专属跳过](qa/mac_pytest.log) 及 [5090 全部 714 通过](qa/5090_pytest.log)。在本目录执行 `shasum -a 256 -c qa/source.sha256` 与 `shasum -a 256 -c ARCHIVE.sha256`。`DELIVERY.sha256` 与 `qa/gate.sha256` 的相对路径属于原始交付目录。

## 可复现启动模板

在装好 RoboDojo、策略插件和后端的代码提交根目录执行，使用新的输出根目录。确认每个分片独占一个仿真槽，在两个独立终端分别运行下列命令，均先设置相同的 `RUN_ROOT`。加入 `--dry-run` 可先检查计划。不要对冻结目录执行。以下仅生成新宏的 80 集，统一表按 `task, cell, seed, layout_id` 与旧版 T0/T1 只读合并。

```bash
export EVAL_ENV_TYPE=sim
export RUN_ROOT="$PWD/outputs/replicate_4c"
# 分片 A
python -u harness/scripts/run_st_matrix.py --env robodojo --benchmark robodojo --geometry-tool triangulate --macro-dof 6 --llm-backend codex-cli --model gpt-6.3-astra --reasoning-effort medium --s-levels 0,1,2,3 --t-levels 2,3 --seed 0 --episodes-per-task 1 --num-workers 1 --llm-timeout-s 180 --resume --robodojo-tasks stack_bowls,push_T,pack_objects_into_box,insert_tubes,plug_in_charger --output-dir "$RUN_ROOT/shard_a"
# 分片 B
python -u harness/scripts/run_st_matrix.py --env robodojo --benchmark robodojo --geometry-tool triangulate --macro-dof 6 --llm-backend codex-cli --model gpt-6.3-astra --reasoning-effort medium --s-levels 0,1,2,3 --t-levels 2,3 --seed 0 --episodes-per-task 1 --num-workers 1 --llm-timeout-s 180 --resume --robodojo-tasks hang_mugs,stack_blocks,deposit_coin,insert_key,build_tower --output-dir "$RUN_ROOT/shard_b"
```

泛化任务包括 stack_bowls, push_T, pack_objects_into_box, hang_mugs, stack_blocks。精密任务包括 insert_tubes, plug_in_charger, deposit_coin, insert_key, build_tower。精确任务次序、原生仓库提交、预算、输入限制、双端哈希和命令保存在 `experiment_config.json`。
