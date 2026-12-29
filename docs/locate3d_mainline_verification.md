# 任务 4A 验收 · 多视角 RGB 定位并入主线

**Go。可按本次冻结版本，以 `--geometry-tool triangulate` 启动任务 4B。** 2026-12-28 完成双端回归、5090 双进程两集冒烟和 80＋80 集参数预演。**正式矩阵启动 0 集**。此判断针对执行、隔离和记账。每个格子只有一个样本，不能据此估计工具带来的成功率变化。

[像素与视频复核页](../outputs/locate3d_mainline_smoke/review.html) · [逐轮账本](../outputs/locate3d_mainline_smoke/actions.csv) · [逐点诊断](../outputs/locate3d_mainline_smoke/points.csv) · [逐集核验](../outputs/locate3d_mainline_smoke/qa/audit.json)

## 5090 实测

两进程于 07:56:43 UTC 同时启动。使用官方 RoboDojo `d419d61`、`gpt-6.3-astra`、`medium`、seed 0、layout 0、`obs`、`video-policy all`。两集原生裁判各执行一次，**0 次基础设施崩溃、0 次补跑、0 次查询超额**。

|任务|原生分 / 100|运动轮数|查询次数|点数通过 / 提交|点 / 查询|控制步|LLM 调用|输入 / 输出 Token|总 Token|墙钟秒|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|[插钥匙 S3_T1][key-result]|100|27 / 60|6|14 / 18|3.00|247 / 300|33|514,718 / 3,654|518,372|597.32|
|[投币 S3_T2][coin-result]|20|6 / 30|3|12 / 12|4.00|300 / 300|9|140,834 / 845|141,679|229.26|

- **插钥匙**在第 247 步获得原生成功，最后一个 `pose` 执行 2 步后被仿真截断，剩余 53 步，`budget_exhausted=false`。第 15 轮的 `tip` 因 `inconsistent_views` 被拒，`tooth` 仍返回坐标。第 15、17、18 轮均出现批内部分拒绝，之后仍能运动。
- **投币**首轮同时测硬币顶部、槽口两端及支架前角，4 点全部通过。两次查询后仍有 30 轮运动额度。最后一次 `push_along` 执行 62 步，耗尽原生 300 步，仍有 24 轮运动额度。原生判定任务未完成，`budget_exhausted=true`。几何一致性不能保证选点、抓取和投放成功。
- **预算**共 42 次模型调用、660,051 Token。9 次查询对应的模型调用占 139,177 Token，已计入总数与墙钟时间。查询合计 **0 条控制命令、0 控制步**，9/9 次下一轮三路 RGB 逐字节相同。逐轮复算通过，30 点中 26 点通过、4 点仅返回拒绝状态和原因码。两集的 547 个控制步与底层回执相符。
- [上轮单点原型](../outputs/robodojo_locate_3d_paired/episodes.csv)的插钥匙在 40 轮运动和 20 次查询后被 60 轮上限截断。本轮实测共 33 次决策，未越过旧上限。离线另用 **60 轮运动＋120 次查询** 跑满 T1，验证第 60 次运动仍可执行。

[插钥匙头部视频][key-head] · [插钥匙三视角][key-all] · [投币头部视频][coin-head] · [投币三视角][coin-all]。两路腕部原片见复核页。[8 个视频](../outputs/locate3d_mainline_smoke/qa/videos.json)均已完整解码，插钥匙和投币的每路原生视频分别为 248、301 帧，含初始帧。[152 个证据文件](../outputs/locate3d_mainline_smoke/qa/evidence_5090.sha256)与 5090 哈希一致。

## 主线修改与隔离

[12 个改动文件](../outputs/locate3d_mainline_smoke/qa/changed-files.txt)均在 `harness/` 下。

|范围|修改|
|---|---|
|`core/geometry_solver.py`、`adapters/robodojo_adapter.py`|标准库与 NumPy 实现联合重投影求解。每点使用当帧 2–3 路 RGB，支持旧单点、命名字典及列表，每批 1–4 点。检查同帧、像素范围、正深度、视差 ≥ 8°、射线间距 ≤ 15 mm、最大残差 ≤ 6 px。适配器仅提供公开标定、手眼变换和实测 TCP。|
|`core/engine.py`、`runner/{robodojo,parallel_runner}.py`|分开记录运动、查询与点数，禁止混用不同定位模式续跑。每段静止观测最多查询两次，有实际控制步才刷新额度。零步规划失败仍记一次运动尝试。几何拒绝不增加连续错误，格式错误和超额按协议错误处理。保留上次结果和最近 10 轮内成功点及采集步。|
|`cli.py`、`scripts/run_st_matrix.py`、`llm/prompt_loader.py`、`prompts/decide_matrix_robodojo.md`|默认 `off`。仅 RoboDojo T1–T3 开启时追加相同说明。T0 保持相对步进，运动上限仍为 150 / 60 / 30 / 20。预演输出实际解析后的任务参数。|
|`llm/{cli_backends,cli_diagnostics}.py`、`tests/test_locate3d_mainline.py`|限定缓存 EOF 告警放行条件，新增 100 项测试。|

不读取物体 GT、仿真深度、分割或裁判反馈。原生分仅在策略返回后归档。无任务特化，主线不依赖 `experiments/`。[原有 23 个适配器方法及动作表未变](../outputs/locate3d_mainline_smoke/qa/compatibility.json)，上轮 63 次单点查询全部复现。16 个机器人指尖标定点的最大重投影误差为 1.16 px。关闭工具时，[16 格固定动作回放和 LIBERO 提示词](../outputs/locate3d_mainline_smoke/qa/off_equivalence.json)均与合入前一致。[开启后的 12 格附加说明哈希相同](../outputs/locate3d_mainline_smoke/qa/prompt_compatibility.json)。

**缓存 EOF 的证据边界。** [上轮两次中断](../outputs/locate3d_mainline_smoke/qa/cli_history.json)的退出码均为 0，事件末尾均有 `turn.completed`，原始 stderr 与日志一致。旧 stdout 只保留事件类型，无法追认当时的回复内容。新逻辑要求精确匹配已见的两种 EOF、退出码 0、正常完成、最终消息与实际采用的合法决策 JSON 一致。非零退出、超时、未完成、无效或冲突回复仍丢弃。[两种原始报错的离线回放](../outputs/locate3d_mainline_smoke/qa/cli_replay.json)采用本轮对应任务的合法决策作为替代样本，缺少回复时仍拒绝。本轮 5090 仿真未复现缓存 EOF，另有 11 条既有模型列表刷新告警，无回复丢弃。

## 回归与冻结

- [Mac Ruff](../outputs/locate3d_mainline_smoke/qa/ruff.log) 通过。[Mac 全量](../outputs/locate3d_mainline_smoke/qa/mac_pytest.log) 668 通过、1 项仅 Linux 适用的进程回收测试跳过。[5090 全量](../outputs/locate3d_mainline_smoke/qa/5090_pytest.log) 669/669 通过，含该测试。实际工作树收集到既有 569 项和新增 100 项，已启用原生 LIBERO 测试。
- [5090 参数预演](../outputs/locate3d_mainline_smoke/qa/dry_run/validation.json)覆盖两个 5 任务分片，各 16 格。160 个唯一任务配置全部通过，40 个 T0 关闭定位，120 个 T1–T3 开启定位。A800 仅同步并校验文件，未使用 GPU。
- 分支 `research/v0.5`，基准 HEAD 为 `e2453da810b89a86e91edc345ed7fb5600bcb275`。本轮按工作树内容冻结，未创建提交。Mac、5090、A800 的 [156 文件清单](../outputs/locate3d_mainline_smoke/qa/frozen.sha256) SHA-256 同为 `8e39304f22cdde2a1e7b153a35abc91729108389883c078b0a68de885f8889ed`。[另外 6 个配置与打包文件](../outputs/locate3d_mainline_smoke/qa/support.sha256)三端一致。

[key-result]: ../outputs/locate3d_mainline_smoke/insert_key_S3_T1/episodes/20261228_075643_robodojo__taskinsert_key__ep0_9616/_result.json
[key-head]: ../outputs/locate3d_mainline_smoke/insert_key_S3_T1/episodes/20261228_075643_robodojo__taskinsert_key__ep0_9616/episode_0000000_cam_head_success.mp4
[key-all]: ../outputs/locate3d_mainline_smoke/insert_key_S3_T1/episodes/20261228_075643_robodojo__taskinsert_key__ep0_9616/video.mp4
[coin-result]: ../outputs/locate3d_mainline_smoke/deposit_coin_S3_T2/episodes/20261228_075643_robodojo__taskdeposit_coin__ep0_677c/_result.json
[coin-head]: ../outputs/locate3d_mainline_smoke/deposit_coin_S3_T2/episodes/20261228_075643_robodojo__taskdeposit_coin__ep0_677c/episode_0000000_cam_head_fail.mp4
[coin-all]: ../outputs/locate3d_mainline_smoke/deposit_coin_S3_T2/episodes/20261228_075643_robodojo__taskdeposit_coin__ep0_677c/video.mp4
