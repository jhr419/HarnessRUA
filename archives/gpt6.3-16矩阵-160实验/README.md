# RoboDojo 4B · GPT-6.3-Astra medium

**160/160 集有效，原生均分 26.09/100，30 集满分（18.75%）。** 10 个任务 × 16 格，固定 seed 0、layout 0。每个任务在每格只运行一次，基础设施中断按预定规则处理。实验于 2026-12-28 08:28:06 UTC 启动，2026-12-29 01:55:30 UTC 结束。

[阅读完整报告](robodojo_gpt63_locate3d_main_matrix_report.md) · [逐集结果](episodes.csv) · [4×4 全指标](matrix_summary.md) · [分维及 10×16 表](by_dimension.md) · [配对比较](paired_vs_rgb.md) · [配置快照](../gpt6.3-16矩阵-160实验配置/CONFIG_SNAPSHOT.md)

| 原生均分 | T0 | T1 | T2 | T3 |
| --- | --- | --- | --- | --- |
| S0 | 6.5 | 41.5 | 27.5 | 29.5 |
| S1 | 7.0 | 41.5 | 25.5 | 25.0 |
| S2 | 8.5 | 33.5 | 27.0 | 35.5 |
| S3 | 14.0 | 47.0 | 24.5 | 23.5 |
| 工具档均分 | 9.000 | 40.875 | 26.125 | 28.375 |

T1 均分最高，S3_T1 为 47.0 分。T1–T3 共享只读 RGB 三角定位，T0 关闭定位。全程不使用物体位置真值或仿真深度。817 批查询均为零控制步，2,950 个点中 2,747 个通过几何检查。20 对历史纯 RGB 样本的均分从 14.75 升至 35.75，8 对上升、11 对持平、1 对下降。单种子、固定布局及查询规则的变化限制了因果解释。

## 数据与证据

- [汇总 CSV](matrix_summary.csv)、[各任务得分](task_scores.csv)、[交互及分差](interaction.csv) 与 [配对明细](paired_vs_rgb.csv) 均来自正式入选结果。[2a 快照](stage2a_summary/matrix_summary.md)保留先完成的 120 集。[原始合并表](raw_merge/episodes.csv)与[审计记录](audit.json)可用于复核。
- [逐批定位](queries.csv)、[逐点诊断](point_diagnostics.csv)、[运动与 F4](motion_receipts.csv) 和 [回位明细](home_receipts.csv) 用 `episode_uid` 关联。[中断记录](infra_attempts.csv)单列 S2_T1 插管的首次尝试，补跑得 0 分，已计入主表。其他 159 集未重跑。
- [4B 原报告](docs/robodojo_gpt63_locate3d_main_matrix_report.md)、[4A 验收原稿](docs/locate3d_mainline_verification.md)及原始清单按字节保留。原稿里的路径沿用实验工作区布局。根目录的 4B 阅读版仅重定位了相对链接，并附[历史基线表](reference/robodojo_main_gpt63/episodes.csv)。4A 的早期录像和其他项目不属于本归档。

## 如何查找录像与原始运行包

5090 的原始结果目录为 `/home/jhr/HarnessRUA-v05/outputs/robodojo_main_gpt63_locate3d`。按 `episode_uid` 查 [运行包索引](bundles.csv) 和 [视频索引](videos.csv)。161 个运行包含 160 个有效结果和 1 次已替换的中断尝试。640 个有效 MP4 含合成、头部、左腕、右腕四路。仓库与本地备份保存索引，不附录像。

[bundles.sha256](bundles.sha256) 记录运行包内 29,334 个文件，[videos.sha256](videos.sha256) 记录 640 个视频，[native_results.sha256](native_results.sha256) 记录官方判分和源视频。这三份清单使用原机绝对路径。4B 完成时已核验，本轮只核对本地留存数据。

## 本地完整性

在本目录运行 `shasum -a 256 -c ARCHIVE.sha256`，校验除清单自身外的所有文件。原 [DELIVERY.sha256](DELIVERY.sha256) 采用实验仓库布局，其中正式报告指向 `../../docs/`。独立备份使用本目录的 [ARCHIVE.sha256](ARCHIVE.sha256)。[冻结清单](FROZEN_MANIFEST.json)中的开跑前 HEAD 保持原值。保存冻结工作树的提交为 `55497cde9f982e6a6f8cd1cae9b6d85f7916b79a`，附注标签为 `v0.5-gpt63-st16-160ep-frozen`。
