# RoboDojo 4C · GPT-6.3 Astra medium · 统一六自由度

[主报告](report.md) · [4×4 矩阵](unified_160/matrix_summary.md) · [逐任务分数](unified_160/task_scores.csv) · [逐集来源](unified_160/episodes.csv) · [宏配对](ablation_4dof_vs_6dof/paired_scores.md) · [前期诊断](diagnostic_report.md)

10 个任务各跑 16 格，使用种子 0 和布局 0。统一矩阵的官方原生均分为 **27.15625**，满分 **30/160**。每个任务的每格仅有一次观测。

| 动作档 | T1 | T2 | T3 | T0 |
| --- | ---: | ---: | ---: | ---: |
| 平均分 | 40.875 | 31.125 | 27.625 | 9.00 |

4B 标签 `v0.5-gpt63-st16-160ep-frozen` 指向 `df7058b234e233670df0132c0e1e5ea7f3fa23df`。T0 与 T1 本身具备六自由度，直接复用[只读的 80 集](qa/reused_4B.csv)。4C 只跑 T2 与 T3，共 80 个有效结果。85 次启动中 5 次基础设施异常，各补跑一次，正常失败与预算耗尽全部保留。根目录的 `episodes.csv` 只含新跑 80 集。统一口径请用 `unified_160/episodes.csv`。

80 对 4-DoF → 6-DoF 宏的均分由 27.250 增至 29.375，差值 **+2.125**。精密组 **+5.00**，泛化组 −0.75，12 胜、65 平、3 负，满分均为 17/80。[逐对原始分](ablation_4dof_vs_6dof/paired_scores.csv)按任务、格、种子与布局匹配。`diagnostic/` 仅保留前期诊断汇总，旧诊断不计入主矩阵。

## 原始记录和校验

- 5090 新跑根目录为 `/home/jhr/HarnessRUA-v05/outputs/robodojo_main_gpt63_locate3d_6dof`，4B 位于 `/home/jhr/HarnessRUA-v05/outputs/robodojo_main_gpt63_locate3d`。Bundle 位于 `shard_{a,b}/S*_T*/episodes/<episode_uid>/`，官方结果位于 `/home/jhr/RoboDojo/eval_result/RoboDojo/`。精确路径见 [Bundle 索引](bundles.csv)与[统一录像索引](unified_160/videos.csv)。
- `bundles.sha256` 索引 85 次尝试的 6,099 个文件。`videos.sha256` 和 `native_results.sha256` 分别校验 320 个有效录像与 320 个官方结果文件。`unified_160/videos.sha256` 覆盖两批合计 640 段录像。这些清单使用 5090 绝对路径，可在原机器用 `sha256sum -c` 配合对应清单核验。
- [冻结清单](FROZEN_MANIFEST.json)和 [DELIVERY.sha256](DELIVERY.sha256) 保留原件。后者描述原交付树的 2,420 个文件，须在原目录校验。本归档目录使用 `shasum -a 256 -c ARCHIVE.sha256`，清单仅排除自身。
- [原始报告](docs/robodojo_gpt63_6dof_unified_main_matrix_report.md)和[诊断原稿](docs/robodojo_6dof_macro_diagnostic.md)保留原链接与字节。上方阅读版改用本包表格和图。交互页依赖未打包的帧和回执，随原始轨迹、视频及大体积缓存保留在原交付环境。归档包含完整的 `unified_160/` 和 `ablation_4dof_vs_6dof/`、审计摘要、双端核验记录及逐录像解码证明。
