# HarnessRUA 可视化工作台

## 安装与连接

先按根目录 README 安装仿真内核，按需安装 LIBERO。运行台、模型设置、回放和单步控制共用一个端口。Python 3.10+ 与 Node.js 22.13+、npm 为手动构建前提，建议使用 Node.js 24。ffmpeg 提供录像与故障补帧。

最短启动命令为 `./scripts/start_workbench.sh`。默认访问 http://127.0.0.1:8765 。首次启动若本地没有内核环境，将安装基础内核并构建桥与前端。使用 --port 18877 可更换端口，--rebuild 强制重建前端。桥接服务与仿真进程分开安装。内核默认在 harness/，优先使用 .venv-libero/bin/python，其次 .venv/bin/python。可显式传 --harness-dir、--harness-python 或设置 HARNESS_RUA_HARNESS_DIR。外部目录须包含 src/harness_rua/cli.py。

手动安装可在仓库根目录执行以下命令。不要将仿真依赖装入桥接环境。

```sh
python3 -m venv workbench/backend_bridge/.venv
workbench/backend_bridge/.venv/bin/python -m pip install "./workbench/backend_bridge[dev]"
npm --prefix workbench/frontend ci
npm --prefix workbench/frontend run build
workbench/backend_bridge/.venv/bin/harness-rua-workbench \
  --frontend-dist "$PWD/workbench/frontend/dist" --harness-dir "$PWD/harness" \
  --runs-dir "$PWD/outputs" --port 8765
```

服务端使用默认回环监听，本地另开终端执行 `ssh -N -L 18877:127.0.0.1:8765 user@server` 并访问 http://127.0.0.1:18877 。CLI 登录和相机渲染发生在服务端。不要直接暴露含命令执行能力的控制端口。

## 从单集到批量

1. 在模型与鉴权页检测服务端 CLI、登录状态和沙箱。选择已登录的 Codex、Gemini 或受信任的自定义命令，也可设置 OpenAI 兼容地址、模型和密钥。保存后选择当前配置。连通性自检会真实调用模型。配置默认写到用户私有文件 ~/.config/harness-rua-workbench/providers.json，可用 HARNESS_RUA_WORKBENCH_CONFIG_DIR 改目录。
2. 在仿真运行台先选 MuJoCo Stub 和离线脚本验证环境。LIBERO 必须切换到真实模型。勾选任务，设置起始初态、每任务集数和种子。每行从起始初态顺序展开。选择 GT 或 OBS、前瞻、复核、Skill 与视频保留策略。只预览模式仍支持实时观察，但没有完整 MP4。
3. 并发取请求 Worker 和展开集数的较小值。比如勾选三项各跑两集，请求 80 时启动 6 个 Worker。界面中的高并发提示不拦截启动，实际容量由内存、显存、渲染设备、磁盘与模型速率决定。多次点击启动会产生独立批次。断点续跑要保持任务和策略匹配。
4. 批次默认写入 harness/outputs，可用 --output-root 自定义。--runs-dir 可重复添加历史库。检查 jobs_spec.json、progress.jsonl 和 summary.json。前两者用于重建批次进度，归档目录用于回放。停止观察不会终止仿真。终止批次会停止对应进程组。

## 多任务同屏

点击 Worker 槽位或任务行的实时画面打开单屏，从顶部“同屏盯盘”逐个添加运行中任务，或点“同屏看全部活跃 Worker”。该按钮选择点击时的活跃集合。卡片自动排成响应式宫格，每格独立展示双摄、视觉标记、公开模型输出、工具与状态。放大聚焦仅改变布局，返回宫格可继续对照。取消观察只释放对应卡片。关闭整个窗口会释放全部所选卡片。多浏览器看同一任务时各自续租。

监控摘要通过 /ws/v2/runs 传递。打开的卡片按任务 POST /peek，以 after_event_idx 增量读取，预览使用不可缓存的 JPEG。每个任务独立原子续租 5 秒。关闭时 DELETE 仅移除本观察者。意外断开后到期停止预览编码。未选任务仍按策略录像。多路画面带宽与观察数量有关。

## 回放、断点和诊断

- 完成后从卡片转入录像或导出单集。时间轴按帧同步视频、状态段、模型调用与物理读数。思考段 4× 只加速等待区间，运动恢复用户速度。切换模型关注、目标与落点、规划轨迹，检查候选框、抓点与路径。模型栏仅显示后端公开提供的增量或摘要，可查看本次输入原图。
- 单步调试使用一个任务。可按工具或状态暂停，核对相机、机械臂和工作空间后继续。手动工具会改变仿真状态。
- 监控台可导出本批异常，回放库可按失败、假阳性、恢复或筛选结果批选，按需附带视频。解压后先读 CODEX_DIAGNOSIS_BRIEF.md，再按事件号和图片核验。无归档的崩溃无法生成单集证据。缺少检查点时，有录像和 ffmpeg 才能补帧。文本会脱敏，图像和录像仍需分享前复核。
- 用故障状态、空间偏差与接触记录区分感知、规划、接触和校验问题。对重复几何模式，在 main 的 harness/src/harness_rua/configs/skills.yaml 与 core/skills.py 中提出参数化 Skill 和回归用例。不要硬编码任务编号或放宽环境判定。

## 开发验证

```sh
workbench/backend_bridge/.venv/bin/python -m pytest workbench/backend_bridge/tests
npm --prefix workbench/frontend test
npm --prefix workbench/frontend run build
npm --prefix workbench/frontend run check:size
git diff main -- harness/ sft/ serving/ examples/
```

核心修改优先提交到 main，在 workbench 上执行 git merge main。若双方同时修改 README 的相同内容，仍需按 Git 提示处理。
