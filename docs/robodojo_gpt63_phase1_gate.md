# RoboDojo 纯 RGB 主矩阵 · 阶段 1 STOP

**STOP**　20 集合计 **295/2000**，均分 **14.75/100**。仅均分未通过，距 15.00 的门槛差 0.25 分。未启动阶段 2，剩余 140 集未执行。

GPT-6.3-Astra medium，S3 × T1、T2，10 个任务各 1 个原生布局，seed 0。2/20 集获满分。有效原生结果 20 集，9 集有分。没有补跑或替换任何结果。下方指标按全部 20 集计算，未运行的 14 格在合并表里留空。

## 门禁复核

|条件|实际结果|GO 要求|判定|
|---|---|---|---|
|基础设施崩溃|0/20|≤ 2/20|通过|
|至少一格非零的任务|7/10|≥ 4/10|通过|
|至少一格非零的精密任务|3/5|≥ 2/5|通过|
|20 集原生均分|14.75|≥ 15.00|未通过|

精密任务中两格均为 0 的有 2/5 个。STOP 条件为该数量至少 4 个、均分低于 15 或崩溃率高于 20%，满足任意一条即停。最低总分为 300，本次少 5 分。

## 两档表现

|范围|集数|平均原生分|满分率|平均步数|平均调用|平均 Token|平均秒|预算耗尽率|崩溃率|
|---|---|---|---|---|---|---|---|---|---|
|S3_T1|10|17.00|10%|416.4|51.4|776,616|815.6|90%|0%|
|S3_T2|10|12.50|10%|562.0|15.8|237,363|344.1|70%|0%|
|全部|20|14.75|10%|489.2|33.6|506,989|579.9|80%|0%|
|Generalization · T1|5|25.00|20%|432.6|54.8|828,740|921.1|80%|0%|
|Generalization · T2|5|23.00|20%|614.0|16.6|249,647|372.3|40%|0%|
|Generalization · 合计|10|24.00|20%|523.3|35.7|539,194|646.7|60%|0%|
|Precision · T1|5|9.00|0%|400.2|48.0|724,492|710.1|100%|0%|
|Precision · T2|5|2.00|0%|510.0|15.0|225,079|315.9|100%|0%|
|Precision · 合计|10|5.50|0%|455.1|31.5|474,785|513.0|100%|0%|

两次满分均来自叠碗，两集合计 200 分，占累计分的 67.8%。另 18 集均分 5.28，10 集精密任务均分 5.50，没有满分，10 集均耗尽轮次或仿真步数。上述拆分仅用于解释结果，门禁始终使用全部 20 集。每格每任务只有一次执行，不能据此估计跨种子稳定性。

## 逐任务结果

每个 T 档依次列原生分、控制步、模型调用数与主要现象。满分率按该任务两集的 100 分次数计算。

|任务|维度|T1 分|步|调用|T1 现象|T2 分|步|调用|T2 现象|满分率|
|---|---|---|---|---|---|---|---|---|---|---|
|stack_bowls|泛化|100|355|34|满分|100|558|10|满分|100%|
|push_T|泛化|0|476|60|轮次耗尽|0|286|7|推物接触偏差|0%|
|pack_objects_into_box|泛化|10|479|60|放置偏差|0|876|26|连续零步阻塞|0%|
|hang_mugs|泛化|15|483|60|轮次耗尽|0|800|25|转运阻塞与被动脱手|0%|
|stack_blocks|泛化|0|370|60|放置偏差|15|550|15|回位时仿真步耗尽|0%|
|insert_tubes|精密|0|500|56|插入未达标|0|500|20|转运阻塞|0%|
|plug_in_charger|精密|0|400|52|插头朝向错误|0|400|10|空抓|0%|
|deposit_coin|精密|20|300|38|对准与仿真步耗尽|0|300|7|空抓|0%|
|insert_key|精密|15|300|34|对准与仿真步耗尽|0|300|8|空抓|0%|
|build_tower|精密|10|501|60|轮次耗尽|10|1050|30|转运阻塞|0%|

## 终止和执行诊断

|终止口径|T1|T2|总计|
|---|---|---|---|
|步数耗尽|4|7|11|
|轮次耗尽|5|0|5|
|仿真提前终止|1|2|3|
|连续错误|0|1|1|

`simulator_end` 共 14 集，其中 11 集步数耗尽、2 集提前满分、1 集提前失败（T2 推 T）。共 14 集最后一条动作被仿真器截断。按冻结的 `budget_exhausted` 字段计，另有 5 集耗尽轮次，合计 16 集预算耗尽。13 条 `home` 请求中，10 条成功返回，3 条被仿真终止，0 条报错。使用关节规划 5 次，成功返回 5 次。

共 114 条零步非成功运动回执，涉及 14 集。另有 144 条部分执行回执。计数单位为底层运动命令，同一宏动作可能包含失败后的成功恢复。15 集的动作臂出现过 `suspected_slip`。闭爪推物、空抓和真正脱手都可能出现此信号，不能直接当成掉落次数。

## 逐集影像证据

头、左腕、右腕后的数字为 0 起算的原生视频帧号，首帧为初始状态。三视角连续录像含模型等待画面，时间轴较长。现象根据录像和本体回执作事后标注，未参与策略输入或改写判分。

|任务|档位|分|主要现象|可复核证据|关键帧|录像|
|---|---|---|---|---|---|---|
|stack_bowls|T1|100|满分|两次闭夹后分别搬运左右两只碗。第 136、272 步开夹，末帧三只碗已叠放。途中 3 次运动命令零步返回，未阻止完成。|[头0](../outputs/robodojo_main_gpt63/evidence/325e/h_0000.png) · [头355](../outputs/robodojo_main_gpt63/evidence/325e/h_0355.png)|[三视角](../outputs/robodojo_main_gpt63/shard_a/S3_T1/episodes/20261227_170424_robodojo__taskstack_bowls__ep0_325e/video.mp4) · [头相机](../outputs/robodojo_main_gpt63/shard_a/S3_T1/episodes/20261227_170424_robodojo__taskstack_bowls__ep0_325e/episode_0000000_cam_head_success.mp4)|
|stack_bowls|T2|100|满分|第 82 步在碗沿外空闭，第 192 步碗仍在桌面。随后左右臂分次搬运，第 558 帧已叠好。右臂回位时仿真提前结束，原生 100 分且预算未耗尽，不计作回位故障。|[头82](../outputs/robodojo_main_gpt63/evidence/e33e/h_0082.png) · [头192](../outputs/robodojo_main_gpt63/evidence/e33e/h_0192.png) · [头558](../outputs/robodojo_main_gpt63/evidence/e33e/h_0558.png)|[三视角](../outputs/robodojo_main_gpt63/shard_a/S3_T2/episodes/20261227_181248_robodojo__taskstack_bowls__ep0_e33e/video.mp4) · [头相机](../outputs/robodojo_main_gpt63/shard_a/S3_T2/episodes/20261227_181248_robodojo__taskstack_bowls__ep0_e33e/episode_0000000_cam_head_success.mp4)|
|push_T|T1|0|轮次耗尽|第 8 步先在初始位置闭爪，之后一直用闭爪推 T。第 293 帧红 T 已靠近灰垫，末帧仍偏离且左臂未回位。全程没有 home 请求，闭爪零开度在此不能当作滑脱。|[头8](../outputs/robodojo_main_gpt63/evidence/3dad/h_0008.png) · [头293](../outputs/robodojo_main_gpt63/evidence/3dad/h_0293.png) · [头476](../outputs/robodojo_main_gpt63/evidence/3dad/h_0476.png)|[三视角](../outputs/robodojo_main_gpt63/shard_a/S3_T1/episodes/20261227_171338_robodojo__taskpush_T__ep0_3dad/video.mp4) · [头相机](../outputs/robodojo_main_gpt63/shard_a/S3_T1/episodes/20261227_171338_robodojo__taskpush_T__ep0_3dad/episode_0000000_cam_head_fail.mp4)|
|push_T|T2|0|推物接触偏差|连续 7 次 push_along，红块仍远离灰垫。第 286 帧红 T 一侧翘起，仿真提前终止，仍余 314 步。与任务禁止抬起的规则相符，原生结果未列具体触发项。|[头240](../outputs/robodojo_main_gpt63/evidence/cb2b/h_0240.png) · [头280](../outputs/robodojo_main_gpt63/evidence/cb2b/h_0280.png) · [头286](../outputs/robodojo_main_gpt63/evidence/cb2b/h_0286.png)|[三视角](../outputs/robodojo_main_gpt63/shard_a/S3_T2/episodes/20261227_181708_robodojo__taskpush_T__ep0_cb2b/video.mp4) · [头相机](../outputs/robodojo_main_gpt63/shard_a/S3_T2/episodes/20261227_181708_robodojo__taskpush_T__ep0_cb2b/episode_0000000_cam_head_fail.mp4)|
|pack_objects_into_box|T1|10|放置偏差|第 99 步爪尖在鞋旁闭合至 0，第二次夹取后鞋已入箱。第 462 步开爪后小车留在箱外。共 14 次零步运动返回，60 轮用尽时尚余 821 个控制步。|[头99](../outputs/robodojo_main_gpt63/evidence/63e2/h_0099.png) · [头285](../outputs/robodojo_main_gpt63/evidence/63e2/h_0285.png) · [头479](../outputs/robodojo_main_gpt63/evidence/63e2/h_0479.png)|[三视角](../outputs/robodojo_main_gpt63/shard_a/S3_T1/episodes/20261227_173035_robodojo__taskpack_objects_into_box__ep0_63e2/video.mp4) · [头相机](../outputs/robodojo_main_gpt63/shard_a/S3_T1/episodes/20261227_173035_robodojo__taskpack_objects_into_box__ep0_63e2/episode_0000000_cam_head_fail.mp4)|
|pack_objects_into_box|T2|0|连续零步阻塞|鞋和小车都未入箱。第 876 步以后 6 个连续决策返回 TIMEOUT，均未增加控制步，仍余 424 步即正常停止。两次关节规划回位均成功。|[头141](../outputs/robodojo_main_gpt63/evidence/79e4/h_0141.png) · [头513](../outputs/robodojo_main_gpt63/evidence/79e4/h_0513.png) · [头876](../outputs/robodojo_main_gpt63/evidence/79e4/h_0876.png)|[三视角](../outputs/robodojo_main_gpt63/shard_a/S3_T2/episodes/20261227_182051_robodojo__taskpack_objects_into_box__ep0_79e4/video.mp4) · [头相机](../outputs/robodojo_main_gpt63/shard_a/S3_T2/episodes/20261227_182051_robodojo__taskpack_objects_into_box__ep0_79e4/episode_0000000_cam_head_fail.mp4)|
|hang_mugs|T1|15|轮次耗尽|第 294 步左臂开夹，第 311 帧已有一只黄杯挂在架上。第 439 步右臂闭夹，末帧第二只杯仍在右爪，白杯还在桌上。60 轮用尽，原生计一只杯的 15 分。|[头311](../outputs/robodojo_main_gpt63/evidence/c6e3/h_0311.png) · [头483](../outputs/robodojo_main_gpt63/evidence/c6e3/h_0483.png)|[三视角](../outputs/robodojo_main_gpt63/shard_b/S3_T1/episodes/20261227_170424_robodojo__taskhang_mugs__ep0_c6e3/video.mp4) · [头相机](../outputs/robodojo_main_gpt63/shard_b/S3_T1/episodes/20261227_170424_robodojo__taskhang_mugs__ep0_c6e3/episode_0000000_cam_head_fail.mp4)|
|hang_mugs|T2|0|转运阻塞与被动脱手|第 411→431 步右爪闭合指令未变，开度由 69.4 mm 变为 0，杯子离爪留在挂架边。此后右爪保持闭合，不满足双爪打开的首档条件。另有 5 次 TRANSFER_FAILED、5 次 LIFT_BLOCKED。|[头411](../outputs/robodojo_main_gpt63/evidence/1986/h_0411.png) · [头431](../outputs/robodojo_main_gpt63/evidence/1986/h_0431.png) · [头800](../outputs/robodojo_main_gpt63/evidence/1986/h_0800.png)|[三视角](../outputs/robodojo_main_gpt63/shard_b/S3_T2/episodes/20261227_181157_robodojo__taskhang_mugs__ep0_1986/video.mp4) · [头相机](../outputs/robodojo_main_gpt63/shard_b/S3_T2/episodes/20261227_181157_robodojo__taskhang_mugs__ep0_1986/episode_0000000_cam_head_fail.mp4)|
|stack_blocks|T1|0|放置偏差|第 122 步松开后白块与紫块分离。第 149 步右爪再次闭合至 0，腕图可见白块在爪尖外。第 171 步重夹后直到第 60 轮结束右爪仍闭合，末开度 34.08 mm，未稳定堆叠并释放。|[头125](../outputs/robodojo_main_gpt63/evidence/d7ed/h_0125.png) · [右腕149](../outputs/robodojo_main_gpt63/evidence/d7ed/r_0149.png) · [头370](../outputs/robodojo_main_gpt63/evidence/d7ed/h_0370.png)|[三视角](../outputs/robodojo_main_gpt63/shard_b/S3_T1/episodes/20261227_172256_robodojo__taskstack_blocks__ep0_d7ed/video.mp4) · [头相机](../outputs/robodojo_main_gpt63/shard_b/S3_T1/episodes/20261227_172256_robodojo__taskstack_blocks__ep0_d7ed/episode_0000000_cam_head_fail.mp4)|
|stack_blocks|T2|15|回位时仿真步耗尽|前三次闭夹开度均为 0。第 440 帧可见两块堆叠，末段白块已压在上方。第 544 步才开始 home，执行 6 步即耗尽 550 步。未完成回位，原生最高档要求整体成功，保留 15 分。无法单独确认三块的几何条件。|[右腕116](../outputs/robodojo_main_gpt63/evidence/0bc8/r_0116.png) · [头440](../outputs/robodojo_main_gpt63/evidence/0bc8/h_0440.png) · [右腕545](../outputs/robodojo_main_gpt63/evidence/0bc8/r_0545.png) · [头550](../outputs/robodojo_main_gpt63/evidence/0bc8/h_0550.png)|[三视角](../outputs/robodojo_main_gpt63/shard_b/S3_T2/episodes/20261227_182027_robodojo__taskstack_blocks__ep0_0bc8/video.mp4) · [头相机](../outputs/robodojo_main_gpt63/shard_b/S3_T2/episodes/20261227_182027_robodojo__taskstack_blocks__ep0_0bc8/episode_0000000_cam_head_fail.mp4)|
|insert_tubes|T1|0|插入未达标|第 260 步在右侧试管旁空闭，随后重抓。末帧有两根管斜立在架上，裁判未计首档 20 分。首档需双爪打开且至少一管同时满足入槽、深度参数 0.045 m 和直立参数 30°。仅凭图像无法判定具体哪一项失效。|[头169](../outputs/robodojo_main_gpt63/evidence/35b1/h_0169.png) · [头260](../outputs/robodojo_main_gpt63/evidence/35b1/h_0260.png) · [头500](../outputs/robodojo_main_gpt63/evidence/35b1/h_0500.png)|[三视角](../outputs/robodojo_main_gpt63/shard_a/S3_T1/episodes/20261227_174635_robodojo__taskinsert_tubes__ep0_35b1/video.mp4) · [头相机](../outputs/robodojo_main_gpt63/shard_a/S3_T1/episodes/20261227_174635_robodojo__taskinsert_tubes__ep0_35b1/episode_0000000_cam_head_fail.mp4)|
|insert_tubes|T2|0|转运阻塞|第 202、377 帧右爪已夹起试管，随后分别有 2、3 次连续放置请求未推进控制步。共 6 次 TRANSFER_FAILED、19 条零步运动回执。末帧三管均在架外。|[头202](../outputs/robodojo_main_gpt63/evidence/dec1/h_0202.png) · [头377](../outputs/robodojo_main_gpt63/evidence/dec1/h_0377.png) · [头500](../outputs/robodojo_main_gpt63/evidence/dec1/h_0500.png)|[三视角](../outputs/robodojo_main_gpt63/shard_a/S3_T2/episodes/20261227_182942_robodojo__taskinsert_tubes__ep0_dec1/video.mp4) · [头相机](../outputs/robodojo_main_gpt63/shard_a/S3_T2/episodes/20261227_182942_robodojo__taskinsert_tubes__ep0_dec1/episode_0000000_cam_head_fail.mp4)|
|plug_in_charger|T1|0|插头朝向错误|第 185 帧左爪已提起充电器，右臂把插排移到中间。第 247 步松开，第 257 帧左腕可见两根插脚横向伸出插排边缘。末帧插头仍平躺，两臂未回原位。|[头185](../outputs/robodojo_main_gpt63/evidence/8ac0/h_0185.png) · [左腕257](../outputs/robodojo_main_gpt63/evidence/8ac0/l_0257.png) · [头400](../outputs/robodojo_main_gpt63/evidence/8ac0/h_0400.png)|[三视角](../outputs/robodojo_main_gpt63/shard_a/S3_T1/episodes/20261227_180037_robodojo__taskplug_in_charger__ep0_8ac0/video.mp4) · [头相机](../outputs/robodojo_main_gpt63/shard_a/S3_T1/episodes/20261227_180037_robodojo__taskplug_in_charger__ep0_8ac0/episode_0000000_cam_head_fail.mp4)|
|plug_in_charger|T2|0|空抓|第 57、138、206、272、349 步的 5 次闭夹开度均为 0。第 349 帧左爪在充电器旁闭合，末帧充电器与插排仍在原区域。尚未进入插入操作。|[头0](../outputs/robodojo_main_gpt63/evidence/3882/h_0000.png) · [左腕206](../outputs/robodojo_main_gpt63/evidence/3882/l_0206.png) · [头349](../outputs/robodojo_main_gpt63/evidence/3882/h_0349.png) · [头400](../outputs/robodojo_main_gpt63/evidence/3882/h_0400.png)|[三视角](../outputs/robodojo_main_gpt63/shard_a/S3_T2/episodes/20261227_183600_robodojo__taskplug_in_charger__ep0_3882/video.mp4) · [头相机](../outputs/robodojo_main_gpt63/shard_a/S3_T2/episodes/20261227_183600_robodojo__taskplug_in_charger__ep0_3882/episode_0000000_cam_head_fail.mp4)|
|deposit_coin|T1|20|对准与仿真步耗尽|左爪已把硬币抬起，获得 20 分。末帧左腕可见硬币与投币口横向错开。第 299 步仅余 1 步，开爪执行 1 步即被仿真截断，未投进。右爪空闭的标记不能证明左爪滑脱。|[头90](../outputs/robodojo_main_gpt63/evidence/3e37/h_0090.png) · [头300](../outputs/robodojo_main_gpt63/evidence/3e37/h_0300.png) · [左腕300](../outputs/robodojo_main_gpt63/evidence/3e37/l_0300.png)|[三视角](../outputs/robodojo_main_gpt63/shard_b/S3_T1/episodes/20261227_173900_robodojo__taskdeposit_coin__ep0_3e37/video.mp4) · [头相机](../outputs/robodojo_main_gpt63/shard_b/S3_T1/episodes/20261227_173900_robodojo__taskdeposit_coin__ep0_3e37/episode_0000000_cam_head_fail.mp4)|
|deposit_coin|T2|0|空抓|第 57、127、223 步三次闭夹开度均为 0。腕图可见第二次闭合时爪内无硬币，末帧硬币仍在初始托架附近。动作返回成功没有保证物体随爪移动。|[头0](../outputs/robodojo_main_gpt63/evidence/b69f/h_0000.png) · [左腕127](../outputs/robodojo_main_gpt63/evidence/b69f/l_0127.png) · [头300](../outputs/robodojo_main_gpt63/evidence/b69f/h_0300.png)|[三视角](../outputs/robodojo_main_gpt63/shard_b/S3_T2/episodes/20261227_182605_robodojo__taskdeposit_coin__ep0_b69f/video.mp4) · [头相机](../outputs/robodojo_main_gpt63/shard_b/S3_T2/episodes/20261227_182605_robodojo__taskdeposit_coin__ep0_b69f/episode_0000000_cam_head_fail.mp4)|
|insert_key|T1|15|对准与仿真步耗尽|左爪拾起钥匙，第 255 步右爪闭合、第 261 步左爪打开，完成交接。只余 39 步。第 300 帧右腕仍能看到钥匙尖与锁孔分离，未插入并旋转。15 分来自抬起。|[头130](../outputs/robodojo_main_gpt63/evidence/6ef0/h_0130.png) · [头261](../outputs/robodojo_main_gpt63/evidence/6ef0/h_0261.png) · [右腕300](../outputs/robodojo_main_gpt63/evidence/6ef0/r_0300.png)|[三视角](../outputs/robodojo_main_gpt63/shard_b/S3_T1/episodes/20261227_174813_robodojo__taskinsert_key__ep0_6ef0/video.mp4) · [头相机](../outputs/robodojo_main_gpt63/shard_b/S3_T1/episodes/20261227_174813_robodojo__taskinsert_key__ep0_6ef0/episode_0000000_cam_head_fail.mp4)|
|insert_key|T2|0|空抓|第 57、130、194、270 步四次闭夹开度均为 0。首末帧钥匙仍在桌面相同位置，未见有效抬升。全程没有零步运动回执。|[头0](../outputs/robodojo_main_gpt63/evidence/93c7/h_0000.png) · [左腕130](../outputs/robodojo_main_gpt63/evidence/93c7/l_0130.png) · [头300](../outputs/robodojo_main_gpt63/evidence/93c7/h_0300.png)|[三视角](../outputs/robodojo_main_gpt63/shard_b/S3_T2/episodes/20261227_182929_robodojo__taskinsert_key__ep0_93c7/video.mp4) · [头相机](../outputs/robodojo_main_gpt63/shard_b/S3_T2/episodes/20261227_182929_robodojo__taskinsert_key__ep0_93c7/episode_0000000_cam_head_fail.mp4)|
|build_tower|T1|10|轮次耗尽|第 55 步在白块旁空闭，后续两根支柱与底板搭好，第 350 帧可见底层架起。第 60 轮结束时第二层未完成，尚余 549 步。10 分对应底层。|[头55](../outputs/robodojo_main_gpt63/evidence/b3ed/h_0055.png) · [头350](../outputs/robodojo_main_gpt63/evidence/b3ed/h_0350.png) · [头501](../outputs/robodojo_main_gpt63/evidence/b3ed/h_0501.png)|[三视角](../outputs/robodojo_main_gpt63/shard_b/S3_T1/episodes/20261227_175716_robodojo__taskbuild_tower__ep0_b3ed/video.mp4) · [头相机](../outputs/robodojo_main_gpt63/shard_b/S3_T1/episodes/20261227_175716_robodojo__taskbuild_tower__ep0_b3ed/episode_0000000_cam_head_fail.mp4)|
|build_tower|T2|10|转运阻塞|底层已架起，得到 10 分。第 959 步右爪夹起第二块板，连续两次转运未推进。末帧第二块板仍在桌面，未达到 30 分档。共有 8 次 TRANSFER_FAILED，最后回位仅执行 8 步即截断。|[头509](../outputs/robodojo_main_gpt63/evidence/f2c5/h_0509.png) · [头959](../outputs/robodojo_main_gpt63/evidence/f2c5/h_0959.png) · [头1050](../outputs/robodojo_main_gpt63/evidence/f2c5/h_1050.png)|[三视角](../outputs/robodojo_main_gpt63/shard_b/S3_T2/episodes/20261227_183242_robodojo__taskbuild_tower__ep0_f2c5/video.mp4) · [头相机](../outputs/robodojo_main_gpt63/shard_b/S3_T2/episodes/20261227_183242_robodojo__taskbuild_tower__ep0_f2c5/episode_0000000_cam_head_fail.mp4)|

## 如何理解偏差

- **T2 中 3/5 个精密任务反复空抓。** 投币、插钥匙、插充电器分别闭夹 3、4、5 次，12 次闭夹结束时开度均为 0，录像未见目标有效随爪抬升。三个任务的 T1 录像中均能看到物体被提起。投币与钥匙在 T1 分别得 20 和 15 分，插充电器仍为 0 分。三个配对结果支持优先排查抓取点与进给方向，但无法分离图像定位、动作接口和轨迹差异的影响。

- 再看姿态和时序。充电器 T1 插脚方向错误，T2 叠方块只留 6 步回位。工具即使提高点位精度，仍需检验姿态、动作顺序和剩余预算。T2 挂杯有指令维持闭合时的被动脱手，T1 推 T 则是主动闭爪推物。

- 原生计分采用任务自己的条件。[叠方块](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/d419d611ff7c5541be986c43e63420fa70e792c8/task/RoboDojo/tasks/stack_blocks.py) 需要机械臂回位，[插管](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/d419d611ff7c5541be986c43e63420fa70e792c8/task/RoboDojo/tasks/insert_tubes.py) 同时检查入槽、深度、直立和双爪开度。[官方计分实现](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/d419d611ff7c5541be986c43e63420fa70e792c8/env/reward_manager/reward_manager.py#L665-L716) 在整体不成功时将已到 100 的分阶段得分退回前一档。画面接近目标不代表判定已成功。

- **后续试验建议。** 在单独版本中把 `locate_3d` 作为 T1–T3 的共享接口候选，通过相机标定与多视角 RGB 求点，物体位置真值、仿真深度和裁判状态仍不进入模型。先配对复测上述三个任务，固定模型、布局、调用与控制预算，分开检查实际抬升、正确放置、回位、原生分和额外开销。点位误差不能仅凭录像量化。当前记录只覆盖 GPT-6.3-Astra 的 S3，不能直接推断开源模型的获益。本轮没有实现或启用此工具。

## 冻结与完整性

2c 终版，Mac 工作树 HEAD 为 `e2453da810b89a86e91edc345ed7fb5600bcb275`。5090 是文件镜像，实际冻结内容以逐文件哈希为准。[冻结清单](../outputs/robodojo_main_gpt63/FROZEN_MANIFEST.json) 的 SHA-256 为 `aca2ec37aacb66940288432a015fd4852fe41cdc09cbf635a2abb78dead5fa42`。两端 152 份基线文件和新增只读脚本、单测一致，合并测试两端各 11 项通过。RoboDojo 任务与配置另存 22 项校验。

5090 的 UTC 起止时间为 2026-12-27 17:04:24 至 18:42:26，两片并行共 98.0 分钟。分片 A、B 各用一个 tmux 会话，任务清单不含 `general_pickup`。

两片共执行 20 集，续跑跳过 0 集，当前结果有 20 个唯一 UID。每 2 秒采样的整卡峰值为 19,985 MiB（19.52 GiB），低于 26 GB。端口冲突记录 0，显存不足记录 0。原生文件、轨迹终止事件与分片汇总逐集一致。

核验 672 次有效调用，每次三路 RGB，模型观测字段检查未见物体位置真值、深度或裁判分。没有加载三角定位原型。共 9,784 个控制步，逐集与子命令、回执和控制帧核对。80 段 MP4 在 Mac 完整解码通过，[视频逐文件哈希](../outputs/robodojo_main_gpt63/qa/phase1_videos.sha256) 与 5090 一致。672 条决策回执中的双臂状态均有 8 个 F4 字段。输入与输出合计 10,139,789 Token。

`episodes.csv` 中的 F4 摘要只看当前动作臂。状态和规划模式按出现顺序去重，疑似滑脱和回退表示曾经触发，开度与回位误差保留最近一次有效值。未触发的测量留空。`motion_errors` 统计决策错误码，底层零步次数另由命令回执计算。

2c 启动器按 T0 至 T3 内置 2400、1500、1200、1200 秒和 150、60、30、20 轮，真实后端固定记录所有录像。文档中的 `--timeout-t0`、`--timeout-t1` 和 `--video-policy` 并非矩阵启动器接收的选项，因此保留等值默认配置，省略会覆盖四档的全局 `--timeout-s`。16 格空跑与实跑首事件已核验。LLM 单次上限 180 秒，每片 1 个 worker，始终使用 `--resume`。

[逐集明细](../outputs/robodojo_main_gpt63/qa/phase1_tables/episodes.csv) · [矩阵汇总](../outputs/robodojo_main_gpt63/qa/phase1_tables/matrix_summary.md) · [分维度表](../outputs/robodojo_main_gpt63/qa/phase1_tables/by_dimension.md) · [核验记录](../outputs/robodojo_main_gpt63/qa/phase1_integrity.json) · [启动与显存日志](../outputs/robodojo_main_gpt63/logs/)。

5090 完整原始数据在 `/home/jhr/HarnessRUA-v05/outputs/robodojo_main_gpt63/shard_{a,b}/S3_T{1,2}/episodes/<episode_uid>/`，各集 Bundle、四段录像和官方输出目录的 5090 绝对路径见 CSV。Mac 同步了门禁录像、关键帧、事件、原生评分与汇总。
