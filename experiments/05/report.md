# 05｜Backbone 最小接口适配、逐样本视角传递及激活检查点验证

2026-12-27 UTC。目标是为异步协同跟踪研究建立同步基线。本轮只测试真实子模块。A 保留表且不传 ID，B 使用相同状态显式传 ID。作者 VE 设置未知。激活检查点重算与持久化权重加载分别判断。

## 版本与边界

|步骤|完整提交|变更|
|---|---|---|
|起点|8eb9472750e8437e974d836cd3f654a03b27811f|reproduction/p1 干净，起始 main 相同|
|04 代码|e390643b4a31ddd92cf1b24607e7c1cf760bc6d1|祖先|
|04 归档|78b4cdf61ae900f26e92e19bd4dde27a2468b4cc|旧代码直接从此提交读出，至起点生产代码无差异|
|05a|2f241cfde719483f6c14c7172595954c503466ab|导入与注解|
|05b|8c48dea68e8d3411914998f261f70d9cd1f86acb|公开入口、无注册状态的调度及校验|
|05c|1793b332946ca0e92e5e82ba0f6422694d6c266c|训练和提交参数组装|
|测试|ea8c09046b95b0a0fbef5c579e19624265310f6a|测试脚本和静态检查|
|最终实验代码|a8f5136e4fd34a562e287aaf27180bd7e5b2b7d3|移除 diff 检出两处末尾空行后重新执行|

仅五个生产文件，新增 110 行、删除 25 行。保留原工厂、注册路径、FFN、QueryUpdater、注意力、Transformer、第四尺度、数据工厂、损失、关联和 YAML。没有修改 ReID、处理未知相机、下载权重、运行整模、训练、优化器、评估或 Encoder 集成。

## 静态调用链与导入边界

路径相对 FusionTrack_code。见 [AST 签名绑定和调用行](interfaces.txt)、[独立进程错误栈](imports.txt)。

|位置|证据|
|---|---|
|models/fusiontrack.py:12,17,27,53,98–106,322|旧名只在导入和注解。仍由原 build 创建并注册 self.backbone。第三位置仍绑定 obj_ids，view_ids 仅关键字。旧、新签名均拒绝第四个位置参数。生产 forward 委托 run_backbone。|
|models/backbone.py:125–135,143–156,165–182|有表且有 ID 时要求同设备 long[B] 及实际表范围。无 ID 时省略关键字。仅 use_checkpoint 且 level != 3 进入 use_reentrant=False。建表仍依赖 VIEW_POINT 与默认真的 USE_VIEW_EMBEDDING。|
|models/fusiontrack.py:108–124,327|从 srcs 初始化到文件末尾与 04 逐字节相同。额外尺度仅空间 PE。返回 MeMOTR 的名称解析是后续静态风险。|
|data/uav_lazy.py:44–45,396,413–414，data/utils.py:35,89–104|固定 c001 起的相机列表按训练序枚举。整理按样本依次追加 imgs 和 infos。view_id 是相机表行，独立于轨迹身份和当前循环下标。|
|train_engine_fixed.py:939–947,1053–1061，utils/view_ids.py:7–45|有梯度和 no_grad 共用 train_view_ids。逐项对照样本数、序列长度、帧索引、名称与原映射。原信息没有可独立校验的物理时间戳，同一相机内等长错帧不能靠 ID 发现。|
|submit_engine.py:125–128,266–274,700,724,739,838，data/seq_multiview_dataset.py:28–37,105–119，utils/view_ids.py:48–66|模型读取保存的训练配置，提交配置决定枚举。B 核对两端 FORWARD_VIEW_IDS、训练表、相机名和每条路径父目录。单视角缺相机证据时阻断。|
|configs/train_uav_multiview_reid.yaml:38,62，configs/submit_uav_multiview_reid.yaml:31,37|训练 4、提交 5、维度 256。复现开关 FORWARD_VIEW_IDS 默认为 false，仅测试内显式开启 B。第五相机在 B 被拒绝，没有扩表或跳过。|

从项目源码目录以相同第 03 轮原生扩展启动新进程，导入错误由旧第 12 行 BackboneWithPE 推进到第 16 行 models.REID_model。训练入口第 11 行缺 models.build_model，提交入口第 8 行缺 matplotlib，退出均为 1。上层调用仅有静态证据，未绕过构造器。实际运行的是共用生产调度、真实 Backbone、参数组装和整理函数。

## 固定条件及证据

Python 3.10.13，torch 2.6.0，torchvision 0.21.0，torch.version.cuda 12.6，OMP 2 线程。先 CPU 隐藏设备，再单张 PPU-ZW810E，进程确认 1 卡并同步。CPU 反向记录了 CUDA 初始化警告，可见设备为零，CPU 张量检查通过。eval、FP32、seed 733、AMP/TF32 关闭。无本地预训练缓存，仓库外临时新旧两份真实 ResNet50 仅改 weights=None，网络连接被禁用。真实 FrozenBatchNorm、NestedTensor、位置和视角模块。04 retry02/raw/cpu.pt 的图像、掩码、表与重建逐值相等。共享状态严格加载，266 键含表，无表只少 view_embedding.view_embedding.weight。每条反向路径复位随机状态和梯度，核验运行后状态哈希。未验证预训练、整模权重或优化器状态加载。

输入 [B,3,96,128]，B=1 全有效及带右填充，B=2 右侧和底部填充。三层步幅 8/16/32，特征 512×12×16、1024×6×8、2048×3×4，位置通道 256。掩码按最近邻逐项核验。四行表互异。数值要求有限并逐元素满足 |a-r| ≤ 1e-5 + 1e-4 |r|，相对误差分母下限 1e-12。离散量、未用行零值、梯度存在性严格判定。最大误差点与首个超差点分开记录。普通路径为同组参考，参考行差值为自比。

## T1–T4 局部实测

- T1 PASS。两种 B、有表无 ID 和无表无 ID，新旧三层输出最大差 0。无表直接传合法 ID 仍被忽略，B 调用侧要求有表。旧整模没有数值参考。
- T2 PASS。真实 collate_fn_multiview_multiclip 配合合成双样本、双视角、双帧，各图像与信息标记匹配。两种梯度上下文及两条调度中 A 为 None，B 为 [0,0] 或 [1,1]。提交组装换序和子集保持表行。CPU 18、PPU 16 个负例均在查表前按预期拒绝，含错长、标量、列向量、浮点、布尔、错设备、缺帧、缺编号、名称编号冲突、混组、缺表、模式冲突、缺元数据、第五相机和错误路径。直接负数和索引 4 仅 CPU。真实数据和引擎端到端 BLOCKED。
- T3 PASS。B=1 依次 None、0、1、0、3，B=2 测 01、10、00 和图像掩码编号同步反转。按样本、尺度直接广播表行，位置增量最大差 5.96046448e-8。特征与掩码不受编号影响。对非均匀位置上游梯度按尺度、空间、样本独立用双精度求和，表梯度最大差 0，重复行累加，未用行严格为零。
- T4 PASS。下表为 B=2。三层特征上游为 (序号 mod 17 − 8)/4096，位置为 ((序号 + 3×层号) mod 23 + 1)/1024，六项内积求和。图像梯度范数 CPU 3.159808、PPU 3.159853。42 项骨干参数均有非零有限梯度，11 项冻结参数无梯度。A 表梯度 None，B 非零 512 项、范数 66.828445。钩子记录 backward 调用区间内重新进入 Backbone，未手工调用第二次前向，保留默认提前停止。未要求重算执行所有 VE。

|设备|组|开启检查点/层级|输出/梯度最大差|掩码|初次 Backbone/VE|反向重入|结论|
|---|---|---|---|---|---|---|---|
|CPU|A|关/2|0 / 0|一致|1 / 0|0|PASS|
|CPU|A|开/2|0 / 0|一致|1 / 0|1|PASS|
|CPU|A|开/3|0 / 0|一致|1 / 0|0|PASS|
|CPU|B|关/2|0 / 0|一致|1 / 3|0|PASS|
|CPU|B|开/2|0 / 0|一致|1 / 3|1|PASS|
|CPU|B|开/3|0 / 0|一致|1 / 3|0|PASS|
|PPU|A|关/2|0 / 0|一致|1 / 0|0|PASS|
|PPU|A|开/2|0 / 0|一致|1 / 0|1|PASS|
|PPU|A|开/3|0 / 0|一致|1 / 0|0|PASS|
|PPU|B|关/2|0 / 0|一致|1 / 3|0|PASS|
|PPU|B|开/2|0 / 0|一致|1 / 3|1|PASS|
|PPU|B|开/3|0 / 0|一致|1 / 3|0|PASS|

另测 B=1 两组、重复编号 00、输入不求导仅参数求导、no_grad，均通过各自对照。仅参数求导时仍观测到重算。no_grad 只验证传参与输出。每设备 27 条调度，均无参数更新。

## T5 和跨设备独立失败

|比较|每组超差|解释|
|---|---|---|
|CPU 默认 B=2 对逐张|0/196608、147/98304、168/49152|FAIL。各层最大差 0、1.48773193e-4、4.00543213e-4，合计 315/344064，重现 04|
|CPU 关闭 MKLDNN|0|PASS，仅定位后端相关性|
|单卡默认 B=2 对逐张|0|PASS，最大差 0|
|PPU 对 CPU 普通路径|特征 554/344064，位置 2646/129024|FAIL。特征最大差 5.18798828e-4，位置约 0.20057。掩码完全一致|
|跨设备反向|图像 12223/73728，骨干参数 6470318/23232512|FAIL。最大差分别 1.31128356e-4、0.0778693。B 表梯度完全一致|

两组跨设备标量也超差，A 差 0.538513，B 差 0.538574。跨设备 107 项共 12971484 个元素超差。按原掩码拆分，位置超差 2016、504、126 项全部落在填充区，有效区最大差 4.77e-7。特征有 405 项超差在有效区。models/position_embedding.py:24–39 在全填充行列可能以 1e-6 为分母生成大相位，后端舍入或三角函数差异是待验证假设。不能据此解释全部梯度差异，也未删去填充位置。下游传播影响尚未知。

## 复跑、失败与原始归档

从仓库根目录执行，需有 04 Git 历史和已挂载持久卷。脚本拒绝覆盖。单独运行可在目录参数后加 cpu 或 ppu。按调度指定 PPU_SLOT。

```bash
python -B recovery/backbone/interfaces05.py
R=/fusiontrackdata/results/05_backbone_view_checkpoint/$(date -u +%Y%m%dT%H%M%SZ)
PPU_SLOT=0 bash recovery/backbone/run05.sh "$R"
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 python -B recovery/backbone/metrics05.py "$R"
export R
bash experiments/05/regions.sh
```

本轮 CPU 退出 1，PPU 退出 0，合并脚本及跨设备比较分别退出 1。分行运行，保留失败。区域脚本需先 export R 并指向含 cpu、ppu 的目录。原始根目录 /fusiontrackdata/results/05_backbone_view_checkpoint/20261227T052803Z/。trial 和 device_trial 为初测，final 为最终代码增加整理后检查点覆盖的复测。steps 保存命令、起止、目录、退出、输出与栈。patches 保存逐提交差异。final 各设备的 inputs.pt、pool.pt 和 refs.json 保存共享状态、随机状态、输入、上游、输出与梯度的去重索引。已回读全部张量引用和内容哈希。两次 CPU 同样失败。无阈值调整或额外安装。

[CPU 日志](cpu.log) · [PPU 日志](ppu.log) · [CPU 指标](cpu_metrics.json) · [PPU 指标](ppu_metrics.json) · [跨设备](cross.json) · [区域拆分](regions.txt) · [CPU 重算](cpu_events.json) · [PPU 重算](ppu_events.json) · [CPU 梯度](cpu_grads.json) · [PPU 梯度](ppu_grads.json) · [CPU 负例](cpu_negative.json) · [PPU 负例](ppu_negative.json) · [共享状态](cpu_state.json)

[独立测试](../../recovery/backbone/stage05.py) 第 41–111 行构造，140–175 行钩子与形状，210–241 行回归和公式，242–296 行反向，297–380 行跨批与调用侧。后续只建议讨论先定位跨设备差异还是限定单设备开展独立 Encoder 接口验证，详见[交接稿](../../discussions/06.md)。未启动下一轮。
