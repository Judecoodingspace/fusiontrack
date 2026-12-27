# 04｜FusionTrack Backbone 接口与多视角编码有效性

2026-12-27，实验代码提交 `e390643b4a31ddd92cf1b24607e7c1cf760bc6d1`，分支 reproduction/p1。实验起点与远程 main 均为 `d4e35bb920e3030bed20ddf4a3f330c905c5f174`，包含第 03 轮 `b5e567ac91e6f7c86c78d0578bbfb599d2d06534`。持久卷目录为 `/fusiontrackdata/results/04_backbone_view_embedding/20261227T032901Z/`，有效测试在 retry02/，首次失败记录留在上层。

## 1　结论与边界

真实 Backbone 的三个尺度均能正确叠加可学习视角编码，梯度归约正确。当前训练、推理调用链无法证明视角编码生效，且存在明确的接口断点。不能从局部数学正确推断模型能运行或跨视角关联会改善。没有构建完整模型，没有修改生产源码、ReID、数据工厂或模型工厂，没有下载数据和权重，没有训练或更新参数。

两个失败需分别保留。默认 CPU 的批量特征与单张特征有小部分超差。错误长度的 view_ids 在单例维度上可能静默广播，导致身份映射错误或特征与位置批次维度分裂。前者与 CPU 后端有关，后者可在真实接口上稳定复现。

## 2　来源、调用路径及构造契约

对照 [MeMOTR 固定版本](https://github.com/MCG-NJU/MeMOTR/tree/eb7a177b9cbcb89742ec69b2545ab3af2ea31a80)，本地上游工作区干净。下表 M 路径相对上游，F 路径相对 FusionTrack_code。[源码哈希、AST 签名及调用行](interfaces.txt) 可逐项核对。

| 接口 | M models/backbone.py | F models/backbone.py |
|---|---|---|
| 主干 | 55–98，ResNet50 读取 layer2/3/4 | 54–97，同样三层，89–97 用最近邻插值缩放 mask |
| FrozenBatchNorm2d | 16–52，四个缓冲区 | 14–51，weight、bias、running_mean、running_var，44–47 显式移到输入设备 |
| 包装器构造 | 101–112，BackboneWithPE(backbone,position_embedding) | 100–112，BackboneWithPEVE 增加可选 view_embedding=None；已实际用两个参数实例化 |
| forward | 114–125，只有 ntensor | 114–144，另接可选 view_ids；135–140 两项均非空才加 VE |
| 输出顺序 | 按主干键排序，先 features 后 pos_embeds | 124–144，同序两个列表，各 3 项 |
| 元数据 | 76–87、127–131 | 75–87、146–150；两者 strides=[8,16,32]，num_channels 和 n_inter_channels()=[512,1024,2048]，n_inter_layers()=3 |
| build(config) | 134–137，返回 BackboneWithPE | 153–162，VIEW_POINT 非空且 USE_VIEW_EMBEDDING 默认真时构造 VE，返回 BackboneWithPEVE |

**构造兼容范围**　旧式两个参数和单参数 forward 可用。按类名直接导入不兼容。开启 VE 多出参数键，不能直接严格加载无 VE 的整份上游状态。实际仅对共享键严格加载、逐项核验。

F models/position_embedding.py:21–46 对有效像素累积 x/y 坐标，归一化，正余弦交错后按 y、x 拼接，温度 20，尺度 2π。F models/view_embedding.py:10–20,22–34,37–43 用 nn.Embedding 初始化标准差 0.02，按 ID 表查找并展开到 [B,256,H,W]。这是每个视角一条可学习向量，在空间上广播，包括 padding 位置。它与对象 track_id 无关。

## 3　实验设置与共享状态

Python 3.10.13，torch 2.6.0，torchvision 0.21.0，torch.version.cuda 12.6。导入 torch 前设置 CUDA_VISIBLE_DEVICES=0，各进程检查仅见 1 张 PPU-ZW810E。CPU 先运行，危险输入仅在独立 CPU 进程运行，最后单张 cuda:0。两端 seed=733、FP32、eval、AMP 和 TF32 关闭，OMP_NUM_THREADS=2。

默认 ResNet50 缓存不存在，两个上游的真实构造调用仅在仓库外临时副本将 weights 改为 None，见 [M 差异](up04.diff) 和 [F 差异](ft04.diff)。使用真实 FrozenBatchNorm、PositionEmbeddingSine 和 NestedTensor，检查两侧 NestedTensor AST 相等后共用 F 类型。随机初始化不代表预训练精度。屏蔽外部网络连接，未保存模型权重。

F 开启 VE 的状态为共享参数来源，M 和 F 关闭组均严格加载剔除 VE 键后的状态。检查真实主干模块排列、参数/缓冲区键、shape、dtype、requires_grad、逐值相等。两组无 VE 均为 53 个参数张量、23,454,912 个标量和 212 个缓冲区。开启组为 54 个参数张量、23,455,936 个标量，缓冲区相同。新增唯一键 view_embedding.view_embedding.weight，形状 [4,256]。[CPU 状态](cpu_state.json) · [PPU 状态](ppu_state.json)。

真实输入 [B,3,96,128]，B=1 或 2。第一张右侧 32 列、第二张底部 32 行为 padding，像素置零。三个尺度的特征分别为 [B,512,12,16]、[B,1024,6,8]、[B,2048,3,4]，位置通道均为 256，掩码为 [B,H,W] bool。逐层对照形状、顺序、设备、类型及掩码离散采样，全部符合预期。

## 4　数值对照

浮点输入和计算为 FP32，误差统计转 double。逐元素判据为 |实际−参考| ≤ 1e-5 + 1e-4 × |参考|，离散信息严格相等。最大相对误差展示使用 max(|参考|,1e-12) 作为分母，未调整验收阈值。下表为各组最大绝对误差。

| 对照 | CPU | PPU | 判定 |
|---|---:|---:|---|
| M 与 F 关闭、开启未传 ID、关闭仍传合法 ID，B=1/2 | 0 | 0 | PASS |
| F(0)=F(1)、两者 mask、P(i)−P(None)=E[i]、P(0)−P(1)=E[0]−E[1] | 1.08034e-7 | 1.08034e-7 | PASS |
| 同图同实例重复 ID 0 | 0 | 0 | PASS |
| 批量位置增量与对应表行 | 5.96047e-8 | 5.96047e-8 | PASS |
| 批量与逐张的图像特征 | 4.00544e-4 | 0 | CPU FAIL，PPU PASS |
| 分尺度与合计的嵌入梯度 | 0 | 0 | PASS |

每设备有 173 条对照记录，包含最大、平均绝对误差，最大相对误差，最大绝对差位置及两侧数值，超差数、元素总数和 NaN/Inf 计数。均无 NaN/Inf。详见 [CPU 指标](cpu_metrics.json)、[PPU 指标](ppu_metrics.json)、[CPU 日志](cpu.log)、[PPU 日志](ppu.log)。最大绝对差位置不一定就是超差位置，逐元素判据依赖参考值大小。

直接取嵌入参数快照，在 CPU 独立索引和空间广播作为参考，没有再次调用 VE 生成期望值。记录实际模块只读钩子，每个设备 33 次。启用并传合法 ID 时每次主干调用发生 3 次 VE 调用，缺 ID 或关闭时 0 次。[CPU 钩子](cpu_hooks.json) · [PPU 钩子](ppu_hooks.json)。

## 5　批次、异常与失败对照

B=2 的 [0,1]、[1,0]、[0,0] 分别与两张不同图片独立执行对照。位置编码与 mask 在两端均通过，PPU 图像特征完全相同。CPU 每组图像特征 344,064 个元素中 315 个超差，按尺度分别为 0、147、168。相同输入下关掉 VE 仍得到相同误差，CPU 独立进程内临时关闭 MKLDNN 后变为 0。该结果支持与批量计算后端路径有关的推断，未定位具体卷积内核；不改变默认 CPU 的 FAIL 判定。[对照结果](control.json) · [回读验证](verify_raw.log)。

| 输入 | 实测行为 | 接口判定 |
|---|---|---|
| B=1 [0]、[1] 和重复 [0]，省略 ID | 合法时按表查找，省略时不叠加 | PASS |
| B=2 [0] | 两设备均接受，与 [0,0] 完全相同；对比 [0,1] 最大位置差约 0.076775 | FAIL，静默广播 |
| [B=1 传两个 ID](extra.log) | 图像与 mask 保留 B=1，位置变成 B=2，三个尺度都发生 | FAIL |
| [负数](negative.log)、[上界 4](upper.log) | CPU Embedding 抛 IndexError | PASS，拒绝 |
| [浮点 ID](float.log) | CPU Embedding 抛 RuntimeError | PASS，拒绝 |
| [B=2 三个 ID](length.log) | CPU 直到位置相加才因形状冲突报错 | 拒绝，但缺少入口检查 |

测试异常时捕获并保留真实栈，异常子进程退出 0 表示记录完成，不代表接口均合格。B=2 只有一个 ID 若全批同视角可能恰好正确。混合视角下第二个样本可被静默写错。不能据此断言原训练数据一定发生混合。

## 6　梯度验收

固定上游梯度按扁平下标和尺度 j 取 ((index+3j) mod 23 + 1)/1024，非均匀且可精确表示。对每尺度单独反传及三尺度一起反传，分别清空梯度。理论值由 CPU 双精度按视角、样本、尺度和所有空间位置求和后转 FP32，覆盖包括 padding 的全部位置。两设备各 8,192 个梯度元素，无超差，均有限。

- [0,1] 时行范数约 [47.254879,47.254810,0,0]，前两行各 256 个非零元素。
- [0,0] 时约 [94.502396,0,0,0]。读回原始张量确认行 0 等于前一例两行之和，逐层梯度之和等于总梯度。
- VE 开启但缺 ID 时参数存在，grad 为 None，位置输出没有参数梯度图。VE 关闭时该参数不存在。两者均不同于参与反向但未使用的行梯度为零。

[CPU 梯度](cpu_grads.json) · [PPU 梯度](ppu_grads.json)。

## 7　训练和推理传递链

**已核实源码事实**

1. data/uav_lazy.py:44–45,396–417 将 c001、c002 等按枚举从 0 编号，把 view_id 写入每帧 infos；247–261 给目标 track_id 加场景偏移。两类编号语义不同。
2. data/utils.py:74–106 按 clip 和 view 分组追加每个样本，119–120 给 UAV_V 选择该整理函数。train_engine_fixed.py:933–951,1057–1069 两条路径都组装全批图像，却仅从 infos[0][frame_idx] 读当前帧第一个样本的编号，构造长度 1 的 long 张量；缺键回退到 view_idx。训练 YAML 第 33 行 B=1，代码第 944 行也说明该假设。作者是否有意支持混合视角批次未知。
3. models/fusiontrack.py:12,28 的 BackboneWithPE 除显式导入外只用于类型注解，没有用它实例化。显式导入本身会失败。17、323 行预定调用真实 models/backbone.py:153–162 的 build，已独立运行并返回 BackboneWithPEVE。train_engine_fixed.py:10,382 的包级 build_model 仍缺入口，不能认定整模工厂运行成功。
4. models/fusiontrack.py:99 仅接收 frame、tracks、obj_ids。105 行 checkpoint 和 107 行普通分支均只给 Backbone 传 frame。训练传 view_ids 将与签名冲突。109–125 行额外尺度来自投影和插值 mask，第 123 行只调用 position_embedding，没有再加 VE。此为源码判断，未运行整模。
5. submit_engine.py:123,267 两处均不传 view_ids。693、717 行按保存的训练配置构建模型，732 行按提交配置列出相机。训练 YAML 第 38、62、64 行为 4、256、4；提交 YAML 第 31、37、39 行为 5、256、4。若后续直接用 c005 的索引 4 查训练四行表就越界。当前未传 ID，未观察到真实推理越界。
6. [实际导入栈](chain.log) 首先阻塞于 models/fusiontrack.py:12。若该项解决且算子扩展已加载，16、18 行仍要求缺失的 REID_model，326 行还要调用其 build，328 行残留未定义 MeMOTR。没有通过伪造依赖逐一触发这些后续问题。

## 8　执行记录和复跑

初次运行统计参数量误遍历字典键，CPU 和 PPU 在进入有效对照前抛 AttributeError，见 [首次 CPU](initial_cpu.log)、[首次 PPU](initial_ppu.log)、[首次记录](initial_suite.log)。只修正测试脚本并增加构造和调用记录，单独在 retry02 重跑。有效套件 [退出码](suite.log) 为 CPU 2、PPU 0、原始导入 1，汇总脚本状态 1。对照与回读另行执行通过。首轮和复跑日志均保留。临时源码差异及原始输入输出、上游梯度保存在持久卷，公开证据只含脱敏日志和统计。

在本仓库根目录、已挂载持久卷及已有指定上游副本时执行以下命令。

```bash
M=/root/work/MeMOTR bash recovery/backbone/replay.sh
```

脚本按 CPU、隔离异常、导入诊断、单卡 PPU 顺序运行，再做 CPU 后端对照和持久卷回读。默认 CPU 超差时保留非零退出码。未设置训练或自动修复。

## 9　下一步讨论，尚未实施

建议先将类型依赖和真实构造路径分别测试，明确相机编号必须是长度 B 的逐样本整型向量并检查范围，再验证训练、推理、checkpoint 传参一致。第四层是否叠加 VE、第五视角应如何编码，需作者说明或权重证据后再决定。避免给新视角随意重用已有表行。继续保留当前失败作为回归用例。本轮没有进入第 05 阶段。
