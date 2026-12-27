# FusionTrack 源码溯源与 FFN 恢复验证 ｜ 2026-12-27

**阶段结论**　已恢复一个有上游依据的兼容模块 FFN。独立测试和真实 QueryUpdater 推理分支的局部反向计算均在 CPU 与单张 PPU 上通过。完整跟踪器仍不能构建。本次无训练、无数据下载、无算子编译、未更改代理或软件环境。

## 1　官方发布核查（已验证）

- [官方仓库](https://github.com/acs-coder/FusionTrack) 的 Git 远程和 GitHub API 均只列出 main，HEAD 为 733e87c27cfccea2d03f60cb8f3fb93c687ebaa7。无标签，[Releases](https://github.com/acs-coder/FusionTrack/releases) 为空。证据见 refs.txt、branches.json、tags.json、releases.json。
- 遍历全部 5 个可达提交的文件树，未找到本次关注的缺失文件历史版本，删除记录为零（deleted.txt 因此为空）。未见 .pth、.pt、.safetensors 权重，README 未给出论文权重地址。见 all_trees.txt、history.txt。该结论不能覆盖未公开或已不可达的提交。
- [Issue #2](https://github.com/acs-coder/FusionTrack/issues/2) 仍开放，最后更新 2026-12-20 02:49:09 UTC。提问者列出 ops、ffn.py、REID_model.py 缺失并询问训练时长。评论数为零，没有作者回复可引用。见 2.json、comments.json 和 issues.json。
- 检索作者公开仓库、GitHub 仓库名与描述（FusionTrack UAV）、公开网页及 [Hugging Face 模型检索](https://huggingface.co/api/models?search=FusionTrack)，未找到其他可确认的作者完整发布版本或论文权重。见 author.json、search.json、hf.json。[数据集](https://huggingface.co/datasets/seanlxh123/FusionTrack) 不等于模型发布。其他名字或未被索引的资源仍待验证。

## 2　上游关系

独立克隆 [MCG-NJU/MeMOTR](https://github.com/MCG-NJU/MeMOTR/tree/eb7a177b9cbcb89742ec69b2545ab3af2ea31a80) 至 /root/work/MeMOTR，固定比对版本 eb7a177b9cbcb89742ec69b2545ab3af2ea31a80。下文 F 指复现副本 FusionTrack_code，M 指 MeMOTR 根目录。

**已验证**　[恢复前逐文件比对表](comparison.csv) 记录函数签名、self 赋值属性差异和 AST 匹配率。Python ast.dump 不包含行号和注释，完全相同按整棵树比较。非完全匹配值来自 difflib.SequenceMatcher 对缩进 AST 行的匹配比例，仅作定位，不能解释为代码复用比例。两组异名映射为 fusiontrack.py 对 memotr.py、train_engine_fixed.py 对 train_engine.py。属性名包含普通变量，不等于 state_dict。

| 模块 | 比对及张量契约 |
|---|---|
| models/query_updater.py | 两侧 AST 相同。19–51 行构造两份 FFN，72–82 行从轨迹列表选择并更新，103–144 行将历史及当前特征构成 [1,N,256] 注意力输入，取回 [N,256] 后依次过 memory_ffn、query_feat_ffn，DAB 分支写回正样本。 |
| models/deformable_encoder.py | AST 相同。32–50、65–71、99–121 行，展平源特征 [B,S,C] 加位置编码，参考点配合空间形状和层起点作 self_attn，输出同形。 |
| models/deformable_decoder.py | AST 相同。46–47、157–159、200–207、265–309 行，查询 [B,Q,C] 对源特征交叉注意力，层输出 [B,Q,C]，多层中间结果沿层维堆叠。 |
| models/deformable_transformer.py 等 | Transformer、MLP、位置编码、TrackInstances、utils/box_ops.py 等 AST 相同。criterion.py 96.88%，matcher.py 99.87%，runtime_tracker.py 84.06%。 |
| F models/fusiontrack.py 对 M models/memotr.py | AST 行匹配 97.56%。两者构造都有 backbone、transformer、query_updater，F:27–38 增加 query_reid 与 reid。M:97 forward(frame,tracks)，F:99 加 obj_ids=None。F:180–206 预期 pred_logits [B,Q,K]、pred_bboxes [B,Q,4]、outputs [B,Q,C]。Q 含检测和轨迹查询。F:291–298 和 M:280–287 均转调 query_updater。|
| 训练、推理、数据 | 对应比率 26.96%、53.19%、data/utils.py 19.59%。F data/utils.py:35 有多视角多片段聚合，不能用上游单视角流程覆盖。|

**合理推测**　大量相同 AST、相同注册字段和调用链、F:166–179 的 memotr 可视化路径及 F:328 残留 MeMOTR 名称支持复用 MeMOTR 实现的判断。无法确定作者实际采用的精确上游提交或全部中间修改。

**权重**　两侧源码共有 backbone、transformer、query_updater、class_embed、bbox_embed 等命名，F:56 增加 query_reid。预计整模键含 query_updater.memory_ffn.* 和 query_updater.query_feat_ffn.*。实际验证了更新器下两个前缀的 12 个参数及独立 FFN 的严格加载。没有官方检查点，整模键、前缀、维度和权重数值兼容性均未验证。

## 3　缺失模块恢复分级

| 级别 | 文件 | 判断与范围 |
|---|---|---|
| A 官方可恢复 | 无 | 现有公开历史未发现对应文件。 |
| B 有充分兼容依据 | models/ffn.py | 已原样引入并完成双设备测试。 |
| B 仅静态接口 | models/ops/ | M 有 14 个文件，见 ops_files.txt。相同的调用方传 d_model、n_levels、n_heads、n_points、sigmoid_attn、可选 visualize，匹配 M models/ops/modules/ms_deform_attn.py:37,88–130。输入查询 [B,Q,C]、参考点 [B,Q,L,2或4]、源 [B,S,C]，返回 [B,Q,C]。63–66 行注册 sampling_offsets、attention_weights、value_proj、output_proj。未复制、未编译，设备可用性未知。 |
| B 仅导入接口 | data/seq_dataset.py | M:10–50 提供 SeqDataset(seq_dir) 和单视角逐帧返回。F submit_engine.py:25–26,62 导入该名但实际使用 SeqMultiViewDataset。不能据此替换多视角加载器。 |
| C 需适配 | models/memotr.py、models/__init__.py | M 工厂第 5–15 行构造 MeMOTR。F train_engine_fixed.py:10,22 需要 build_model 和 FusionTrack；F fusiontrack.py:328 调用未定义 MeMOTR，且训练第 951、1069 行传 view_ids，与 forward 不符。 |
| C 需适配 | data/__init__.py | M:19–59 依赖未发布在 F 的数据模块，无 UAV_V，build_dataloader 不接受 F train_engine_fixed.py:396–400 所传 config。F data/uav_lazy.py:476–488 仅提供训练候选。 |
| C 需适配 | eval_engine.py | M:12,66–108 的 evaluate(config) 调单检查点 --submit-model 和 TrackEval，F main.py:29–32 采用双检查点。多视角指标协议未确认。 |
| D 暂无可靠来源 | models/REID_model.py、models/simple_reid_model.py、utils/reid_pool_saver.py | F fusiontrack.py:16–18,326 要求 build 和 build_transformer。现有 reid_model_reversible_mlp.py:433 的 build_reversible_reid 不构成等价证据。另见 train_engine_fixed.py:14、submit_engine.py:32。 |
| D 来源未定 | utils/zone_intra.py、config | trajectory_fusion.py:5、gen_res.py:7 的辅助依赖未找到可靠对应，是否为作者独有、是否位于主路径待核实。 |

## 4　恢复与许可证

[上游 FFN](https://github.com/MCG-NJU/MeMOTR/blob/eb7a177b9cbcb89742ec69b2545ab3af2ea31a80/models/ffn.py) 最近修改提交 b1095a3cd46958992eda6a7cbff4538fd35ee09a。第 5–25 行按 d_model、d_ffn、dropout 构造 Linear → ReLU → Dropout → Linear → Dropout，加输入残差后 LayerNorm。原文件逐字节复制，cmp 相同，见 sha256.txt。保留 Ruopeng Gao 原文件头及 [MIT 全文](https://github.com/MCG-NJU/MeMOTR/blob/eb7a177b9cbcb89742ec69b2545ab3af2ea31a80/LICENSE)，权利声明为 2023 Multimedia Computing Group, Nanjing University。M models/ops/src/vision.cpp:1–9 另有 Apache-2.0 声明，Python 封装另列 MOTR、Deformable DETR 和 DETR 来源。未来引入需逐文件保留。F 基线未发现独立 LICENSE，上游 MIT 不自动覆盖整个项目。

## 5　实测与复跑

配置 configs/train_uav_multiview_reid.yaml:62–63,75–77,149，256 → 2048 → 256，dropout=0，DAB 开启。以下在独立副本根目录执行。compare.py 在恢复前运行，恢复后重跑会新增 FFN 匹配。

```bash
cd /root/work/FusionTrack_reproduction
python -B recovery/compare.py /root/work/MeMOTR
export OMP_NUM_THREADS=2
CUDA_VISIBLE_DEVICES=0 python -Bu recovery/test_ffn.py cpu
CUDA_VISIBLE_DEVICES=0 python -Bu recovery/test_ffn.py cuda:0
OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=0 python -Bu recovery/parity.py /root/work/MeMOTR
```

| 测试 | CPU | 单卡 cuda:0，设备自报 PPU-ZW810E |
|---|---|---|
| FFN 输入输出 [14,256] | 通过，输入梯度范数 0.017013 | 通过，0.016998 |
| FFN 输入输出 [1,14,256] | 通过，0.016995 | 通过，0.016454 |
| QueryUpdater 两个钩子 | 各一次，旧轨迹输入梯度范数 0.014685 | 各一次，0.014224 |

PyTorch 2.6.0、torchvision 0.21.0。随机种子 733，FP32 合成轨迹，不依赖图像或伪造模块。使用原始 build、TrackInstances、QueryUpdater.forward，eval 分支保留自动求导，10 条旧轨迹加 4 条新轨迹。两处钩子输入输出和最终 query_embed 为 [14,256]。反向测试只对前 10 条输出作随机加权均值，故日志末项 [10,256] 为损失切片。独立 FFN 全部 6 个参数及更新器两处 FFN 共 12 个参数梯度和所测输入梯度均非零且有限。未测试轨迹训练增强、完整网络或训练收敛。见 [CPU](cpu.log)、[PPU](cuda.log)。

[同权重同输入对照](parity.log) 用上游 CPU FFN 随机初始化状态严格加载至恢复版 PPU。linear1.weight [2048,256]、linear1.bias [2048]、linear2.weight [256,2048]、linear2.bias 及 norm.weight、norm.bias [256] 全部匹配。输出最大绝对差 2.3842e-6，输入梯度最大绝对差 6.403e-10，各参数梯度最大绝对差不超过 6.52e-9。仅报告本次观测，未设整网数值验收阈值。

## 6　Git 记录与边界

原仓库 /root/work/FusionTrack 未写入，前后状态均只有既有未跟踪 dataset_audit_report.md。使用 git clone --no-local 建立独立副本，分支 reproduction/p1。仅新增以下 6 个文件，项目运行源码只新增 FFN。完整 [Git diff](changes.patch) 由 git diff --binary 733e87c HEAD 生成，通过 git diff --check 与 git apply --reverse --check。

```text
6538d0d P1: exercise both QueryUpdater FFNs and compare upstream CPU with single PPU
c857492 P1: restore unmodified FFN from MCG-NJU/MeMOTR eb7a177 with MIT notice
efd9135 P0: compare ASTs and interfaces with MCG-NJU/MeMOTR eb7a177
 FusionTrack_code/models/ffn.py | 25 +++++++++++++++
 recovery/MeMOTR.LICENSE        | 21 ++++++++++++
 recovery/SOURCE.md             |  4 +++
 recovery/compare.py            | 16 ++++++++++
 recovery/parity.py             | 25 +++++++++++++++
 recovery/test_ffn.py           | 72 ++++++++++++++++++++++++++++++++++++++++++
 6 files changed, 163 insertions(+)
```

## 7　仍有阻塞与下一阶段建议

main.py:115–117 模式分派前无条件导入三个引擎，工厂、ReID、评估与辅助依赖仍缺失。训练配置第 16 行 Fasle、路径占位符及视角参数仍待整理。下一阶段建议先向作者核实 ReID、检查点和多视角评估协议，再单独审查 ops 的扩展接口与 PPU 构建兼容性。之后分开验证模型工厂、数据工厂和双权重加载。本阶段到此停止。
