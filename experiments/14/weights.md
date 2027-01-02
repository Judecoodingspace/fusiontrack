# 来源与加载契约 · 2027-01-02 UTC

## 范围与证据等级

[接口摘要](public.json)为当日 GitHub API、Hugging Face API、Google Drive 预览页实查。甲为原项目明确链接且预览返回文件名，乙为源码或论文明确指向初始化，丙为产物名示例，均不代表文件已取得。所有候选的训练 epoch、配对版本、完整公开 SHA-256、文件实际字节数、可下载性、内部键及再分发许可均未知，除下列明确标注外不作推断。仅引用，不分发。未遇指向 FusionTrack 作者成品的可验证失效链接。

- [论文 v2](https://arxiv.org/html/2505.18727v2)摘要项目页 aircas501/FusionTrack 实测 200 最终为 [acs-coder/FusionTrack](https://github.com/acs-coder/FusionTrack)。正文实现细节说明 COCO 的 DAB-Deformable-DETR 初始化，附录压力测试提到同一检查点。标注阶段的 ByteTrack 与跟踪器权重用途不同。HTML 正文、附录与项目链接中未定位成品下载，独立补充包未知。
- 作者仓库 main 733e87c27cfccea2d03f60cb8f3fb93c687ebaa7。核对五次提交、路径历史、当前跟踪文本 LFS 指针、根说明及[代码说明 107–147](https://github.com/acs-coder/FusionTrack/blob/733e87c27cfccea2d03f60cb8f3fb93c687ebaa7/FusionTrack_code/README.md#L107-L147)，1 分支、0 标签、0 Release、0 PR，3 个 [Issues](https://github.com/acs-coder/FusionTrack/issues)，均无评论，[#2](https://github.com/acs-coder/FusionTrack/issues/2) 提缺模块。未见权重发布或附件。训练 YAML 19–20 为占位路径，提交 YAML 21–22 为 model_checkpoint.pth、reid_checkpoint.pth（丙，UAV_V 主模型及独立身份模型），不能视为配对事实。官方根目录未见 LICENSE。
- 数据线索 [FusionTrack](https://huggingface.co/datasets/seanlxh123/FusionTrack) 根含 images、labels 和说明等；模型搜索 FusionTrack 与按作者 seanlxh123 查询均为零，平台账号与正式权重发布关系未证实。没有穷举私人或未索引站点。
- 本地两仓、相邻 MeMOTR、torch/hub/checkpoints 缓存及卷 models、checkpoints 未找到对应候选（后三目录不存在）。卷 results 按 pt/pth/bin/ckpt/safetensors/onnx/pkl/tar/npz 限定共 95 个，6,239,287,536 字节。[相对路径及大小](inventory.csv)归入 03–06 实验，含 shared.pt 等，未见可信训练成品来源，未打开内容。13 的清单为初始化指纹，历史大张量不作为证据。

## 上游目录

[MCG-NJU 固定说明 97、120、132、142–171](https://github.com/MCG-NJU/MeMOTR/blob/eb7a177b9cbcb89742ec69b2545ab3af2ea31a80/README.md#L97)及[配置](configs.json)。下表均甲级，链接为官方说明中的预览。数字为预览 HTML 唯一的引号内 8–11 位数字，疑似字节数，非实测或已证实大小。上游代码 MIT，权重和数据许可另核。

|模型/数据|预览文件|页面数字|适用范围和风险|
|---|---|---:|---|
|DAB 单视角 DanceTrack|[memotr_dancetrack.pth](https://drive.google.com/file/d/1_Xh-TDwwDIeacVEywwlYNvyRmhTKB5K2/view?usp=sharing)|603483542|首查，一类、人群运动，与航拍尺度不同|
|DAB MOT17|[memotr_mot17.pth](https://drive.google.com/file/d/1MPZJfP91Pb1ThnX5dvxZ7tcjDH8t9hew/view?usp=drive_link)|603483542|一类备选，训练数据组合待核|
|DAB SportsMOT|[memotr_sportsmot.pth](https://drive.google.com/file/d/1sZkOi9r5WXk7uopUXQoF0H0t9o5VjUmw/view?usp=drive_link)|603494516|一类，运动场域差异|
|常规 Deformable DETR 跟踪 DanceTrack|[memotr_d_detr_dancetrack.pth](https://drive.google.com/file/d/1B72E6PGhJmtsx5BsEisJ8vXHXvBK1nTD/view?usp=drive_link)|513783706|非 DAB，查询接口不同|
|同上 SportsMOT|[memotr_d_detr_sportsmot.pth](https://drive.google.com/file/d/14aKtLV5t09LrfegP7yiJk2zgb3bvaOND/view?usp=drive_link)|513794528|同上|
|DAB BDD100K|[memotr_bdd100k.pth](https://drive.google.com/file/d/1vmDme7ANVOjwLrvBJasLHJ2EBEoinA-t/view?usp=drive_link)|603623604|8 类，分类语义冲突|
|DAB-Deformable-DETR R50 COCO|[dab_deformable_detr.pth](https://drive.google.com/file/d/17FxIGgIZJih8LWkGdlIOe9ZpVZ9IRxSj/view?usp=sharing)|567943663|检测初始化，不能恢复轨迹更新器|

乙级补充：常规 deformable_detr.pth 见上游非 DAB 配置，具体来源版本和数据未知，不优先。生产 backbone.py:70 指向 [torchvision ResNet50 DEFAULT](https://github.com/pytorch/vision/blob/v0.21.0/torchvision/models/resnet.py#L376)，ImageNet1K V2，resnet50-11ad3fa6.pth，只有哈希前缀线索，仅骨干。13 离线副本未用。两者均未请求二进制。

[模块语法树指纹](ast.csv)实比 Python 3.10 的 ast.dump，主干不同，Encoder、Decoder、Transformer、QueryUpdater 四文件一致。上游 [memotr.py:55–62、291–299](https://github.com/MCG-NJU/MeMOTR/blob/eb7a177b9cbcb89742ec69b2545ab3af2ea31a80/models/memotr.py#L55) 与本地同类查询/头。一类 DAB 组可优先比较查询、锚、头、更新器、四尺度投影和注意力。配置对应 256/2048、4 尺度、8 头、6+6 层和 300 查询仍不足以证明文件键一致。上游没有本副本四行视角表的恢复证据，亦无法提供配对可逆身份模型。若得到自然非空，只支持迁移条件下接口验证。

## 权重加载路径（静态，行号相对 FusionTrack_code）

1. [train_engine_fixed.py](../../FusionTrack_code/train_engine_fixed.py) 385–392 仅无有效 RESUME1 且 PRETRAINED_MODEL 非空时初始化。当前训练 YAML 79 为空。 [models/utils.py](../../FusionTrack_code/models/utils.py) 155–233 取 model，分类同名异形按目标 1/2/3 类切源行 1 起，8 类保留初始化。异名 query_embed、tgt_embed → det_query_embed，refpoint_embed → det_anchor，形状不合回填当前值。backbone 与 input_proj 分别按固定偏移 15、10 改名。缺键补本机状态后 strict=False；同名非分类错形状仅打印，仍可能抛错。补齐可能让未训练的另一别名覆盖已映射值。
2. 同引擎 589–601、763–785 和 utils:13–112。保存时 get_model 按分布式解包，主进程写 model、optimizer、scheduler、states。主模型可带优化器与调度器，独立身份分支限多视角且训练启用，后两训练组件为 None。恢复时读 RESUME1，按 RESUME_SCHEDULER 决定恢复组件或推进调度；RESUME2 再更新同一 train_states，混用不同轮次会有覆盖风险。优化器/调度错误可仅警告，states.update 不同。CPU 映射读取后模型写入受主进程条件控制，未实测分布式同步。
3. [提交引擎](../../FusionTrack_code/submit_engine.py) 700–750 读 SUBMIT_DIR/train/config.yaml 构造主模型，目录拼 SUBMIT_MODEL1。多视角分支以提交 config 构造独立 ReID 读 SUBMIT_MODEL2。须有同阶段、同类别与视角映射及结构记录，代码未证明配对。见[10 轮](../10/report.md)的严格加载失败。两份状态不可互换，内部 query_reid 缺失或额外键也需另审。
4. utils:31–94 默认 strict=False，无通用 module. 剥离；缺键、多键警告可返回。显式 strict=True 通常报错，但捕获含 size mismatch 的 RuntimeError 后只保留同名同形，再宽松加载，成功提示的分母是源键数。即使分类、回归两套路径或查询全未匹配也可能继续使用初始化值。反例为 strict=True 仅缺键、无尺寸冲突时异常仍会上抛。未来必须在新实例逐键核实加载后指纹、别名与未恢复名单，不可沿用部分写入的失败实例。当前未试载。

## 注册和兼容性

[13 清单](../13/state.json)逐键与 [CPU 注册表](registry.json)核对形状类型。表值为种类、同一对象首路径、元素数。425 参数路径→389 对象；212 持久缓冲区含冻结归一化量，共106240元素。参数50357902，det_anchor 300×4，det_query_embed 300×256，VE 4×256，四投影16键，内部 query_reid 无键。[模块覆盖](modules.csv)是自比。fusiontrack.py:83–96 克隆后由 deformable_transformer.py:262–263 再挂载同一组框头。[36 对](aliases.csv)由对象 id 证实，跨进程只比较名称关系。同哈希仅支持同字节，数值相等可能不同类型，同值克隆仍可独立。PyTorch 2.6 nn/modules/module.py:2438、2541 默认递归复制，注册顺序 transformer 在根 bbox_embed 前，二者都成功写入时后者可覆盖前者，不依赖候选字典排序。
工具按原始目标路径统计同名同形同 dtype 比例，参数和缓冲分列，元素分母对对象去重，同组所有路径齐全且候选内部指纹一致才计入。指纹无需等于随机初值。缺指纹拒绝分析。无自动映射。[负对照](controls.json)删除 class_embed.0.weight 后仍覆盖50357646/50357902，分类模块不完整。实际候选无可信清单，结构证据不足，试载、恢复和行为未测。
