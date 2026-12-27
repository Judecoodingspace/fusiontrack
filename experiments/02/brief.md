# 02｜FusionTrack 源码溯源与 FFN 恢复

我研究异步通信下的多无人机协同多目标跟踪，当前先复现 FusionTrack 同步基线。环境为 Python 3.10.13、PyTorch 2.6.0、torchvision 0.21.0、CUDA 12.6 和两张 96 GB PPU-ZW810E，本轮只用一张卡。

**结论**　已在独立副本恢复 FFN。CPU 和单卡 PPU 均通过独立 FFN 与真实 QueryUpdater 局部测试。完整模型尚未构建，未训练。

## 恢复依据

截至 2026-12-27，官方仓库仅有 main，指向 `733e87c`。5 个可达提交中未找到缺失模块，无标签或 Release，[Issue #2](https://github.com/acs-coder/FusionTrack/issues/2) 尚无回复，未找到公开论文权重。

[MeMOTR 上游](https://github.com/MCG-NJU/MeMOTR/tree/eb7a177b9cbcb89742ec69b2545ab3af2ea31a80) 与 FusionTrack 的 QueryUpdater、可变形编码器、解码器和 Transformer 主体语法树一致。上游 FFN 的构造参数和两处调用匹配，已原样复制并保留 MIT 声明。尚无法确认作者原始 FFN 的确切版本。

## 测试证据

- FFN 使用 256 → 2048 → 256、dropout 0。输入 [14,256] 和 [1,14,256] 均保持形状，前反向通过。
- 真实 QueryUpdater 在 eval 分支保留梯度，用 10 条旧轨迹和 4 条新轨迹的合成张量。memory_ffn、query_feat_ffn 各调用一次，12 个 FFN 参数梯度均有限且非零。反向损失取前 10 条输出。
- 相同权重和输入下，上游 CPU 与恢复版 PPU 的 6 个 FFN 状态键严格匹配，输出最大绝对差 2.38×10⁻⁶。没有验证官方整模权重。

## 阻塞与待讨论问题

Deformable Attention 仅确认静态接口匹配，尚未编译。ReID 缺失，模型与数据工厂、view_ids 参数及双权重评估流程仍需恢复。

**想请 GPT 讨论**　在暂不重写 ReID、不使用占位模块的前提下，下一步应优先验证 PPU 自定义算子还是多视角数据工厂？请按依赖关系给出最小测试、通过条件及失败时要保存的证据。

独立副本为 `/root/work/FusionTrack_reproduction/`，分支 `reproduction/p1`。源码比对、FFN 恢复、测试提交依次为 `efd9135`、`c857492`、`6538d0d`。

完整报告位于 `/fusiontrackdata/results/02_source_recovery/source_recovery_report.md`。同目录含 Git 补丁与三份测试日志。
