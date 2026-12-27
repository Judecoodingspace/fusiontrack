# 03｜FusionTrack 多尺度可变形注意力单卡验证

研究目标是复现同步跟踪基线，为异步多无人机关联建立可信对照。第 02 轮已恢复 FFN。本轮只验证多尺度可变形注意力。

**结论**　单卡 PPU-ZW810E 的原生算子和真实 MSDeformAttn 层局部验证通过。FusionTrack 主模块导入失败，整模未构建。

- 从 MeMOTR eb7a177 原样恢复 14 个文件。原版编译在 PyTorch 2.6 类型分派处报错，仅两处改为 value.scalar_type()，采样、插值和归约保持原样。
- CPU grid_sample 参考与 PPU 原生扩展使用同一组 FP32 输入和非均匀上游梯度。普通和边缘两例共 992 个元素均满足绝对容差 1e-5 加相对容差 1e-4 乘参考绝对值。最大绝对差 1.91e-6，出现在采样位置梯度。
- 真实层使用 256 通道、8 头、4 层、每层 4 点。二维和四维参考点均完成原生前反向，输出分别为 [1,65,256] 与 [1,4,256]。不涵盖训练稳定性、真实数据或其他精度。
- 编码器、解码器及 Transformer 导入通过。models/fusiontrack.py:12 请求 BackboneWithPE，而 models/backbone.py:100 定义 BackboneWithPEVE。ReID 仍缺失，未改动。

**供网页版 GPT 讨论**　怎样核对位置编码和视角编码的输出契约，判断两个 Backbone 是否兼容？在不引入占位 ReID 的条件下，哪些独立验证能避免把导入成功误当作模型语义一致？

/fusiontrackdata/results/03_deformable_attention/20261227T025152Z/deformable_attention_report.md
