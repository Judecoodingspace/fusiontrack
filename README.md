# FusionTrack 复现与实验交接

**研究者从这里读 → [18 首次整模反向](experiments/18/brief.md) · [17 联合监督回归](experiments/17/brief.md) · [16 双视角监督](experiments/16/brief.md) · [15 受控非空三帧](experiments/15/brief.md) · [14 权重与非空轨迹](experiments/14/brief.md) · [13 真实双视角主模型前向](experiments/13/brief.md) · [12 梯度勘误与记忆重放](experiments/12/brief.md) · [11 记忆与时间窗口](experiments/11/brief.md) · [10 序列截断与当前帧](experiments/10/brief.md) · [09 身份分支溯源](experiments/09/brief.md) · [08 编码器反向门控](experiments/08/brief.md)** · [07 位置梯度](experiments/07/brief.md) · [06 四尺度与编码器](experiments/06/brief.md) · [05.5 数据审查](experiments/05_5/brief.md) · [双机核验图](experiments/05_5/visual/README.md) · [00–04 一页回顾](docs/04_5/brief.md)

研究方向为异步通信条件下的多无人机协同多目标跟踪。当前先验证同步基线。第18轮 D3 双路片段完成自然反向和受控高分回传。一次初态不一致待追查，未更新参数。第17轮隔离副本恢复检测行与双路片段汇总。第16轮动态复核重号错配、末视角遗漏与时间计权，建议先明确监督契约。第15轮单卡验证受控非空状态可更新并传入第三帧，无自然阳性；复现无效旧框抑制和容器元数据丢失。第14轮完成权重来源和非空接口静态审查，未确认作者成品，尚未试载。[第15轮讨论](discussions/15.md)仅供决策。第13轮独立副本已用真实双视角图像完成共享主模型前向与空轨迹第二帧，未验证非空续轨、协同关联或训练。第12轮纠正每端84条累计梯度，验证初态与历史需分别恢复，单键条件下改衰减不影响第二帧。第11轮真实记忆局部验证中三个候选都保留当前帧，记忆参数影响身份输出，生产窗口待定。第10轮在 CPU 和单卡复现七槽重建失败、前缀丢失当前帧和跨阶段恢复冻结。仅独立子模块，未改生产。09 静态审查确认内部 ReID 强制导入，两个引擎引用独立可逆 MLP。论文版本和真实权重兼容性未定。**前期局部实验 08 发现两处 ReLU 翻转，联合双向干预后无残余超差，单点不足。07 复现并解释 916 项采样位置梯度差异，原数值对照仍失败。06 完成单卡六层编码器局部前反向，首层采样位置梯度 916 项超差。05 的真实 Backbone 在 CPU 和单卡 PPU 各自的激活检查点前反向一致。CPU 默认跨批及跨设备对照失败，模型导入阻塞于 ReID。** FFN、QueryUpdater、单卡自定义注意力已局部验证。生产原链仍受阻，未训练。

[第 19 轮讨论草案](discussions/19.md) · [第 18 轮讨论草案](discussions/18.md) · [第 17 轮讨论草案](discussions/17.md) · [第 16 轮讨论草案](discussions/16.md) · [第 14 轮讨论草案](discussions/14.md) · [第 13 轮讨论草案](discussions/13.md) · [第 12 轮讨论草案](discussions/12.md) · [第 11 轮讨论草案](discussions/11.md) · [第 10 轮讨论草案](discussions/10.md) · [第 09 轮讨论稿](discussions/09.md) · [第 08 轮讨论稿](discussions/08.md) · [第 07 轮讨论稿](discussions/07.md) · [第 06 轮讨论稿](discussions/06.md) · [第 05 轮讨论稿](discussions/05.md) · [新 Notebook 接手](HANDOFF.md) · [给网页版 GPT 的完整上下文](GPT_CONTEXT.md) · [当前进度与讨论](STATUS.md) · [Codex 工作约定](AGENTS.md)

| 轮次 | 简报 | 详情 | 关键证据 |
|---|---|---|---|
| 18 | [真实片段反向](experiments/18/brief.md) | [完整报告](experiments/18/report.md) | [四格](experiments/18/cells.csv) · [跨帧](experiments/18/cross.csv) |
| 17 | [联合监督回归](experiments/17/brief.md) | [完整报告](experiments/17/report.md) | [勘误](experiments/17/erratum16.md) · [贡献矩阵](experiments/17/matrix.csv) · [复验](experiments/17/commands.md) |
| 16 | [双视角训练监督](experiments/16/brief.md) | [完整报告](experiments/16/report.md) | [匹配](experiments/16/A0_match.json) · [贡献矩阵](experiments/16/matrix.csv) · [复验](experiments/16/commands.md) |
| 15 | [受控非空轨迹](experiments/15/brief.md) | [完整报告](experiments/15/report.md) | [时间线](experiments/15/timeline.csv) · [勘误](experiments/15/erratum14.md) · [复验](experiments/15/commands.md) |
| 14 | [跟踪权重与非空轨迹](experiments/14/brief.md) | [完整报告](experiments/14/report.md) | [来源](experiments/14/weights.md) · [轨迹](experiments/14/tracks.md) |
| 13 | [双视角主模型](experiments/13/brief.md) | [完整报告](experiments/13/report.md) | [最小差异](experiments/13/minimal.patch) · [轨迹](experiments/13/tracking.json) · [复验](experiments/13/commands.md) |
| 12 | [勘误与状态](experiments/12/brief.md) | [完整报告](experiments/12/report.md) | [逐例勘误](experiments/12/erratum.md) · [记忆干预](experiments/12/ppu/b/effects.csv) · [复验](experiments/12/commands.md) |
| 11 | [记忆与时间](experiments/11/brief.md) | [完整报告](experiments/11/report.md) | [历史](experiments/11/ppu/timeline.csv) · [监督](experiments/11/ppu/reconstruction.csv) · [复核](experiments/11/commands.md) |
| 10 | [序列与当前帧](experiments/10/brief.md) | [完整报告](experiments/10/report.md) | [形状](experiments/10/ppu/shapes.csv) · [干预](experiments/10/ppu/interventions.csv) · [复验](experiments/10/commands.md) |
| 09 | [身份依赖](experiments/09/brief.md) | [完整报告](experiments/09/report.md) | [调用路径](experiments/09/call_paths.md) · [配置](experiments/09/config_matrix.csv) |
| 08 | [编码器反向门控](experiments/08/brief.md) | [完整报告](experiments/08/report.md) | [翻转](experiments/08/activation_flips.csv) · [干预](experiments/08/residual_analysis.csv) |
| 07 | [位置梯度](experiments/07/brief.md) | [完整报告](experiments/07/report.md) | [逐项核验](experiments/07/gradient_classification.csv) · [原始样例干预](experiments/07/intervention.csv) |
| 06 | [四尺度与编码器](experiments/06/brief.md) | [完整报告](experiments/06/report.md) | [原生事件](experiments/06/native.json) · [回放](experiments/06/replay.csv) |
| 05.5 | [同号与历史框](experiments/05_5/brief.md) | [数据审查](experiments/05_5/report.md) | [分面图](experiments/05_5/offsets.png) · [统计](experiments/05_5/metrics.csv) |
| 05 | [接口与检查点](experiments/05/brief.md) | [完整报告](experiments/05/report.md) | [重算](experiments/05/ppu_events.json) · [跨设备](experiments/05/cross.json) · [区域](experiments/05/regions.txt) |
| 04 | [视角编码](experiments/04/brief.md) | [完整报告](experiments/04/report.md) | [CPU 对照](experiments/04/control.json) · [PPU 数值](experiments/04/ppu_metrics.json) · [广播异常](experiments/04/extra.log) |
| 03 | [单卡注意力](experiments/03/brief.md) | [完整报告](experiments/03/report.md) | [误差 JSON](experiments/03/numerical_comparison.json) · [导入失败栈](experiments/03/import_chain.log) |
| 02 | [FFN 恢复](experiments/02/brief.md) | [完整报告](experiments/02/report.md) | [上游比对](experiments/02/comparison.csv) · [单卡日志](experiments/02/cuda.log) |
| 01 | [双视角数据](experiments/01/brief.md) | [完整报告](experiments/01/report.md) | [ID 0 裁剪](experiments/01/temporal_comparison/id_000.png) · [共现矩阵](experiments/01/statistics/id_cooccurrence.png) |
| 00 | [原始代码审查](experiments/00/brief.md) | [完整报告](experiments/00/report.md) | [官方基线](https://github.com/acs-coder/FusionTrack/tree/733e87c27cfccea2d03f60cb8f3fb93c687ebaa7) |

## 怎样与网页版 GPT 讨论

给具有网页访问能力的 GPT 发送下面这一行即可。使用私有仓库时需要有仓库读取权限。若网页端无法访问，上传克隆目录里的 GPT_CONTEXT.md 一个文件即可。

> 请读取 https://raw.githubusercontent.com/Judecoodingspace/fusiontrack/main/GPT_CONTEXT.md ，先报出最新轮次、实验提交和首个阻塞，区分已验证结论与假设，再回答其中的讨论问题。无法读取时请明确说明。

GPT_CONTEXT.md 开头是下一轮讨论稿，接着是当前进度和由新到旧的完整报告。历轮讨论稿保存在 discussions/。需要复核图像和日志时，按各报告的相对链接打开。为了固定讨论版本，可以把 URL 中的 main 替换为当时的完整交接提交号。网页版对话不会自动回写仓库。请把已采纳的决定记录到 STATUS.md，避免把未验证建议当作实验结果。

## 资料边界

- [FusionTrack 官方仓库](https://github.com/acs-coder/FusionTrack) 的基线和本地修复保留 Git 历史。上游 README 和 YAML 不是当前可直接运行的训练指南。
- [MeMOTR 来源](recovery/SOURCE.md) · [MIT 声明](recovery/MeMOTR.LICENSE) · [Deformable-DETR 声明](recovery/Deformable-DETR.LICENSE)。原始 FusionTrack 未找到统一 LICENSE，不将上游组件许可扩展到全仓库。
- 01 轮可视化源于 Li, Xiaohe 等的 [FusionTrack / UAV_V](https://huggingface.co/datasets/seanlxh123/FusionTrack)，按 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) 非商业研究用途保留署名，派生操作含裁剪、缩放、绘框及拼接。
- 归档保留原始失败和成功记录。本地绝对路径表示当时环境。未提交数据集、检查点、动态库、临时缓存、原始张量或本机代理地址。03 的设备 UUID 已脱敏。默认通过 GitHub 交接代码、报告和脱敏证据。原始大文件按需另存，06 完整运行记录仅在临时目录。
