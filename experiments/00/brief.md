# 00｜FusionTrack 原始源码能否直接复现？

我研究异步通信下的多无人机协同多目标跟踪，计划先复现 FusionTrack 同步基线。本轮只读审查原始提交 `733e87c` 的 62 个 Python 文件，没有运行模型。

**结论**　该版本无法直接构建模型、推理、训练或复现论文指标。下面记录的是原始版本状态。第 02 轮后来在独立副本恢复了 FFN。

## 关键证据

以下路径相对于原仓库的 `FusionTrack_code/`。

- **统一入口**　`main.py:115–124` 在分派任务前导入训练、推理和评估引擎。缺少 `eval_engine.py` 会连带影响训练和推理。
- **核心网络**　缺少 `models/ops/`、`models/ffn.py`、`models/REID_model.py`。引用见 `models/deformable_encoder.py:7,65`、`models/query_updater.py:11,48–51`、`models/fusiontrack.py:16–18,326`。
- **接口冲突**　`models/fusiontrack.py:27,328` 定义 FusionTrack，构建时却返回未定义的 MeMOTR。第 99 行 forward 不接收训练引擎第 951、1069 行传入的 view_ids。
- **数据与评估**　`train_engine_fixed.py:10–11` 依赖缺失的模型和数据工厂。`data/uav_lazy.py:44–76,180–193,317–319` 实际读取八位编号图片和逐帧归一化标注，与 README 的集中式 gt.txt 示例不同。

## 结论边界

本轮没有验证 PPU 上的自定义算子。源码缺失已足以阻塞运行，不能据此判断硬件不兼容。原始项目与上游的对应关系需逐模块验证。

## 想请 GPT 讨论

在公开权重和评估入口缺失时，怎样划分“模块可运行”“跟踪流程可运行”和“论文指标可复现”三层验收标准？请分别列出最少需要保留的证据。

完整报告位于 `/root/work/FusionTrack_review.md`。
