# FusionTrack 第一阶段源码完整性与可复现性审查报告

**审查版本：** Git `733e87c`  
**审查目录：** `~/work/FusionTrack/FusionTrack_code/`  
**审查方式：** 只读目录检查、62 个 Python 文件静态语法分析、内部依赖扫描及环境元数据检查。

未修改源码、安装依赖、下载资源或启动训练。

> **核心结论：当前仓库属于不完整的源码发布版本，尚不具备直接复现条件。首要障碍是源码缺失和接口不一致，PPU 兼容性属于后续验证问题。**

以下路径均相对于 `FusionTrack_code/`。

---

## 一、项目结构与调用关系

### 1. 项目结构【已确认】

| 目录或文件 | 功能 |
|---|---|
| `configs/` | 训练与推理配置 |
| `data/` | 多视角数据加载、采样及增强 |
| `models/` | 跟踪网络、ReID、记忆库、跨视角关联 |
| `structures/` | 目标轨迹及实例数据结构 |
| `utils/` | 张量、边界框及辅助工具 |
| `log/` | 日志与指标记录 |

根目录 `../README.md:1-4` 仍声明代码和数据集将在后续发布，与当前源码不完整的情况一致。

### 2. 实际运行入口【已确认】

统一入口为 `main.py:115-136`。

| 任务 | 实际入口 | 状态 |
|---|---|---|
| 训练 | `train_engine_fixed.py:374` | 存在 |
| 推理 | `submit_engine.py:685` | 存在 |
| 评估 | `eval_engine.py` | **缺失** |

`main.py:115-117` 在模式判断之前无条件导入三个引擎，因此评估模块缺失也会影响训练和推理。

### 3. 核心调用关系【已确认，部分连接缺失】

```text
main.py
├── train_engine_fixed.py
│   ├── 多视角数据加载
│   ├── FusionTrack
│   │   ├── ResNet50
│   │   ├── Deformable Transformer
│   │   └── Query Updater
│   ├── Reversible ReID
│   ├── MemoryBank / ReIDPool
│   └── 损失计算与反向传播
├── submit_engine.py
│   ├── SeqMultiViewDataset
│   ├── RuntimeTracker
│   └── ReIDPool 跨视角关联
└── eval_engine.py（缺失）
```

依据：`models/fusiontrack.py:310-345`、`train_engine_fixed.py:382-510,1240,1387,1450`、`submit_engine.py:267-317,447-456`。

---

## 二、源码完整性审查

### 1. 三个重点模块全部缺失【已确认】

| 缺失模块 | 引用位置 | 影响 |
|---|---|---|
| `models/ops/` | `models/deformable_encoder.py:7,65`、`models/deformable_decoder.py:6,200` | 多尺度可变形注意力无法构建 |
| `models/ffn.py` | `models/query_updater.py:11,48-51` | 记忆特征及查询更新网络无法构建 |
| `models/REID_model.py` | `models/fusiontrack.py:16-18,326` | 主模型内部 ReID 分支无法构建 |

**等效实现检查：**

- 未发现其他 `MSDeformAttn` 实现。
- `models/mlp.py:6-7` 存在 MLP，但构造参数与 FFN 不同。
- `models/reid_model_reversible.py:595` 和 `models/reid_model_reversible_mlp.py:433` 存在可逆 ReID 实现，但未提供缺失模块要求的完整接口。

因此，不能认定现有模块能够直接替代缺失模块。

### 2. 其他缺失依赖【已确认】

| 缺失文件或接口 | 引用位置 |
|---|---|
| `models.build_model` | `train_engine_fixed.py:10` |
| `data.build_dataset/build_sampler/build_dataloader` | `train_engine_fixed.py:11` |
| `models/simple_reid_model.py` | `train_engine_fixed.py:14` |
| `models/memotr.py` | `train_engine_fixed.py:22` |
| `data/seq_dataset.py` | `submit_engine.py:25` |
| `utils/reid_pool_saver.py` | `submit_engine.py:32` |
| `utils/zone_intra.py` | `models/trajectory_fusion.py:5` |
| `config` 模块 | `models/gen_res.py:7` |

其中 `models/` 和 `data/` 均缺少提供上述工厂接口的 `__init__.py`。

### 3. 更严重的接口错误【已确认】

即使补齐缺失文件，仍存在以下问题。

- `models/fusiontrack.py:27` 定义的是 `FusionTrack`，但第 328 行返回未定义的 `MeMOTR`。
- `models/fusiontrack.py:99` 的 `forward()` 不接受 `view_ids`，训练代码却在 `train_engine_fixed.py:951,1069` 传入该参数。
- `main.py:51-52` 默认配置 `train_dancetrack.yaml` 不存在。
- `configs/train_uav_multiview_reid.yaml:16` 将 `False` 拼写为 `Fasle`。
- 训练与推理默认视角数分别为 4 和 5，见两个 YAML 文件第 38、31 行。

**合理推测：** 当前仓库可能混合了不同开发阶段的 MeMOTR 与 FusionTrack 代码，存在重命名及发布整理未完成的问题。

---

## 三、环境兼容性

### 1. 软件依赖【已确认】

依据 `README.md:19-42` 及当前环境包元数据。

| 组件 | README 示例 | 当前环境 |
|---|---|---|
| Python | 3.8+ | 3.10.13 |
| PyTorch | 1.12.1 | 2.6.0 |
| torchvision | 0.13.1 | 0.21.0 |
| CUDA | 11.3+ | 12.6 |
| NumPy | 未指定 | 1.23.5 |
| SciPy | 未指定 | 1.9.3 |

其他依赖包括 OpenCV、Pillow、PyYAML、pandas、scikit-learn、tqdm 等。

发现两个明确问题：

- README 第 35 行要求的 `requirements.txt` 缺失。
- 当前 Python 环境未发现 `matplotlib` 和 `seaborn`，而 `submit_engine.py:7-8` 无条件导入两者。

### 2. 国产 PPU 兼容性【待验证】

| 风险项 | 风险等级 | 源码依据 |
|---|---|---|
| Deformable Attention 自定义算子 | 极高 | `README.md:38-43` |
| NCCL 多卡通信 | 高 | `main.py:109-113` |
| TF32 支持及数值一致性 | 中 | `main.py:106-107` |
| torchvision NMS | 中 | `models/runtime_tracker.py:81-82` |
| 旧版检查点加载 | 中 | `models/utils.py:31-35,158` |

当前 `nvcc` 指向 `/usr/local/PPU_SDK/CUDA_SDK/bin/nvcc`。

**合理推测：** PPU SDK 对 CUDA 的兼容程度将直接影响自定义算子的编译及反向传播。由于算子源码缺失，目前无法判断其实际兼容性。两张 96GB 显存卡也不能消除该风险。

---

## 四、数据集需求

### 1. 实际数据集【已确认】

主要数据集为 **UAV_V**。

依据 `data/uav_lazy.py:461-488`，现有训练加载器仅实现 UAV_V 的训练分支。

### 2. 真实目录结构

根据 `data/uav_lazy.py:44-76,317-319`，以建议的持久化目录为例：

```text
/fusiontrackdata/dataset/UAV_V/
├── images/
│   ├── train/scene01/
│   │   ├── c001/00000001.jpg
│   │   └── c002/00000001.jpg
│   └── test/scene01/
│       ├── c001/
│       └── c002/
└── labels/
    └── train/scene01/
        ├── c001/00000001.txt
        └── c002/00000001.txt
```

**特别注意：README 与实际代码冲突。**

`README.md:55-88` 描述六位图片编号和集中式 MOT `gt.txt`，而训练加载器要求八位图片编号及逐帧 TXT 标注。

### 3. 标注格式【已确认】

`data/uav_lazy.py:180-193,245-260` 支持空格分隔的两种格式：

```text
class_id track_id cx cy w h
track_id cx cy w h
```

坐标为归一化中心点和宽高。省略类别时默认为 0。

### 4. 跨视角身份 ID【已确认】

**同一场景内，同一物理目标必须使用统一 ID，才能形成正确的跨视角监督。**

- `data/uav_lazy.py:124-137,247-251` 按场景添加身份偏移。
- `train_engine_fixed.py:83-90,151-162` 将不同视角的相同 ID 作为正样本。

这也是后续异步通信研究必须保留的数据条件。

### 5. 最小化实验【理论可行，尚未运行】

建议后续采用：

| 参数 | 建议值 |
|---|---|
| 场景 | 1 个 |
| 视角 | c001、c002 |
| 连续帧 | 每视角 10 帧 |
| 目标 | 至少两个不同 ID，包含共同可见目标 |
| Batch Size | 1 |
| Clip 数量 | 1 |
| 每 Clip 帧数 | 2 |

默认采样长度为 2、最大间隔为 5，因此按采样起点公式，至少需要覆盖 **6 个连续帧编号**。

依据 `configs/train_uav_multiview_reid.yaml:33-55`、`data/uav_lazy.py:313-319,335-345`。

另外，训练时所有视角共享采样帧编号，推理时按排序后的相同索引读取图片。

依据 `data/uav_lazy.py:385-397`、`data/seq_multiview_dataset.py:28-37,101-125`。

**研究意义：现有数据管线具有同步观测假设，后续异步研究需要重点审查这一环节。**

### 6. 预训练权重【已确认】

| 权重 | 需求及来源 |
|---|---|
| ResNet50 | 强制请求 torchvision 默认预训练权重，`models/backbone.py:69` |
| 主跟踪模型 | 初始预训练可选，`train_engine_fixed.py:385-393` |
| 跟踪及 ReID 检查点 | 推理必须加载，`submit_engine.py:717-739` |

推理还需要训练输出中的 `train/config.yaml`，见 `submit_engine.py:693`。

训练配置第 19-20 行提供的是占位路径。仓库未提供论文模型权重或明确下载地址，其公开可获得性待验证。

---

## 五、可复现性最终结论

| 任务 | 当前可行性 | 核心阻碍 |
|---|---|---|
| 模型构建 | 🔴 不可直接完成 | 工厂接口、FFN、ReID、算子缺失 |
| 前向推理 | 🔴 不可直接完成 | 模型构建失败、推理依赖及权重缺失 |
| 模型训练 | 🔴 不可直接完成 | 数据入口缺失、前向接口冲突 |
| 原论文指标复现 | 🔴 暂不可完成 | 评估引擎、官方数据及权重获取方式不完整 |

## 六、下一阶段建议

建议按照以下优先级推进：

1. **P0：源码溯源。** 核查作者完整发布版本及对应 MeMOTR 基础版本。
2. **P1：算子兼容性。** 获得原始算子后，独立验证 PPU 编译、前向和反向传播。
3. **P2：最小化数据闭环。** 使用单场景、双视角、10 帧数据验证同步基线。
4. **P3：完整基线复现。** 恢复评估流程，确认基线指标后再引入通信延迟。

**科研建议：现阶段优先解决源码完整性问题，暂缓大规模数据下载及正式训练。** 在原始基线尚未建立前引入异步通信机制，会增加后续实验误差归因的难度。

本阶段全部结论来自本地静态审查，未进行运行时兼容性测试，未对项目及系统环境作任何修改。
