# 03｜FusionTrack 多尺度可变形注意力恢复与单卡验证

## 1. 本阶段目标与结论


研究目标是复现同步跟踪基线，为异步多无人机关联建立可信对照。第 02 轮已恢复 FFN。本轮只验证多尺度可变形注意力。

**结论**　单卡 PPU-ZW810E 的原生算子和真实 MSDeformAttn 层局部验证通过。FusionTrack 主模块导入失败，整模未构建。

- 从 MeMOTR eb7a177 原样恢复 14 个文件。原版编译在 PyTorch 2.6 类型分派处报错，仅两处改为 value.scalar_type()，采样、插值和归约保持原样。
- CPU grid_sample 参考与 PPU 原生扩展使用同一组 FP32 输入和非均匀上游梯度。普通和边缘两例共 992 个元素均满足绝对容差 1e-5 加相对容差 1e-4 乘参考绝对值。最大绝对差 1.91e-6，出现在采样位置梯度。
- 真实层使用 256 通道、8 头、4 层、每层 4 点。二维和四维参考点均完成原生前反向，输出分别为 [1,65,256] 与 [1,4,256]。不涵盖训练稳定性、真实数据或其他精度。
- 编码器、解码器及 Transformer 导入通过。models/fusiontrack.py:12 请求 BackboneWithPE，而 models/backbone.py:100 定义 BackboneWithPEVE。ReID 仍缺失，未改动。


## 2. 第 02 阶段衔接

原始基线 733e87c。独立副本 /root/work/FusionTrack_reproduction，分支 reproduction/p1。开始时 HEAD 6538d0d6293f6dba64f6c9ac370aa2646c00d920，工作区干净，efd9135、c857492、6538d0d 均可达。已读第 02 轮报告、CPU/PPU 及 parity 日志，原补丁反向检查通过，见 p02.log、git_status_before.txt。沿用原解释器和单卡选择。所有新增实现仅在独立副本。未更改 FFN、QueryUpdater、ReID、工厂、训练或评估代码，未下载权重和数据。

## 3. FusionTrack 算子调用关系

以下路径相对 FusionTrack_code。B 为批大小，Q 为查询数，S 为各层 H×W 之和，C 为通道，M 为头数，D=C/M，L 为层数，P 为采样点数。

- models/deformable_transformer.py:11,63–69,102–108 导入 .ops.modules.MSDeformAttn，使用 sigmoid_attn=False，并调用 reset_parameters()。189–221,240–241 将各层特征和掩码展平，long 类型 spatial_shapes 为 [L,2]，按 H,W 排列，level_start_index 为 [0,前 L−1 层面积累加值]。
- models/deformable_encoder.py:7,19–34,65–71,114–115 生成网格中心并按有效比例修正，self_attn 接收 src+pos、[B,S,L,2] 参考点、src 及空间索引、padding mask。
- models/deformable_decoder.py:6,68–77,200–207,291–300 对参考框乘有效比例，cross_attn 接收查询特征和位置、[B,Q,L,4] 的 cx,cy,w,h 或二维点、编码特征及源掩码。query_mask 在 235–237 行用于查询自注意力，与源掩码分开。
- models/ops/modules/ms_deform_attn.py:36–72,88–130 构造 MSDeformAttn(d_model,n_levels,n_heads,n_points,sigmoid_attn=False,visualize=False)。forward(query,reference_points,input_flatten,input_spatial_shapes,input_level_start_index,input_padding_mask=None)。query [B,Q,C]，input_flatten [B,S,C]。bool [B,S] 的 True 将对应投影值置零。二维偏移除以 W,H，四维偏移乘框宽高的一半再除以 P。最终输出 [B,Q,C]。
- models/ops/functions/ms_deform_attn_func.py:21–42 导入 MultiScaleDeformableAttention，MSDeformAttnFunction.apply(value,shapes,starts,locations,weights,step) 输入连续的 [B,S,M,D]、[L,2]、[L]、[B,Q,M,L,P,2]、[B,Q,M,L,P] 及整数 step。输出 [B,Q,M×D]。反向以同形连续上游梯度返回 value、locations、weights 的梯度，其余三个位置为 None。
- models/ops/src/vision.cpp:13–16 绑定 ms_deform_attn_forward 和 ms_deform_attn_backward。src/ms_deform_attn.h:21–55 分派到 src/cuda/ms_deform_attn_cuda.cu:20–81,83–153 的 im2col 与 col2im。原始位置和参数见 source_trace.log、api.log。

## 4. 上游溯源与选择依据

[MeMOTR](https://github.com/MCG-NJU/MeMOTR/tree/eb7a177b9cbcb89742ec69b2545ab3af2ea31a80/models/ops) 使用本地固定提交 eb7a177b9cbcb89742ec69b2545ab3af2ea31a80。[Deformable-DETR](https://github.com/fundamentalvision/Deformable-DETR/tree/11169a60c33333af00a4849f1808023eba96a931/models/ops) 使用 11169a60c33333af00a4849f1808023eba96a931，只检出算子和 LICENSE。

两者 C++、CUDA、setup.py 和 test.py 字节相同。autograd 与包入口文件头不同，AST 一致。make.sh 均调用 build install，本轮不执行安装。test.py:32–83 包含精度与 double gradcheck，本轮按指定 FP32 方案独立测试。DETR 的 modules/ms_deform_attn.py:31,62 只接收四个构造参数且使用 _reset_parameters。MeMOTR 额外支持 sigmoid_attn、visualize 和公开 reset_parameters，匹配 F 的真实调用者。结合第 02 阶段调用方 AST 一致，选择 MeMOTR。该判断证明接口适配，无法证明作者原始文件逐字一致。保留原文件全部版权头、MeMOTR MIT 及 Deformable-DETR Apache-2.0 许可证。各文件适用声明应单独核对。

## 5. 源码恢复文件清单

[哈希清单](source_manifest.json) 的 M、D、F 分别对应两个上游及兼容修改前的独立副本。final_sha256 为最终算子文件。恢复时 14 个文件与 M 逐字节相同。仅 CUDA 分派文件最终有差异。evidence 下 MeMOTR.tar、DETR.tar、restored.tar 保留两份来源及最终版本。

- FusionTrack_code/models/ops/setup.py
- FusionTrack_code/models/ops/make.sh
- FusionTrack_code/models/ops/test.py
- FusionTrack_code/models/ops/modules/ms_deform_attn.py
- FusionTrack_code/models/ops/modules/__init__.py
- FusionTrack_code/models/ops/functions/__init__.py
- FusionTrack_code/models/ops/functions/ms_deform_attn_func.py
- FusionTrack_code/models/ops/src/ms_deform_attn.h
- FusionTrack_code/models/ops/src/vision.cpp
- FusionTrack_code/models/ops/src/cuda/ms_deform_im2col_cuda.cuh
- FusionTrack_code/models/ops/src/cuda/ms_deform_attn_cuda.h
- FusionTrack_code/models/ops/src/cuda/ms_deform_attn_cuda.cu
- FusionTrack_code/models/ops/src/cpu/ms_deform_attn_cpu.cpp
- FusionTrack_code/models/ops/src/cpu/ms_deform_attn_cpu.h

## 6. PPU 编译环境

解释器 /usr/local/bin/python 3.10.13；torch 2.6.0 位于 /usr/local/lib/python3.10/site-packages/torch，torchvision 0.21.0。每个使用 torch 的进程在导入前设置 CUDA_VISIBLE_DEVICES=0，guard.py 在进程内确认可见数量为 1，PPU-ZW810E，98304 MB。未枚举第二张卡。

torch.version.cuda=12.6。兼容驱动 API 和运行时 API 分别返回 12060，实际加载厂商 libcudart.so.12.6.37。PPU 内核驱动 1.5.1-1d747a，SDK 1.6.1-14620b。厂商 /usr/local/PPU_SDK/CUDA_SDK/bin/nvcc 报 12.6.0。G++ 11.4.0，C++11 ABI=1，cpp_extension.CUDAExtension、Ninja 可用。torch 通过 cuda:0 报 capability 8.0、sm_80，编译命令含 compute_80/sm_80。动态库 .hggc_fatbin 包含 hggc-alippu----ppu001，编译记录 --mcpu=ppu001。后者是实际设备代码目标，不据兼容接口推断 NVIDIA 型号。见 environment.log、architecture.log、target.log、archive.log。

## 7. 原始编译过程

setup.py:23–70 检测 CUDA_HOME 和可用性，启用 WITH_CUDA。采用 build_ext 指定独立 obj、lib，MAX_JOBS=2，无安装。原始构建退出 1，首个实际阻塞见 build_original.log:79,274。CUDA 文件 64、134 行的 AT_DISPATCH_FLOATING_TYPES 无法把 const ::at::DeprecatedTypeProperties 转为 ::at::ScalarType。其余弃用警告单独保留。完整编译命令在 evidence/original.ninja 和日志。

## 8. 兼容性问题及修改依据

两个分派宏改用 value.scalar_type() 提供预期类型。未动 CUDA 核函数、插值、梯度、归约或采样方式。新建 compat 构建目录，编译链接退出 0，见 build_compatibility.log、evidence/compat.ninja。证据指向 PyTorch API 兼容问题，未观察到 ABI、架构或链接阻塞。

## 9. 动态库加载验证

新进程核对绝对路径、编译后立即记录的 SHA-256 及两个原生 PyCapsule 绑定。见 extension_import.log。持久化副本在 evidence 下，已回读校验。实际加载记录如下。

```text
visible 1 PPU-ZW810E
loaded /tmp/ft03_20261227T025152Z/compat/lib/MultiScaleDeformableAttention.cpython-310-x86_64-linux-gnu.so cb41957f79428459ec8988a9f3681a1b311bcf9743d15e0b57ba6fad24f850a4
binding <built-in method ms_deform_attn_forward of PyCapsule object at 0x7f0818594ba0>
binding <built-in method ms_deform_attn_backward of PyCapsule object at 0x7f0818594c30>
FP32 seed=733 autocast False
```

## 10. 单卡 PPU 前向测试

种子 733，FP32，关闭 autocast 和 TF32。B=1，Q=4，M=2，D=8，L=2，P=2，空间尺寸 [(3,5),(2,3)]，S=21，起点 [0,15]，step=64。主例采样避开像素中心的双线性分段交界。另例加入 −0.02、1.02、0.001、1.03 等坐标。两例输出均为 cuda:0 的 [1,4,16]，显式同步后有限。见 operator_forward.log。

## 11. 单卡 PPU 反向测试

非均匀随机 grad_output，保持每例 CPU 和 PPU 输入完全一致。softmax 在每个查询每个头的 L×P 维进行，归一化后 detach 为独立叶子。每次反向后显式同步。主例三个梯度非零元素依次 320/336、64/64、32/32。见 operator_backward.log。

首次测试的 sys.setprofile 仅记录主线程前向，监测断言失败，见 numerical_comparison_attempt1.log 和 evidence/attempt1。修正仅涉及测试观测和保存 step。新观察器将原始实参交给真实绑定，返回原结果后恢复绑定，不替代运算。numerical_retry.log 第 11、13、25、27 行显示原生前后向确在不同线程返回。四个测试场景均要求原生前后向各一次。

## 12. CPU 与 PPU 数值精度对照

CPU 仅调用上游 functions/ms_deform_attn_func.py:44–64 的 grid_sample 双线性零填充参考，align_corners=False。PPU 调用原生扩展。逐元素验收 |实际−参考| ≤ 1e-5 + 1e-4 × |参考|。相对误差展示分母下限 1e-12，不参与验收。边缘案例有近零参考值，相对误差可大于 1e-4，联合容差仍满足。位置为最大绝对差的零基下标，NaN/Inf 为两侧合计。

|案例|量|形状|类型|最大绝对差|平均绝对差|最大相对差|位置|参考|实际|超差|NaN|Inf|结果|
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
|main|output|[1, 4, 16]|torch.float32|5.960464e-08|1.555236e-08|5.230757e-06|[0, 0, 5]|-0.44939956068992615|-0.4493996202945709|0|0|0|PASS|
|main|value_grad|[1, 21, 2, 8]|torch.float32|1.192093e-07|3.704502e-09|2.145145e-06|[0, 16, 0, 7]|1.0261651277542114|1.0261650085449219|0|0|0|PASS|
|main|sampling_locations_grad|[1, 4, 2, 2, 2, 2]|torch.float32|1.907349e-06|1.857989e-07|1.100268e-06|[0, 1, 1, 0, 0, 0]|10.685626983642578|10.685628890991211|0|0|0|PASS|
|main|attention_weights_grad|[1, 4, 2, 2, 2]|torch.float32|4.768372e-07|6.193295e-08|3.796267e-06|[0, 3, 0, 1, 1]|-2.7745442390441895|-2.7745437622070312|0|0|0|PASS|
|edge|output|[1, 4, 16]|torch.float32|1.192093e-07|1.709509e-08|0.0006167547|[0, 3, 2]|-1.2596969604492188|-1.2596970796585083|0|0|0|PASS|
|edge|value_grad|[1, 21, 2, 8]|torch.float32|1.192093e-07|5.573762e-09|1.082047e-06|[0, 2, 0, 6]|-1.2198903560638428|-1.2198904752731323|0|0|0|PASS|
|edge|sampling_locations_grad|[1, 4, 2, 2, 2, 2]|torch.float32|1.430511e-06|1.258995e-07|0.0002305403|[0, 3, 0, 0, 1, 1]|-7.569872856140137|-7.569871425628662|0|0|0|PASS|
|edge|attention_weights_grad|[1, 4, 2, 2, 2]|torch.float32|5.960464e-07|5.727634e-08|7.027876e-06|[0, 3, 0, 0, 1]|0.5661264657974243|0.5661270618438721|0|0|0|PASS|

详见 numerical_comparison.json 和 numerical_retry.log。evidence/{main,edge}_{inputs,reference,actual}.pt 保存输入、上游梯度、参考与实测输出及梯度。verify.log 回读重算 992 个元素，全部通过。

## 13. 真实 MSDeformAttn 层验证

configs/train_uav_multiview_reid.yaml:62–67,75 读取 C=256、M=8、L=4、双侧 P=4，DAB=true。合成特征 [(6,8),(3,4),(2,2),(1,1)]，索引 [0,48,60,64]，源掩码 6 个 True。使用真实类而非完整编码器或解码器。二维点 [1,65,4,2] 输出 [1,65,256]；四维框 [1,4,4,4] 输出 [1,4,256]。每层四个线性投影的 8 个参数均有有限梯度，掩码位置源梯度为零。原生返回记录见 ms_deform_attn_module_test.log。首次反向出现 cuBLAS 当前上下文切换警告，框架设置主上下文后完成计算。

## 14. 遗留问题及风险

import_chain.log 显示 models.deformable_encoder、deformable_decoder、deformable_transformer 导入成功。models.fusiontrack 第 12 行在 BackboneWithPE 导入失败，实际 backbone.py:100,153,162 提供 BackboneWithPEVE。未绕过该错误。第 16、18 行另依赖缺失的 REID_model。局部测试不覆盖全模型权重、混合精度、多卡、真实数据或大规模性能。

## 15. 完整复现命令

在本轮最终提交下执行。脚本为每次复跑新建临时构建目录与持久化结果目录。最后 chain 是独立的负向诊断，当前会如实以非零状态结束。原版失败与修复两次构建的逐条命令分别在 evidence/build_original.sh、build_compatibility.sh，包含首次恢复及提交动作，不能在已恢复的目录直接重复源码恢复。

```bash
cd /root/work/FusionTrack_reproduction
bash recovery/attention/replay.sh
```

下列为脚本全文，命令执行记录见 commands.tsv（名称、初始工作目录、UTC 起止、退出码）。evidence/initialize.sh 记录公共变量，evidence/run 和同名 .sh 保存实际命令。标准输出与错误合并保存。numerical_comparison 首次退出 1 对应带 attempt1 后缀的日志，根目录 numerical_comparison.log 是 numerical_retry.log 的副本。首次挂载及状态检查见 git_status_before.txt。

```bash
#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 MAX_JOBS=2 PYTHONDONTWRITEBYTECODE=1
T=$(cd "$(dirname "$0")" && pwd)
cd "$T/../../FusionTrack_code/models/ops"
work=$(mktemp -d /tmp/ft03-replay.XXXXXXXX)
export LIB="$work/lib"
export R="/fusiontrackdata/results/03_deformable_attention/$(date -u +%Y%m%dT%H%M%SZ)-replay"
mkdir "$R"
mkdir "$R/evidence"
echo "$R"
PYTHONPATH="$T" python -Bu -c 'import guard,runpy;runpy.run_path("setup.py",run_name="__main__")' build_ext --build-temp "$work/obj" --build-lib "$LIB" >"$R/build_compatibility.log" 2>&1
sha256sum "$LIB/"*.so | tee "$R/hash.txt"
export SHA=$(cut -d' ' -f1 "$R/hash.txt")
for action in import op layer chain; do
  python -Bu "$T/check.py" "$action" > "$R/$action.log" 2>&1 || { rc=$?; cat "$R/$action.log"; exit "$rc"; }
  cat "$R/$action.log"
done
```

## 16. Git 修改及补丁记录

- b5e567a 03: check fresh native bindings, FP32 reference gradients and real multi-scale attention on one PPU
- a85deed 03: pass ScalarType to both AT_DISPATCH_FLOATING_TYPES sites for torch 2.6 (original build errors at 64,134)
- 7f00fa2 03: restore MCG-NJU/MeMOTR models/ops at eb7a177b9cbcb89742ec69b2545ab3af2ea31a80 with Deformable-DETR license (11169a6)

patches/01_source.patch、02_compatibility.patch、03_tests.patch 分别记录恢复、类型修复、测试，full.patch 相对 6538d0d，已反向检查。git_status_after.txt 记录最终干净状态。未推送。独立复现副本之外未写原始源码仓库，简报随本轮报告归档。

## 17. 下一阶段建议

优先对照 BackboneWithPE 与 BackboneWithPEVE 的构造参数、视角嵌入及返回值，确认契约后再决定适配。单独向作者核实 ReID 实现。未进入下一阶段。
