# 新 Notebook 接手

## 1　恢复代码

从 GitHub 恢复代码无需挂载持久卷。仅访问卷上材料时核实挂载和配额。以下命令均在终端执行。不要在官方源码目录内操作。

```bash
mountpoint /fusiontrackdata
cd /root/work
git clone --branch main https://github.com/Judecoodingspace/fusiontrack.git FusionTrack_reproduction
cd FusionTrack_reproduction
git status -sb
git log -5 --oneline
python -B tools/context.py --check
```

若 GitHub 尚未同步或访问失败，可用同一持久卷上的自包含 Git bundle。下面的命令在子 shell 中运行，校验失败会停止。**如果同名工作目录已存在，先查看 git status，避免覆盖。**

```bash
(
set -eu
mountpoint -q /fusiontrackdata
cd /fusiontrackdata/backups/FusionTrack
bundle=$(ls -1 fusiontrack-*.bundle | sort | tail -1)
sha256sum -c "$bundle.sha256"
git clone "$PWD/$bundle" /root/work/FusionTrack_reproduction
cd /root/work/FusionTrack_reproduction
git remote set-url origin https://github.com/Judecoodingspace/fusiontrack.git
git status -sb
python -B tools/context.py --check
)
```

打开恢复后的目录，在 Codex 中输入“先阅读 AGENTS.md、STATUS.md 和最新完整报告，核对本地 HEAD 和环境，汇报可继续的任务，暂不训练”。Git 备份仅恢复已提交内容。Notebook 的软件、持久卷及 Git 登录凭据需由平台提供。

## 2　核对环境

参考第 03 轮的 [环境日志](experiments/03/environment.log) 和 [驱动记录](experiments/03/architecture.log)。Python 3.10.13、torch 2.6.0、torchvision 0.21.0、厂商 CUDA 兼容 SDK 12.6、PPU-ZW810E。不要直接用普通 NVIDIA 轮子替换平台适配版本。以下检查不安装任何软件。

```bash
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2
python -B recovery/attention/guard.py
python -B -c 'import torch,torchvision,cv2,numpy,yaml,scipy,requests; print(torch.__version__,torchvision.__version__,torch.version.cuda)'
nvcc --version
g++ --version
ninja --version
```

## 3　有需要时复跑局部验证

以下从仓库根目录执行。第 02 轮的上游额外比对需要另备 MeMOTR 提交 eb7a177b9cbcb89742ec69b2545ab3af2ea31a80。日常局部测试无需下载权重或上游模型。

```bash
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2
python -B recovery/test_ffn.py cpu
python -B recovery/test_ffn.py cuda:0
bash recovery/attention/replay.sh
```

第 03 轮会在临时目录重编译。结果写入持久卷 03_deformable_attention 下独立时间戳目录。先检查 op.log 与 layer.log，当前最后一步 chain.log 预期会因 BackboneWithPE 导入失败返回非零。不要用这一步的退出码代替前面各项的判定。

第 01 轮样本在 /fusiontrackdata/datasets/UAV_V_sample/，分析脚本在 tools/audit/。复跑会更新原结果目录，先备份需要保留的手工标注。只有样本缺失且明确要复跑时才执行 download.py，使用当前进程的代理。第 00 轮为静态检查。

## 4　每轮收尾

1. 在 experiments/NN/ 存放 brief.md、report.md 和可公开证据，更新 STATUS.md 和 README.md，并在 discussions/ 下按下一轮两位编号新建讨论稿（如 05.md）。
2. 执行下面的生成和检查命令，检查 git diff 后仅提交本次明确的文件。
3. 运行发布脚本。默认直接非强制推送研究仓库 main 并核验。仅需另做离线备份时使用 --backup-only，该模式不推送。临时张量可能随 Notebook 丢失，旧复跑脚本可能仍依赖卷上输入或默认输出到卷，执行前检查路径。若本地 origin 指向 acs-coder，禁止将其作为推送目标。

```bash
python -B tools/context.py
python -B tools/context.py --check
git status --short
# 审核并完成提交后
bash tools/publish.sh
```

固定入口为 [完整实验上下文](GPT_CONTEXT.md)。每轮推送后核实脚本输出的提交链接。讨论时若仍读到旧轮次，改用该提交链接。
