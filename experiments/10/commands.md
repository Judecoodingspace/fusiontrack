# 第10轮复验

在本次归档根目录使用既有环境。输出位置必须是 /tmp 下不存在的新目录，设备不符会停止。CPU 隐卡与单卡 0 按 HANDOFF 约定分进程，均从同一 CPU 初始化。

```bash
R=$(mktemp -d /tmp/ft10-rerun.XXXXXXXX)
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 python -B recovery/reid10/run.py cpu "$R/cpu"
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 python -B recovery/reid10/run.py ppu "$R/ppu"
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 python -B recovery/reid10/cross.py "$R"
python -B recovery/reid10/check.py "$R"
python -B recovery/reid10/check.py
sha256sum -c experiments/10/manifest.sha256
```

前四条为重新实验。本轮两次全矩阵运行均结束于 0，按用例捕获异常，不代表原功能通过。第五条只用标准库核对当前归档。第六条在固定归档提交核对文件。cross 只读取自己生成的张量文件。汇总不从检查点取值。

单独重现原始失败，以下两条各自预期退出 1。仅运行任意一条也可。

```bash
R=$(mktemp -d /tmp/ft10-original.XXXXXXXX)
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 python -B recovery/reid10/run.py cpu "$R/cpu" minimal
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 python -B recovery/reid10/run.py ppu "$R/ppu" minimal
```

本机 /tmp/ft10.m3QISLno 按步骤记录 cmd、start、end、exit、out、err。pilot、pilot2、pilot3 依次用于 CPU 序列、扩展、语句复核。final 是首版，runppu 退出 1。v2 为修订，retest/{cpu,ppu} 为正式结果。verifymin 首次未附 minimal，实际重复全矩阵到 min_cpu、min_ppu，退出各 0，各端 20 份 CSV、JSON、错误栈文件与正式版逐字节相同。minimal 步骤之后另跑两次最小入口，one_cpu、one_ppu 各为预期退出 1。未删除这些记录。

公开表的 case 前缀 A_original 是未改算法。B_模式_总长 是边界。C_种子_模式_编号 中 base 为原输入，1–7 为逐槽替换，8 为自重复，9 是首尾交换。D_模式_编号为补零。E_格式_模式_梯度开关为形状。槽号从 1 起，目标号从 0 起，压缩掩码必须按文本读取。equal 为逐值相等，bad 为超差数，relative 以基准 L2 为分母，分母为零留空。gradients 的 None 与 zero 不合并。steps 的 changed 按元素计，optimizer 的 changed 按状态条目计。
首次发布前 git diff --check 因 PyTorch 报错行尾空白退出 2。公开 failures.txt 仅清理行尾空白和末尾空行，原始日志在临时目录保留。
