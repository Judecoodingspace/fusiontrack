# 12 复跑与留证

根目录、现有环境。先做 A 再做 B，设备0须为获配的 ZW810E。每一行 Python 在新进程执行。只可载入本机可信实验输出。

```bash
set -e
ulimit -c 0
export OMP_NUM_THREADS=2 PYTHONFAULTHANDLER=1
D=$(mktemp -d /tmp/ft12.XXXXXXXX)
mkdir "$D/cpu" "$D/ppu"
CUDA_VISIBLE_DEVICES='' python -B recovery/reid12/a.py cpu "$D/cpu/a"
CUDA_VISIBLE_DEVICES=0 python -B recovery/reid12/a.py ppu "$D/ppu/a"
python -B recovery/reid12/check.py "$D"
for d in cpu ppu; do
  export CUDA_VISIBLE_DEVICES=''
  if [ "$d" = ppu ]; then export CUDA_VISIBLE_DEVICES=0; fi
  python -B recovery/reid12/b.py "$d" "$D/$d/b" base
  python -B recovery/reid12/b.py "$d" "$D/$d/repeat" repeat
done
python -B recovery/reid12/check.py "$D"
python -B recovery/reid12/check.py experiments/12
sha256sum -c experiments/12/manifest.sha256
```

A 依赖 Git 中第11轮固定代码、生产树及公开表。可选原向量在 /tmp/ft11.mG9iAu5K/final 下。若不存在，raw_match 留空，只验证重建与公开读数，不作原向量逐值声明。B repeat 仅从同级 b/raw 读取本轮基准用于对照，不拿基准对象构造 M1。脚本使用独立实验目录。切勿把外部未知文件放入该位置。

## 本次命令记录

2027-01-01 UTC，本机 /tmp/ft12.qv48zvRR，执行包装为 bash execute，参数依次为脚本名、设备、相对目录、阶段。pre、fix、a、af、b2、dbg、b4、retry 等保留命令、时间、stdout、stderr、退出码。A 初验 CPU 退出0，1876ffe 版依次跑 phase/cpu/a 和 phase/ppu/a 及阶段核验，退出0。随后仅增加 B 代码和 B 公开检查，A 文件未变，正式材料复制至 formal。

B 初试 pilotB 返回139，进程提示 segmentation fault，未捕获 Python 栈，保留局部材料。CPU 隐卡环境有 CUDA 初始化警告，分类器显式请求 CUDA，因此不在 CPU 重试该损失。启用 Python 故障追踪并禁用新 core 后单种子 pilotB2 退出0。无法仅据此确认崩溃原因。首个正式包装误把目录名 b 当成 base 参数，入口断言退出1，未生成该次模型结果。保留原目录，纠正启动参数后在 formal 新目录重新运行。见[失败记录](failures.txt)。阶段 B 正式代码未改。执行顺序与上方一致，初始化与对照分属不同解释器。

A 正式 14:38:10–14:38:35 UTC，CPU、单卡和核验均退出0。B 正式 14:41:46–14:43:32 UTC，CPU base、CPU repeat、单卡 base、单卡 repeat 和核验均退出0。完整本地输出在 f.设备.阶段.log、.err 及 retry 目录。初次接手沙箱命名空间创建失败，改用经批准的主机进程。其他辅助命令含预览未生成文件的错误，未作为判定依据。

本机临时目录 /tmp/ft12.qv48zvRR，正式子目录 formal 约792 MiB，含752个文件。执行以下命令核对现场。local.sha256 的 SHA-256 为 ba36650d62c7e989c5d153d6df706111c4ceb6b54ebe45387ecfca807fe6f609。

```bash
(cd /tmp/ft12.qv48zvRR/formal && sha256sum -c ../local.sha256)
```

完整现场和原始张量可能随 Notebook 重建丢失。最低复跑依赖为含第11轮提交的研究库、相同软件硬件环境和脚本，无需数据集或作者权重。不要将公开汇总当作可恢复的完整模型状态。
