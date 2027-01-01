# 复核与重跑

仓库根目录，使用既有环境。仅在调度允许设备 0 且型号为 ZW810E 时运行单卡命令。每端目录必须尚不存在。

```bash
set -e
python -B recovery/reid11/check.py experiments/11
D=$(mktemp -d /tmp/ft11.replay.XXXXXXXX)
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 python -B recovery/reid11/run.py cpu "$D/cpu"
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 python -B recovery/reid11/run.py ppu "$D/ppu"
python -B recovery/reid11/check.py "$D"
sha256sum -c experiments/11/manifest.sha256
```

2027-01-01 UTC。本机 /tmp/ft11.mG9iAu5K 下 launch 按上述环境分发，w2 初试 CPU pilot 退出0，异常路径显示沿用10轮的路径标签，后改为11。w3 扩展 CPU pilot2 退出1，见[初试栈](pilot.txt)。参数组和名称为二元返回，驱动改取第一项。w4 CPU pilot3、单卡 pilot4 顺序退出0。w5 在代码提交后 14:17:38 至14:18:03 依次运行 final/cpu、final/ppu、check.py，三者退出0。每次保留原始失败。CPU 隐卡探测产生 CUDA initialization 警告，进程断言通过，单卡独立进程可用。两端均出现 Warning: sequence length 7 exceeds max 3, truncating。原始调用栈见 [CPU](cpu/failures.txt) 和 [单卡](ppu/failures.txt)。本地 w2–w5 含启动命令、时间、标准错误和退出码，log1–4 及 cpu.log、ppu.log 为运行输出。

首次生成上下文在清单生成前因链接缺失退出1。生成 SHA-256 清单后重新生成及检查均退出0。

最小复现需要当前生产树、同环境及 run.py（25701 字节），检查脚本3451字节。无需外部权重。original 中 full 单目标连续写入七次，orig_R0 读取末六槽追加第七号当前查询，保留原始异常。输入以 CPU 生成器 seed+91 生成 [10,4,3,256]，第三轴依次为历史原查询、当前输出、替代查询。每端 [初态](ppu/initial.csv) 含原始字节指纹和按键顺序汇总的状态指纹。时间表、完整轨迹和关键激活在本机 raw，Notebook 重建会丢失，重新生成须核对指纹。未将模型状态或张量纳入 Git。
