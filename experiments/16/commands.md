# 复验与留存

研究仓库根目录，使用提交 4683d3b2d7c0f0c81419ce1d5a8b0013b0cc9222 的代码和既有环境。单进程一张卡，先隔离后导入。正式执行 2027-01-02 08:16:22 至 08:16:42 UTC，以下四步退出码均 0。首次路径为 /tmp/ft16.Km3Y91pr/final，复跑务必新建。

```bash
set -e
R=$(mktemp -d /tmp/ft16.XXXXXXXX)
G=recovery/supervision16
export CUDA_VISIBLE_DEVICES=''
python -B recovery/forward13/prepare.py "$R/final"
CUDA_VISIBLE_DEVICES=0 python -B "$G/run.py" "$R/final" formal
python -B "$G/check.py" "$R/final" --write
python -B "$G/check.py" "$R/final"
```

公开归档仅取正式目录顶层 JSON 和 matrix.csv。以下只需标准库与归档，退出码均 0。
```bash
sha256sum -c experiments/16/manifest.sha256
python -B recovery/supervision16/check.py
```

[运行环境](environment_formal.json) · [源码哈希](source.json) · [八文件对应关系](manifest.json)（字节、当前 SHA-256、第01轮 revision、历史 Git blob 或 LFS 值）· [提取边界](engine.json) · [错误栈](failures.txt)。单卡峰值已分配 770907136 字节。脚本与第13轮 prepare、env13 共 30557 字节，另需固定生产树、已核验的本地原生扩展与 1533325 字节原数据。无需历史激活。正式临时目录共 98 文件，含目录统计 53004304 字节。含前测、失败、源码审查等本机目录在发布前约 141 MiB，持久卷新增 0 字节。Notebook 重建可丢失整个临时目录，按代码和同版输入重建，环境变化时需重核初始化及预测指纹。下列为本机快照当前指纹，无需也不在本实验中反序列化。

    11296d9b46926e3b40f02eabd4774871fc33cda00d6a8fc78f798f40efc3bded  A0.pt
    f46c2476743bee06b3dfbb859e916982fadfa0ac397008c7c9ac84044c44ee12  A0_positive.pt
    b159d977f182fcec51cbfae3309fc4c84b64c90fcff69abcb673ec9cfd8e4f5c  A1.pt
    55ce55a4e55903c317849691c5713308be136129f176631deb0eb84cdc918fda  A1_positive.pt
