# 2027-01-02 UTC 本地执行台账

从研究库根目录运行。reproduction/p1 起始干净，HEAD 与只读 git ls-remote 指定仓库 main 均为 1bb1507460f544c0c2b793a7b4fe56862f7f351d。第17轮代码 6e47437297b4c2bc42d94c71d4db64c053253b39。执行时无本轮提交。第17轮清单100项通过。13:18:09 先记录卡片和规则哈希。13:21:40 启动锁定自然复验。diag.py 在独立诊断前另锁，initcheck.py 在异常后追加并先锁，check.py 是离线验收。见 [执行哈希](locked.sha256)，相对研究库根。

实际 R=/tmp/ft18.Lq7rU2az。以下为同等复验入口，重跑须用新目录。每次 one.sh 在独立子树执行 prepare.py D3，然后 CUDA_VISIBLE_DEVICES=0 python -B recovery/backward18/run.py 子树 live 模式 归一化 组别。工作副本来自第13轮生成器核对的固定生产树，经 minimal.patch 和第17轮 variant.json.patch，合并差异见 supervision.patch。原生产树和完整临时树未复制进归档。数据只向该临时子树复制规定的8个文件。

```bash
R=$(mktemp -d /tmp/ft18.XXXXXXXX)
g=recovery/backward18
sha256sum -c experiments/18/locked.sha256
for p in 'A0 G' 'A0 V' 'A1 G' 'A1 V'; do bash $g/one.sh $R/final $p natural; done
for p in 'A0 G cross' 'A0 G high' 'A0 G crosscut' 'A0 G highcut' 'A0 G probe' 'A0 V probe' 'A1 G probe' 'A1 V probe' 'A0 G cell' 'A1 G cell' 'A0 V cell' 'A1 V cell'; do bash $g/one.sh $R/final $p; done
bash $g/one.sh $R/repeat A0 V probe
CUDA_VISIBLE_DEVICES='' python -B recovery/supervision17/prepare.py $R/init D3
CUDA_VISIBLE_DEVICES=0 python -B $g/initcheck.py $R/init live
python -B $g/check.py
sha256sum -c experiments/18/manifest.sha256
```

[运行表](runs.csv)含每个正式进程退出码、从 main 调用前至状态复核后的秒数和峰值分配字节，不含 Python 启动、扩展导入及准备树。自然组串行 fail-fast 总退出0，诊断逐组见 [日志](diagnosis.log)。复验比较新目录 record.json 与 records/ 中对应文件，忽略计时和内存变化，初态不同须单列。离线检查仅需标准库及第17轮 D3 记录，--emit 首次生成 CSV，省略时逐字核对，不能证明设备真实执行。模型复验另需原环境、样本与第03轮扩展。

## 失败及重试

- 沙箱启动空间错误后经平台审批在研究目录和 /tmp 执行。df -h 显示本地可用约2.2T，卷 ossfs 可见，quota -s 命令不存在，无法确定账户配额。只读检索中无匹配的 grep、尚未结束的进程文件读取返回1，不计入模型失败。
- pilot A0 G natural，初稿第121行括号缺失，[语法错误](failures/syntax.txt)，退出1，未执行模型。补右括号后 p2 同条件退出0，[试跑](failures/pilot-retry.json)保留。随后增加任务梯度符号记录，四组重新执行。旧哈希见 failures/first.sha 和 retry.sha，仅指历史草稿。
- 12次诊断均退出0，但首轮离线检查退出1，[初态断言](failures/initial.txt)。A0V-probe 的模型参数初始 SHA 为 f6403821972523b6432c8b42452bcd43f269d5866ca1816ed559e0f2ad38925c，组内不变。保留[首次证据](failures/A0V-probe.json)。预测与部分历史指纹不同，六层原分项最大差 1.9073486328125e-6，T 同值仍判配对失败。未改脚本、种子或阈值，独立新进程 repeat 退出0，与自然组精确对齐，使用该次作正式配对。追加同进程8次仅初始化退出0，[逐参数指纹](init.json)未再现异常。首次仅留聚合哈希，不能追溯具体参数或归因硬件。复核及追加断言后检查退出0。

## 收尾检查

python -B tools/context.py 后执行 python -B tools/context.py --check，均返回0。基线生产树与历史 experiments、recovery 中814项 SHA-256 全部通过，原始8文件重新核对通过，官方库原有两项未跟踪材料状态不变。临时六目录1814项通过。实验阶段未暂存、提交或发布。后续单独获准同步，更新交接文字并重建清单，保留原执行指纹及失败记录。其余命令日志位于本机临时根下相应操作名目录，含 cmd、start、end、out、err 和 exit。
