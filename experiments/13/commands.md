# 同环境复跑

根目录执行。使用已有第03轮扩展和已核对的第01轮样本，不联网。调度须允许单独使用0号 PPU-ZW810E。两个预期异常必须核对具体原因，不能用任意退出1替代。

```bash
set -eu
ulimit -c 0
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 PYTHONFAULTHANDLER=1
G=recovery/forward13
P=$(mktemp -d /tmp/ft13repeat.XXXXXXXX)/run
python -B "$G/prepare.py" "$P"
for s in original enabled build; do
  rc=0
  python -Bu "$G/env13.py" "$P" "$s" >"$P/$s.log" 2>&1 || rc=$?
  echo "$s $rc"
  case "$s" in
    original) test "$rc" = 1 && grep -F "No module named 'models.REID_model'" "$P/$s.log" || exit 1 ;;
    enabled) test "$rc" = 1 && grep -F "NotImplementedError: Internal REID_model" "$P/$s.log" || exit 1 ;;
    build) test "$rc" = 0 ;;
  esac
done
python -Bu "$G/run.py" "$P" run
python -B "$G/check.py" "$P"
python -B "$G/check.py" experiments/13
sha256sum -c experiments/13/manifest.sha256
```

生成器拒绝已有目录，要求固定提交与工作区源码一致。撤销只需结束临时进程，后续不把副本加入 Python 搜索路径。研究仓库生产文件无需回写。最小复跑材料为上述脚本、含固定提交的仓库、同环境、已验证扩展和四张原图，禁止将输出目录放到持久卷。

## 执行顺序与留证

2027-01-01 UTC，本地 /tmp/ft13.Eg3zygED。沙箱初始化因命名空间限制失败，经权限检查后使用主机进程。gen/ 中的 launch 包装和 run1/ 的 forward 包装分别执行构造和前向。pilot 原始导入1，显式启用1，关闭内部依赖构造0，首帧对照0。fulltry 首次完整16次执行0，首次独立检查0。增加只读原生入参留证与顺序记录，提交代码后在新目录 formal 复验，详见[退出记录](execution.txt)和[异常栈](failures.txt)。没有降低阈值或修改前向。辅助查看进行中的日志时曾读到尚未生成的文件，不纳入模型结果。运行期 meshgrid 后续需显式 indexing 的版本提示保留，未改实现。

完整命令、退出码、时间、stdout 和 stderr 在本机各步骤目录中。原输出在 formal/raw，原始副本在 formal/FusionTrack_code。公开仅含统计、状态键形状和指纹、最小差异及必要日志。Notebook 重建可能丢失本机现场，重跑应核对源文件、设备、图像和状态指纹，再逐元素判定。公开检查器不重放模型，也无法仅用汇总独立证明所有浮点运算。
