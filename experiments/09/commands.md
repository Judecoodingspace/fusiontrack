# 复核记录

2027-01-01 UTC。仓库根目录，初始分支 reproduction/p1。静态命令摘要，原始 cmd、cwd、start、end、out、err、exit 按本机步骤分目录。首轮规则指纹记录于 09:23:44，审查代码随后提交。网络仅检索公开资料。HTML 回退及非零退出见[失败和重试](failures.txt)。

```bash
git status -sb
git ls-remote --symref https://github.com/acs-coder/FusionTrack.git HEAD 'refs/heads/*' 'refs/tags/*' 'refs/pull/*/head'
git log --format=%h --name-status 733e87c -- '*reid*' '*REID*' '*fusiontrack.py' '*engine*.py'
git grep -ilE 'query_reid|reid_model_reversible|REID_model|USE_SIMPLE_REID|build_transformer' dd698b5 -- ':!GPT_CONTEXT.md'
git -C /root/work/MeMOTR grep -in reid eb7a177 -- '*.py'
python -B recovery/reid09/audit.py
python -B recovery/reid09/check.py
python -B tools/context.py
python -B tools/context.py --check
python -B recovery/reid09/check.py --docs
```

初始版本、Git 远端查询、历史检索、脚本试算及提交版复算退出 0。MeMOTR grep 无命中返回 1。五表一致。上下文及文档须在归档齐备后复核。网页指纹为本轮内容，refs 行记录 git 引用输出的散列，候选源码为 raw 文件散列。临时材料不入版本库。

上下文第一次正式生成与检查均退出 0，11 份报告。文档齐备后 check.py --docs 退出 0，工作树保护比对和任务卡哈希核验退出 0。清单覆盖规则、审查代码、交接文档和本轮静态记录，排除其自身。跨轮修改 README 等文件后应回到归档版本验证。
