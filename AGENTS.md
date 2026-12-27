# 新 Notebook 的 Codex 交接约定

1. 开始时读取 README.md、STATUS.md、HANDOFF.md 和最新轮次 report.md。检查当前分支、HEAD、工作区和目标远程。保留未提交工作，避免改动原始官方仓库。仅按研究者当轮指令开展实验。
2. 默认只使用一张 PPU，导入 torch 前设置 CUDA_VISIBLE_DEVICES，进程内确认型号和数量。不要使用占位模块或用参考实现冒充原生算子。未授权不启动训练、全量下载、安装升级或下一阶段。
3. 每轮把原始日志、输入、命令、补丁和校验信息留在 /fusiontrackdata/results/ 下独立时间戳目录。仓库 experiments/两位轮次/ 放 brief.md、report.md 和可公开证据。完整报告写明目标、版本、命令、配置、判据、数值、失败、限制、源码行号和下一步。简报写成独立可讨论的中文，不依赖本机路径。不要覆盖历史失败。
4. 更新 README.md 的实验索引和 STATUS.md。先记录代码提交，再在报告中引用该提交。运行 python -B tools/context.py 和 python -B tools/context.py --check。生成的 GPT_CONTEXT.md 不手工编辑。记录网页版讨论中的建议和用户确认的决定，明确哪些仍是假设。
5. 按用户要求将每轮完成的代码与完整结论同步至 Judecoodingspace/fusiontrack 的 main。仅暂存明确文件，检查新增内容、许可和敏感字段。排除密钥、令牌、私网代理、数据集、权重、二进制扩展和运行缓存。禁止强推或推向官方仓库。使用 bash tools/publish.sh；远端分叉或认证失败时保留 bundle 并报告，不能声称同步成功。用户后续限制优先。

6. 每轮收尾，在生成上下文前将下一轮的讨论稿保存到 discussions/目标轮次.md（两位数字，如 discussions/05.md），保留历轮稿，更新 README.md 的入口。写明已验证证据、失败、选项、待决问题和边界，讨论不代表执行授权。tools/context.py 会将下一轮讨论稿置于 GPT_CONTEXT.md 开头。与实验归档一起发布，核对远端提交并回读上下文。除非用户另有交付要求，成功后仅给一句可直接复制给网页版 GPT 的中文提示词，附已核验的 GPT_CONTEXT.md 原文链接。失败时如实说明，勿提供失效链接。
