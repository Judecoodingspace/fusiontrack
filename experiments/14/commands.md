# 本轮复核与运行记录

UTC 2027-01-02，Linux，Python 3.10.13、torch 2.6.0。复现仓库根目录，正式代码 4d2b24de36d5f9d3668960e882df911d47e165fc。以下先重建注册元数据，使用13原生成器的固定离线随机副本及03已核验扩展导入路径。无前向、无权重文件读取。仅复算公开结果可直接运行最后两条并用 experiments/14 代替临时目录。

```bash
export CUDA_VISIBLE_DEVICES=''
T=$(mktemp -d /tmp/ft14.XXXXXXXX)
python -B recovery/forward13/prepare.py "$T/final"
python -B recovery/audit14/registry.py "$T/final" "$T/registry.json"
python -B recovery/audit14/audit.py "$T"
python -B recovery/audit14/check.py "$T"
python -B recovery/audit14/audit.py "$T" experiments/13/state.json
```

正式执行用 experiments/14 存放 JSON/CSV，初试与复验注册表 cmp 一致，上述各步退出0。输入契约为 JSON 对象，值依次是维度数组、torch 类型名、64位小写十六进制内容指纹。运行时禁用 Python -O。最后一条只输出分析，替换末参数仅接受可信清单。检查器重生成文件并用独立计数与布尔关系校验。外部动态来源不依赖该检查器。

- gh api repos/acs-coder/FusionTrack 及 branches、tags、releases、commits、issues?state=all、issues/2/comments、pulls?state=all，论文别名仓库与 git ls-remote --symref 交叉核对。Hugging Face /api/models?author=seanlxh123、/api/models?search=FusionTrack、/api/datasets/seanlxh123/FusionTrack/tree/main。curl -fsSL 获取 arxiv.org/html/2505.18727v2，以及 MeMOTR 固定 README 的七个 file/d 预览页（限制2000000字节、22秒，两次），仅保留标题与数字线索。均退出0。旧版本用 git log --all --name-only 和 git grep 查引用。配置提取用 yaml.safe_load 取 configs.json 列示字段；ast.csv 以各仓对应 models 文件的 ast.dump(ast.parse(text)) 默认输出 UTF-8 作 SHA-256。
- [退出记录](runs.csv)为归档前各本机命令组。local 末尾 README 许可关键词 grep 无匹配返回1，随后直接查 LICENSE。checks 误将已完成的旧清单校验输出文件当目录读取返回1，hist 重读确认。verifycode 搜索不含 module 或 query 的头摘要返回1，改以实际 events 及 state 核对。无分析样本剔除。兼容性异常均为人工元数据负例，无真实加载失败可报告。
- 正式本机 /tmp/ft14.4LaWTCyE，归档前约4.4 MiB，记录含原始网络响应、独立树、命令和退出码，Notebook 重建可能丢失。未写持久卷。以 sha256sum -c experiments/14/manifest.sha256 检查公开代码和本轮证据。基线 git ls-files -z FusionTrack_code experiments recovery 逐文件散列复核，官方 git --no-optional-locks status --porcelain 前后比对，暂存文件逐项白名单及敏感信息检查，发布回执独立保留。
