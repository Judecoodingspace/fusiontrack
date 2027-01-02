# 复验与材料索引

从研究仓库根目录运行。正式代码 6e47437297b4c2bc42d94c71d4db64c053253b39。先在机器的既有环境确认本地样本和第03轮扩展。run.sh 创建尚不存在的运行目录，逐个独立进程执行，导入 torch 前仅暴露卡0。复跑换新路径。

```bash
set -e
R=$(mktemp -d /tmp/ft17.XXXXXXXX)
G=recovery/supervision17
bash "$G/run.sh" "$R/final" D0 D1 D2 D3
python -B "$G/check.py" "$R/final" --write
```

单组可用同一命令只传 D0、D1、D2 或 D3；完整检查须四组。临时树独立，回退只需改用新 D0 或返回固定基线。未修改研究仓库生产目录。每组 variant.json 给出生成后的源码 SHA 和统一差异，公共前向改动见第13轮 minimal.patch。额外 original17.py 为 criterion 原字节副本，只用于独立再生固定输入。临时目录内的 .pt 仅为预测与轨迹，不读回。

公开复核需仓库中的第16轮公开 JSON，无需 PPU、torch 或原始数据。正式归档根目录含 matrix.csv 以及四个子目录，各自仅复制 JSON。以下命令均应退出 0。

```bash
sha256sum -c experiments/17/manifest.sha256
python -B recovery/supervision17/check.py
```

## 读表

- manifest.json 存八份数据的大小、SHA、数据 revision、第01轮标识。A0/A1 记录实际图像路径、尺寸、增强及重号框，场景固定 S10P1。单元 c0020 表示相机 c002 的首帧，即 00000001。physical 为原文件一基行号，parsed 为合法解析零基序号，数组下标为增强后行，local 是源 ID，obj_ids 为加偏移后的身份（诊断编辑只更改工作值）。受控修改在命名用例内，勿合入自然组。
- fixed 是固定历史回放，live 是组内真实两帧，positive 为受控首帧及其后续。层号 −1 为主输出，0–4 为辅助层。q 是查询索引，subset 是匈牙利返回的子集行，rows 映到全集。raw 为直接行及旧轨迹映射，final 为实际框监督。focus 内 used/direct 为 L1、1−GIoU、IoU。measured/reference 为整层 L1、GIoU损失、Focal。hist 每条是查询、处理后ID、logit、实际目标（0前景、1背景）、双精度分类贡献。历史分类只记录未填充查询，本组均无填充。
- totals 中 P 为旧前缀，F 正序，R 逆序，+相机与时刻表示该格增加加权分子256。calls 是实际任务模块每次的跟踪、身份、总值。state 是参数和缓冲区指纹、非空梯度数与运行模式。independent 为独立新建模型的两次完整记录哈希。
- cases 为受控身份、同框、翻转裁剪等。guard 为附列读取守卫。edge 内 first、second、one、both 为真实空张量结构，不是自然空帧。cells 元组为累计数量列表、累计分项、主层三项。数对键为纯标量。matrix 含每次干预的 S、参考系数、实测跟踪和目标系数。D0、D1 旧汇总通过第16轮 aggregate.extract 逐次执行，engine.json 给出提取代码、源码行及 AST 摘要。D2、D3 的新出口是直接运行的 models/clip17.py，没有改写旧 AST。

## 正式运行回执

2027-01-02 12:47:06–12:48:55 UTC，路径 /tmp/ft17.Bs4yzP90/final。顺序 D0、D1、D2、D3 的 prepare.py 和 run17.py 全部 0，写表及公开目录复核各 0。临时正式树 447 文件，含目录 279957455 字节。含试跑和检索记录，回读前约 472 MiB。持久卷新增 0。Notebook 重建后临时树可能丢失。用同版固定树、脚本与规则 57158 字节、八项输入 1533325 字节及已核验本地原生扩展再生，不依赖旧临时预测。下列是本次临时预测和轨迹文件指纹，不承诺重新序列化的容器字节恒定。

    ef493d7b6794ccfd61284443f13c60ccacc3d799aaa0f102a69df91ac7c86e52  D0/A0live.pt
    32cae3353f3a1cb25477b9127a6828e51179c7c40999f30535fa4c4ec92a7f93  D0/A0positive.pt
    be9f8841243d808f3ac8e38af8489d97d2a889b315b91120cd9b7a8d4bde8a05  D0/A1live.pt
    d60c201f5dfa0742ac6b7baeef263bb0b6ee5e0ab73dfb4e8d91e72355eb618a  D0/A1positive.pt
    2ba5c362e932698481440eb2d4b36068334a25f73f14c00afbaf7d2870a868d8  D1/A0live.pt
    76f3429e6a2ff63b16eea9baea52b7afaf84c7bf49dda715afcf1b43fa94f654  D1/A0positive.pt
    b471bc25a4ea974eb4209a40f9818373464786c62fe7c7fd5e401346b0171a6c  D1/A1live.pt
    124e9b0d20b6ad76c6d54e221b179234c34d5f70e0e392dac30ed7c1de45e970  D1/A1positive.pt
    ef493d7b6794ccfd61284443f13c60ccacc3d799aaa0f102a69df91ac7c86e52  D2/A0live.pt
    32cae3353f3a1cb25477b9127a6828e51179c7c40999f30535fa4c4ec92a7f93  D2/A0positive.pt
    be9f8841243d808f3ac8e38af8489d97d2a889b315b91120cd9b7a8d4bde8a05  D2/A1live.pt
    d60c201f5dfa0742ac6b7baeef263bb0b6ee5e0ab73dfb4e8d91e72355eb618a  D2/A1positive.pt
    2ba5c362e932698481440eb2d4b36068334a25f73f14c00afbaf7d2870a868d8  D3/A0live.pt
    76f3429e6a2ff63b16eea9baea52b7afaf84c7bf49dda715afcf1b43fa94f654  D3/A0positive.pt
    b471bc25a4ea974eb4209a40f9818373464786c62fe7c7fd5e401346b0171a6c  D3/A1live.pt
    124e9b0d20b6ad76c6d54e221b179234c34d5f70e0e392dac30ed7c1de45e970  D3/A1positive.pt
