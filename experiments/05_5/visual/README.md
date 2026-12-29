# 核验图｜S11P1 双机第 91–94 帧，候选编号 2

先看固定窗口。每行一个帧号，左半 c001，右半 c002。每台相机左图标框，右图保留未叠加的画面。青色四角为当前标注，橙色十字固定在该机第 91 帧的框中心。F 是帧号，L 是该帧原标注行号。

![两机固定窗口对照](fixed.png)

同机窗口固定在原图左上角坐标 (920,438) 和 (655,800)，均为 290×180 像素。可对照路面标线与车顶位置，区分车辆相对背景的变化和画面整体偏移。两机像素坐标不能直接相减。

![跟随候选框的局部外观](S11P1_2.jpg)

第二张图沿用 05.5 的随框裁剪与缩放，只看外观。请分别报告同机连续性、跨机身份的支持与冲突、无法判断的部分。编号相同不能证明同车，帧号相同不能证明同步。若无法打开图片，请明确说明，不依据标题猜测。

[05.5 数据审查报告](../report.md) · [原始发布与使用条款](https://huggingface.co/datasets/seanlxh123/FusionTrack/blob/413fab5858857b2c3d6157a0f00e47408f56d54c/README.md)

来源为 Li, Xiaohe，Li, Pengfei，Zhang, Kaixin，Li, Jiahao 和 Fan, Zide，FusionTrack: Collaborative Multi-object Tracking with Arbitrary Multi-UAV，UAV_V 训练集。两幅派生图仅作非商业科研核验，沿用 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)。处理包括裁剪、拼接、缩放或叠加标记，未改写原始标注。
