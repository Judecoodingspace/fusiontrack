# 14 轮勘误 · 2027-01-02

原文保留。两条均由网页端审核提出，经本轮按 41ae2f27254c3ffbba4e57f13cf7d1f31a6d1f02 和已装 PyTorch 2.6.0 复查。仅源码证据，未试载。

1. 撤销[补齐别名会回写初始化值的推论](../14/weights.md)。[models/utils.py](../../FusionTrack_code/models/utils.py) 159–160、224–231 将本地状态直接放入缺键位置，区别于前面映射的 clone。torch/nn/modules/module.py:2115、2150 说明默认 state_dict 浅拷贝并用 param.detach()，torch/_tensor.py:782 明示共享存储。load_state_dict 默认 assign=False（2474），通常走 2438 的 copy_。设共享对象为 P，源为独立 X 与 P.detach()。先写 X 时后者已经同步看到新值，再对自身复制不会恢复旧值；反序则最后写 X。两个独立冲突源、独立克隆旧值或替换对象不能套用此论证。仍须在补齐前列原始缺键、按共享组查冲突，并在加载后核实指纹，不能只报补齐后覆盖率。
2. 撤销[尺寸可能沿用前一循环最后视角](../14/tracks.md)这一具体风险。[submit_engine.py](../../FusionTrack_code/submit_engine.py) 355–363 每次进入当前 view 均从 dict_data[view]["imgs"] 重新取得 ori_image，使用其 shape[1:3] 算面积。本轮两路都是同尺寸，局部过滤不验证完整提交程序的异尺寸解码、缩放和映射。
