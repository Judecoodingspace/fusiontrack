# 两份模型文件与真实兼容性

引用简称同[路径表](call_paths.md)。仅据文件和程序推演，本轮不下载、不反序列化、不宣称任何真实键存在。

|位置|行为|风险或反证|
|---|---|---|
|T:763–784，models/utils.py:13–28、128–129|经 get_model 去分布式包装，主进程按轮存 model_checkpoint_{epoch}.pth，含 model、optimizer、scheduler、states。多视角且达到阶段才另存 reid_checkpoint_{epoch}.pth，含状态、优化器和调度器槽为空|主文件的优化器可能含独立模型参数组。两文件不表示两份状态可任意拆换。README.md:107–132 的示例不能证明存在对应发布物|
|T:587–603|RESUME1 有效才进入主恢复分支，按 RESUME_SCHEDULER 恢复主优化器和调度器或步进。RESUME2 在同级另判多视角与非空路径，不依赖 RESUME1|两次加载都传 train_states，后一次可覆盖 start_epoch。占位路径不等于权重可取|
|S:698–748|目录下 train/config.yaml 决定主干与数据集，SUBMIT_MODEL1 进主模型，多视角另以提交 config 构建身份模型并加载 SUBMIT_MODEL2|不核验两文件轮次。提交的 M:52 默认线性共享与训练的双 MLP 状态不同|
|models/utils.py:31–112|取顶层 model，主进程默认 strict=False，提示缺失和多余键。遇 size mismatch 再按现有键和形状筛选宽松加载，其他异常另判。随后按需加载优化器、调度器、更新 states|没看到通用 module. 剥离。打印成功不能证明完整匹配，严格参数也可能遇形状回退|
|models/utils.py:155–231、M:418–430|预训练路径另有检测头裁切、查询改名、缺键补当前状态。M 自带的 load_param 有前缀处理|不能把这些行为移植到 S 的通用加载调用上|

若 F:55 接收含参数或持久缓冲区的模块，主文件可能带 query_reid.*，无前向也成立。删去后可能产生冗余键，补错会产生缺键或错形状，优化器位置映射、分布式未用参数、后续随机初始化也可能变化。训练的 forward_mlp.*、inverse_mlp.* 与提交的 shared_weight、shared_bias_fwd、shared_bias_inv 为源码预测。共有的 reid_mlp 在两种构造均存在，不能由辅助映射不同推断推理特征一定不同。

真正恢复需要同版本作者代码、训练和提交配置、两份配对文件的可信键名与形状清单、阶段和优化器分组、严格加载结果及相同输入基准输出。当前权重证据不足，真实加载未测。
