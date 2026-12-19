# 2026-12-19 · 请求池、连续补充与轻量尾部

[上一轮](../dispatch/HANDOFF.md) · [模块用法](../../../../docs/online.md) · [报告](报告.md) · [看板](index.html)

## 当前状态和约束

研究目标是逐请求逐 token 选择 BF16 → W4A4，通过等上限合批改善 TPOT 和吞吐，同时控制尾延迟。与同引擎全量 BF16 和同阈值的共同退出配对。每次新 token 都从 BF16 开始，分数严格大于存为 BF16 的阈值时，从下一层切换。共同退出逐行锁存，等全批均通过才切换。两种方式都执行 16 层。深度按实际经过的 BF16 层数计算。不能固定退出层，不能私自改阈值，不能把累计输出窗口当作全程。这个目标尚未在所有负载上达到。

工作区主目录 ee，River-vLLM 的 main 基线 6b3b031，vllm-0320 基线 5df63a7，三轮在线实验都是本地工作区修改。每场采用独立版本快照。先读 River-LLM/HANDOFF.md、River-LLM/PLAN.md、上一轮交接，再检查进程、GPU1 可用显存、锁和已有目录。新增实验必须换名字。不要在已封存目录重跑生成脚本。

- 环境沿用 RTX 3090 GPU1、SM86、CUDA 12.9、驱动 575.57.08、Torch 2.13.0+cu129、vLLM 0.32.0、CPU 16–23。River Llama 3.2 1B Instruct，BF16 prefill、主干、残差、注意力，GPTQ G128 权重、G32 激活，贪心采样。门控和投影由同一版引擎运行。1,024 个提示取原始 GSM8K 五样本测试输入，扩充到 2,048 个不同提示时追加训练集按长度匹配的不同问题。大池重复实验仅复制最初的 1,024 个输入，每份有独立可写页。只读前缀共享见上一轮。
- 当前为 vLLM V2 worker 的独占解码实验。提前固定提示页与写入页，等待主机收到结束事件后才能复用同一提示槽。默认 CLI 行为未变。新提示的在线预填充、HTTP、KV 驱逐没有接入。含主机交付的实验也不含预填充。任务准确率未在此阶段测量。
- 每个实验用 station_launch.sh 在 GPU1 互斥锁内取快照、固定 CUDA 扩展目录并保存 source.sha256、command.sh、gpu.csv、pmon.log 和 status。第二行首项为退出码。以场次的 source 及其命令复现。先检查前缀 token、页号、首个生成 ID，再对每种模式、B、阈值预热 4 步。测量轮先正序、再反序，最后一轮只核验。各轮输出总数除以累计时间生成吞吐。P99 为每轮同请求相邻输出间隔分位数的均值，mean 以有效相邻输出对加权，req_tpot 先按请求求均值。固定步数忽略 EOS，分波和在线补充按实际 EOS 停。检查输出位置、预算、先后关系以及每次主干发射和结果返回均不超过 B。
- 常规测试以 GPU globaltimer 从首次准入到最后有效输出为准，包含排队、尾批、采样及回流。定长另外报告有效输出序号 10% 至 70% 的窗口，按整批边界取舍。分波按 128 个请求一组、每条 10 至 40 步、固定时间表重放。@budget 仅改变输入就绪队列的排序。同策略比较时基线亦采用相同排序。
- closed02 每个提示槽依次有三个请求。前两个预算按固定种子拆分，共 16 步，第三个预算 16 步。收到终止事件才补入同提示的新请求，允许 EOS。pipeline=2，使用主机 perf_counter_ns。从首次提交前到最后一条输出完成处理，包含描述符、主机收发、在线反馈和排空。另取输出序号从 4P 后到 16P 的公共窗口，记录实际在途、覆盖和补充次数。三轮逐位置核对有效长度、输出与深度，不把不同引擎产生的 EOS 当成等长。主机指标和普通 GPU 时间表分开比较。

## 变更与场次

- pull01 验证策略 21 至 23。短输入下利用尚未完成的行数判断是否继续推进，不因输入短就封闭整轮。对各层计算下游能补出多少结果，按需提前推进短队列。
- compact01 引入 7 路 CUDA Graph 分支。满批且已在前 4 层内切换时，只保留那些起点差异，余下纯 W4A4 直接跑完。全组前 9 层无切换时跳过这些早期入口。其余场景保留通用路径。和上轮 scale01 重合的 368,640 个位置精确匹配。
- budget01 为三条路径增加同一输入排序，最长剩余预算优先，达到等待上限后年龄优先。默认关闭。没有读取未来 EOS。
- encoding01 是独立 CUDA 微基准，reference.cu 留存旧实现，variants.py 生成 variants.cu，encode_bench.py 编译。每种形状 12 套输入和权重，检查 3 种投影结果、最后一套激活的有符号和以及缩放因子。每轮先回放 1 次再计时 10 次，每次 12 个投影，CUDA event，17 轮打乱后取中位数。us1 至 us3 为旧实现、普通整数打包、PTX 打包，us4 至 us6 对应仅量化打包。sum_encoding.py 按 B 汇总四个投影。
- sparse01 将 PTX 打包用于全部 W4A4 路径，增加连续调度策略 24、25。队首超期时，如同一退出深度有一整批且其他深度合计至多半批，将首尾小组拼在同一个多起点的 W4A4 结果组里，余量用该整批填满。25 在下游缺行时也推进达到八分之七的主干队列。和 compact01 重合的 286,720 个位置精确匹配。
- closed02 起 LiveDecode 预提交模式用锁页内存异步复制描述符，避免补充请求时同步等待所有未完成扫描。调用方仅能复用已交付终止事件的槽，先复制环形描述符再发布尾指针。

## 入口

以下命令在本目录的独立副本内执行。先将 NEW 前缀换成未使用的目录名。若需精确复现历史实验，恢复该目录中 source 里的对应脚本和模块，在新的工作副本用 command.sh 中的参数执行。

```bash
python3 -B run.py NEW_PULL --b 64 128 --t 50 80 --n 1024 --steps 40 --traffic waves --eos --policies 13/200 20/200 21/300 22/300 23/300 22/600 --rounds 1
python3 -B run.py NEW_COMPACT --b 64 128 --t 50 60 70 80 --n 1024 --steps 20 --traffic fixed --policies 13/200 15/100 --rounds 1
python3 -B run.py NEW_BUDGET --b 64 128 --t 50 80 --n 1024 --steps 40 --traffic waves waves@budget150 waves@budget300 waves@budget800 --eos --policies 13/200 23/300 --rounds 1
bash station_launch.sh NEW_ENCODING encode_bench.py
python3 -B run.py NEW_SPARSE --n 1024 --steps 20 --traffic fixed --b 64 128 --t 50 80 --policies 13/200 15/100 17/200 24/100 24/200 25/200 --rounds 1
python3 -B run.py NEW_CLOSED --n 2048 --steps 16 --traffic closed --b 64 128 --t 50 60 70 80 --policies 15/100 25/200 --rounds 2 --eos
```


## 后续场次与验证

- closed01 误将离线对照编号 0 传给在线会话，参数校验在首次计时之前终止。实验脚本改为对照模式传入有效编号 4，控制路径内部仍按 0 运行。失败快照保留，仅用 closed02 统计。test_closed.py 覆盖三种模式、变长和 EOS 补充。
- scale01 用 P=1,024 和 6,144 做同输入配对，后者把每个提示复制六份，生成 16 步。两组共用分配上限，既减少环境差异也能验证小池不会访问其余页。wide01 单独看 P=4,096、B32 与 B256。两个场次均使用策略 15。
- stream01 提交在线请求并复用槽，策略 25、wait=200、budget_wait=150，三条路径同排序。再比较预提交 1、2、4 轮的主机吞吐。末段在物理 B16、仅一行有效的串行对照下逐位置比较。候选同样在物理 B16 时要求完全相等。真正扩大行数后的数值差异单列于 alignment.csv。
- 验证命令如下。所有 source.sha256 在工作区根目录验证，单元测试和 wheel 的清单在各自目录内验证。GPU1 锁一次只能启动一个进程。final.sha256 在本目录内检查。workspace.sha256 对照封存当时的工作区，后续源码变更应以各场 source 为准。

```bash
python3 -B scale.py NEW_SCALE six 2
python3 -B scale.py NEW_WIDE large 2
POOL_KV=4.75 bash station_launch.sh NEW_STREAM integrated.py 40 1 '[["interactive",512,64,70,256,25,200,"live",1],["alignment",128,64,70,128,4,8,"fixed",0]]'
bash station_launch.sh NEW_LAYOUT encode_bench.py layout
python3 -B -m unittest -v test_service test_live test_closed
bash regression.sh NEW_REGRESSION
bash package.sh NEW_PACKAGE
```

## 重新汇总

在独立副本执行。核验脚本需要原工作区目录结构、权重与上一轮冻结数据。指标统计排除额外的核验轮。

```bash
python3 -B audit.py pull01 compact01 budget01 sparse01 scale01 wide01
python3 -B plateau.py compact01 sparse01 scale01 wide01
python3 -B fragmentation.py compact01 sparse01 scale01 wide01
python3 -B review_closed.py closed02 closed03
python3 -B refill_check.py
python3 -B review_stream.py stream01
python3 -B sum_encoding.py encoding01
python3 -B sum_encoding.py layout02
python3 -B tables.py
python3 -B effects.py
python3 -B board.py
bash render.sh
python3 -B verify.py
```

## 补位与压缩测试

- closed01 是早期失败的会话入口验证。closed02 是第一次完整的主机补位对照。closed03 额外比较策略 15 的 align_refills 开关，其他参数不变，使用 `python3 -B scale.py NEW_FEEDBACK feedback 2`。其中 aligned 允许等待预提交轮数减一，本场为一次扫描。共同和全量直接沿用同场各自的基线。单独记录超过 200 ms 的间隔次数，不能用它代替 P99。inclusive_mean 额外纳入每个槽位初次提交及再次提交至第一个输出的间隔。所有槽位的这些间隔与普通间隔相加，必须等于各槽最后完成时间之和。
- 早期的 package01 对应 scale01、stream01 和 closed02 的线上模块。package02、regress01、wide01 和 closed03 加入可选的轮次交界补位等待。两个版本只有 online.py 和 online_ops.cu 不同。默认行为不启用等待。regress01 运行最新代码的包测试。
- layout_variants.py 和 encode_bench.py layout 单独试验按组存放重复修正项。layout01 的主机解包校验把 64 个 32 位字当成了 128 个，首次形状检查即中断，未纳入数据。layout02 修正偏移后重跑，不改内核。每个 16×32 激活块的低位与修正值、缩放因子从 576 字节变成 384 字节，另测了补齐到 512 字节的布局。比较的是实验性临时存储，与永久权重、KV 及模型位宽无关。

## 本轮结论与后续

正式代码仍在 River-vLLM 工作区，在线模式使用前读 docs/online.md。所有本轮 GPU 场次和独立核验均已结束。两个调试失败的原场次保留日志，成功重跑为 closed02、layout02。未将压缩激活暂存的原型装入正式模块。轮次补位用 `pool.session(mode="pool", batch=128, threshold=0.8, policy=15, wait=100, pipeline=2, align_refills=True)`，关闭时与原策略 15 对应的跨版本位置共 1,179,621 个，生成结果、实际退出层和扫描次数一致。开启后有些分组发生变化，见 refill.csv。

合批优先采用 15。大池下 0.60、0.70 和 0.80 在 B32、64、128、256 的已测配置均在吞吐及平均 TPOT 上胜过两个基线。0.50 时，B32 和 B64 仍低于共同退出，闭环补充 B64 和 B128 也不稳定。对到达分波和不同形状的任务质量不能外推。新的尝试应以 B64、0.50 的启动与队列状态传输开销为优先，另测 B32 的压缩激活及 B64 的 Gate/Up。禁止覆盖历史场次，延续同一执行上限、同一阈值、相同请求池和主机交付的公平对照。不要把单轮微基准当成模型加速。
