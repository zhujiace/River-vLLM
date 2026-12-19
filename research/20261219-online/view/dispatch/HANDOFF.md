# 2026-12-19 · 在线解码队列第二轮

目标继续有效。按每个请求每个 token 的真实门控决定 BF16 → W4A4 切换，固定阈值、相同批量上限、相同请求池与同引擎全量和共同退出配对。全程总吞吐、同请求平均 TPOT、P99 和最慢请求一起看。门控是严格大于，阈值取 BF16 值。共同退出用同一门控，锁存各行已通过的状态，等全部通过后再一起切换。每次都执行完 16 层，平均退出层为实际执行 BF16 的层数。

## 当前实现

- 工作区根目录为 ee，正式代码位于 River-vLLM，main 基线 6b3b031，vllm-0320 基线 5df63a7。前后两轮在线实验均为本地未提交修改。实际版本以每场 source.sha256 为准。沿用上轮的模型、输入和计时方法，见[上轮交接](../online/HANDOFF.md)。不得覆盖上轮文件。
- 放在 CUDA 图内的门控分流与下一层发射合并。W4A4 起点队列采用半个 warp 的前缀和选组。12、13、15 分别为同起点整批、跨轮回流、按最老队首选择深度排序的对齐批。17、18 用后续就绪量决定哪些主干小批次必须推进。19、20 在输入不足时先用已退出的完整结果组补充下一次输入，20 还按年龄重排余组。没有通过改阈值、固定退出层或增加单次计算行数来获得收益。
- 无混合投影的专用 worker 可只保存低精度重排权重。适配器使用 QueueLayer(tail_only=True)，保留原生 BF16 模型，跳过本来供混合投影使用的 60 个 BF16 副本。常规混合推理仍保留副本。stream01 起额外测试在本轮只剩 W4A4 和采样时跳过整个主干调度分支。新到请求排在本轮之后，轮次号仍然增加。
- LiveDecode 的 pipeline 默认 1，选 2 或 4 可让 GPU 继续扫描，同时主机消费上一轮。所有复制和图回放在同一 stream 上按顺序发出，每轮独立锁页缓冲区和事件。交付终止事件后才允许复用同一提示槽。调用方仍需提前准备 KV 页，外部 HTTP 请求、运行时预填充新提示和原生 KV 驱逐尚未集成。使用示例见[模块文档](../../../../docs/online.md)。

## 方法

RTX 3090 GPU1，SM86，驱动 575.57.08，CUDA 12.9，Torch 2.13.0+cu129，vLLM 0.32.0，CPU 核 16–23。Llama 3.2 1B Instruct，BF16 prefill 和主干，权重 GPTQ G128、激活 G32，注意力、残差保持 BF16。每个请求五样本 GSM8K，前 1,024 个取同一测试集合，再 1,024 个由训练集不同题目匹配长度。4,096 并发的专项对照只用前 1,024 个题目，按相同顺序各四份，复用完整提示页，独立分配含部分提示的最后一页和所有写页。提示的前 46 页须经全部层逐值比对方可跨题共享。每个 worker 从 vLLM V2 BF16 prefill 校验下一位置、首枚生成 ID 和页表后开始测 decode。每种模式、B 和阈值预热四步。各场次依次在同一张卡上运行，pmon.log 检查仅一个活动计算进程。多个常驻空闲进程仍占用显存。

计时从设备首次准入到最后一次有效输出。包括内部排队、空扫描、到达间隙、贪心采样与回流、排空。预填充和图编译均在计时区间外。对普通测速，主机每至多 24 次回放检查状态，记录墙钟；正式数据使用设备 globaltimer。每轮每个模式每个请求生成独立的时间、ID、实际层数和进出轮次。首轮正序，若有第二轮则反序，末轮只核验。速率取总输出除以总历时，P99 和均值按测量轮取平均。TPOT 用同一请求相邻有效输出，req_tpot 先按请求取均值。first_p95 和 end_p95 为从计划释放到第一次和最后一次 decode 输出，不含预填充。分波使用每 128 条一组的释放时刻、10–40 步独立预算和 EOS，报告完成请求数速率以检查长度变化。固定步数测试不提前按 EOS 停止。

plateau.py 单独检查定长、全池同时准入的场次，预先选共同的累计有效输出 10% 至 70% 区间，边界按整组时间戳划分。记录仍在途数、区间内收到过输出的请求数及单请求最少、最多步数。区间 TPOT 以落在窗口内的后一个 token 计入。不能用该区间代替全程。profile01 带独立设备计时点，会扰动执行，不能作为普通测速。

## 重跑

先读 River-LLM/HANDOFF.md 和 PLAN.md，检查活动进程、GPU1 和已存在的目录。在本目录运行以下命令，名称换成未占用的名字。对于旧版，使用原场次的 source 快照和 command.sh 另建目录。station_launch.sh 取得 GPU1 独占锁后复制调用端和正式模块源码并记录硬件与哈希。根目录执行 sha256sum --quiet -c bench/results/river-vllm-dispatch-20261219/model.sha256 检查模型与工具依赖。

```bash
python3 -B run.py NEW_LONG --b 64 128 --t 50 60 70 80 --n 2048 --steps 40 --traffic fixed --policies 13/200 15/100 --rounds 2
python3 -B run.py NEW_WAVE --b 64 128 --t 50 80 --n 1024 --steps 40 --traffic waves --eos --policies 13/200 17/100 17/200 18/200 --rounds 1
POOL_KV=4.75 bash station_launch.sh NEW_STREAM integrated.py 40 1 '[["interactive",512,64,70,256,20,200,"live",1],["alignment",128,64,70,128,4,8,"fixed",0]]'
python3 -B scale.py NEW_COPIES copies 2
python3 -B scale.py NEW_WIDE wide 1
python3 -B -m unittest -v test_service test_live
bash regression.sh NEW_TESTS
bash package.sh NEW_WHEEL
```


## 运行清单和检查

- profile01 为优化前的诊断。fusion01 与上次 order01 使用相同工作量，核对有效位置 532,480 个。demand01 测试分波按需推进。refill01 测试 2,048 个不同提示下的下游补批。long01 省去重排副本后测试 40 步长负载。前四者随各自快照保留。
- stream01、scale01、wide01 使用同一版模块，包含主机预提交和跳过纯尾部扫描时的主干分支。scale01 的 1,024 请求子集与 fusion01 的重合配置共 368,640 个位置，用 verify.py 检查三项完全一致。stream01 内先核对在线提交、反馈和复用，再测试 1、2、4 轮预提交，之后用前 128 条提示的 12 步对比单活跃行和批量。初次捕获、预填充、独立正确性检查均不计入交付速率。delivery.py 两轮计时包含主机提交和结果处理，使用 perf_counter_ns。regress01 为包回归，package01 为 wheel 和逐文件校验。
- 对每一场，command.sh 给出实际命令，status 的第二行开头为退出码，gpu.csv 和 pmon.log 给出显卡与活动进程。source.sha256 从工作区根目录检查，regress01 和 package01 的哈希在各自目录内检查。合并分析时需在新目录操作，不覆盖已封存的结果。plateau.py 的基线键包含同时在途请求数，避免同一场次不同 P 混用。board.py 和 render.cjs 生成单文件网页并验证桌面和手机视口。

```bash
python3 -B stages.py profile01
python3 -B audit.py fusion01 demand01 refill01 long01 scale01 wide01
python3 -B plateau.py fusion01 refill01 long01 scale01 wide01
python3 -B fragmentation.py fusion01 refill01 long01 scale01 wide01
python3 -B check_live.py stream01
python3 -B review_stream.py stream01
python3 -B tables.py
python3 -B verify.py
python3 -B board.py
bash render.sh
```

## 结论和下一次优先项

同样的请求分布，扩大 P 时 0.70、0.80 受益最明显。B128、0.80 下，按最老队首重排时从 P=1,024 的 −0.70% 提升到 P=4,096 的 +3.96%，对照均为相同 P 的共同退出。平均退出深度几乎不变。每 128 枚输出的额外层调用数从 1.719 下降到 0.419。大池平均 TPOT 也由 66.8 ms 升至 255.4 ms。2,048 个不同提示的 40 步测试中，B64 和 B128 的 0.60、0.70、0.80 全程都同时胜过两种对照。策略 13 对吞吐有利，策略 15 对等待更均匀。真实反馈的专用 worker 可先测 pipeline=2。

目标仍在进行。0.50 的共同退出很早，B64 大池时仍未胜出。分波变长时 0.80 的实际加速不足。可优先减少已满足整批条件时的图分支和元数据搬运，并在变长负载的排空期降低稀疏 W4A4 层成本。任何改动都需要同配置复测 TPOT、P99、完成请求数速率与真实退出层。检验串行质量时需另做足够长的任务评分，不能把相同形状下事件一致解释为不同形状生成质量等价。

## 封存状态

所有场次均已结束，退出码均为 0。六场普通对照共 90 个动态配对项，另有独立分段计时、串行对齐与流式交付。模块 28 项和实验脚本 7 项通过，wheel 内 27 个源文件已比对。见 verified.log、review.log 和 render.log。当前目录运行 `sha256sum --quiet -c final.sha256` 核验归档内容。在工作区根目录运行 `sha256sum --quiet -c bench/results/river-vllm-dispatch-20261219/workspace.sha256` 核对封存时的代码和索引，后续修改应另开实验目录。
