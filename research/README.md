# River-vLLM 实验与实现记录

[返回项目首页](../README.md) · [安装与模型导出](../docs/installation.md) · [逐请求接口](../docs/online.md)

这里保留了各阶段的实现说明、命令、消融和性能数据。各期所用的量化方式、批量、计时边界与质量评估不同，请在同一组实验内比较。下文的命令均从仓库根目录执行。

## 按主题查阅

[2026-12-22 三路动态退出与跨批合并](20261222-three-depths/README.md) 对比第 4、8、12 层离散动态退出、逐层动态退出、共同退出和 BF16 的定长吞吐与 GSM8K 自然解码效率。

[2026-12-21 全词表贪心采样与 W4A4 尺度复用](20261221-decode/README.md) 包含 B64、B128 三版本配对实测、生成质量核验、交互看板和原始数据。

[2026-12-20 通用 W4A4 执行路径与共享前缀注意力](20261220-w4path/README.md) 包含不依赖指定退出层的优化、B64/B128 同引擎对照、独立 KV 页消融和可恢复的原始轨迹。

[2026-12-19 逐请求动态合批与在线调度](20261219-online/README.md) 包含六轮完整实验、同引擎对照、看板和分卷快照。

[逐请求退出方法图](../docs/figures/river-queue/README.md) 展示 BF16 主干分流、按退出深度排队和 W4A4 尾部合批。附[英文论文图](../docs/figures/river-queue/overview.pdf)、[中文分步演示](../docs/figures/river-queue/walkthrough.html)和 B64 实测轨迹。

[2026-12-19 逐请求 W4A4 与同层队列存档](20261219/README.md) 包含解码实测、自然生成质量、队列仿真和可恢复快照。

[2026-12-17 至 18 日研究存档](20261218/README.md) 包含退出后的轻量化实验、W4A4 异构核、联合编码、嵌套残差及逐请求退出轨迹。实验实现与默认引擎分开保存。

[实验接口 · 在线逐请求解码队列](../docs/online.md) 支持在 vLLM worker 内动态提交已预填充请求、流式返回 token、按层合批及等待期限控制。[三路动态退出](../docs/online.md#三路动态退出)可将来自不同输入批次的行分别合并到第 4、8、12 层的队列。原[两路实验接口](../docs/online.md#离散动态退出)仍可复现。

## 默认解码策略

0.50、0.70 和其他阈值共用 `latched` 解码图。每步从 BF16 开始，在第 1–15 层比较相邻残差状态的余弦相似度。每个有效行首次严格超过阈值后保持通过状态。本步所有有效行均通过时，整批从下一层开始执行连续 GPTQ W4 尾部，使用实际 BF16 深度对应的输出 RMSNorm。每个新 decode 步重新判定。

Python 和 CLI 默认选择这条路径。`--threshold` 控制相似度比较。历史实验可显式指定 `--decode-graph direct`（同层同时过线，立即切换）或 `--decode-graph ifelse`（同层同时过线，晚一层切换并重叠判定）。两种历史路径可用于复现此前的测量。 [运行方法](#运行方法) · [性能结果](#性能结果)

### 实验选项 · 批内逐行精度切换

`--decode-graph hetero` 为每个有效 decode token 独立选择 BF16 前缀长度。第 d 层首次严格过线的行从第 d+1 层起使用 GPTQ W4。每个新 token 重置判定。所有 16 层都更新 KV。使用下文的同一 checkpoint 和编译环境，首次运行还会用 NVCC 编译异构投影扩展。

```bash
python -m river_vllm --model models/river --decode-graph hetero \
  --threshold 0.50 --capture-sizes 64 --batch-size 64 --max-tokens 32 --async-scheduling
```

Python 接口传入 `build_llm(model, decode_graph="hetero", threshold=0.50, capture_sizes=(64,), async_scheduling=True)`。默认仍为同步调度。上面的 CLI 重复同一提示，通常会同时切换。测量逐行差异时，给 [measure_exits.py](../tools/measure_exits.py) 提供一个 JSON 数组，每条请求一个提示字符串或一组 token ID。工具先预热，再计时，最后独立重放核对输出并统计深度。要求该批一次完成 prefill，且每一步均为满批。

```bash
python tools/measure_exits.py --model models/river --prompts prompts.json \
  --decode-graph hetero --threshold 0.70 --tokens 128 --repeats 2 --async-scheduling
```

逐行实验以 `tpot_ms` 为主要速度指标。每个请求用末个与首个输出 token 的时间差除以生成长度减一，再对请求取平均。`round_tpot_ms` 保留各轮均值。工具同时记录首 token 延迟 `ttft_ms`、各轮整批耗时和吞吐。预热与退出深度审计在计时窗口外进行。

可在上述命令增加 `--stream-policy adaptive`，或在 Python 传入 `stream_policy="adaptive"`。默认值 `off` 保留原逐行 kernel。双流仅用于 `hetero` 的 B64/B128 解码图，需要实际的不同提示触发混合路由。策略按图容量 B 和剩余 BF16 行数 H 选择子批，层号从 1 开始。

| 策略 | 进入双流的混合层 | 其他层 |
|---|---|---|
| `sparse` | 第 2 层，1 ≤ B−H ≤ 8 | 原逐行实现 |
| `adaptive` | 包含 `sparse`，另在第 3 层且 B/2−16 < H ≤ B/2 时启用 | 原逐行实现 |

[双流实现](../river_vllm/streams.py)在 GPU 上按当前层分组，分支使用独立的槽位映射访问同一套分页 KV，层末合流。下一步由 vLLM 统一采样和调度。`--async-scheduling` 独立控制 vLLM 的调度重叠。请求跨 token 超前仅做过仿真。双流改变了投影内核及归约顺序，可能影响退出深度和生成内容。RTX 3090 实测中只有 B128、0.50 在独立运行与同引擎复测中均有小幅收益。B64 和 0.70 建议保持 `off`。

在上述命令加上 `--compact-bf16` 可试用 Gate/Up 无损权重压缩，Python 参数为 `compact_bf16=True`。该选项默认关闭，仅支持 `hetero` 和 64、128 的捕获容量。混合层以 64×16 分块保存 BF16，遇到指数超出范围的权重就保留整块原始位。CUDA 在寄存器中还原 BF16，B128 还会让相邻两个 16 行分块共享同一次权重读取。原始 GPTQ W4/G128 权重和门控判定不变。建议使用相同提示和调度配置分别测量开关两种状态，B64 的解码可能变慢。

- [GPU 路由](../river_vllm/row_decode.py)只在混合层拆分投影。QKV、O、Gate/Up 和 Down 复用同一行映射。全部过线后停止判定。容量 64 的全 W4 尾部使用专用 QKV 与 O 投影，其余尾部投影使用 Marlin。混合 prefill/decode 和未捕获的步骤由 Eager 路径逐行处理。
- [CUDA kernel](../river_vllm/hetero.cu)在同一网格中交错执行 BF16 与 W4 矩阵乘法，FP32 累加后按原行号写回 BF16。混合层融合 SiLU、门控乘法及 Down 输入打包，Down 直接写入两条分支共享的输出缓冲。第二套权重排列在加载时生成，1B 模型额外常驻约 2.12 GiB，图池另计。
- 每层只执行一次 Attention。逐行图容量至少 64 时使用[分页 GQA](../river_vllm/paged_gqa.py)，每组 4 个查询头共享读取 KV。vLLM 管理 KV 写入和页表，prefill 使用原 FA2。大于 65,536 个位置的 BF16 前向分块执行 MLP。普通无偏置 TP1 推理每块 32,768 个位置，复用输入缓冲。其余情况每块 16,384 个位置。
- `hetero` 和 `latched` 的容量上限为 128，超过 64 时 KV 预算从 2 GiB 提高到 4 GiB，调度上限为 106,496 token。长提示仍可能触发分批。建议仅捕获所需容量。历史 `direct` 和 `ifelse` 最多支持 64 行。
- 仅验证了 RTX 3090、TP1、部分 1–128 行形状和本仓库导出的对称 W4/G128 模型。逐行选项要求各深度输出 norm 权重相同，且各层两套 norm 一致。浮点归约顺序可改变阈值附近的选择及后续生成。

#### 2026-12-15 高批量复测

单张 RTX 3090，Llama-3.2-1B-Instruct，每个请求固定生成 128 token。吞吐包含 BF16 prefill。主表全部使用异步调度，每个进程预热后计时两轮。B128、0.70 将三个方法按正反顺序各测一次，合并四轮结果。

**四档异步吞吐的实测均值都高于共同退出和全 BF16。** 0.50 时，B64 达到 3,481 token/s，较共同退出和全 BF16 分别提高 2.97% 和 5.41%。B128 达到 3,636 token/s，分别提高 1.32% 和 1.82%。

0.70 时，B64 和 B128 的平均 BF16 层数分别从 9.52、10.15 降到 3.19、3.18，吞吐较共同退出仅提高 0.77% 和 0.24%。B128 两次独立测量的逐行均值都略快，合并后比全 BF16 快 0.39%。这些差距小于部分轮次的波动，无法据此保证稳定加速。

GSM8K 前 256 题以同阈值 B1 串行为质量参照。0.50 两档的宽松与严格答对数均未下降。0.70 两档宽松少答对 2–3 题，严格少答对 5–6 题，质量等价尚未证实。四组自然生成与上轮逐行版全部逐 token 相同。当前建议优先尝试 0.50。

[分轮实测与质量核验](../docs/tuned-batches.json) · [优化前数据](../docs/high-batch.json) · [优化前图表](../docs/high-batch.png)

![退出深度、吞吐与后续 token 耗时](../docs/tuned-batches.png)

[2026-12-14 初版逐行实现的分轮结果](../docs/hetero-measurements.json) · [初版对照图](../docs/hetero-comparison.png)

### 实验选项 · BF16 和 W4A4 就绪队列

`--queue-policy tiles` 让同一层内的 BF16 行和 W4A4 行在一个 CUDA 网格内执行。GPU 使用稳定的行索引，混合投影按原行号写回，注意力和 KV 沿用原槽位。BF16 队列清空后，图可以跳过剩余的门控。第 2、3、5、8、11 层后的检查只判断队列是否已空，每个请求的首次过线层仍由当前 token 的余弦相似度决定。

```bash
python -m river_vllm --model models/river --decode-graph hetero \
  --queue-policy tiles --threshold 0.60 --capture-sizes 64 --batch-size 64 \
  --max-tokens 128 --async-scheduling

python tools/measure_exits.py --model models/river --prompts prompts64.json \
  --decode-graph hetero --queue-policy tiles --threshold 0.60 \
  --tokens 128 --repeats 3 --async-scheduling
```

Python 接口使用 `build_llm(model, decode_graph="hetero", capture_sizes=(64,), queue_policy="tiles", threshold=0.60, async_scheduling=True)`。默认 `queue_policy="off"` 保留原有实现。每次只捕获一个容量，选择 64 或 128。不要同时启用 `compact_bf16` 或 `stream_policy`。需 CUDA Toolkit 12.9 的条件图、NVCC、原生 PyTorch CUDA 分配器和本项目的 G128 对称 GPTQ 模型。当前调优和验证环境为单张 RTX 3090、TP1。推理前会重排权重和编译扩展。

- [解码器](../river_vllm/queue_decode.py)和[投影核](../river_vllm/queue_ops.cu)对图内低精度行按 32 个激活分组仿射量化，使用 INT4 Tensor Core 和浮点尺度。KV、注意力和输出头仍为 BF16。预填充执行全量 BF16。混合预填充和未捕获的 decode 走原有 Eager 回退，低精度路径为 W4A16。
- `--queue-policy streams` 在少于 16 个低精度行的混合分支试用第二条 CUDA 流。浮点运算次序会变化，可能产生不同的生成结果。同一步内会合后才采样，没有跨 token 等待。
- 0.60 是测试吞吐的示例阈值。较早切换在小样本中出现更多截断和重复。建议单独核对目标任务质量。上文和后文默认 W4A16 的性能数字不适用于这个实验选项。

## 与初版 Eager 融合相比

实验 1 复现了 Transformers 下的 River-LLM。实验 2–4 建立了 vLLM 的 BF16、HQQ 和 GPTQ 静态基线。实验 5 是本节的对照起点。它已接入原生 Model Runner V2、FA2、分页 KV 和采样器，使用 HQQ W4/G64 尾部、逐请求自适应 prefill 和逐请求动态 decode。阈值由 Eager 路径读取检查结果后在 Python 中决定。独立 trace 中动态路径的 CUDA Graph 重放次数为 0。RTX 3090 上 B1 固定生成 128 token 的动态 Eager 吞吐为 57.14 token/s。

| 技术变化 | 当前做法 |
|---|---|
| **1. 根据请求阶段执行完整 BF16 prefill** | 从 V2 调度状态读取每条请求的 prefill 标志和本步 token 数。单 token prompt 也按 prefill 处理。Prefill 使用 16 层 BF16 主干与最终 RMSNorm，decode 从每步的初始 BF16 状态重新判断。 [阶段跟踪](../river_vllm/worker.py) |
| **2. 纯 prefill 快路径** | 整批都是 prefill 时直接进入 16 层 BF16 前向，省去通用路径的请求边界读回、路由器构造与逐层快照。B32 的同进程配对消融中，TTFT 平均减少 12.00 ms，384 对输出逐 token 一致。 [分派实现](../river_vllm/eager.py) |
| **3. 批级共同退出** | 初版按请求独立选深度。默认图记住每条活动 decode 行在本步的首次过线。所有活动行均曾严格过线时，整批切换。同一纯 decode 批次的投影因此使用同一精度。末层结束后使用实际 BF16 前缀深度对应的 RMSNorm。16 个逻辑层都更新其原生分页 KV。 [默认解码器](../river_vllm/latched.py) · [模型与共享 Attention](../river_vllm/model.py) |
| **4. 混合步复用行索引** | 同批同时具有 prefill 和 decode 时走阶段感知 Eager 分派。每步从调度元数据建立两套行索引，并在后续混合层复用。Prefill 行继续执行 BF16，decode 组沿用默认图的首次过线锁存规则。Attention 前恢复打包顺序，使一层的一份分页 KV 与原始槽位对齐。 [混合步实现](../river_vllm/eager.py) |
| **5. GPTQ W4/G128 与原生 BF16 Marlin** | 采用对称 GPTQ、连续分组与 `desc_act=False`。将公开 GPTQ 权重的第 2–16 层 105 个投影接到完整 BF16 主干的尾部，加载后形成 60 个融合 Marlin 模块。整数权重在加载时重排为 Marlin `uint4b8`，FP16 scale 同期转成 BF16。矩阵乘法直接接收 BF16 激活，embedding、共享输出头、归一化参数和 KV 均为 BF16。 [GPTQ 适配](../river_vllm/gptq.py) · [权重导出](../tools/export_checkpoint.py) |
| **6. GPU 完整条件图** | 默认图覆盖第 1–15 层退出和第 16 层结束。每层使用一个设备端 IF/ELSE 节点，一次原生图重放完成有效 decode 行的整段模型前向，逐层决定留在 GPU 上。隐藏状态由 vLLM 的输出头和采样器消费。 [条件节点](../river_vllm/latched.py) |
| **7. 接入 vLLM V2 原生捕获与重放** | 通过自定义 worker 复用 V2 管理的输入 ID、位置、FA2 元数据、分页 KV 与图输出。相较此前独立持有的 River 图实现，省去图前六份暂存拷贝及独立 Python 重放提交。B32、阈值 0.70 的配对消融中，TPOT 从 11.034 降为 10.632 ms/token。 [原生图接线](../river_vllm/native.py) |
| **8. 批容量分档与动态 KV 元数据** | 复用 V2 的捕获容量，B7 可以用 B8 图。填充行使用负 KV slot，由退出判定屏蔽。图使用统一的 2,048 token 上界，FA2 在重放时读取每条真实请求的序列长度与分页表。六档 B1/2/4/8/16/32 通过形状核验，B64 单独捕获后通过完整重放审计。 [图与元数据](../river_vllm/native.py) · [有效行屏蔽](../river_vllm/latched.py) |
| **9. 相邻层余弦归一化复用** | 当前 BF16 层输出的 L2 归一化向量直接用于下一层比较。最深路径的 15 次检查从 30 次向量范数降到 16 次。阈值 1.0 的 B32 消融测得约 0.176 ms/token 的节省。 [余弦检查](../river_vllm/conditional_decode.py) |
| **10. Triton 融合退出判定** | 将 BF16 阈值比较、有效行过滤、批级归约和退出深度写入合成一个 Triton kernel，取代判定阶段的 7 个 kernel 和 1 次设备拷贝。支持 1–64 行，阈值相等的有效行按未通过处理。历史 B32、阈值 0.70 的融合消融降低 0.169 ms/token。默认图同时维护每行的首次通过状态。 [融合判定](../river_vllm/latched.py) |
| **11. 任意深度退出后的连续 W4 尾部** | 退出后进入该深度对应的连续 W4 分支，余下层直接执行。B32、阈值 0.70 的同进程配对中，TPOT 从 10.346 降为 10.214 ms/token，吞吐提高 0.82%，896 对输出逐 token 一致。 [连续尾部](../river_vllm/conditional_decode.py) |
| **12. 判定与下一层 BF16 前向并行** | 历史 `ifelse` 在副流对第 d 层的独立残差快照计算相似度，主流同时跑第 d+1 层 BF16。通过后从第 d+2 层进入连续 W4 尾部。 [并行解码器](../river_vllm/ifelse.py) |
| **13. 融合谓词与设备端 IF/ELSE** | Triton 归约同时写有效深度和谓词，副流在汇合前写 CUDA 条件句柄。一个原生 IF/ELSE 节点执行 W4 或继续 BF16 子图，临时分配沿用父图的 PyTorch 内存池。历史 B32、B64 同状态重放较互补 IF 分别省 0.028、0.026 ms/步。默认图在同一流计算判定并执行原生 IF/ELSE。 [条件捕获桥接](../river_vllm/ifelse_bridge.cpp) |
| **14. 融合行级余弦计算** | 用一个 Triton kernel 重建 BF16 残差状态、计算范数、归一化、计算乘积和逐行求和。保留中间 BF16 舍入，归一化结果供下一层复用。 [余弦计算](../river_vllm/latched.py) |

这些改动先后经过实验 7–12 和后续消融。实验 10 验证了固定形状、部分深度的独立 W4 尾部图。实验 11 对照了前两层精简图、完整条件图和混合步分派，并测试了 HQQ 参数的加载期预转换。实验 12 用同一 GPTQ 权重建立 Eager、精简图和完整图对照，再逐步完成 V2 原生重放和当前的连续 W4 尾部。

## 性能结果

以下为 RTX 3090 上的固定批次结果。各路径均用同步 V2、FA2、2 GiB BF16 分页 KV，greedy 固定生成 128 token 并忽略 EOS。吞吐按输出 token 数除以 `LLM.generate` 墙钟，加载、捕获和热身在计时前完成。BF16 对照使用 vLLM 原生编译与解码 CUDA Graph。[原始汇总字段及输入哈希](../docs/measurements.json)

### 0.2.0 默认解码图

每种策略在 RTX 3090 上独立加载三次，同时捕获 B32、B64。每档热身两批，每轮测四组冻结输入。相同的 `latched` 默认图分别读取 0.50 和 0.70。比较中的 0.50 历史路径是直接切换，0.70 对照是此前实验的并行晚一层锁存。

| 批量 | 阈值 | 原生 BF16（token/s） | 此前最快路径（token/s） | 默认图（token/s） | 默认对 BF16 | 默认 TPOT（ms/token） |
|---|---:|---:|---:|---:|---:|---:|
| B32 | 0.50 | 1,939.83 | 2,237.91 | 2,216.49 | +14.26% | 8.300 |
| B32 | 0.70 | 1,939.83 | 2,044.40 | 2,053.04 | +5.84% | 9.437 |
| B64 | 0.50 | 2,529.84 | 2,600.15 | 2,595.77 | +2.61% | 12.351 |
| B64 | 0.70 | 2,529.84 | 2,544.78 | 2,550.52 | +0.82% | 12.764 |

![相同默认图在两档阈值下的吞吐](../docs/unified-exits.png)

自然结束质量使用同一组 256 道 5-shot GSM8K 题。表中分数为答对题数。按配对提交组计算 flexible 差的 95% bootstrap 区间，单位为百分点。B64 仅 4 组，区间对批次组成敏感。

| 批量 | 阈值 | 对照路径 | Flexible 对照 → 默认 | Strict 对照 → 默认 | Flexible 净差和区间 |
|---|---:|---|---:|---:|---|
| B32 | 0.50 | 历史直接切换 0.50 | 82 → 81 | 33 → 34 | -0.39 [-1.56, +0.78] |
| B32 | 0.70 | 并行锁存 0.70 | 95 → 88 | 43 → 49 | -2.73 [-8.59, +3.91] |
| B32 | 0.70 | 历史同层共同过线 0.70 | 96 → 88 | 42 → 49 | -3.12 [-9.38, +1.95] |
| B64 | 0.50 | 历史直接切换 0.50 | 78 → 79 | 35 → 34 | +0.39 [-0.78, +1.56] |
| B64 | 0.70 | 并行锁存 0.70 | 88 → 89 | 47 → 45 | +0.39 [-0.78, +1.56] |
| B64 | 0.70 | 历史同层共同过线 0.70 | 94 → 89 | 39 → 45 | -1.95 [-5.08, +0.78] |

安装包的等路由 GPU 重放在 2,032 个真实 decode 状态上与未融合即时锁存深度一致，抽检 112 个状态的隐藏状态、logits 和各层新写 KV 一致。 [逐轮速度、质量及回放数据](../docs/unified-measurements.json)

### 历史小批量对照

V2 原生重放、余弦归一化复用和 Triton 判定融合完成后的同轮四路对照，早于纯 prefill 快路径和连续 W4 尾部优化。每条路径独立加载三次。

| 批量 | 全量 BF16（token/s） | River 0.50（token/s） | 提升 |
|---|---:|---:|---:|
| B1 | 153.08 | 217.86 | 42.32% |
| B7 | 766.55 | 1,054.62 | 37.58% |
| B16 | 1,383.02 | 1,734.85 | 25.44% |
| B32 | 1,933.44 | 2,200.33 | 13.80% |

![同步 V2 四路吞吐、TTFT 和后续解码耗时对照](../docs/four-way.png)

### 历史直接切换与连续 W4 尾部

| 批量 | 阈值 | 同轮 BF16（token/s） | River（token/s） | 吞吐变化 |
|---|---:|---:|---:|---:|
| B32 | 0.70 | 1,945.16 | 1,955.87 | +0.55% |
| B64 | 0.70 | 2,529.52 | 2,508.55 | −0.83% |
| B64 | 0.50 | 2,532.27 | 2,590.85 | +2.31% |

B64 中，阈值 0.50 平均每步执行 13.74 层 W4，0.70 为 3.78 层。0.50 三轮吞吐分别领先 1.86%、2.77% 和 2.30%，合并 TPOT 从 13.008 降为 12.407 ms/token。两档 B64 均审计了每批的 127 个 decode 步，每步有 64 条活动请求。

### 历史晚一层单 IF/ELSE，阈值 0.70

两边各独立加载三次，每个引擎均捕获 B32 和 B64。批次 TPOT P95 从各批次的平均 TPOT 计算。吞吐和延迟使用本轮原生 BF16 对照。 [逐轮数据](../docs/measurements.json)

| 批量 | 原生 BF16（token/s） | River（token/s） | 吞吐变化 | TPOT BF16 → River（ms/token） | 批次 TPOT P95 BF16 → River（ms/token） |
|---|---:|---:|---:|---:|---:|
| B32 | 1,927.92 | 1,966.89 | +2.02% | 10.385 → 10.082 | 10.494 → 10.213 |
| B64 | 2,511.22 | 2,520.67 | +0.38% | 13.049 → 12.979 | 13.205 → 13.064 |

B64 三轮分别省 0.050、0.064、0.095 ms/token。1,152 条 River 审计输出与同阈值、同切换时机的互补 IF 逐 token 一致。阈值 1.0 的独立探针全部走完 16 层 BF16，相对固定 16 层图仍多用 0.173 ms/步（B32）和 0.171 ms/步（B64）。

### 0.1.0 安装包核对

从 wheel 安装后，用相同的 B32/B64 输入和 128 token 生成长度各复测一轮。在阈值 0.50 下，`direct` 与 `ifelse` 的 B32 吞吐分别为 2,214.81 和 2,187.91 token/s，B64 分别为 2,587.49 和 2,583.24 token/s。`direct` 0.50 和 `ifelse` 0.70 的 768 条配对输出均与各自的冻结实验逐 token 一致。 [安装包核对数据](../docs/measurements.json)

实验 5 的历史 Eager 用 HQQ、逐请求退出和不同的输入与缓存预算。实验 12 的同 GPTQ 对照中，B1 Eager 为 59.72 token/s，当时的完整条件图为 200.23 token/s。表中速度结论对应同步调度与各自的阈值。任务质量按具体量化与阈值评估，逐 token 一致性数据对应各项配对优化。

## 运行方法

验证环境为 Linux x86-64、Python 3.11、vLLM 0.32.0/cu129、PyTorch 2.13.0/cu129 和单张 RTX 3090。原生 worker 绑定 vLLM `5df63a7203cdb9328d824a27b682e77c7b9928be` 的 V2 接口。在独立 Python 进程运行离线入口，采用 TP1/PP1、同步调度和 2,048 token 上下文。前缀缓存及分块 prefill 关闭。 [vLLM CUDA 安装文档](https://docs.vllm.ai/en/v0.32.0/getting_started/installation/gpu/)

```bash
uv venv --python 3.11
source .venv/bin/activate
vllm_wheel='https://github.com/vllm-project/vllm/releases/download/v0.32.0/vllm-0.32.0%2Bcu129-cp38-abi3-manylinux_2_28_x86_64.whl'
uv pip install "$vllm_wheel" --torch-backend=cu129
vllm download-kernels
uv pip install -e .
```

从如下固定版本获取 BF16 和 GPTQ 权重。导出工具复制主干和 GPTQ 投影，按已核验的映射构造 45 个 BF16 归一化张量。用归档的两份输入权重导出，得到 611 个张量。结果与实验使用的 `model.safetensors` 的 SHA-256 相同，为 `eefd7a950ece88ac3f729fcd73c5a1d3c2181e16541a279adf2348037c8566f6`。 [BF16 权重](https://huggingface.co/unsloth/Llama-3.2-1B-Instruct/tree/5a8abab4a5d6f164389b1079fb721cfab8d7126c) · [GPTQ 权重](https://huggingface.co/shuyuej/Llama-3.2-1B-Instruct-GPTQ/tree/4024c85b42b0a970040e96fb9f97987ab4adbd1c)

```bash
hf download unsloth/Llama-3.2-1B-Instruct \
  --revision 5a8abab4a5d6f164389b1079fb721cfab8d7126c --local-dir models/bf16
hf download shuyuej/Llama-3.2-1B-Instruct-GPTQ \
  --revision 4024c85b42b0a970040e96fb9f97987ab4adbd1c --local-dir models/gptq
python tools/export_checkpoint.py --base models/bf16 --gptq models/gptq --output models/river
```

`latched` 和 `ifelse` 首次运行时构建捕获扩展。已验证的工具链为 CUDA Toolkit 12.9、GCC 14.3 和 Ninja。`CUDA_HOME` 指向开发工具包，`CXX` 指向支持 C++20 且运行库兼容的编译器。捕获使用 PyTorch 的 `native` CUDA 分配器，`graph_capture_record_stream_reuse` 采用默认关闭配置。每个引擎在独立进程中启动。

```bash
uv pip install ninja
export CUDA_HOME=/usr/local/cuda-12.9
export CXX=g++-14
python -m river_vllm --model models/river --threshold 0.50 \
  --capture-sizes 32 64 --batch-size 64 --max-tokens 32
python -m river_vllm --model models/river --threshold 0.70 \
  --capture-sizes 32 64 --batch-size 64 --max-tokens 32
```

Python 入口为 `river_vllm.runtime.build_llm(model, threshold=0.70, capture_sizes=(32, 64))`。

使用已有 River GPTQ checkpoint 可直接传给 `--model`。B7 可指定 `--capture-sizes 1 2 4 8`，独立 B64 可指定 `--capture-sizes 64 --batch-size 64`。模型权重、KV 缓存与条件图显存分别占用空间，捕获容量按实际需要选择。六档 B1–32 的一次形状核验记录了 3.83 GiB 的私有图池。

用 `python tools/check_runtime.py --model models/river --threshold 0.50` 和 `--threshold 0.70` 核验默认图的 B1/B7 重放及混合步。`python -m unittest discover -s tests -v` 检查锁存重置、填充行跳过、余弦中间精度、Eager 混合步和嵌套条件节点。原生捕获前会为混合步的 Eager 流初始化 Marlin 工作区。 [运行核验](../tools/check_runtime.py) · [捕获回归](../tests/test_ifelse.py)

源文件保留适用的版权声明。 [vLLM Apache-2.0 许可](../LICENSES/Apache-2.0.txt)
