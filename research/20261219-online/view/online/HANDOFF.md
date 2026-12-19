# River-vLLM 在线解码队列优化

2026-12-19。目标仍然是逐请求动态门控在不同批次和阈值下同时超过全量 BF16 和同阈值共同退出，并约束长尾。尚未达到全面领先。原有满载实验保留，校验通过。当前实验在同仓库的独立新目录，GPU1 使用 flock 顺序运行。开始下一场前先检查实际进程、GPU 和状态，未出现新 status 可能是等待前一场完成。

## 方法

worker 为 River-vLLM 6b3b031、vllm-0320 5df63a7，RTX 3090。使用真实 GSM8K 提示和预填充首 token，在 worker 内重放按设备时钟释放的请求。每个请求保有独立的可写 KV 页，当前模型计算、门控、精度选择、贪心生成、变长回流、EOS、准入和排空均为真实 GPU 路径。预置输入的到达时间和生成预算，共同退出和全量使用相同的时间表、相同的最大执行行数及相同的小批次图分支。尚未集成外部网络或线上 prefill，不能报告真实服务 TTFT。

- open01 验证服务基础路径。grid01 多阈值图捕获显存不足，失败场次保留。grid02 使用设备阈值复用图。grid03 融合余弦门控与状态散写，跳过无就绪行的主干层，具备统一 W4A4 起点时直接执行整个尾部，其他分支仍保留逐行真实决策。共同退出复用最终词表投影。grid02 和 grid03 的 18 组共同固定配置共 368,640 个位置 token、深度和轮次逐项相同。grid02 和 grid03 每个配置正序一次，反序独立核验一次。
- arrivals01 和 arrivals02 使用分波准入、10 至 40 步预算和 EOS，输入数 1,024。策略 4 按快照逐步对齐，5 设定快照请求上限，6/7 从原始 token 进入主干开始计算等待期限，8/9 额外避免门槛以下过早释放，不同程度地鼓励同起点合并。参数为策略编号和等待比例，4 的等待参数不参与路径选择。期限以扫描轮次估计，未承诺硬毫秒上限。
- 进程结束以 status 两行及退出码为准。每场 command.sh、spec.json、source、source.sha256、pmon.log、worker.log 和 events-*.npz 均独立。先执行 python3 -B -m unittest -v test_service，接着执行 python3 -B audit.py open01 grid02 grid03，再追加已成功的场次名称，重算 metrics.csv。固定输入一致性使用 python3 -B -c "import audit;print(audit.compare(audit.ROOT/'grid02',audit.ROOT/'grid03'))"。
- 从本目录使用 bash build.sh 构建 CUDA 库，再用 python3 -B run.py 新名称 --b 64 128 --t 50 60 70 80 --steps 40 --eos --traffic waves --policies 4/8 6/70 8/70 9/100。每次调整环境、代码或参数需更换场次名。全局计时在首次设备准入和最后有效输出之间，含所有到达间隙和排空。TPOT 和分位数使用同请求相邻输出，准入等待和首次解码完成单列。

## 正式模块、实验环境和重跑

2026-12-19，所有改动位于本地 River-vLLM，分支 main 基线 6b3b031，vllm-0320 5df63a7 未修改。未提交或推送新实验。实际内容以各场次的 source.sha256 为准，不能只用 Git 基线代替。使用 GPU1 的 RTX 3090 SM86，驱动 575.57.08，CUDA 12.9，PyTorch 2.13.0+cu129，vLLM 0.32.0，CPU 16–23。Llama-3.2-1B-Instruct GPTQ G128 权重，G32 激活，残差及注意力 BF16。模型、分词器与外部依赖的 model.sha256 在工作区根目录核验。每场 source.sha256 还包含调用的外部脚本和输入。每场的 pmon.log 核对活动计算进程，其他常驻进程可能占用空闲显存。

新增 river_vllm.online_pool.DecodePool、online.LiveDecode、online_ops.cu 与 online_gates.py，修改 queue_decode.py、ifelse_bridge.cpp 和打包清单。新接口限定单 worker、专用 KV 页、调用方已准备好的提示槽，默认 CLI 保持原有行为。图捕获复用同级分支 stream。live.py、pool.cu、pool.so 保留原型，正式模块使用自身的实现。正式入口 integrated.py 保留 station.py 的预填充捕获适配，不启用旧图实现和投影替换。用命令行 run.py 时默认走正式模块，--prototype 才运行 clients.py。策略、限制和流式调用见 [文档](../../../../docs/online.md)。

预填充使用真实五样本 GSM8K，最多 1,024 条取 cohort.json 的不同提示，另 1,024 条从训练集仅取题干并匹配长度，生成方式见 workload.py 与客户端。每 128 个提示预填充，首 token 及长度与原生输出逐项核对。共享前 46 页前，在全部 16 层比较完整页的 KV 内容，相同才共享。所有写页独占。复用槽位仅用于同一原始提示，清除步号并按当前有效长度屏蔽旧后缀。显存检查同时覆盖原生预填充和压缩后页表的峰值。

普通测速中，每个模式、执行上限和阈值组合预热 4 步。正序一轮或再反序一轮计时，最后一轮只核验。起点为第一轮设备准入，终点为最后有效输出，保留扫描、到达间隙、排队、贪心采样反馈与排空。计时以 GPU globaltimer 为准。每隔最多 24 次扫描检查一次状态，单独记录主机墙钟。P99 为所有有效同请求相邻输出间隔的分位数，多轮报告其均值。mean 对相邻间隔加权，req_tpot 先逐请求求均值，first_p95、end_p95 从计划释放时刻算到第一次和最后一次 decode 输出，不是含 prefill 的 TTFT 或端到端时间。实际 EOS 改变总输出时同时看每秒完成请求数。固定工作负载对确定性策略核对每轮 token、实际 BF16 层数和扫描顺序，时钟调度和分波到达独立检查计数、因果顺序和停止位置。

从本目录执行以下命令。名称必须尚未存在。检查活动进程和锁后再安排工作。每次改动另建运行目录，禁止覆盖以往输出。旧命令的完整参数见各场次的 command.sh，改名并配合该场次的源码快照使用。

```bash
python3 -B -m unittest -v test_service test_live
bash regression.sh NEW_TESTS
python3 -B run.py NEW_FIXED --b 64 128 --n 1024 --steps 20 --t 50 60 70 80 --policies 4/8 6/70 --rounds 2
python3 -B run.py NEW_WAVES --b 64 128 --n 1024 --steps 40 --eos --traffic waves --t 60 70 80 --policies 10/8 12/100 13/200 14/45 14/60 --rounds 2
POOL_KV=4.75 bash station_launch.sh NEW_LIVE integrated.py 40 1 '[["interactive",512,64,70,256,8,70,"live",1]]'
POOL_KV=4.75 bash station_launch.sh NEW_SERIAL integrated.py 12 1 '[["serial",128,64,70,128,4,8,"fixed",0]]'
bash station_launch.sh NEW_TILING kernel_sweep.py
```

## 场次与故障

- grid01 多阈值各自捕获导致显存不足。使用常驻阈值与共享图后由 grid02 验证，旧场次保持原样。live01 使用 3 GiB，无法容纳首批预填充。增加页数检查并改为 4.75 GiB 后通过 live02。没有把两场失败计入报表。
- live02 与 module01 流式接口逐文件检查。test02.log 为 7 项本地回放与指标测试。regress01 为首轮正式模块单测。tiles01、tiles02 独立测试 36 个 W4A4 形状，每个形状 12 份独立权重，每个候选先逐位比较，通过后测 8 轮，轮内预热一次再重放 5 次，取中位数。保留 K 归约次序，只替换重复有效的输出分块。
- grid03、large01、formal01 是早期原型的定长实验。formal01 使用 2,048 个不同提示，两轮计时。arrivals01、arrivals02 和 balance01 为分波变长、EOS 与预算调序，单轮计时仅筛选。production01 正式模块两轮计时。rolling01 比较整批轮转与按下游就绪数决定上游放行。small01 验证 B16、B32。分波请求使用种子 20261219、每 128 条一组，在 GPU 按确定时刻交付，具体间距与预算见 traffic.py。
- 每个子目录必须以 status 第二行的 0 为成功，不能把启动时间当成完成时间。等待 flock 的任务尚未创建目录时只会出现外部日志。运行时从 station_launch.sh 拷贝冻结版本，不要在同一场次内重写源文件。工作区索引为 docs/index.md 与 River-LLM/HANDOFF.md。

## 当前结论和后续核对

- 主结果 confirm01 为包内实现，2,048 个不同提示，20 步定长，正序逆序两轮计时，另有独立核验。策略 12 在 B64、B128 的 0.70 比共同提高 10.39%、9.32%，0.80 提高 0.94%、1.73%，0.60 提高 2.54%、2.75%，0.50 持平。分波变长 deadline01 的策略 13/200 在 0.70 仍领先 5.27%、1.06%，但 P99 较长，0.80 落后。0.50 以及各种到达条件下的双基线领先目标尚未完成。
- bucket01 与 order01 比较整批聚合、跨轮回流和按等待次序重新组织完整分组，前者单轮筛选出策略 12。order01 的 15 在 0.70 比 12 降低了 P99，近期的同轮命令见各自 command.sh。策略 12 与 15 在定长试验里都应达到层调用下界，由 layer_counts.py 按轮和层检查。policy 14 工作在设备时钟域，策略 16 达到 4B 时切到跨轮处理，低于 3B 时转回薄队列调度。压力切换只在全部活跃行均已回到输入队列时发生。切换计数保存在相应场次的 run-*.json 中。
- sequential01 是有效并发 1 参考。每次提交一个真实请求，物理图 16 行，其他行均无效。策略 12 和不同形状的串行参考存在生成差异，不能据此声称任务质量一致。另有同物理形状的 alignment01 检查。当前没有对短序列打 GSM8K 最终分数。
- regress02 最新 27 项单测通过，源码与工作包一致。package01 因 vLLM 虚拟环境无 pip 而停止。package02 在相同环境直接用 setuptools.build_meta 离线构建 wheel，重新读取包内 27 份源码与输入逐字节相同。Python 包仍依赖本机 vLLM、工具链、模型和 GPU。通过 bash package.sh NEW_PACKAGE 可重新构建。
- 同一设备同一把锁串行安排的最后几场为 pressure01、alignment01、order02。pressure01 启用策略 16，alignment01 验证相同物理形状的串行参考，order02 复测 P=2,048 的策略 12 与 15。先检查 status 和进程，避免重复启动。结束后在工作副本里 bash finalize.sh 核对并生成表格和看板，原目录用 sha256sum --quiet -c final.sha256 做只读校验。

## 文件入口

- [主要结果与边界](报告.md) · [看板](index.html) · [明细](数据.md) · [所有配对](metrics.csv) · [形状一致性](alignment.csv) · [串行差异](serial.csv) · [调用下界](calls.csv)
- [Python 源码](../../../../river_vllm/online_pool.py) · [CUDA 队列](../../../../river_vllm/online_ops.cu) · [安装包](../../README.md#restore)（归档内的 `package02/river_vllm-0.2.0-py3-none-any.whl`）
- 关键命令保存在各自 command.sh。run.py 参数中的 t 按百分数提供，真正的阈值转为 BF16 后使用严格大于。策略 12 的 100 和策略 15 的 100 都不影响门控或等待时间。完整的方法和关键参数见报告及接口说明。16/150 的 150 表示跨轮配额，14/60 的 60 表示毫秒。每轮约束成立的调用下界只对 4、12、15 的定长整轮口径解释。13 的跨轮算法不受同一轮边界约束，表中按生成步重算的取整次数仅用于对照。
- 模型和数据不在代码库内，绝对文件路径和 SHA 校验依赖当前工作区。未运行外部服务或远程发布。GPU 生产模块和测试副本在 regress02、confirm01、order01、pressure01、alignment01、order02 冻结。后续修改请使用新的实验目录，并保留各自的对照组。

## 2026-12-19 14:26 最终检查

全部 GPU 场次已停止，最后三场均成功，最终核验脚本退出码 0。实际核对结果见 final-check.log、extra-results.log、audit-final.log、bound-final.log 和 render.log。共有 504 行速度统计，交互看板纳入 318 组配对策略，在 1,140 与 390 像素宽度通过所有选项检查，28 行报告数值通过自动复算。旧场次仍保留。首轮显存不足及虚拟环境无 pip 的失败记录见上文。

- 若兼顾吞吐与 P99，优先复用 order02 的策略 15。2,048 条不同提示、0.70，B64、B128 超过共同退出 9.36%、8.94%，P99 为 149.15、133.03 ms，共同为 148.93、124.57 ms。策略 12 吞吐更高。0.50 尚无稳定优势，尤其不应将 B128 的 +0.01% 认作加速。0.80 分波到达下的两条基线仍未超过。pressure01 的 16/150 平衡略好于强行跨轮保持双倍配额，等配额时未看到自动切换的稳定优势。
- 保持 16 行物理形状，单有效请求与并行的 6 种策略、5 档阈值全部 46,080 个位置的生成和退出层都相同。跨形状即使仅用 BF16 也出现短序列差异。后续应独立实测 B1 和 B64、B128 的答题质量。全量服务仍需处理真实 prefill 和调度器持有的 KV 生命周期。
- 下一轮重点应是 0.50 降低门控、状态搬移及部分批次的额外成本，0.80 在变长排空阶段缩减稀疏 BF16 层和 W4A4 余量的执行成本。在已固定单轮请求集合的情况下，策略 12 和 15 达到了 W4A4 各层调用次数的下界，继续只改同轮排序不能再减少该计数。后续仍需保留两条同引擎基线、报告真实到达与排空、并记录平均间隔及长尾。
