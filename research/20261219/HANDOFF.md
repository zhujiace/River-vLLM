# 逐请求就绪队列实验交接

2026-12-19 · [报告](报告.md) · [复现方法](方法.md) · [看板](index.html) · [单文件版](offline.html) · [逐项记录](summary.json)

## 已完成

- 研究开始前的版本已存档到 River-vLLM 的 main，提交为 `2cc6ec6e02f46ff717915c7edd0b886de3a6f77e`。本轮新增的源码已在本地 River-vLLM 同步，未提交或推送。新选项为 `--decode-graph hetero --queue-policy tiles --capture-sizes 64 --threshold 0.60 --async-scheduling`。B128 单独将 64 改为 128。默认解码策略不变。
- 同引擎全量 BF16、同阈值旧 W4A4、集成版 W4A4 在 B64 的三轮 TPOT 为 6.630、5.818、5.583 ms，B128 为 10.808、9.709、9.394 ms。相对全量，解码吞吐增加 18.75% 和 15.05%，系统吞吐增加 5.82% 和 4.31%。同一批量的 256 条生成序列、32,512 个精度深度均与同阈值旧版相同。质量抽检见 [quality.json](quality.json)。0.60 相对串行 B1 有退化风险。
- `base` 为旧五路 W4A4，`full` 为同引擎全量，`wave` 为先高后低的单步暂存，`drain` 为仅提前结束门控的消融。`ready` 和 `tiles` 为同一优化原型，`release`、`mid`、`late` 为 0.60、0.65、0.80 集成版，`marlin` 为 W4A16 异构路径。`streams` 和 `dual` 为短队列双流原型和集成版。双流与同网格输出有差异。
- `stage` 为受测引擎源码。`units01` 通过全部 20 项测试，`wheel02` 离线打包后直接运行 B64 命令行核对了 704 个解码行。`live` 比较真实图与独立行索引参考。`natural`、`midquality` 为 0.60、0.65 自然停止。各场次使用同一张 GPU 串行完成。原始结果目录只读保留。
- `sweep01` 捕图时显存不足，已由 `sweep02` 替代。`wheel01` 缺少构建工具，在运行模型前结束，`wheel02` 已通过。`fast.sh` 的最后一项在等锁阶段被中断，确认无进程且没有旧场次目录后已单独跑完 `ready-128-70`。`preaudit.log` 是尚未跑完时的检查，最终以 `metrics.log` 为准。
- `sim_final.py`、`backlog.py` 和 `layer_model.py` 分别处理按轮主动排空、按层跨批 FIFO 和计入注意力及搬运成本的估算。`layercost01` 负责实测第 8 层价格。`simulation.json` 和 `partial.json` 属于阶段性结果。以 `simulation-final.json`、`backlog.json`、`layer-model.json` 和 `summary.json` 为准。

## 后续研究

0.65 在单轮中 TPOT 为 5.801、9.567 ms，B1、B64、B128 宽松答对数为 21、19、18 题。优先做独立题集和自然停止的有效吞吐评估，重点观察 0.65 的 B1、B64、B128，报告准确率、单位时间完成题数和长尾间隔。若需要跨 token 积压，比较双方相同在途请求总量、相同 KV 预算和到达过程，补齐超时、EOS、取消、抢占、页表保活与回收。现有集成版只在单步内合批，尚未实现这些跨步功能。

新的实验从工作区根目录调用 `python3 -B bench/results/river-vllm-queue-20261219/reproduce.py release-64-60` 等命令。每次会创建独立目录。不要重复执行 `finish-source.sh`、`wire.py` 或 `consolidate.py`，这些只记录本轮准备和同步源码的过程。
