# B1 退出后轻量化交接 · 2026-12-17 已完成

**所有 GPU 任务、质量评分、哈希校验和看板验证已完成，无待恢复作业。** 不要重新提交历史队列。已推送 River-vLLM main 5be3116。新增实验、看板和原始记录位于本地 bench 目录，未提交到该远端。

[最终报告](报告.md) · [离线看板](index.html) · [方法和命令](方法.md) · [首轮](summary.json) · [路线 A 复核](follow80.json) · [路线 B 复核](extension.json) · [验证日志](finalize.log)

- 13 组 × 64 题初筛。另生成 A 0.80、原 River 0.80、B 0.50 各 192 题，B 0.50 的对照复用历史归档。共新生成 1408 条质量记录，194433 个输出 token。另有 200 条训练集校准、8 题全宽一致性检查，不计入质量比较。
- A G32、0.80 在第 65–256 题宽松 61 对 59，严格 28 对 26，平均约 11 层后切换。B 6144、0.50 宽松 47 对 57，严格 28 对 23。该两组对照阈值不同，分别与原 River 比较。没有验证等效性，未开始高批次和原生 INT4 性能工作。
- 后续建议先冻结 A G32、0.80，分开报告新的 B1 配对样本。若目标是更早切换，优先做 A 的投影敏感性分解和 B 的逐层选宽。保持独立开发集与验证集，每次变更另建目录。历史 64 及追加 192 题不能继续当成未见验证集。
- 汇总和网页已生成，可直接查看。若需要在同环境重新评分，根目录执行 bash bench/results/river-vllm-b1-tails-20261217/finalize.sh，无 GPU 生成。评分会刷新汇总时戳，旧摘要校验需按实际产物更新。报告合并自结论.md、复核.md 和 tables.md。当前没有需启动的服务。

## 运行历史（已完成，以下为当时的进度记录）
已推送并核对 River-vLLM main 5be3116，实验独立于已推送快照。仅 GPU1 串行、TP1、B1，不开高批次。先做同一 GSM8K 前 64 题探索，非盲测。阈值 0.70 主筛，0.50 强压缩对照。完整 BF16 prefill，逐 token 重新判门，贪心自然停止，1024 上限。原 River B1 对照来自 ../river-vllm-hetero-20261215/serial{50,70}。逐题原子保存，复核每步 CUDA Graph 和退出深度。路线 A 为 GPTQ G128 加动态 A4 的量化模拟。B 为按训练集校准、同一排序的嵌套 FFN，保留 75% 和 50%。先看正确数、格式、截断、退化重复、配对差值，不能凭小样本证明无损。核查 status、worker.log、实际进程和 GPU 锁后再续跑，失败目录保留。

## 运行与恢复

从仓库根目录运行，设置 d=bench/results/river-vllm-b1-tails-20261217。核对 tmux ls、tail "$d/queue.log"、tail "$d/score.log"、各目录 status、worker.log 和 nvidia-smi。cal01 已完成。a128-70-01 单独启动，其余 8 项由 tmux 会话 river-b1-1217 执行 bash "$d/queue.sh" 串行处理，GPU1 的 flock 会自动排队。river-score-1217 用 bash "$d/score.sh" --watch 每 15 秒检查并生成 summary.json 和 index.html。进程中断时，单行 status 仅说明曾启动。完整性需同时验证退出码、分组文件、哈希和 score.py。切勿覆盖 case 或使用未完成分组算准确率。原模型、输入哈希清单见 ../river-v2-intrabatch-20261126/assets.sha256 及 assets.check，校准集和源码哈希见各 case/source.sha256。

队列退出后用 python -B "$d/resume.py" 预览剩余项。保持同版本环境并确认没有原进程后，用 python -B "$d/resume.py" --apply 按 matrix.json 顺序继续，按题校验并从首个缺失题开始写新后缀目录，已完成配置跳过。评分独立执行 bash "$d/score.sh" 或后台 --watch。更改推理、资源或配置时改用新实验目录，不复用部分结果。请勿二次启动初始 queue.sh。若仅剩整组退出码缺失，不能擅自补写 0。先人工审计或在独立目录重跑。

15:53 补充探索，原 9 项计划见 initial-plan.json。发现 0.70 下保留 50% 和 75% 的 FFN 宽度分别只有 6、15 题宽松答对，故另外排队 b7168-70-01 检查保留 87.5% 的情况。此项为观察前两项后追加，作为探索性分析。matrix.json 现为 10 项，resume.py 和 score.py 按新清单执行。未改动原有实验实现或配置。

15:55 观察到 0.70 下 G32 与 G128 宽松同为 12/64，前者没有截断。追加 0.80 的 River、A G32 和 B 6144 三组检查延后退出，保留 0.50 到 0.80 的同配置对照。tmux 的 river-late-1217 用 late.sh 等待第一轮 queue.lock 释放后执行。全清单 13 组共 832 题次，以最新 matrix.json 为准。

15:59 在完成 B 6144 / 0.50 首 64 题后，该配置宽松比原 River 少 2 题、严格多 3 题。冻结该配置，在第 65–256 题单独复核。原 River 使用历史 256 题的对应 192 题，已在前 64 题复核新旧逐 token 一致。该部分与 13 组首轮分开报告，追加 GPU 作业 tmux river-check-1217，目录 extend-b6144-50-01，命令 bash "$d/launch.sh" extend-b6144-50-01 "$d/infer.py" b6144 50 256 64。被中断后对照原源码、哈希和分组，保留旧目录，用下一个后缀与首个缺失索引继续。此前未使用这些题评价本轮的 FFN，但旧模型评估见过它们。

复核与发布入口见[方法](方法.md)。当 13 组全部完成后，确认 score.log 完整、评分进程退出，再按方法执行 extension.py 和 publish.py，最后跑 audit.py、check_board.sh --complete。score.sh 重新运行会重建初筛页，需要随后再次运行 publish.py 嵌入扩展结果。诊断脚本与表格生成见方法末两节。

16:02 追加复核完成，extension.json 和 extension.sha256 已生成且校验通过。第 65–256 题原 River、B 6144 宽松 57/47，严格 23/28。不能据严格答对数增加认定无损，符合严格格式的答案从 77 条增至 112 条。不要重跑这 192 题。

16:05 A G32、0.80 首轮宽松 24/64，与同阈值原 River 相同，严格 11 对 13。冻结二者配置，tmux river-check80-1217 运行 follow80.sh 顺序生成第 65–256 题，目录 extend-river-80-01 与 extend-a32-80-01。无此阈值的历史 B1 对照可复用，所以均在当前代码上实际生成。初筛结果与追加题必须分列。恢复时先检查 follow80.log、目录状态和锁，再按首个缺失题号续跑新目录，不重做已有组。

16:06 共 13 组初筛完成。summary.json、tables.md、diagnostics.json、audit.json 已生成，832 条请求、119372 次 decode 图重放。初筛及 B 的追加数据已嵌入看板，A 的 0.80 追加复核完成后按方法末节运行 follow80.py、publish.py，再检查 audit.py、check_board.sh --complete 并补齐最终报告。A 对照和候选在同一 GPU 串行，后者需等待前者退出。

所有生成退出后，仓库根目录执行 bash "$d/finalize.sh" 一次性校验资源、代码、题目及两个追加样本，重新计算分数并生成看板。最后的浏览器验证使用本机已准备的 CHROME 和 NODE_PATH 默认路径，见 check_board.sh。重复评分会重新生成汇总文件和页面，不改历史逐题文件。
