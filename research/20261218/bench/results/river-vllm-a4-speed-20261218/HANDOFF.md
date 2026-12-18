## 2026-12-18 已完成

本轮 GPU 任务和质量评分均已结束，23 个作业成功。quality01 在生成前失败，已由 quality02 替代，保留失败记录。无需续跑。复现请新建目录。[报告](报告.md) · [看板](index.html) · [复现](方法.md) · [汇总](summary.json)

原生 W4A4 仅在 B1 比原生 vLLM 全量 BF16 降低 TPOT，B64、B128 升高 13.3%、17.8%。把首次切换推迟至第 12 层后可超过原生 vLLM，但仍比同一 River 引擎的全量对照慢 2.65%、1.32%。固定 11 层后的纯低精度尾段在同引擎下节省 5.99%、4.41%，未测质量。原生 W4A4 的 B1、B64、B128 共同 64 题宽松均答对 22 题，严格为 16、11、11 题，尚不能沿用模拟路径的质量结论。

实验代码独立保存在此目录，未更改 River-vLLM 默认路径。建议下一步比较集中切换和更长的纯低精度尾段，保留两套全量基线，使用独立题目验证质量。以下为执行期间记录。

# 0.80 效率 · 2026-12-18
只跑 0.80。RTX 3090 GPU1 串行，保留现有服务。先跑原生 BF16、W4A16，再接原生 W4A4 G32，B1、B64、B128。主指标 TPOT（末 token 与首 token 时间戳之差除以 127），另记 TTFT 和 wall。状态以各 case/status 第二行和 result.json 完成审计为准，失败不覆盖。代码基线 5be3116。

04:00 已用 build.sh a4 编译，cuobjdump 在 instructions.txt 核验 IMMA.16864.S4.S4。verify01 32 个张量检查通过。sweep01 选择 config.json。tmux 的 a4speed1218 跑 base.sh，native41218 跑 route.sh，diag41218 跑 diag.sh，使用同一 GPU1 flock。目标 9 组原生固定长度计时、2 组固定层诊断和 64 题质量复核。先看 base.log、route.log、diag.log、各 status 和 worker.log。主协议 3 轮加独立审计，固定层采用同引擎 2 轮交替加独立审计。原生 W4A4 有额外的临时激活表示和分组浮点缩放，原始 checkpoint 仍注册为 Marlin，但图内已替换，质量需重新核验。

04:02 baseline/route 按原计划跑，额外 live41218 的 live.sh 在实际输入中检查同 kernel 和独立 Python 分组的输出、深度、所有层 KV 与 logits；delay41218 的 delay.sh 是独立诊断实验。观察 64 行首版 W4A4 超过 55% 在第 12 层切换，故记录 1–12 层最大相似度，先前通过的行最早在 12 层后切换。该变体改变精度路径，不计入原 0.8 结果。verify01 是统一参数，selected01 对选定的分块复核。

04:07 主策略 B64/B128 原生 W4A4 已完成。TPOT 8.007/13.604 ms 对 BF16 的 7.067/11.548 ms。B64 延后到 12 层后 TPOT 6.747 ms 低于 vLLM BF16，高于同引擎 fixed16 的 6.572 ms，因此不宜将相对于 vLLM BF16 的收益全部归给切换。补充 tmux check41218（batch.sh），第 1–128 题 B64 与 B128 的 native / delay 自然停止配对作业。另有原生 B1 首 64 题。使用 python -B "$d/stats.py" --partial 核查完成情况，生成和质量评分结束后去掉 --partial。进程中断后先核对 tmux、status、flock、worker.log 及结果完整性。目录固定仅用于本次，复跑时另建目录。

04:11 性能测量全部完成，剩余质量结果核验。B64/B128 的固定 11 层 TPOT 6.178/10.273 ms，同引擎全量 6.572/10.748 ms。延后 12 层诊断为 6.747/10.890 ms。不能把对原生 vLLM BF16 的优势完全归给提前退出。独立 PyTorch 分组与图内执行共 2674 行一致。stats.py 成功后执行 python -B "$d/publish.py" 生成 tables.md、index.html 和 speed.csv；最后 bash "$d/checkpage.sh" --complete 核对网页。务必补齐报告和索引。

04:12 quality01 在加载模型前误导入历史目录的同名 speed.py，未生成任何题目，失败记录保留。已显式优先当前目录，使用单独的 quality02 及 retry.sh 重新执行，仅变更质量驱动和结果路径，未改变性能测量或推理计算。stats.py、复现方法和 diag.sh 指向 quality02。
