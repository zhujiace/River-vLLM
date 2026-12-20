from pathlib import Path
from tables import read, pct
from contextlib import redirect_stdout
import io
import tables

data=io.StringIO()
with redirect_stdout(data):
    tables.compare()
ablation,large,gains,private=data.getvalue().strip().split("\n\n")
all_runs = ("fusion01","finalprivate","final64","final128")
def val(b,key):
    rows=read("final"+str(b),6144)
    base=rows[b,70,"pool","legacy"][key]
    new=rows[b,70,"pool","both"][key]
    return pct(base,new)
perf=read("fusion01")
def ratio(b,new,base):
    return pct(perf[b,70,"pool",base]["mean_ms"],perf[b,70,"pool",new]["mean_ms"])
repeat = []
for b in (64,128):
    ref = read(f"final{b}",1024)
    for t in (50,70,80):
        previous=ref[b,t,"pool","legacy"]
        current=ref[b,t,"pool","both"]
        repeat.append(f"|{b}|{t/100:.1f}|{previous['mean_ms']:.3f}|{current['mean_ms']:.3f}|{pct(previous['mean_ms'], current['mean_ms'])}|{current['depth']:.3f}|")
repeat_table="\n".join(repeat)
links=" · ".join(f"[{r}]({r}/summary.csv)" for r in all_runs)
report=f"""# W4A4 通用投影与共享 KV 读取优化

2026-12-20 · 逐请求动态退出 · 0.7 主实验 · RTX 3090 · 同一 vLLM V2 worker 内配对

**结论**　在 6,144 个已预填充请求下，新版动态退出相对旧版平均 TPOT 降低 {val(64,"mean_ms")}（B64）和 {val(128,"mean_ms")}（B128）。这组输入共享 736 个 token 的物理 KV 前缀。跨请求复用读取贡献最大。彻底拆开物理页后，W4A4 投影及融合打包仍能节省时间，幅度小于长共享前缀场景。

[设计、计时边界与复现](方法.md) · [线上接口](../../../River-vLLM/docs/online.md) · [逐请求复核](核验.txt) · [回归测试](regress02/tests.log)

## 阈值 0.7 主实验

相同 B、P、预填充和 16 步解码预算。TPOT 是同一请求相邻两次输出间隔的均值。P99 按相同间隔计算。每个设置正反序各测一次，第三轮只做核验。全量和共同退出也启用可适用的优化。表中平均 BF16 层数对应实际门控深度，所有请求仍完整执行 16 层，主指标只计 decode。

{large}

{gains}

## 哪些改动真正贡献了速度

在 1,024 个不同的提示槽上，以下列从左到右逐项加入优化。每列时间均为对应版本的实测平均 TPOT，单位为 ms。同一版本没有随阈值手动选择内核。

{ablation}

- 对每个可用退出层采用相同 CUDA Graph 路径生成规则，替换了按退出层名单或深度区间编写的逻辑。只有整批都在同一层通过实际门控才能直达对应尾部。统一分支单独带来的性能变化很小，部分点略慢。代价是图规模增大。按同一进程连续预热时的空闲显存差，旧版两个批量合计约 518 MiB，新版约 678 MiB，包含分配器和图缓存，不能等同于算子工作区。
- 0.7 下固定统一分支，同时优化 INT4 GEMM 与归一化打包，B64、B128 的 TPOT 分别降低 {ratio(64,"projection","old")}、{ratio(128,"projection","old")}。在此基础上复用物理 KV，继续降低 {ratio(64,"both","projection")}、{ratio(128,"both","projection")}。该优化适用于所有精度路径，不能将整体收益全部归给量化或动态退出。
- 下表使用完全独立 KV 页，P=256，0.7，每条 24 步，单位为 ms。投影改善以统一分支为参照。总体改善以旧版为参照。单次微小差异应结合重复测量解读。

{private}

## 三阈值复测

在最终版本的 6,144 槽位池中重新选择前 1,024 个请求。每项都使用同一阈值、请求和批量的旧版动态退出作为参照，单位为 ms。消融阶段和最终阶段的绝对计时会随预留空间、缓存和设备频率等因素变化。

|B|阈值|旧版动态|新版动态|TPOT 降幅|平均 BF16 层数|
|---:|---:|---:|---:|---:|---:|
{repeat_table}

## 正确性与限制

- 最终复测新旧版本按同一配置逐 token 对照。三阈值复测、两档 6,144 请求和独立页实验共比较 946,176 个位置，含计时与核验轮。生成 ID、实际 BF16 层数和调度扫描号一致。该数字是配对位置数，重复提示和多轮运行不代表同样数量的独立样本。
- 39 项回归测试通过。另以 256 个槽位运行 29 个调度策略，再覆盖不同输出长度、开启 EOS、在线补位和槽位复用，共 41 个设置、82 次执行。单独对照融合前后的这组功能测试，275,988 个有效位置的 token 与深度完全一致。服务测试用于功能检查。未重新评测任务准确率，也未验证跨硬件、跨模型或长时间线上稳定性。
- 使用 GPU 1，其他进程保留。主要性能测量的逐秒采样未发现其他活跃计算进程。采样无法排除亚秒干扰。上表没有用插桩时间替换正式结果。生效条件取决于矩阵形状与物理 KV 共享，无公共页时会退回常规 GQA。
- 共享页实验沿用已准备的提示池，需要稳定的槽位、固定物理页和私有可写后缀。直接面向任意原生调度器的请求迁移或 KV 换页还需重新确认这些约束。

## 数据入口

{links}

[分阶段数据](初版.md) · [回放与核验脚本](audit.py) · [生成表格](tables.py) · [微基准与负结果](方法.md) · [交接](HANDOFF.md)
"""
Path("报告.md").write_text(report)
