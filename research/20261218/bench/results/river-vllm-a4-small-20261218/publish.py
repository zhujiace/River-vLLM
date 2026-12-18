"""Build the local report and offline dashboard from verified run outputs."""
from pathlib import Path
import json

root=Path(__file__).resolve().parent
data=json.loads((root/'summary.json').read_text())
t=data['timing']
out=['''# 逐请求动态退出能超过同引擎全量 BF16 吗？

2026-12-18 · [交互看板](index.html) · [方法和复现](方法.md) · [计时 CSV](speed.csv) · [核验与汇总](summary.json) · [交接](HANDOFF.md)

**本次三项优化都做了实测，B64、B128 仍未超过同一 River 引擎的全量 BF16。** 小行数网格和 GPU 路由降低了动态退出的成本。将双半段 INT4 乘加改成一次较短点积加零点校正反而增加耗时，未用于最终生成。

模型为 Llama 3.2 1B Instruct，单张 RTX 3090，BF16 预填充，解码逐请求逐 token 以 0.80 门控，首次通过后在下一层切换 W4A4。每个请求仍计算 16 层。所有新增分支只选择实现，没有固定、延后或统一任何请求的退出时间。

## 同一引擎的解码结果

| 批次 | 路径 | 三轮 TPOT ms | 均值 ms | 较全量 | 较旧动态 | 解码 tok/s | 峰值 GiB |
|---|---|---|---:|---:|---:|---:|---:|''']
names={'full':'全量 BF16','old':'上轮动态','switch':'三路调度','small':'四路专用网格','lean':'五路统一布局'}
for b,table in t.items():
    for k,label in names.items():
        r=table[k]
        rounds=' / '.join(f'{x:.3f}' for x in r['rounds'])
        out.append(f"| B{b} | {label} | {rounds} | {r['tpot']:.3f} | {r['vs_full']:+.2f}% | {r['vs_old']:+.2f}% | {r['tps']:.0f} | {r['peak']:.2f} |")
out.append('''
TPOT 越小越好。每轮 256 个请求，各输出 128 token。全量 BF16 和三种新方案在本轮独立计时，旧动态为 [同日同卡存档](../river-vllm-a4-mix-20261218/报告.md)。同引擎对照使用相同的注意力、KV 预算和调度，去除门控。峰值为 PyTorch 分配显存，包含 vLLM 缓存和图捕获。三次测量为相同输入的重复，接近的结果不作显著性判断。
''')
for b,table in t.items():
    k=min(['small','lean','switch'],key=lambda k:table[k]['tpot'])
    r=table[k]
    gap=r['tpot']-table['full']['tpot']
    frac=gap/r['tpot']*100
    h=data['counts'][b]
    out.append(f"- **B{b}** 最低均值来自{names[k]}，还需节省 {gap:.3f} ms，即从该版继续降低 {frac:.2f}% 才能追平全量。平均退出深度 {r['depth']:.2f}，每步混合 {r['mixed']:.2f} 层，整批纯 W4A4 只有 {r['pure']:.2f} 层。")
out.append('''
建议保留统一布局作为后续研究用实现。四路和五路性能接近，统一布局减少了重复打包。当前以速度为目标时仍优先使用同引擎全量 BF16。

## 三项实验的证据

**小行数分支。** 在真实轨迹中，B64、B128 的混合层分别有 67.8%、56.4% 仅含 1–15 个 W4A4 行。8 行以内采用交换操作数的整数矩阵乘法，并跳过空行量化。仅做这一改动，8 行时四组投影合计在 B64 从 265.1 降至 259.0 µs，在 B128 从 404.2 降至 399.0 µs。配合按行数专门生成的网格和重新排列的权重后，实际生成有进一步改善。[8 行试验](tiny01/result.json) · [小行数选型](few01/result.json) · [分块决策](pick.json)

**量化与缩放。** 对每组 32 个通道，短点积版本先使用有符号四位码，再用预计算的权重和恢复非对称零点。相同输入逐值相等。在 B64 的 6 个低精度行上，四组投影合计从 264.1 增至 295.9 µs。在 B128 的 12 个低精度行上，从 391.1 增至 480.9 µs。减少矩阵乘加工作量未抵消额外读写和校正计算，最终沿用原有分解。[逐组数据](affine01/result.json)

**门控与调度。** 保留余弦分数和原始舍入。三路调度把判门、退出记录和稳定行分组放进同一个 warp，直接写 CUDA Graph SWITCH。四路加入少数 W4A4 行专用路径。五路进一步处理少数 BF16 行，全部混合与纯 W4A4 路径共用重排布局。这两项同时变化，无法用五路与四路的差值单独归因于某一项。[路由核](kernel/route5.cu) · [五路图](lean.py)

## 还剩多少混合投影开销？

取 16 个真实解码步的行划分，单独重放其中混合层的四组投影。下表以每步毫秒计，旧版和四路在同一个微基准中轮换测量。

| 批次 | 同位置 BF16 | 旧版动态 | 四路专用 | 四路仍多用 | 已消除的投影额外开销 |
|---|---:|---:|---:|---:|---:|''')
for b,r in data['pairs'].items():
    o,n,f=r['old'],r['new'],r['bf']
    out.append(f'| B{b} | {f:.3f} | {o:.3f} | {n:.3f} | {n-f:.3f} | {100*(o-n)/(o-f):.1f}% |')
out.append('''
重放用合成张量，不含门控、注意力和 KV。不能直接从完整 TPOT 减掉这些测量值。它显示混合投影仍有额外成本。平均每个请求切换约 4.75 层，整批却几乎没有纯低精度尾段。大部分切换后的层仍需同时准备两套投影。下一次值得独立测量余弦判门、打包、分支和写回各自的成本，优先判断把门控与归一化或前一投影写回结合能省下多少时间。

## 一致性与限制

两版各通过 776 组全行数划分检查，统一布局还通过 8 组纯尾部检查。每档 256 个定长请求，三轮 ID 均与上轮一致，独立审计每档 32,512 个解码行的深度和阶段保持一致。每版另抽检 2,674 个真实解码行，满批及补齐场景的退出深度、隐藏态、logits、各层新写入的 KV 均与独立分组一致。未新增自然停止或任务准确率测试。

所有成功作业均串行执行。秒级 pmon 采样没有发现其他计算任务活跃，仍不能排除短暂干扰。所有候选先检查输出，flex01 的 242 分块漏算列，已由修正后的 flex02 替代。未改动默认推理路径。
''')
(root/'报告.md').write_text('\n'.join(out))
(root/'index.html').write_text((root/'board.html').read_text().replace('__DATA__',json.dumps(data)))
