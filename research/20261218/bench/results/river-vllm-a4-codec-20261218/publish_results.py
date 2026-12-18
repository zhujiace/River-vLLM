"""Build experiment note and the interactive, offline board from verified measurements."""
from pathlib import Path
from statistics import mean
import json

root=Path(__file__).resolve().parent
read=lambda f:json.loads((root/f).read_text())
data=read('summary.json')
assert len(data['verified'])==11
assert not data['flags'],data['flags'][:3]
pc=lambda x,y:100*(x/y-1)
s=data['speed']
r=data['replay']
text=['''# 少读权重能否加速逐请求动态退出？

2026-12-18　[交互看板](index.html) · [计时表](speed.csv) · [方法与复现](方法.md) · [汇总数据](summary.json) · [交接](HANDOFF.md)

**此次未超过同引擎全量 BF16。** 直接从四位码恢复 BF16 能减少 DRAM 流量，但额外的例外取数、解包和重复恢复抵消了这部分收益。真实分流重放中，联合编码两个批次都更慢。独立压缩 BF16 在 B64 有局部收益，因此继续扩展并接入 vLLM。B128 保留相同方向的负对照。当前建议保留原推理默认值。

## vLLM 全模型解码

同引擎 BF16 与独立压缩为本轮重测。原动态五路是相同图结构的直接对照，四路是上一轮 B128 最快版本。两种原动态均来自[同日历史运行](../river-vllm-a4-small-20261218/报告.md)。单位为毫秒，吞吐为批大小除以平均 TPOT。墙钟含 prefill。峰值为 PyTorch 分配量。

| 批次 | 方案 | TPOT ↓ | 相对本轮 BF16 | decode tok/s | 平均退出深度 | TTFT | 批次墙钟 | 峰值 GiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|''']
for b,v in s.items():
    for key,name in [('full','全量 BF16'),('lean','原动态五路'),('small','原动态四路'),('codec','五路 + 独立压缩')]:
        x=v[key]
        text.append(f"| B{b} | {name} | {x['tpot']:.3f} | {pc(x['tpot'],v['full']['tpot']):+.2f}% | {x['tps']:,.0f} | {x['depth']:.3f} | {x['ttft']:.1f} | {x['wall']:.1f} | {x['peak']:.2f} |")
text.append('')
for b,v in s.items():
    x=v['codec']
    assert x['tpot']>v['full']['tpot']
    text.append(f"- B{b} 三轮为 "+'、'.join(f'{t:.3f}' for t in x['rounds'])+f" ms。相对历史五路变动 {pc(x['tpot'],v['lean']['tpot']):+.2f}%，峰值增加 {x['peak']-v['lean']['peak']:.2f} GiB。要追平本轮全量 BF16 仍需每步减少 {x['tpot']-v['full']['tpot']:.3f} ms。")
text.append('''
B64 的变化在轮间波动量级，跨运行小差异不作为稳定收益。CUDA Graph 只在有 1–15 行 W4A4 时替换 Gate/Up，保留原权重供其他混合图使用，所以单次读量下降仍可能增加常驻显存。每个批次各 256 条请求的三轮输出 ID 和独立审计的 32,512 项逐步深度均与原动态相同。保留 0.8 即时门控和 BF16 prefill，未做固定退出、延迟切换或新的任务质量评测。

## 先测联合编码

真实第 7 层 Gate/Up，主干与低精度行数分别为 58+6、116+12。以下各行采用自身运行中的配对旧核。普通调度、定址分块、专用核分别见 [pilot04](pilot04/result.json)、[fixed01](fixed01/result.json) 和 [dedicated01](dedicated01/result.json)。主核计数器来自 [counters01](counters01/metrics.csv)，只用于分析读量和指令。

| 批次 | 实验与核 | 旧核 µs | 候选 µs | 候选相对变化 |
|---|---|---:|---:|---:|''')
for b,h in [(64,58),(128,116)]:
    for folder,name,code in [('pilot04','逐码查表','1414'),('pilot04','字节重排','2414'),('pilot04','索引分块','3414'),('fixed01','定址分块','5414'),('dedicated01','单例修补 + 联合恢复','6414' if b==64 else '6424'),('dedicated01','单例修补 + 独立压缩','7414' if b==64 else '7424')]:
        t=next(x['us'] for x in read(folder+'/result.json') if (x['b'],x['h'])==(b,h))
        text.append(f"| B{b} | {name} {code} | {t['old']:.2f} | {t[code]:.2f} | {pc(t[code],t['old']):+.2f}% |")
text.append('''
### 物理读量和指令

主核单次独立 NCU 采样。DRAM 与 L2 统计包括激活等流量。414 是同一调度下直接读原始 BF16 和 W4 的对照。1414 为逐码查表，5414 为定址分块。计数器没有覆盖后续 6、7 号专用核。

| 批次 | 主核 | DRAM 读 MiB | L2 读 MiB | 百万 warp 指令 | Tensor 活跃度 |
|---|---|---:|---:|---:|---:|''')
for t in data['telemetry']:
    if t['method'] in ['old','414','1414','2414','5414']:
        text.append(f"| B{t['b']} | {t['method']} | {t['dram_mib']:.2f} | {t['l2_mib']:.2f} | {t['inst_m']:.2f} | {t['sm__pipe_tensor_cycles_active']:.1f}% |")
text.append('''
B128 定址分块把 DRAM 读量降到接近全量 BF16 的 67.83 MiB。L2 读取仍有约 332 MiB，原核约 338 MiB。多个 BF16 行块仍要重复访问权重和恢复片段。相同列块上的四位码也可能被高低精度 CTA 分别访问。减少 DRAM 读量没有同比减少 L2 工作或指令，不能仅用逻辑压缩比推算 TPOT。

## 完整历史轨迹的 Gate/Up 重放

[重放代码](trajectory.py) · [B64](replay01/b64.json) · [B128](replay01/b128.json)。每种使用相同的真实权重、实际请求行计划、合成激活。只在混合层执行对应投影，表中时间为每次混合层的平均微秒。BF16 列也只覆盖这些位置。联合路径对多例外块用 W4 加差值恢复，独立对照对多例外块保留原始 BF16。

| 批次 | 步数 | 混合层次数 | 专用核次数 | BF16 | 原动态 | 联合 | 独立 | 联合相对原动态 | 独立相对原动态 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|''')
for b,row in r.items():
    t=row['us']
    text.append(f"| B{b} | {row['steps']} | {row['mixed']} | {row['few']} | {t['bf']:.2f} | {t['old']:.2f} | {t['joint']:.2f} | {t['compact']:.2f} | {pc(t['joint'],t['old']):+.2f}% | {pc(t['compact'],t['old']):+.2f}% |")
text.append('''
独立压缩 B64 的 16 组重放全部更快，折合每步节省 0.037 ms。B128 的 8 组全部更慢，折合每步增加 0.083 ms。联合方案两档共 24 组均未胜出。重放不包含 attention、路由或调度，数值不能直接从 TPOT 中扣除。

### 扩展投影

[逐项时间](other02/result.json)。第 2、7、11 层，6 和 12 行低精度。先分组取中位数，再对三层和两个分流等权平均。每个形状选择同一最快候选。所有候选按 int16 位模式比较输出，额外检查 1、8、9、15 行。

| 批次 | 投影 | 原核 µs | 独立压缩最快 µs | 变化 |
|---|---|---:|---:|---:|''')
for key,t in read('other.json').items():
    b,k,n=key.split('-')
    name='QKV' if n=='3072' else 'Down' if k=='8192' else 'O'
    old=mean(t['old'])
    val=min(mean(v) for label,v in t.items() if label!='old')
    text.append(f"| B{b} | {name} | {old:.2f} | {val:.2f} | {pc(val,old):+.2f}% |")
text.append('''
## 决策

保留实验实现和复现脚本。联合解码没有显示足以接入的净收益，进入 [vLLM 对照](bound.py) 的只有独立压缩 Gate/Up。其余投影采用原核。当前证据仅适用于这张卡、该模型、该分流与所测实现，不能排除其他硬件或不同并行策略。若继续路线 A，应直接减少跨行块重复解码，并同时看 L2 读量与指令数，再决定是否做整机评估。[看板路线 B](index.html#route-b) 已记录嵌套权重和分组残差的质量与效率验证顺序。''')
(root/'报告.md').write_text('\n'.join(text)+'\n')
(root/'index.html').write_text((root/'board.html').read_text().replace('__DATA__',json.dumps(data,ensure_ascii=False)))
