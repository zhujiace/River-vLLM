from pathlib import Path
import json
from statistics import mean
root=Path(__file__).resolve().parent
data=json.loads((root/'summary.json').read_text())
assert len(data['verified'])==15
quality=data['quality']
timing=data['speed']
relative=lambda x,y:100*(x/y-1)
lines=['''# 路线 B　共享 W4 基座与分组残差

2026-12-18　[看板](index.html) · [方法](方法.md) · [TPOT 数据](speed.csv) · [核验汇总](summary.json) · [交接](HANDOFF.md)

**共享基座可以减少显存读取，但当前实现未超过同引擎 BF16。** 在 RTX 3090 上，R4 将 Gate/Up 混合权重载荷从 80.5 MiB 降到 33 MiB。B128 的物理 DRAM 读量大幅降低，L2 读量和指令数反而上升。建议保留原推理默认值。

R4、R7 分别表示在原 GPTQ 四位码上增加 4 位、7 位分组残差。高精度行恢复成近似 BF16 权重后计算，低精度行继续执行 W4A4。BF16 prefill 不变。即时门控仍为 0.80，近似权重会改变个别 token 的退出决策。没有引入固定退出层或第三种执行精度。

## 完整 vLLM 解码

所有高精度投影在 decode 时使用各方案对应的权重。R4 在线版只在 Gate/Up 的 W4A4 行数为 1–15 时把恢复融合进异构核。R4 预重建版全程使用预先恢复的权重。其余投影和路由两版等价。全量 BF16 和原动态五路取同日同引擎的[全量基线](../river-vllm-a4-codec-20261218/报告.md)与[动态基线](../river-vllm-a4-small-20261218/报告.md)。小差异受跨运行波动影响。

| 批次 | 路径 | TPOT ms ↓ | 相对 BF16 | decode tok/s | 平均深度 | TTFT ms | 批次墙钟 ms | 峰值 GiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|''']
for b,s in timing.items():
    for key,title in [('bf','全量 BF16'),('old','原动态五路'),('dense','R4 预重建'),('online','R4 在线恢复')]:
        x=s[key]
        lines.append(f"| B{b} | {title} | {x['tpot']:.3f} | {relative(x['tpot'],s['bf']['tpot']):+.2f}% | {x['tps']:,.0f} | {x['depth']:.3f} | {x['ttft']:.1f} | {x['wall']:.1f} | {x['peak']:.2f} |")
lines.append('')
for b,s in timing.items():
    e=s['online']
    lines.append(f"- B{b} 在线恢复三轮 TPOT 为 "+'、'.join(f'{v:.3f}' for v in e['rounds'])+f" ms。相对预重建变化 {relative(e['tpot'],s['dense']['tpot']):+.2f}%，平均每步 {e['few']:.2f} 层使用专用核。")
lines.append('''
每个批次 256 条请求，三轮各生成 128 token。在线版与预重建版的生成 ID 和单独审计的 32,512 个退出深度完全相同。两者使用同一套近似参数。这一校验不说明与原动态输出相同。为支持完整图、通用混合图和原始预填充，保留预重建和原始权重。在线版还保存小行数分支的重排副本，所以峰值显存增加。

## B1 生成和退出

GSM8K 前 64 题，自然停止。全量诊断只执行高精度分支。重合为生成 ID 序列与对应原模型完全一致的题数。区间为按题配对 bootstrap 的宽松准确率差异 95% 区间，单位为百分点。

| 路由 | 权重 | 宽松 | 严格 | 平均退出层 | 平均长度 | 截断 / 高重复 | 重合 | 差异区间 |
|---|---|---:|---:|---:|---:|---:|---:|---:|''')
for k,title in [('bf','BF16'),('r7-100','R7'),('r4-100','R4'),('native','原 W4A4'),('r7-80','R7'),('r4-80','R4')]:
    r=quality[k]
    mode='全量' if k=='bf' or k.endswith('100') else '动态'
    ci=r.get('paired',{}).get('flexible',{}).get('cluster_bootstrap_95_pp')
    interval='—' if not ci else f'[{ci[0]:+.2f}, {ci[1]:+.2f}]'
    lines.append(f"| {mode} | {title} | {r['flex']} | {r['strict']} | {r['depth']:.3f} | {r['length']:.1f} | {r['capped']} / {r['repeat']} | {r.get('identical','—')} | {interval} |")
lines.append('''
R4 动态宽松多答对 1 题，严格少答对 5 题。R7 权重误差较小，动态宽松少答对 4 题。自由生成可能因为早期的微小差异分叉。测试前缀已多次用于探索，区间较宽，不能据此判定任务质量等效或某个位宽更准确。

### 相同参考序列下的困惑度

每个任务 16 条，排除预填充产生的首 token。合并 PPL 按 token 加权，共 4,329 个位置，其中 2,905 个来自 MATH-500。变化区间为按任务分层、按序列配对 bootstrap 估计。详细记录见 [PPL](perplexity.json)。

| 路由 | 权重 | HellaSwag | MBPP | MATH-500 | 合并 PPL | 变化 | 95% 区间 | 退出层改变 |
|---|---|---:|---:|---:|---:|---:|---:|---:|''')
for tau in ('100','80'):
    p=data['perplexity'][tau]
    for bits in ('0','7','4'):
        t=p['all'][bits]
        label='原始' if bits=='0' else 'R'+bits
        vals=' | '.join(f"{p[k][bits]['ppl']:.4f}" for k in ('hellaswag','mbpp','math500','all'))
        lines.append(f"| {'全量' if tau=='100' else '动态'} | {label} | {vals} | {t['rel']:+.2f}% | [{t['ci'][0]:+.2f}%, {t['ci'][1]:+.2f}%] | {t['changes']} / {t['tokens']} |")
lines.append('''
## 存储与计算

[扫描结果](scan01/result.json)覆盖 105 个矩阵和 9.12 亿个权重。相对 L2 误差以所有元素的平方和计算。仅用于估计权重逼近误差。7 位按字节对齐。没有重新训练主干或改动 W4 码。

| 恢复方式 | 相对 L2 误差 | 逐值相同 |
|---|---:|---:|''')
for k,v in data['scan'].items():
    label={'0':'只用 W4 基座','7fit':'R7 另拟合基座尺度'}.get(k,'R'+k)
    lines.append(f"| {label} | {100*v['rel']:.4f}% | {100*v['exact']:.2f}% |")
lines.append('''
### Gate/Up 微基准与轨迹重放

第 2、7、11 层，6 或 12 行 W4A4，下面是六个条件的中位时间等权平均，单位为微秒。每种布局分别列出四个配置中平均最快的配置。初始布局以原 IMMA 顺序存储四位码。重排版把高精度分支相邻元素放到寄存器上下半部，低精度分支在激活端转置。均通过目标重建权重和投影输出逐位核验。

| 批次 | 布局 | 原核 | R4 预重建 | R4 在线 | R7 预重建 | R7 在线 |
|---|---|---:|---:|---:|---:|---:|''')
for b,layouts in data['gate'].items():
    for k,x in layouts.items():
        items=[]
        for bits in ('4','7'):
            code=min((c for c in x if c.startswith(bits)),key=x.get)
            items.extend([f"{x['dense'+bits]:.2f}",f'{x[code]:.2f} ({code})'])
        lines.append(f"| B{b} | {'初始' if k=='gate01' else '重排'} | {x['old']:.2f} | "+' | '.join(items)+' |')
lines.append('')
for b,r in data['replay'].items():
    t=r['us']
    lines.append(f"- B{b} 的旧门控轨迹共 {r['count']} 个适用位置。重排 R4 的 4414 配置在线恢复 {t['nested']:.2f} µs，预重建 {t['dense']:.2f} µs，变化 {relative(t['nested'],t['dense']):+.2f}%。{r['groups']} 组中 {r['wins']} 组更快，折合每步变化 {r['delta_ms']:+.3f} ms。")
lines.append('''
### 读量减少后还剩哪些开销

[NCU 独立运行](counters01/metrics.csv)取第 7 层，B64 的 58+6 和 B128 的 116+12。只采样主核。在线布局使用同样的 4414 配置，原核沿用之前的 424 配置，比较含分块差异。

| 批次 | 主核 | DRAM 读 MiB | L2 读 MiB | 百万 warp 指令 | Tensor 活跃度 |
|---|---|---:|---:|---:|---:|''')
for v in data['telemetry']:
    if v['method'] not in ('old','nested4414','remap4414'):continue
    lines.append(f"| B{v['b']} | {v['method']} | {v['dram_mib']:.2f} | {v['l2_mib']:.2f} | {v['inst_m']:.2f} | {v['sm__pipe_tensor_cycles_active']:.1f}% |")
lines.append('''
## 结论与下一步

- 高精度行在各个行块中反复读取基座、残差和尺度，执行码值展开、缩放和 BF16 乘加。重排减少部分指令，仍未同步降低 L2 读量。仅凭本次计数无法给出各因素的独立因果占比。
- B64 的微基准小幅收益在真实行计划和完整推理中没有稳定复现。B128 的重建开销比较明显。没有把这一路径设为默认实现。
- 下一轮优先验证一个线程块内多个 warp 共享已经恢复的权重片段，保留 K 维累加顺序。先测寄存器、共享内存、同步成本与 L2 实际读量，再看完整轨迹。质量方面需要独立题集复核严格评分和门控分叉，特别是变化集中在阈值附近的 token。''')
(root/'报告.md').write_text('\n'.join(lines)+'\n')
(root/'index.html').write_text((root/'board.html').read_text().replace('__DATA__',json.dumps(data,ensure_ascii=False)))
