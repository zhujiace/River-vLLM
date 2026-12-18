"""Keep the comparison tables and self-contained local page on the same data snapshot."""
from pathlib import Path
import json
import csv

root=Path(__file__).resolve().parent
data=json.loads((root/'summary.json').read_text())
t=data['table']
s=data['micro']
q=data['quality']
bq=data['batch_quality']
names=dict(bf16='全量 BF16',w4a16='原 River W4A16',a4='原生 W4A4',delay='诊断 · 最早 12 层切换',
           fixed11='固定 11 层后切换',fixed16='同引擎全 BF16')
html=(root/'board.html').read_text().replace('__STATS__',json.dumps(data,ensure_ascii=False).replace('<','\\u003c'))
(root/'index.html').write_text(html)
with (root/'speed.csv').open('w',newline='') as f:
    fields=['tpot','vs_bf16_pct','decode_tps','ttft','e2e','wall_tps','depth','mixed','pure','projection_MiB']
    w=csv.writer(f)
    w.writerow(['batch','variant',*fields,'rounds_tpot_ms'])
    for b,d in t.items():
        for k,r in d.items():
            w.writerow([b,k,*[r.get(name,'') for name in fields],json.dumps([round(x['tpot'],5) for x in r['rounds']])])
lines=[]
def section(title,head):
    lines.extend(['','## '+title,'','| '+' | '.join(head)+' |','|'+('|'.join(['---']+['---:']*(len(head)-1)))+'|'])
def row(*v):
    lines.append('| '+' | '.join(str(x) for x in v)+' |')

section('主结果',['批大小','实现','TPOT ms','各轮 TPOT ms','相对 BF16','解码 tok/s','平均 BF16 层数','TTFT ms','整批 ms'])
for b,d in t.items():
    for name in ['bf16','w4a16','a4']:
        r=d[name]
        per=' / '.join(f"{x['tpot']:.3f}" for x in r['rounds'])
        row(b,names[name],f"{r['tpot']:.3f}",per,f"{r['vs_bf16_pct']:+.2f}%",round(r['decode_tps']),f"{r['depth']:.2f}",f"{r['ttft']:.1f}",f"{r['e2e']:.1f}")
lines.append('\n原生 W4A4 相对同阈值 W4A16 的 TPOT 变化为 '+ '、'.join(f"B{b} {d['a4']['vs_w4a16_pct']:+.2f}%" for b,d in t.items())+'。负值表示更快。B1 每轮使用 8 个独立请求，高批次每轮 256 请求，128 个不同输入重复两次。解码吞吐以固定并发数除以平均 TPOT 计算。')
section('原生 W4A4 的实际分流',['批大小','最早切换','平均切换','最晚切换','混合层','整批纯 W4A4 层','逻辑投影权重 MiB','相对全量'])
for b,d in t.items():
    r=d['a4']
    row(b,*(f'{r[k]:.2f}' for k in ('first','depth','last','mixed','pure','projection_MiB')),f"{100*(r['projection_MiB']/1856-1):+.1f}%")
lines.append('\n按每步用到的每个投影矩阵只计一次，含 W4 刻度。全 BF16 投影权重为 1856 MiB。未测量实际显存读写流量。')
for b in ('64','128'):
    r=t[b]['a4']
    l=r['layers']
    lines.append(f"\nB{b} 第 8 层平均有 {l[7]['bf16']:.1f} 行 BF16、{l[7]['low']:.1f} 行 W4A4，第 16 层仍有 {l[15]['bf16']:.1f} 行 BF16。")
section('四组投影微基准',['总行数','BF16 行数','全量 BF16 µs','原 River µs','原生 W4A4 µs'])
for b,x in s.items():
    for h,r in x.items():row(b,h,*(f'{r[k]:.1f}' for k in ('bf16','w4a16','a4')))
lines.append('\n全量列始终全走 BF16，后两列按指定行数分流。合成张量，包含激活打包、分组缩放、输出散写，不含注意力与门控。数字为四个投影各自中位数的和。纯低精度变快与混合层变慢可以同时发生。')
section('保持同一引擎的固定层诊断和延后切换诊断',['批大小','路径','TPOT ms','相对同引擎全量','相对原生 vLLM 全量','平均混合层'])
for b in ('64','128'):
    for k in ('fixed16','fixed11','delay','a4'):
        r=t[b][k]
        row(b,names[k],f"{r['tpot']:.3f}",f"{r['vs_fixed16_pct']:+.2f}%",f"{r['vs_bf16_pct']:+.2f}%",f"{r.get('mixed',0):.2f}")
lines.append('\n固定 11 与 16 在一次引擎加载中交替计时，共享 River 的注意力实现和一个图内选择节点。延后切换与原策略单独加载，用相同的 River 注意力。延后策略仍检查 0.80，但将前 12 层通过的请求统一推迟至第 12 层后切换。固定策略未测质量。')
section('生成质量抽查',['配置','题数','宽松答对','严格答对','截断','高重复'])
for k,name in [('river','B1 原 River'),('fake','B1 W4A4 模拟'),('native','B1 原生 W4A4')]:
    r=q[k]
    row(name,64,*(r[f] for f in ('flex','strict','capped','repeat')))
for b in ('64','128'):
    for k,name in [('native','原生 W4A4'),('delay','延后切换')]:
        r=bq[b][k]
        row(f'B{b} '+name,128,*(r[f] for f in ('flex','strict','capped','repeat')))
lines.append(f"\nB1 原生 W4A4 与上一轮模拟逐 token 一致的回答为 {q['fake_pair']['identical']}/64。B1 在相同的前 64 题对比，另外两档是前 128 题，跨批次必须取共同题段。下表统一截取前 64 题。")
section('同一前 64 题的宽松 / 严格答对数',['路径','B1','B64','B128'])
for k,name in [('native','原生 W4A4'),('delay','延后切换')]:
    row(name,(str(q['native']['flex'])+' / '+str(q['native']['strict'])) if k=='native' else '未测',
        *(str(bq[b][k]['first64']['flexible'])+' / '+str(bq[b][k]['first64']['strict']) for b in ('64','128')))
lines.append('\nGSM8K 五样本提示，贪心自然停止，单题上限 1024 token，沿用冻结评分器。高重复指重复四元 token 片段比例至少 50%。题目已用于探索，质量抽检与速度定长运行分开，无法证明质量等效。')
(root/'tables.md').write_text('\n'.join(lines)+'\n')
