"""Generate Markdown tables from completed verified sets."""
from pathlib import Path
import json

root=Path(__file__).resolve().parent
data=json.loads((root/'summary.json').read_text())
numeric=json.loads((root/'diagnostics.json').read_text())
names={'river':'原 River','a32':'A · G32','a128':'A · G128','b4096':'B · 4096',
       'b6144':'B · 6144','b7168':'B · 7168','bf16':'全量 BF16'}
cases=sorted(data['cases'],key=lambda r:(0 if r['tau']==100 else r['tau'],list(names).index(r['name'])))
print('## B1 配对结果\n')
print('每组 64 题。均层为平均退出层，长度为每题平均生成 token 数。数值匹配只对宽松抽取值进一步按十进制数值核对，作为格式诊断。\n')
print('| 阈值 | 配置 | 宽松 | 严格 | 数值匹配 | 均层 | 轻量层 | 长度 | 截断 | 高重复 |')
print('|---|---|---:|---:|---:|---:|---:|---:|---:|---:|')
for c in cases:
    assert c['state']=='complete' and c['total']==64
    t='—' if c['tau']==100 else '%.2f'%(c['tau']/100)
    print(f"| {t} | {names[c['name']]} | {c['flex']} | {c['strict']} | {numeric[c['key']]['numeric']} | {c['depth']:.2f} | {16-c['depth']:.2f} | {c['length']:.1f} | {c['capped']} | {c['repeat']} |")
print('\n## 同阈值下相对原 River 的配对差异\n')
print('“赢 / 输”为仅候选和仅原 River 答对的题数。括号内为逐题配对 bootstrap 95% 区间，变化和区间单位均为百分点。\n')
print('| 阈值 | 配置 | 宽松赢 / 输 | 宽松变化 | 严格赢 / 输 | 严格变化 |')
print('|---|---|---:|---:|---:|---:|')
for c in cases:
    if c['name'] in ('bf16','river'):
        continue
    cols=['%.2f'%(c['tau']/100),names[c['name']]]
    for metric in ('flexible','strict'):
        p=c['paired']['river-'+str(c['tau'])][metric]
        lo,hi=p['cluster_bootstrap_95_pp']
        cols.extend([f"{p['candidate_only']} / {p['reference_only']}",f"{p['delta_pp']:+.2f}（{lo:+.2f}, {hi:+.2f}）"])
    print('| '+' | '.join(cols)+' |')
