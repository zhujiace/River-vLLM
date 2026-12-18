"""Combine separately scored follow-ups with the pilot as one offline page."""
import json
from pathlib import Path

run=Path(__file__).resolve().parent

def panel(file,route,setting):
    color='--brand' if route=='A' else '--b'
    tag=f'路线 {route} · 追加 192 题复核'
    head=f"""<section class="panel" style="margin-top:18px;border-top:4px solid var({color})">
<div class="title"><h2>{tag}</h2><b>{setting}</b></div>"""
    path=run/file
    if not path.exists():
        return head+'<p class="small">等待候选与对照完成后配对评分。</p></section>'
    extra=json.loads(path.read_text())
    rows=[]
    for k,desc in [('questions_65_256','追加复核 · 第 65–256 题'),('questions_1_256','合计 · 含筛选题')]:
        r=extra[k]
        for m,title,label in [('flexible','宽松','flex'),('strict','严格','strict')]:
            paired=r['paired'][m]
            lo,hi=paired['cluster_bootstrap_95_pp']
            values=[desc,title,f"{r['river'][label]} / {r['n']}",f"{r['candidate'][label]} / {r['n']}",
                    f"{paired['delta_pp']:+.1f}",f"{lo:+.1f} ~ {hi:+.1f}",
                    f"{paired['candidate_only']} / {paired['reference_only']}"]
            rows.append('<tr>'+''.join(f'<td>{v}</td>' for v in values)+'</tr>')
    x=extra['questions_65_256']
    a=x['river']
    b=x['candidate']
    valid=lambda r: x['n']-r['marks']['strict_predictions'].count('[invalid]')
    refnote=('同阈值两组均为本次运行。' if route=='A' else
             '对照采用历史 B1 记录，首 64 题已复跑并逐 token 匹配。')
    return head+f"""
<p class="small">本表独立于上方筛选器。配置由首轮选出，仅用后 192 题复核。合计包含首轮 64 题。</p>
<div style="overflow:auto"><table><thead><tr><th>范围</th><th>评分</th><th>原 River</th><th>路线 {route}</th><th>变化（百分点）</th><th>配对 95% 区间</th><th>赢 / 输</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>
<p class="small">追加组平均退出层为 {b['depth']:.2f}。从原 River 到候选，截断 {a['capped']} → {b['capped']} 次，高重复 {a['repeat']} → {b['repeat']} 次，严格格式可抽取 {valid(a)} → {valid(b)} 题。{refnote}</p>
</section>"""


if __name__=='__main__':
    pilot=(run/'summary.json').read_text()
    assert all(c['state']=='complete' for c in json.loads(pilot)['cases'])
    page=(run/'board.html').read_text().replace('__PAYLOAD__',pilot.replace('<','\\u003c'))
    assert '<!--FOLLOW_UP-->' in page
    cards=panel('follow80.json','A','固定阈值 0.80 · W4A4 G32')
    cards+=panel('extension.json','B','固定阈值 0.50 · FFN 6144')
    page=page.replace('<!--FOLLOW_UP-->',cards).replace('组完成','组初筛完成')
    if (run/'follow80.json').exists() and (run/'extension.json').exists():
        a=json.loads((run/'follow80.json').read_text())['questions_65_256']
        b=json.loads((run/'extension.json').read_text())['questions_65_256']
        link=f"""<div class="note across" style="margin-top:0"><span><b>追加 192 题 · 宽松评分</b>　A 0.80 答对 {a['candidate']['flex']} 题，同阈值原 River {a['river']['flex']} 题。B 0.50 答对 {b['candidate']['flex']} 题，同阈值原 River {b['river']['flex']} 题。</span><a style="color:var(--brand)" href="#extra">查看配对区间 ↓</a></div>"""
        page=page.replace('<div class="nav">',link+'<div class="nav">').replace(cards,'<div id="extra">'+cards+'</div>')
    temp=run/'index.partial' 
    temp.write_text(page)
    temp.replace(run/'index.html')
