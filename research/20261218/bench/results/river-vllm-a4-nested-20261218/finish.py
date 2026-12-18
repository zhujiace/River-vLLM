from pathlib import Path
import json,re,ast
root=Path(__file__).resolve().parent
project=root.parents[2]
data=json.loads((root/'summary.json').read_text())
assert not data['flags'],data['flags'][:5]
s=data['speed']
pair=lambda key:'、'.join(f"{s[b][key]['tpot']:.3f}" for b in ['64','128'])
title='River-vLLM 路线 B 共享 W4 基座与分组残差'
intro=f"""保留原 GPTQ 码和 0.80 逐请求门控。R4 动态在 B1 的 64 题 GSM8K 上宽松答对 23 题、严格答对 11 题，原动态为 22、16 题。三任务合并解码 PPL 高 0.52%。B64、B128 在线恢复 TPOT 分别为 {pair('online')} ms，预重建为 {pair('dense')} ms，同日同引擎全量 BF16 为 {pair('bf')} ms。在线与预重建的输出和门控轨迹一致，未实现相对 BF16 的加速。"""
links=' · '.join(f'[{label}](../bench/results/{root.name}/{fn})' for label,fn in [('交互看板','index.html'),('报告','报告.md'),('方法','方法.md'),('计时表','speed.csv'),('交接','HANDOFF.md')])
(root/'HANDOFF.md').write_text(f'''# {title}　2026-12-18

**已完成，无待恢复作业。** [看板](index.html) · [报告](报告.md) · [复现](方法.md) · [数据](summary.json)

{intro}

1. 本轮为嵌套权重方向。R4、R7 是基座以外的残差位数。只临时绑定解码图的 BF16 参数，预填充恢复原权重。原始门控阈值和控制流不变，近似重建会改变部分决策。无训练、未改变默认引擎。
2. [编码](nested.py) · [B1](integrate.py) · [重排核](kernel/remap.cuh) · [在线实现](serve.py) · [真实请求行重放](replay.py)。只融合 Gate/Up 且仅在 1–15 行 W4A4 时启用，其他位置预重建。不要把微基准里的压缩率直接当作整机加速或显存节省。
3. 成功案例为 {', '.join(data['verified'])}。首次 forced-80 缺少重放开关，已排除。核验 {data['hash_count']} 个去重输入与源码路径。每秒进程监控未见可识别的额外计算干扰，不能排除短暂活动。
4. 建议先验证多个 warp 能否共享已经恢复的值，分别量化同步成本和减少的 L2 流量。新格式要独立核对 B1 质量与实际退出轨迹。旧证据见 [路线 A](../river-vllm-a4-codec-20261218/报告.md)。通过 reproduce.sh 在新目录复现。
''')
for p in root.glob('*.py'):ast.parse(p.read_text())
for f in ['index.html','报告.md','方法.md','HANDOFF.md']:
    links_in_file=re.findall('href="([^"]+)"' if f.endswith('html') else r'\]\(([^)]+)\)',(root/f).read_text())
    for link in links_in_file:
        assert (root/link.split('#')[0]).exists(),(f,link)
for file,prepend in [('docs/index.md',False),('River-LLM/HANDOFF.md',True)]:
    p=project/file
    src=p.read_text()
    if root.name in src:continue
    if prepend:p.write_text(f'## {title}（2026-12-18，已完成）\n\n{intro}无待恢复作业。\n\n{links}\n\n'+src)
    else:p.write_text(src.rstrip()+f'\n\n### 2026-12-18 {title}\n\n{intro}\n\n{links}\n')
print(intro)
