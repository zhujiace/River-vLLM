import json
from pathlib import Path
from statistics import mean

root=Path(__file__).parent
data=json.loads((root/'summary.json').read_text())
t=data['timing']
out=['''# 逐请求 W4A4 动态退出与 GPU 资源利用

2026-12-18 · RTX 3090 · Llama 3.2 1B Instruct · [看板](index.html) · [方法与复现](方法.md) · [汇总](summary.json) · [交接](HANDOFF.md)

**共享 BF16 权重片段降低了混合投影开销。完整解码的 TPOT 在 B64 下降 7.9%，B128 下降 12.1%，两档仍慢于全量 BF16。** 每个请求每个 token 都独立计算 0.80 门控，保持触发后的下一层切换到 W4A4。未使用固定退出层、延后切换或共同退出。

## 实际解码

| 批次 | 方案 | 三轮 TPOT ms | 均值 ms | 解码 tok/s | TTFT ms | 整批 ms |
|---|---|---|---:|---:|---:|---:|''']
for b,d in t.items():
    for key,title in [('bf','原生 vLLM 全量'),('old','旧动态'),('opt','优化动态')]:
        r=d[key]
        rounds=' / '.join(f'{x:.3f}' for x in r['rounds'])
        out.append(f"| B{b} | {title} | {rounds} | {r['tpot']:.3f} | {r['tps']:.0f} | {r['ttft']:.1f} | {r['wall']:.1f} |")
out.append('''
全量 vLLM 和优化动态均为本轮三轮实测。旧动态与同一 River 引擎的全量对照来自 [同日同卡存档](../river-vllm-a4-speed-20261218/报告.md)。满批解码吞吐按批大小除以 TPOT 换算。两套引擎的注意力和 CUDA Graph 有差异，评估动态退出本身时优先看同引擎对照。
''')
for b,d in t.items():
    o=d['opt']
    out.append(f"- B{b} 距原生全量还差 {o['tpot']-d['bf']['tpot']:.3f} ms（+{o['vs_bf']:.2f}%）。相对 River 全量 {d['matched']:.3f} ms 还差 {o['tpot']-d['matched']:.3f} ms（+{o['vs_matched']:.2f}%）。平均 BF16 深度 {o['depth']:.2f}，混合层 {o['mixed']:.2f}，整批纯低精度层 {o['pure']:.2f}。")
out.append('''
四种投影、两档批次共 776 个行数划分全部逐值一致。每档 256 个定长请求的三轮生成 ID 及另一次审计的每步退出深度与旧版相同。没有重新评估任务质量。各作业串行运行，pmon 一秒采样未发现外部计算进程活跃，无法排除采样间隙内的干扰。

## 单独重放混合层

按真实轨迹选取 16 个解码步，仅重放各步混合层中的投影，张量为合成数据。每步平均耗时如下。

| 批次 | 同位置全 BF16 ms | 旧动态 ms | 优化动态 ms | 动态耗时降幅 | 已消除的额外开销 |
|---|---:|---:|---:|---:|---:|''')
for b,r in data['replay'].items():
    old,new,bf=r['old'],r['new'],r['bf']
    out.append(f'| B{b} | {bf:.3f} | {old:.3f} | {new:.3f} | {100*(1-new/old):.1f}% | {100*(old-new)/(old-bf):.1f}% |')
out.append('''
额外开销的消除比例为（旧动态 − 优化动态）/（旧动态 − BF16）。这个比值仅描述投影重放。即使后续把混合投影优化至与纯 BF16 持平，完整解码仍要承担门控与分流开销，且每步可获得纯 W4A4 收益的层数不足半层。

## GPU 是否饱和

原内核把相同权重片段分别送到多个 16 行分块。新内核让 32 或 64 行共享片段，K 维分工和累加顺序保持一致。[分块配置](chosen.json) · [接入代码](optimized.py)

与第 8 层平均分流接近的独立矩阵乘法采样如下。各项依次为优化前 → 优化后。读量是 Nsight Compute 的实际 DRAM 总读取，包含输入等数据。

| 批次 BF16 + W4A4 | 投影 | 显存读取 MiB | Tensor 活跃 % | L2 吞吐 % | 显存吞吐 % |
|---|---|---:|---:|---:|---:|''')
for a,c in zip(data['before'],data['after']):
    if a['h']<a['b']//2:continue
    name='Gate/Up' if a['n']==16384 else 'Down'
    values=' | '.join(f'{a[k]/v:.1f} → {c[k]/v:.1f}' for k,v in [('dram__bytes_read',2**20),('sm__pipe_tensor_cycles_active',1),('lts__throughput',1),('dram__throughput',1)])
    out.append(f"| {a['b']} 行，{a['h']} + {a['b']-a['h']} | {name} | {values} |")
out.append('''
**存在局部访存瓶颈。** 原 B128 Gate/Up 的 L2 已达 90.2%，Tensor 管线活跃度仅 20.6%。减少重复读取后，其 Tensor 活跃度上升至 31.4%。B64 优化后的 Gate/Up 显存吞吐达 87.9%。继续提高峰值算力无法自动消除这些访问。参考 [NVIDIA 的指标说明](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#metrics-guide)。

整张前向图另取三个解码步，原生 BF16 的 Tensor 管线活跃度在 B64、B128 分别为 23.6%、27.0%，原动态为 8.0%、11.3%。图分析会扰动重放时长，这些数值只作粗判，不能将剩余百分比当作可兑现的加速空间。即使某一资源满载，相同输入下的无分析工具 TPOT 仍能衡量该并发下的实际性能。外部任务抢占、频率漂移和不同的调度条件都可能改变比较结果。

**下一步。** 优先处理低精度行很少且仍需读取整套 W4 权重的情形。B128 的 Gate/Up 每层两套投影权重和刻度合计约 80.5 MiB，已接近此次独立采样的 83.4 MiB 总读量。继续在同一布局内优化 BF16 行复用，能减少的读取量已经有限。[前期 W4A16 实验](../river-vllm-lossless-20261216/报告.md) 已验证校正码可以精确恢复 GPTQ，单次读取原型却因额外指令和同步变慢。建议先保持两套权重，对 W4A4 分支试验小行数专用分块，减少不足 16 行时的填充和组缩放开销，再单独测门控、路由和图节点耗时。评估目标是相对同引擎全量跨过 0.802 / 1.207 ms 的差距，不能单凭显存流量判定成功。
''')
(root/'报告.md').write_text('\n'.join(out))
