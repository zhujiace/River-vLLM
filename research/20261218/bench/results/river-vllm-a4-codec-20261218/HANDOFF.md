# River-vLLM 无损联合编码与混合层解码速度　2026-12-18

**本轮完成。无待恢复作业。** [看板](index.html) · [报告](报告.md) · [复现](方法.md) · [逐项数据](summary.json)

保持 0.80 逐请求即时退出。按真实轨迹重放 Gate/Up，B64、B128 的联合解码耗时分别变化 +2.21%、+5.18%，独立压缩 BF16 变化 -2.35%、+3.18%。接入 vLLM 的独立压缩对照 TPOT 为 7.070、11.725 ms，仍高于同引擎全量 BF16 的 6.602、10.762 ms。两档的生成 ID 和逐步退出深度均与原动态一致。路线 B 的嵌套权重与残差计划已记录，尚未启动。

1. 实验代码留在本目录，未改 River-vLLM 或 vllm-0320 默认路径。直接联合编码看 kernel/codec.cuh，稀少 W4A4 行的专用核看 kernel/light.cu，其他投影看 kernel/extend.cu，vLLM 对照从 bound.py 启动。policy.json 只选择独立压缩 Gate/Up。B128 为负对照。
2. 成功案例为 pilot02, pilot04, fixed01, dedicated01, counters01, replay01, other02, codec-64, codec-128, full-64, full-128。排除 pilot01、pilot03、other01、bf-128，原因见方法。已核验 826 个去重清单文件路径。监控未见其他已识别的活跃计算进程，采样间隔为一秒。
3. 不要把压缩比当作加速比。若继续路线 A，先证明可减少高精度行块的重复解码及 L2 流量，再测完整解码。下一备选为[路线 B](index.html#route-b)。需先验证 B1 质量，避免把拟合误差混入动态退出效应。
4. 仅在新目录复现。上轮性能对照来自 [small](../river-vllm-a4-small-20261218/报告.md)，原始编码统计来自 [joint](../river-vllm-a4-joint-20261218/报告.md)。正式结果使用每次启动冻结的源码，主目录的生成辅助脚本不需要重复执行。
