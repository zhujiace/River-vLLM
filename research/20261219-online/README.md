# River-vLLM 逐请求动态精度与在线调度实验

2026-12-19 · RTX 3090 · Llama 3.2 1B Instruct · BF16 → W4A4

[最终报告](view/tight/报告.md) · [交互看板](view/tight/index.html) · [逐轮数据](view/tight/matrix.csv) · [接口与约束](../../docs/online.md) · [此前的同一步队列](../20261219/README.md)

本快照保存自 6b3b031 之后的六轮研究、代码、回归测试和原始结果。单次执行 B32、B64、B128、B256，阈值 0.5 至 0.8，在途 4,096 或 6,144 个已预填充槽时，16 组定长测试在两个计时顺序下的平均 TPOT 与吞吐都优于同引擎两种对照。P99 仅 8 组也满足此条件。各组使用 1,024 个提示，每个复制四份或六份。在线补位的低阈值结果接近持平。默认 CLI 不变。

|阶段|报告|看板|
|---|---|---|
|跨轮请求池|[报告](view/pool/报告.md)|[实验数据](view/pool/index.html)|
|请求充足时的上限|[报告](view/saturation/报告.md)|[实验数据](view/saturation/index.html)|
|在线提交与调度|[报告](view/online/报告.md)|[实验数据](view/online/index.html)|
|流式交付和尾延迟|[报告](view/dispatch/报告.md)|[实验数据](view/dispatch/index.html)|
|在线补位与扩池|[报告](view/frontier/报告.md)|[实验数据](view/frontier/index.html)|
|图内循环与末批策略|[报告](view/tight/报告.md)|[实验数据](view/tight/index.html)|

在本地浏览器打开各阶段的 index.html。view 中的文件用于查阅，已调整路径和部分空白。交接文档中“本地修改”等字样对应实验当时的状态。完整原件和失败场次保留在下方的分卷归档中。

<a id="restore"></a>
## 恢复与核验

在本目录运行以下命令。归档包含六个实验目录、当时的实验索引、交接文档和计划，共 14,076 个文件。外部模型、数据集和 vLLM 环境需要另行准备。重跑实验时另选目录名，保留原始输出。

```bash
set -euo pipefail
sha256sum --quiet --check SHA256SUMS
dest=$(mktemp -d)
manifest="$PWD/files.sha256"
cat raw/experiments.tar.zst.* | zstd -dc | tar -xf - -C "$dest"
(cd "$dest" && sha256sum --quiet --check "$manifest")
echo "$dest"
```
