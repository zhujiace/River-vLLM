# River-vLLM 逐请求动态精度实验存档

实验日期为 2026-12-17 至 18 日，归档日期为 2026-12-19。基于 [River-vLLM 5be3116](https://github.com/zhujiace/River-vLLM/commit/5be3116d0787091646fc91ba26f5c70dae24cfea) 和 vLLM 0.32.0（5df63a7），GPU 为 RTX 3090。源码、看板和结果仅供复查，安装包和默认解码路径保持不变。

## 研究记录

| 实验 | 主要发现 | 入口 |
|---|---|---|
| B1 生成质量 | W4A4 G32 在 0.80 进入后续测试。另测 FFN 剪枝 | [报告](bench/results/river-vllm-b1-tails-20261217/报告.md) · [看板](bench/results/river-vllm-b1-tails-20261217/index.html) |
| 原生 W4A4 | B1 有收益，B64 和 B128 的混合层开销明显 | [报告](bench/results/river-vllm-a4-speed-20261218/报告.md) · [看板](bench/results/river-vllm-a4-speed-20261218/index.html) |
| 混合投影 | BF16 权重分块复用降低 TPOT | [报告](bench/results/river-vllm-a4-mix-20261218/报告.md) · [看板](bench/results/river-vllm-a4-mix-20261218/index.html) |
| 少量 W4A4 请求 | 按行数选择投影核，保留动态退出轨迹 | [报告](bench/results/river-vllm-a4-small-20261218/报告.md) · [看板](bench/results/river-vllm-a4-small-20261218/index.html) |
| 联合编码估算 | 105 个矩阵的 BF16 无损恢复通过逐位检查 | [报告](bench/results/river-vllm-a4-joint-20261218/报告.md) · [方法](bench/results/river-vllm-a4-joint-20261218/方法.md) |
| 路线 A 无损编码 | 联合解码的 Gate/Up 轨迹重放耗时增加 | [报告](bench/results/river-vllm-a4-codec-20261218/报告.md) · [看板](bench/results/river-vllm-a4-codec-20261218/index.html) |
| 路线 B 嵌套残差 | 减少 DRAM 读量，恢复指令增加，部分门控决策改变 | [报告](bench/results/river-vllm-a4-nested-20261218/报告.md) · [看板](bench/results/river-vllm-a4-nested-20261218/index.html) · [交接](bench/results/river-vllm-a4-nested-20261218/HANDOFF.md) |

在 0.80 逐请求即时退出、相同引擎和相同负载下，B64 / B128 的全量 BF16 TPOT 为 6.602 / 10.762 ms，原始权重动态五路为 7.092 / 11.658 ms，R4 在线恢复为 7.112 / 11.825 ms。基线取自同日独立运行。详见[计时表](bench/results/river-vllm-a4-nested-20261218/speed.csv)。下载仓库后可直接用浏览器打开各看板。

## 恢复与校验

可浏览目录保留源码、结果表、报告及其直接引用。完整压缩包保留七个实验目录的全部 10,020 个文件，包括每次运行的源码、编译产物、输出、原始日志和失败记录，另含 527 个辅助文件，包括当时的工作区索引、交接文档、历史对照和运行脚本。清单记录每个文件的原工作区相对路径和 SHA-256。

在本目录使用 GNU tar、zstd 和 sha256sum 恢复至新目录。

```bash
set -euo pipefail
sha256sum -c SHA256SUMS
dest=$(mktemp -d)
zstd -dc experiments.tar.zst | tar -xf - -C "$dest"
manifest="$PWD/files.sha256"
(cd "$dest" && sha256sum --quiet -c "$manifest")
echo "$dest"
```

压缩包用于恢复实验现场。重新运行需要原实验工作区的外部依赖，包括模型、数据集、历史输入、评分环境和 CUDA 工具链。原脚本包含绝对路径、GPU 编号以及对基线提交的校验。请在独立目录按各实验的「方法」和「交接」配置对应版本并另建输出目录。重建 CUDA 扩展时请使用相应源码和兼容的本机工具链。
