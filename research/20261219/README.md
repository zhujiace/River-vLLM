# 逐请求动态解码与同层合流

[实验报告](报告.md) · [交互看板](offline.html) · [速度对照](compare.png) · [流程图](pipeline.svg) · [复现方法](方法.md)

在 RTX 3090 上，0.60 逐请求 W4A4 相比全量 BF16 的 B64、B128 解码吞吐提高 18.75%、15.05%。相对同阈值旧版逐请求实现，TPOT 降低 4.04%、3.24%。0.80 仍慢于全量。0.60 在 GSM8K 64 题上观察到退化。该版本只在同一步内按层合流，跨步等待只做了仿真，尚未证明快于同阈值共同退出。

代码基于 2cc6ec6。此处保留当时的交接说明，源码和实验归档已随本次提交保存。浏览目录含主要结果与脚本，部分链接按仓库布局调整。完整压缩包保留原始实验目录、当时的实验索引和交接计划，包含重复文件的硬链接。恢复后如需改动请先复制到新的独立运行目录。压缩包不含模型、外部数据集和 CUDA 环境。

在本目录复核与恢复。

```bash
set -euo pipefail
sha256sum --check --quiet SHA256SUMS
dest=$(mktemp -d)
zstd -dc experiments.tar.zst | tar -xf - -C "$dest"
manifest="$PWD/files.sha256"
(cd "$dest" && sha256sum --quiet --check "$manifest")
echo "$dest"
```
