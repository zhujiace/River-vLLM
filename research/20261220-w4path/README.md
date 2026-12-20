# 逐请求动态退出的通用 W4A4 执行路径

2026-12-20 · RTX 3090 · River Llama 3.2 1B Instruct · vLLM 0.32 · 策略 28

[完整报告](view/w4path/报告.md) · [设计与计时边界](view/w4path/方法.md) · [输出核验](view/w4path/核验.txt) · [回归测试](view/w4path/regress02/tests.log) · [接口](../../docs/online.md) · [交接](view/w4path/HANDOFF.md)

所有合法退出深度使用统一的 CUDA Graph 分支规则。每枚 token 从 BF16 开始，每层逐行判定，切换后从下一层开始执行 W4A4 投影。按矩阵形状优化 INT4 GEMM，融合残差相加、RMSNorm 和 G32 打包。共享物理 KV 页时，四个请求可共用一组前缀读取，保留各自的注意力状态。

## 阈值 0.7 的 GPU 实测

每组 6,144 个在途请求，1,024 条不同提示各六份，前 736 个 token 共享完整 KV 页，可写后缀逐请求私有。每条请求定长解码 16 步。全量、共同退出和动态退出均使用各自适用的优化。下表按正反序两轮取均值，第三轮仅用于核验。

|物理批量|全量 BF16 TPOT|共同退出 TPOT|动态退出 TPOT|动态吞吐量|相对全量吞吐提升|相对共同吞吐提升|
|---|---:|---:|---:|---:|---:|---:|
|[B64](view/w4path/final64/summary.csv)|467.46 ms|399.95 ms|342.60 ms|18,016 token/s|37.07%|16.62%|
|[B128](view/w4path/final128/summary.csv)|350.65 ms|314.60 ms|268.61 ms|22,977 token/s|31.06%|16.98%|

与旧版动态退出相比，长共享前缀下 B64 和 B128 的 TPOT 分别降低 10.63% 和 16.34%。在[完全独立 KV 页对照](view/w4path/finalprivate/summary.csv)中，256 个在途请求下对应降幅为 2.49% 和 2.02%。两场的在途量不同。各项改动的独立贡献见[三阈值消融](view/w4path/fusion01/summary.csv)。

[早期离线回放](view/replay/报告.md)用于选择优化方向。回放中的假设情景与上表的实测结果分开记录。先前的调度基线见[上一轮存档](../20261219-online/README.md)。

## 恢复与核验

`view/` 供在线阅读，调整了相对链接和空白。原始报告、命令、脚本、各场冻结源码、日志、回放输入和逐请求数据保存在 [experiments.tar.zst](raw/experiments.tar.zst)。共 2,861 个文件，包含中间尝试及失败记录。原件中的本地路径与推送状态反映采集时的环境。归档不含模型、外部数据集和临时编译目标文件。

在本目录运行以下命令。解包至独立目录，在本次提交对应的检出版本上使用 Python 3 和 NumPy 复核。重跑 GPU 实验还需要原有 vLLM 环境和模型。

```bash
set -euo pipefail
sha256sum --quiet --check SHA256SUMS
dest=$(mktemp -d)
manifest="$PWD/files.sha256"
zstd -dc raw/experiments.tar.zst | tar -xf - -C "$dest"
(cd "$dest" && sha256sum --quiet --check "$manifest")
mkdir "$dest/River-vLLM"
git -C ../.. archive HEAD river_vllm | tar -xf - -C "$dest/River-vLLM"
(
    cd "$dest/bench/results/river-vllm-tau070-replay-20261220"
    sha256sum --quiet --check SHA256SUMS
    python3 -B replay.py | cmp - replay.csv
)
(
    cd "$dest/bench/results/river-vllm-w4path-20261220"
    sha256sum --quiet --check SHA256SUMS
    python3 -B audit.py finalprivate final64 final128 policies02 | cmp - 核验.txt
    python3 -B summary.py fusion01 final64 final128 finalprivate
    python3 -B report.py
    sha256sum --quiet --check SHA256SUMS
)
printf '%s\n' "$dest"
```
