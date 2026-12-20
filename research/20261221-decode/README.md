# 全词表贪心采样与 W4A4 尺度复用

[完整报告](view/报告.md) · [交互看板](view/index.html) · [方法](view/方法.md) · [生成质量](view/roundquality/answers.csv) · [回归测试](view/regress02/tests.log) · [数值核验](view/核验.txt) · [运行交接](view/HANDOFF.md)

2026-12-21，RTX 3090，River Llama 3.2 1B Instruct，vLLM V2，策略 28。保留 0.7 逐请求门控、G128 权重和 G32 激活。按物理批量选择 Gate/Up 分块，复用权重尺度，并行归约 O 与 Down。三种模式均使用相同的全词表 BF16 贪心采样实现。

|物理批量|全量 BF16 TPOT|共同退出 TPOT|动态退出 TPOT|动态吞吐量|动态相对全量吞吐增幅|动态相对共同退出吞吐增幅|
|---|---:|---:|---:|---:|---:|---:|
|[B64](view/round64/summary.csv)|461.42 ms|395.57 ms|336.40 ms|18,355 token/s|37.82%|17.49%|
|[B128](view/round128/summary.csv)|351.01 ms|310.64 ms|261.73 ms|23,604 token/s|34.75%|18.58%|

同一 worker 内对照 [ae57969](../20261220-w4path/README.md)、第一阶段和最终版。1,024 条不同提示各六份，共 6,144 个在途请求。共享 736 个 token 的只读 KV 前缀，每条请求独立写入后缀。预填充后固定解码 16 步，正反序各两轮，额外一轮仅核验。动态 TPOT 相对同场旧版分别降低 2.53% 和 3.29%。在独立 KV 页及较小请求池下，平均 TPOT 收益和 P99 表现有所不同。

42 项回归测试通过。正式版与原版同模式的 3,969,024 个配对位置生成 ID、BF16 层数与调度记录一致。动态退出与全量 BF16 的任务质量仍有差距。[其他激活分组](view/分组对照.md)仅用于实验。

## 解包与复核

仓库中的 `view/` 便于阅读，修正了链接和空白。看板可在本地浏览器打开。原始文件共 3,463 个，包含实验代码、命令、日志、冻结源码、逐请求结果和中间试验。原始交接文件记录了归档时的本地状态。未包含模型权重和外部数据集。

在本目录使用 Bash、zstd、Python 3 和 NumPy 可独立重算各组结果。以下命令在临时目录中执行，最后复核生成的表格、报告和看板是否与存档一致。

```bash
set -euo pipefail
sha256sum --quiet --check SHA256SUMS
dest=$(mktemp -d)
manifest="$PWD/files.sha256"
zstd -dc raw/experiments.tar.zst | tar -xf - -C "$dest"
(cd "$dest" && sha256sum --quiet --check "$manifest")
(
    cd "$dest/bench/results/river-vllm-decode-opt-20261220"
    sha256sum --quiet --check SHA256SUMS
    python3 -B summary.py round1024 round64 round128 roundquality roundprivate
    python3 -B findings.py
    python3 -B board.py
    sha256sum --quiet --check SHA256SUMS
)
printf '%s\n' "$dest"
```

完整 GPU 复跑、答案评分和跨轮源码核查另需原工作区、相应的 vLLM 环境、模型和数据。具体步骤见[交接记录](view/HANDOFF.md)。
