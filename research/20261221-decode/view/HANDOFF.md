# 交接 · 2026-12-21

本次在 `River-vLLM` 已推送的 `ae57969` 上继续工作。原始数据在 `bench/results/river-vllm-decode-opt-20261220`，前一轮冻结数据在同级 `river-vllm-w4path-20261220`。没有改动前一轮快照。推理路径仍为 TP1、BF16 + GPTQ W4A4、动态策略 28。新代码只改变同形状投影和贪心采样，对所有模式提供相同内核。

- 核心文件为 `river_vllm/queue_ops.cu`、`river_vllm/greedy.py` 和 `river_vllm/online_pool.py`。受支持的模型与形状见 `docs/online.md`。
- 重跑前检查 GPU 1 和已有进程，禁止并发性能测试。主脚本使用 `/newdata/zjc/vllm032/river-intrabatch-gpu1.lock`。不要停止既有常驻服务。各任务的 `status` 第二行以 0 开头代表正常结束。尚未拿到文件锁的任务在启动后才创建目录。
- `station_launch.sh` 自动复制脚本和运行时源，保存 `command.sh`、`commits`、`source.sha256`、`gpu.csv`、`pmon.log`、`worker.log` 和 `status`。重跑时选择新目录名，保留原始文件。复现各场应以该场 `source/` 为准。用 `git show ae57969:river_vllm/queue_ops.cu` 核对 `before.cu`。
- `combine01` 为 1,024 请求双批量配对，`paired64` 与 `paired128` 为 6,144 请求主实验，`quality` 为 256 请求的 120 步答案核验，`private` 为 256 请求的 24 步无物理共享对照。`scales01` 为独立的 G32 尺度复用微基准。`regress01` 为完整测试。大池配对时需同时驻留六张图，B128 等后续场在捕获前先释放临时预填充留下的空闲 PyTorch 缓存。B64 未执行该释放，版本间的内存条件始终相同。
- 主解码实验每个模式都有原版和新版。报告只引用成对时间，检查额外一轮时不纳入均值。答案以预填充首个 token 和后续输出拼接，遇到 EOS 截断，再用项目的 GSM8K 数值提取器核对。16 步冒烟的中断答案不作质量判断。

上面是第一阶段记录。第二阶段保留 G32，额外在 Gate/Up 中复用权重尺度。主测运行名为 round128、round64，包含 base、stage、new 三套图。round1024、roundprivate 和 roundquality 分别复测不同提示、独立页与答案，regress02 为最终回归。gscale02 是非默认的激活分组试验。任务由同一把 GPU 锁串行执行。只引用 status 第二行返回 0 且通过 audit.py 的配对数据。

从工作区根目录复核第二阶段使用以下命令。

```bash
source bench/results/river-v2-native-ifelse-20261126/env.sh
cd bench/results/river-vllm-decode-opt-20261220
"$VLLM032_PYTHON" -B audit.py round1024 round64 round128 roundquality roundprivate
"$VLLM032_PYTHON" -B answers.py roundquality
"$VLLM032_PYTHON" -B metrics.py round64 round128 round1024 roundprivate
"$VLLM032_PYTHON" -B group_score.py gscale02
"$VLLM032_PYTHON" -B findings.py
"$VLLM032_PYTHON" -B board.py
```


[原始归档](../raw/experiments.tar.zst)中的 `改动.patch`包括推理代码、回归和接口文档，已在 `ae57969` 的干净副本上验证重放。可在该提交的干净工作树中使用 `git apply --check` 检查补丁。本次提交已包含这些改动。

本机可执行 `python -B check_board.py` 复核交互选择，需要已安装的 Chromium headless shell。审计脚本还会对照前一轮归档和第一阶段的原始事件，复核时保留原先的工作区目录结构。
