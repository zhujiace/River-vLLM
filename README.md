![River-vLLM](docs/assets/river-vllm.webp)

<p align="center">
  <strong>逐 token 切换精度，跨批次合并计算</strong>
</p>

<p align="center">
  <a href="#快速开始">快速开始</a> ·
  <a href="#批量生成">批量生成</a> ·
  <a href="#三路动态退出">三路退出</a> ·
  <a href="research/20261222-three-depths/README.md">基准测试</a>
</p>

**River-vLLM** 是基于 vLLM 的单卡大语言模型推理引擎。它将 River-LLM 的动态精度切换放进 CUDA Graph，允许同一批请求在不同层从 BF16 切换到 4 位投影。GPU 再把来自不同批次、需要执行相同计算的请求合并起来。

## 快速开始

已在单张 RTX 3090 上验证 **Llama-3.2-1B-Instruct**。使用 Linux、Python 3.11、vLLM 0.32.0 和 CUDA 12.9。首次运行需要编译 CUDA 扩展。

```bash
git clone https://github.com/zhujiace/River-vLLM.git
cd River-vLLM
```

按[安装与权重准备](docs/installation.md)配置环境，将 BF16 和 GPTQ 权重导出到 `models/river`。已有 River GPTQ 检查点时，直接将 `--model` 指向对应目录。

```bash
python -m river_vllm --model models/river --threshold 0.70 \
  --prompt "The first five prime numbers are" --max-tokens 16
```

命令行为每条请求输出一行 JSON。本次运行的 `text` 字段为 `" 2, 3, 5, 7, and 11."`，同一行还包含 `request_id` 和 `token_ids`。

## 批量生成

在独立的 Python 进程中一次提交两个提示。下面的示例让每条请求在第一个句号处停止。

```python
from river_vllm.runtime import build_llm
from vllm import SamplingParams

llm = build_llm("models/river", threshold=0.70, capture_sizes=(1, 2))
prompts = ["The first five prime numbers are", "The capital of Japan is"]
params = SamplingParams(
    temperature=0, max_tokens=32, stop=["."], include_stop_str_in_output=True
)

for result in llm.generate(prompts, params, use_tqdm=False):
    print(result.prompt + result.outputs[0].text)
```

```text
The first five prime numbers are 2, 3, 5, 7, and 11.
The capital of Japan is Tokyo.
```

## 三路动态退出

上面的示例默认使用**共同退出**，整批请求在同一层切换精度。**三路动态退出**允许每个 token 在第 4、8 或 12 层切换。例如，Llama-3.2-1B-Instruct 的一个 token 在第 4 层退出时，前 4 层使用 BF16，后 12 层使用 W4A4 投影。全部 16 层都会更新 KV 缓存，下一枚 token 会重新选择深度。

下面的代码在 vLLM worker 内运行。先按[逐请求接口说明](docs/online.md#使用方式)构造 `DecodePool`，准备 256 个已完成预填充的槽位，每个槽位至少可续写 32 枚 token。

```python
# 每项依次为请求 ID、槽位编号和最大续写长度
requests = [(f"req-{i}", i, 32) for i in range(256)]
with pool.session(mode="three", batch=64, capacity=256,
                  exits=(4, 8, 12), threshold=(0.78, 0.75)) as session:
    session.submit(requests)
    while session.pending:
        for event in session.step():
            print(event.request_id, event.token, event.depth)
```

当就绪请求至少有两个整批时，GPU 在第 4 层计算一次相似度，将请求分到第 4、8、12 层队列。浅层队列凑不满一批的请求会进入下一深度，`event.depth` 返回实际切换层。请求较少时走直接路径。也可以选择 `mode="pool"`，逐层判断每个 token 的退出位置。

[逐请求接口与限制](docs/online.md#三路动态退出) · [分流与合批图解](docs/figures/river-queue/README.md) · [实验与实现记录](research/README.md) · [vLLM 许可](LICENSES/Apache-2.0.txt)
