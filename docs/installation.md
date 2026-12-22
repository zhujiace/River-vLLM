# 安装与权重准备

[项目首页](../README.md) · [批量生成示例](../README.md#批量生成) · [逐请求接口](online.md)

以下命令从仓库根目录运行。准备好环境与 River GPTQ 检查点后，即可运行[快速开始](../README.md#快速开始)的命令行示例。

## 1. 配置单卡环境

本项目的 vLLM worker 使用 V2 原生捕获与重放接口。已验证的组合为 Linux x86-64、Python 3.11、vLLM 0.32.0（[对应提交](https://github.com/vllm-project/vllm/commit/5df63a7203cdb9328d824a27b682e77c7b9928be)）、PyTorch 2.13.0 和 RTX 3090。运行方式为单进程、单卡、同步调度，最大上下文 2,048 枚 token。

安装 [uv](https://docs.astral.sh/uv/getting-started/installation/) 后，在新环境中安装 CUDA 12.9 对应的依赖。

```bash
uv venv --python 3.11
source .venv/bin/activate
vllm_wheel='https://github.com/vllm-project/vllm/releases/download/v0.32.0/vllm-0.32.0%2Bcu129-cp38-abi3-manylinux_2_28_x86_64.whl'
uv pip install "$vllm_wheel" --torch-backend=cu129
vllm download-kernels
uv pip install ninja -e .
```

首次启动时，PyTorch 会编译条件图扩展。请安装含 NVCC 的 CUDA Toolkit 和支持 C++20 的编译器。以下示例使用 CUDA Toolkit 12.9 与 GCC 14，请按本机路径调整。

```bash
export CUDA_HOME=/usr/local/cuda-12.9
export CXX=g++-14
"$CUDA_HOME/bin/nvcc" --version
"$CXX" --version
```

使用 PyTorch 原生 CUDA 分配器，保持 `graph_capture_record_stream_reuse` 关闭。若有多张 GPU，可通过 `CUDA_VISIBLE_DEVICES` 选择一张。每个引擎在独立 Python 进程中运行。

## 2. 导出模型

已有带分词器的 River GPTQ 检查点可以跳过本节。首次导出需要 [BF16 权重](https://huggingface.co/unsloth/Llama-3.2-1B-Instruct/tree/5a8abab4a5d6f164389b1079fb721cfab8d7126c)和 [GPTQ 权重](https://huggingface.co/shuyuej/Llama-3.2-1B-Instruct-GPTQ/tree/4024c85b42b0a970040e96fb9f97987ab4adbd1c)。以下命令固定到验证过的版本。

```bash
hf download unsloth/Llama-3.2-1B-Instruct \
  --revision 5a8abab4a5d6f164389b1079fb721cfab8d7126c --local-dir models/bf16
hf download shuyuej/Llama-3.2-1B-Instruct-GPTQ \
  --revision 4024c85b42b0a970040e96fb9f97987ab4adbd1c --local-dir models/gptq
python tools/export_checkpoint.py \
  --base models/bf16 --gptq models/gptq --output models/river
```

[导出工具](../tools/export_checkpoint.py)会创建输出目录，并拒绝覆盖已有目录。用以上版本导出得到 611 个张量。可用以下命令核对模型文件。

```bash
echo 'eefd7a950ece88ac3f729fcd73c5a1d3c2181e16541a279adf2348037c8566f6  models/river/model.safetensors' | sha256sum -c -
```

## 3. 运行与检查

[首页示例](../README.md#快速开始)使用一条请求。若要对同一个提示做批量测试，可通过 `--capture-sizes` 指定要捕获的图容量。`--batch-size` 不能大于最大容量。不同提示请使用 [Python 批量接口](../README.md#批量生成)。

```bash
python -m river_vllm --model models/river --threshold 0.70 \
  --capture-sizes 1 2 4 8 --batch-size 7 --max-tokens 32
```

命令行默认使用 `latched`，阈值默认为 0.50。每个解码步重新记录各行首次过线状态，全部有效行均过线后整批切换。提高阈值通常会延后切换。图容量越大，占用的显存通常越多，可先从单请求开始。

```bash
python -m river_vllm --help
python tools/check_runtime.py --model models/river --threshold 0.70
python -m unittest discover -s tests -v
```

[运行检查](../tools/check_runtime.py)覆盖单请求、填充批次和混合步骤。若要使用 W4A4 和跨批调度，请先阅读 [worker 前置条件](online.md#前置条件)，再按[示例](online.md#使用方式)构造解码池。
