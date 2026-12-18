"""Quality-only B1 variants. Keep all BF16 prefix modules untouched."""
import json
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _a4(x, out, G: tl.constexpr):
    idx = tl.program_id(0) * G + tl.arange(0, G)
    v = tl.load(x + idx).to(tl.float32)
    lo = tl.minimum(tl.min(v, axis=0), 0.)
    hi = tl.maximum(tl.max(v, axis=0), 0.)
    scale = tl.maximum(tl.div_rn(hi - lo, 15.), 1.e-12)
    zero = tl.floor(tl.div_rn(-lo, scale) + 0.5)
    code = tl.clamp(tl.floor(tl.div_rn(v, scale) + 0.5) + zero, 0., 15.)
    tl.store(out + idx, (code - zero) * scale)


def fake_a4(x, group):
    assert x.is_contiguous() and x.shape[-1] % group == 0
    out = torch.empty_like(x)
    _a4[(x.numel() // group,)](x, out, group, num_warps=1, enable_fp_fusion=False)
    return out


def select(scores, width):
    if not 0 < width <= scores.numel():
        raise ValueError('Invalid FFN width')
    return torch.argsort(scores, descending=True, stable=True)[:width].sort().values


def narrow(mlp, index):
    w = mlp.down_proj.weight.shape[1]
    gu = mlp.gate_up_proj.weight.index_select(0, torch.cat([index, index + w]))
    down = mlp.down_proj.weight.index_select(1, index)

    def forward(x):
        return F.linear(mlp.act_fn(F.linear(x, gu)), down)
    return forward


def configure(body, name, ranking):
    if name in ('bf16', 'river'):
        return
    if name in ('a128', 'a32'):
        group = int(name[1:])
        def before(module, args):
            return (fake_a4(args[0], group),)
        for layer in body.layers[1:]:
            for mod in (layer.quant_attn.qkv_proj, layer.quant_attn.o_proj,
                        layer.quant_mlp.gate_up_proj, layer.quant_mlp.down_proj):
                mod.register_forward_pre_hook(before)
    elif name in ('b4096', 'b6144', 'b7168', 'b8192'):
        width = int(name[1:])
        scores = torch.tensor(json.loads(ranking.read_text())['scores'], device='cpu', dtype=torch.float32)
        assert scores.shape == (15, 8192)
        for layer, score in zip(body.layers[1:], scores, strict=True):
            idx = select(score, width).to(layer.mlp.down_proj.weight.device)
            ffn = narrow(layer.mlp, idx)
            def tail(positions, hidden, residual, layer=layer, ffn=ffn):
                hidden, residual = layer.input_layernorm(hidden, residual)
                hidden = layer.self_attn(positions=positions, hidden_states=hidden)
                hidden, residual = layer.post_attention_layernorm(hidden, residual)
                return ffn(hidden), residual
            layer._forward_quant = tail
    else:
        raise ValueError(name)


def build(name, threshold, ranking):
    import benchmark
    from river_vllm.native import NativeGraphRiverRunner
    from river_vllm.runtime import build_llm

    capture = NativeGraphRiverRunner.capture_model
    @torch.inference_mode()
    def prepare(runner, **kwargs):
        body = runner.get_model().model
        if not hasattr(body, 'tail_case'):
            configure(body, name, ranking)
            body.tail_case = name
        return capture(runner, **kwargs)

    with patch.object(NativeGraphRiverRunner, 'capture_model', prepare):
        return build_llm(benchmark.MODEL, tokenizer=benchmark.TOKENIZER, threshold=threshold,
                         capture_sizes=(1,), decode_graph='latched')
