"""Indexed BF16/GPTQ projections for River on Ampere."""
from functools import cache
from pathlib import Path

import torch


@cache
def extension():
    from torch.utils.cpp_extension import load

    sources = [str(Path(__file__).with_name(f)) for f in ("hetero_bind.cpp", "hetero.cu")]
    return load("river_hetero", sources=sources, extra_cuda_cflags=["-O3", "-std=c++17"])


def pack_weights(weight, qweight):
    n, k = weight.shape
    high = weight.view(n//16, 2, 8, k//16, 2, 4, 2).permute(0,3,2,5,1,4,6).contiguous()
    low = qweight.view(k//64, 4, n//64, 32, 4).permute(2,4,0,3,1).contiguous()
    return high, low


def pack_compact_bf16(high):
    """Lossless storage for 64x16 BF16 tiles, in the warp's fragment order."""
    if (high.dtype != torch.bfloat16 or high.shape[2:] != (8, 4, 2, 2, 2)
            or high.shape[0] % 4 or not high.is_contiguous()):
        raise ValueError("Expected four aligned column tiles from pack_weights")
    # Every lane owns four pairs of BF16 per column tile. Packet order is
    # [column group, K tile, lane, column tile, pair, half].
    data = high.view(torch.int16).view(-1, 4, high.shape[1], 32, 4, 2)
    data = data.permute(0, 2, 3, 1, 4, 5).reshape(-1, 32, 4, 4, 2)
    bits = data.int()
    magnitude = (bits & 0x7fff) - (109 << 7)
    # Exponents 109..124 fit in four bits. Keep the sign and all seven
    # fraction bits. A single exception makes the entire packet verbatim.
    wide = ((magnitude < 0) | (magnitude >= 2048)).flatten(1).any(dim=1)
    code = (bits & 0x8000) | (magnitude & 0x7ff)
    last = code[:, :, :, 3]
    code[:, :, :, 0] |= (last & 15) << 11
    code[:, :, :, 1] |= (last & 240) << 7
    code[:, :, :, 2] |= ((last & 1792) << 3) | ((last & 32768) >> 1)
    planes = torch.where(wide[:, None, None, None, None], data, code.to(torch.int16))
    planes = planes.permute(0, 3, 1, 2, 4).contiguous().view(torch.int32).view(-1, 4, 128)
    # Zero means no fourth plane. Other entries are one-based indices.
    header = wide.cumsum(0, dtype=torch.int32) * wide
    return torch.cat((header, planes[:, :3].flatten(), planes[wide, 3].flatten()))


def configuration(batch, k, n):
    # (16-row W4 panels per warp, warps along K, 16-column W4 tiles)
    if batch > 64:
        if n == 16384:
            return (2, 4, 4)
        # Keep K stripes unchanged so the floating-point reduction stays identical.
        return (1, 2, 4) if n == 3072 else (1, 4, 4)
    if batch == 64:
        if k == 8192:
            return (2, 4, 4)
        if n == 16384:
            return (1, 2, 4)
        return (1, 4, 4) if n == 3072 else (1, 4, 2)
    if batch > 32:
        if n == 3072:
            return (2, 4, 1)
        return (1, 2, 2) if n == 16384 else (1, 4, 2)
    if k == 8192:
        return (2, 8, 1)
    return (1, 2 if n == 16384 else 8 if n == 2048 else 4, 1)


class IndexedProjection:
    def __init__(self, full, quant, *, compact_bf16=False):
        weight = full.weight.detach()
        self.n, self.k = weight.shape
        q = quant.qweight.detach()
        self.scales = quant.scales.detach()
        if (self.k, self.n) not in {(2048, 3072), (2048, 2048), (2048, 16384), (8192, 2048)}:
            raise ValueError("Expected a TP1 Llama-3.2-1B projection")
        if (q.shape != (self.k//16, self.n*2) or self.scales.shape != (self.k//128, self.n)
                or type(quant.quant_method.kernel).__name__ != 'MarlinLinearKernel'):
            raise ValueError("Expected Marlin W4/G128 with packed BF16 scales")
        self.high, self.low = pack_weights(weight, q)
        if compact_bf16:
            if self.n != 16384:
                raise ValueError("Compact BF16 is only available for Gate/Up")
            packed = pack_compact_bf16(self.high)
            if packed.nbytes < self.high.nbytes:
                self.high = packed

    def __call__(self, x, plan, *, tail=False, gated=False, out=None):
        if tail:
            # Once every active row has exited the ordering is the identity.
            config = (1, 4, 1) if self.n == 3072 else (1, 8, 2)
        else:
            config = configuration(x.shape[0], self.k, self.n)
        return extension().project(x, self.high, self.low, self.scales, plan.rows, plan.counts,
                                   *config, tail, gated, out)
