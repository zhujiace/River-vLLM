"""GPU-resident global threshold for the same latched gate as river_vllm.latched."""

import triton
import triton.language as tl


@triton.jit(do_not_specialize=["depth"])
def _update_latched(
    scores,
    slots,
    seen,
    selected,
    exits,
    threshold,
    depth,
    ROWS: tl.constexpr,
    BLOCK: tl.constexpr,
    RESET: tl.constexpr,
):
    row = tl.arange(0, BLOCK)
    valid = tl.load(slots + row, row < ROWS, other=-1) >= 0
    scores = tl.load(scores + row, row < ROWS, other=0).to(tl.float32)
    passed = scores > tl.load(threshold)
    if not RESET:
        passed |= tl.load(seen + row, row < ROWS, other=False)
    tl.store(seen + row, valid & passed, row < ROWS)
    all_passed = tl.sum((valid & ~passed).to(tl.int32), axis=0) == 0
    tl.store(selected, tl.where(all_passed, depth, 0).to(tl.int64))
    tl.store(exits, all_passed)


def update_latched(scores, slots, seen, threshold, depth, selected, exits, *, reset):
    rows = slots.numel()
    _update_latched[(1,)](
        scores,
        slots,
        seen,
        selected,
        exits,
        threshold,
        depth,
        ROWS=rows,
        BLOCK=triton.next_power_of_2(rows),
        RESET=reset,
        num_warps=1,
    )


@triton.jit
def _gate_and_store(
    hidden,
    residual,
    chosen,
    prior,
    next_prior,
    save_h,
    save_r,
    scores,
    bridge_h,
    bridge_r,
    PASS_H: tl.constexpr,
    PASS_R: tl.constexpr,
    FIRST: tl.constexpr,
    WIDTH: tl.constexpr,
):
    row = tl.program_id(0)
    request = tl.load(chosen + row)
    if request < 0:
        return
    col = tl.arange(0, WIDTH)
    src = row * WIDTH + col
    dst = request * WIDTH + col
    h = tl.load(hidden + src)
    r = tl.load(residual + src)
    if FIRST:
        old = tl.load(prior + src)
    else:
        old = tl.load(next_prior + dst)
    tl.store(save_h + dst, h)
    tl.store(save_r + dst, r)
    # An unchanged full group can begin the following BF16 layer in
    # the current scratch rows. The queues remain valid for any split.
    if PASS_H:
        tl.store(bridge_h + src, h)
    if PASS_R:
        tl.store(bridge_r + src, r)
    x = (h.to(tl.float32) + r.to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    norm = tl.sqrt_rn(tl.sum(x * x, axis=0)).to(tl.bfloat16).to(tl.float32)
    norm = tl.maximum(norm, 1.0011717677116394e-08, propagate_nan=tl.PropagateNan.ALL)
    unit = tl.div_rn(x, norm).to(tl.bfloat16)
    product = (unit.to(tl.float32) * old.to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    tl.store(next_prior + dst, unit)
    tl.store(scores + row, tl.sum(product, axis=0))


def gate_store(s, h, r, before, *, forward=False):
    n, width = h.shape
    assert h.is_contiguous() and r.is_contiguous() and width == 2048
    scores = s.scores[:n]
    _gate_and_store[(n,)](
        h,
        r,
        s.chosen,
        before if before is not None else s.before,
        s.before,
        s.hidden,
        s.res,
        scores,
        s.x,
        s.r,
        forward and h.data_ptr() != s.x.data_ptr(),
        forward and r.data_ptr() != s.r.data_ptr(),
        before is not None,
        width,
        enable_fp_fusion=False,
    )
    return scores
