"""Measure one full batch, then audit the exact same generation outside the timer."""
import argparse
import json
from collections import Counter
from math import isfinite
from pathlib import Path
from statistics import mean
from time import perf_counter

from river_vllm.runtime import build_llm


def install(worker):
    runner = worker.model_runner
    manager = runner.cudagraph_manager
    decoder = runner.river_decoder
    original = manager.run_fullgraph
    steps = []

    def replay(descriptor):
        hidden = original(descriptor)
        cap = descriptor.num_tokens
        if hasattr(decoder, 'row_depths'):
            depths = decoder.row_depths[cap]
        else:
            depths = runner.river_graph_depths[cap].expand(cap)
        steps.append(depths.clone())
        return hidden

    worker.river_audit = original, steps
    manager.run_fullgraph = replay


def finish(worker):
    original, steps = worker.river_audit
    worker.model_runner.cudagraph_manager.run_fullgraph = original
    del worker.river_audit
    return [step.tolist() for step in steps]


def summarize(steps, batch, tokens):
    if len(steps) != tokens - 1 or any(len(step) != batch or min(step) < 1 or max(step) > 16
                                       for step in steps):
        raise ValueError("Expected one full decode graph per step. Check prefill and KV budgets.")
    rows = [depth for step in steps for depth in step]
    return dict(decode_rows=len(rows), mean_exit=mean(rows), mean_w4_layers=16-mean(rows),
                mean_last_exit=mean(map(max, steps)),
                mean_mixed_layers=mean(max(step)-min(step) for step in steps),
                histogram=dict(sorted(Counter(rows).items())))


def timings(requests, tokens):
    """Average per-request decode intervals, excluding the first token."""
    tpot, ttft = [], []
    for request in requests:
        stats = request.metrics
        if stats is None or stats.is_corrupted:
            raise ValueError("Missing or corrupt request timestamps")
        decode = stats.last_token_ts - stats.first_token_ts
        first = stats.first_token_latency
        if not (isfinite(decode) and decode > 0 and isfinite(first) and first >= 0):
            raise ValueError("Invalid request timestamps")
        tpot.append(1000 * decode / (tokens - 1))
        ttft.append(1000 * first)
    return mean(tpot), mean(ttft)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--tokenizer', type=Path)
    parser.add_argument('--prompts', type=Path, required=True,
                        help='JSON array of texts or token ID arrays, one per request')
    parser.add_argument('--threshold', type=float, default=.5)
    parser.add_argument('--decode-graph', choices=('hetero', 'latched'), default='hetero')
    parser.add_argument('--async-scheduling', action='store_true')
    parser.add_argument('--stream-policy', choices=('off', 'sparse', 'adaptive'), default='off',
                        help='Use stream-local precision queues on hetero B64 or B128')
    parser.add_argument('--queue-policy', choices=('off', 'tiles', 'streams'), default='off',
                        help='Use W4A4 ready queues on a single 64- or 128-row hetero graph')
    parser.add_argument('--compact-bf16', action='store_true',
                        help='Use lossless Gate/Up packets for hetero B64 or B128')
    parser.add_argument('--tokens', type=int, default=128)
    parser.add_argument('--repeats', type=int, default=2)
    args = parser.parse_args()
    prompts = json.loads(args.prompts.read_text())
    if not isinstance(prompts, list) or not 1 <= len(prompts) <= 128:
        parser.error('Provide 1 to 128 prompts')
    if all(isinstance(p, list) and p and all(isinstance(t, int) and t >= 0 for t in p) for p in prompts):
        prompts = [{'prompt_token_ids': p} for p in prompts]
    elif not all(isinstance(p, str) and p for p in prompts):
        parser.error('Use either nonempty texts or nonempty token ID arrays')
    if args.tokens < 2 or args.repeats < 1:
        parser.error('At least two generated tokens and one timed repeat are required')

    from vllm import SamplingParams
    batch = len(prompts)
    llm = build_llm(args.model, tokenizer=args.tokenizer, threshold=args.threshold,
                    capture_sizes=(batch,), decode_graph=args.decode_graph,
                    async_scheduling=args.async_scheduling, compact_bf16=args.compact_bf16,
                    stream_policy=args.stream_policy, queue_policy=args.queue_policy)

    def generate(count):
        params = SamplingParams(temperature=0, seed=42, max_tokens=count, ignore_eos=True,
                                detokenize=False)
        start = perf_counter()
        result = llm.generate(prompts, params, use_tqdm=False)
        elapsed = perf_counter() - start
        ids = [list(req.outputs[0].token_ids) for req in result]
        if len(ids) != batch or any(len(row) != count for row in ids):
            raise ValueError("Output length changed")
        return ids, elapsed, *timings(result, count)

    generate(min(args.tokens, 32))
    measurements = [generate(args.tokens) for _ in range(args.repeats)]
    llm.collective_rpc(install)
    try:
        audited, *_ = generate(args.tokens)
    finally:
        steps, = llm.collective_rpc(finish)
    if any(row[0] != audited for row in measurements):
        raise ValueError("Timing and audit outputs differ")
    _, seconds, tpot, ttft = zip(*measurements)
    stats = summarize(steps, batch, args.tokens)
    stats.update(mode=args.decode_graph, batch=batch, threshold=args.threshold,
                 compact_bf16=args.compact_bf16, stream_policy=args.stream_policy,
                 queue_policy=args.queue_policy, decode_tokens_per_second=1000*batch/mean(tpot),
                 tpot_ms=mean(tpot), round_tpot_ms=tpot,
                 ttft_ms=mean(ttft), round_ttft_ms=ttft,
                 async_scheduling=args.async_scheduling, output_tokens_per_request=args.tokens,
                 wall_seconds=seconds, output_tokens_per_second=batch*args.tokens/mean(seconds))
    print(json.dumps(stats, ensure_ascii=False))


if __name__ == '__main__':
    main()
