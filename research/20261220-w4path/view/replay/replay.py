"""Offline sensitivity of policy 28 at tau=0.70. No GPU execution."""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np


def read_trace(root, batch, p, turn):
    case = {1024: 6, 6144: 15}[p]
    run = f"supply{batch}"
    with np.load(root / run / f"events-{case:03d}-{turn:02d}.npz") as f:
        stamp = int(f["stamp"])
        times = f["times"] - stamp
        depths = f["depths"]
        trace = f["trace"].astype(np.uint32)
    start, end = trace & 65535, trace >> 16
    assert times.shape == (p, 16) and np.all(times > 0)
    assert np.all(start.max(0) < end.min(0))
    assert np.all(end.max(0)[:-1] < start.min(0)[1:])
    order = end.argsort(axis=0)

    def by_batch(x):
        return np.take_along_axis(x, order, axis=0).T.reshape(16, p // batch, batch)

    tick = by_batch(end)
    finish = by_batch(times)
    assert np.all(np.ptp(tick, axis=2) == 0) and np.all(np.ptp(finish, axis=2) == 0)
    assert np.all(np.diff(tick[:, :, 0].astype(np.int64), axis=1) > 0)
    clock = finish[:, :, 0]
    duration = np.diff(clock.ravel(), prepend=0).reshape(clock.shape) / 1e6
    assert np.all(duration > 0)
    # First interval of every round also contains the entire BF16 trunk.
    depth = by_batch(depths)
    pure = np.where(np.ptp(depth, axis=2) == 0, depth[:, :, 0], -1)
    pos = order.argsort(axis=0) // batch
    assert np.array_equal(clock[np.arange(16), pos], times)
    gaps = np.diff(times, axis=1) / 1e6
    ref = json.loads((root / run / f"run-{case:03d}-{turn:02d}.json").read_text())
    assert (ref["mode"], ref["policy"], ref["t"]) == ("pool", 28, 70)
    assert (ref["n"], ref["b"], ref["traffic"], ref["eos"]) == (p, batch, "fixed", False)
    np.testing.assert_allclose(
        [gaps.mean(), np.percentile(gaps, 99), depths.mean()],
        [float(ref[k]) for k in ("mean", "p99", "depth")], rtol=1e-8,
    )
    return duration, pure, depth, pos, gaps


def shortest_tie(source):
    """Keep FIFO by depth. Break equal oldest-output times by batch cost."""
    cost, _, depth, pos, _ = source
    rounds, batches = cost.shape
    done = np.zeros_like(cost)
    done[0] = cost[0].cumsum()
    for r in range(1, rounds):
        previous = done[r - 1, pos[:, r - 1]]
        oldest = previous[pos[:, r].argsort()].reshape(batches, -1).min(1)
        active = np.zeros((batches, 17), dtype=np.int32)
        active[np.arange(batches)[:, None], depth[r]] = 1
        predecessors = np.tril((active @ active.T) > 0, -1)
        # Keep first batch fixed because its cost contains the trunk.
        now = done[r - 1].max() + cost[r, 0]
        done[r, 0] = now
        waiting = np.arange(batches) != 0
        for _ in range(1, batches):
            ready = np.flatnonzero(waiting & ~(predecessors & waiting).any(1))
            j = min(ready, key=lambda i: (oldest[i], cost[r, i], i))
            now += cost[r, j]
            done[r, j] = now
            waiting[j] = False
    np.testing.assert_allclose(done.max(1), cost.sum(1).cumsum())
    gaps = np.diff(done[np.arange(rounds), pos], axis=1)
    assert np.all(gaps > 0)
    return 0, gaps.mean(), np.percentile(gaps, 99)


def replay(source, target, skip):
    """Keep observed groups and next-round order. Merge only within a round."""
    cost, pure, depth, pos, original = source
    other_cost, other_pure = target[:2]
    done = np.zeros_like(cost)
    now = 0.0
    pairs = 0
    for r, row in enumerate(pure):
        for j, d in enumerate(row):
            if done[r, j]:
                continue
            duration = cost[r, j]
            match = None
            if j > 0 and d in (2, 3):
                if skip == -1:
                    duration *= 0.95
                elif skip >= 0:
                    # Take the next group with this depth only if fully pure.
                    # Never pass a partially filled group from the same FIFO.
                    for k in range(j + 1, min(len(row), j + skip + 2)):
                        if d in depth[r, k]:
                            if row[k] == d and not done[r, k]:
                                samples = other_cost[r, 1:][other_pure[r, 1:] == d]
                                if len(samples):
                                    match = k
                                    duration = samples.mean()
                            break
            now += duration
            done[r, j] = now
            if match is not None:
                done[r, match] = now
                pairs += 1
    assert np.all(done > 0)
    gaps = np.diff(done[np.arange(16), pos], axis=1)
    assert np.all(gaps > 0)
    if skip == -2:
        np.testing.assert_allclose(gaps, original, atol=1e-8, rtol=0)
    return pairs, gaps.mean(), np.percentile(gaps, 99)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?",
                        default=Path(__file__).resolve().parent.parent / "river-vllm-tight-20261219")
    root = parser.parse_args().root
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(["p", "b", "turn", "scenario", "pairs", "mean_ms", "p99_ms",
                  "mean_saving_pct", "after_first_pct", "d23_pct", "d7_pct",
                  "d2_us_per_row", "d3_us_per_row", "slowest_pct_mean_rank_shift"])
    for p in (1024, 6144):
        for turn in (0, 1):
            traces = {b: read_trace(root, b, p, turn) for b in (64, 128)}
            for b, trace in traces.items():
                cost, pure, _, pos, gaps = trace
                rest = cost[1:, 1:]
                total = cost[1:].sum()
                slow = gaps >= np.percentile(gaps, 99)
                stats = [100 * rest.sum() / total]
                for depths in ((2, 3), (7,)):
                    stats.append(100 * rest[np.isin(pure[1:, 1:], depths)].sum() / total)
                for d in (2, 3):
                    stats.append(1000 * rest[pure[1:, 1:] == d].mean() / b)
                stats.append(np.diff(pos, axis=1)[slow].mean())
                cases = {-2: "measured", -1: "d23_cost_minus_5pct", None: "shorter_on_tie"}
                if b == 64:
                    cases.update({0: "pair_adjacent", 4: "pair_skip_up_to_4"})
                for skip, name in cases.items():
                    if skip is None:
                        pairs, mean, p99 = shortest_tie(trace)
                    else:
                        pairs, mean, p99 = replay(trace, traces[128], skip)
                    values = [mean, p99, 0 if skip == -2 else 100 * (1 - mean / gaps.mean())]
                    if skip == -2:
                        values.extend(stats)
                    out.writerow([p, b, turn, name, pairs] +
                                 [f"{x:.5f}" for x in values] + [""] * (9 - len(values)))


if __name__ == "__main__":
    main()
