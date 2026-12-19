"""Reconstruct the B64 example from the unmodified supply64 event logs."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reconstruct(directory):
    path = directory / "supply64/events-015-00.npz"
    with np.load(path) as events:
        depth = events["depths"].astype(int)
        trace = events["trace"].astype(np.uint32)
    start, finish = trace & 65535, trace >> 16
    batch, example = 64, 7
    n, steps = depth.shape
    assert (n, steps) == (6144, 16) and np.all((1 <= depth) & (depth <= 16))
    assert np.all(start <= finish)
    assert np.all(finish.max(0)[:-1] < start.min(0)[1:])
    high = (depth[:, :, None] >= np.arange(1, 17)).sum(axis=0)
    high_groups = (high + batch - 1) // batch
    low_groups = (n - high + batch - 1) // batch
    groups = []
    for step in range(steps):
        d, begin, end = depth[:, step], start[:, step], finish[:, step]
        assert np.all(np.unique(begin, return_counts=True)[1] == batch)
        assert begin.max() < end.min()
        # Each FIFO carries the original input tick. Order within a tie
        # does not affect a depth count or the choice of the oldest head.
        queues = [np.sort(begin[d == k]) for k in range(1, 17)]
        counts = []
        for tick in np.unique(end):
            lengths = np.array([len(q) for q in queues])
            cumulative = np.cumsum(lengths)
            oldest = min((q[0], k) for k, q in enumerate(queues) if len(q))[1]
            first = ((cumulative - lengths)[oldest] // batch) * batch
            take = np.maximum(0, np.minimum(cumulative, first + batch)
                              - np.maximum(cumulative - lengths, first))
            rows = np.flatnonzero(end == tick)
            assert len(rows) == batch
            assert np.array_equal(take, np.bincount(d[rows], minlength=17)[1:])
            for k in np.flatnonzero(take):
                selected = rows[d[rows] == k + 1]
                assert np.array_equal(queues[k][:take[k]], np.sort(begin[selected]))
                queues[k] = queues[k][take[k]:]
            counts.append(take)
        assert not any(map(len, queues))
        # W4A4 runs at layer l iff at least one row has depth < l.
        active = np.cumsum(counts, axis=1)[:, :-1] > 0
        assert np.array_equal(np.r_[0, active.sum(axis=0)], low_groups[step])
        groups.append(counts)
    multi = (np.count_nonzero(groups, axis=2) > 1)
    extra = int((high % batch != 0).sum())
    assert high_groups.sum() + low_groups.sum() == 16 * depth.size // batch + extra
    with (directory / "metrics.csv").open() as stream:
        rows = {r["mode"]: r for r in csv.DictReader(stream)
                if r["run"] == "supply64" and r["idx"] in {"9", "14", "15"}}
    assert len(rows) == 3 and float(rows["pool"]["depth"]) == depth.mean()
    assert rows["pool"]["policy"] == "28" and rows["pool"]["t"] == rows["common"]["t"] == "70"
    assert all(int(r["tokens"]) == depth.size and r["rounds"] == "2" for r in rows.values())
    metrics = {mode: {k: float(r[k]) for k in ("depth", "mean", "p99", "rate")}
               for mode, r in rows.items()}
    inputs = [path, directory / "metrics.csv"]
    baseline_batches = {}
    for mode in ("full", "common"):
        source = directory / f"supply64/events-{int(rows[mode]['idx']):03}-00.npz"
        inputs.append(source)
        with np.load(source) as events:
            reference = events["depths"]
            ticks = events["trace"].astype(np.uint32) >> 16
        assert reference.shape == depth.shape and reference.mean() == metrics[mode]["depth"]
        _, inv, sizes = np.unique(ticks.ravel(), return_inverse=True, return_counts=True)
        assert len(sizes) == multi.size and np.all(sizes == batch)
        by_group = reference.ravel()[inv.argsort()].reshape(-1, batch)
        assert np.all(by_group == by_group[:, :1])
        high_count = int(by_group[:, 0].sum())
        baseline_batches[mode] = {"bf16": high_count, "w4a4": 16 * len(sizes) - high_count}
    return {
        "sha256": {str(p.relative_to(directory)): sha256(p) for p in inputs},
        "batch": batch, "slots": n, "steps": steps, "threshold": 0.7, "policy": 28,
        "step": example + 1,
        "depth_counts_1_to_16": np.bincount(depth[:, example], minlength=17)[1:].tolist(),
        "bf16_rows_1_to_16": high[example].tolist(),
        "issue_ticks": [int(start[:, example].min()), int(start[:, example].max())],
        "output_ticks": [int(finish[:, example].min()), int(finish[:, example].max())],
        "first_two_groups_by_depth": np.asarray(groups[example][:2]).tolist(),
        "multi_depth_groups_step": int(multi[example].sum()),
        "multi_depth_groups_all": int(multi.sum()),
        "groups_all": int(multi.size), "bf16_layer_batches": int(high_groups.sum()),
        "w4a4_layer_batches": int(low_groups.sum()), "extra_layer_batches": extra,
        "baseline_layer_batches": baseline_batches,
        "slot_0_depths": depth[0].tolist(), "two_order_metrics": metrics,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Restored river-vllm-tight-20261219 directory")
    print(json.dumps(reconstruct(parser.parse_args().directory), indent=2))
