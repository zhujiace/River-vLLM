"""Independent per-request FIFO reconstruction using only audited depths and configuration."""

from collections import deque, Counter
from statistics import mean
import json
from pathlib import Path
import sys


def check(rec):
    p, b, h, l, w, policy, submit = [rec[k] for k in ("p", "b", "h", "l", "wait", "policy", "submit")]
    policy %= 10
    d = rec["depths"]
    steps = len(d[0])
    q = [deque() for _ in range(32)]
    q[0].extend((row, 0) for row in range(p))
    current = [0] * p
    source = [-1] * p
    issued = [-1] * p
    tick = finished = 0
    cross = delayed = lag = total_q = single = arrivals = full = 0
    sample_times = []
    waits = []
    admitted = total = prev = 0
    for tick, sizes in enumerate(rec["sizes"], 1):
        flush = finished + b >= p or (tick > 1 and prev == 0)
        if policy == 5 and tick % w == 0:
            flush = True
        kick = -1
        if policy >= 8 and flush and finished + b < p:
            best = max(range(16), key=lambda j: (len(q[j]), j))
            kick = 16 if sum(len(q[j]) for j in range(16, 32)) >= len(q[best]) else best
            flush = False
        prev = sum(sizes[:32])

        def age(i):
            if i and policy in (6, 7) and q[i]:
                return tick - source[q[i][0][0]]
            return tick - q[i][0][1] if q[i] else -1

        for i in range(16):
            target = submit if not i else h
            if policy == 9 and i >= 7:
                target = min(target, b // 2)
            n = (
                min(len(q[i]), b if i else submit)
                if (len(q[i]) >= target or i == kick or flush or age(i) >= w)
                else 0
            )
            if policy == 4:
                if not i:
                    n = min(len(q[0]), submit) if admitted < (total // p + 1) * p else 0
                    admitted += n
                    drain = admitted % p == 0
                else:
                    n = min(b, len(q[i])) if len(q[i]) >= target or drain else 0
                    if n < len(q[i]):
                        drain = False
            assert sizes[i] == n, (tick, i, n, sizes[i])
            for _ in range(n):
                row, enqueue = q[i].popleft()
                if i == 0:
                    source[row] = tick
                z = d[row][current[row]]
                assert i < z <= 16
                nxt = i + 1
                if z == nxt and nxt != 16:
                    nxt += 16
                q[nxt].append((row, tick))
        rng = range(17, 32)
        oldest = max(rng, key=age)
        pivot = max(rng, key=lambda j: len(q[j]))
        must = age(oldest) >= w or flush or q[16]
        emit = True
        if policy >= 4:
            must = drain if policy == 4 else age(oldest) >= w or flush or kick == 16
            emit = must or sum(len(q[i]) for i in rng) + len(q[16]) >= l
            if policy == 7:
                pivot = oldest
        take = [0] * 32
        if policy == 2:
            if must or len(q[pivot]) >= l:
                k = oldest if must else pivot
                take[k] = min(b, len(q[k]))
        elif sum(len(q[i]) for i in rng) + len(q[16]) >= l or must:
            if policy == 0:
                pivot = 17
            if must:
                pivot = oldest
            if policy in (3, 4, 5, 6, 8, 9) and not must:
                width = 32
                for j in rng:
                    s = 0
                    for k in range(j, 32):
                        s += len(q[k])
                        if s >= b:
                            if k - j < width:
                                width, pivot = k - j, j
                            break
            remaining = b
            for i in list(range(pivot, 32)) + list(range(pivot - 1, 16, -1)):
                take[i] = min(remaining, len(q[i]))
                remaining -= take[i]
        active = []
        deliveries = set()
        depths = set()
        for i in rng:
            for _ in range(take[i]):
                row, ts = q[i].popleft()
                assert d[row][current[row]] == i - 16
                deliveries.add(ts)
                wait = tick - ts
                waits.append(wait)
                assert rec["waits"][row][current[row]] == wait
                depths.add(i)
                active.append(row)
            assert sizes[i] == len(active), (tick, i, sizes[i], len(active))
        if active:
            total_q += 1
            arrivals += len(deliveries) > 1
            full += len(active) == b
            single += len(depths) == 1
            cross += len({source[r] for r in active}) > 1
            delayed += sum(tick > source[r] for r in active)
        while emit and len(active) < b and q[16]:
            row, ts = q[16].popleft()
            assert d[row][current[row]] == 16
            active.append(row)
        assert sizes[16] == len(active) and len(set(active)) == len(active)
        if active:
            times = [rec["ms_by_id"][r][current[r]] for r in active]
            assert max(times) - min(times) < 0.02
            sample_times.append(mean(times))
            lag = max(lag, max(tick - source[r] for r in active))
        total += len(active)
        for r in active:
            current[r] += 1
            if current[r] < steps:
                q[0].append((r, tick))
            else:
                finished += 1
    assert all(a < b for a, b in zip(sample_times, sample_times[1:]))
    assert current == [steps] * p and finished == p and not any(q)
    return dict(
        cohorts=total_q,
        arrival_cross=arrivals,
        full_low=full,
        cross=cross,
        single=single,
        age_max=lag,
        waited=sum(a > 0 for a in waits),
        avg_wait=mean(waits) if waits else 0,
        blocked=delayed,
        low_tokens=len(waits),
    )


if __name__ == "__main__":
    for name in sys.argv[1:]:
        for f in sorted((Path(__file__).parent / name).glob("run-*.json")):
            rec = json.loads(f.read_text())
            if rec["mode"] == "pool" and "sizes" in rec:
                print(name, f.name, check(rec))
