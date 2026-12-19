"""Closed-loop projection replay with delayed starts. All timings in microseconds."""
from pathlib import Path
import json
from statistics import mean

root = Path(__file__).resolve().parent
timings = json.loads((root/'sweep02/result.json').read_text())


def prices(kind):
    return [0.] + [sum(v[kind] for key, v in timings.items() if int(key.split('-')[0]) == b)
                   for b in range(1, 129)]


BF = prices('bf')


def model(steps, low, high_gate, low_gate, period):
    # A wave advances exactly one token for nonblocked rows. Park sparse BF16
    # stragglers after high_gate and early exits through low_gate. Merge on
    # the next flush using the original request's layer and token counter.
    batch = len(steps[0])
    cursor = [0]*batch
    waiting = [0]*batch
    last = [0.]*batch
    elapsed = 0.
    intervals = []
    ticks = 0
    pending = batch * len(steps)
    while pending:
        ticks += 1
        flush = ticks % period == 0 or not any(
            not wait and pos < len(steps) for pos, wait in zip(cursor, waiting))
        hi = [0]*18
        lo = [0]*18
        done = []
        for row, pos in enumerate(cursor):
            if pos == len(steps) or waiting[row] and not flush:
                continue
            # The frozen gate is used only to advance through the next stage.
            depth = steps[pos][row]
            if waiting[row] != -1:
                start = waiting[row]+1
                stop = depth if flush else min(depth, high_gate)
                hi[start] += 1
                hi[stop+1] -= 1
                if stop < depth:
                    waiting[row] = stop
                    continue
                if not flush and depth <= low_gate:
                    waiting[row] = -1
                    continue
            lo[depth+1] += 1
            lo[17] -= 1
            waiting[row] = 0
            done.append(row)
        h = l = 0
        for i in range(1, 17):
            h += hi[i]
            l += lo[i]
            assert h >= 0 and l >= 0 and h+l <= batch
            elapsed += BF[h]+low[l]
        for row in done:
            intervals.append(elapsed-last[row])
            last[row] = elapsed
            cursor[row] += 1
        pending -= len(done)
        assert ticks <= period * len(steps)
    assert len(intervals) == batch * len(steps) and not any(waiting)
    return (elapsed/len(steps), mean(intervals), sorted(intervals)[int(.95*len(intervals))], ticks)


def replay(b, t):
    path = root/f'base-{b}-{t}'
    if t == 80:
        path = root.with_name('river-vllm-a4-small-20261218')/f'lean-{b}'
    if not (path/'status').is_file() or not (path/'status').read_text().splitlines()[-1].startswith('0 '):
        return
    data = json.loads((path/'result.json').read_text())
    traces = [a['depths'] for a in data['audit']]
    assert len(traces)*b == 256 and all(len(s)==127 and min(map(len,s))==b for s in traces)
    outs = dict(depth=mean(mean(map(mean,s)) for s in traces), full=16*BF[b])
    for kind in ('a4','w4'):
        low = prices(kind)
        record = {}
        for period, h, l in [(1,16,0)]+[(p,h,l) for p in (2,3,4,8)
                for h in (2,3,4,5,6,7,8,10,11,12,13,16) for l in (0,1,2,3,4) if l<=h]:
            trial = [model(s,low,h,l,period) for s in traces]
            record[f'{period}-{h}-{l}'] = [round(mean(col),3) for col in zip(*trial)]
        outs[kind] = record
        best = min(record, key=lambda k: record[k][0])
        print(b,t,kind,round(outs['depth'],3),round(outs['full']),record['1-16-0'],best,record[best],flush=True)
    return outs


if __name__ == '__main__':
    result = {}
    for t in (70,80,50,75,65,60):
        for b in (64,128):
            entry = replay(b,t)
            if entry:
                result[f'{b}-{t}'] = entry
    (root/'simulation-final.json').write_text(json.dumps(result,indent=1))
