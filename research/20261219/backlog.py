"""FIFO per (next layer, precision) across multiple batches, projection-only replay."""
from collections import deque
from multiprocessing import Pool
import json
from sim_final import BF, prices, root

A4 = prices('a4')
reference = json.loads((root/'simulation-final.json').read_text())


def serve(traces, cap, target_h, target_l, timeout):
    clients = len(traces) * cap
    cursor = [0]*clients
    depths = [row for trace in traces for row in zip(*trace)]
    assert all(len(row) == 127 for row in depths)
    queues = [[deque(),deque()] for _ in range(17)]
    queues[1][0].extend((i,0) for i in range(clients))
    left = clients*127
    elapsed, tick, jobs, calls, ideal_h = 0., 0, 0, [0,0], 0
    previous = [0.]*clients
    intervals = []
    while left:
        before = jobs
        done = []
        for layer in range(1,17):
            for low in (0,1):
                ready = queues[layer][low]
                size = min(len(ready), cap)
                target = target_l if low else target_h
                if not size or (size < target and tick-ready[0][1] < timeout):
                    continue
                elapsed += (A4 if low else BF)[size]
                jobs += size
                ideal_h += 0 if low else size
                calls[low] += 1
                for _ in range(size):
                    row, _since = ready.popleft()
                    if layer < 16:
                        tail = depths[row][cursor[row]] <= layer
                        queues[layer+1][tail].append((row,tick))
                    else:
                        done.append(row)
        left -= len(done)
        for row in done:
            cursor[row] += 1
            intervals.append(elapsed-previous[row])
            previous[row] = elapsed
            if cursor[row] < 127:
                queues[1][0].append((row,tick+1))
        # A scan costs zero here. If stalled, the next deadline forces progress.
        tick += 1 if before != jobs else timeout
        assert tick < 100000
    assert set(cursor)=={127} and jobs==clients*127*16
    assert ideal_h == sum(map(sum,depths))
    assert not any(q for pair in queues for q in pair)
    return [elapsed, intervals, calls]


def compare(case):
    cap, tau = case
    src = root/f'base-{cap}-{tau}'
    if tau == 80:
        src = root.with_name('river-vllm-a4-small-20261218')/f'lean-{cap}'
    traces = [a['depths'] for a in json.loads((src/'result.json').read_text())['audit']]
    result = {}
    ref = reference[f'{cap}-{tau}']['a4']['1-16-0'][0]
    for groups in ([1,2,4] if cap == 64 else [1,2]):
        experiments = [(1,1,0)]
        for deadline in (1,2,4):
            for target in (16,32,cap):
                for h,l in ((1,target),(target,1),(target,target)):
                    experiments.append((h,l,deadline))
        out = {}
        for h,l,deadline in experiments:
            intervals = []
            elapsed = 0
            calls = [0,0]
            for i in range(0,len(traces),groups):
                cost, sample, counts = serve(traces[i:i+groups], cap, h, l, deadline)
                elapsed += cost
                intervals.extend(sample)
                calls = [x+y for x,y in zip(calls,counts)]
            amortized = elapsed*cap/len(intervals)
            if deadline == 0:
                assert abs(amortized-ref)<.002, (cap,tau,groups,amortized,ref)
            out[f'{h}-{l}-{deadline}'] = [round(amortized,3),round(sum(intervals)/len(intervals),3),
                                             round(sorted(intervals)[int(.95*len(intervals))],3),*calls]
        result[groups*cap] = out
        best = min(out,key=lambda k:out[k][0])
        bp = out['1-1-0'][2]
        print(cap,tau,groups*cap,best, round((ref/out[best][0]-1)*100,2),
              round((out[best][2]/bp-1)*100,2), flush=True)
    return f'{cap}-{tau}', result


if __name__ == '__main__':
    with Pool(4) as pool:
        rows = pool.map(compare, [(b,t) for t in (80,70,60,65,50,75) for b in (64,128)])
    (root/'backlog.json').write_text(json.dumps(dict(rows),indent=1))
