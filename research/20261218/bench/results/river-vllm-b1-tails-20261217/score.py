"""Rebuild one offline dashboard snapshot, publishing only verified results."""
from datetime import datetime
from hashlib import sha256
from pathlib import Path
import json
import os
import sys
import time

run = Path(__file__).resolve().parent
sys.path.insert(0, str(run.with_name('river-v2-intrabatch-20261126')))
from quality import load_inputs, sampling_options, spec_hash, validate_group
from quality_summary import load_scorer, paired_delta

read = lambda path: json.loads(path.read_text())
scorer = load_scorer()
archive = run.with_name('river-vllm-hetero-20261215')
scores = {}


def repetition(ids):
    grams = list(zip(ids, ids[1:], ids[2:], ids[3:]))
    return 1 - len(set(grams)) / len(grams) if grams else 0.


def publish(path, text):
    pending = path.with_suffix(f'.{os.getpid()}.tmp')
    pending.write_text(text)
    pending.replace(path)


def evaluate(groups, rows):
    reqs = [g['requests'][0] for g in groups]
    marks = scorer.score_predictions([r['text'] for r in reqs], [r['answer'] for r in rows])
    depths = [d for g in groups for d in g.get('depths', [])]
    lengths = [len(r['token_ids']) for r in reqs]
    reps = [repetition(r['token_ids']) for r in reqs]
    return dict(flex=sum(marks['flexible']), strict=sum(marks['strict']),
                invalid=marks['flexible_predictions'].count('[invalid]'),
                capped=sum(r['finish_reason']=='length' for r in reqs),
                repeat=sum(x >= .5 for x in reps), mean_rep=sum(reps)/len(rows),
                length=sum(lengths)/len(rows), depth=sum(depths)/len(depths) if depths else None,
                tokens=sum(lengths), replays=len(depths), marks=marks,
                examples=[dict(text=r['text'], length=n, rep=rep, first=r['token_ids'][0])
                          for r, n, rep in zip(reqs, lengths, reps)])


def inspect(name, tau, n, rows):
    key = f'{name}-{tau}'
    record = dict(key=key, name=name, tau=tau, total=n, done=0, state='queued')
    groups, hashes = [], {}
    identity = None
    for path in sorted(run.glob(key+'-[0-9][0-9]')):
        status = (path/'status').read_text().splitlines() if (path/'status').exists() else []
        record['state'] = ('running' if len(status)<2 else
                           'complete' if status[1].startswith('0 ') else 'failed')
        if not (path/'metadata.json').exists():
            continue
        meta = read(path/'metadata.json')
        assert (meta['tail'],meta['threshold'],meta['b'],meta['sampling']) == (name,tau/100,1,sampling_options())
        assert meta['prompts']==[r['prompt_sha256'] for r in rows]
        if meta['scores']:
            assert sha256((run/'cal01/scores.json').read_bytes()).hexdigest() == meta['scores']
        if identity:
            assert identity == spec_hash(meta)
        identity = spec_hash(meta)
        for f in sorted(path.glob('group-*.json')):
            i = len(groups)
            raw = f.read_bytes()
            rec = json.loads(raw)
            validate_group(rec,identity,i,rows[i:i+1])
            assert len(rec['depths'])==len(rec['steps'])-1 and all(1<=d<=16 for d in rec['depths'])
            groups.append(rec)
            hashes[str(f.relative_to(run))]=sha256(raw).hexdigest()
    record['done']=len(groups)
    if record['state']=='complete':
        assert len(groups)==n
        stamp=spec_hash(hashes)
        if stamp not in scores:
            scores[stamp]=evaluate(groups,rows)
        record.update(scores[stamp], sha256=stamp)
        verify=run/(key+'.sha256')
        checks=''.join(f'{digest}  {name}\n' for name,digest in hashes.items())
        if verify.exists():
            assert verify.read_text()==checks
        else:
            publish(verify,checks)
    return record


def report():
    plan=read(run/'matrix.json')
    rows=load_inputs(max(n for _,_,n in plan))
    cases=[inspect(name,t,n,rows[:n]) for name,t,n in plan]
    lookup={r['key']:r for r in cases if r['state']=='complete'}
    for key,r in lookup.items():
        for other in (f"river-{r['tau']}", 'bf16-100'):
            if other==key or other not in lookup:
                continue
            ref=lookup[other]
            assert [x['first'] for x in r['examples']]==[x['first'] for x in ref['examples']]
            r.setdefault('paired',{})[other]={m:paired_delta(ref['marks'][m],r['marks'][m],1)
                                               for m in ('flexible','strict')}
    data=dict(updated=datetime.now().astimezone().isoformat(timespec='seconds'), cases=cases,
              questions=[dict(question=r['question'],answer=r['answer'].split('####')[-1].strip()) for r in rows])
    payload=json.dumps(data,ensure_ascii=False)
    publish(run/'summary.json',payload)
    if (run/'board.html').exists():
        publish(run/'index.html',(run/'board.html').read_text().replace('__PAYLOAD__',payload.replace('<','\\u003c')))
    print(data['updated'],[(r['key'],r['done'],r.get('flex'),r.get('strict')) for r in cases],flush=True)
    return all(r['state']=='complete' for r in cases)


if __name__=='__main__':
    while not report() and '--watch' in sys.argv:
        time.sleep(15)
