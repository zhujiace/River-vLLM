"""Cross-check serialized B1 data, asset identity, cases and dashboard totals."""
from pathlib import Path
import json
from hashlib import sha256
from collections import Counter
import subprocess

root=Path(__file__).resolve().parent
read=lambda p: json.loads(p.read_text())
summary=read(root/'summary.json')
assert len(summary['cases'])==len(read(root/'matrix.json'))
assert (root/'summary.json').read_text().replace('<','\\u003c') in (root/'index.html').read_text()
records={}
for case in summary['cases']:
    key=case['key']
    assert case['state']=='complete'
    subprocess.run(['sha256sum','--check','--quiet',key+'.sha256'],cwd=root,check=True)
    items=[]
    for folder in sorted(root.glob(key+'-[0-9][0-9]')):
        subprocess.run(['sha256sum','--check','--quiet',folder/'source.sha256'],cwd=root.parents[2],check=True)
        assert (folder/'commits').read_text().splitlines()[-1].startswith('5be3116')
        meta=read(folder/'metadata.json')
        for name,digest in meta['sources'].items():
            assert sha256((folder/'source'/name).read_bytes()).hexdigest()==digest
            assert sha256((root/name).read_bytes()).hexdigest()==digest
        for path in sorted(folder.glob('group-*.json')):
            rec=read(path)
            i=len(items)
            assert rec['submission']==i
            ids=rec['requests'][0]['token_ids']
            assert len(rec['depths'])==len(ids)-1
            if key=='bf16-100':
                assert set(rec['depths'])=={16}
            if case['name']=='river' and case['tau'] in (50,70):
                ref=root.with_name('river-vllm-hetero-20261215')/f"serial{case['tau']}"/path.name
                assert read(ref)['requests']==rec['requests']
            items.append((ids,rec['depths']))
    assert len(items)==case['total']==case['done']
    assert sum(len(t) for t,d in items)==case['tokens']
    assert sum(len(d) for t,d in items)==case['replays']
    assert sum(map(sum,(d for t,d in items)))/case['replays']==case['depth']
    records[key]=items

checks={}
for case in summary['cases']:
    key=case['key']
    items=records[key]
    ref=records.get(f"river-{case['tau']}",records['bf16-100'])
    common=0
    for (tokens,depths),(base,other) in zip(items,ref,strict=True):
        assert tokens[0]==base[0]
        if case['name'] not in ('bf16','river'):
            # Before the first tail substitution the BF16 prefix and KV history are identical.
            for d,e in zip(depths,other):
                assert d==e
                common+=1
                if d<16:
                    break
    checks[key]=dict(first_token_matches=len(items),first_switch_checks=common,
                     depth_histogram=dict(sorted(Counter(d for _,ds in items for d in ds).items())))
print(json.dumps(dict(cases=checks,tokens=sum(c['tokens'] for c in summary['cases']),
                      decode_replays=sum(c['replays'] for c in summary['cases'])),indent=2))
