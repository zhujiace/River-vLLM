"""Score the same first 64 natural-stop GSM8K inputs across all capacities."""
from hashlib import sha256
import json
from pathlib import Path
import sys

d = Path(__file__).resolve().parent
base = d.with_name('river-vllm-b1-tails-20261217')
sys.path.insert(0, str(base))
from score import read, load_inputs, validate_group, spec_hash, sampling_options, evaluate, paired_delta

rows = load_inputs(128)
experiments = [
    ('BF16 B1', base/'bf16-100-01', 1, 1.),
    ('0.80 B1', d.with_name('river-vllm-a4-speed-20261218')/'quality02', 1, .80),
    ('0.60 B1', d/'natural-1', 1, .60),
    ('0.60 B64', d/'natural-64', 64, .60),
    ('0.60 B128', d/'natural-128', 128, .60),
    ('0.65 B1', d/'midquality-1', 1, .65),
    ('0.65 B64', d/'midquality-64', 64, .65),
    ('0.65 B128', d/'midquality-128', 128, .65),
]
results = {}
tokens = {}
hashes = {}
for tag, path, b, tau in experiments:
    if '--partial' in sys.argv and (not (path/'status').is_file() or len((path/'status').read_text().splitlines())<2):
        continue
    assert (path/'status').read_text().splitlines()[1].startswith('0 '), path
    meta = read(path/'metadata.json')
    if tau in (.60, .65):
        assert meta['hashes'] == sha256((path/'source.sha256').read_bytes()).hexdigest()
    assert (meta['threshold'], meta['b'], meta['sampling']) == (tau, b, sampling_options())
    n = max(64, b)
    assert meta['prompts'] == [r['prompt_sha256'] for r in rows[:n]]
    groups = []
    for i in range(n//b):
        file = path/f'group-{i:03}.json'
        hashes[str(file.relative_to(d.parents[2]))] = sha256(file.read_bytes()).hexdigest()
        g = read(file)
        validate_group(g, spec_hash(meta), i, rows[i*b:(i+1)*b])
        groups.extend(dict(requests=[r]) for r in g['requests'])
    data = evaluate(groups[:64], rows[:64])
    tokens[tag] = [r['requests'][0]['token_ids'] for r in groups[:64]]
    data.pop('examples')
    data.update(n=64, source=str(path.relative_to(d.parents[2])),
                first_same=sum(x[0]==y[0] for x, y in zip(tokens[tag],tokens['BF16 B1'],strict=True)))
    serial = f'{tau:.2f} B1'
    for other in ['BF16 B1',serial]:
        if other in results:
            data.setdefault('paired', {})[other] = {
                metric: paired_delta(results[other]['marks'][metric], data['marks'][metric], 1)
                for metric in ('flexible','strict')
            }
            data['paired'][other]['same_ids'] = sum(x==y for x, y in zip(tokens[tag],tokens[other],strict=True))
    results[tag] = data
    print(tag, data['flex'], data['strict'], data['capped'], data['repeat'], data['first_same'],
          round(data['length'],1), data.get('paired',{}).get(serial,{}).get('same_ids'))
if '--partial' not in sys.argv:
    assert len(results)==len(experiments)
    (d/'quality.json').write_text(json.dumps(results,ensure_ascii=False,indent=2))
    (d/'quality.sha256').write_text(''.join(f'{sha}  {file}\n' for file,sha in hashes.items()))
