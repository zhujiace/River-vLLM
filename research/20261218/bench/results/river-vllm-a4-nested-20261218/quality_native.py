"""Natural-stop B1 paired quality experiment. Each attempt writes new files."""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import torch

run = Path(__file__).resolve().parent
sys.path.insert(0, str(run.with_name('river-v2-intrabatch-20261126')))
sys.path.insert(0, str(run.parents[2]/'River-vLLM/tools'))
from quality import load_inputs, sampling_options, spec_hash, generate_group, validate_group, save_new
from measure_exits import install, finish
sys.path.insert(0, str(run))
import integrate as tails


def inspect(worker):
    runner = worker.model_runner
    body = runner.get_model().model
    return (body.tail_case, runner.river_decoder.threshold, sorted(runner.river_graph_depths),
            body.options['prefill_policy'])


def main(name, threshold, count, start=0):
    from vllm import SamplingParams
    import vllm
    torch.set_num_threads(8)
    folder = Path(os.environ['RIVER_CASE_DIR'])
    ranking = run/'cal01/scores.json'
    rows = load_inputs(count)
    assert 0 <= start < count and name in ('r7','r4','r5','r8','native') and threshold in (80,100)
    spec = dict(tail=name, threshold=threshold/100, b=1, sampling=sampling_options(),
                prompts=[r['prompt_sha256'] for r in rows], torch=str(torch.__version__),
                vllm=vllm.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
                scores=sha256(ranking.read_bytes()).hexdigest() if name.startswith('b') and name!='bf16' else None,
                sources={p.name: sha256(p.read_bytes()).hexdigest() for p in
                         [Path(__file__), Path(tails.__file__), run/'lean_launch.sh',run/'nested.py']})
    save_new(folder/'metadata.json', spec)
    identity = spec_hash(spec)
    llm = tails.build('latched', 1, threshold/100, name=name, async_mode=False)
    info, = llm.collective_rpc(inspect)
    print('active', info)
    assert tuple(info) == (name, threshold/100, [1], 'bf16')
    params = SamplingParams(**sampling_options())
    for i in range(start, count):
        llm.collective_rpc(install)
        try:
            rec = generate_group(llm, params, rows[i:i+1], identity, i)
        finally:
            steps, = llm.collective_rpc(finish)
        validate_group(rec, identity, i, rows[i:i+1])
        depths = [d for d, in steps]
        assert len(depths) == len(rec['steps']) - 1 and all(1 <= d <= 16 for d in depths)
        if threshold == 100:
            assert all(d == 16 for d in depths)
        if threshold in (50,70):
            ref = run.with_name('river-vllm-hetero-20261215')/f'serial{threshold}'/f'group-{i:03}.json'
            ref_ids = json.loads(ref.read_text())['requests'][0]['token_ids']
            ids = rec['requests'][0]['token_ids']
            assert ids[0] == ref_ids[0]
            if name == 'river':
                assert ids == ref_ids
        rec['depths'] = depths
        save_new(folder/f'group-{i:03}.json', rec)
        print('validated', i, len(depths), sum(depths)/max(1,len(depths)))
    print('complete', name, threshold, start, count)


if __name__ == '__main__':
    main(sys.argv[1], *map(int, sys.argv[2:]))
