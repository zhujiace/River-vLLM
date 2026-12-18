"""Collect FFN channel energy from individual teacher-forced training examples."""
import json
import os
from pathlib import Path

import torch
from vllm import SamplingParams
import benchmark
from river_vllm.runtime import build_llm


def attach(worker):
    body = worker.model_runner.get_model().model
    stats = []
    handles = []
    for layer in body.layers[1:]:
        down = layer.mlp.down_proj
        acc = torch.zeros(down.weight.shape[1], device=down.weight.device, dtype=torch.float32)
        stats.append((acc, down.weight.float().square().sum(0)))
        def collect(module, args, target=acc):
            x = args[0]
            assert x.shape[0] > 1
            target.add_(x[1:].float().square().sum(0))
        handles.append(down.register_forward_pre_hook(collect))
    worker.collector = (stats, handles)


def finish(worker):
    stats, handles = worker.collector
    for handle in handles:
        handle.remove()
    scores = torch.stack([(a * b).sqrt() for a, b in stats])
    assert scores.isfinite().all() and (scores.sum(1) > 0).all()
    return scores.tolist()


if __name__ == '__main__':
    torch.set_num_threads(8)
    store = Path(os.environ['RIVER_CASE_DIR'])
    data = json.loads(Path('/newdata/Datasets/River-LLM/e011-seed42/calibration.json').read_text())
    assert data['source_split'] == 'train'
    llm = build_llm(benchmark.MODEL, tokenizer=benchmark.TOKENIZER, threshold=.70)
    tok = llm.get_tokenizer()
    llm.collective_rpc(attach)
    sizes = []
    for row in data['rows']:
        ids = tok.encode('Question: ' + row['question'] + '\nAnswer: ' + row['answer'])
        rec, = llm.generate([dict(prompt_token_ids=ids)], SamplingParams(temperature=0, max_tokens=1), use_tqdm=False)
        assert rec.prompt_token_ids == ids
        sizes.append(len(ids))
    scores, = llm.collective_rpc(finish)
    (store/'scores.json').write_text(json.dumps(dict(scores=scores, sizes=sizes)))
    print('calibration', len(sizes), sum(sizes), len(scores))
