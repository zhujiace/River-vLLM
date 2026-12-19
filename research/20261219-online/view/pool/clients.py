"""Build a closed client set from distinct prompts. Keep only identical complete KV pages shared."""

import hashlib
import json
from pathlib import Path
import random
import sys

import torch

import station
from station import OUT, speed


INPUTS = Path("/newdata/Datasets/River-LLM/paper-repro-20261110/inputs.json")
DIGEST = "b65f2b2ca9ed37643af7590685b2bbe0920e2ff2edf8fb8ca55e9e9a71194057"
SHARED = 46


def inputs(n, steps):
    raw = INPUTS.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == DIGEST
    rows = json.loads(raw)["rows"]
    data, _ = speed.schedule(128)
    first = data["timing"][0]
    for row in first:
        assert rows[row["index"]]["input_ids"] == row["input_ids"]
    used = {r["index"] for r in first}
    rest = [r for r in rows if r["index"] not in used and len(r["input_ids"]) <= 896]
    random.Random(20261219).shuffle(rest)
    batch = first + rest[: n - 128]
    assert len(set(tuple(x["input_ids"]) for x in batch)) == n
    assert all(r["input_ids"][: 16 * SHARED] == first[0]["input_ids"][: 16 * SHARED] for r in batch)
    for i in range(0, n, 128):
        assert sum(len(r["input_ids"]) for r in batch[i : i + 128]) <= 106496
    return batch


def save_pages(worker, lengths, expected, steps):
    pos, ids, tab = worker.snapshot
    assert lengths == pos.tolist() and expected == ids.tolist()
    caches = [layer.self_attn.attn.kv_cache for layer in worker.model_runner.river_decoder.body.layers]
    if not hasattr(worker, "parts"):
        worker.parts = []
        worker.prefix_kv = [kv.index_select(0, tab[0, :SHARED].long()) for kv in caches]
    # Validate equality across every layer, head, token and client. Never share a writable page.
    blocks = tab[:, :SHARED].long().flatten()
    identical = torch.ones((128, SHARED), dtype=torch.bool, device="cuda")
    for kv, base in zip(caches, worker.prefix_kv):
        actual = kv.index_select(0, blocks).view(128, SHARED, -1)
        same = actual.view(torch.int16) == base.reshape(1, SHARED, -1).view(torch.int16)
        identical.logical_and_(same.all(dim=2))
    identical = identical.tolist()
    src, dst, tables = [], [], []
    start = getattr(worker, "next_free", 1 + SHARED)
    for i, length in enumerate(lengths):
        pages = []
        for j in range((length + steps + 15) // 16):
            if j < SHARED and identical[i][j]:
                pages.append(j + 1)
                continue
            pages.append(start)
            if j * 16 < length:
                src.append((i, j))
                dst.append(start)
            start += 1
        tables.append(pages + [0] * (64 - len(pages)))
    print(
        "reserved",
        start,
        "of",
        len(caches[0]),
        "prefix mismatch",
        sum(not a for row in identical for a in row),
    )
    assert start <= len(caches[0])
    ix = torch.tensor(src, device="cuda").T
    src = tab[ix[0], ix[1]].long()
    data = [kv.index_select(0, src).cpu() for kv in caches]
    worker.parts.append((pos, ids, tables, dst, data))
    worker.next_free = start


def combine(worker, p, steps):
    caches = [layer.self_attn.attn.kv_cache for layer in worker.model_runner.river_decoder.body.layers]
    for kv, base in zip(caches, worker.prefix_kv):
        kv[1 : SHARED + 1].copy_(base)
    for _, _, _, dst, data in worker.parts:
        idx = torch.tensor(dst, device="cuda")
        for kv, part in zip(caches, data):
            kv.index_copy_(0, idx, part.cuda())
    pos = torch.cat([part[0] for part in worker.parts])
    ids = torch.cat([part[1] for part in worker.parts])
    tab = torch.tensor(
        [row for part in worker.parts for row in part[2]], device="cuda", dtype=torch.int32
    )
    assert len(pos) == p
    worker.snapshot = pos, ids, tab
    worker.packed_table = tab
    del worker.parts, worker.prefix_kv
    return station.init(worker, p, steps)


def main():
    torch.set_num_threads(8)
    station.adapt()
    station.bridge()
    steps, rep = map(int, sys.argv[1:3])
    specs = json.loads(sys.argv[3])
    (OUT / "spec.json").write_text(json.dumps([steps, rep, specs]))
    print(torch.__version__, torch.version.cuda, torch.cuda.get_device_properties(0))
    p = max(128, max(a[1] for a in specs))
    batch = inputs(p, steps)
    llm = station.build()
    llm.collective_rpc(station.hook)
    native = []
    for i in range(0, p, 128):
        rows = batch[i : i + 128]
        pre = speed.archive.generate(llm, rows, 2)
        native.extend(r["token_ids"] for r in pre["requests"])
        llm.collective_rpc(
            save_pages,
            args=(
                [len(r["input_ids"]) for r in rows],
                [r["token_ids"][0] for r in pre["requests"]],
                steps,
            ),
        )
    ((first, lens),) = llm.collective_rpc(combine, args=(p, steps))
    assert first == [r[0] for r in native] and lens == [len(r["input_ids"]) for r in batch]
    (OUT / "prefix.json").write_text(
        json.dumps(
            dict(
                first=first, lens=lens, digest=DIGEST, native=native, indices=[r["index"] for r in batch]
            )
        )
    )
    llm.collective_rpc(station.measure, args=(specs, rep))


if __name__ == "__main__":
    main()
