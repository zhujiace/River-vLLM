"""Single-owner, streaming scheduler for reserved vLLM worker decode slots.

Each prepared row has a completed prefill, immutable first generated token,
and capacity for up to pool.steps further outputs. A request may re-use a
prepared row only after its previous owner has received the final output.
All methods must run on the same worker and stream. No graph recapture is
needed between submissions.
"""

from collections import deque
from dataclasses import dataclass
from typing import Hashable


@dataclass(frozen=True)
class Output:
    request_id: Hashable
    step: int
    token: int
    depth: int
    finish: str | None


def decode_graph(mode, policy):
    if mode == "pool":
        return {26: "aligned", 27: "retained", 28: "burst"}.get(policy, mode)
    return mode


def discrete_depths(exits):
    """Two switch points and the direct path for at most 32 rows."""
    if exits is None:
        return (8, 12, 12)
    if (type(exits) is not tuple or len(exits) != 3 or any(type(x) is not int for x in exits)
            or not 2 <= exits[0] < exits[1] <= 16 or not 1 <= exits[2] <= 16):
        raise ValueError("Expected (early, late, drain) with 2 <= early < late <= 16 and 1 <= drain <= 16")
    return exits


def drain_depth(exits, rows):
    """Restrict the independent bandwidth-bound policy to tiny groups."""
    return exits[2] if rows <= 32 else exits[1]


THREE_DEPTHS = (4, 8, 12)


def three_thresholds(threshold, exits):
    """Both thresholds operate on the same layer-4 score, highest first."""
    if exits is not None and (exits != THREE_DEPTHS or any(type(x) is not int for x in exits)):
        raise ValueError("three mode uses exits=(4, 8, 12)")
    if (type(threshold) is not tuple or len(threshold) != 2
            or any(type(x) not in (int, float) for x in threshold)
            or not 0 <= threshold[1] < threshold[0] <= 1):
        raise ValueError("Expected threshold=(tau4, tau8) with 0 <= tau8 < tau4 <= 1")
    return threshold


class LiveDecode:
    def __init__(
        self,
        pool,
        *,
        mode="pool",
        batch=128,
        threshold=0.70,
        capacity=None,
        policy=8,
        wait=70,
        stop_eos=True,
        pipeline=1,
        budget_wait=0,
        align_refills=False,
        round_slack=0,
        exits=None,
    ):
        capacity = pool.pmax if capacity is None else capacity
        if any(type(v) is not int for v in (batch, capacity, policy, wait)):
            raise ValueError("batch, capacity, policy and wait must be integers")
        if mode not in ("full", "common", "pool", "discrete", "three") or batch not in (16, 32, 64, 128, 256, 512):
            raise ValueError("unknown graph shape or mode")
        if mode == "three":
            three_thresholds(threshold, exits)
        if (mode != "three" and not 0 <= threshold <= 1) or not batch <= capacity <= pool.pmax:
            raise ValueError("invalid threshold or capacity")
        if pool.pmax % batch or policy not in range(4, 29) or not 1 <= wait <= 1000:
            raise ValueError("unsupported bank size or scheduling parameters")
        if type(pipeline) is not int or not 1 <= pipeline <= 8:
            raise ValueError("pipeline must be an integer between 1 and 8")
        if type(budget_wait) is not int or not 0 <= budget_wait <= 1000:
            raise ValueError("budget_wait must be a percentage between 0 and 1000")
        if type(align_refills) is not bool or (align_refills and (mode != "pool" or policy not in (15, 26, 27, 28))):
            raise ValueError("align_refills requires pool policy 15, 26, 27 or 28")
        if type(round_slack) is not int or not 0 <= round_slack < batch:
            raise ValueError("round_slack must be an integer in [0, batch)")
        if round_slack and (mode != "pool" or policy not in (26, 27, 28)):
            raise ValueError("round_slack requires pool policy 26, 27 or 28")
        if getattr(pool, "_live_owner", None) is not None:
            raise RuntimeError("the worker already has a live session")
        if mode in ("discrete", "three"):
            if budget_wait:
                raise ValueError("discrete routing uses FIFO admissions")
            self.exits = THREE_DEPTHS if mode == "three" else discrete_depths(exits)
        elif exits is not None:
            raise ValueError("exits requires discrete mode")
        else:
            self.exits = None
        self.pool = pool
        self.batch = batch
        self.owners = {}
        self.names = set()
        self.published = 0
        self.submitted_tokens = 0
        self.stop_eos = stop_eos
        self.pipeline = pipeline
        self._pin_submit = pipeline > 1
        self._free = deque()
        self._flight = deque()
        if pipeline > 1:
            # Every graph and copy is enqueued on the same stream. The next
            # sweep can run while Python handles the preceding completion.
            import torch

            with torch.cuda.device(pool.launch.device):
                for _ in range(pipeline):
                    frame = torch.empty(1 + 5 * batch, dtype=pool.launch.dtype, pin_memory=True)
                    self._free.append((frame, torch.cuda.Event()))
        graph_mode = decode_graph(mode, policy)
        if self.exits:
            self.graph = pool.capture(graph_mode, batch, threshold, self.exits)
        else:
            self.graph = pool.capture(graph_mode, batch, threshold)
        pool.reset(pool.pmax, batch, batch, batch, wait, policy if mode == "pool" else 0, batch)
        pool.tail.zero_()
        if budget_wait:
            pool.ctrl[12] = 128 + budget_wait
        if align_refills:
            pool.ctrl[16] = pipeline - 1
        if round_slack:
            pool.ctrl[27] = round_slack
        pool.ctrl[20] = 1
        pool.ctrl[28] = capacity
        pool.ctrl[31] = int(stop_eos)
        pool._live_owner = self

    def __enter__(self):
        return self

    def __exit__(self, kind, *args):
        self.close(discard=kind is not None)

    def close(self, *, discard=False):
        if self.pool._live_owner is self:
            if self.owners and not discard:
                raise RuntimeError("requests are still pending")
            self._drain()
            self.pool._live_owner = None
            self.names.clear()
            self.owners.clear()

    def _check(self):
        if self.pool._live_owner is not self:
            raise RuntimeError("session closed")

    def submit(self, requests):
        """Publish (request_id, prepared_slot, max_decode_tokens) atomically after validation."""
        self._check()
        batch = list(requests)
        if not batch:
            return
        pool = self.pool
        chosen = set()
        ids = set()
        descriptor = []
        for name, slot, length in batch:
            if type(slot) is not int or not 0 <= slot < pool.pmax:
                raise ValueError("invalid prepared slot")
            if slot in chosen or slot in self.owners:
                raise ValueError("slot is still in use")
            if name in ids or name in self.names:
                raise ValueError("duplicate live request")
            if type(length) is not int or not 1 <= length <= pool.steps:
                raise ValueError("decode budget exceeds reserved KV pages")
            chosen.add(slot)
            ids.add(name)
            descriptor.append((length << 32) | slot)
        total = self.submitted_tokens + sum(v[2] for v in batch)
        if total >= 2**30:
            raise OverflowError("start a fresh session before the device counters wrap")
        offset = self.published % pool.pmax
        head = min(pool.pmax - offset, len(batch))
        # The pending descriptors and the executing slots have unique owners.
        # Their total never exceeds the bank, so these writes cannot wrap onto unread entries.
        if self._pin_submit:
            # A blocking transfer here would wait for the outstanding sweeps
            # on every completion-driven refill. PyTorch keeps the pinned
            # allocation alive until the stream has consumed both slices.
            import torch

            data = torch.tensor(descriptor, dtype=pool.arrival.dtype, device="cpu", pin_memory=True)
        else:
            data = pool.arrival.new_tensor(descriptor)
        pool.arrival[offset : offset + head].copy_(data[:head], non_blocking=self._pin_submit)
        if head < len(batch):
            pool.arrival[: len(batch) - head].copy_(data[head:], non_blocking=self._pin_submit)
        self.owners.update({slot: (name, 0, length) for name, slot, length in batch})
        self.names.update(ids)
        self.published += len(batch)
        self.submitted_tokens = total
        pool.ctrl[21] = self.published

    def _drain(self):
        if self._flight:
            # Event order is stream order. No copies may outlive the owner.
            self._flight[-1][1].synchronize()
            self._free.extend(self._flight)
            self._flight.clear()

    def _read_frame(self):
        src = self.pool.launch.view(-1)[: 1 + 5 * self.batch]
        if self.pipeline == 1:
            self.graph.replay()
            return src.tolist()
        while self._free:
            frame, done = self._free.popleft()
            self.graph.replay()
            frame.copy_(src, non_blocking=True)
            done.record()
            self._flight.append((frame, done))
        frame, done = self._flight[0]
        done.synchronize()
        self._free.append(self._flight.popleft())
        return frame.tolist()

    def step(self):
        """Return one sweep in order. Lookahead can delay new submissions."""
        self._check()
        if not self.owners:
            return []
        event = self._read_frame()
        count = event[0]
        if not 0 <= count <= self.batch:
            raise RuntimeError("invalid event count")
        out = []
        for j in range(count):
            slot, step, token, depth, reason = event[1 + 5 * j : 6 + 5 * j]
            name, expected, limit = self.owners[slot]
            stop = 2 if self.stop_eos and token in (128001, 128008, 128009) else int(step + 1 == limit)
            if self.exits and depth not in self.exits:
                raise RuntimeError("unexpected discrete depth")
            if step != expected or not 1 <= depth <= 16 or reason != stop or not 0 <= token < 128256:
                raise RuntimeError("out of order output or invalid terminal event")
            out.append(Output(name, step, token, depth, (None, "length", "eos")[reason]))
            if reason:
                del self.owners[slot]
                self.names.remove(name)
            else:
                self.owners[slot] = (name, step + 1, limit)
        if not self.owners:
            # All final events have been delivered. Only idle sweeps remain.
            self._drain()
        return out

    @property
    def pending(self):
        return len(self.owners)


def shared_prefix_tokens(positions, table):
    """Count complete 32-token tiles common to every validated prompt."""
    if not positions:
        return 0
    pages = min(positions) // 16
    for i in range(pages):
        if any(row[i] != table[0][i] for row in table[1:]):
            pages = i
            break
    # Preserve the original softmax tile boundaries in the private suffix.
    return pages // 2 * 32


def validate_pages(positions, table, steps, page_count):
    """Check every readable page and exclude aliases to future write slots."""
    immutable = set()
    writable = set()
    if len(positions) != len(table) or steps <= 0:
        raise ValueError("Invalid number of page table rows or decode steps")
    for position, blocks in zip(positions, table):
        end = position + steps
        if not 1 <= position or end > 1024 or len(blocks) * 16 < end:
            raise ValueError("Request exceeds the reserved context")
        for index, page in enumerate(blocks[: (end + 15) // 16]):
            if not 0 < page < page_count:
                raise ValueError("Page 0 is reserved and every page must be allocated")
            if index < position // 16:
                if page in writable:
                    raise ValueError("Prompt reads a writable page")
                immutable.add(page)
            else:
                if page in immutable or page in writable:
                    raise ValueError("Each writable page needs a unique owner")
                writable.add(page)
