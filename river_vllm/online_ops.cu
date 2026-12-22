// One ring per next BF16 layer (0..15), one final-result ring (16),
// and one ring per first W4A4 layer (17..31). All cursors live on the GPU.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
using H = __nv_bfloat16;
using V = uint4;
using L = int64_t;

struct State {
    int *ctrl, *head, *tail, *queue, *stamp, *gen, *depth, *chosen, *take, *table, *view, *len;
    L *pos, *slots, *input, *tokens, *time;
    V *x, *r, *hidden, *res;
    int *initial, *launch, *kinds, *born;
    L *arrival, *admitted;
    int *budget, *trace;
    float* threshold;
};
enum {
    P,
    B,
    LIMIT,
    MIN_H,
    MIN_L,
    WAIT,
    POLICY,
    TICK,
    FINISHED,
    N,
    NEW,
    ACTIVE,
    START,
    DEPTH,
    CARRIED,
    TOTAL,
    PEAK,
    TRANSITIONS,
    FLUSH,
    ADAPTIVE,
    LIVE,
    FIRST,
    SUBMIT,
    ISSUED,
    DRAIN,
    EMIT,
    KICK,
    RESERVE,
    MAX_LIVE,
    NEXT,
    STOP,
    EOS,
    // Only policy 15 uses these two words for host feedback. It never
    // records a legacy queue peak or switches policy while running.
    REFILL_GRACE = PEAK,
    REFILL_UNTIL = TRANSITIONS,
    // Only the dedicated loop graph uses these words.
    REPLAYS = EMIT,
    BURST_LEFT = KICK,
    ROUND_SLACK = RESERVE
};
__device__ inline bool continuous(int policy) {
    return policy == 17 || policy == 18 || policy == 24 || policy == 25;
}
__device__ inline bool pull(int policy) { return policy >= 21 && policy <= 23; }
__device__ inline bool refill(int policy) { return policy == 19 || policy == 20 || pull(policy); }
__device__ inline bool epoch(int policy) {
    return policy == 4 || policy == 5 || policy == 10 || policy == 12 || policy == 13 || policy == 15 ||
           refill(policy);
}
__device__ inline L clockns() {
    L result;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(result));
    return result;
}
__device__ inline int size(const State& s, int i) { return s.tail[i] - s.head[i]; }
__device__ inline int index(const State& s, int i, int t) { return i * s.ctrl[P] + t % s.ctrl[P]; }
__device__ inline int age(const State& s, int i) {
    if (!size(s, i)) return -1;
    int at = index(s, i, s.head[i]);
    bool absolute = i > 0 && (s.ctrl[POLICY] == 6 || s.ctrl[POLICY] == 7);
    return s.ctrl[TICK] - (absolute ? s.born[s.queue[at]] : s.stamp[at]);
}
// Age includes waiting for the first BF16 launch and follows the token
// across queues. A reused slot starts a new lifetime at admission.
__device__ inline L ready_time(const State& s, int i) {
    int row = s.queue[index(s, i, s.head[i])], step = s.gen[row];
    return step ? s.time[row * s.ctrl[LIMIT] + step - 1] : s.admitted[row];
}
__device__ inline void append(const State& s, int i, int off, int row) {
    int id = index(s, i, s.tail[i] + off);
    s.queue[id] = row;
    s.stamp[id] = s.ctrl[TICK];
}
__device__ inline int shape(int n, int b) {
    if (n == 0) return 5;
    if (n == b) return 0;
    if (n <= 16) return 1;
    if (b >= 256) {
        if (n <= 64) return 2;
        if (n <= 128) return 3;
        return n <= (b == 256 ? 192 : 256) ? 4 : 0;
    }
    if (n <= 32) return 2;
    if (b == 64) return n <= 48 ? 3 : 0;
    return n <= 64 ? 3 : n <= 96 ? 4 : 0;
}
// A release time is relative to the first graph replay, in device nanoseconds.
// A prompt owns its immutable input and private writable suffix for the whole test.
__device__ __forceinline__ void receive(State* state, int check_trunk, cudaGraphConditionalHandle trunk) {
    State s = *state;
    int* c = s.ctrl;
    if (c[MAX_LIVE] == 0) {
        if (!threadIdx.x && check_trunk) cudaGraphSetConditional(trunk, 1);
        return;
    }
    int next = c[NEXT], live = next - c[FINISHED], room = c[MAX_LIVE] - live;
    L* zero = s.time + c[P] * c[LIMIT];
    __shared__ L now;
    __shared__ int count;
    if (threadIdx.x == 0) {
        now = clockns();
        if (c[TICK] == 0) *zero = now;
        if (c[LIVE]) {
            // Live ingress uses a bounded descriptor ring. The host publishes
            // the tail only after copying the slot ID and output budget.
            s.launch[0] = 0;
            count = min(c[FIRST] - next, room);
        } else {
            int lo = next, hi = min(next + room, c[P]);
            while (lo < hi) {
                int mid = (lo + hi) / 2;
                if (s.arrival[mid] <= now - *zero)
                    lo = mid + 1;
                else
                    hi = mid;
            }
            count = lo - next;
        }
    }
    __syncthreads();
    for (int j = threadIdx.x; j < count; j += blockDim.x) {
        int id = next + j;
        if (c[LIVE]) {
            L spec = s.arrival[id % c[P]];
            id = (int)spec;
            s.gen[id] = 0;
            s.kinds[id] = 0;
            s.budget[id] = (int)(spec >> 32);
        }
        append(s, 0, j, id);
        s.admitted[id] = now;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        s.tail[0] += count;
        c[NEXT] += count;
        // Switch only when all active rows are in the input FIFO. Hysteresis
        // prevents an arrival or a single EOS from toggling the policy twice.
        if (c[ADAPTIVE]) {
            int active = c[NEXT] - c[FINISHED];
            if (size(s, 0) == active) {
                if (c[POLICY] == 11 && active >= 4 * c[B]) {
                    c[STOP] = c[ISSUED] = c[TOTAL];
                    c[POLICY] = 13;
                    c[TRANSITIONS]++;
                } else if (c[POLICY] == 13 && active < 3 * c[B]) {
                    c[POLICY] = 11;
                    c[TRANSITIONS]++;
                }
            }
        }
        if (check_trunk) {
            // DRAIN survives the previous sweep only if it issued the final
            // input AND every BF16 queue emptied. Arrivals wait behind STOP.
            // Keep the same tick numbering and FIFO as a no-op trunk sweep.
            bool low_only = c[DRAIN] && c[TOTAL] < c[STOP] &&
                            (c[POLICY] == 12 || c[POLICY] == 13 ||
                             c[POLICY] == 15 || refill(c[POLICY]));
            // A completion near the end of an aligned round can leave
            // B-1 ready rows behind the cutoff. Let already submitted
            // sweeps retire before rounding down the next input cohort.
            bool feedback = c[LIVE] && c[POLICY] == 15 && c[REFILL_GRACE] &&
                            c[TOTAL] == c[STOP] && c[TICK] < c[REFILL_UNTIL] &&
                            c[NEXT] - c[FINISHED] < c[MAX_LIVE] && size(s, 0) % c[B];
            if (low_only || feedback) {
                ++c[TICK];
                c[CARRIED] = 0;
            }
            cudaGraphSetConditional(trunk, !(low_only || feedback));
        }
    }
    // Pair at most two adjacent batches once a wave is closing. A displaced
    // token is pinned on its next visit. Use user budgets, never future EOS.
    if (c[START] == 0) return;
    __syncthreads();
    int b = c[B], k = size(s, 0);
    if (c[START] > 128) {
        // Compare ready rows in disjoint stripes. Prefer a longer remaining
        // budget until an aged row needs service. Only known budgets and
        // timestamps are visible, including for live, reusable prompt slots.
        if (epoch(c[POLICY]) && c[STOP] != c[TOTAL])
            k = min(k, c[STOP] - c[ISSUED]);
        if (k <= b) return;
        int span = max(1, (c[NEXT] - c[FINISHED] + b - 1) / b);
        int grace = (span * (c[START] - 128) + 99) / 100;
        for (int j = threadIdx.x; j < b && j + b < k; j += blockDim.x) {
            int target = index(s, 0, s.head[0] + j);
            int win = target, best = -1;
            for (int row = j; row < k; row += b) {
                int at = index(s, 0, s.head[0] + row);
                int id = s.queue[at], left = s.budget[id] - s.gen[id];
                int age = c[TICK] - s.stamp[at];
                int rank = age >= grace ? 128 + age : left;
                if (rank > best) {
                    win = at;
                    best = rank;
                }
            }
            if (win != target) {
                int old = s.queue[target], stamp = s.stamp[target];
                s.queue[target] = s.queue[win];
                s.stamp[target] = s.stamp[win];
                s.queue[win] = old;
                s.stamp[win] = stamp;
            }
        }
        return;
    }
    if (c[START] > 0 && c[NEXT] < c[P]) return;
    if (epoch(c[POLICY]) && c[STOP] != c[TOTAL]) k = min(k, c[STOP] - c[ISSUED]);
    for (int j = threadIdx.x; j < b && j + b < k; j += blockDim.x) {
        int a = index(s, 0, s.head[0] + j), z = index(s, 0, s.head[0] + b + j);
        int u = s.queue[a], v = s.queue[z];
        int left = s.budget[u] - s.gen[u], right = s.budget[v] - s.gen[v];
        if (s.kinds[u] != s.gen[u] + 1 && right - left >= abs(c[START])) {
            int time = s.stamp[a];
            s.stamp[a] = s.stamp[z];
            s.stamp[z] = time;
            s.queue[a] = v;
            s.queue[z] = u;
            s.kinds[u] = s.gen[u] + 1;
        }
    }
}

__device__ __forceinline__ void route(State* state, int i, const H* scores) {
    State s = *state;
    int *c = s.ctrl, n = c[N], lane = threadIdx.x;
    int passed = 0;
    // The batch count must stay invariant until all lanes finish publishing.
    if (i < 16) {
        for (int j = lane; j < (n + 31) / 32 * 32; j += 32) {
            bool hit = j < n && i < 15 && __bfloat162float(scores[j]) > s.threshold[0];
            unsigned bits = __ballot_sync(0xffffffff, hit);
            int rank = passed + __popc(bits & ((1u << lane) - 1));
            if (j < n) {
                int id = s.chosen[j], d = i + 1;
                if (hit || d == 16) s.depth[id * c[LIMIT] + s.gen[id]] = d;
                append(s, hit ? d + 16 : d, hit ? rank : j - rank, id);
            }
            passed += __popc(bits);
        }
    }
    __syncwarp();
    if (!lane) {
        s.head[i] += c[NEW];
        if (i < 16) {
            s.tail[i + 1] += n - passed;
            if (passed) s.tail[i + 17] += passed;
        } else
            c[ACTIVE] = n;
    }
}

// Arms 0..14 are full queues starting at each possible W4A4 layer.
// Partial, mixed-depth and BF16-only groups share one general path.
enum TailArm { Grouped = 15, FullTrunk, PartialTrunk, Idle };

// One lane per start depth, with the BF16-only row group in lane 15.
// Use prefix intervals in the depth-sorted list. A block chosen by age
// can start in a queue, but rows within that queue still advance FIFO.
__device__ __forceinline__ void by_depth(State s, cudaGraphConditionalHandle h) {
    int lane = threadIdx.x;
    if (lane >= 16) return;
    constexpr unsigned mask = 0xffffu;
    int* c = s.ctrl;
    int b = c[B], q = lane < 15 ? lane + 17 : 16;
    bool demand = continuous(c[POLICY]);
    bool rolling = refill(c[POLICY]);
    bool draining = c[DRAIN] || demand || rolling;
    bool ordered = c[POLICY] == 15 || ((c[POLICY] == 20 || pull(c[POLICY])) && c[DRAIN]);
    int count = size(s, q), take;
    int coalesce = -1;
    if (!draining) {
        unsigned full = __ballot_sync(mask, lane < 15 && count >= b);
        if (ordered || !full) {
            if (!lane) {
                c[N] = c[NEW] = 0;
                cudaGraphSetConditional(h, Idle);
            }
            return;
        }
        take = lane == __ffs(full) - 1 ? b : 0;
    } else {
        int end = count;
        #pragma unroll
        for (int step = 1; step < 16; step *= 2) {
            int v = __shfl_up_sync(mask, end, step);
            if (lane >= step) end += v;
        }
        int first = 0;
        if (rolling) {
            int pending = __shfl_sync(mask, end, 15);
            if (!lane) c[RESERVE] = max(0, pending - b);
            if (!c[DRAIN]) {
                unsigned full = __ballot_sync(mask, count >= b);
                int winner = max(0, __ffs(full) - 1);
                int exact = __shfl_sync(mask, end - count, winner);
                // Before closing a round, try returning a complete group
                // from the downstream queues to refill the input FIFO.
                if (full)
                    first = exact;
                else if (size(s, 0) < b && pending >= b)
                    first = pending - b;
                else
                    first = pending;
            }
        }
        if (ordered || demand) {
            int tick = count ? s.born[s.queue[index(s, q, s.head[q])]] : c[TICK]+1;
            int oldest = __reduce_min_sync(mask, tick);
            int owner = __ffs(__ballot_sync(mask, tick == oldest)) - 1;
            first = (__shfl_sync(mask, end - count, owner) / b) * b;
            if (demand) {
                // Leave the shallow, rare exits resident when there is room.
                // Promote the oldest head before it can be starved by a hot queue.
                int pending = __shfl_sync(mask, end, 15);
                unsigned full = __ballot_sync(mask, count >= b);
                int last = max(0, pending - b);
                int winner = max(0, __ffs(full) - 1);
                int exact = __shfl_sync(mask, end - count, winner);
                bool due = c[TICK] - oldest >= c[DEPTH];
                // A dominant exit depth can continuously replenish itself.
                // Keep the rare starts waiting only up to the same age
                // budget, then fold both sides into ONE group. Do not let
                // an unrelated deep start displace another overdue group.
                if (c[POLICY] >= 24 && due && full && pending - __shfl_sync(mask, count, winner) <= b/2)
                    coalesce = winner;
                if (pending < min(b, (c[MAX_LIVE] ? c[NEXT] : c[P]) - c[FINISHED]) ||
                    (!c[FLUSH] && !full && (c[POLICY] >= 24 || pending < 2 * b) && !due))
                    first = pending;  // no output yet
                else
                    first = due ? min(first, last) : full ? exact : last;
            }
        }
        take = max(0, min(first + b, end) - max(first, end - count));
        if (coalesce >= 0) {
            int rest = __shfl_sync(mask, end, 15) - __shfl_sync(mask, count, coalesce);
            take = lane == coalesce ? b - rest : count;
        }
    }
    int prefix = take;
    #pragma unroll
    for (int step = 1; step < 16; step *= 2) {
        int v = __shfl_up_sync(mask, prefix, step);
        if (lane >= step) prefix += v;
    }
    s.take[lane] = prefix;
    s.take[q] = take;
    if (q != 16) s.head[q] += take;
    int single = __ffs(__ballot_sync(mask, take == b)) - 1;
    int total = __shfl_sync(mask, prefix, 15);
    int final_rows = __shfl_sync(mask, take, 15);
    if (!lane) {
        int path = single >= 0 ? single : Grouped;
        c[N] = total;
        c[NEW] = final_rows;
        c[CARRIED] += total;
        cudaGraphSetConditional(h, total ? path : Idle);
    }
}

__global__ void admit(State* state, int check_trunk, cudaGraphConditionalHandle trunk) {
    receive(state, check_trunk, trunk);
}

// Aligned rounds never consume a result group until all BF16 work is
// complete. One switch selects either a trunk scan or a ready tail. The
// first tail occupies its own replay instead of following the last trunk.
__global__ void aligned(State* state, cudaGraphConditionalHandle root,
                        const cudaGraphConditionalHandle* arms, int loop) {
    receive(state, 0, root);
    __syncthreads();
    if (threadIdx.x >= 32) return;
    State s = *state;
    int* c = s.ctrl;
    int b = c[B], k = size(s, 0);
    bool release = c[DRAIN] && c[TOTAL] < c[STOP];
    bool idle = c[TOTAL] == c[STOP] &&
                (!k || (c[LIVE] && c[REFILL_GRACE] && c[TICK] < c[REFILL_UNTIL] &&
                        c[NEXT] - c[FINISHED] < c[MAX_LIVE] && k % b));
    if (!threadIdx.x) {
        ++c[TICK];
        if (loop) ++c[REPLAYS];
        c[CARRIED] = 0;
        if (c[TICK] == 1 && !c[MAX_LIVE]) s.time[c[P] * c[LIMIT]] = clockns();
    }
    __syncwarp();
    if (release) {
        by_depth(s, root);
        return;
    }
    if (threadIdx.x) return;
    if (idle) {
        c[N] = c[NEW] = 0;
        cudaGraphSetConditional(root, Idle);
        return;
    }
    if (c[TOTAL] == c[STOP]) {
        // When only a few rows are missing, postponing almost an
        // entire group can double their time to the next output.
        int rest = k % b;
        int deferred = (k >= b && b - rest > c[ROUND_SLACK]) ? rest : 0;
        c[STOP] += k - deferred;
    }
    int n = min(b, c[STOP] - c[ISSUED]);
    c[ISSUED] += n;
    c[DRAIN] = c[ISSUED] == c[STOP];
    c[N] = c[NEW] = n;
    if (n != b) {
        cudaGraphSetConditional(arms[loop], shape(n, b));
    } else if (loop) {
        // Outstanding admissions can only join the next round. Bound
        // the interval before the host can submit more work. Budget
        // ranking depends on every admission, so always recheck it.
        c[BURST_LEFT] = c[START] ? 0 : (c[LIVE] || c[NEXT] < c[P] ? 3 : 7);
        cudaGraphSetConditional(arms[0], 1);
    }
    cudaGraphSetConditional(root, n == b ? FullTrunk : PartialTrunk);
}

// Continue through consecutive full input groups only. Never consume
// newly returned tokens or emit two result frames from the same replay.
__global__ void repeat_input(State* state, cudaGraphConditionalHandle loop) {
    int* c = state->ctrl;
    int b = c[B];
    bool again = c[BURST_LEFT] > 0 && c[STOP] - c[ISSUED] >= b;
    if (again) {
        --c[BURST_LEFT];
        ++c[TICK];
        c[ISSUED] += b;
        c[DRAIN] = c[ISSUED] == c[STOP];
        c[N] = c[NEW] = b;
    }
    cudaGraphSetConditional(loop, again);
}

// For full groups with no backlog, first check if every
// request stays BF16. Skip both the enqueue and the matching dequeue.
// NEW counts physical queue entries, so zero is essential on this path.
__global__ void advance_aligned(State* state, int i, cudaGraphConditionalHandle h, const H* scores) {
    State s = *state;
    int *c = s.ctrl, b = c[B], lane = threadIdx.x;
    int prev = c[N];
    if (prev) {
        if (prev == b && !size(s, i)) {
            bool exit = false;
            for (int j = lane; j < b; j += 32)
                exit |= __bfloat162float(scores[j]) > s.threshold[0];
            if (!__any_sync(0xffffffff, exit)) {
                if (!lane) {
                    s.head[i - 1] += c[NEW];
                    c[NEW] = 0;
                    cudaGraphSetConditional(h, 6);
                }
                return;
            }
        }
        route(state, i - 1, scores);
        __syncwarp();
    }
    if (lane) return;
    int k = size(s, i);
    int n = (k >= b || c[DRAIN]) ? min(k, b) : 0;
    if (n < k) c[DRAIN] = 0;
    c[N] = c[NEW] = n;
    cudaGraphSetConditional(h, n ? shape(n, b) : 7);
}

__global__ void plan(State* state, int job, cudaGraphConditionalHandle h,
                     const void* scores) {
    State s = *state;
    int *c = s.ctrl, b = c[B], tick = c[TICK], i = job;
    if (job == 32 && (c[POLICY] == 12 || c[POLICY] == 13 || c[POLICY] == 15 ||
                      continuous(c[POLICY]) || refill(c[POLICY]))) {
        by_depth(s, h);
        return;
    }
    // The preceding arm leaves its scores in one persistent vector. Publish
    // its decisions here, once, unless downstream already routed them.
    if (job > 0 && job < 16) {
        if (c[N]) route(state, job - 1, static_cast<const H*>(scores));
        __syncwarp();
    }
    if (threadIdx.x) return;
    if (job == 0 || job == -2) {
        ++tick;
        c[TICK] = tick;
        c[ACTIVE] = 0;
        if (tick == 1 && !c[MAX_LIVE]) s.time[c[P] * c[LIMIT]] = clockns();
        int active = c[MAX_LIVE] ? c[NEXT] - c[FINISHED] : c[P] - c[FINISHED];
        c[FLUSH] = (active <= b) || (tick > 1 && c[CARRIED] == 0);
        c[KICK] = -1;
        if (continuous(c[POLICY])) {
            c[ACTIVE] = active;
            c[FLUSH] = size(s, 0) < b;
            c[DEPTH] = max(1, ((active + b - 1) / b * c[WAIT] + 99) / 100);
        } else if (c[POLICY] == 11 || c[POLICY] == 14) {
            // Reserve a complete output group before processing any undersized
            // high-precision queue. If the input is short, the rows already
            // downstream may be enough to complete it without further issues.
            int span = (active + b - 1) / b;
            int patience = c[ADAPTIVE] ? 80 : c[WAIT];
            c[DEPTH] = max(1, (span * patience + 99) / 100);
            int low = 0;
            for (int j = 16; j < 32; j++) low += size(s, j);
            c[RESERVE] = (size(s, 0) < b && low < b && active - size(s, 0) < b);
            c[FLUSH] = active <= b || (size(s, 0) < b && low < b);
            if (c[ADAPTIVE] && active >= 4 * b) c[FLUSH] = 1;
        } else if (c[POLICY] == 8 || c[POLICY] == 9) {
            // Allow waiting proportional to the current live set. Never flush
            // everything just because a single queue ran dry.
            int span = (active + b - 1) / b;
            c[DEPTH] = max(1, (span * c[WAIT] + 99) / 100);
            if (c[FLUSH] && active > b) {
                int best = -1, oldest = -1;
                for (int j = 0; j < 32; j++) {
                    if (!size(s, j)) continue;
                    int age = j ? tick - s.born[s.queue[index(s, j, s.head[j])]]
                                : tick - s.stamp[index(s, 0, s.head[0])];
                    if (age >= oldest) {
                        oldest = age;
                        best = min(j, 16);
                    }
                }
                c[KICK] = best;
                c[FLUSH] = 0;
            }
        }
        c[CARRIED] = 0;
        c[EMIT] = 1;
    }
    int n = 0, enter = 0;
    if (job == -2) {
        int used = min(b, size(s, 0));
        c[N] = used;
        c[NEW] = used;
        c[ACTIVE] = 0;
        if (h) cudaGraphSetConditional(h, shape(used, b));
        return;
    } else if (job < 16) {
        int k = size(s, i);
        int minrows = i == 0 ? c[SUBMIT] : c[MIN_H];

        int policy = c[POLICY];
        if (epoch(policy)) {
            // Snapshot exactly one generation per eligible request. Newly arriving
            // prompts and returning tokens queue behind this snapshot in FIFO order.
            if (!i) {
                if (c[TOTAL] == c[STOP]) {
                    int quantum = policy == 5 ? min(k, b * c[WAIT]) : k;
                    // Round down the snapshot and carry the remainder to the
                    // head of the next round. Never postpone a lone partial batch.
                    if ((policy == 10 || policy == 12 || policy == 15) && k >= b) quantum = (k / b) * b;
                    if ((policy == 13 || refill(policy)) && k >= b)
                        quantum = max(k / b, k * c[WAIT] / (100 * b)) * b;
                    c[STOP] += quantum;
                }
                // A rolling round can borrow already returned tokens. If the
                // ready FIFO dries up, seal it immediately and drain all layers.
                bool short_input = k < b && c[ISSUED] > c[TOTAL];
                bool reuse = short_input && refill(policy) &&
                             (pull(policy) ? c[ISSUED] - c[TOTAL] >= b : c[RESERVE] >= b);
                if (short_input && (policy == 13 || refill(policy)) && !reuse) c[STOP] = c[ISSUED];
                n = reuse ? 0 : min(k, min(c[SUBMIT], c[STOP] - c[ISSUED]));
                c[ISSUED] += n;
                if (pull(policy)) {
                    // A short final issue must not wait for an impossible full group.
                    if (n && n < b) c[STOP] = c[ISSUED];
                    c[ACTIVE] = c[ISSUED] - c[TOTAL];
                    c[FLUSH] = k - n < b;
                }
                c[DRAIN] = (c[ISSUED] == c[STOP]);
            } else if (pull(policy)) {
                // At this point ACTIVE counts issued, unfinished rows at
                // layer i or later, including completed BF16-only rows.
                // Remove leftovers once, leaving the selected rows to move
                // forward through route(). Do not seal the entire round
                // when the input FIFO is short.
                int later = c[ACTIVE] - k;
                int target = policy == 22 ? b + b / 2 : b;
                bool needed = c[FLUSH] && later < target;
                bool dense = policy == 23 && c[FLUSH] && k * 8 >= b * 7;
                if (k >= b || needed || dense || c[DRAIN]) n = min(k, b);
                c[ACTIVE] = later + n;
                if (n < k) c[DRAIN] = 0;
            } else {
                if (k >= minrows || c[DRAIN]) n = min(k, b);
                if (n < k) c[DRAIN] = 0;
            }
        } else if (continuous(policy)) {
            // ACTIVE counts all tokens at this or a later stage. Unissued
            // leftovers are excluded exactly once. When the input runs short,
            // only advance partial stages needed to complete the next output.
            int later = c[ACTIVE] - k;
            int target = i && policy == 18 ? b + b / 2 : b;
            bool due = i && k && k < b &&
                       tick - s.born[s.queue[index(s, i, s.head[i])]] >= c[DEPTH];
            if (!i && c[POLICY] >= 24) {
                // Do not pay for a short first layer if the in-flight
                // requests can still supply a full completion batch.
                if (k >= b || later < b) n = min(k, b);
                c[FLUSH] = k - n < b;
            } else if (k >= b || due || (c[FLUSH] && later < target) ||
                       (c[POLICY] == 25 && c[FLUSH] && k * 8 >= b * 7)) {
                n = min(k, b);
            }
            c[ACTIVE] = later + n;
        } else if (policy == 11 || policy == 14) {
            bool due = false;
            if (k && k < b) {
                if (policy == 14) {
                    due = clockns() - ready_time(s, i) >= L(c[WAIT]) * 1000000;
                } else {
                    int waited = i ? tick - s.born[s.queue[index(s, i, s.head[i])]] : age(s, 0);
                    due = waited >= c[DEPTH];
                }
            }
            if (k >= b || due || (i ? c[FLUSH] : c[RESERVE])) n = min(k, b);
            // During a transition, finish outstanding work before admitting
            // fresh rows to the trunk. No token can belong to both policies.
            if (c[ADAPTIVE] && i == 0 && c[NEXT] - c[FINISHED] >= 4 * b) n = 0;
        } else if (policy == 8 || policy == 9) {
            bool due = false;
            if (k && k < b) {
                int at = index(s, i, s.head[i]);
                int wait = i ? tick - s.born[s.queue[at]] : tick - s.stamp[at];
                due = wait >= (i ? c[DEPTH] : max(1, c[DEPTH] / 3));
            }
            if (k >= b || due || c[FLUSH] || c[KICK] == i) n = min(k, b);
        } else if (policy == 6 || policy == 7) {
            // All layers charge time against the token's original issue tick.
            // A deadline passed upstream is preserved when entering the next layer.
            int live = c[NEXT] - c[FINISHED];
            int deadline = max(1, ((live + b - 1) / b * c[WAIT] + 99) / 100);
            c[DEPTH] = deadline;
            bool due = k && (i == 0 || tick - s.born[s.queue[index(s, i, s.head[i])]] >= deadline);
            if (k >= minrows || due || c[FLUSH]) n = min(k, b);
        } else if (k >= minrows || c[KICK] == i || c[FLUSH] || age(s, i) >= c[WAIT])
            n = min(k, i ? b : c[SUBMIT]);
        enter = n;
    } else if (job == 32) {  // reserve one homogeneous tail. Leave the rest resident.
        int sum = 0, oldest = -1, old = -1, maxq = 0, winner = 0;
        for (int j = 17; j <= 31; j++) {
            s.take[j] = 0;
            int count = size(s, j);
            sum += count;
            int a = age(s, j);
            if (a > oldest) {
                oldest = a;
                old = j;
            }
            if (count > maxq) {
                maxq = count;
                winner = j;
            }
        }
        int pending = sum + size(s, 16);
        c[PEAK] = max(c[PEAK], sum);
        bool forced = oldest >= c[WAIT] || c[FLUSH] || size(s, 16) > 0;
        int need = c[MIN_L];
        int mode = c[POLICY];
        int remaining = b;
        if (mode >= 4) {
            if (epoch(mode)) {
                forced = c[DRAIN];
            } else if (mode == 14) {
                // Time-based promotion. Read the true head timestamps after
                // high-stage routing; a due token can join this very output.
                L now = clockns(), earliest = now;
                old = -1;
                for (int j = 16; j < 32; j++) {
                    if (!size(s, j)) continue;
                    L stamp = ready_time(s, j);
                    if (stamp < earliest) {
                        old = j;
                        earliest = stamp;
                    }
                }
                bool due = old >= 0 && now - earliest >= L(c[WAIT]) * 1000000;
                forced = c[FLUSH] || due || size(s, 16) >= b;
                if (forced && size(s, 16)) {
                    // Always leave room for a due low-precision head.
                    int reserve = old > 16 && due ? 1 : 0;
                    remaining -= min(b - reserve, size(s, 16));
                }
            } else if (mode == 8 || mode == 9 || mode == 11) {
                // Large queues wait for a full vocabulary projection. If a
                // token is approaching its bound preserve its original age.
                oldest = -1;
                old = -1;
                for (int j = 17; j < 32; j++) {
                    if (!size(s, j)) continue;
                    int a = tick - s.born[s.queue[index(s, j, s.head[j])]];
                    if (a > oldest) {
                        oldest = a;
                        old = j;
                    }
                }
                int final_age = size(s, 16) ? tick - s.born[s.queue[index(s, 16, s.head[16])]] : -1;
                int due_age = max(oldest, final_age);
                bool due = due_age >= c[DEPTH];
                bool urgent = due_age >= c[DEPTH] + max(1, c[DEPTH] / 4);
                bool emit = urgent || c[FLUSH] || c[KICK] == 16 || pending >= b;
                if (mode == 11) {
                    // Avoid an expensive partial vocabulary projection. A due
                    // token gets priority in the next full group; allow a partial
                    // if the live population falls short or a full sweep stalls.
                    emit = pending >= b || c[FLUSH] || due_age >= 2 * c[DEPTH];
                }
                if (mode == 9 && !due && c[KICK] < 0 && !c[FLUSH] && pending < 2 * b && maxq < b &&
                    size(s, 16) < b)
                    emit = false;
                if (!emit) {
                    need = c[P] + 1;
                    c[EMIT] = 0;
                }
                forced = emit && (due || c[KICK] == 16 || c[FLUSH]);
                if (emit && (final_age >= c[DEPTH] || size(s, 16) >= b || c[KICK] == 16))
                    remaining -= min(b, size(s, 16));
            } else if (mode == 6 || mode == 7) {
                old = -1;
                oldest = -1;
                for (int j = 17; j < 32; j++) {
                    if (!size(s, j)) continue;
                    int a = tick - s.born[s.queue[index(s, j, s.head[j])]];
                    if (a > oldest) {
                        oldest = a;
                        old = j;
                    }
                }
                forced = c[FLUSH] || oldest >= c[DEPTH] || size(s, 16) >= b;
                if (size(s, 16)) forced |= tick - s.born[s.queue[index(s, 16, s.head[16])]] >= c[DEPTH];
                if (forced && size(s, 16)) remaining -= min(b, size(s, 16));
            } else
                forced = oldest >= c[WAIT] || c[FLUSH] || c[KICK] == 16;
            if (!forced && pending < need) c[EMIT] = 0;
            if (mode == 7 && old != -1) winner = old;
            mode = (mode == 7 ? 1 : 3);
        }
        if (mode == 2) {  // exact exit depth
            if (maxq >= need || forced) {
                int j = forced && old != -1 ? old : winner;
                if (j) s.take[j] = min(size(s, j), remaining);
            }
        } else if (pending >= need || forced) {
            int pivot = forced ? old : (mode == 0 ? 17 : winner);
            if (mode == 3 && !forced) {
                // Prefer the shortest span containing a full cohort.
                // Two pointers find the same leftmost shortest interval in
                // linear time. Removing a nonnegative count cannot move the
                // minimum feasible right endpoint to the left.
                int span = 32, right = 17, k = 0;
                for (int j = 17; j < 32; j++) {
                    while (k < b && right < 32) {
                        k += size(s, right);
                        right++;
                    }
                    if (k < b) break;
                    if (right - j < span) {
                        span = right - j;
                        pivot = j;
                    }
                    if (span == 1) break;
                    k -= size(s, j);
                }
            }
            if (pivot < 17) pivot = 17;
            for (int j = pivot; j < 32 && remaining; j++) {
                int m = min(remaining, size(s, j));
                s.take[j] = m;
                remaining -= m;
            }
            for (int j = pivot - 1; j >= 17 && remaining; j--) {
                int m = min(remaining, size(s, j));
                s.take[j] = m;
                remaining -= m;
            }
        }
        // All starts are known. Publish all W4A4 switches from a single node.
        // The low half of take[] is scratch for the running active counts.
        int count = 0;
        int path = Grouped;
        for (int slot = 0; slot < 16; slot++) {
            int j = slot < 15 ? slot + 17 : 16;
            if (j == 16)
                s.take[j] = c[EMIT] ? min(b - count, size(s, 16)) : 0;
            else
                s.head[j] += s.take[j];  // the data remain resident until the next tick
            count += s.take[j];
            s.take[slot] = count;
            c[CARRIED] += count;
            // A complete low-precision cohort can bypass all per-layer switches.
            if (s.take[j] == b) path = slot;
        }
        cudaGraphSetConditional(h, count ? path : Idle);
        c[N] = count;
        c[NEW] = s.take[16];
        return;
    }
    c[N] = n;
    c[NEW] = enter;
    c[CARRIED] += n;
    cudaGraphSetConditional(h, shape(n, b));
}
__global__ void switches(State* state, const cudaGraphConditionalHandle* arms, int first) {
    State s = *state;
    int slot = threadIdx.x;
    int n = s.take[first + slot];
    cudaGraphSetConditional(arms[slot], shape(n, s.ctrl[B]));
}
__global__ void downstream(State* state, int start, cudaGraphConditionalHandle h, const H* scores) {
    State s = *state;
    if (s.ctrl[N]) route(state, start - 1, scores);
    __syncwarp();
    int* c = s.ctrl;
    bool packed = epoch(c[POLICY]) && !c[DRAIN] && !(pull(c[POLICY]) && c[FLUSH]);
    int i = threadIdx.x + start;
    bool work = i < 16 && size(s, i) >= (packed ? c[B] : 1);
    if (work && continuous(c[POLICY]) && !c[FLUSH] && size(s, i) < c[B]) {
        work = c[TICK] - s.born[s.queue[index(s, i, s.head[i])]] >= c[DEPTH];
    }
    unsigned bits = __ballot_sync(0xffffffff, work);
    if (!threadIdx.x) {
        c[N] = 0;  // Do not publish the preceding gate a second time.
        cudaGraphSetConditional(h, bits != 0);
    }
}
__global__ void load(State* state, int job, int cap) {
    State s = *state;
    int lane = threadIdx.x, j = blockIdx.x;
    int *c = s.ctrl, n = job > 16 ? s.take[job - 17] : c[N];
    int start = n - (job > 16 ? s.take[job] : c[NEW]);
    if (j < start) return;
    if (j >= n) {
        if (lane == 0) {
            s.slots[j] = -1;
            s.pos[j] = 0;
            s.len[j] = 0;
            s.input[j] = 0;
            s.chosen[j] = -1;
        }
        return;
    }
    int ix = index(s, job, s.head[job] - (job > 16 ? s.take[job] : 0) + j - start), id = s.queue[ix],
        step = s.gen[id];
    if (lane == 0) {
        int pos = s.initial[id] + step;
        s.chosen[j] = id;
        if (job == 0) {
            s.born[id] = c[TICK];
            if (c[MAX_LIVE]) s.trace[id * c[LIMIT] + step] = c[TICK];
        }
        s.input[j] = s.tokens[id * (c[LIMIT] + 1) + step];
        s.pos[j] = pos;
        s.len[j] = pos + 1;
        s.slots[j] = 16L * s.table[id * 64 + (pos / 16)] + pos % 16;
    }
    if (lane < 64) s.view[j * 64 + lane] = s.table[id * 64 + lane];
    if (job == 0) return;
    for (int off = lane; off < 256; off += blockDim.x) {
        s.x[j * 256 + off] = s.hidden[id * 256 + off];
        s.r[j * 256 + off] = s.res[id * 256 + off];
    }
}
__global__ void store(State* state, const V* x, const V* res) {
    State s = *state;
    int j = blockIdx.x;
    if (j >= s.ctrl[N]) return;
    int id = s.chosen[j];
    for (int k = threadIdx.x; k < 256; k += blockDim.x) {
        s.hidden[id * 256 + k] = x[j * 256 + k];
        s.res[id * 256 + k] = res[j * 256 + k];
    }
}
// A round scans full groups at the first cut, then consumes uniform
// continuations. Requests arriving during a round wait behind its snapshot.
// Carry fewer than B remaining rows to the next deeper queue. The final
// queue has a multiple of B because we only admitted whole groups.
__global__ void discrete_plan(State* state, cudaGraphConditionalHandle root,
                              const cudaGraphConditionalHandle* repeat, int queues) {
    receive(state, 0, root);
    __syncthreads();
    if (threadIdx.x >= 32) return;
    State s = *state;
    int *c = s.ctrl, b = c[B], lane = threadIdx.x, k = size(s, 0);
    if (!lane) {
        ++c[REPLAYS];
        if (++c[TICK] == 1 && !c[MAX_LIVE]) s.time[c[P] * c[LIMIT]] = clockns();
        if (c[TOTAL] == c[STOP] && k >= 2*b) c[STOP] += k / b * b;
    }
    __syncwarp();
    if (c[TOTAL] == c[STOP]) {
        // Small or empty FIFO. Advance the issue counter as well as TOTAL.
        if (!lane) {
            int n = min(b,k);
            c[ISSUED] += n;
            c[STOP] += n;
            c[N] = c[NEW] = n;
            cudaGraphSetConditional(root, queues + 1 + shape(n,b));
        }
        return;
    }
    if (c[ISSUED] < c[STOP]) {
        if (!lane) {
            c[N] = c[NEW] = b;
            c[ISSUED] += b;
            c[BURST_LEFT] = c[LIVE] ? 3 : 7;
            cudaGraphSetConditional(*repeat, 1);
            cudaGraphSetConditional(root, 0);
        }
        return;
    }
    int q = 1;
    for (; q < queues; ++q) {
        int left = size(s, q);
        if (left >= b) break;
        for (int j = lane; j < left; j += 32)
            append(s, q + 1, j, s.queue[index(s, q, s.head[q]+j)]);
        __syncwarp();
        if (!lane) {
            s.tail[q+1] += left;
            s.head[q] += left;
        }
        __syncwarp();
    }
    if (!lane) {
        c[N] = c[NEW] = b;
        cudaGraphSetConditional(root, q);
    }
}

__global__ void discrete_split(State* state, const H* scores, const float* middle) {
    State s = *state;
    int *c = s.ctrl, n = c[B], lane = threadIdx.x, passed = 0, medium = 0;
    for (int j = lane; j < (n+31)/32*32; j += 32) {
        float score = j < n ? __bfloat162float(scores[j]) : 0.f;
        bool hit = j < n && score > s.threshold[0];
        bool mid = middle && j < n && !hit && score > *middle;
        unsigned bits = __ballot_sync(0xffffffff, hit);
        unsigned mids = __ballot_sync(0xffffffff, mid);
        if (j < n) {
            unsigned before = (1u << lane) - 1;
            int first = passed + __popc(bits & before);
            int second = medium + __popc(mids & before);
            int queue = hit ? 1 : (mid || !middle ? 2 : 3);
            append(s, queue, hit ? first : (mid ? second : j-first-second), s.chosen[j]);
        }
        passed += __popc(bits);
        medium += __popc(mids);
    }
    __syncwarp();
    if (!lane) {
        s.head[0] += n;
        s.tail[1] += passed;
        s.tail[2] += middle ? medium : n - passed;
        if (middle) s.tail[3] += n - passed - medium;
    }
}

__global__ void output(State* state, const L* ids, const L* depth, int control) {
    State s = *state;
    int *c = s.ctrl, n = c[N], lane = threadIdx.x;
    int more = 0, count = c[LIMIT];
    L now = clockns();
    for (int j = lane; j < (n + 31) / 32 * 32; j += 32) {
        int id = j < n ? s.chosen[j] : 0;
        int step = s.gen[id];
        bool eos = j < n && c[EOS] && (ids[j] == 128001 || ids[j] == 128008 || ids[j] == 128009);
        bool cont = j < n && !eos && step + 1 < s.budget[id];
        unsigned mask = __ballot_sync(0xffffffff, cont);
        if (j < n) {
            int idx = id * count + step;
            if (control) s.depth[idx] = (int)depth[0];
            s.tokens[id * (count + 1) + step + 1] = ids[j];
            s.time[idx] = now;
            s.gen[id] = step + 1;
            if (c[LIVE]) {
                int* record = s.launch + 1 + 5 * j;
                record[0] = id;
                record[1] = step;
                record[2] = int(ids[j]);
                record[3] = s.depth[idx];
                record[4] = cont ? 0 : (eos ? 2 : 1);
            }
            s.trace[idx] = int((unsigned(c[TICK]) << 16) | (s.trace[idx] & 65535));
            if (cont) append(s, 0, more + __popc(mask & ((1u << lane) - 1)), id);
        }
        more += __popc(mask);
    }
    __syncwarp();
    if (!lane) {
        s.head[control ? control - 1 : 16] += c[NEW];
        s.tail[0] += more;
        if (c[LIVE]) {
            s.launch[0] = n;
            if (c[POLICY] == 15 && n > more && c[REFILL_GRACE])
                c[REFILL_UNTIL] = c[TICK] + c[REFILL_GRACE];
        }
        c[FINISHED] += n - more;
        c[TOTAL] += n;
    }
}

__global__ void finish_high(State* s, int i) {
    route(s, i, nullptr);
}

extern "C" int run(cudaStream_t stream, State* s, int op, int idx, int n, uint64_t handle, const void* x,
                   const void* y) {
    switch (op) {
        case 12:
            discrete_split<<<1, 32, 0, stream>>>(s, static_cast<const H*>(x), static_cast<const float*>(y));
            break;
        case 11:
            discrete_plan<<<1, 256, 0, stream>>>(s, handle, static_cast<const cudaGraphConditionalHandle*>(x), idx);
            break;
        case 10:
            repeat_input<<<1, 1, 0, stream>>>(s, handle);
            break;
        case 9:
            advance_aligned<<<1, 32, 0, stream>>>(s, idx, handle, static_cast<const H*>(x));
            break;
        case 8:
            aligned<<<1, 256, 0, stream>>>(s, handle, (const cudaGraphConditionalHandle*)x, idx);
            break;
        case 6:
            switches<<<1, n, 0, stream>>>(s, (const cudaGraphConditionalHandle*)x, idx);
            break;
        case 7:
            downstream<<<1, 32, 0, stream>>>(s, idx, handle, static_cast<const H*>(x));
            break;
        case 5:
            admit<<<1, 256, 0, stream>>>(s, idx, handle);
            break;
        case 0:
            plan<<<1, 32, 0, stream>>>(s, idx, handle, x);
            break;
        case 1:
            load<<<n, 128, 0, stream>>>(s, idx, n);
            break;
        case 2:
            store<<<n, 128, 0, stream>>>(s, (const V*)x, (const V*)y);
            break;
        case 3:
            finish_high<<<1, 32, 0, stream>>>(s, idx);
            break;
        case 4:
            output<<<1, 32, 0, stream>>>(s, (const L*)x, (const L*)y, idx);
            break;
    }
    return cudaGetLastError();
}
