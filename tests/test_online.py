import unittest
from types import SimpleNamespace
import numpy as np

from river_vllm.online import LiveDecode, shared_prefix_tokens, validate_pages


class Array(np.ndarray):
    def copy_(self, x, non_blocking=False):
        self[:] = x

    def zero_(self):
        self.fill(0)

    def new_tensor(self, data):
        return np.array(data)

    def view(self, shape):
        return np.asarray(self).reshape(shape)


def storage(n):
    return np.zeros(n, dtype=np.int64).view(Array)


def bank():
    stub = SimpleNamespace(
        pmax=128, steps=40, arrival=storage(128), ctrl=storage(32), launch=storage(321), tail=storage(32)
    )
    stub.capture = lambda *args: SimpleNamespace(replay=lambda: None)
    stub.reset = lambda *args: None
    return stub


class SessionTest(unittest.TestCase):
    def test_live_dispatch_options(self):
        for b in (16, 32, 64, 128):
            for policy in range(4, 29):
                with self.subTest(batch=b, policy=policy):
                    with LiveDecode(bank(), batch=b, policy=policy, wait=45) as session:
                        self.assertEqual(session.batch, b)
                        self.assertEqual(session.pending, 0)
        for params in [
            {"policy": 29}, {"policy": 4.0}, {"wait": 0}, {"wait": 2.5},
            {"batch": 48}, {"capacity": 129}, {"capacity": 127}, {"threshold": float("nan")},
            {"pipeline": 0}, {"pipeline": True}, {"pipeline": 9},
            {"align_refills": 1}, {"align_refills": True},
            {"align_refills": True, "mode": "common", "policy": 15},
            {"budget_wait": -1}, {"budget_wait": False}, {"budget_wait": 1001},
        ]:
            with self.subTest(options=params), self.assertRaises(ValueError):
                LiveDecode(bank(), **params)

    def test_separate_graph_only_for_dynamic_pool(self):
        for policy, label in [(15, "pool"), (26, "aligned"), (27, "retained"), (28, "burst")]:
            for mode in ("pool", "full", "common"):
                s, calls = bank(), []
                s.capture = lambda *args: calls.append(args)
                s.reset = lambda *args: calls.append(args)
                with LiveDecode(s, batch=64, threshold=.8, mode=mode, policy=policy):
                    self.assertEqual(calls[0], (label if mode == "pool" else mode, 64, .8))
                    self.assertEqual(calls[1][5], policy if mode == "pool" else 0)

    def test_retained_refill_requires_lookahead(self):
        for policy in (26, 27, 28):
            s = bank()
            s.ctrl[16] = 1
            with LiveDecode(s, batch=64, policy=policy, align_refills=True):
                self.assertEqual(s.ctrl[16], 0)
            with self.assertRaises(ValueError):
                LiveDecode(s, mode="full", policy=policy, align_refills=True)

    def test_no_refill_delay_without_lookahead(self):
        s = bank()
        s.ctrl[16] = 1
        with LiveDecode(s, batch=64, policy=15, align_refills=True):
            self.assertEqual(s.ctrl[16], 0)

    def test_round_slack_is_only_set_for_selected_sessions(self):
        for policy in (26, 27, 28):
            for margin in (0, 1, 8, 63):
                s = bank()
                with LiveDecode(s, batch=64, policy=policy, round_slack=margin):
                    self.assertEqual(s.ctrl[27], margin)
                    self.assertEqual(s.ctrl[28], s.pmax)
                    self.assertEqual(s.ctrl[16], 0)

    def test_reject_incompatible_round_slack(self):
        for margin in (-1, 64, True, 1.0):
            with self.assertRaises(ValueError):
                LiveDecode(bank(), batch=64, policy=28, round_slack=margin)
        for mode, policy in (("pool", 15), ("pool", 25), ("full", 28), ("common", 26)):
            with self.assertRaises(ValueError):
                LiveDecode(bank(), batch=64, mode=mode, policy=policy, round_slack=1)

    def test_budget_priority_applies_to_controls_and_pool(self):
        for mode in ("full", "common", "pool"):
            s = bank()
            with LiveDecode(s, mode=mode, batch=64, policy=23, budget_wait=150):
                self.assertEqual(s.ctrl[12], 278)

    def test_only_full_immutable_prompt_pages_may_be_shared(self):
        validate_pages([22, 30], [[1, 2, 3], [1, 4, 5]], 16, 6)
        for table in (
            [[1, 2, 3], [1, 2, 5]],
            [[1, 2, 3], [2, 4, 5]],
            [[1, 2, 3], [4, 1, 5]],
            [[1, 2, 3], [1, 4, 4]],
            [[1, 0, 3], [1, 4, 5]],
            [[1, 2, 6], [1, 4, 5]],
        ):
            with self.assertRaises(ValueError):
                validate_pages([22, 30], table, 16, 6)

    def test_reserve_full_pages_at_aligned_prompt_boundaries(self):
        validate_pages([16, 16], [[1, 2], [1, 3]], 16, 4)
        with self.assertRaises(ValueError):
            validate_pages([16, 16], [[1, 2], [1, 3]], 17, 4)

    def test_shared_prefix_stops_at_first_private_page_and_complete_tile(self):
        rows = [[5, 3, 2, 1, 7], [5, 3, 2, 1, 8], [5, 3, 2, 4, 9]]
        validate_pages([64, 64, 64], rows, 1, 10)
        self.assertEqual(shared_prefix_tokens([64, 64], rows[:2]), 64)
        self.assertEqual(shared_prefix_tokens([64] * 3, rows), 32)
        self.assertEqual(shared_prefix_tokens([31], rows[:1]), 0)
        self.assertEqual(shared_prefix_tokens([64, 64], [rows[0], [6, 3, 2, 1, 8]]), 0)

    def test_atomic_rejection(self):
        s = bank()
        with LiveDecode(s, batch=64) as q:
            for req in [
                [("a", 0, 3), ("b", 0, 3)],
                [("a", 0, 3), ("a", 1, 3)],
                [("a", 0, 2), ("b", 128, 1)],
                [("a", 1, 41)],
                [("b", 2, 0)],
            ]:
                with self.assertRaises(ValueError):
                    q.submit(req)
                self.assertEqual(q.pending, 0)
                self.assertEqual(s.ctrl[21], 0)
            with self.assertRaises(RuntimeError):
                LiveDecode(s, batch=64)
        with self.assertRaises(RuntimeError):
            q.step()

    def test_descriptor_publication_wraps_before_advancing_tail(self):
        s = bank()
        with LiveDecode(s, batch=64) as q:
            q.published = 127
            q.submit([("a", 42, 4), ("b", 7, 9)])
            self.assertEqual(s.ctrl[21], 129)
            self.assertEqual(s.arrival[127], (4 << 32) | 42)
            self.assertEqual(s.arrival[0], (9 << 32) | 7)
            q.close(discard=True)

    def test_finish_and_reuse(self):
        s = bank()
        with LiveDecode(s, batch=64) as q:
            self.assertEqual(q.step(), [])
            q.submit([("one", 4, 2), ("two", 3, 5)])
            s.launch[:11] = [2, 3, 0, 128009, 7, 2, 4, 0, 10, 16, 0]
            e = q.step()
            self.assertEqual([i.finish for i in e], ["eos", None])
            with self.assertRaises(ValueError):
                q.submit([("dup", 4, 1)])
            with self.assertRaises(RuntimeError):
                q.close()
            q.submit([("again", 3, 1)])
            s.launch[:11] = [2, 4, 1, 23, 2, 1, 3, 0, 15, 11, 1]
            self.assertEqual([x.request_id for x in q.step()], ["one", "again"])
            self.assertEqual(q.pending, 0)

    def test_order_and_reuse_with_lookahead(self):
        class Frame(Array):
            def copy_(self, data, non_blocking=False):
                assert non_blocking
                self[:] = data

        class Done:
            def __init__(self):
                self.waited = False

            def record(self):
                self.waited = False

            def synchronize(self):
                self.waited = True

        s = bank()
        with LiveDecode(s, batch=64) as q:
            # Exercise the event ordering without a graphics driver.
            q.pipeline = 2
            q._free.extend((np.zeros(321, dtype=np.int64).view(Frame), Done()) for _ in range(2))
            packets = iter([[1, 0, 0, 55, 2, 0], [1, 0, 1, 128009, 4, 2], [0],
                            [1, 0, 0, 100, 1, 1], [0]])

            def replay():
                packet = next(packets)
                s.launch[:len(packet)] = packet

            q.graph.replay = replay
            q.submit([("first", 0, 4)])
            self.assertEqual(q.step()[0].token, 55)
            self.assertEqual(len(q._flight), 1)
            self.assertEqual(q.step()[0].finish, "eos")
            self.assertFalse(q._flight)
            self.assertTrue(all(done.waited for _, done in q._free))
            q.submit([("next", 0, 1)])
            self.assertEqual(q.step()[0].token, 100)
            self.assertEqual(q.pending, 0)

    def test_wrap_and_generation(self):
        s = bank()
        with LiveDecode(s, batch=64) as q:
            for j in range(3):
                q.submit([(i, i, 1) for i in range(50)])
                for i in range(50):
                    self.assertEqual(s.arrival[(j * 50 + i) % 128], (1 << 32) + i)
                s.launch[0] = 50
                for i in range(50):
                    s.launch[1 + 5 * i : 6 + 5 * i] = [i, 0, 42, 3, 1]
                self.assertEqual(len(q.step()), 50)
            self.assertEqual(s.ctrl[21], 150)

    def test_reject_unexpected_eos_when_disabled(self):
        s = bank()
        q = LiveDecode(s, batch=64, stop_eos=False)
        q.submit([(1, 5, 2)])
        s.launch[:6] = [1, 5, 0, 128001, 1, 2]
        with self.assertRaises(RuntimeError):
            q.step()
        q.close(discard=True)


class DiscreteTest(unittest.TestCase):
    def test_three_depth_graph_and_terminal_events(self):
        s, calls = bank(), []
        s.capture = lambda *args: calls.append(args) or SimpleNamespace(replay=lambda: None)
        with LiveDecode(s, mode="three", batch=64, threshold=(.76, .71)) as q:
            self.assertEqual(calls, [("three", 64, (.76, .71), (4, 8, 12))])
            q.submit([("a", 2, 3)])
            for step, depth in enumerate((4, 8, 12)):
                s.launch[:6] = [1, 2, step, 23, depth, int(step == 2)]
                self.assertEqual(q.step()[0].depth, depth)
            q.submit([("b", 2, 2)])
            s.launch[:6] = [1, 2, 0, 128009, 4, 2]
            self.assertEqual(q.step()[0].finish, "eos")

    def test_three_depth_mode_rejects_unconfigured_depth_and_bad_thresholds(self):
        for tau in (None, .7, (.72,), (.72, .72), (.7, .8), (2, .7), (1., -1.),
                    (.8, float("nan")), (True, .7), (.8, .7, .5)):
            with self.subTest(tau=tau), self.assertRaises(ValueError):
                LiveDecode(bank(), mode="three", batch=64, threshold=tau)
        for extra in (dict(exits=(4, 8, 2)), dict(budget_wait=3), dict(align_refills=True)):
            with self.assertRaises(ValueError):
                LiveDecode(bank(), mode="three", threshold=(.75, .72), **extra)
        for depth in (2, 6, 16):
            s = bank()
            with self.assertRaises(RuntimeError):
                with LiveDecode(s, mode="three", threshold=(.75, .72), exits=(4, 8, 12)) as q:
                    q.submit([("a", 0, 1)])
                    s.launch[:6] = [1, 0, 0, 23, depth, 1]
                    q.step()

    def test_graph_records_depths_and_ignores_legacy_policy(self):
        s, calls = bank(), []
        s.capture = lambda *args: calls.append(args)
        s.reset = lambda *args: calls.append(args)
        for exits in (None, (8, 12, 2), (9, 12, 2), (8, 16, 16)):
            with LiveDecode(s, batch=64, threshold=.75, mode="discrete", exits=exits, policy=28):
                self.assertEqual(calls[-2], ("discrete", 64, .75, exits or (8, 12, 12)))
                self.assertEqual(calls[-1][5], 0)

    def test_discrete_accepts_ordered_depths_and_reuses_slots(self):
        s = bank()
        with LiveDecode(s, mode="discrete", batch=64, exits=(8, 12, 16)) as session:
            session.submit([("x", 2, 2)])
            s.launch[:6] = [1, 2, 0, 23, 8, 0]
            self.assertEqual(session.step()[0].depth, 8)
            s.launch[:6] = [1, 2, 1, 128009, 12, 2]
            self.assertEqual(session.step()[0].finish, "eos")
            session.submit([("y", 2, 1)])
            s.launch[:6] = [1, 2, 0, 23, 16, 1]
            self.assertEqual(session.step()[0].finish, "length")

    def test_discrete_rejects_unconfigured_depth(self):
        s = bank()
        with self.assertRaises(RuntimeError):
            with LiveDecode(s, mode="discrete", batch=64, exits=(7, 11, 11)) as session:
                session.submit([("x", 1, 1)])
                s.launch[:6] = [1, 1, 0, 23, 8, 1]
                session.step()

    def test_small_tail_does_not_lower_precision_of_wide_groups(self):
        from river_vllm.online import drain_depth

        for rows, depth in [(16, 4), (32, 4), (48, 12), (64, 12), (128, 12)]:
            self.assertEqual(drain_depth((8, 12, 4), rows), depth)

    def test_invalid_exit_graph(self):
        for depths in [(8,), (12, 8, 16), (8, 8, 12), (0, 12, 16), (8, 17, 17), (8, 12, 0),
                       (8, 12, 17), (8.0, 12, 16), (8, True, 12)]:
            with self.subTest(depths=depths), self.assertRaises(ValueError):
                LiveDecode(bank(), mode="discrete", exits=depths, batch=64)
        for options in [dict(mode="common", exits=(6, 12, 12)),
                        dict(mode="discrete", policy=28, align_refills=True),
                        dict(mode="discrete", budget_wait=5)]:
            with self.assertRaises(ValueError):
                LiveDecode(bank(), batch=64, **options)


if __name__ == "__main__":
    unittest.main()
