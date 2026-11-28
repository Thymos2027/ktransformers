"""Unit tests for StrataPolicy (time-cost admission, convergence, dwell, cooldown, 0-swap windows)."""
import unittest
from strata_policy import Promotion, StrataPolicy


class TestStrataPolicy(unittest.TestCase):
    def test_zero_swap_when_residents_are_hot(self):
        pol = StrataPolicy(num_experts=64, budget=8, max_per_layer=2, miss_us=62.0, cost_cached_us=150.0)
        pol.reset({0: list(range(8))})
        counts = {0: [10 if i < 8 else 0 for i in range(64)]}
        plan = pol.plan(counts, window_steps=16, is_cached=lambda l, e: True)
        self.assertEqual(plan, [])
        self.assertEqual(pol.zero_swap_windows, 1)

    def test_time_cost_admission_distinguishes_cached_vs_cold(self):
        # delta_hits over 180 steps = (4/16 - 0) * 180 = 45 hits -> 45 * 62 = 2790 us
        # vs marginal candidate: (1/16) * 180 = 11.25 hits -> 697 us
        # Cached cost * 1.5 = 225 us (< 697 -> ADMIT)
        # Cold cost * 1.5 = 825 us (> 697 -> REJECT)
        pol = StrataPolicy(
            num_experts=64, budget=8, max_per_layer=2,
            horizon_steps=180.0, miss_us=62.0,
            cost_cached_us=150.0, cost_cold_us=550.0,
            margin=1.5, min_score=1.0, min_dwell=1, cooldown=2,
        )
        pol.reset({0: list(range(8))})
        counts = [0] * 64
        counts[10] = 1  # marginal hot non-resident
        # Cached -> admitted
        p_cached = pol.plan({0: counts}, window_steps=16, is_cached=lambda l, e: True)
        self.assertEqual(len(p_cached), 1)
        self.assertEqual(p_cached[0].new, 10)
        self.assertTrue(p_cached[0].was_cached)

        # Reset and test cold -> rejected!
        pol.reset({0: list(range(8))})
        p_cold = pol.plan({0: counts}, window_steps=16, is_cached=lambda l, e: False)
        self.assertEqual(p_cold, [])

        # Strong hot non-resident (counts=4 -> 2790 us > 825 us) -> admitted even when cold!
        counts[10] = 4
        pol.reset({0: list(range(8))})
        p_cold_strong = pol.plan({0: counts}, window_steps=16, is_cached=lambda l, e: False)
        self.assertEqual(len(p_cold_strong), 1)
        self.assertFalse(p_cold_strong[0].was_cached)

    def test_dwell_and_cooldown_prevent_thrashing(self):
        pol = StrataPolicy(
            num_experts=64, budget=8, max_per_layer=2,
            min_score=2.0, min_dwell=2, cooldown=3,
        )
        pol.reset({0: list(range(8))})
        c1 = [0] * 64
        for e in range(1, 8):
            c1[e] = 10
        c1[20] = 10  # replaces slot 0 (expert 0)
        p1 = pol.plan({0: c1}, window_steps=16, is_cached=lambda l, e: True)
        self.assertEqual(len(p1), 1)
        self.assertEqual((p1[0].slot, p1[0].old, p1[0].new), (0, 0, 20))
        pol.commit(p1)
        self.assertEqual(pol.slots[0][0], 20)

        # Next window: expert 0 gets 16 hits, expert 20 gets 0 -> MUST NOT swap back (slot 0 dwell=1 < 2 AND expert 0 cooldown > 0!)
        c2 = [0] * 64
        for e in range(1, 8):
            c2[e] = 10
        c2[0] = 16
        p2 = pol.plan({0: c2}, window_steps=16, is_cached=lambda l, e: True)
        self.assertEqual(p2, [])

    def test_commit_rejects_drift_and_respects_inflight_locks(self):
        pol = StrataPolicy(num_experts=64, budget=8, max_per_layer=2, min_score=2.0)
        pol.reset({0: list(range(8))})
        c = [0] * 64
        c[30] = 12
        # Lock slot 0 and expert 30 -> should pick slot 1 and skip expert 30
        p = pol.plan({0: c}, window_steps=16, is_cached=lambda l, e: True, inflight_experts={(0, 30)})
        self.assertEqual(p, [])
        with self.assertRaises(RuntimeError):
            pol.commit([Promotion(layer=0, slot=0, old=99, new=30, net_gain_us=100.0, delta_hits=5.0, was_cached=True)])


if __name__ == '__main__':
    unittest.main()
