"""Offline tests for the anchor-pool consistency self-calibration module."""
from __future__ import annotations

import hashlib
import unittest

from _fakes import FakeComparator
from anchor_rank.calibration import (
    AnchorCalibrator,
    bradley_terry,
    calibrate_anchors,
    spearman_correlation,
)
from anchor_rank.models import Anchor, AnchorPool

LEVELS = [5.0, 5.5, 6.0, 6.5, 7.0]
PER_LEVEL = 5


def _jitter(anchor_id: str) -> float:
    digest = hashlib.sha256(anchor_id.encode("utf-8")).digest()
    return (int.from_bytes(digest[:4], "big") / 2**32 - 0.5) * 0.24  # [-0.12, 0.12]


def build_world(dirty: dict[str, tuple[float, float]] | None = None, level_shift: float = 0.0):
    """Return (pool, quality_by_id). ``dirty`` maps id -> (raw_score, hidden_quality)."""
    dirty = dirty or {}
    anchors: list[Anchor] = []
    quality: dict[str, float] = {}
    for level in LEVELS:
        for k in range(1, PER_LEVEL + 1):
            aid = f"a{int(level * 10):02d}_{k}"
            anchors.append(Anchor(aid, f"anchor text {aid}", level))
            quality[aid] = level + _jitter(aid)
    for aid, (score, q) in dirty.items():
        anchors.append(Anchor(aid, f"anchor text {aid}", score))
        quality[aid] = q
    pool = AnchorPool("synthetic", anchors)
    return pool, quality


def make_comparator(quality: dict[str, float], margin: float = 0.05):
    def decision(sample, anchor):
        q_sample = quality[sample.id.replace("cal:", "")]
        q_anchor = quality[anchor.id]
        if q_sample > q_anchor + margin:
            return "win"
        if q_sample < q_anchor - margin:
            return "loss"
        return "tie"

    return FakeComparator(decision)


DIRTY = {
    "dirty_high": (7.0, 5.0),   # labeled top level, actually weaker than the 6.5 anchors
    "dirty_low": (5.0, 7.0),    # labeled bottom level, actually stronger than the 5.5 anchors
    "dirty_mid": (6.5, 5.35),   # labeled 6.5, loses to 6.0 anchors (0.5 conflict rate)
}


class BradleyTerryTests(unittest.TestCase):
    def test_strength_order_follows_wins(self) -> None:
        outcomes = [
            ("strong", "weak", "first"), ("strong", "weak", "first"),
            ("strong", "mid", "first"), ("mid", "weak", "first"),
        ]
        s = bradley_terry(outcomes, ["strong", "mid", "weak"])
        self.assertGreater(s["strong"], s["mid"])
        self.assertGreater(s["mid"], s["weak"])
        # geometric mean normalisation
        g = (s["strong"] * s["mid"] * s["weak"]) ** (1 / 3)
        self.assertAlmostEqual(g, 1.0, places=6)

    def test_ties_are_neutral_and_unplayed_anchor_is_one(self) -> None:
        s = bradley_terry([("a", "b", "tie"), ("a", "b", "tie")], ["a", "b", "idle"])
        self.assertAlmostEqual(s["a"], s["b"], places=3)
        self.assertAlmostEqual(s["idle"], 1.0, places=6)

    def test_spearman_correlation(self) -> None:
        self.assertAlmostEqual(spearman_correlation([1, 2, 3, 4], [10, 20, 30, 40]), 1.0, places=6)
        self.assertAlmostEqual(spearman_correlation([1, 2, 3, 4], [4, 3, 2, 1]), -1.0, places=6)
        self.assertAlmostEqual(spearman_correlation([1, 1, 2], [5, 5, 9]), 1.0, places=6)
        self.assertEqual(spearman_correlation([1, 1, 1], [1, 2, 3]), 0.0)
        self.assertEqual(spearman_correlation([1], [1]), 0.0)


class CalibrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.pool, self.quality = build_world(DIRTY)
        self.comp = make_comparator(self.quality)
        self.cal = AnchorCalibrator(self.comp)
        self.result = self.cal.calibrate(self.pool)
        self.report = self.result.report

    def test_pair_schedule_is_sparse_adjacent_only(self) -> None:
        pairs = self.cal.build_pairs(self.pool)
        # Adjacent-level pairs only, one comparison per pair, no duplicate pair.
        n = len(self.pool.anchors)
        self.assertEqual(self.report["pairs_total"], len(pairs))
        self.assertEqual(len(pairs), 45)  # 5 levels of 5 anchors + 3 extra dirty anchors at 5.0/6.5/7.0
        self.assertEqual(len({(lo.id, hi.id) for lo, hi in pairs}), len(pairs))
        self.assertLess(len(pairs), n * (n - 1) // 2)  # far below the quadratic all-pairs schedule
        self.assertLessEqual(len(pairs), n * 2 * 2)
        for lo, hi in pairs:
            self.assertAlmostEqual(hi.score - lo.score, 0.5)
        self.assertEqual(self.report["pair_errors"], [])
        self.assertEqual(self.report["calls"], len(pairs) * 2)  # each pair = 1 bidirectional comparison = 2 calls
        self.assertEqual(self.report["pairs_evaluated"], len(pairs))

    def test_dirty_anchors_are_removed_and_cleaned_pool_is_valid(self) -> None:
        removed_ids = {d["id"] for d in self.report["removed"]}
        self.assertEqual(removed_ids, set(DIRTY))
        self.assertEqual(self.report["removed_count"], 3)
        self.assertEqual(self.report["kept_count"], len(self.pool.anchors) - 3)
        kept_ids = {a.id for a in self.result.pool.anchors}
        self.assertEqual(kept_ids, set(self.result.kept_ids))
        self.assertFalse(kept_ids & removed_ids)
        self.assertEqual(self.result.pool.name, "synthetic_calibrated")
        self.assertEqual(self.result.pool.score_levels, LEVELS)
        for d in self.report["removed"]:
            self.assertGreater(d["conflict_rate"], 0.4)
            self.assertIn("reason", d)
            self.assertIsNone(d["bt_strength_after"])

    def test_removed_details_show_the_right_conflict_direction(self) -> None:
        by_id = {d["id"]: d for d in self.report["removed"]}
        self.assertEqual(by_id["dirty_high"]["vs_lower"]["conflict"], by_id["dirty_high"]["comparisons"])
        self.assertEqual(by_id["dirty_low"]["vs_higher"]["conflict"], by_id["dirty_low"]["comparisons"])
        self.assertEqual(by_id["dirty_high"]["conflict_rate"], 1.0)
        self.assertEqual(by_id["dirty_low"]["conflict_rate"], 1.0)
        self.assertGreater(by_id["dirty_mid"]["conflict_rate"], 0.4)
        self.assertGreaterEqual(by_id["dirty_mid"]["vs_lower"]["conflict"], 2)
        # Clean anchors have zero conflict.
        clean = [a for a in self.report["per_anchor"] if a["id"] not in DIRTY]
        # A dirty anchor can make the clean anchors it beat look mildly conflicted, so a few
        # clean anchors carry one conflicting game (rate 0.20-0.25), below the 0.4 threshold.
        self.assertGreaterEqual(sum(1 for a in clean if a["conflict_rate"] == 0.0), len(clean) - 6)
        self.assertTrue(all(a["conflict_rate"] < 0.4 for a in clean))
        kept_stats = [a for a in self.report["per_anchor"] if a["id"] in set(self.result.kept_ids)]
        self.assertTrue(all(a["conflict_rate"] < 0.4 for a in kept_stats))

    def test_every_anchor_gets_adjacent_comparisons(self) -> None:
        per = {s["id"]: s for s in self.report["per_anchor"]}
        total = sum(a["comparisons"] for a in per.values())
        self.assertEqual(total, 2 * self.report["pairs_total"])  # every pair contributes to both anchors
        for level in LEVELS:
            for k in range(1, PER_LEVEL + 1):
                aid = f"a{int(level * 10):02d}_{k}"
                lo = 2 if level == LEVELS[0] else 2
                self.assertGreaterEqual(per[aid]["comparisons"], 2, aid)
                self.assertLessEqual(per[aid]["comparisons"], 6, aid)
                self.assertEqual(per[aid]["vs_lower"]["games"] + per[aid]["vs_higher"]["games"], per[aid]["comparisons"])
        self.assertEqual(per["dirty_high"]["comparisons"], 2)
        self.assertEqual(per["dirty_mid"]["comparisons"], 4)
        # No anchor is compared with a same-level or non-adjacent anchor.
        for p in self.report["pairs"]:
            self.assertIn(p["low_score"], LEVELS)
            self.assertAlmostEqual(p["high_score"] - p["low_score"], 0.5)

    def test_consistency_correlations_improve_after_cleaning(self) -> None:
        self.assertGreater(self.report["spearman_after"], self.report["spearman_before"] + 0.2)
        self.assertGreater(self.report["spearman_after"], 0.9)
        self.assertGreater(self.report["adjacent_win_rate_after"], self.report["adjacent_win_rate_before"])
        self.assertEqual(self.report["adjacent_win_rate_after"], 1.0)
        self.assertAlmostEqual(self.report["spearman_after"], 1.0, delta=0.1)
        # Implied ranks are attached per anchor.
        kept_stats = [a for a in self.report["per_anchor"] if a["id"] in set(self.result.kept_ids)]
        for st in kept_stats:
            self.assertIsNotNone(st["implied_rank_after"])
            self.assertIsNotNone(st["bt_strength_after"])

    def test_report_distributions_and_level_win_rates(self) -> None:
        self.assertEqual(self.report["distribution_before"], {f"{lv:g}": 5 for lv in LEVELS} | {"7": 6, "6.5": 6, "5": 6})
        dist_after = self.report["distribution_after"]
        self.assertEqual(dist_after["5"], 5)
        self.assertEqual(dist_after["7"], 5)
        self.assertEqual(dist_after["6.5"], 5)
        self.assertIn("adjacent_win_rate_by_level_before", self.report)
        self.assertIn("adjacent_win_rate_by_level_after", self.report)
        for key in ("method", "params", "pairs", "per_anchor", "kept_ids", "bt_strengths_before", "bt_strengths_after"):
            self.assertIn(key, self.report)

    def test_cached_outcomes_avoid_new_comparator_calls(self) -> None:
        cache = {(p["low_id"], p["high_id"]): p["outcome"] for p in self.report["pairs"]}

        def boom(sample, anchor):
            raise AssertionError("comparator must not be called when a full cache is supplied")

        comp = FakeComparator(boom)
        cal = AnchorCalibrator(comp)
        result = cal.calibrate(self.pool, cached_outcomes=cache)
        self.assertEqual(set(result.kept_ids), set(self.result.kept_ids))
        self.assertEqual(result.report["calls"], 0)
        self.assertEqual(result.report["pairs_evaluated"], self.report["pairs_total"])
        self.assertTrue(all(p["cached"] for p in result.report["pairs"]))
        self.assertEqual(comp.calls, [])

    def test_min_keep_per_level_restores_best_of_bad_level(self) -> None:
        anchors, quality = [], {}
        for level in (5.0, 5.5):
            for k in range(3):
                aid = f"b{int(level * 10):02d}_{k}"
                anchors.append(Anchor(aid, f"anchor {aid}", level))
                # Every 5.5-labeled anchor is actually weaker than the 5.0 anchors.
                quality[aid] = 4.0 if level == 5.5 else 5.0 + 0.01 * k
        pool = AnchorPool("bad_level", anchors)
        result = AnchorCalibrator(make_comparator(quality)).calibrate(pool)
        self.assertEqual(result.report["distribution_after"], {"5": 1, "5.5": 1})
        self.assertEqual(len(result.report["restored_due_to_min_keep"]), 2)
        self.assertEqual(len(result.kept_ids), 2)
        for restored in result.report["restored_due_to_min_keep"]:
            self.assertIn(restored, result.kept_ids)
            self.assertFalse(any(d["id"] == restored for d in result.report["removed"]))

    def test_pair_errors_are_reported_and_can_be_strict(self) -> None:
        failing = next(a.id for a in self.pool.anchors if a.score == 6.0)
        outer = make_comparator(self.quality)

        class Flaky:
            calls = 0

            def compare(self, sample, anchor, round_index=0):
                if anchor.id == failing:
                    raise RuntimeError("endpoint timeout")
                return outer.compare(sample, anchor, round_index)

        pairs = self.cal.build_pairs(self.pool)
        # The comparator is called with the lower-labeled anchor as the anchor argument.
        expected_errors = sum(1 for lo, hi in pairs if lo.id == failing)
        res = AnchorCalibrator(Flaky()).calibrate(self.pool)
        self.assertEqual(len(res.report["pair_errors"]), expected_errors)
        self.assertEqual(res.report["pairs_evaluated"], len(pairs) - expected_errors)
        self.assertIn(failing, res.kept_ids)  # remaining comparisons show no conflict
        with self.assertRaises(RuntimeError):
            AnchorCalibrator(Flaky(), strict=True).calibrate(self.pool)

    def test_convenience_function_and_invalid_threshold(self) -> None:
        res = calibrate_anchors(self.comp, self.pool, conflict_threshold=0.4, max_opponents_per_side=1)
        # With one opponent per side, boundaries have a single game (< min_comparisons=2) and
        # interior dirty anchor has 2 games with 0.5 conflict.
        removed = {d["id"] for d in res.report["removed"]}
        self.assertEqual(removed, {"dirty_mid"})
        with self.assertRaises(ValueError):
            AnchorCalibrator(self.comp, conflict_threshold=0.0)
        with self.assertRaises(ValueError):
            AnchorCalibrator(self.comp, conflict_threshold=1.5)


if __name__ == "__main__":
    unittest.main()
