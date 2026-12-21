"""Offline tests for the binary-search scheduler and reserved interfaces."""
from __future__ import annotations

import math
import unittest

from _fakes import FakeComparator, ScriptedClient, seven_level_pool
from anchor_rank.comparator import BidirectionalComparator
from anchor_rank.models import Outcome, Sample
from anchor_rank.prompts import DEFAULT_ABSOLUTE_TEMPLATE, DEFAULT_COMPARISON_TEMPLATE, PromptTemplates, TemplatePrompter
from anchor_rank.scheduler import (
    BinarySearchScheduler,
    SwissSystemScheduler,
    TournamentScheduler,
    create_scheduler,
)


class SchedulerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.pool, self.scale, self.anchors = seven_level_pool()
        self.sample = Sample(id="s1", text="hello")
        self.scheduler = BinarySearchScheduler()

    def rank(self, decision):
        comp = FakeComparator(decision)
        return self.scheduler.rank(self.sample, self.pool, comp, self.scale), comp

    def test_tie_on_middle_pivot_locks_immediately(self) -> None:
        result, comp = self.rank(lambda s, a: "tie" if a.score == 6.5 else "win")
        self.assertEqual(result.predicted_score, 6.5)
        self.assertEqual(result.interval, (6.5, 6.5))
        self.assertTrue(result.locked and result.tied)
        self.assertEqual(result.comparisons, 1)
        self.assertEqual(len(comp.calls), 1)
        self.assertEqual(comp.calls[0][2], 6.5)

    def test_better_than_all_anchors_without_alternate_anchor_blocks_at_boundary(self) -> None:
        # One anchor per level: no different anchor exists for the boundary recheck,
        # so the extreme claim is not extrapolated and the top level is locked.
        result, comp = self.rank(lambda s, a: "win")
        self.assertTrue(result.locked)
        self.assertFalse(result.tied)
        self.assertTrue(result.boundary_blocked)
        self.assertTrue(result.boundary_recheck_triggered)
        self.assertFalse(result.boundary_recheck_passed)
        self.assertEqual(result.interval, (8.0, 8.0))
        self.assertEqual(result.raw_estimate, 8.0)
        self.assertEqual(result.predicted_score, 8.0)
        self.assertEqual(result.comparisons, 3)  # 6.5 -> 7.5 -> 8.0
        self.assertEqual([c[2] for c in comp.calls], [6.5, 7.5, 8.0])
        self.assertLessEqual(result.comparisons, math.ceil(math.log2(len(self.anchors))) + 1)

    def test_worse_than_all_anchors_without_alternate_anchor_blocks_at_boundary(self) -> None:
        result, comp = self.rank(lambda s, a: "loss")
        self.assertTrue(result.locked)
        self.assertTrue(result.boundary_blocked)
        self.assertEqual(result.interval, (5.0, 5.0))
        self.assertEqual(result.raw_estimate, 5.0)
        self.assertEqual(result.predicted_score, 5.0)
        self.assertEqual([c[2] for c in comp.calls], [6.5, 5.5, 5.0])
        self.assertEqual(len(comp.calls), 3)

    def test_boundary_recheck_disabled_restores_one_step_extrapolation(self) -> None:
        sched = BinarySearchScheduler(boundary_recheck=False)
        for decision, expected in ((lambda s, a: "win", (8.0, 8.5)), (lambda s, a: "loss", (4.5, 5.0))):
            comp = FakeComparator(decision)
            result = sched.rank(self.sample, self.pool, comp, self.scale)
            self.assertFalse(result.locked)
            self.assertFalse(result.boundary_recheck_triggered)
            self.assertEqual(result.interval, expected)
            self.assertEqual(len(comp.calls), 3)

    def _multi_pool(self):
        from anchor_rank.models import Anchor, AnchorPool

        anchors = []
        for level in [5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0]:
            for j in (1, 2, 3):
                anchors.append(Anchor(f"a{level:.1f}_{j}", f"anchor {level} #{j}", level))
        return AnchorPool("multi", anchors)

    def test_boundary_recheck_pass_extrapolates(self) -> None:
        pool = self._multi_pool()
        comp = FakeComparator(lambda s, a: "win")
        result = self.scheduler.rank(self.sample, pool, comp, self.scale)
        self.assertFalse(result.locked)
        self.assertTrue(result.boundary_recheck_triggered)
        self.assertTrue(result.boundary_recheck_passed)
        self.assertFalse(result.boundary_blocked)
        self.assertEqual(result.boundary_recheck_count, 1)
        self.assertEqual(result.interval, (8.0, 8.5))
        self.assertEqual(result.predicted_score, 8.5)
        # 3 search rounds + 1 recheck round, each a bidirectional comparison.
        self.assertEqual(len(result.path), 4)
        self.assertEqual(result.calls, 8)
        last = result.path[-1]
        self.assertTrue(last.boundary_recheck)
        self.assertEqual(last.anchor_score, 8.0)
        # The recheck uses a different anchor at the same level than the search pivot.
        self.assertNotEqual(last.anchor_id, result.path[-2].anchor_id)
        self.assertEqual(last.replaces_anchor_id, result.path[-2].anchor_id)
        self.assertTrue(result.to_dict()["path"][-1]["boundary_recheck"])

    def test_boundary_recheck_fail_locks_at_highest_level(self) -> None:
        pool = self._multi_pool()
        seen = {"top": 0}

        def decision(s, a):
            # First top-level comparison wins (search), the recheck against a second top anchor loses.
            if a.score == 8.0:
                seen["top"] += 1
                return "win" if seen["top"] == 1 else "loss"
            return "win"

        comp = FakeComparator(decision)
        result = self.scheduler.rank(self.sample, pool, comp, self.scale)
        self.assertTrue(result.locked)
        self.assertTrue(result.boundary_recheck_triggered)
        self.assertFalse(result.boundary_recheck_passed)
        self.assertTrue(result.boundary_blocked)
        self.assertEqual(result.interval, (8.0, 8.0))
        self.assertEqual(result.predicted_score, 8.0)
        self.assertEqual(len(result.path), 4)
        self.assertEqual(result.path[-1].outcome, "loss")

    def test_boundary_recheck_tie_blocks_lower_extrapolation(self) -> None:
        pool = self._multi_pool()
        seen = {"bottom": 0}

        def decision(s, a):
            if a.score == 5.0:
                seen["bottom"] += 1
                return "loss" if seen["bottom"] == 1 else "tie"
            return "loss"

        result = self.scheduler.rank(self.sample, pool, FakeComparator(decision), self.scale)
        self.assertTrue(result.locked)
        self.assertTrue(result.boundary_blocked)
        self.assertEqual(result.interval, (5.0, 5.0))
        self.assertEqual(result.path[-1].outcome, "tie")

    def test_exact_hit_after_two_narrows(self) -> None:
        result, comp = self.rank(lambda s, a: "win" if a.score < 7.0 else ("loss" if a.score > 7.0 else "tie"))
        self.assertTrue(result.locked)
        self.assertEqual(result.interval, (7.0, 7.0))
        self.assertEqual(result.predicted_score, 7.0)
        self.assertEqual([c[2] for c in comp.calls], [6.5, 7.5, 7.0])

    def test_between_two_levels_interpolates_and_snaps(self) -> None:
        # Candidate sits between 7.0 and 7.5: wins vs 7.0, loses vs 7.5.
        result, comp = self.rank(lambda s, a: "win" if a.score <= 7.0 else "loss")
        self.assertFalse(result.locked)
        self.assertEqual(result.interval, (7.0, 7.5))
        self.assertEqual(result.raw_estimate, 7.25)
        self.assertEqual(result.predicted_score, 7.5)  # half-up snap to the 0.5 grid
        self.assertEqual([c[2] for c in comp.calls], [6.5, 7.5, 7.0])

    def test_even_number_of_levels_converges(self) -> None:
        from anchor_rank.models import Anchor, AnchorPool

        anchors = [Anchor(f"a{i}", f"t{i}", 5.0 + 0.5 * i) for i in range(6)]  # 5.0 .. 7.5
        pool = AnchorPool("six", anchors)
        comp = FakeComparator(lambda s, a: "win")
        result = self.scheduler.rank(self.sample, pool, comp, self.scale)
        # Single anchor per level: extreme verdict cannot be rechecked, locks the top level.
        self.assertTrue(result.locked)
        self.assertTrue(result.boundary_blocked)
        self.assertEqual(result.interval, (7.5, 7.5))
        self.assertEqual(result.raw_estimate, 7.5)
        self.assertEqual(result.predicted_score, 7.5)
        self.assertLessEqual(result.comparisons, 3)
        self.assertEqual(len(result.path), result.comparisons)

    def test_path_records_reasons_and_round_indices(self) -> None:
        result, _ = self.rank(lambda s, a: "win")
        self.assertEqual([p.round_index for p in result.path], [0, 1, 2])
        for step in result.path:
            self.assertTrue(step.forward.reason.startswith("fake reason"))
            self.assertTrue(step.reverse.reason.startswith("fake reverse reason"))
        payload = result.to_dict()
        self.assertEqual(len(payload["path"]), 3)

    def test_alternate_pivot_strategy_is_forwarded(self) -> None:
        sched = create_scheduler("binary_search", pivot_strategy="first")
        self.assertIsInstance(sched, BinarySearchScheduler)
        self.assertEqual(sched.pivot_strategy, "first")

    def test_reserved_schedulers_are_interfaces(self) -> None:
        for sched in (SwissSystemScheduler(), TournamentScheduler()):
            with self.assertRaises(NotImplementedError):
                sched.rank(self.sample, self.pool, FakeComparator(lambda s, a: "win"), self.scale)
        with self.assertRaises(ValueError):
            create_scheduler("round_robin")

    def test_end_to_end_with_real_comparator(self) -> None:
        scale = self.scale
        prompter = TemplatePrompter(
            PromptTemplates(DEFAULT_COMPARISON_TEMPLATE, DEFAULT_ABSOLUTE_TEMPLATE), scale, dimension="quality"
        )
        # 3 levels only, to keep the scripted transcript short.
        from anchor_rank.models import Anchor, AnchorPool

        pool = AnchorPool("three", [Anchor("lo", "low text", 5.0), Anchor("mid", "mid text", 6.5), Anchor("hi", "high text", 8.0)])
        # round 1: anchor mid; forward A wins (candidate), reverse B wins (candidate) -> win
        # round 2: anchor hi; forward B wins (anchor), reverse A wins (anchor) -> loss
        client = ScriptedClient([
            {"winner": "A", "reason": "better than mid fwd"},
            {"winner": "B", "reason": "better than mid rev"},
            {"winner": "B", "reason": "worse than high fwd"},
            {"winner": "A", "reason": "worse than high rev"},
        ])
        comp = BidirectionalComparator(client, prompter)
        result = BinarySearchScheduler().rank(self.sample, pool, comp, scale)
        self.assertEqual(result.interval, (6.5, 8.0))
        self.assertEqual(result.raw_estimate, 7.25)
        self.assertEqual(result.predicted_score, 7.5)
        self.assertEqual(result.calls, 4)
        self.assertEqual(client.calls, 4)
        self.assertEqual([step.anchor_id for step in result.path], ["mid", "hi"])


if __name__ == "__main__":
    unittest.main()
