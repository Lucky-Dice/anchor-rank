"""Offline tests for the bidirectional swapped comparator."""
from __future__ import annotations

import unittest

from _fakes import ScriptedClient
from anchor_rank.comparator import BidirectionalComparator, ComparisonParseError
from anchor_rank.models import Anchor, Sample
from anchor_rank.prompts import DEFAULT_ABSOLUTE_TEMPLATE, DEFAULT_COMPARISON_TEMPLATE, PromptTemplates, TemplatePrompter
from anchor_rank.scale import ScoreScale

SCALE = ScoreScale(1.0, 9.0, 0.5, decimals=1, unit="point")
PROMPTER = TemplatePrompter(
    PromptTemplates(comparison=DEFAULT_COMPARISON_TEMPLATE, absolute=DEFAULT_ABSOLUTE_TEMPLATE),
    SCALE,
    dimension="overall quality",
)
SAMPLE = Sample(id="cand", text="candidate text")
ANCHOR = Anchor(id="a65", text="anchor text", score=6.5, label="6.5")


def comparator(client: ScriptedClient, retries: int = 2) -> BidirectionalComparator:
    return BidirectionalComparator(client, PROMPTER, max_parse_retries=retries)


class ComparatorTests(unittest.TestCase):
    def test_consistent_win_requires_both_orders(self) -> None:
        client = ScriptedClient([
            {"winner": "A", "reason": "candidate stronger"},
            {"winner": "B", "reason": "candidate stronger again"},
        ])
        result = comparator(client).compare(SAMPLE, ANCHOR)
        self.assertEqual(result.outcome, "win")
        self.assertFalse(result.locked)
        self.assertFalse(result.tied_due_to_flip)
        # Slot roles are swapped between the two calls.
        self.assertEqual(result.forward.candidate_slot, "A")
        self.assertEqual(result.reverse.candidate_slot, "B")
        self.assertEqual(client.calls, 2)
        self.assertEqual(result.calls, 2)
        self.assertEqual(result.prompt_tokens, 24)
        self.assertIn("candidate text", client.prompts[0])
        self.assertIn("anchor text", client.prompts[1])

    def test_consistent_loss(self) -> None:
        client = ScriptedClient([
            {"winner": "B", "reason": "anchor stronger"},
            {"winner": "A", "reason": "anchor stronger"},
        ])
        result = comparator(client).compare(SAMPLE, ANCHOR)
        self.assertEqual(result.outcome, "loss")
        self.assertFalse(result.locked)

    def test_opposite_orders_collapse_to_locked_tie(self) -> None:
        client = ScriptedClient([
            {"winner": "A", "reason": "candidate wins when first"},
            {"winner": "A", "reason": "anchor wins when first"},  # candidate is B here -> loss
        ])
        result = comparator(client).compare(SAMPLE, ANCHOR)
        self.assertEqual(result.outcome, "tie")
        self.assertTrue(result.locked)
        self.assertTrue(result.tied_due_to_flip)
        self.assertEqual(result.forward.candidate_result, "win")
        self.assertEqual(result.reverse.candidate_result, "loss")

    def test_explicit_tie_is_locked_tie(self) -> None:
        client = ScriptedClient([
            {"winner": "tie", "reason": "equal"},
            {"winner": "tie", "reason": "equal"},
        ])
        result = comparator(client).compare(SAMPLE, ANCHOR)
        self.assertEqual(result.outcome, "tie")
        self.assertTrue(result.locked)
        self.assertFalse(result.tied_due_to_flip)

    def test_parse_retry_then_success(self) -> None:
        client = ScriptedClient([
            "I think the first one is better.",              # unparseable
            {"winner": "A", "reason": "candidate stronger"},  # forward ok on retry
            {"winner": "B", "reason": "candidate stronger"},  # reverse ok
        ])
        result = comparator(client).compare(SAMPLE, ANCHOR)
        self.assertEqual(result.outcome, "win")
        self.assertEqual(result.forward.parse_retries, 1)
        self.assertEqual(result.forward.calls, 2)
        self.assertEqual(client.calls, 3)
        self.assertIn("could not be parsed", client.prompts[1])

    def test_parse_exhaustion_raises_with_attempt_count(self) -> None:
        client = ScriptedClient(["bad", "still bad", "nope"])
        with self.assertRaises(ComparisonParseError):
            comparator(client, retries=2).compare(SAMPLE, ANCHOR)
        self.assertEqual(client.calls, 3)

    def test_model_exception_propagates(self) -> None:
        client = ScriptedClient([RuntimeError("endpoint down")])
        with self.assertRaises(RuntimeError):
            comparator(client).compare(SAMPLE, ANCHOR)

    def test_unknown_order_rejected(self) -> None:
        with self.assertRaises(ValueError):
            comparator(ScriptedClient([]))._judge_one_order(SAMPLE, ANCHOR, "sideways")


if __name__ == "__main__":
    unittest.main()
