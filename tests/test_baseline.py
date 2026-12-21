"""Offline tests for the absolute-scoring baseline."""
from __future__ import annotations

import unittest

from _fakes import ScriptedClient
from anchor_rank.baseline import AbsoluteScoringBaseline, BaselineParseError
from anchor_rank.models import Sample
from anchor_rank.prompts import DEFAULT_ABSOLUTE_TEMPLATE, DEFAULT_COMPARISON_TEMPLATE, PromptTemplates, TemplatePrompter
from anchor_rank.scale import ScoreScale

SCALE = ScoreScale(1.0, 9.0, 0.5, decimals=1, unit="point")
PROMPTER = TemplatePrompter(
    PromptTemplates(DEFAULT_COMPARISON_TEMPLATE, DEFAULT_ABSOLUTE_TEMPLATE),
    SCALE,
    dimension="overall quality",
)
SAMPLE = Sample(id="s1", text="some text to score")


def baseline(client: ScriptedClient, retries: int = 2) -> AbsoluteScoringBaseline:
    return AbsoluteScoringBaseline(client, PROMPTER, SCALE, max_parse_retries=retries)


class BaselineTests(unittest.TestCase):
    def test_valid_score_is_snapped(self) -> None:
        client = ScriptedClient(['```json\n{"score": 6.7, "reason": "good"}\n```'])
        result = baseline(client).score(SAMPLE)
        self.assertEqual(result.raw_score, 6.7)
        self.assertEqual(result.score, 6.5)
        self.assertFalse(result.clamped)
        self.assertEqual(result.calls, 1)
        self.assertIn("some text to score", client.prompts[0])
        self.assertEqual(result.total_tokens, 20)

    def test_string_score_is_accepted(self) -> None:
        client = ScriptedClient([{"rating": "7.5 out of 9", "explanation": "strong"}])
        result = baseline(client).score(SAMPLE)
        self.assertEqual(result.score, 7.5)

    def test_parse_retry_then_success(self) -> None:
        client = ScriptedClient(["no json here", {"score": 5.5, "reason": "ok"}])
        result = baseline(client).score(SAMPLE)
        self.assertEqual(result.score, 5.5)
        self.assertEqual(result.calls, 2)
        self.assertIn("previous reply was invalid", client.prompts[1])
        self.assertIn("score", client.prompts[1])

    def test_out_of_range_retries_then_accepts(self) -> None:
        client = ScriptedClient([{"score": 12}, {"score": 8.0, "reason": "fixed"}])
        result = baseline(client).score(SAMPLE)
        self.assertEqual(result.score, 8.0)
        self.assertEqual(result.calls, 2)
        self.assertFalse(result.clamped)

    def test_out_of_range_exhausted_is_clamped(self) -> None:
        client = ScriptedClient([{"score": 12}, {"score": 12}, {"score": 12}])
        result = baseline(client).score(SAMPLE)
        self.assertTrue(result.clamped)
        self.assertEqual(result.score, 9.0)
        self.assertEqual(result.calls, 3)

    def test_unparseable_exhausted_raises(self) -> None:
        client = ScriptedClient(["bad", "bad", "bad"])
        with self.assertRaises(BaselineParseError):
            baseline(client, retries=2).score(SAMPLE)
        self.assertEqual(client.calls, 3)


if __name__ == "__main__":
    unittest.main()
