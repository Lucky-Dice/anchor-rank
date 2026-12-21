"""Offline tests for the engine orchestration (ranking + suggestions)."""
from __future__ import annotations

import unittest

from _fakes import FakeComparator, ScriptedClient, seven_level_pool
from anchor_rank.engine import AnchorRankEngine, summarize_path
from anchor_rank.models import Sample
from anchor_rank.prompts import PromptTemplates, TemplatePrompter

TEMPLATES = PromptTemplates(
    comparison="CMP {{text_a}} || {{text_b}} || {{anchor_score}}",
    absolute="ABS {{text}}",
    suggestion="SUG score={{score}} interval={{interval_low}}-{{interval_high}} path={{path_summary}} text={{text}}",
)


class EngineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.pool, self.scale, _anchors = seven_level_pool()
        self.prompter = TemplatePrompter(TEMPLATES, self.scale, dimension="quality")
        self.sample = Sample("s1", "document body")

    def test_rank_uses_injected_scheduler_and_comparator(self) -> None:
        comparator = FakeComparator(lambda s, a: "win")
        engine = AnchorRankEngine(ScriptedClient([]), self.pool, self.scale, self.prompter, comparator=comparator, scheduler="binary_search")
        result = engine.rank(self.sample)
        # Single anchor per level: the extreme verdict is blocked at the top level.
        self.assertEqual(result.predicted_score, 8.0)
        self.assertTrue(result.locked)
        self.assertTrue(result.boundary_blocked)
        self.assertEqual(result.calls, 6)  # 3 rounds * 2 calls each
        summary = summarize_path(result, self.scale)
        self.assertIn("round 1", summary)
        self.assertIn("anchor score 6.5", summary)

    def test_suggest_attaches_parsed_suggestions_and_cost(self) -> None:
        comparator = FakeComparator(lambda s, a: "tie" if a.score == 6.5 else "win")
        client = ScriptedClient([
            {"suggestions": ["Develop the main argument with a concrete example.", "Fix subject-verb agreement in paragraph two."]},
        ])
        engine = AnchorRankEngine(client, self.pool, self.scale, self.prompter, comparator=comparator, scheduler="binary_search")
        result = engine.rank_and_suggest(self.sample)
        self.assertEqual(len(result.suggestions), 2)
        self.assertEqual(result.suggestion_calls, 1)
        self.assertEqual(result.suggestion_prompt_tokens + result.suggestion_completion_tokens, 20)
        self.assertIsNone(result.suggestion_error)
        self.assertIn("score=6.5", client.prompts[0])
        self.assertIn("interval=6.5-6.5", client.prompts[0])

    def test_suggest_retries_then_reports_failure(self) -> None:
        client = ScriptedClient(["not json", "still not json", "nope"])
        engine = AnchorRankEngine(client, self.pool, self.scale, self.prompter,
                                  comparator=FakeComparator(lambda s, a: "win"), scheduler="binary_search")
        result = engine.rank_and_suggest(self.sample)
        self.assertEqual(result.suggestions, [])
        self.assertEqual(result.suggestion_calls, 2)  # one call + one parse retry
        self.assertIn("unparseable suggestions", result.suggestion_error or "")

    def test_suggest_records_client_exception(self) -> None:
        client = ScriptedClient([RuntimeError("timeout")])
        engine = AnchorRankEngine(client, self.pool, self.scale, self.prompter,
                                  comparator=FakeComparator(lambda s, a: "win"), scheduler="binary_search")
        result = engine.rank_and_suggest(self.sample)
        self.assertEqual(result.suggestions, [])
        self.assertIn("RuntimeError", result.suggestion_error or "")

    def test_no_suggestion_template(self) -> None:
        prompter = TemplatePrompter(PromptTemplates("C {{text_a}} {{text_b}}", "A {{text}}"), self.scale, dimension="q")
        engine = AnchorRankEngine(ScriptedClient([]), self.pool, self.scale, prompter,
                                  comparator=FakeComparator(lambda s, a: "win"), scheduler="binary_search")
        result = engine.rank_and_suggest(self.sample)
        self.assertEqual(result.suggestion_error, "prompter has no diagnostic or suggestion template")


if __name__ == "__main__":
    unittest.main()
