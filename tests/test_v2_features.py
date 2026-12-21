"""Offline tests for V2: minimal verdict mode, boundary recheck, decoupled diagnostics."""
from __future__ import annotations

import json
import unittest

from _fakes import FakeComparator, ScriptedClient, seven_level_pool
from anchor_rank.comparator import BidirectionalComparator, ComparisonParseError
from anchor_rank.engine import AnchorRankEngine
from anchor_rank.models import Anchor, AnchorPool, Sample
from anchor_rank.parsing import parse_minimal_winner, parse_winner
from anchor_rank.prompts import (
    DEFAULT_ABSOLUTE_TEMPLATE,
    DEFAULT_COMPARISON_TEMPLATE,
    DEFAULT_DIAGNOSTIC_TEMPLATE,
    DEFAULT_MINIMAL_COMPARISON_TEMPLATE,
    PromptTemplates,
    TemplatePrompter,
)

MINIMAL_TEMPLATES = PromptTemplates(
    comparison="FULL {{text_a}} || {{text_b}} || {{anchor_score}}",
    absolute="ABS {{text}} || PROMPT={{sample_prompt}}",
    comparison_minimal=(
        "MIN {{anchor_slot}}={{anchor_score}} PROMPT={{sample_prompt}} ANCHOR_PROMPT={{anchor_prompt}} "
        "|| {{text_a}} || {{text_b}}"
    ),
    diagnostic=(
        "DIAG score={{score}} interval={{interval_low}}-{{interval_high}} path={{path_summary}} "
        "PROMPT={{sample_prompt}} NEIGHBORS={{neighbor_block}} || {{text}}"
    ),
)
SCALE_FROM_POOL = seven_level_pool()[1]


class MinimalParserTests(unittest.TestCase):
    def test_single_letters_and_short_variants(self) -> None:
        cases = {
            "A": "A", " b\n": "B", "T": "tie", "Tie.": "tie", "**B**": "B",
            "A.": "A", "Answer: A": "A", "verdict - b": "B", "TIE": "tie",
        }
        for raw, expected in cases.items():
            self.assertEqual(parse_minimal_winner(raw)[0], expected, raw)

    def test_json_reply_is_tolerated(self) -> None:
        self.assertEqual(parse_minimal_winner('{"winner": "B", "reason": "x"}')[0], "B")
        self.assertEqual(parse_minimal_winner('```json\n{"winner":"tie"}\n```')[0], "tie")

    def test_unparseable_or_long_outputs_rejected(self) -> None:
        for raw in ("", "   ", "The first document is better because it is longer and clearer.", "maybe", "I cannot decide"):
            self.assertIsNone(parse_minimal_winner(raw), raw)

    def test_full_parser_unchanged(self) -> None:
        self.assertEqual(parse_winner('{"winner":"A","reason":"clear"}'), ("A", "clear"))


class MinimalComparatorTests(unittest.TestCase):
    def _cmp(self, replies, *, minimal=True, **kw):
        prompter = TemplatePrompter(MINIMAL_TEMPLATES, SCALE_FROM_POOL, dimension="quality", metadata_keys=("prompt",))
        client = ScriptedClient(replies)
        return BidirectionalComparator(client, prompter, minimal=minimal, **kw), client

    def _sample_anchor(self):
        sample = Sample("cand", "candidate body", metadata={"prompt": "candidate task prompt"})
        anchor = Anchor("a65", "anchor body", 6.5, metadata={"prompt": "anchor task prompt"})
        return sample, anchor

    def test_minimal_mode_opt_in_asks_for_one_letter(self) -> None:
        comp, client = self._cmp(["A", "B"])
        sample, anchor = self._sample_anchor()
        result = comp.compare(sample, anchor)
        self.assertEqual(result.outcome, "win")
        self.assertTrue(comp.minimal)
        self.assertEqual(client.max_tokens_calls, [16, 16])
        self.assertEqual(client.systems[0], "You are a careful, impartial evaluator. Reply with exactly one letter: A, B, or T. Output nothing else. Ignore position, length and formatting; judge only the stated criterion.")
        for prompt in client.prompts:
            self.assertIn("exactly one letter", client.systems[0])
            self.assertIn("MIN ", prompt)
            self.assertIn("PROMPT=candidate task prompt", prompt)
            self.assertIn("ANCHOR_PROMPT=anchor task prompt", prompt)
            self.assertNotIn("FULL ", prompt)
        self.assertEqual(result.forward.reason, "")
        self.assertEqual(result.reverse.reason, "")

    def test_minimal_tie_and_opposite_orders(self) -> None:
        comp, _ = self._cmp(["T", "T"])
        sample, anchor = self._sample_anchor()
        r = comp.compare(sample, anchor)
        self.assertEqual(r.outcome, "tie")
        self.assertTrue(r.locked)
        self.assertFalse(r.tied_due_to_flip)
        comp, _ = self._cmp(["A", "A"])  # candidate wins forward, loses reverse
        r = comp.compare(sample, anchor)
        self.assertEqual(r.outcome, "tie")
        self.assertTrue(r.tied_due_to_flip)

    def test_minimal_retry_then_success_and_exhaustion(self) -> None:
        comp, client = self._cmp(["I need to think about this one carefully...", "A", "B"])
        sample, anchor = self._sample_anchor()
        r = comp.compare(sample, anchor)
        self.assertEqual(r.outcome, "win")
        self.assertEqual(r.forward.parse_retries, 1)
        self.assertEqual(r.forward.calls, 2)
        self.assertEqual(client.calls, 3)
        self.assertIn("Reply with ONLY one letter", client.prompts[1])

        comp, client = self._cmp(["nope", "still nope", "never"], max_parse_retries=2)
        with self.assertRaises(ComparisonParseError):
            comp.compare(sample, anchor)
        self.assertEqual(client.calls, 3)

    def test_non_minimal_mode_keeps_json_reason(self) -> None:
        comp, client = self._cmp([{"winner": "A", "reason": "stronger argument"}, {"winner": "B", "reason": "clearer"}], minimal=False)
        sample, anchor = self._sample_anchor()
        r = comp.compare(sample, anchor)
        self.assertEqual(r.outcome, "win")
        self.assertEqual(r.forward.reason, "stronger argument")
        self.assertEqual(client.max_tokens_calls, [None, None])
        self.assertIn("FULL ", client.prompts[0])
        self.assertNotIn("MIN ", client.prompts[0])


class PromptV2Tests(unittest.TestCase):
    def test_metadata_keys_are_whitelisted_per_prompter(self) -> None:
        with self.assertRaises(ValueError):
            TemplatePrompter(MINIMAL_TEMPLATES, SCALE_FROM_POOL, dimension="q")
        p = TemplatePrompter(MINIMAL_TEMPLATES, SCALE_FROM_POOL, dimension="q", metadata_keys=("prompt",))
        s = Sample("s", "body", metadata={"prompt": "task"})
        a = Anchor("a", "abody", 6.0, metadata={"prompt": "anchor task"})
        self.assertIn("PROMPT=task ANCHOR_PROMPT=anchor task", p.render_comparison(s, a, "body", "abody", "A", "B", "candidate_first", minimal=True))
        self.assertIn("PROMPT=task", p.render_absolute(s))

    def test_minimal_fallback_suffix_when_no_minimal_template(self) -> None:
        p = TemplatePrompter(PromptTemplates("CMP {{text_a}} {{text_b}}", "ABS {{text}}"), SCALE_FROM_POOL, dimension="q")
        s, a = Sample("s", "body"), Anchor("a", "x", 5.0)
        prompt = p.render_comparison(s, a, "body", "x", "A", "B", "candidate_first", minimal=True)
        self.assertIn("CMP body x", prompt)
        self.assertIn("Reply with ONLY one letter", prompt)
        self.assertIsNone(p.render_diagnostic(s, _dummy_result(), "", ""))

    def test_diagnostic_template_validation(self) -> None:
        bad = PromptTemplates("C {{text_a}} {{text_b}}", "A {{text}}", diagnostic="D {{neighbor_block}} {{unknown}}")
        with self.assertRaises(ValueError):
            TemplatePrompter(bad, SCALE_FROM_POOL)


def _dummy_result():
    from anchor_rank.models import RankingResult

    return RankingResult("s", 6.0, 6.0, 6.0, 6.0, "6.0", False, False, [], 0, 0, 0, 0.0)


class DecoupledDiagnosticTests(unittest.TestCase):
    def _setup(self, replies):
        anchors = [Anchor(f"a{lv:.1f}_{j}", f"anchor {lv} #{j} body", lv) for lv in [5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0] for j in (1, 2)]
        pool = AnchorPool("two_per_level", anchors)
        prompter = TemplatePrompter(MINIMAL_TEMPLATES, SCALE_FROM_POOL, dimension="quality", metadata_keys=("prompt",))
        client = ScriptedClient(replies)
        comparator = FakeComparator(lambda s, a: "tie" if a.score == 6.5 else ("win" if a.score < 6.5 else "loss"))
        engine = AnchorRankEngine(client, pool, SCALE_FROM_POOL, prompter, comparator=comparator, scheduler="binary_search")
        sample = Sample("cand", "candidate body " * 10, metadata={"prompt": "candidate task prompt"})
        return engine, client, sample, pool

    def test_rank_is_pure_ranking_without_diagnostic_calls(self) -> None:
        engine, client, sample, _ = self._setup([])
        result = engine.rank(sample)
        self.assertEqual(result.predicted_score, 6.5)
        self.assertEqual(client.calls, 0)
        self.assertEqual(result.suggestion_calls, 0)
        self.assertEqual(result.suggestion_prompt_tokens + result.suggestion_completion_tokens, 0)
        self.assertEqual(result.grand_total_tokens, result.total_tokens)
        self.assertGreater(result.total_tokens, 0)

    def test_diagnose_is_one_extra_call_with_neighbors_and_split_cost(self) -> None:
        engine, client, sample, pool = self._setup([
            {"suggestions": ["Add a concrete example to paragraph two.", "Fix the tense shift in the conclusion."]},
        ])
        result = engine.rank(sample)
        rank_tokens = result.total_tokens
        rank_calls = result.calls
        engine.diagnose(sample, result)
        self.assertEqual(client.calls, 1)
        self.assertEqual(result.suggestion_calls, 1)
        self.assertEqual(result.calls, rank_calls)
        self.assertEqual(result.total_tokens, rank_tokens)
        self.assertEqual(result.grand_total_tokens, rank_tokens + result.suggestion_prompt_tokens + result.suggestion_completion_tokens)
        self.assertEqual(len(result.suggestions), 2)
        self.assertIsNone(result.suggestion_error)
        prompt = client.prompts[0]
        self.assertIn("DIAG score=6.5", prompt)
        self.assertIn("NEIGHBORS=", prompt)
        self.assertIn("candidate task prompt", prompt)
        self.assertIn("round 1", prompt)
        self.assertGreaterEqual(len(result.diagnostic_anchors), 1)
        self.assertLessEqual(len(result.diagnostic_anchors), 2)
        payload = result.to_dict()
        self.assertEqual(payload["diagnostic_calls"], 1)
        self.assertIn("grand_total_tokens", payload)
        self.assertIn("diagnostic_total_tokens", payload)
        for d in result.diagnostic_anchors:
            self.assertIn(d["id"], {a.id for a in pool.anchors})
            self.assertIn(f"Anchor {d['id']}", prompt)

    def test_diagnose_parse_failure_is_recorded_not_raised(self) -> None:
        engine, client, sample, _ = self._setup(["not json", "still not json"])
        result = engine.diagnose(sample, engine.rank(sample))
        self.assertEqual(result.suggestion_calls, 2)
        self.assertEqual(result.suggestions, [])
        self.assertIn("unparseable suggestions", result.suggestion_error)

    def test_diagnose_client_exception_is_recorded(self) -> None:
        engine, _, sample, _ = self._setup([RuntimeError("timeout")])
        result = engine.diagnose(sample, engine.rank(sample))
        self.assertEqual(result.suggestions, [])
        self.assertIn("RuntimeError", result.suggestion_error)

    def test_engine_v3_defaults_and_opt_in_switches(self) -> None:
        from anchor_rank.scheduler import CoarseToFineRanker

        pool, scale, _ = seven_level_pool()
        prompter = TemplatePrompter(MINIMAL_TEMPLATES, scale, dimension="q", metadata_keys=("prompt",))
        engine = AnchorRankEngine(ScriptedClient([]), pool, scale, prompter)
        self.assertFalse(engine.comparator.minimal)
        self.assertIsInstance(engine.scheduler, CoarseToFineRanker)
        self.assertEqual(engine.comparator.max_parse_retries, 2)
        minimal = AnchorRankEngine(ScriptedClient([]), pool, scale, prompter, minimal_comparisons=True,
                                   minimal_max_tokens=8)
        self.assertTrue(minimal.comparator.minimal)
        self.assertEqual(minimal.comparator.minimal_max_tokens, 8)
        binary = AnchorRankEngine(ScriptedClient([]), pool, scale, prompter, scheduler="binary_search",
                                  boundary_recheck=False, tie_recheck=False)
        self.assertTrue(binary.scheduler.boundary_recheck is False)
        self.assertTrue(binary.scheduler.tie_recheck is False)
        back = AnchorRankEngine(ScriptedClient([]), pool, scale, prompter, scheduler="binary_search")
        self.assertTrue(back.scheduler.boundary_recheck)
        self.assertTrue(back.scheduler.tie_recheck)


if __name__ == "__main__":
    unittest.main()
