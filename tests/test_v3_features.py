"""Offline tests for 0.3.0: reasoned default verdicts, coarse-to-fine ranker, tie recheck, CLI."""
from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from _fakes import FakeComparator, ScriptedClient, seven_level_pool
from anchor_rank.cli import main
from anchor_rank.comparator import BidirectionalComparator, ComparisonParseError
from anchor_rank.engine import AnchorRankEngine
from anchor_rank.llm import (
    default_system_prompt,
    minimal_system_prompt,
    reasoned_system_prompt,
)
from anchor_rank.models import Anchor, AnchorPool, Sample
from anchor_rank.parsing import parse_coarse_band, parse_local_ranking, parse_winner
from anchor_rank.prompts import (
    DEFAULT_ABSOLUTE_TEMPLATE,
    DEFAULT_COMPARISON_TEMPLATE,
    DEFAULT_DIAGNOSTIC_TEMPLATE,
    PromptTemplates,
    TemplatePrompter,
)
from anchor_rank.scheduler import (
    DEFAULT_SCHEDULER,
    SCHEDULER_REGISTRY,
    BinarySearchRanker,
    CoarseToFineRanker,
    create_scheduler,
    make_coarse_bands,
)


class ReasonedParsingTests(unittest.TestCase):
    def test_reason_first_prose_then_json(self) -> None:
        reply = 'Text A is more precise and better supported.\n{"winner":"A","reason":"more precise"}'
        self.assertEqual(parse_winner(reply), ("A", "more precise"))
        reply = 'B stays focused.\n{"winner": "B", "reason": "clearer focus"}'
        self.assertEqual(parse_winner(reply), ("B", "clearer focus"))
        reply = 'Both are equivalent.\n```json\n{"winner":"tie","reason":"equal"}\n```'
        self.assertEqual(parse_winner(reply), ("tie", "equal"))

    def test_prose_plus_final_verdict_line(self) -> None:
        winner, reason = parse_winner("Text A gives a sharper argument.\nFinal verdict: A")
        self.assertEqual(winner, "A")
        self.assertIn("sharper argument", reason)
        self.assertEqual(parse_winner("Winner is B")[0], "B")

    def test_malformed_returns_none(self) -> None:
        for raw in ("", "   ", "I cannot decide.", "maybe", None):
            self.assertIsNone(parse_winner(raw))

    def test_coarse_band_parsing(self) -> None:
        self.assertEqual(parse_coarse_band('{"band": 2, "reason": "x"}', 4), 1)
        self.assertEqual(parse_coarse_band('{"band": "Band 3"}', 4), 2)
        self.assertEqual(parse_coarse_band('The second band fits.\n{"bucket": 2}', 4), 1)
        self.assertEqual(parse_coarse_band("Band 4", 4), 3)
        self.assertEqual(parse_coarse_band('{"band": 0}', 4), 0)
        self.assertIsNone(parse_coarse_band('{"band": 5}', 4))
        self.assertIsNone(parse_coarse_band('{"band": 2}', 1))
        self.assertIsNone(parse_coarse_band("no idea", 4))
        self.assertIsNone(parse_coarse_band("", 4))

    def test_local_ranking_parsing_variants(self) -> None:
        ids = ["a", "b", "c"]
        v, reason = parse_local_ranking(
            '{"reason": "close but ahead", "verdicts": [{"anchor": "a", "result": "win"},'
            ' {"anchor": "b", "result": "loss"}, {"anchor": "c", "result": "tie"}]}',
            ids,
        )
        self.assertEqual(v, {"a": "win", "b": "loss", "c": "tie"})
        self.assertEqual(reason, "close but ahead")
        v, reason = parse_local_ranking(
            'Overall slightly weaker.\n{"reason": "r", "verdicts": {"a": "win", "b": 0, "c": "平局"}}', ids
        )
        self.assertEqual(v, {"a": "win", "b": "loss", "c": "tie"})
        self.assertEqual(reason, "r")
        v, reason = parse_local_ranking('{"a": "loss", "b": "win", "c": "loss"}', ids)
        self.assertEqual(v, {"a": "loss", "b": "win", "c": "loss"})
        v, _ = parse_local_ranking('{"results": [{"anchor_id": "a", "winner": "B"},'
                                   ' {"anchor_id": "b", "winner": "A"}, {"anchor_id": "c", "winner": "tie"}]}', ids)
        self.assertEqual(v, {"a": "loss", "b": "win", "c": "tie"})

    def test_local_ranking_rejects_missing_anchor_or_garbage(self) -> None:
        self.assertIsNone(parse_local_ranking('{"verdicts": [{"anchor": "a", "result": "win"}]}', ["a", "b"]))
        self.assertIsNone(parse_local_ranking("not json", ["a"]))
        self.assertIsNone(parse_local_ranking('{"verdicts": [{"anchor": "a", "result": "maybe"}]}', ["a"]))
        self.assertIsNone(parse_local_ranking("{}", ["a"]))


class ReasonedComparatorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.pool, self.scale, _ = seven_level_pool()
        self.prompter = TemplatePrompter(
            PromptTemplates(DEFAULT_COMPARISON_TEMPLATE, DEFAULT_ABSOLUTE_TEMPLATE), self.scale, dimension="quality"
        )
        self.sample = Sample("s1", "candidate body")
        self.anchor = Anchor("a", "anchor body", 6.0)

    def test_default_is_reasoned_not_minimal(self) -> None:
        client = ScriptedClient([
            'A is clearer.\n{"winner":"A","reason":"clearer"}',
            'B is clearer.\n{"winner":"B","reason":"clearer reverse"}',
        ])
        comp = BidirectionalComparator(client, self.prompter)
        self.assertFalse(comp.minimal)
        self.assertEqual(comp.system_prompt, reasoned_system_prompt())
        self.assertNotEqual(comp.system_prompt, minimal_system_prompt())
        result = comp.compare(self.sample, self.anchor)
        self.assertEqual(result.outcome, "win")
        self.assertEqual(result.forward.reason, "clearer")
        self.assertEqual(result.reverse.reason, "clearer reverse")
        self.assertEqual(client.max_tokens_calls, [None, None])
        self.assertEqual(client.systems, [reasoned_system_prompt()] * 2)
        for prompt in client.prompts:
            self.assertIn("FIRST write one or two short sentences", prompt)
            self.assertIn("no markdown fence", prompt)

    def test_reasoned_parse_retry_then_success(self) -> None:
        client = ScriptedClient([
            "thinking without a verdict", '{"winner":"A","reason":"retry ok"}',
            '{"winner":"B","reason":"rev"}',
        ])
        comp = BidirectionalComparator(client, self.prompter, max_parse_retries=1)
        result = comp.compare(self.sample, self.anchor)
        self.assertEqual(result.outcome, "win")
        self.assertEqual(result.forward.parse_retries, 1)
        self.assertEqual(result.forward.calls, 2)
        self.assertEqual(client.calls, 3)
        self.assertIn("could not be parsed", client.prompts[1])
        self.assertIn('{"winner":"A|B|tie"', client.prompts[1])

    def test_reasoned_parse_exhaustion_raises(self) -> None:
        client = ScriptedClient(["nope", "still nope"])
        comp = BidirectionalComparator(client, self.prompter, max_parse_retries=1)
        with self.assertRaises(ComparisonParseError):
            comp.compare(self.sample, self.anchor)
        self.assertEqual(client.calls, 2)

    def test_minimal_opt_in_uses_letter_prompt_and_token_cap(self) -> None:
        client = ScriptedClient(["A", "B"])
        comp = BidirectionalComparator(client, self.prompter, minimal=True)
        self.assertTrue(comp.minimal)
        self.assertEqual(comp.system_prompt, minimal_system_prompt())
        result = comp.compare(self.sample, self.anchor)
        self.assertEqual(result.outcome, "win")
        self.assertEqual(client.max_tokens_calls, [16, 16])
        self.assertIn("ONLY one letter", client.prompts[0])

    def test_max_tokens_forwarded_for_reasoned_mode(self) -> None:
        client = ScriptedClient([
            '{"winner":"tie","reason":"x"}', '{"winner":"tie","reason":"y"}',
        ])
        comp = BidirectionalComparator(client, self.prompter, max_tokens=300)
        result = comp.compare(self.sample, self.anchor)
        self.assertEqual(result.outcome, "tie")
        self.assertTrue(result.locked)
        self.assertEqual(client.max_tokens_calls, [300, 300])


def _prompter(scale) -> TemplatePrompter:
    return TemplatePrompter(
        PromptTemplates(
            DEFAULT_COMPARISON_TEMPLATE, DEFAULT_ABSOLUTE_TEMPLATE, diagnostic=DEFAULT_DIAGNOSTIC_TEMPLATE
        ),
        scale,
        dimension="quality",
    )


class CoarseToFineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.pool, self.scale, self.anchors = seven_level_pool()
        self.prompter = _prompter(self.scale)
        self.sample = Sample("s1", "candidate body")

    def test_make_coarse_bands_covers_every_level(self) -> None:
        bands = make_coarse_bands(self.pool.score_levels, 4)
        self.assertEqual(len(bands), 4)
        self.assertEqual([(b["low"], b["high"]) for b in bands],
                         [(5.0, 5.5), (6.0, 6.5), (7.0, 7.5), (8.0, 8.0)])
        self.assertEqual([b["band"] for b in bands], [1, 2, 3, 4])
        self.assertEqual(make_coarse_bands([6.0], 4)[0]["label"], "6")
        self.assertEqual(len(make_coarse_bands(self.pool.score_levels, 2)), 2)
        self.assertEqual(make_coarse_bands([], 4), [])

    def _run(self, replies, **kw):
        client = ScriptedClient(replies)
        ranker = CoarseToFineRanker(client=client, prompter=self.prompter, **kw)
        comparator = BidirectionalComparator(client, self.prompter)
        result = ranker.rank(self.sample, self.pool, comparator, self.scale)
        return result, client

    def test_two_calls_place_candidate_and_keep_reasons(self) -> None:
        result, client = self._run([
            {"band": 2, "reason": "solid mid-range quality"},
            {"reason": "ahead of both mid anchors, behind the upper one", "verdicts": [
                {"anchor": "a_6.0", "result": "win"},
                {"anchor": "a_6.5", "result": "win"},
                {"anchor": "a_7.0", "result": "loss"},
            ]},
        ])
        self.assertEqual(client.calls, 2)
        self.assertEqual(client.systems[0], default_system_prompt())
        self.assertEqual(client.systems[1], reasoned_system_prompt())
        self.assertEqual(client.max_tokens_calls, [120, 240])
        self.assertIn("Band 2: score 6 to 6.5", client.prompts[0])
        self.assertIn("Band 4: score 8", client.prompts[0])
        for aid in ("a_6.0", "a_6.5", "a_7.0"):
            self.assertIn(f"[Anchor {aid} | score", client.prompts[1])
        self.assertEqual(result.scheduler, "coarse_to_fine")
        self.assertEqual(result.interval, (6.5, 7.0))
        self.assertEqual(result.raw_estimate, 6.75)
        self.assertEqual(result.predicted_score, 7.0)
        self.assertFalse(result.locked)
        self.assertFalse(result.tied)
        self.assertEqual(result.path, [])
        self.assertEqual(result.calls, 2)
        self.assertEqual(result.total_tokens, 40)
        self.assertEqual(result.comparisons, 3)
        coarse = result.coarse
        self.assertEqual(coarse["band"], 2)
        self.assertEqual(coarse["band_count"], 4)
        self.assertEqual(coarse["reason"], "solid mid-range quality")
        self.assertEqual(coarse["local_reason"], "ahead of both mid anchors, behind the upper one")
        self.assertEqual(coarse["local_anchor_ids"], ["a_6.0", "a_6.5", "a_7.0"])
        self.assertEqual(coarse["calls"], 1)
        self.assertEqual(coarse["local_calls"], 1)
        self.assertEqual(len(result.local_verdicts), 3)
        from anchor_rank.engine import summarize_path

        text = summarize_path(result, self.scale)
        self.assertIn("coarse band 2/4", text)
        self.assertIn("ahead of both mid anchors", text)
        self.assertIn("local vs anchor a_6.5", text)

    def test_tie_locks_at_tied_anchor_level(self) -> None:
        result, _ = self._run([
            {"band": 2, "reason": "mid"},
            {"reason": "close", "verdicts": [
                {"anchor": "a_6.0", "result": "tie"},
                {"anchor": "a_6.5", "result": "tie"},
                {"anchor": "a_7.0", "result": "tie"},
            ]},
        ])
        self.assertEqual(result.interval, (6.5, 6.5))
        self.assertEqual(result.raw_estimate, 6.5)
        self.assertEqual(result.predicted_score, 6.5)
        self.assertTrue(result.locked)
        self.assertTrue(result.tied)

    def test_only_wins_extrapolate_one_step(self) -> None:
        result, _ = self._run([
            {"band": 3, "reason": "high"},
            {"reason": "beats all", "verdicts": [
                {"anchor": "a_7.0", "result": "win"},
                {"anchor": "a_7.5", "result": "win"},
                {"anchor": "a_8.0", "result": "win"},
            ]},
        ])
        self.assertEqual(result.interval, (8.0, 8.5))
        self.assertEqual(result.raw_estimate, 8.25)
        self.assertEqual(result.predicted_score, 8.5)
        self.assertFalse(result.locked)

    def test_only_losses_extrapolate_one_step(self) -> None:
        result, _ = self._run([
            {"band": 1, "reason": "low"},
            {"reason": "loses to all", "verdicts": [
                {"anchor": "a_5.0", "result": "loss"},
                {"anchor": "a_5.5", "result": "loss"},
                {"anchor": "a_6.0", "result": "loss"},
            ]},
        ])
        self.assertEqual(result.interval, (4.5, 5.0))
        self.assertEqual(result.raw_estimate, 4.75)
        self.assertEqual(result.predicted_score, 5.0)
        self.assertFalse(result.locked)

    def test_wins_and_losses_bracket_ignores_side_tie(self) -> None:
        result, _ = self._run([
            {"band": 2, "reason": "mid"},
            {"reason": "bracketed", "verdicts": [
                {"anchor": "a_6.0", "result": "win"},
                {"anchor": "a_6.5", "result": "loss"},
                {"anchor": "a_7.0", "result": "tie"},
            ]},
        ])
        self.assertEqual(result.interval, (6.0, 6.5))
        self.assertEqual(result.raw_estimate, 6.25)
        self.assertEqual(result.predicted_score, 6.5)
        self.assertFalse(result.locked)
        self.assertFalse(result.tied)

    def test_coarse_retry_and_fallback_band(self) -> None:
        result, client = self._run([
            "unparseable first try",
            {"band": 1, "reason": "low after retry"},
            {"reason": "r", "verdicts": [
                {"anchor": "a_5.0", "result": "win"},
                {"anchor": "a_5.5", "result": "tie"},
                {"anchor": "a_6.0", "result": "loss"},
            ]},
        ])
        self.assertEqual(client.calls, 3)
        self.assertIn("could not be parsed", client.prompts[1])
        self.assertEqual(result.coarse["band"], 1)
        self.assertEqual(result.coarse["calls"], 2)
        self.assertIsNone(result.coarse["error"])
        self.assertEqual(result.interval, (5.0, 6.0))
        self.assertEqual(result.predicted_score, 5.5)

    def test_local_retry_then_unparseable_falls_back_to_band(self) -> None:
        result, client = self._run([
            {"band": 2, "reason": "mid"},
            "bad local reply",
            "still bad local reply",
        ], max_parse_retries=1)
        self.assertEqual(client.calls, 3)
        self.assertIn("could not be parsed", client.prompts[2])
        self.assertIsNotNone(result.coarse["local_error"])
        self.assertEqual(result.local_verdicts, [])
        self.assertEqual(result.interval, (6.0, 6.5))
        self.assertEqual(result.predicted_score, 6.5)
        self.assertEqual(result.coarse["local_calls"], 2)
        self.assertEqual(result.comparisons, 0)

    def test_unparseable_coarse_falls_back_to_middle_band(self) -> None:
        result, client = self._run([
            "garbage coarse", "garbage coarse 2",
            {"reason": "r", "verdicts": [
                {"anchor": "a_7.0", "result": "win"},
                {"anchor": "a_7.5", "result": "loss"},
                {"anchor": "a_8.0", "result": "loss"},
            ]},
        ], max_parse_retries=1)
        self.assertIsNotNone(result.coarse["error"])
        self.assertEqual(result.coarse["band"], 3)
        self.assertEqual(result.coarse["calls"], 2)
        self.assertEqual(result.interval, (7.0, 7.5))
        self.assertEqual(client.calls, 3)

    def test_default_scheduler_registry(self) -> None:
        self.assertEqual(DEFAULT_SCHEDULER, "coarse_to_fine")
        self.assertIs(SCHEDULER_REGISTRY["coarse_to_fine"], CoarseToFineRanker)
        self.assertIsInstance(create_scheduler(), CoarseToFineRanker)
        self.assertIsInstance(create_scheduler("binary_search", tie_recheck=False), BinarySearchRanker)
        with self.assertRaises(ValueError):
            create_scheduler("nope")
        with self.assertRaises(ValueError):
            CoarseToFineRanker(coarse_bands=1)


class TieRecheckTests(unittest.TestCase):
    def setUp(self) -> None:
        anchors = [
            Anchor(f"a{lv:.1f}_{j}", f"anchor {lv} #{j}", lv)
            for lv in [5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0]
            for j in (1, 2)
        ]
        self.pool = AnchorPool("two_per_level", anchors)
        _, self.scale, _ = seven_level_pool()
        self.sample = Sample("s1", "candidate body")

    def test_tie_swaps_to_alternate_anchor_and_continues(self) -> None:
        seen = {"n": 0}

        def decision(sample, anchor):
            if abs(anchor.score - 6.5) < 1e-9:
                seen["n"] += 1
                return "tie" if seen["n"] == 1 else "win"
            return "loss"

        comp = FakeComparator(decision)
        result = BinarySearchRanker().rank(self.sample, self.pool, comp, self.scale)
        self.assertTrue(result.tie_recheck_triggered)
        self.assertEqual(result.tie_recheck_count, 1)
        self.assertFalse(result.locked)
        self.assertFalse(result.tied)
        self.assertEqual(len(result.path), 4)
        first, recheck = result.path[0], result.path[1]
        self.assertEqual(first.outcome, "tie")
        self.assertTrue(recheck.tie_recheck)
        self.assertEqual(recheck.replaces_anchor_id, first.anchor_id)
        self.assertEqual(recheck.anchor_score, 6.5)
        self.assertNotEqual(recheck.anchor_id, first.anchor_id)
        self.assertEqual(recheck.outcome, "win")
        self.assertEqual([step.anchor_score for step in result.path], [6.5, 6.5, 7.5, 7.0])
        self.assertEqual(result.interval, (6.5, 7.0))
        self.assertEqual(result.raw_estimate, 6.75)
        self.assertEqual(result.predicted_score, 7.0)
        payload = result.to_dict()
        self.assertTrue(payload["tie_recheck_triggered"])
        self.assertEqual(payload["tie_recheck_count"], 1)
        self.assertTrue(payload["path"][1]["tie_recheck"])
        self.assertFalse(payload["path"][0]["tie_recheck"])

    def test_double_tie_locks_level_after_recheck(self) -> None:
        comp = FakeComparator(lambda s, a: "tie" if abs(a.score - 6.5) < 1e-9 else "win")
        result = BinarySearchRanker().rank(self.sample, self.pool, comp, self.scale)
        self.assertEqual(len(result.path), 2)
        self.assertTrue(result.tie_recheck_triggered)
        self.assertEqual(result.tie_recheck_count, 1)
        self.assertTrue(result.locked)
        self.assertTrue(result.tied)
        self.assertFalse(result.boundary_blocked)
        self.assertEqual(result.interval, (6.5, 6.5))
        self.assertEqual(result.predicted_score, 6.5)
        self.assertEqual({step.anchor_score for step in result.path}, {6.5})
        self.assertNotEqual(result.path[0].anchor_id, result.path[1].anchor_id)

    def test_single_anchor_level_locks_without_recheck(self) -> None:
        pool, scale, _ = seven_level_pool()
        comp = FakeComparator(lambda s, a: "tie" if abs(a.score - 6.5) < 1e-9 else "win")
        result = BinarySearchRanker().rank(self.sample, pool, comp, scale)
        self.assertEqual(len(result.path), 1)
        self.assertFalse(result.tie_recheck_triggered)
        self.assertEqual(result.tie_recheck_count, 0)
        self.assertTrue(result.locked)
        self.assertTrue(result.tied)

    def test_tie_recheck_disabled_locks_immediately(self) -> None:
        comp = FakeComparator(lambda s, a: "tie" if abs(a.score - 6.5) < 1e-9 else "win")
        result = BinarySearchRanker(tie_recheck=False).rank(self.sample, self.pool, comp, self.scale)
        self.assertEqual(len(result.path), 1)
        self.assertLessEqual(len(comp.calls), 1)
        self.assertFalse(result.tie_recheck_triggered)
        self.assertTrue(result.locked)
        self.assertTrue(result.tied)
        self.assertEqual(result.interval, (6.5, 6.5))


class EngineV3Tests(unittest.TestCase):
    def setUp(self) -> None:
        self.pool, self.scale, _ = seven_level_pool()
        self.prompter = _prompter(self.scale)
        self.sample = Sample("s1", "candidate body")

    def test_default_engine_runs_coarse_to_fine_then_diagnose(self) -> None:
        client = ScriptedClient([
            {"band": 2, "reason": "mid"},
            {"reason": "local reason", "verdicts": [
                {"anchor": "a_6.0", "result": "win"},
                {"anchor": "a_6.5", "result": "win"},
                {"anchor": "a_7.0", "result": "loss"},
            ]},
            {"suggestions": ["Tighten the opening claim.", "Add one concrete example."]},
        ])
        engine = AnchorRankEngine(client, self.pool, self.scale, self.prompter)
        self.assertEqual(engine.comparator.system_prompt, reasoned_system_prompt())
        result = engine.rank_and_suggest(self.sample)
        self.assertEqual(result.scheduler, "coarse_to_fine")
        self.assertEqual(result.predicted_score, 7.0)
        self.assertEqual(result.calls, 2)
        self.assertEqual(result.suggestion_calls, 1)
        self.assertEqual(result.grand_total_tokens, result.total_tokens + result.diagnostic_total_tokens)
        self.assertEqual(len(result.suggestions), 2)
        self.assertEqual([d["id"] for d in result.diagnostic_anchors], ["a_6.0", "a_6.5"])
        self.assertIn("coarse band 2/4", client.prompts[2])
        self.assertIn("local vs anchor a_6.5", client.prompts[2])
        self.assertIn("Tighten", result.suggestions[0])

    def test_rank_alone_spends_no_diagnostic_call(self) -> None:
        client = ScriptedClient([
            {"band": 2, "reason": "mid"},
            {"reason": "local", "verdicts": [
                {"anchor": "a_6.0", "result": "win"},
                {"anchor": "a_6.5", "result": "win"},
                {"anchor": "a_7.0", "result": "loss"},
            ]},
        ])
        engine = AnchorRankEngine(client, self.pool, self.scale, self.prompter)
        result = engine.rank(self.sample)
        self.assertEqual(client.calls, 2)
        self.assertEqual(result.suggestion_calls, 0)
        self.assertEqual(result.suggestions, [])
        self.assertEqual(result.diagnostic_anchors, [])

    def test_minimal_opt_in_binary_search_end_to_end(self) -> None:
        client = ScriptedClient(["A", "B", "A", "B", "A", "B"])
        engine = AnchorRankEngine(
            client, self.pool, self.scale, self.prompter,
            scheduler="binary_search", minimal_comparisons=True,
        )
        self.assertTrue(engine.comparator.minimal)
        result = engine.rank(self.sample)
        self.assertEqual(result.scheduler, "binary_search")
        self.assertEqual(result.predicted_score, 8.0)
        self.assertTrue(result.locked)
        self.assertTrue(result.boundary_blocked)
        self.assertTrue(result.boundary_recheck_triggered)
        self.assertFalse(result.tie_recheck_triggered)
        self.assertEqual(result.calls, 6)
        self.assertEqual(client.calls, 6)
        self.assertEqual(set(client.max_tokens_calls), {16})
        self.assertEqual(set(client.systems), {minimal_system_prompt()})


class CLITests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.pool, self.scale, self.anchors = seven_level_pool()
        self.anchors_path = self.dir / "anchors.jsonl"
        self._write(self.anchors_path, [a.to_dict() for a in self.pool.anchors])

    def tearDown(self) -> None:
        self.tmp.cleanup()

    @staticmethod
    def _write(path: Path, rows) -> None:
        path.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
        )

    @staticmethod
    def _read(path: Path) -> list[dict]:
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    @staticmethod
    def _factory(replies, sink):
        class _Client:
            def __init__(self, base_url, api_key, model, **kwargs):
                self.inner = ScriptedClient(replies)
                sink.append({"base_url": base_url, "api_key": api_key, "model": model,
                             "kwargs": kwargs, "client": self.inner})

            def complete(self, prompt, system=None, max_tokens=None):
                return self.inner.complete(prompt, system=system, max_tokens=max_tokens)

        return _Client

    def test_rank_coarse_to_fine_writes_jsonl_and_summary(self) -> None:
        samples = self.dir / "samples.jsonl"
        self._write(samples, [
            {"id": "s1", "text": "body one", "label": 7.0},
            {"id": "s2", "text": "body two"},
        ])
        replies = [
            {"band": 2, "reason": "mid"},
            {"reason": "bracket", "verdicts": [
                {"anchor": "a_6.0", "result": "win"},
                {"anchor": "a_6.5", "result": "win"},
                {"anchor": "a_7.0", "result": "loss"},
            ]},
            {"band": 1, "reason": "low"},
            {"reason": "low bracket", "verdicts": [
                {"anchor": "a_5.0", "result": "win"},
                {"anchor": "a_5.5", "result": "loss"},
                {"anchor": "a_6.0", "result": "loss"},
            ]},
        ]
        sink: list[dict] = []
        out = self.dir / "out.jsonl"
        buf = io.StringIO()
        argv = [
            "rank", "--anchors", str(self.anchors_path), "--samples", str(samples),
            "--out", str(out), "--model", "fake-model", "--base-url", "http://fake/v1",
            "--dimension", "quality", "--step", "0.5", "--scale-min", "1.0", "--scale-max", "9.0",
        ]
        with mock.patch("anchor_rank.cli.OpenAICompatibleClient", self._factory(replies, sink)):
            with redirect_stdout(buf):
                code = main(argv)
        self.assertEqual(code, 0)
        self.assertEqual(len(sink), 1)
        self.assertEqual(sink[0]["model"], "fake-model")
        self.assertEqual(sink[0]["base_url"], "http://fake/v1")
        rows = self._read(out)
        self.assertEqual([row["id"] for row in rows], ["s1", "s2"])
        self.assertEqual(rows[0]["predicted_score"], 7.0)
        self.assertEqual(rows[0]["interval"], [6.5, 7.0])
        self.assertEqual(rows[0]["label"], 7.0)
        self.assertEqual(rows[0]["scheduler"], "coarse_to_fine")
        self.assertEqual(rows[0]["calls"], 2)
        self.assertEqual(rows[1]["predicted_score"], 5.5)
        self.assertNotIn("label", rows[1])
        summary = json.loads(buf.getvalue())
        self.assertEqual(summary["command"], "rank")
        self.assertEqual(summary["ok"], 2)
        self.assertEqual(summary["failed"], 0)
        self.assertEqual(summary["scheduler"], "coarse_to_fine")

    def test_rank_binary_search_minimal_flag(self) -> None:
        samples = self.dir / "one.jsonl"
        self._write(samples, [{"id": "s1", "text": "candidate body"}])
        replies = ["A", "B", "A", "B", "A", "B"]
        sink: list[dict] = []
        out = self.dir / "out_bs.jsonl"
        buf = io.StringIO()
        argv = [
            "rank", "--scheduler", "binary_search", "--minimal",
            "--anchors", str(self.anchors_path), "--samples", str(samples),
            "--out", str(out), "--model", "fake-model", "--base-url", "http://fake/v1",
            "--step", "0.5", "--scale-min", "1.0", "--scale-max", "9.0",
        ]
        with mock.patch("anchor_rank.cli.OpenAICompatibleClient", self._factory(replies, sink)):
            with redirect_stdout(buf):
                code = main(argv)
        self.assertEqual(code, 0)
        rows = self._read(out)
        self.assertEqual(rows[0]["scheduler"], "binary_search")
        self.assertEqual(rows[0]["predicted_score"], 8.0)
        self.assertTrue(rows[0]["locked"])
        self.assertTrue(rows[0]["boundary_blocked"])
        self.assertTrue(rows[0]["boundary_recheck_triggered"])
        self.assertEqual(rows[0]["calls"], 6)
        client = sink[0]["client"]
        self.assertEqual(client.max_tokens_calls, [16] * 6)
        self.assertEqual(set(client.systems), {minimal_system_prompt()})

    def test_calibrate_command_writes_clean_pool_and_report(self) -> None:
        pool_path = self.dir / "noisy_pool.jsonl"
        self._write(pool_path, [
            {"id": "l1", "text": "low one", "score": 5.0},
            {"id": "l2", "text": "low two", "score": 5.0},
            {"id": "h1", "text": "high one", "score": 6.0},
            {"id": "h2", "text": "high two", "score": 6.0},
        ])
        pair = [{"winner": "A", "reason": "higher is better"}, {"winner": "B", "reason": "higher reverse"}]
        replies = pair * 4
        sink: list[dict] = []
        out = self.dir / "calibrated.jsonl"
        report = self.dir / "calibration_report.json"
        buf = io.StringIO()
        argv = [
            "calibrate", "--anchors", str(pool_path), "--out", str(out), "--report", str(report),
            "--model", "fake-model", "--base-url", "http://fake/v1", "--dimension", "quality",
            "--conflict-threshold", "0.5", "--min-comparisons", "1",
        ]
        with mock.patch("anchor_rank.cli.OpenAICompatibleClient", self._factory(replies, sink)):
            with redirect_stdout(buf):
                code = main(argv)
        self.assertEqual(code, 0)
        rows = self._read(out)
        self.assertEqual(len(rows), 4)
        self.assertEqual({row["id"] for row in rows}, {"l1", "l2", "h1", "h2"})
        payload = json.loads(report.read_text(encoding="utf-8"))
        self.assertEqual(payload["candidate_count"], 4)
        self.assertEqual(payload["kept_count"], 4)
        self.assertEqual(payload["removed"], [])
        self.assertEqual(payload["spearman_before"], 1.0)
        summary = json.loads(buf.getvalue())
        self.assertEqual(summary["command"], "calibrate")
        self.assertEqual(summary["anchors_in"], 4)
        self.assertEqual(summary["anchors_out"], 4)
        self.assertEqual(summary["removed"], [])

    def test_missing_credentials_exits_nonzero(self) -> None:
        out = self.dir / "x.jsonl"
        argv = [
            "rank", "--anchors", str(self.anchors_path), "--samples", str(self.anchors_path),
            "--out", str(out),
        ]
        env = {"ANCHOR_RANK_BASE_URL": "", "ANCHOR_RANK_MODEL": ""}
        with mock.patch.dict(os.environ, env):
            with self.assertRaises(SystemExit) as ctx:
                with redirect_stdout(io.StringIO()):
                    main(argv)
        self.assertNotEqual(ctx.exception.code, 0)
        self.assertFalse(out.exists())

    def test_module_entry_point_reports_version(self) -> None:
        env = dict(os.environ)
        env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
        proc = subprocess.run(
            [sys.executable, "-m", "anchor_rank", "--version"],
            capture_output=True, text=True, env=env,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("anchor-rank 0.3.0", proc.stdout.strip())
