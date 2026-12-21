"""Offline tests for template rendering and single-pass substitution."""
from __future__ import annotations

import unittest

from anchor_rank.models import Anchor, Sample
from anchor_rank.prompts import (
    PromptTemplates,
    TemplatePrompter,
    render_template,
    validate_template,
)
from anchor_rank.scale import ScoreScale

SCALE = ScoreScale(1.0, 9.0, 0.5, decimals=1, unit="point")


class PromptTests(unittest.TestCase):
    def test_single_pass_does_not_expand_user_text(self) -> None:
        template = 'Evaluate {{text}} on {{min_score}}-{{max_score}}. Return {"ok": true}.'
        rendered = render_template(template, {"text": "literal {{min_score}} inside", "min_score": "1.0", "max_score": "9.0"})
        self.assertIn("literal {{min_score}} inside", rendered)
        self.assertIn("on 1.0-9.0", rendered)
        self.assertIn('{"ok": true}', rendered)

    def test_unknown_placeholder_rejected(self) -> None:
        with self.assertRaises(ValueError):
            validate_template("compare {{text_a}} and {{text_b}} {{unknown}}", "comparison", {"text_a", "text_b"}, {"text_a", "text_b"})

    def test_missing_required_placeholder_rejected(self) -> None:
        with self.assertRaises(ValueError):
            validate_template("only {{text_a}}", "comparison", {"text_a", "text_b"}, {"text_a", "text_b"})

    def test_empty_template_rejected(self) -> None:
        with self.assertRaises(ValueError):
            validate_template("  ", "comparison", {"text_a"}, {"text_a"})

    def test_prompter_renders_all_three_kinds(self) -> None:
        templates = PromptTemplates(
            comparison="CMP {{text_a}} | {{text_b}} | {{candidate_slot}}/{{anchor_slot}} | {{anchor_score}} | {{dimension}} | {{min_score}}",
            absolute="ABS {{text}} | {{step}} | {{unit}}",
            suggestion="SUG {{score}} {{interval_low}}-{{interval_high}} {{path_summary}} | {{text}}",
        )
        prompter = TemplatePrompter(templates, SCALE, dimension="clarity")
        sample = Sample("s", "candidate body")
        anchor = Anchor("a", "anchor body", 6.5, label="Mid")
        cmp_prompt = prompter.render_comparison(sample, anchor, "candidate body", "anchor body", "A", "B", "candidate_first")
        self.assertIn("CMP candidate body | anchor body | A/B | 6.5 | clarity | 1.0", cmp_prompt)
        abs_prompt = prompter.render_absolute(sample)
        self.assertIn("ABS candidate body | 0.5 | point", abs_prompt)
        from anchor_rank.models import RankingResult

        result = RankingResult(
            sample_id="s", predicted_score=6.5, raw_estimate=6.5, interval_low=6.0, interval_high=7.0,
            predicted_label="6.5", locked=False, tied=False, path=[], calls=0,
            prompt_tokens=0, completion_tokens=0, latency_s=0.0,
        )
        sug = prompter.render_suggestion(sample, result, "round 1: ...")
        self.assertIn("SUG 6.5 6.0-7.0 round 1: ... | candidate body", sug)

    def test_prompter_without_suggestion_returns_none(self) -> None:
        prompter = TemplatePrompter(PromptTemplates("A {{text_a}} {{text_b}}", "B {{text}}"), SCALE, dimension="x")
        from anchor_rank.models import RankingResult

        result = RankingResult("s", 5.0, 5.0, 5.0, 5.0, "5.0", False, False, [], 0, 0, 0, 0.0)
        self.assertIsNone(prompter.render_suggestion(Sample("s", "t"), result, ""))


if __name__ == "__main__":
    unittest.main()
