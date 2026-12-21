"""Generic prompt templates and a renderer for applications to specialize.

Templates use double-brace placeholders such as ``{{text_a}}`` so that literal
JSON braces inside templates stay untouched. This module carries no
domain-specific wording; applications supply their own templates.

Templates:
  * ``comparison`` - default comparison: brief reason first, then JSON verdict;
  * ``comparison_minimal`` - opt-in verdict-only prompt (single letter);
  * ``coarse`` - one cheap coarse-band localization call (CoarseToFineRanker);
  * ``local_ranking`` - one local ranking call over 2-4 anchors with a brief reason;
  * ``diagnostic`` - one optional post-ranking call that receives neighbouring anchors.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Sequence

from .models import Anchor, RankingResult, Sample
from .scale import ScoreScale

PLACEHOLDER_RE = re.compile(r"\{\{([a-zA-Z_][a-zA-Z0-9_]*)\}\}")

COMPARISON_VARS = {
    "text_a", "text_b", "candidate_slot", "anchor_slot", "anchor_score",
    "anchor_label", "dimension", "min_score", "max_score", "step", "unit",
}
ABSOLUTE_VARS = {"text", "dimension", "min_score", "max_score", "step", "unit"}
COARSE_VARS = ABSOLUTE_VARS | {"bands"}
LOCAL_RANKING_VARS = {"text", "anchors", "dimension", "min_score", "max_score", "step", "unit"}
SUGGESTION_VARS = {
    "text", "score", "interval_low", "interval_high", "path_summary",
    "dimension", "min_score", "max_score", "step", "unit",
}
DIAGNOSTIC_VARS = SUGGESTION_VARS | {"neighbor_block"}

DEFAULT_COMPARISON_TEMPLATE = """You are an impartial evaluator. Compare Text A and Text B and decide which one is stronger on the criterion below.

Criterion:
{{dimension}}

Reference anchor: {{anchor_slot}} is a reference item whose known score is {{anchor_score}} ({{anchor_label}}). The other text is the candidate being placed. Use the reference score to calibrate your standard, but judge which text is actually stronger. Slot letters carry no meaning and are randomized between calls.

Rules:
1. Judge the content on the criterion, not on position, length or surface style.
2. Choose "tie" only when the two texts are genuinely indistinguishable on balance.
3. FIRST write one or two short sentences naming the decisive differences on the criterion (at most 45 words).
4. THEN, on a new line, output ONLY the final verdict as one valid JSON object, with no markdown fence:
{"winner": "A" or "B" or "tie", "reason": "one short sentence"}

[Text A]
{{text_a}}

[Text B]
{{text_b}}
"""

DEFAULT_MINIMAL_COMPARISON_TEMPLATE = """You are an impartial evaluator. Compare Text A and Text B on the criterion below and pick the stronger one.

Criterion: {{dimension}}
Reference anchor: {{anchor_slot}} has known score {{anchor_score}} ({{anchor_label}}); the other text is the candidate being placed. Use that reference to calibrate your standard, but judge which text is actually stronger. Slot letters are randomized and carry no meaning. Ignore position, length and surface style. Reply T only if the two texts are truly indistinguishable.

Reply with ONLY one letter, no explanation, no punctuation:
A if Text A is stronger, B if Text B is stronger, T if they are equal.

[Text A]
{{text_a}}

[Text B]
{{text_b}}
"""

DEFAULT_ABSOLUTE_TEMPLATE = """You are an impartial evaluator. Read the text and assign an absolute score on the scale below.

Criterion:
{{dimension}}

Scoring scale: {{min_score}} to {{max_score}} in steps of {{step}} ({{unit}}).

Return ONLY one valid JSON object, with no markdown fence and no extra text:
{"score": a number from {{min_score}} to {{max_score}} in steps of {{step}}, "reason": "one short sentence naming the decisive strengths or weaknesses"}

[Text]
{{text}}
"""

DEFAULT_COARSE_TEMPLATE = """You are an impartial evaluator. Place the text in one coarse band of the scale below.

Criterion:
{{dimension}}

Scale: {{min_score}} to {{max_score}} in steps of {{step}} ({{unit}}).
Coarse bands:
{{bands}}

Rules:
1. Judge the content on the criterion; ignore length and surface style.
2. Pick the band that best matches the overall quality of the text.
3. FIRST write one short sentence justifying the band (at most 25 words), then on a new line output ONLY one valid JSON object, with no markdown fence:
{"band": <band number from the list>, "reason": "one short sentence"}

[Text]
{{text}}
"""

DEFAULT_LOCAL_RANKING_TEMPLATE = """You are an impartial evaluator. Compare the candidate text with EACH reference anchor below. Each anchor has a known score on the {{min_score}} to {{max_score}} scale (step {{step}} {{unit}}).

Criterion:
{{dimension}}

Anchors:
{{anchors}}

Rules:
1. Compare the candidate with each anchor on the criterion; ignore position, length and surface style.
2. Weigh the decisive difference for each pair, then give a verdict: "win" if the candidate is stronger than that anchor, "loss" if weaker, "tie" only if genuinely indistinguishable.
3. FIRST write one or two short sentences summing up the comparisons (at most 45 words), then on a new line output ONLY one valid JSON object, with no markdown fence:
{"reason": "one or two short sentences", "verdicts": [{"anchor": "<anchor id>", "result": "win" or "loss" or "tie"}]}

[Anchor list]
{{anchors}}

[Candidate]
{{text}}
"""

DEFAULT_DIAGNOSTIC_TEMPLATE = """You are a careful reviewer. A candidate text was placed on the score scale below by an anchor-ranking procedure. Use the ranking outcome and the neighbouring reference anchors to write concrete revision advice.

Criterion:
{{dimension}}

Placement: estimated score {{score}} on a {{min_score}} to {{max_score}} scale (step {{step}} {{unit}}); plausible interval {{interval_low}} to {{interval_high}}.
Ranking path: {{path_summary}}

Neighbouring reference anchors (the candidate was compared against these reference items):
{{neighbor_block}}

Task: give 3 to 4 concrete, prioritised revision suggestions that would most improve THIS candidate text. Name specific problems or features of the candidate and what the higher-scoring neighbour does better. Avoid generic advice.

Return ONLY one valid JSON object, with no markdown fence and no extra text:
{"suggestions": ["suggestion one", "suggestion two", "suggestion three"]}

[Candidate text]
{{text}}
"""

_MINIMAL_SUFFIX = (
    "\n\nOVERRIDE THE OUTPUT FORMAT ABOVE. Reply with ONLY one letter and nothing else: "
    "A if Text A is stronger, B if Text B is stronger, T if they are truly equal."
)
LOCAL_RETRY_SUFFIX = (
    "\n\nYour previous reply could not be parsed. Reply with ONLY one valid JSON object: "
    '{"reason":"one short sentence","verdicts":[{"anchor":"<anchor id>","result":"win|loss|tie"}]} '
    "with one entry for EVERY listed anchor id. No markdown, no extra text."
)
COARSE_RETRY_SUFFIX = (
    "\n\nYour previous reply could not be parsed. Reply with ONLY one valid JSON object: "
    '{"band": <band number from the list>, "reason": "one short sentence"}. No markdown, no extra text.'
)


def render_template(template: str, values: dict[str, Any]) -> str:
    """Single-pass placeholder substitution; substituted text is never re-expanded."""
    def repl(match: re.Match[str]) -> str:
        key = match.group(1)
        return str(values.get(key, match.group(0)))

    return PLACEHOLDER_RE.sub(repl, template)


def validate_template(template: str, name: str, required: set[str], allowed: set[str]) -> None:
    if not isinstance(template, str) or not template.strip():
        raise ValueError(f"prompts.{name} must be a non-empty string")
    found = set(PLACEHOLDER_RE.findall(template))
    unknown = found - allowed
    if unknown:
        raise ValueError(f"prompts.{name} uses unknown placeholder(s): {sorted(unknown)}")
    missing = required - found
    if missing:
        raise ValueError(f"prompts.{name} is missing required placeholder(s): {sorted(missing)}")


@dataclass
class PromptTemplates:
    comparison: str
    absolute: str
    suggestion: str | None = None
    comparison_minimal: str | None = None
    diagnostic: str | None = None
    coarse: str | None = None
    local_ranking: str | None = None


@dataclass
class TemplatePrompter:
    """Render application-specific templates for the kernel.

    ``metadata_keys`` whitelists scalar metadata fields that templates may use
    as ``{{sample_<key>}}`` and ``{{anchor_<key>}}``.
    """

    templates: PromptTemplates
    scale: ScoreScale
    dimension: str = ""
    extra_context: dict[str, str] = field(default_factory=dict)
    metadata_keys: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        self.metadata_keys = tuple(str(k) for k in (self.metadata_keys or ()))
        meta = {f"sample_{k}" for k in self.metadata_keys} | {f"anchor_{k}" for k in self.metadata_keys}
        sample_meta = {f"sample_{k}" for k in self.metadata_keys}
        validate_template(self.templates.comparison, "comparison", {"text_a", "text_b"}, COMPARISON_VARS | meta)
        validate_template(self.templates.absolute, "absolute", {"text"}, ABSOLUTE_VARS | sample_meta)
        if self.templates.suggestion is not None:
            validate_template(self.templates.suggestion, "suggestion", {"text"}, SUGGESTION_VARS | sample_meta)
        if self.templates.comparison_minimal is not None:
            validate_template(self.templates.comparison_minimal, "comparison_minimal", {"text_a", "text_b"}, COMPARISON_VARS | meta)
        if self.templates.diagnostic is not None:
            validate_template(self.templates.diagnostic, "diagnostic", {"text"}, DIAGNOSTIC_VARS | sample_meta)
        if self.templates.coarse is not None:
            validate_template(self.templates.coarse, "coarse", {"text", "bands"}, COARSE_VARS | sample_meta)
        if self.templates.local_ranking is not None:
            validate_template(self.templates.local_ranking, "local_ranking", {"text", "anchors"}, LOCAL_RANKING_VARS | sample_meta)

    def _base(self) -> dict[str, Any]:
        values = dict(self.extra_context)
        values.setdefault("dimension", self.dimension)
        values.update({
            "min_score": self.scale.format(self.scale.min_score),
            "max_score": self.scale.format(self.scale.max_score),
            "step": f"{self.scale.step:g}",
            "unit": self.scale.unit,
        })
        return values

    def _metadata(self, sample: Sample, anchor: Anchor | None = None) -> dict[str, Any]:
        values: dict[str, Any] = {}
        for key in self.metadata_keys:
            raw = sample.metadata.get(key, "")
            values[f"sample_{key}"] = "" if raw is None else str(raw)
            if anchor is not None:
                raw_a = anchor.metadata.get(key, "")
                values[f"anchor_{key}"] = "" if raw_a is None else str(raw_a)
        return values

    def render_comparison(
        self,
        sample: Sample,
        anchor: Anchor,
        text_a: str,
        text_b: str,
        candidate_slot: str,
        anchor_slot: str,
        order: str,
        *,
        minimal: bool = False,
    ) -> str:
        values = self._base()
        values.update(self._metadata(sample, anchor))
        values.update({
            "text_a": text_a,
            "text_b": text_b,
            "candidate_slot": candidate_slot,
            "anchor_slot": anchor_slot,
            "anchor_score": self.scale.format(anchor.score),
            "anchor_label": anchor.label if anchor.label is not None else self.scale.label_for(anchor.score),
            "order": order,
        })
        if minimal:
            if self.templates.comparison_minimal is not None:
                return render_template(self.templates.comparison_minimal, values)
            return render_template(self.templates.comparison, values) + _MINIMAL_SUFFIX
        return render_template(self.templates.comparison, values)

    def render_absolute(self, sample: Sample, text: str | None = None) -> str:
        values = self._base()
        values.update(self._metadata(sample))
        values["text"] = sample.text if text is None else text
        return render_template(self.templates.absolute, values)

    def render_coarse(self, sample: Sample, bands: Sequence[dict[str, Any]]) -> str:
        template = self.templates.coarse or DEFAULT_COARSE_TEMPLATE
        values = self._base()
        values.update(self._metadata(sample))
        values["text"] = sample.text
        values["bands"] = format_coarse_bands(bands)
        return render_template(template, values)

    def render_local_ranking(self, sample: Sample, anchors: Sequence[Anchor], excerpt_chars: int = 1600) -> str:
        template = self.templates.local_ranking or DEFAULT_LOCAL_RANKING_TEMPLATE
        values = self._base()
        values.update(self._metadata(sample))
        values["text"] = sample.text
        values["anchors"] = format_anchors_for_ranking(anchors, excerpt_chars=excerpt_chars)
        return render_template(template, values)

    def render_suggestion(self, sample: Sample, result: RankingResult, path_summary: str) -> str | None:
        if self.templates.suggestion is None:
            return None
        values = self._base()
        values.update(self._metadata(sample))
        values.update({
            "text": sample.text,
            "score": self.scale.format(result.predicted_score),
            "interval_low": self.scale.format(result.interval_low),
            "interval_high": self.scale.format(result.interval_high),
            "path_summary": path_summary,
        })
        return render_template(self.templates.suggestion, values)

    def render_diagnostic(
        self,
        sample: Sample,
        result: RankingResult,
        path_summary: str,
        neighbor_block: str,
    ) -> str | None:
        template = self.templates.diagnostic
        if template is None:
            return None
        values = self._base()
        values.update(self._metadata(sample))
        values.update({
            "text": sample.text,
            "score": self.scale.format(result.predicted_score),
            "interval_low": self.scale.format(result.interval_low),
            "interval_high": self.scale.format(result.interval_high),
            "path_summary": path_summary,
            "neighbor_block": neighbor_block,
        })
        return render_template(template, values)


def format_coarse_bands(bands: Sequence[dict[str, Any]]) -> str:
    """Render coarse bands as numbered lines (1-based numbers shown to the model)."""
    lines: list[str] = []
    for i, band in enumerate(bands, start=1):
        number = band.get("band", i)
        low, high = float(band["low"]), float(band["high"])
        label = band.get("label")
        span = f"score {low:g}" if abs(high - low) < 1e-9 else f"score {low:g} to {high:g}"
        lines.append(f"- Band {number}: {span}" + (f" ({label})" if label else ""))
    return "\n".join(lines)


def format_anchors_for_ranking(anchors: Sequence[Anchor], excerpt_chars: int = 1600) -> str:
    """Render anchors (id, score, optional label and excerpt) for the local ranking call."""
    blocks: list[str] = []
    for anchor in anchors:
        text = anchor.text.strip()
        if excerpt_chars and len(text) > excerpt_chars:
            text = text[:excerpt_chars].rstrip() + " ..."
        label = f" ({anchor.label})" if anchor.label else ""
        blocks.append(f"[Anchor {anchor.id} | score {anchor.score:g}{label}]\n{text}")
    return "\n\n".join(blocks) if blocks else "(none available)"


def format_neighbor_anchors(
    neighbors: Sequence[tuple[Anchor, str]],
    excerpt_chars: int = 1200,
) -> str:
    """Render neighbouring anchors for the diagnostic prompt (score, note, excerpt)."""
    blocks: list[str] = []
    for anchor, note in neighbors:
        text = anchor.text.strip()
        if len(text) > excerpt_chars:
            text = text[:excerpt_chars].rstrip() + " ..."
        blocks.append(
            f"- Anchor {anchor.id} | score {anchor.score:g}"
            + (f" | {note}" if note else "")
            + f"\n{text}"
        )
    return "\n\n".join(blocks) if blocks else "(none available)"
