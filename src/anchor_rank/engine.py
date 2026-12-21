"""High-level orchestration: ranking kernel plus optional post-ranking diagnostics.

The ranking phase and the diagnostic phase are decoupled:
  * ``rank(sample)`` runs only the configured ranking strategy (pure ranking);
  * ``diagnose(sample, result)`` spends one extra call (plus a parse-only retry
    if the reply is malformed) to produce revision suggestions from the
    candidate, the placement and at most two neighbouring anchors.
"""
from __future__ import annotations

import hashlib
from typing import Any

from .comparator import BidirectionalComparator
from .llm import default_system_prompt
from .models import Anchor, AnchorPool, Outcome, RankingResult, Sample
from .parsing import parse_suggestions
from .prompts import (
    DEFAULT_ABSOLUTE_TEMPLATE,
    DEFAULT_COARSE_TEMPLATE,
    DEFAULT_COMPARISON_TEMPLATE,
    DEFAULT_DIAGNOSTIC_TEMPLATE,
    DEFAULT_LOCAL_RANKING_TEMPLATE,
    DEFAULT_MINIMAL_COMPARISON_TEMPLATE,
    PromptTemplates,
    TemplatePrompter,
    format_neighbor_anchors,
)
from .scale import ScoreScale
from .scheduler import DEFAULT_SCHEDULER, CoarseToFineRanker, create_scheduler


def summarize_path(result: RankingResult, scale: ScoreScale) -> str:
    parts: list[str] = []
    if result.coarse:
        c = result.coarse
        low = scale.format(float(c.get("low", 0.0)))
        high = scale.format(float(c.get("high", 0.0)))
        head = f"coarse band {c.get('band')}/{c.get('band_count')} (score {low}-{high})"
        if c.get("reason"):
            head += f": {c.get('reason')}"
        parts.append(head)
        for v in result.local_verdicts:
            parts.append(
                f"local vs anchor {v.get('anchor_id')} (score {scale.format(float(v.get('anchor_score', 0.0)))}): "
                f"{v.get('candidate_result')}"
            )
        if c.get("local_reason"):
            parts.append(f"local reason: {c.get('local_reason')[:140]}")
        if c.get("error") or c.get("local_error"):
            parts.append(f"stage errors: {c.get('error') or c.get('local_error')}")
        return " | ".join(parts) if parts else "no comparisons were needed"
    for i, step in enumerate(result.path, start=1):
        reason = (step.forward.reason or step.reverse.reason or "")[:140]
        tags = []
        if step.boundary_recheck:
            tags.append("boundary recheck")
        if getattr(step, "tie_recheck", False):
            tags.append("tie recheck")
        tag = f" [{', '.join(tags)}]" if tags else ""
        tail = f"; reason: {reason}" if reason else ""
        parts.append(
            f"round {i}{tag}: anchor score {scale.format(step.anchor_score)} -> {step.outcome}; "
            f"forward={step.forward.candidate_result}, reverse={step.reverse.candidate_result}{tail}"
        )
    if result.boundary_blocked:
        parts.append("boundary recheck did not confirm the extreme verdict; level locked")
    return " | ".join(parts) if parts else "no comparisons were needed"


def _verdict_note(outcome: str, *, tie_recheck: bool = False, boundary_recheck: bool = False) -> str:
    base = {
        Outcome.WIN.value: "candidate beat this anchor",
        Outcome.LOSS.value: "candidate lost to this anchor",
        Outcome.TIE.value: "candidate tied with this anchor",
    }.get(outcome, "")
    tags = []
    if tie_recheck:
        tags.append("tie recheck")
    if boundary_recheck:
        tags.append("boundary recheck")
    if tags:
        base = f"{base} ({', '.join(tags)})".strip()
    return base


class AnchorRankEngine:
    """Assemble client, anchor pool, scale, prompts and scheduler.

    Defaults in 0.3.0:
      * comparator asks for a brief reason first, then a structured JSON verdict;
        pass ``minimal_comparisons=True`` for the opt-in single-letter mode;
      * scheduler is :class:`CoarseToFineRanker` (one cheap coarse-band call,
        then one local ranking call over 2-4 anchors); pass
        ``scheduler="binary_search"`` for the repaired binary search;
      * ``rank()`` performs pure ranking only; ``diagnose()`` (alias
        ``suggest()``) spends one optional extra call on revision advice.
    """

    def __init__(
        self,
        client: Any,
        pool: AnchorPool,
        scale: ScoreScale,
        prompter: Any | None = None,
        *,
        comparator: Any | None = None,
        scheduler: Any | None = None,
        scheduler_name: str | None = None,
        minimal_comparisons: bool = False,
        minimal_max_tokens: int = 16,
        max_tokens: int | None = None,
        max_parse_retries: int = 2,
        boundary_recheck: bool = True,
        tie_recheck: bool = True,
        pivot_strategy: str = "stable_hash",
        dimension: str = "",
        max_diagnostic_anchors: int = 2,
        diagnostic_max_tokens: int | None = None,
        diagnostic_retries: int = 1,
    ) -> None:
        self.client = client
        self.pool = pool
        self.scale = scale
        if prompter is None:
            prompter = TemplatePrompter(
                PromptTemplates(
                    comparison=DEFAULT_COMPARISON_TEMPLATE,
                    absolute=DEFAULT_ABSOLUTE_TEMPLATE,
                    comparison_minimal=DEFAULT_MINIMAL_COMPARISON_TEMPLATE,
                    diagnostic=DEFAULT_DIAGNOSTIC_TEMPLATE,
                    coarse=DEFAULT_COARSE_TEMPLATE,
                    local_ranking=DEFAULT_LOCAL_RANKING_TEMPLATE,
                ),
                scale,
                dimension=dimension,
            )
        self.prompter = prompter
        self.minimal_comparisons = bool(minimal_comparisons)
        self.boundary_recheck = bool(boundary_recheck)
        self.tie_recheck = bool(tie_recheck)
        self.max_parse_retries = int(max_parse_retries)
        if comparator is None:
            comparator = BidirectionalComparator(
                client, prompter,
                max_parse_retries=max_parse_retries,
                minimal=bool(minimal_comparisons),
                minimal_max_tokens=minimal_max_tokens,
                max_tokens=max_tokens,
            )
        self.comparator = comparator
        if isinstance(scheduler, str):
            scheduler_name, scheduler = scheduler, None
        if scheduler is None:
            key = scheduler_name or DEFAULT_SCHEDULER
            if key == "coarse_to_fine":
                scheduler = create_scheduler(key, client=client, prompter=prompter)
            else:
                scheduler = create_scheduler(
                    key,
                    pivot_strategy=pivot_strategy,
                    boundary_recheck=boundary_recheck,
                    tie_recheck=tie_recheck,
                )
        self.scheduler = scheduler
        self.scheduler_name = getattr(scheduler, "name", "custom")
        self.max_diagnostic_anchors = max(1, int(max_diagnostic_anchors))
        self.diagnostic_max_tokens = None if diagnostic_max_tokens is None else int(diagnostic_max_tokens)
        self.diagnostic_retries = max(0, int(diagnostic_retries))

    # ------------------------------------------------------------------ ranking
    def rank(self, sample: Sample) -> RankingResult:
        """Pure ranking: run the configured scheduler, spend no diagnostic call."""
        result = self.scheduler.rank(sample, self.pool, self.comparator, self.scale)
        result.scheduler = getattr(self.scheduler, "name", result.scheduler)
        return result

    # --------------------------------------------------------------- diagnostics
    def _diagnostic_anchors(self, sample: Sample, result: RankingResult) -> list[tuple[Anchor, str]]:
        limit = self.max_diagnostic_anchors
        by_id = {a.id: a for a in self.pool.anchors}
        notes: dict[str, str] = {}
        order: list[str] = []

        def remember(anchor_id: str | None, note: str) -> None:
            if not anchor_id or anchor_id not in by_id:
                return
            if anchor_id not in order:
                order.append(anchor_id)
            if note and anchor_id not in notes:
                notes[anchor_id] = note

        for step in result.path:
            remember(
                step.anchor_id,
                _verdict_note(
                    step.outcome,
                    tie_recheck=bool(getattr(step, "tie_recheck", False)),
                    boundary_recheck=bool(step.boundary_recheck),
                ),
            )
        for verdict in result.local_verdicts:
            remember(
                verdict.get("anchor_id"),
                _verdict_note(str(verdict.get("candidate_result", ""))),
            )

        chosen: list[tuple[Anchor, str]] = []
        seen: set[str] = set()
        lo = result.interval_low - self.scale.step - 1e-9
        hi = result.interval_high + self.scale.step + 1e-9
        for anchor_id in order:
            if len(chosen) >= limit:
                break
            anchor = by_id[anchor_id]
            if lo <= anchor.score <= hi:
                chosen.append((anchor, notes.get(anchor_id, "")))
                seen.add(anchor_id)
        close = sorted(self.pool.anchors, key=lambda a: (abs(a.score - result.predicted_score), a.id))
        for anchor in close:
            if len(chosen) >= limit:
                break
            if anchor.id in seen:
                continue
            chosen.append((anchor, notes.get(anchor.id, "nearest reference anchor")))
            seen.add(anchor.id)
        return chosen

    def diagnose(self, sample: Sample, result: RankingResult) -> RankingResult:
        """Attach revision suggestions to an existing ranking result (one extra call)."""
        result.suggestions = []
        result.suggestion_calls = 0
        result.suggestion_prompt_tokens = 0
        result.suggestion_completion_tokens = 0
        result.suggestion_error = None
        neighbors = self._diagnostic_anchors(sample, result)
        result.diagnostic_anchors = [
            {"id": anchor.id, "score": anchor.score, "label": anchor.label, "note": note}
            for anchor, note in neighbors
        ]
        path_summary = summarize_path(result, self.scale)
        neighbor_block = format_neighbor_anchors(neighbors)
        prompt = self.prompter.render_diagnostic(sample, result, path_summary, neighbor_block)
        if prompt is None:
            prompt = self.prompter.render_suggestion(sample, result, path_summary)
        if prompt is None:
            result.suggestion_error = "prompter has no diagnostic or suggestion template"
            return result
        calls_total = 0
        last_content = ""
        current = prompt
        for attempt in range(self.diagnostic_retries + 1):
            try:
                resp = self.client.complete(
                    current, system=default_system_prompt(), max_tokens=self.diagnostic_max_tokens
                )
                calls_total += max(1, int(resp.calls))
            except Exception as exc:  # noqa: BLE001
                calls_total += 1
                result.suggestion_calls = calls_total
                result.suggestion_error = f"{type(exc).__name__}: {exc}"
                return result
            result.suggestion_calls = calls_total
            result.suggestion_prompt_tokens += int(resp.prompt_tokens)
            result.suggestion_completion_tokens += int(resp.completion_tokens)
            last_content = resp.content
            parsed = parse_suggestions(resp.content)
            if parsed:
                result.suggestions = parsed
                result.suggestion_error = None
                return result
            if attempt < self.diagnostic_retries:
                current = (
                    prompt
                    + "\n\nYour previous reply could not be parsed. Reply with ONLY one valid JSON object: "
                    '{"suggestions": ["...", "...", "..."]}. No markdown, no extra text.'
                )
        result.suggestions = []
        result.suggestion_error = f"unparseable suggestions: {last_content[:160]!r}"
        return result

    suggest = diagnose

    def rank_and_suggest(self, sample: Sample) -> RankingResult:
        """Rank the sample, then attach revision suggestions in one extra call."""
        return self.diagnose(sample, self.rank(sample))
