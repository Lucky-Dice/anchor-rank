"""Shared offline fakes for the test suite (no network, no real model)."""
from __future__ import annotations

from typing import Any, Callable

from anchor_rank.llm import LLMResponse
from anchor_rank.models import (
    Anchor,
    ComparisonResult,
    OrderJudgment,
    Outcome,
    Sample,
)
from anchor_rank.scale import ScoreScale


def make_response(content: str, *, prompt_tokens: int = 12, completion_tokens: int = 8) -> LLMResponse:
    return LLMResponse(
        content=content,
        model="fake-model",
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
        latency_s=0.001,
        calls=1,
        finish_reason="stop",
    )


class ScriptedClient:
    """Returns queued replies (or raises queued exceptions) and records prompts."""

    def __init__(self, replies: list[Any]) -> None:
        self.replies = list(replies)
        self.prompts: list[str] = []
        self.systems: list[str | None] = []
        self.max_tokens_calls: list[int | None] = []
        self.calls = 0

    def complete(self, prompt: str, system: str | None = None, max_tokens: int | None = None) -> LLMResponse:
        self.prompts.append(prompt)
        self.systems.append(system)
        self.max_tokens_calls.append(max_tokens)
        self.calls += 1
        if not self.replies:
            raise AssertionError("ScriptedClient ran out of replies")
        reply = self.replies.pop(0)
        if isinstance(reply, BaseException):
            raise reply
        if isinstance(reply, dict):
            import json

            return make_response(json.dumps(reply))
        if isinstance(reply, tuple):
            content, pt, ct = reply
            return make_response(content, prompt_tokens=pt, completion_tokens=ct)
        return make_response(str(reply))


class FakeComparator:
    """Comparator whose outcome is a pure function of the anchor and sample id."""

    def __init__(self, decision: Callable[[Sample, Anchor], str]) -> None:
        self.decision = decision
        self.calls: list[tuple[str, str, float, int]] = []

    def compare(self, sample: Sample, anchor: Anchor, round_index: int = 0) -> ComparisonResult:
        self.calls.append((sample.id, anchor.id, anchor.score, round_index))
        outcome = self.decision(sample, anchor)
        if outcome not in {Outcome.WIN.value, Outcome.LOSS.value, Outcome.TIE.value}:
            raise ValueError(f"bad fake outcome: {outcome!r}")
        judgment = OrderJudgment(
            order="candidate_first",
            candidate_slot="A",
            winner_slot="A" if outcome == Outcome.WIN.value else ("B" if outcome == Outcome.LOSS.value else "tie"),
            candidate_result=outcome,
            reason=f"fake reason vs {anchor.id}",
        )
        reverse = OrderJudgment(
            order="anchor_first",
            candidate_slot="B",
            winner_slot="B" if outcome == Outcome.WIN.value else ("A" if outcome == Outcome.LOSS.value else "tie"),
            candidate_result=outcome,
            reason=f"fake reverse reason vs {anchor.id}",
        )
        return ComparisonResult(
            sample_id=sample.id,
            anchor_id=anchor.id,
            anchor_score=anchor.score,
            anchor_label=anchor.label,
            round_index=round_index,
            outcome=outcome,
            forward=judgment,
            reverse=reverse,
            locked=outcome == Outcome.TIE.value,
            tied_due_to_flip=False,
            calls=2,
            prompt_tokens=20,
            completion_tokens=10,
            latency_s=0.0,
        )


def seven_level_pool() -> tuple[Any, ScoreScale, list[Anchor]]:
    from anchor_rank.models import AnchorPool

    scale = ScoreScale(
        min_score=1.0, max_score=9.0, step=0.5, decimals=1,
        labels={x: f"Level {x:.1f}" for x in [5.0 + 0.5 * i for i in range(7)]},
        unit="point",
    )
    anchors = [
        Anchor(id=f"a_{score:.1f}", text=f"anchor text {score}", score=score, label=f"Level {score:.1f}")
        for score in [5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0]
    ]
    return AnchorPool(name="test_pool", anchors=anchors), scale, anchors
