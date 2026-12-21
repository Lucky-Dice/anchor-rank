"""Standard data structures shared by every domain."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any


def _as_float(value: Any, name: str = "value") -> float:
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric, got {value!r}") from exc


@dataclass
class Sample:
    """Any text item to be ranked, with an optional ground-truth label (never shown to a judge)."""

    id: str
    text: str
    label: float | None = None
    label_text: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.id = str(self.id)
        self.text = str(self.text)
        if not self.text.strip():
            raise ValueError(f"sample {self.id!r} has empty text")
        if self.label is not None:
            self.label = _as_float(self.label, "label")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Sample":
        label = data.get("label", data.get("score"))
        return cls(
            id=str(data.get("id", "sample")),
            text=str(data.get("text", "")),
            label=label,
            label_text=data.get("label_text"),
            metadata=dict(data.get("metadata") or {}),
        )

    def to_dict(self, include_text: bool = True) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": self.id,
            "label": self.label,
            "label_text": self.label_text,
            "metadata": self.metadata,
        }
        if include_text:
            out["text"] = self.text
        return out


@dataclass
class Anchor:
    """A reference text placed at a known score level."""

    id: str
    text: str
    score: float
    label: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.id = str(self.id)
        self.text = str(self.text)
        self.score = _as_float(self.score, "score")
        if not self.text.strip():
            raise ValueError(f"anchor {self.id!r} has empty text")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Anchor":
        if "text" not in data:
            raise ValueError(f"anchor {data.get('id', '?')!r} is missing 'text'")
        if "score" not in data:
            raise ValueError(f"anchor {data.get('id', '?')!r} is missing 'score'")
        return cls(
            id=str(data.get("id", f"anchor_{data['score']}")),
            text=str(data["text"]),
            score=_as_float(data["score"], "score"),
            label=None if data.get("label") is None else str(data["label"]),
            metadata=dict(data.get("metadata") or {}),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id, "text": self.text, "score": self.score,
            "label": self.label, "metadata": self.metadata,
        }


@dataclass
class AnchorPool:
    """Ordered reference anchors, optionally several per score level.

    A scheduler asks for one pivot per score level. When several anchors share a
    level, the pivot is chosen deterministically from the sample id so that the
    same sample always sees the same anchors while different samples rotate
    through the pool. A pool with one anchor per level is the simplest case.
    """

    name: str
    anchors: list[Anchor]

    def __post_init__(self) -> None:
        if not self.anchors:
            raise ValueError("anchor pool must not be empty")
        ids = [a.id for a in self.anchors]
        if len(set(ids)) != len(ids):
            raise ValueError("anchor ids must be unique within a pool")
        self.anchors = sorted(self.anchors, key=lambda a: (a.score, a.id))

    @property
    def score_levels(self) -> list[float]:
        return sorted({a.score for a in self.anchors})

    def anchors_at(self, score: float) -> list[Anchor]:
        return [a for a in self.anchors if abs(a.score - score) < 1e-9]

    def pivot_anchors(self, sample_id: str, strategy: str = "stable_hash") -> list[Anchor]:
        pivots: list[Anchor] = []
        for level in self.score_levels:
            group = self.anchors_at(level)
            if strategy == "first" or len(group) == 1:
                pivots.append(group[0])
            elif strategy == "stable_hash":
                digest = hashlib.sha256(f"{sample_id}|{level:.6f}".encode("utf-8")).digest()
                idx = int.from_bytes(digest[:8], "big") % len(group)
                pivots.append(group[idx])
            elif strategy == "median_length":
                lengths = sorted(len(a.text) for a in group)
                median = lengths[len(lengths) // 2]
                best = min(group, key=lambda a: (abs(len(a.text) - median), a.id))
                pivots.append(best)
            else:
                raise ValueError(f"unknown pivot strategy: {strategy!r}")
        return pivots

    @classmethod
    def from_list(cls, items: list[dict[str, Any]], name: str = "custom") -> "AnchorPool":
        if not isinstance(items, list):
            raise ValueError("anchors must be a list of objects with 'score' and 'text'")
        return cls(name=name, anchors=[Anchor.from_dict(item) for item in items])

    @classmethod
    def from_dict(cls, data: dict[str, Any], name: str | None = None) -> "AnchorPool":
        pool_name = name or str(data.get("name") or "custom")
        items = data.get("anchors")
        if items is None:
            raise ValueError("anchor JSON must contain an 'anchors' list")
        return cls.from_list(items, name=pool_name)

    @classmethod
    def from_file(cls, path: str | Path, name: str | None = None) -> "AnchorPool":
        p = Path(path)
        text = p.read_text(encoding="utf-8")
        if p.suffix.lower() == ".jsonl":
            items = [json.loads(line) for line in text.splitlines() if line.strip()]
            return cls.from_list(items, name=name or p.stem)
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"anchor file {p} is not valid JSON: {exc}") from exc
        if isinstance(data, list):
            return cls.from_list(data, name=name or p.stem)
        return cls.from_dict(data, name=name)

    def distribution(self) -> dict[str, int]:
        return {f"{level:g}": len(self.anchors_at(level)) for level in self.score_levels}

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "anchors": [a.to_dict() for a in self.anchors]}


class Outcome(str, Enum):
    WIN = "win"    # candidate is better than anchor
    LOSS = "loss"  # candidate is worse than anchor
    TIE = "tie"    # undecided: explicit tie or opposite orders; locks the level


@dataclass
class OrderJudgment:
    """One model call with candidate and anchor placed in a specific order."""

    order: str                    # "candidate_first" or "anchor_first"
    candidate_slot: str           # "A" or "B"
    winner_slot: str              # "A", "B" or "tie"
    candidate_result: str         # "win", "loss" or "tie" relative to the candidate
    reason: str
    calls: int = 1
    prompt_tokens: int = 0
    completion_tokens: int = 0
    parse_retries: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "order": self.order, "candidate_slot": self.candidate_slot,
            "winner_slot": self.winner_slot, "candidate_result": self.candidate_result,
            "reason": self.reason, "calls": self.calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "parse_retries": self.parse_retries,
        }


@dataclass
class ComparisonResult:
    """Outcome of a bidirectionally swapped comparison against one anchor."""

    sample_id: str
    anchor_id: str
    anchor_score: float
    round_index: int
    outcome: str                   # "win" | "loss" | "tie"
    forward: OrderJudgment         # candidate in slot A
    reverse: OrderJudgment         # candidate in slot B
    locked: bool                   # True iff outcome is tie (current level is locked)
    tied_due_to_flip: bool         # True iff the two orders pointed opposite ways
    calls: int
    prompt_tokens: int
    completion_tokens: int
    latency_s: float
    anchor_label: str | None = None
    boundary_recheck: bool = False          # True for the extra check at the boundary level
    replaces_anchor_id: str | None = None   # first pivot whose verdict is being rechecked
    tie_recheck: bool = False               # True for the extra anchor tried after an undecided round

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    @property
    def explanation(self) -> str:
        if self.outcome == Outcome.WIN.value:
            head = "both orders agree: candidate is stronger than the anchor"
        elif self.outcome == Outcome.LOSS.value:
            head = "both orders agree: candidate is weaker than the anchor"
        elif self.tied_due_to_flip:
            head = "orders disagree: tie declared, level locked"
        else:
            head = "at least one order returned tie: tie declared, level locked"
        return head

    def to_dict(self) -> dict[str, Any]:
        return {
            "round": self.round_index,
            "anchor_id": self.anchor_id, "anchor_score": self.anchor_score,
            "anchor_label": self.anchor_label,
            "outcome": self.outcome, "locked": self.locked,
            "tied_due_to_flip": self.tied_due_to_flip,
            "boundary_recheck": self.boundary_recheck,
            "tie_recheck": self.tie_recheck,
            "replaces_anchor_id": self.replaces_anchor_id,
            "forward": self.forward.to_dict(), "reverse": self.reverse.to_dict(),
            "calls": self.calls, "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "latency_s": round(self.latency_s, 4),
            "explanation": self.explanation,
        }


@dataclass
class RankingResult:
    """Output of the ranking kernel for one sample."""

    sample_id: str
    predicted_score: float          # snapped to the score grid
    raw_estimate: float             # interval midpoint before snapping
    interval_low: float
    interval_high: float
    predicted_label: str
    locked: bool
    tied: bool
    path: list[ComparisonResult]
    calls: int
    prompt_tokens: int
    completion_tokens: int
    latency_s: float
    scheduler: str = "coarse_to_fine"
    suggestions: list[str] = field(default_factory=list)
    suggestion_calls: int = 0
    suggestion_prompt_tokens: int = 0
    suggestion_completion_tokens: int = 0
    suggestion_error: str | None = None
    boundary_recheck_triggered: bool = False
    boundary_recheck_passed: bool | None = None
    boundary_recheck_count: int = 0
    boundary_blocked: bool = False
    tie_recheck_triggered: bool = False
    tie_recheck_count: int = 0
    diagnostic_anchors: list[dict[str, Any]] = field(default_factory=list)
    coarse: dict[str, Any] = field(default_factory=dict)
    local_verdicts: list[dict[str, Any]] = field(default_factory=list)

    @property
    def total_tokens(self) -> int:
        """Tokens spent on pure ranking comparisons (diagnostics excluded)."""
        return self.prompt_tokens + self.completion_tokens

    @property
    def diagnostic_total_tokens(self) -> int:
        return self.suggestion_prompt_tokens + self.suggestion_completion_tokens

    @property
    def grand_total_tokens(self) -> int:
        return self.total_tokens + self.diagnostic_total_tokens

    @property
    def interval(self) -> tuple[float, float]:
        return (self.interval_low, self.interval_high)

    @property
    def comparisons(self) -> int:
        """Number of pairwise judgments collected (path rounds or local verdicts)."""
        if self.path:
            return len(self.path)
        return len(self.local_verdicts)

    def to_dict(self, include_path: bool = True) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": self.sample_id,
            "predicted_score": self.predicted_score,
            "raw_estimate": self.raw_estimate,
            "interval": [self.interval_low, self.interval_high],
            "predicted_label": self.predicted_label,
            "locked": self.locked, "tied": self.tied,
            "scheduler": self.scheduler,
            "comparisons": self.comparisons,
            "calls": self.calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "latency_s": round(self.latency_s, 4),
            "boundary_recheck_triggered": self.boundary_recheck_triggered,
            "boundary_recheck_passed": self.boundary_recheck_passed,
            "boundary_recheck_count": self.boundary_recheck_count,
            "boundary_blocked": self.boundary_blocked,
            "tie_recheck_triggered": self.tie_recheck_triggered,
            "tie_recheck_count": self.tie_recheck_count,
            "coarse": self.coarse,
            "local_verdicts": self.local_verdicts,
            "diagnostic_anchors": self.diagnostic_anchors,
            "suggestions": self.suggestions,
            "suggestion_calls": self.suggestion_calls,
            "suggestion_prompt_tokens": self.suggestion_prompt_tokens,
            "suggestion_completion_tokens": self.suggestion_completion_tokens,
            "suggestion_error": self.suggestion_error,
            "diagnostic_calls": self.suggestion_calls,
            "diagnostic_total_tokens": self.diagnostic_total_tokens,
            "grand_total_tokens": self.grand_total_tokens,
        }
        if include_path:
            out["path"] = [step.to_dict() for step in self.path]
        return out


@dataclass
class AbsoluteScoreResult:
    """Output of the absolute-scoring baseline for one sample."""

    sample_id: str
    score: float
    raw_score: float
    predicted_label: str
    reason: str
    calls: int
    prompt_tokens: int
    completion_tokens: int
    latency_s: float
    clamped: bool = False

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.sample_id, "predicted_score": self.score,
            "raw_score": self.raw_score, "predicted_label": self.predicted_label,
            "reason": self.reason, "clamped": self.clamped,
            "calls": self.calls, "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "latency_s": round(self.latency_s, 4),
        }
