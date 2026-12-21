"""Ranking schedulers.

CoarseToFineRanker is the default strategy: one cheap coarse-band call narrows
the candidate to a band, then a single local ranking call places it among two
to four calibrated anchors from that band with a brief reason.

BinarySearchRanker is the repaired O(log L) search: an undecided round no
longer locks the level immediately; it first swaps in a different anchor from
the same level and only locks when that recheck is still undecided. Extreme
verdicts are still checked by a second anchor at the boundary level.

Swiss-system and knockout-tournament schedulers are reserved interfaces.
"""
from __future__ import annotations

import hashlib
import time
from abc import ABC, abstractmethod
from typing import Any, Sequence

from .llm import LLMError, default_system_prompt, reasoned_system_prompt
from .models import Anchor, AnchorPool, ComparisonResult, Outcome, RankingResult, Sample
from .parsing import extract_json_object, parse_coarse_band, parse_local_ranking
from .prompts import COARSE_RETRY_SUFFIX, LOCAL_RETRY_SUFFIX
from .scale import ScoreScale


class RankingError(LLMError):
    """A ranking stage failed to produce a usable placement."""


def make_coarse_bands(levels: Sequence[float], band_count: int = 4) -> list[dict[str, Any]]:
    """Split sorted score levels into up to ``band_count`` contiguous coarse bands."""
    ordered = sorted({float(x) for x in levels})
    if not ordered:
        return []
    k = max(1, min(int(band_count), len(ordered)))
    base, rem = divmod(len(ordered), k)
    bands: list[dict[str, Any]] = []
    idx = 0
    for b in range(k):
        size = base + (1 if b < rem else 0)
        chunk = ordered[idx:idx + size]
        idx += size
        label = f"{chunk[0]:g}" if abs(chunk[-1] - chunk[0]) < 1e-9 else f"{chunk[0]:g}-{chunk[-1]:g}"
        bands.append({"band": b + 1, "low": chunk[0], "high": chunk[-1], "label": label})
    return bands


class RankingScheduler(ABC):
    name = "abstract"

    @abstractmethod
    def rank(self, sample: Sample, pool: AnchorPool, comparator: Any, scale: ScoreScale) -> RankingResult:
        raise NotImplementedError


class BinarySearchRanker(RankingScheduler):
    """Binary search over sorted score levels using bidirectionally swapped comparisons."""

    name = "binary_search"

    def __init__(
        self,
        pivot_strategy: str = "stable_hash",
        boundary_recheck: bool = True,
        tie_recheck: bool = True,
    ) -> None:
        if pivot_strategy not in {"stable_hash", "median_length", "first"}:
            raise ValueError(f"unknown pivot strategy: {pivot_strategy!r}")
        self.pivot_strategy = pivot_strategy
        self.boundary_recheck = bool(boundary_recheck)
        self.tie_recheck = bool(tie_recheck)

    @staticmethod
    def _totals(path: list[ComparisonResult]) -> tuple[int, int, int]:
        return (
            sum(s.calls for s in path),
            sum(s.prompt_tokens for s in path),
            sum(s.completion_tokens for s in path),
        )

    @staticmethod
    def _pick_alt_anchor(
        pool: AnchorPool, level: float, used_ids: set[str], sample_id: str, salt: str = "boundary_recheck"
    ) -> Anchor | None:
        """Deterministically pick a different anchor at the given level."""
        candidates = sorted((a for a in pool.anchors_at(level) if a.id not in used_ids), key=lambda a: a.id)
        if not candidates:
            return None
        digest = hashlib.sha256(f"{sample_id}|{salt}|{level:.6f}".encode("utf-8")).digest()
        return candidates[int.from_bytes(digest[:8], "big") % len(candidates)]

    def _result(
        self,
        sample: Sample,
        scale: ScoreScale,
        path: list[ComparisonResult],
        low: float,
        high: float,
        estimate: float,
        locked: bool,
        started: float,
        *,
        boundary_blocked: bool = False,
        recheck_triggered: bool = False,
        recheck_passed: bool | None = None,
        recheck_count: int = 0,
        tie_recheck_count: int = 0,
    ) -> RankingResult:
        calls, pt, ct = self._totals(path)
        snapped = scale.snap(estimate)
        return RankingResult(
            sample_id=sample.id, predicted_score=snapped, raw_estimate=estimate,
            interval_low=scale.clip(low), interval_high=scale.clip(high),
            predicted_label=scale.label_for(snapped),
            locked=locked, tied=locked and not boundary_blocked,
            path=path, calls=calls, prompt_tokens=pt, completion_tokens=ct,
            latency_s=time.time() - started, scheduler=self.name,
            boundary_recheck_triggered=recheck_triggered,
            boundary_recheck_passed=recheck_passed,
            boundary_recheck_count=recheck_count,
            boundary_blocked=boundary_blocked,
            tie_recheck_triggered=tie_recheck_count > 0,
            tie_recheck_count=tie_recheck_count,
        )

    def rank(self, sample: Sample, pool: AnchorPool, comparator: Any, scale: ScoreScale) -> RankingResult:
        started = time.time()
        pivots = pool.pivot_anchors(sample.id, self.pivot_strategy)
        lo, hi = 0, len(pivots) - 1
        path: list[ComparisonResult] = []
        tie_rechecks = 0
        while lo <= hi:
            mid = (lo + hi) // 2
            pivot = pivots[mid]
            level = pivot.score
            step = comparator.compare(sample, pivot, round_index=len(path))
            path.append(step)
            if step.outcome == Outcome.TIE.value:
                alt = None
                if self.tie_recheck:
                    used_ids = {s.anchor_id for s in path if abs(s.anchor_score - level) < 1e-9}
                    alt = self._pick_alt_anchor(pool, level, used_ids, sample.id, salt="tie_recheck")
                if alt is None:
                    # No second anchor exists at this level: the undecided round locks it.
                    return self._result(
                        sample, scale, path, level, level, level, True, started,
                        tie_recheck_count=tie_rechecks,
                    )
                rstep = comparator.compare(sample, alt, round_index=len(path))
                rstep.tie_recheck = True
                rstep.replaces_anchor_id = pivot.id
                path.append(rstep)
                tie_rechecks += 1
                if rstep.outcome == Outcome.TIE.value:
                    return self._result(
                        sample, scale, path, level, level, level, True, started,
                        tie_recheck_count=tie_rechecks,
                    )
                step = rstep
            if step.outcome == Outcome.WIN.value:
                lo = mid + 1
            else:
                hi = mid - 1
        scores = [p.score for p in pivots]
        if hi >= 0 and lo < len(scores):
            low, high = scores[hi], scores[lo]
            return self._result(
                sample, scale, path, low, high, (low + high) / 2.0, False, started,
                tie_recheck_count=tie_rechecks,
            )
        upper = lo >= len(scores)
        level = scores[-1] if upper else scores[0]
        expected = Outcome.WIN.value if upper else Outcome.LOSS.value
        if upper:
            low, high = scores[-1], min(scale.max_score, scores[-1] + scale.step)
        else:
            low, high = max(scale.min_score, scores[0] - scale.step), scores[0]
        estimate = (low + high) / 2.0
        if not self.boundary_recheck:
            return self._result(
                sample, scale, path, low, high, estimate, False, started,
                tie_recheck_count=tie_rechecks,
            )
        used_ids = {s.anchor_id for s in path if abs(s.anchor_score - level) < 1e-9}
        boundary_pivot_id = next(
            (s.anchor_id for s in reversed(path) if abs(s.anchor_score - level) < 1e-9), None
        )
        alt = self._pick_alt_anchor(pool, level, used_ids, sample.id, salt="boundary_recheck")
        if alt is None:
            return self._result(
                sample, scale, path, level, level, level, True, started,
                boundary_blocked=True, recheck_triggered=True, recheck_passed=False,
                tie_recheck_count=tie_rechecks,
            )
        step = comparator.compare(sample, alt, round_index=len(path))
        step.boundary_recheck = True
        step.replaces_anchor_id = boundary_pivot_id
        path.append(step)
        if step.outcome == expected:
            return self._result(
                sample, scale, path, low, high, estimate, False, started,
                recheck_triggered=True, recheck_passed=True, recheck_count=1,
                tie_recheck_count=tie_rechecks,
            )
        return self._result(
            sample, scale, path, level, level, level, True, started,
            boundary_blocked=True, recheck_triggered=True, recheck_passed=False,
            recheck_count=1, tie_recheck_count=tie_rechecks,
        )


class CoarseToFineRanker(RankingScheduler):
    """Default two-stage ranker: one cheap coarse-band call, then one local ranking call.

    Stage 1 places the candidate in one of ``coarse_bands`` score bands with a
    short reason. Stage 2 takes ``local_anchors`` (2-4) anchors around that
    band and asks for the candidate's verdict against each anchor plus a brief
    reason in a single call. Placement is derived from those verdicts.
    """

    name = "coarse_to_fine"

    def __init__(
        self,
        client: Any = None,
        prompter: Any = None,
        *,
        coarse_bands: int = 4,
        local_anchors: int = 3,
        coarse_max_tokens: int = 120,
        local_max_tokens: int = 240,
        max_parse_retries: int = 1,
        local_excerpt_chars: int = 1600,
    ) -> None:
        if int(coarse_bands) < 2:
            raise ValueError("coarse_bands must be at least 2")
        self.client = client
        self.prompter = prompter
        self.coarse_bands = int(coarse_bands)
        self.local_anchors = max(2, min(4, int(local_anchors)))
        self.coarse_max_tokens = int(coarse_max_tokens)
        self.local_max_tokens = int(local_max_tokens)
        self.max_parse_retries = max(0, int(max_parse_retries))
        self.local_excerpt_chars = int(local_excerpt_chars)

    @staticmethod
    def _pick_from_level(pool: AnchorPool, level: float, sample_id: str, salt: str) -> Anchor:
        group = sorted(pool.anchors_at(level), key=lambda a: a.id)
        digest = hashlib.sha256(f"{sample_id}|{salt}|{level:.6f}".encode("utf-8")).digest()
        return group[int.from_bytes(digest[:8], "big") % len(group)]

    def _select_local_anchors(
        self, pool: AnchorPool, bands: Sequence[dict[str, Any]], band_index: int, sample_id: str
    ) -> list[Anchor]:
        levels = pool.score_levels
        band = bands[band_index]
        inside = [lv for lv in levels if band["low"] - 1e-9 <= lv <= band["high"] + 1e-9]
        below = [lv for lv in levels if lv < band["low"] - 1e-9]
        above = [lv for lv in levels if lv > band["high"] + 1e-9]
        order: list[float] = [band["high"], band["low"]]
        order.extend(inside[::-1])
        if above:
            order.append(above[0])
        if below:
            order.append(below[-1])
        picked: list[Anchor] = []
        seen_levels: set[float] = set()
        seen_ids: set[str] = set()
        for lv in order:
            if len(picked) >= self.local_anchors:
                break
            if lv in seen_levels:
                continue
            anchor = self._pick_from_level(pool, lv, sample_id, "local")
            if anchor.id in seen_ids:
                continue
            seen_levels.add(lv)
            seen_ids.add(anchor.id)
            picked.append(anchor)
        if len(picked) < self.local_anchors:
            for lv in [band["high"], band["low"], *inside[::-1]]:
                group = sorted((a for a in pool.anchors_at(lv) if a.id not in seen_ids), key=lambda a: a.id)
                if not group:
                    continue
                digest = hashlib.sha256(f"{sample_id}|local2|{lv:.6f}".encode("utf-8")).digest()
                anchor = group[int.from_bytes(digest[:8], "big") % len(group)]
                seen_ids.add(anchor.id)
                picked.append(anchor)
                if len(picked) >= self.local_anchors:
                    break
        return sorted(picked, key=lambda a: (a.score, a.id))

    def rank(self, sample: Sample, pool: AnchorPool, comparator: Any, scale: ScoreScale) -> RankingResult:
        started = time.time()
        client = self.client if self.client is not None else getattr(comparator, "client", None)
        prompter = self.prompter if self.prompter is not None else getattr(comparator, "prompter", None)
        if client is None or prompter is None:
            raise ValueError("CoarseToFineRanker needs a client and a prompter")
        bands = make_coarse_bands(pool.score_levels, self.coarse_bands)

        # Stage 1: one cheap coarse-band call.
        coarse_base = prompter.render_coarse(sample, bands)
        coarse_prompt = coarse_base
        coarse_calls = coarse_pt = coarse_ct = 0
        band_index: int | None = None
        coarse_reason = ""
        coarse_error: str | None = None
        coarse_last = ""
        for attempt in range(self.max_parse_retries + 1):
            resp = client.complete(coarse_prompt, system=default_system_prompt(), max_tokens=self.coarse_max_tokens)
            coarse_calls += resp.calls
            coarse_pt += resp.prompt_tokens
            coarse_ct += resp.completion_tokens
            coarse_last = resp.content
            parsed_band = parse_coarse_band(resp.content, len(bands))
            if parsed_band is not None:
                band_index = parsed_band
                row = extract_json_object(resp.content) or {}
                coarse_reason = str(row.get("reason") or row.get("rationale") or "").strip()[:300]
                break
            if attempt < self.max_parse_retries:
                coarse_prompt = coarse_base + COARSE_RETRY_SUFFIX
        if band_index is None:
            band_index = len(bands) // 2
            coarse_error = f"unparseable coarse band: {coarse_last[:160]!r}"

        # Stage 2: one local ranking call over the selected anchors.
        anchors = self._select_local_anchors(pool, bands, band_index, sample.id)
        anchor_ids = [a.id for a in anchors]
        local_base = prompter.render_local_ranking(sample, anchors, excerpt_chars=self.local_excerpt_chars)
        local_prompt = local_base
        local_calls = local_pt = local_ct = 0
        verdict_map: dict[str, str] | None = None
        local_reason = ""
        local_error: str | None = None
        local_last = ""
        for attempt in range(self.max_parse_retries + 1):
            resp = client.complete(local_prompt, system=reasoned_system_prompt(), max_tokens=self.local_max_tokens)
            local_calls += resp.calls
            local_pt += resp.prompt_tokens
            local_ct += resp.completion_tokens
            local_last = resp.content
            parsed_local = parse_local_ranking(resp.content, anchor_ids)
            if parsed_local is not None:
                verdict_map, local_reason = parsed_local
                break
            if attempt < self.max_parse_retries:
                local_prompt = local_base + LOCAL_RETRY_SUFFIX
        if verdict_map is None:
            local_error = f"unparseable local ranking: {local_last[:160]!r}"


        calls = coarse_calls + local_calls
        pt = coarse_pt + local_pt
        ct = coarse_ct + local_ct
        band = bands[band_index]
        coarse_info = {
            "band": band["band"], "band_count": len(bands),
            "low": band["low"], "high": band["high"], "label": band.get("label", ""),
            "reason": coarse_reason, "error": coarse_error,
            "calls": coarse_calls, "prompt_tokens": coarse_pt, "completion_tokens": coarse_ct,
            "local_reason": local_reason, "local_error": local_error,
            "local_calls": local_calls, "local_prompt_tokens": local_pt,
            "local_completion_tokens": local_ct, "local_anchor_ids": anchor_ids,
        }
        verdicts: list[dict[str, Any]] = []
        if verdict_map is None:
            low, high = band["low"], band["high"]
            estimate = (low + high) / 2.0
            locked = tied = False
        else:
            verdicts = [
                {"anchor_id": a.id, "anchor_score": a.score, "candidate_result": verdict_map[a.id]}
                for a in anchors
            ]
            wins = [a for a in anchors if verdict_map[a.id] == "win"]
            losses = [a for a in anchors if verdict_map[a.id] == "loss"]
            ties = [a for a in anchors if verdict_map[a.id] == "tie"]
            if wins and losses:
                low = max(a.score for a in wins)
                high = min(a.score for a in losses)
                estimate = (low + high) / 2.0
                locked = tied = False
            elif ties:
                level = sum(a.score for a in ties) / len(ties)
                low = high = estimate = level
                locked = tied = True
            elif wins:
                low = max(a.score for a in wins)
                high = min(scale.max_score, low + scale.step)
                estimate = (low + high) / 2.0
                locked = tied = False
            elif losses:
                high = min(a.score for a in losses)
                low = max(scale.min_score, high - scale.step)
                estimate = (low + high) / 2.0
                locked = tied = False
            else:
                low, high = band["low"], band["high"]
                estimate = (low + high) / 2.0
                locked = tied = False
        snapped = scale.snap(estimate)
        return RankingResult(
            sample_id=sample.id, predicted_score=snapped, raw_estimate=estimate,
            interval_low=scale.clip(low), interval_high=scale.clip(high),
            predicted_label=scale.label_for(snapped),
            locked=locked, tied=tied, path=[],
            calls=calls, prompt_tokens=pt, completion_tokens=ct,
            latency_s=time.time() - started, scheduler=self.name,
            coarse=coarse_info, local_verdicts=verdicts,
        )


class SwissSystemScheduler(RankingScheduler):
    """Reserved interface: Swiss-system scheduling is not implemented yet."""

    name = "swiss"

    def __init__(self, rounds: int = 5) -> None:
        self.rounds = rounds

    def rank(self, sample: Sample, pool: AnchorPool, comparator: Any, scale: ScoreScale) -> RankingResult:
        raise NotImplementedError("SwissSystemScheduler is a reserved interface; use coarse_to_fine or binary_search.")


class TournamentScheduler(RankingScheduler):
    """Reserved interface: knockout tournament scheduling is not implemented yet."""

    name = "tournament"

    def __init__(self, bracket_size: int = 8) -> None:
        self.bracket_size = bracket_size

    def rank(self, sample: Sample, pool: AnchorPool, comparator: Any, scale: ScoreScale) -> RankingResult:
        raise NotImplementedError("TournamentScheduler is a reserved interface; use coarse_to_fine or binary_search.")


SCHEDULER_REGISTRY = {
    "coarse_to_fine": CoarseToFineRanker,
    "binary_search": BinarySearchRanker,
    "swiss": SwissSystemScheduler,
    "tournament": TournamentScheduler,
}
DEFAULT_SCHEDULER = "coarse_to_fine"

# Backward-compatible name for the repaired binary-search ranker.
BinarySearchScheduler = BinarySearchRanker


def create_scheduler(name: str | None = None, **kwargs: Any) -> RankingScheduler:
    key = DEFAULT_SCHEDULER if name is None else str(name)
    if key not in SCHEDULER_REGISTRY:
        raise ValueError(f"unknown scheduler {key!r}; available: {sorted(SCHEDULER_REGISTRY)}")
    return SCHEDULER_REGISTRY[key](**kwargs)
