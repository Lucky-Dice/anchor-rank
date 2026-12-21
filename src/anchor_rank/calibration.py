"""Anchor-pool consistency self-calibration (standard library only).

Real candidate reference sets often contain mislabeled anchors. Comparing every
anchor with every other anchor would cost O(N^2) model calls, so the calibrator
only pairs anchors whose *raw* labels are on adjacent score levels (O(N) pairs)
and runs the same bidirectional swapped comparison used by the ranker.

For each anchor it records how often it wins when it should lose (a high-labeled
anchor losing to a lower-labeled one, or a low-labeled anchor beating a
higher-labeled one). A light Bradley-Terry estimate over the same sparse pairs
gives an implied latent ordering; its Spearman correlation with the raw labels
is reported before and after removing conflicting anchors.

Anchors whose conflict rate exceeds ``conflict_threshold`` (with at least
``min_comparisons`` decisive/tied games) are dropped, except that every score
level keeps at least ``min_keep_per_level`` anchors.
"""
from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Sequence

from .models import Anchor, AnchorPool, Sample
from .scale import ScoreScale

LOWER = "lower"
HIGHER = "higher"


def _ranks(values: Sequence[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def spearman_correlation(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Spearman rank correlation with average ranks for ties (0.0 if undefined)."""
    if len(xs) != len(ys):
        raise ValueError("spearman_correlation expects equal-length sequences")
    if len(xs) < 2:
        return 0.0
    rx, ry = _ranks(xs), _ranks(ys)
    n = len(rx)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    vx = sum((a - mx) ** 2 for a in rx)
    vy = sum((b - my) ** 2 for b in ry)
    if vx <= 1e-12 or vy <= 1e-12:
        return 0.0
    return max(-1.0, min(1.0, num / math.sqrt(vx * vy)))


def bradley_terry(
    outcomes: Iterable[tuple[str, str, str]],
    ids: Sequence[str],
    *,
    iterations: int = 200,
) -> dict[str, float]:
    """Iterative MM Bradley-Terry strengths from sparse pair outcomes.

    ``outcomes`` yields ``(first_id, second_id, result)`` where result is
    ``"first"``, ``"second"`` or ``"tie"``. Ties count as half a win each.
    Anchors without games keep strength 1.0. Strengths are normalised to a
    geometric mean of 1.0.
    """
    ids = list(ids)
    wins = {i: 0.0 for i in ids}
    games: dict[str, dict[str, float]] = {i: {} for i in ids}
    for a, b, result in outcomes:
        if a not in wins or b not in wins or a == b:
            continue
        if result == "first":
            sa, sb = 1.0, 0.0
        elif result == "second":
            sa, sb = 0.0, 1.0
        elif result == "tie":
            sa, sb = 0.5, 0.5
        else:
            continue
        wins[a] += sa
        wins[b] += sb
        games[a][b] = games[a].get(b, 0.0) + 1.0
        games[b][a] = games[b].get(a, 0.0) + 1.0
    if not ids:
        return {}
    active = [i for i in ids if games[i]]
    strengths = {i: 1.0 for i in ids}
    if not active:
        return strengths
    for _ in range(max(1, iterations)):
        new: dict[str, float] = {}
        for i in active:
            denom = sum(n / (strengths[i] + strengths[j]) for j, n in games[i].items())
            new[i] = (wins[i] + 1e-6) / (denom + 1e-9)
        log_mean = sum(math.log(max(v, 1e-15)) for v in new.values()) / len(new)
        factor = math.exp(-log_mean)
        strengths = {i: max(new[i] * factor, 1e-15) for i in active}
    strengths = {**{i: 1.0 for i in ids}, **{i: strengths[i] for i in active}}
    return strengths


@dataclass
class CalibrationResult:
    pool: AnchorPool
    kept_ids: list[str]
    removed: list[dict[str, Any]]
    report: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return self.report


class AnchorCalibrator:
    """Identify and remove anchors whose judged quality conflicts with their raw labels."""

    def __init__(
        self,
        comparator: Any,
        *,
        conflict_threshold: float = 0.4,
        min_comparisons: int = 2,
        max_opponents_per_side: int = 2,
        min_keep_per_level: int = 1,
        bt_iterations: int = 200,
        strict: bool = False,
        workers: int = 1,
    ) -> None:
        if not 0.0 < conflict_threshold <= 1.0:
            raise ValueError("conflict_threshold must be in (0, 1]")
        self.comparator = comparator
        self.conflict_threshold = float(conflict_threshold)
        self.min_comparisons = int(min_comparisons)
        self.max_opponents_per_side = max(1, int(max_opponents_per_side))
        self.min_keep_per_level = max(1, int(min_keep_per_level))
        self.bt_iterations = int(bt_iterations)
        self.strict = bool(strict)
        self.workers = max(1, int(workers))

    def build_pairs(self, pool: AnchorPool) -> list[tuple[Anchor, Anchor]]:
        """Sparse adjacent-level pairs ``(lower_anchor, higher_anchor)`` in deterministic order."""
        levels = pool.score_levels
        pairs: list[tuple[Anchor, Anchor]] = []
        seen: set[tuple[str, str]] = set()
        for idx in range(len(levels) - 1):
            low = sorted(pool.anchors_at(levels[idx]), key=lambda a: a.id)
            high = sorted(pool.anchors_at(levels[idx + 1]), key=lambda a: a.id)
            if not low or not high:
                continue
            width = max(len(low), len(high))
            for shift in range(self.max_opponents_per_side):
                for k in range(width):
                    lo = low[k % len(low)]
                    hi = high[(k + shift) % len(high)]
                    key = (lo.id, hi.id)
                    if key in seen:
                        continue
                    seen.add(key)
                    pairs.append((lo, hi))
        return pairs

    def _evaluate_pair(self, idx: int, lo: Anchor, hi: Anchor) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        sample = Sample(id=f"cal:{hi.id}", text=hi.text, metadata=dict(hi.metadata))
        anchor = Anchor(id=lo.id, text=lo.text, score=lo.score, label=lo.label, metadata=dict(lo.metadata))
        try:
            step = self.comparator.compare(sample, anchor, round_index=idx)
        except Exception as exc:  # noqa: BLE001
            if self.strict:
                raise
            return None, {
                "round": idx, "low_id": lo.id, "high_id": hi.id,
                "error": f"{type(exc).__name__}: {str(exc)[:300]}",
            }
        record = {
            "round": idx, "low_id": lo.id, "high_id": hi.id,
            "low_score": lo.score, "high_score": hi.score,
            "outcome": step.outcome, "cached": False,
            "calls": step.calls, "prompt_tokens": step.prompt_tokens,
            "completion_tokens": step.completion_tokens,
            "latency_s": round(step.latency_s, 4),
        }
        return record, None

    def _run_pairs(
        self,
        pairs: Sequence[tuple[Anchor, Anchor]],
        cached: dict[tuple[str, str], str] | None,
        on_pair: Callable[[dict[str, Any]], None] | None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        records: list[dict[str, Any] | None] = [None] * len(pairs)
        errors: list[dict[str, Any]] = []
        pending: list[tuple[int, Anchor, Anchor]] = []
        for idx, (lo, hi) in enumerate(pairs):
            key = (lo.id, hi.id)
            if cached is not None and key in cached and cached[key] in {"win", "loss", "tie"}:
                records[idx] = {
                    "round": idx, "low_id": lo.id, "high_id": hi.id,
                    "low_score": lo.score, "high_score": hi.score,
                    "outcome": cached[key], "cached": True,
                    "calls": 0, "prompt_tokens": 0, "completion_tokens": 0,
                }
            else:
                pending.append((idx, lo, hi))
        if self.workers > 1 and len(pending) > 1:
            with ThreadPoolExecutor(max_workers=self.workers) as pool:
                futures = {pool.submit(self._evaluate_pair, idx, lo, hi): idx for idx, lo, hi in pending}
                for fut in as_completed(futures):
                    idx = futures[fut]
                    record, error = fut.result()
                    if record is not None:
                        records[idx] = record
                    if error is not None:
                        errors.append(error)
        else:
            for idx, lo, hi in pending:
                record, error = self._evaluate_pair(idx, lo, hi)
                if record is not None:
                    records[idx] = record
                if error is not None:
                    errors.append(error)
        final = [r for r in records if r is not None]
        if on_pair is not None:
            for r in final:
                if not r.get("cached"):
                    on_pair(r)
        errors.sort(key=lambda e: e["round"])
        return final, errors

    @staticmethod
    def _tally(records: Sequence[dict[str, Any]], pool: AnchorPool) -> dict[str, dict[str, Any]]:
        stats: dict[str, dict[str, Any]] = {}
        for anchor in pool.anchors:
            stats[anchor.id] = {
                "id": anchor.id, "score": anchor.score, "comparisons": 0,
                "consistent": 0, "conflict": 0, "ties": 0,
                "vs_lower": {"games": 0, "consistent": 0, "conflict": 0, "ties": 0},
                "vs_higher": {"games": 0, "consistent": 0, "conflict": 0, "ties": 0},
            }
        for rec in records:
            outcome = rec["outcome"]
            lo_id, hi_id = rec["low_id"], rec["high_id"]
            for aid, side in ((hi_id, "vs_lower"), (lo_id, "vs_higher")):
                if aid not in stats:
                    continue
                st = stats[aid]
                bucket = st[side]
                st["comparisons"] += 1
                bucket["games"] += 1
                if outcome == "tie":
                    st["ties"] += 1
                    bucket["ties"] += 1
                else:
                    # The higher-labeled anchor is expected to win; that is consistent
                    # for both anchors in the pair (the lower one is expected to lose).
                    consistent = outcome == "win"
                    if consistent:
                        st["consistent"] += 1
                        bucket["consistent"] += 1
                    else:
                        st["conflict"] += 1
                        bucket["conflict"] += 1
        for st in stats.values():
            n = st["comparisons"]
            st["conflict_rate"] = round((st["conflict"] + 0.5 * st["ties"]) / n, 4) if n else None
            st["consistent_rate"] = round(1.0 - st["conflict_rate"], 4) if n else None
        return stats

    @staticmethod
    def _outcomes(records: Sequence[dict[str, Any]]) -> list[tuple[str, str, str]]:
        out = []
        for rec in records:
            res = rec["outcome"]
            result = "first" if res == "win" else ("second" if res == "loss" else "tie")
            out.append((rec["high_id"], rec["low_id"], result))
        return out

    def calibrate(
        self,
        pool: AnchorPool,
        *,
        cached_outcomes: dict[tuple[str, str], str] | None = None,
        on_pair: Callable[[dict[str, Any]], None] | None = None,
    ) -> CalibrationResult:
        pairs = self.build_pairs(pool)
        records, errors = self._run_pairs(pairs, cached_outcomes, on_pair)
        stats = self._tally(records, pool)
        ids = [a.id for a in pool.anchors]
        raw = {a.id: a.score for a in pool.anchors}

        bt_before = bradley_terry(self._outcomes(records), ids, iterations=self.bt_iterations)
        # Implied rank: 1 = weakest latent strength.
        strength_rank = {aid: r for aid, r in zip(*self._rank_map(bt_before))} if ids else {}
        spearman_before = spearman_correlation([raw[i] for i in ids], [bt_before[i] for i in ids])

        dropped: list[dict[str, Any]] = []
        kept_ids: list[str] = []
        for anchor in pool.anchors:
            st = stats[anchor.id]
            n = st["comparisons"]
            cr = st["conflict_rate"]
            reason = None
            if n >= self.min_comparisons and cr is not None and cr > self.conflict_threshold:
                reason = (
                    f"conflict_rate {cr:.2f} > {self.conflict_threshold:.2f} over {n} adjacent-level comparison(s): "
                    f"conflict={st['conflict']}, consistent={st['consistent']}, ties={st['ties']}"
                )
            entry = {
                "id": anchor.id, "score": anchor.score, "comparisons": n,
                "consistent": st["consistent"], "conflict": st["conflict"], "ties": st["ties"],
                "conflict_rate": cr,
                "vs_lower": st["vs_lower"], "vs_higher": st["vs_higher"],
                "bt_strength_before": round(bt_before[anchor.id], 4),
                "implied_rank_before": strength_rank.get(anchor.id),
            }
            if reason is not None:
                entry["reason"] = reason
                dropped.append(entry)
            else:
                kept_ids.append(anchor.id)

        # Guarantee a minimum number of anchors per level.
        restored: list[str] = []
        level_kept: dict[float, list[str]] = {}
        for aid in kept_ids:
            level_kept.setdefault(raw[aid], []).append(aid)
        for level in pool.score_levels:
            have = level_kept.get(level, [])
            if len(have) >= self.min_keep_per_level:
                continue
            candidates = sorted(
                (d for d in dropped if d["score"] == level),
                key=lambda d: (d["conflict_rate"] if d["conflict_rate"] is not None else 1.0, d["id"]),
            )
            for d in candidates:
                if len(level_kept.get(level, [])) >= self.min_keep_per_level:
                    break
                dropped = [x for x in dropped if x["id"] != d["id"]]
                kept_ids.append(d["id"])
                restored.append(d["id"])
                d["restored_due_to_min_keep"] = True
                level_kept.setdefault(level, []).append(d["id"])
        kept_ids_sorted = [a.id for a in pool.anchors if a.id in set(kept_ids)]
        kept_anchors = [a for a in pool.anchors if a.id in set(kept_ids)]
        kept_pool = AnchorPool(name=f"{pool.name}_calibrated", anchors=kept_anchors)
        kept_set = set(kept_ids_sorted)

        kept_records = [r for r in records if r["low_id"] in kept_set and r["high_id"] in kept_set]
        bt_after = bradley_terry(self._outcomes(kept_records), kept_ids_sorted, iterations=self.bt_iterations)
        spearman_after = (
            spearman_correlation([raw[i] for i in kept_ids_sorted], [bt_after[i] for i in kept_ids_sorted])
            if len(kept_ids_sorted) >= 2 else 0.0
        )
        rank_after = {aid: r for aid, r in zip(*self._rank_map(bt_after))} if kept_ids_sorted else {}

        def win_rate(recs: Sequence[dict[str, Any]]) -> float | None:
            if not recs:
                return None
            score = sum(1.0 if r["outcome"] == "win" else (0.5 if r["outcome"] == "tie" else 0.0) for r in recs)
            return round(score / len(recs), 4)

        def per_level_rate(recs: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
            out: dict[str, dict[str, Any]] = {}
            for level in sorted({r["low_score"] for r in recs}):
                sub = [r for r in recs if abs(r["low_score"] - level) < 1e-9]
                out[f"{level:g}"] = {"pairs": len(sub), "higher_label_win_rate": win_rate(sub)}
            return out

        for entry in dropped:
            entry["bt_strength_after"] = None
            entry["implied_rank_after"] = None
        for aid in kept_ids_sorted:
            anchor = next(a for a in kept_anchors if a.id == aid)
            st = stats[aid]
            st["bt_strength_after"] = round(bt_after[aid], 4)
            st["implied_rank_after"] = rank_after.get(aid)
            st["kept"] = True
        for entry in dropped:
            entry["kept"] = False

        calls = sum(r.get("calls", 0) for r in records)
        prompt_tokens = sum(r.get("prompt_tokens", 0) for r in records)
        completion_tokens = sum(r.get("completion_tokens", 0) for r in records)
        report: dict[str, Any] = {
            "method": "adjacent-level cross bidirectional comparison + conflict filter + Bradley-Terry",
            "params": {
                "conflict_threshold": self.conflict_threshold,
                "min_comparisons": self.min_comparisons,
                "max_opponents_per_side": self.max_opponents_per_side,
                "min_keep_per_level": self.min_keep_per_level,
                "bt_iterations": self.bt_iterations,
            },
            "candidate_count": len(pool.anchors),
            "kept_count": len(kept_anchors),
            "removed_count": len(dropped),
            "restored_due_to_min_keep": restored,
            "distribution_before": pool.distribution(),
            "distribution_after": kept_pool.distribution(),
            "pairs_total": len(pairs),
            "pairs_evaluated": len(records),
            "pair_errors": errors,
            "calls": calls,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "adjacent_win_rate_before": win_rate(records),
            "adjacent_win_rate_after": win_rate(kept_records),
            "adjacent_win_rate_by_level_before": per_level_rate(records),
            "adjacent_win_rate_by_level_after": per_level_rate(kept_records),
            "spearman_before": round(spearman_before, 4),
            "spearman_after": round(spearman_after, 4),
            "bt_strengths_before": {k: round(v, 5) for k, v in bt_before.items()},
            "bt_strengths_after": {k: round(v, 5) for k, v in bt_after.items()},
            "kept_ids": kept_ids_sorted,
            "removed": sorted(dropped, key=lambda d: (d["score"], d["id"])),
            "per_anchor": [stats[a.id] for a in pool.anchors],
            "pairs": records,
        }
        return CalibrationResult(pool=kept_pool, kept_ids=kept_ids_sorted, removed=dropped, report=report)

    @staticmethod
    def _rank_map(strengths: dict[str, float]) -> tuple[list[str], list[float]]:
        """Return (ids ordered by strength ascending, 1-based ranks)."""
        ordered = sorted(strengths.items(), key=lambda kv: (kv[1], kv[0]))
        n = len(ordered)
        ranks: list[float] = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and abs(ordered[j + 1][1] - ordered[i][1]) <= 1e-12:
                j += 1
            avg = (i + j) / 2.0 + 1.0
            for k in range(i, j + 1):
                ranks[k] = float(avg)
            i = j + 1
        return [k for k, _ in ordered], ranks


def calibrate_anchors(comparator: Any, pool: AnchorPool, **kwargs: Any) -> CalibrationResult:
    """Convenience wrapper: ``AnchorCalibrator(comparator, **cfg).calibrate(pool)``."""
    calibrator_keys = {
        "conflict_threshold", "min_comparisons", "max_opponents_per_side",
        "min_keep_per_level", "bt_iterations", "strict",
    }
    cfg = {k: v for k, v in kwargs.items() if k in calibrator_keys}
    calibrate_keys = {k: v for k, v in kwargs.items() if k not in calibrator_keys}
    return AnchorCalibrator(comparator, **cfg).calibrate(pool, **calibrate_keys)


def pair_key(low_id: str, high_id: str) -> str:
    """Stable cache key for a calibration pair."""
    return f"{low_id}||{high_id}"
