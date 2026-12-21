"""Command-line entry point: ``anchor-rank calibrate`` and ``anchor-rank rank``.

Standard library only. Inputs and outputs are JSONL files driven by plain
flags and environment variables, with no business-specific assumptions.

Environment fallbacks:
  ANCHOR_RANK_BASE_URL   OpenAI-compatible base URL
  ANCHOR_RANK_API_KEY    API key
  ANCHOR_RANK_MODEL      model name
  ANCHOR_RANK_DIMENSION  evaluation criterion shown to the model
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Sequence

from . import __version__
from .calibration import AnchorCalibrator
from .comparator import BidirectionalComparator
from .engine import AnchorRankEngine
from .llm import OpenAICompatibleClient
from .models import AnchorPool, Sample
from .prompts import (
    DEFAULT_ABSOLUTE_TEMPLATE,
    DEFAULT_COMPARISON_TEMPLATE,
    DEFAULT_DIAGNOSTIC_TEMPLATE,
    DEFAULT_MINIMAL_COMPARISON_TEMPLATE,
    PromptTemplates,
    TemplatePrompter,
)
from .scale import ScoreScale

DEFAULT_DIMENSION = "overall quality"


def _read_jsonl(path: str) -> list[dict[str, Any]]:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"file not found: {path}")
    rows: list[dict[str, Any]] = []
    for lineno, line in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
        text = line.strip()
        if not text:
            continue
        try:
            row = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{lineno}: invalid JSON: {exc}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"{path}:{lineno}: expected a JSON object per line")
        rows.append(row)
    return rows


def _write_jsonl(path: str, rows: Sequence[dict[str, Any]]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _load_pool(args: argparse.Namespace) -> AnchorPool:
    items = _read_jsonl(args.anchors)
    if not items:
        raise ValueError(f"anchor file is empty: {args.anchors}")
    return AnchorPool.from_list(items, name=Path(args.anchors).stem)


def _infer_scale(args: argparse.Namespace, pool: AnchorPool) -> ScoreScale:
    levels = pool.score_levels
    step = getattr(args, "step", None)
    if step is None:
        gaps = [round(b - a, 6) for a, b in zip(levels, levels[1:]) if b - a > 1e-9]
        step = min(gaps) if gaps else 1.0
    labels: dict[float, str] = {}
    for anchor in pool.anchors:
        if anchor.label:
            labels.setdefault(anchor.score, anchor.label)
    low = getattr(args, "scale_min", None)
    high = getattr(args, "scale_max", None)
    return ScoreScale(
        min_score=float(levels[0] if low is None else low),
        max_score=float(levels[-1] if high is None else high),
        step=float(step),
        decimals=int(getattr(args, "decimals", 1)),
        labels=labels,
    )


def _make_prompter(args: argparse.Namespace, scale: ScoreScale) -> TemplatePrompter:
    keys = tuple(getattr(args, "metadata_key", None) or ())
    templates = PromptTemplates(
        comparison=DEFAULT_COMPARISON_TEMPLATE,
        absolute=DEFAULT_ABSOLUTE_TEMPLATE,
        comparison_minimal=DEFAULT_MINIMAL_COMPARISON_TEMPLATE,
        diagnostic=DEFAULT_DIAGNOSTIC_TEMPLATE,
    )
    return TemplatePrompter(
        templates,
        scale,
        dimension=getattr(args, "dimension", None) or DEFAULT_DIMENSION,
        metadata_keys=keys,
    )


def _add_llm_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model", default=os.environ.get("ANCHOR_RANK_MODEL"), help="model name")
    parser.add_argument(
        "--base-url", default=os.environ.get("ANCHOR_RANK_BASE_URL"),
        help="OpenAI-compatible base URL (or ANCHOR_RANK_BASE_URL)",
    )
    parser.add_argument(
        "--api-key", default=os.environ.get("ANCHOR_RANK_API_KEY"),
        help="API key (or ANCHOR_RANK_API_KEY)",
    )
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=400, dest="llm_max_tokens")
    parser.add_argument("--timeout", type=float, default=90.0)
    parser.add_argument("--http-retries", type=int, default=5, dest="http_retries")
    parser.add_argument("--reasoning-effort", default="none")


def _add_pool_scale_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--anchors", required=True, help="anchor pool JSONL (one anchor object per line)")
    parser.add_argument("--dimension", default=os.environ.get("ANCHOR_RANK_DIMENSION", DEFAULT_DIMENSION))
    parser.add_argument("--metadata-key", action="append", default=[], help="metadata field exposed to prompts")
    parser.add_argument("--scale-min", type=float, default=None, dest="scale_min")
    parser.add_argument("--scale-max", type=float, default=None, dest="scale_max")
    parser.add_argument("--step", type=float, default=None)
    parser.add_argument("--decimals", type=int, default=1)
    parser.add_argument("--minimal", action="store_true", help="opt-in single-letter verdict mode")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--quiet", action="store_true", help="suppress the JSON summary on stdout")


def _client_from_args(args: argparse.Namespace) -> OpenAICompatibleClient:
    if not args.base_url or not args.model:
        raise SystemExit(
            "error: --base-url and --model are required (or set ANCHOR_RANK_BASE_URL / ANCHOR_RANK_MODEL)"
        )
    return OpenAICompatibleClient(
        args.base_url,
        args.api_key or "",
        args.model,
        temperature=args.temperature,
        max_tokens=args.llm_max_tokens,
        timeout=args.timeout,
        max_retries=args.http_retries,
        reasoning_effort=args.reasoning_effort or None,
    )


def _cmd_calibrate(args: argparse.Namespace) -> int:
    pool = _load_pool(args)
    scale = _infer_scale(args, pool)
    prompter = _make_prompter(args, scale)
    client = _client_from_args(args)
    comparator = BidirectionalComparator(client, prompter, minimal=bool(args.minimal))
    calibrator = AnchorCalibrator(
        comparator,
        conflict_threshold=args.conflict_threshold,
        min_comparisons=args.min_comparisons,
        max_opponents_per_side=args.max_opponents_per_side,
        min_keep_per_level=args.min_keep_per_level,
        strict=bool(args.strict),
        workers=max(1, int(args.workers)),
    )
    result = calibrator.calibrate(pool)
    _write_jsonl(args.out, [anchor.to_dict() for anchor in result.pool.anchors])
    report = result.report
    if args.report:
        p = Path(args.report)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    summary = {
        "command": "calibrate",
        "pool_in": pool.name,
        "anchors_in": len(pool.anchors),
        "anchors_out": len(result.pool.anchors),
        "kept_ids": result.kept_ids,
        "removed": result.removed,
        "out": args.out,
        "report_path": args.report,
    }
    if not args.quiet:
        sys.stdout.write(json.dumps(summary, ensure_ascii=False) + "\n")
    return 0


def _cmd_rank(args: argparse.Namespace) -> int:
    from .scheduler import CoarseToFineRanker

    pool = _load_pool(args)
    scale = _infer_scale(args, pool)
    prompter = _make_prompter(args, scale)
    client = _client_from_args(args)
    engine_kwargs: dict[str, Any] = {
        "minimal_comparisons": bool(args.minimal),
        "dimension": args.dimension,
        "max_diagnostic_anchors": args.diagnostic_anchors,
    }
    if args.scheduler == "coarse_to_fine":
        scheduler = CoarseToFineRanker(
            client=client,
            prompter=prompter,
            coarse_bands=args.coarse_bands,
            local_anchors=args.local_anchors,
        )
    else:
        scheduler = "binary_search"
        engine_kwargs.update({
            "pivot_strategy": args.pivot_strategy,
            "boundary_recheck": not args.no_boundary_recheck,
            "tie_recheck": not args.no_tie_recheck,
        })
    engine = AnchorRankEngine(client, pool, scale, prompter, scheduler=scheduler, **engine_kwargs)
    samples = [Sample.from_dict(row) for row in _read_jsonl(args.samples)]

    def run(sample: Sample) -> dict[str, Any]:
        try:
            result = engine.rank_and_suggest(sample) if args.diagnose else engine.rank(sample)
        except Exception as exc:  # noqa: BLE001
            return {"id": sample.id, "error": f"{type(exc).__name__}: {exc}"}
        row = result.to_dict()
        if sample.label is not None:
            row["label"] = sample.label
        return row

    if args.workers and int(args.workers) > 1 and len(samples) > 1:
        with ThreadPoolExecutor(max_workers=int(args.workers)) as pool_exec:
            rows = list(pool_exec.map(run, samples))
    else:
        rows = [run(sample) for sample in samples]
    _write_jsonl(args.out, rows)
    failed = sum(1 for row in rows if "error" in row)
    summary = {
        "command": "rank",
        "pool": pool.name,
        "anchors": len(pool.anchors),
        "samples": len(samples),
        "ok": len(samples) - failed,
        "failed": failed,
        "scheduler": engine.scheduler_name,
        "diagnose": bool(args.diagnose),
        "out": args.out,
    }
    if not args.quiet:
        sys.stdout.write(json.dumps(summary, ensure_ascii=False) + "\n")
    return 0 if failed < len(samples) or not samples else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="anchor-rank",
        description="Domain-agnostic anchor-based ranking for LLM judges (JSONL in, JSONL out).",
    )
    parser.add_argument("--version", action="version", version=f"anchor-rank {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    cal = sub.add_parser(
        "calibrate",
        help="clean a noisy anchor pool by cross-comparing anchors on adjacent score levels",
    )
    cal.add_argument("--anchors", required=True, help="input anchor pool JSONL")
    cal.add_argument("--out", required=True, help="output calibrated anchor pool JSONL")
    cal.add_argument("--report", default=None, help="optional path for the full JSON calibration report")
    cal.add_argument("--dimension", default=os.environ.get("ANCHOR_RANK_DIMENSION", DEFAULT_DIMENSION))
    cal.add_argument("--metadata-key", action="append", default=[])
    cal.add_argument("--scale-min", type=float, default=None, dest="scale_min")
    cal.add_argument("--scale-max", type=float, default=None, dest="scale_max")
    cal.add_argument("--step", type=float, default=None)
    cal.add_argument("--decimals", type=int, default=1)
    cal.add_argument("--minimal", action="store_true", help="opt-in single-letter verdict mode")
    cal.add_argument("--conflict-threshold", type=float, default=0.4)
    cal.add_argument("--min-comparisons", type=int, default=2)
    cal.add_argument("--max-opponents-per-side", type=int, default=2)
    cal.add_argument("--min-keep-per-level", type=int, default=1)
    cal.add_argument("--strict", action="store_true", help="raise on the first failed comparison")
    cal.add_argument("--workers", type=int, default=1, help="concurrent comparison workers")
    cal.add_argument("--quiet", action="store_true", help="suppress the JSON summary on stdout")

    rnk = sub.add_parser("rank", help="rank samples against an anchor pool")
    _add_pool_scale_args(rnk)
    rnk.add_argument("--samples", required=True, help="samples JSONL (one sample object per line)")
    rnk.add_argument("--out", required=True, help="output results JSONL")
    rnk.add_argument("--scheduler", choices=["coarse_to_fine", "binary_search"], default="coarse_to_fine")
    rnk.add_argument("--diagnose", action="store_true", help="add one post-ranking diagnostic candidate call")
    rnk.add_argument("--diagnostic-anchors", type=int, default=2)
    rnk.add_argument("--coarse-bands", type=int, default=4)
    rnk.add_argument("--local-anchors", type=int, default=3)
    rnk.add_argument(
        "--pivot-strategy", choices=["stable_hash", "median_length", "first"], default="stable_hash"
    )
    rnk.add_argument("--no-boundary-recheck", action="store_true")
    rnk.add_argument("--no-tie-recheck", action="store_true")

    _add_llm_args(cal)
    _add_llm_args(rnk)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "calibrate":
            return _cmd_calibrate(args)
        if args.command == "rank":
            return _cmd_rank(args)
    except (OSError, ValueError) as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 1
    parser.error(f"unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
