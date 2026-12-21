# Changelog

All notable changes to `anchor-rank` are documented here. This project follows
[Semantic Versioning](https://semver.org/).

## [0.3.0] - 2026-12-21

### Changed

- **Default comparator now asks for a brief reason first, then a structured JSON
  verdict** (`BidirectionalComparator`, `reasoned_system_prompt()`). The old
  verdict-only single-letter mode is still available as an explicit
  `minimal=True` opt-in (`minimal_system_prompt()`, `minimal_max_tokens=16`).
- **Default ranking strategy is now `CoarseToFineRanker`**: one cheap coarse-band
  call (`coarse_max_tokens=120`) places the candidate in one of `coarse_bands`
  bands, then one local-ranking call (`local_max_tokens=240`) judges the
  candidate against 2-4 anchors around that band and returns per-anchor
  verdicts plus a brief reason. Placement is derived from those verdicts
  (wins/losses bracket, tie lock, one-step extrapolation, band fallback).
- `create_scheduler()` defaults to `"coarse_to_fine"`; `DEFAULT_SCHEDULER` and
  `SCHEDULER_REGISTRY` expose the available strategies.

### Added

- **Tie recheck in `BinarySearchRanker`**: an undecided round no longer locks
  the level immediately. It swaps in a different anchor at the same level and
  rechecks once (`tie_recheck=True`); only if that recheck is still undecided is
  the level locked. New result fields `tie_recheck_triggered` and
  `tie_recheck_count`, and `ComparisonResult.tie_recheck`.
- Parsers `parse_coarse_band` and `parse_local_ranking`, prompt templates
  `DEFAULT_COARSE_TEMPLATE` / `DEFAULT_LOCAL_RANKING_TEMPLATE`, renderers
  `render_coarse` / `render_local_ranking`, and formatting helpers
  `format_coarse_bands` / `format_anchors_for_ranking`.
- `RankingResult.coarse` and `RankingResult.local_verdicts`; `summarize_path()`
  understands both coarse-to-fine and binary-search paths.
- **CLI entry point**: `anchor-rank calibrate` and `anchor-rank rank`
  (`python -m anchor_rank ...`), pure standard library, JSONL in/out,
  credentials from flags or `ANCHOR_RANK_*` environment variables.
- `LICENSE` (MITNC-1.0, "MIT + NO CLAUDE": MIT-style terms excluding
  Anthropic, PBC; source-available rather than an OSI-approved open source
  license), `CHANGELOG.md`, `.github/workflows/ci.yml` (Python 3.9-3.12
  offline unit tests).
- New offline tests for the reasoned default, coarse-to-fine ranker, tie
  recheck, minimal opt-in mode, and CLI commands.

### Compatibility

- `BinarySearchScheduler` remains as a backward-compatible alias of
  `BinarySearchRanker`.
- `AnchorRankEngine(..., scheduler="binary_search", minimal_comparisons=False)`
  reproduces the binary-search + JSON-reason path; pass
  `minimal_comparisons=True` for letter-only comparisons.

## [0.2.0] - 2026-12-20

### Added

- Anchor-pool self-calibration (`AnchorCalibrator`, `calibrate_anchors`,
  `bradley_terry`, `spearman_correlation`): sparse adjacent-level
  cross-comparisons, conflict-rate filtering, Bradley-Terry diagnostics.
- Decoupled post-ranking diagnostics (`AnchorRankEngine.diagnose` /
  `rank_and_suggest`).
- Boundary recheck in binary search: extreme verdicts are confirmed against a
  second anchor at the boundary level before extrapolating.
- Minimal verdict-only mode (single-letter A/B/T) and `PromptTemplates.comparison_minimal`.

## [0.1.0] - 2026-12-20

### Added

- Initial kernel: `Sample`, `Anchor`, `AnchorPool`, `ScoreScale`,
  `OpenAICompatibleClient`, bidirectional swapped comparator,
  binary-search scheduler, absolute-scoring baseline.

[0.3.0]: https://github.com/Lucky-Dice/anchor-rank/releases/tag/v0.3.0
