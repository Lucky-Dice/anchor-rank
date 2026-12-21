"""anchor-rank: domain-agnostic anchor-based ranking for large language models.

Public API (0.3.0)
------------------
Data structures : Sample, Anchor, AnchorPool, OrderJudgment, ComparisonResult,
                  RankingResult, AbsoluteScoreResult, Outcome, ScoreScale
LLM adapter     : OpenAICompatibleClient, LLMClient, LLMResponse, LLMError
Prompts         : PromptTemplates, TemplatePrompter, format_neighbor_anchors,
                  format_coarse_bands, format_anchors_for_ranking
Parsing         : parse_winner, parse_minimal_winner, parse_suggestions,
                  parse_coarse_band, parse_local_ranking
Comparator      : BidirectionalComparator (reason-first default; minimal=True opt-in)
Scheduler       : CoarseToFineRanker (default), BinarySearchRanker (tie recheck),
                  BinarySearchScheduler alias, SwissSystemScheduler, TournamentScheduler,
                  create_scheduler, make_coarse_bands
Baseline        : AbsoluteScoringBaseline
Calibration     : AnchorCalibrator, CalibrationResult, calibrate_anchors,
                  bradley_terry, spearman_correlation, pair_key
Orchestration   : AnchorRankEngine (rank + decoupled diagnose)
CLI             : python -m anchor_rank calibrate|rank  (console script anchor-rank)
"""
from .baseline import AbsoluteScoringBaseline, BaselineParseError
from .calibration import (
    AnchorCalibrator,
    CalibrationResult,
    bradley_terry,
    calibrate_anchors,
    pair_key,
    spearman_correlation,
)
from .comparator import BidirectionalComparator, ComparisonParseError
from .engine import AnchorRankEngine, summarize_path
from .llm import (
    LLMClient,
    LLMError,
    LLMHTTPError,
    LLMResponse,
    LLMResponseError,
    OpenAICompatibleClient,
    default_system_prompt,
    minimal_system_prompt,
    reasoned_system_prompt,
)
from .models import (
    AbsoluteScoreResult,
    Anchor,
    AnchorPool,
    ComparisonResult,
    OrderJudgment,
    Outcome,
    RankingResult,
    Sample,
)
from .parsing import (
    parse_coarse_band,
    parse_local_ranking,
    parse_minimal_winner,
    parse_suggestions,
    parse_winner,
)
from .prompts import (
    DEFAULT_ABSOLUTE_TEMPLATE,
    DEFAULT_COARSE_TEMPLATE,
    DEFAULT_COMPARISON_TEMPLATE,
    DEFAULT_DIAGNOSTIC_TEMPLATE,
    DEFAULT_LOCAL_RANKING_TEMPLATE,
    DEFAULT_MINIMAL_COMPARISON_TEMPLATE,
    PromptTemplates,
    TemplatePrompter,
    format_anchors_for_ranking,
    format_coarse_bands,
    format_neighbor_anchors,
    render_template,
)
from .scale import ScoreScale
from .scheduler import (
    DEFAULT_SCHEDULER,
    SCHEDULER_REGISTRY,
    BinarySearchRanker,
    BinarySearchScheduler,
    CoarseToFineRanker,
    RankingError,
    RankingScheduler,
    SwissSystemScheduler,
    TournamentScheduler,
    create_scheduler,
    make_coarse_bands,
)

__version__ = "0.3.0"

__all__ = [
    "__version__",
    # models / scale
    "Sample", "Anchor", "AnchorPool", "OrderJudgment", "ComparisonResult",
    "RankingResult", "AbsoluteScoreResult", "Outcome", "ScoreScale",
    # llm
    "LLMClient", "LLMResponse", "LLMError", "LLMHTTPError", "LLMResponseError",
    "OpenAICompatibleClient", "default_system_prompt", "minimal_system_prompt",
    "reasoned_system_prompt",
    # prompts / parsing
    "PromptTemplates", "TemplatePrompter", "render_template", "format_neighbor_anchors",
    "format_coarse_bands", "format_anchors_for_ranking",
    "DEFAULT_COMPARISON_TEMPLATE", "DEFAULT_ABSOLUTE_TEMPLATE",
    "DEFAULT_MINIMAL_COMPARISON_TEMPLATE", "DEFAULT_DIAGNOSTIC_TEMPLATE",
    "DEFAULT_COARSE_TEMPLATE", "DEFAULT_LOCAL_RANKING_TEMPLATE",
    "parse_winner", "parse_minimal_winner", "parse_suggestions",
    "parse_coarse_band", "parse_local_ranking",
    # comparator / scheduler / baseline
    "BidirectionalComparator", "ComparisonParseError",
    "RankingScheduler", "RankingError", "CoarseToFineRanker", "BinarySearchRanker",
    "BinarySearchScheduler", "SwissSystemScheduler", "TournamentScheduler",
    "DEFAULT_SCHEDULER", "SCHEDULER_REGISTRY", "create_scheduler", "make_coarse_bands",
    "AbsoluteScoringBaseline", "BaselineParseError",
    # calibration
    "AnchorCalibrator", "CalibrationResult", "calibrate_anchors",
    "bradley_terry", "spearman_correlation", "pair_key",
    # orchestration
    "AnchorRankEngine", "summarize_path",
]
