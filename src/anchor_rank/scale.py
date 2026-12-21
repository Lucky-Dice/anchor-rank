"""Score grid utilities shared by baselines, schedulers and applications."""
from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal, ROUND_HALF_UP


@dataclass
class ScoreScale:
    """A finite ordered score grid, e.g. 1.0..9.0 in steps of 0.5."""

    min_score: float
    max_score: float
    step: float
    decimals: int = 1
    labels: dict[float, str] = field(default_factory=dict)
    unit: str = "score"

    def __post_init__(self) -> None:
        if self.step <= 0:
            raise ValueError("score step must be positive")
        if self.max_score < self.min_score:
            raise ValueError("max_score must be >= min_score")
        normalized: dict[float, str] = {}
        for key, value in (self.labels or {}).items():
            normalized[float(key)] = str(value)
        self.labels = normalized

    def clip(self, score: float) -> float:
        return min(self.max_score, max(self.min_score, float(score)))

    def snap(self, score: float) -> float:
        """Round to the nearest grid value (half up), clamping to the scale."""
        score = self.clip(score)
        step = Decimal(str(self.step))
        lo = Decimal(str(self.min_score))
        units = ((Decimal(str(score)) - lo) / step).quantize(Decimal("1"), rounding=ROUND_HALF_UP)
        value = lo + units * step
        value = min(Decimal(str(self.max_score)), max(lo, value))
        return float(round(value, self.decimals + 2))

    def format(self, score: float) -> str:
        return f"{float(score):.{self.decimals}f}"

    def label_for(self, score: float, tolerance: float | None = None) -> str:
        tol = self.step / 2 if tolerance is None else tolerance
        for level, label in self.labels.items():
            if abs(level - float(score)) <= tol + 1e-9:
                return label
        return self.format(score)

    def grid(self) -> list[float]:
        n = int(round((self.max_score - self.min_score) / self.step))
        return [round(self.min_score + i * self.step, self.decimals + 2) for i in range(n + 1)]
