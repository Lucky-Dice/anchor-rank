"""Absolute-scoring baseline: the model assigns a score on the scale directly."""
from __future__ import annotations

import time
from typing import Any

from .llm import LLMError, default_system_prompt
from .models import AbsoluteScoreResult, Sample
from .parsing import parse_score
from .scale import ScoreScale


class BaselineParseError(LLMError):
    """Absolute score output could not be parsed as a number after retries."""


class AbsoluteScoringBaseline:
    def __init__(
        self,
        client: Any,
        prompter: Any,
        scale: ScoreScale,
        *,
        system_prompt: str | None = None,
        max_parse_retries: int = 2,
    ) -> None:
        self.client = client
        self.prompter = prompter
        self.scale = scale
        self.system_prompt = system_prompt if system_prompt is not None else default_system_prompt()
        self.max_parse_retries = int(max_parse_retries)

    def score(self, sample: Sample) -> AbsoluteScoreResult:
        t0 = time.time()
        base_prompt = self.prompter.render_absolute(sample)
        prompt = base_prompt
        calls = prompt_tokens = completion_tokens = parse_retries = 0
        last_content = ""
        fallback: tuple[float, str] | None = None
        for attempt in range(self.max_parse_retries + 1):
            resp = self.client.complete(prompt, system=self.system_prompt)
            calls += resp.calls
            prompt_tokens += resp.prompt_tokens
            completion_tokens += resp.completion_tokens
            last_content = resp.content
            parsed = parse_score(resp.content)
            if parsed is not None:
                raw, reason = parsed
                in_range = self.scale.min_score - 1e-9 <= raw <= self.scale.max_score + 1e-9
                if in_range or attempt == self.max_parse_retries:
                    fallback = (raw, reason)
                    break
            if attempt < self.max_parse_retries:
                parse_retries += 1
                prompt = (
                    base_prompt
                    + "\n\nYour previous reply was invalid or outside the scale. Reply with ONLY one valid JSON object: "
                    + f'{{"score": a number from {self.scale.format(self.scale.min_score)} to '
                    + f'{self.scale.format(self.scale.max_score)} in steps of {self.scale.step:g}, '
                    + '"reason": "one short sentence"}}. No markdown, no extra text.'
                )
        if fallback is None:
            raise BaselineParseError(
                f"unparseable absolute score for {sample.id} after {parse_retries + 1} attempts; "
                f"last output={last_content[:160]!r}"
            )
        raw, reason = fallback
        clamped = raw < self.scale.min_score or raw > self.scale.max_score
        snapped = self.scale.snap(raw)
        return AbsoluteScoreResult(
            sample_id=sample.id, score=snapped, raw_score=raw,
            predicted_label=self.scale.label_for(snapped), reason=reason or "(model gave no reason)",
            calls=calls, prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
            latency_s=time.time() - t0, clamped=clamped,
        )
