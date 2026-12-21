"""Bidirectional swapped comparator: cancels position bias by asking both orders.

By default each call asks the model to write a brief reason (one or two
sentences) and then a structured JSON verdict, so comparison quality does not
collapse. Verdict-only single-letter output remains available as an explicit
``minimal=True`` opt-in.
"""
from __future__ import annotations

import time
from typing import Any

from .llm import LLMError, default_system_prompt, minimal_system_prompt, reasoned_system_prompt
from .models import Anchor, ComparisonResult, OrderJudgment, Outcome, Sample
from .parsing import parse_minimal_winner, parse_winner


class ComparisonParseError(LLMError):
    """Model output could not be parsed as a winner even after retries."""


def _candidate_relative(winner_slot: str, candidate_slot: str) -> str:
    if winner_slot == "tie":
        return "tie"
    if winner_slot == candidate_slot:
        return "win"
    return "loss"


class BidirectionalComparator:
    """Compare a candidate against an anchor in both presentation orders.

    Forward call: candidate in slot A, anchor in slot B.
    Reverse call: anchor in slot A, candidate in slot B.
    A WIN/LOSS verdict requires both calls to agree once mapped back to the
    candidate. Any disagreement or explicit tie yields TIE.
    """

    def __init__(
        self,
        client: Any,
        prompter: Any,
        *,
        system_prompt: str | None = None,
        max_parse_retries: int = 2,
        minimal: bool = False,
        minimal_max_tokens: int = 16,
        max_tokens: int | None = None,
    ) -> None:
        self.client = client
        self.prompter = prompter
        self.minimal = bool(minimal)
        self.minimal_max_tokens = int(minimal_max_tokens)
        self.max_tokens = None if max_tokens is None else int(max_tokens)
        if system_prompt is not None:
            self.system_prompt = system_prompt
        elif self.minimal:
            self.system_prompt = minimal_system_prompt()
        else:
            self.system_prompt = reasoned_system_prompt()
        self.max_parse_retries = int(max_parse_retries)

    def _complete(self, prompt: str) -> Any:
        if self.minimal:
            return self.client.complete(prompt, system=self.system_prompt, max_tokens=self.minimal_max_tokens)
        if self.max_tokens is not None:
            return self.client.complete(prompt, system=self.system_prompt, max_tokens=self.max_tokens)
        return self.client.complete(prompt, system=self.system_prompt)

    def _judge_one_order(self, sample: Sample, anchor: Anchor, order: str) -> OrderJudgment:
        if order == "candidate_first":
            text_a, text_b, candidate_slot, anchor_slot = sample.text, anchor.text, "A", "B"
        elif order == "anchor_first":
            text_a, text_b, candidate_slot, anchor_slot = anchor.text, sample.text, "B", "A"
        else:
            raise ValueError(f"unknown order: {order!r}")
        base_prompt = self.prompter.render_comparison(
            sample, anchor, text_a, text_b, candidate_slot, anchor_slot, order,
            minimal=self.minimal,
        )
        prompt = base_prompt
        calls = prompt_tokens = completion_tokens = parse_retries = 0
        last_content = ""
        for attempt in range(self.max_parse_retries + 1):
            resp = self._complete(prompt)
            calls += resp.calls
            prompt_tokens += resp.prompt_tokens
            completion_tokens += resp.completion_tokens
            last_content = resp.content
            parsed = parse_minimal_winner(resp.content) if self.minimal else parse_winner(resp.content)
            if parsed is not None:
                winner_slot, reason = parsed
                return OrderJudgment(
                    order=order, candidate_slot=candidate_slot, winner_slot=winner_slot,
                    candidate_result=_candidate_relative(winner_slot, candidate_slot),
                    reason=reason or "",
                    calls=calls, prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens, parse_retries=parse_retries,
                )
            if attempt < self.max_parse_retries:
                parse_retries += 1
                if self.minimal:
                    prompt = (
                        base_prompt
                        + "\n\nYour previous reply could not be parsed. Reply with ONLY one letter: "
                        "A, B, or T. No other text."
                    )
                else:
                    prompt = (
                        base_prompt
                        + "\n\nYour previous reply could not be parsed. Reply with ONLY one valid JSON object: "
                        '{"winner":"A|B|tie","reason":"one short sentence"}. No markdown, no extra text.'
                    )
        raise ComparisonParseError(
            f"unparseable winner for {sample.id} vs {anchor.id} ({order}) after "
            f"{parse_retries + 1} attempts; last output={last_content[:160]!r}"
        )


    def compare(self, sample: Sample, anchor: Anchor, round_index: int = 0) -> ComparisonResult:
        t0 = time.time()
        forward = self._judge_one_order(sample, anchor, "candidate_first")
        reverse = self._judge_one_order(sample, anchor, "anchor_first")
        f = forward.candidate_result
        r = reverse.candidate_result
        if f == "win" and r == "win":
            outcome = Outcome.WIN
        elif f == "loss" and r == "loss":
            outcome = Outcome.LOSS
        else:
            outcome = Outcome.TIE
        return ComparisonResult(
            sample_id=sample.id,
            anchor_id=anchor.id,
            anchor_score=anchor.score,
            anchor_label=anchor.label,
            round_index=round_index,
            outcome=outcome.value,
            forward=forward,
            reverse=reverse,
            locked=outcome == Outcome.TIE,
            tied_due_to_flip={f, r} == {"win", "loss"},
            calls=forward.calls + reverse.calls,
            prompt_tokens=forward.prompt_tokens + reverse.prompt_tokens,
            completion_tokens=forward.completion_tokens + reverse.completion_tokens,
            latency_s=time.time() - t0,
        )
