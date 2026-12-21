"""Tolerant parsers for model replies (JSON, brief reasoning followed by a verdict, prose + JSON).

Standard library only. Parsers accept surrounding prose and markdown because
models often ignore strict output instructions; when nothing usable is found
the caller retries.
"""
from __future__ import annotations

import json
import re
from typing import Any, Sequence

_FENCE_RE = re.compile(r"```(?:json|JSON)?\s*(.*?)```", re.S)


def extract_json_object(text: str) -> dict[str, Any] | None:
    if not isinstance(text, str):
        return None
    text = text.strip()
    if not text:
        return None
    candidates = [text]
    candidates.extend(m.group(1).strip() for m in _FENCE_RE.finditer(text))
    decoder = json.JSONDecoder()
    for cand in candidates:
        try:
            value = json.loads(cand)
            if isinstance(value, dict):
                return value
        except Exception:  # noqa: BLE001
            pass
    for m in list(re.finditer(r"\{", text))[:16]:
        try:
            value, _end = decoder.raw_decode(text[m.start():])
            if isinstance(value, dict):
                return value
        except Exception:  # noqa: BLE001
            continue
    return None


def _clean_reason(value: Any, limit: int = 600) -> str:
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        value = "; ".join(str(x) for x in value)
    elif isinstance(value, dict):
        value = json.dumps(value, ensure_ascii=False)
    s = re.sub(r"\s+", " ", str(value)).strip()
    return s[:limit]


def _prose_before_verdict(text: str, end_index: int, limit: int = 320) -> str:
    """Text written before the structured verdict, used as the brief reason."""
    head = text[:end_index].strip()
    head = re.sub(
        r"(?:final\s+)?(?:verdict|winner|answer|judgment|judgement|conclusion)\s*(?:is)?\s*[:\-]?\s*$",
        "", head, flags=re.I,
    )
    head = head.strip().strip("-*#> \t\r\n")
    return _clean_reason(head, limit)


def _normalize_winner(raw: Any) -> str | None:
    if raw is None or isinstance(raw, bool):
        return None
    s = str(raw).strip().lower()
    s = re.sub(r"^[\s\"'`*]+|[\s\"'`*。.,;:!]+$", "", s)
    if s in {"a", "text a", "option a", "left", "first", "candidate"}:
        return "A"
    if s in {"b", "text b", "option b", "right", "second", "anchor"}:
        return "B"
    if s in {"tie", "draw", "equal", "same", "inconclusive", "neither", "平局", "相当"}:
        return "tie"
    m = re.match(r"^(?:option|text)?\s*([ab])\b", s)
    if m and len(s) <= 24 and not re.search(r"\b(?:not|than|better|worse|but)\b", s):
        return m.group(1).upper()
    return None


_FINAL_VERDICT_RE = re.compile(
    r"(?:final\s+)?(?:verdict|winner|answer|judgment|judgement|conclusion)\s*(?:is)?\s*[:\-：]?\s*"
    r"[\"'`*]*\s*(A|B|tie|draw|equal)\b",
    re.I,
)


def parse_winner(content: str) -> tuple[str, str] | None:
    """Return (winner_slot, reason) from a reason-first reply with a structured verdict.

    Accepted forms, in order of preference:
      1. a JSON object with ``winner``/``result``/... and ``reason``/``rationale``/...;
      2. an inline ``"winner": "A"`` fragment;
      3. prose (one or two sentences of comparison) followed by a final
         ``Verdict: A`` / ``Winner is B`` / ``Final answer: tie`` line.
    """
    if not isinstance(content, str):
        return None
    obj = extract_json_object(content)
    if obj is not None:
        raw = None
        for key in ("winner", "result", "choice", "better", "verdict", "answer"):
            if key in obj:
                raw = obj[key]
                break
        normalized = _normalize_winner(raw)
        if normalized is not None:
            reason = ""
            for key in ("reason", "rationale", "explanation", "justification", "comment"):
                if key in obj:
                    reason = _clean_reason(obj[key], 400)
                    break
            if not reason:
                brace = content.find("{")
                if brace > 0:
                    reason = _prose_before_verdict(content, brace)
            return normalized, reason
    m = re.search(r'"winner"\s*:\s*"([^"]{1,24})"', content, flags=re.I)
    if m:
        normalized = _normalize_winner(m.group(1))
        if normalized is not None:
            m2 = re.search(r'"reason"\s*:\s*"([^"]{0,600})', content, flags=re.I)
            return normalized, _clean_reason(m2.group(1) if m2 else "")
    last: re.Match[str] | None = None
    for m in _FINAL_VERDICT_RE.finditer(content):
        last = m
    if last is not None:
        normalized = _normalize_winner(last.group(1))
        if normalized is not None:
            return normalized, _prose_before_verdict(content, last.start())
    return None


_MINIMAL_TOKENS = {
    "a": "A", "b": "B",
    "t": "tie", "tie": "tie", "tied": "tie", "equal": "tie", "draw": "tie",
    "平": "tie", "平局": "tie",
}


def parse_minimal_winner(content: str) -> tuple[str, str] | None:
    """Parse a verdict-only reply such as 'A', 'B.' or 'T' (or a JSON winner).

    Explicit opt-in minimal mode. Returns (winner_slot, "") where winner_slot
    is 'A', 'B' or 'tie'. Long explanations are rejected unless they start
    with an explicit verdict token, so an off-format explanation cannot be
    mistaken for a verdict letter.
    """
    if not isinstance(content, str):
        return None
    text = content.strip()
    if not text:
        return None
    if text.startswith("{") or text.startswith("```"):
        parsed = parse_winner(text)
        if parsed is not None:
            return parsed[0], ""
    cleaned = re.sub(r"\s+", " ", text).strip()
    cleaned = re.sub(r"^(?:answer|verdict|winner|choice)\s*[:\-]?\s*", "", cleaned, flags=re.I)
    cleaned = re.sub(r"[^A-Za-z\u4e00-\u9fff]+", " ", cleaned).strip()
    if not cleaned:
        return None
    first = cleaned.split()[0]
    token = _MINIMAL_TOKENS.get(first.lower()) or _MINIMAL_TOKENS.get(first)
    if token is not None and len(cleaned) <= 24:
        return token, ""
    if len(text) <= 48:
        m = re.match(r"^\W*(A|B|T|Tie|tie|equal)\b", text)
        if m:
            return _MINIMAL_TOKENS.get(m.group(1).lower(), "tie"), ""
    return None


def parse_score(content: str) -> tuple[float, str] | None:
    """Return (score, reason) from an absolute scoring reply."""
    obj = extract_json_object(content)
    if obj is None:
        return None
    raw = None
    for key in ("score", "rating", "overall", "overall_score", "absolute_score", "value"):
        if key in obj:
            raw = obj[key]
            break
    if raw is None:
        return None
    if isinstance(raw, str):
        m = re.search(r"-?\d+(?:\.\d+)?", raw)
        if not m:
            return None
        raw = m.group(0)
    try:
        score = float(raw)
    except (TypeError, ValueError):
        return None
    reason = ""
    for key in ("reason", "rationale", "explanation", "justification", "comment"):
        if key in obj:
            reason = _clean_reason(obj[key])
            break
    return score, reason


def parse_suggestions(content: str) -> list[str] | None:
    """Return a list of 1-5 suggestion strings, or None if unparseable."""
    obj = extract_json_object(content)
    if obj is None:
        return None
    raw = None
    for key in ("suggestions", "improvements", "advice", "items", "suggestion"):
        if key in obj:
            raw = obj[key]
            break
    if raw is None:
        lists = [v for v in obj.values() if isinstance(v, list)]
        raw = lists[0] if len(lists) == 1 else None
    if isinstance(raw, str):
        raw = [raw]
    if not isinstance(raw, list):
        return None
    out: list[str] = []
    for item in raw:
        if isinstance(item, dict):
            item = item.get("suggestion") or item.get("text") or item.get("advice") or ""
        s = _clean_reason(item, limit=400)
        s = re.sub(r"^[-*\u2022\d.)\u3001\s]+", "", s).strip()
        if s:
            out.append(s)
        if len(out) >= 5:
            break
    return out or None


def parse_coarse_band(content: str, band_count: int) -> int | None:
    """Parse a coarse band number and return its 0-based index.

    Bands are presented to the model numbered 1..band_count; a plain 0 is
    tolerated as 0-based index 0.
    """
    if not isinstance(content, str) or band_count < 1:
        return None
    obj = extract_json_object(content)
    raw: Any = None
    if obj is not None:
        for key in ("band", "bucket", "coarse_band", "bin", "level", "index", "choice", "group"):
            if key in obj:
                raw = obj[key]
                break
        if raw is None:
            for value in obj.values():
                if isinstance(value, dict):
                    for key in ("band", "bucket", "bin", "index"):
                        if key in value:
                            raw = value[key]
                            break
                if raw is not None:
                    break
    if raw is None:
        m = re.search(
            r'"?\b(?:band|bucket|coarse_band|bin|level)\b"?\s*[:=]\s*["\']?\s*(?:band\s*)?#?\s*(\d+)',
            content, flags=re.I,
        )
        if m:
            raw = m.group(1)
    if raw is None:
        m = re.search(r"\b(?:band|bucket|group)\s*#?\s*(\d+)\b", content, flags=re.I)
        if m:
            raw = m.group(1)
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        n = int(raw)
    else:
        s = str(raw).strip().lower().replace("#", "")
        m = re.search(r"(?<!\d)(\d+)(?!\d)", s)
        if not m:
            return None
        n = int(m.group(1))
    if 1 <= n <= band_count:
        return n - 1
    if n == 0:
        return 0
    return None


_RESULT_WIN = {"win", "candidate", "candidate wins", "candidate_win", "better", "stronger", "a", "yes", "true"}
_RESULT_LOSS = {"loss", "lose", "anchor", "anchor wins", "anchor_win", "worse", "weaker", "b", "no", "false"}
_RESULT_TIE = {"tie", "draw", "equal", "same", "平局", "相当"}


def _normalize_local_result(raw: Any) -> str | None:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)) and raw in (0, 1):
        return "win" if int(raw) == 1 else "loss"
    s = re.sub(r"\s+", " ", str(raw).strip().lower())
    s = re.sub(r"^[\"'`*]+|[\"'`*。.,;:!]+$", "", s)
    if s in _RESULT_WIN:
        return "win"
    if s in _RESULT_LOSS:
        return "loss"
    if s in _RESULT_TIE:
        return "tie"
    if "tie" in s or "equal" in s or "draw" in s or "平局" in s:
        return "tie"
    if "candidate" in s and any(k in s for k in ("win", "better", "stronger", "beat")):
        return "win"
    if ("anchor" in s or "reference" in s) and any(k in s for k in ("win", "better", "stronger", "beat")):
        return "loss"
    if s.startswith("win"):
        return "win"
    if s.startswith(("loss", "lose")):
        return "loss"
    return None


def parse_local_ranking(content: str, anchor_ids: Sequence[str]) -> tuple[dict[str, str], str] | None:
    """Parse a local-ranking reply: the candidate's verdict against every listed anchor.

    Returns ``(verdicts, reason)`` where ``verdicts[anchor_id]`` is ``"win"``
    (candidate stronger than that anchor), ``"loss"`` or ``"tie"``. Every
    requested anchor must receive a verdict; otherwise ``None`` is returned so
    the caller can retry.
    """
    if not isinstance(content, str):
        return None
    ids = [str(a) for a in anchor_ids]
    if not ids:
        return None
    obj = extract_json_object(content)
    if obj is None:
        return None
    raw = None
    for key in ("verdicts", "results", "comparisons", "judgments", "judgements", "verdict", "ranking"):
        if key in obj:
            raw = obj[key]
            break
    if raw is None:
        if all(aid in obj for aid in ids):
            raw = {aid: obj[aid] for aid in ids}
        else:
            return None
    items: list[tuple[str, Any]] = []
    if isinstance(raw, dict):
        for k, v in raw.items():
            if isinstance(v, dict):
                res = v.get("result", v.get("verdict", v.get("outcome", v.get("candidate_result"))))
                items.append((str(k), res))
            else:
                items.append((str(k), v))
    elif isinstance(raw, list):
        for item in raw:
            if not isinstance(item, dict):
                return None
            aid = None
            for key in ("anchor", "anchor_id", "id", "reference", "anchorId"):
                if key in item:
                    aid = item[key]
                    break
            res = None
            for key in ("result", "verdict", "outcome", "candidate_result", "comparison", "winner"):
                if key in item:
                    res = item[key]
                    break
            if aid is not None:
                items.append((str(aid), res))
    else:
        return None
    if not items:
        return None
    by_lower = {str(a).lower(): str(a) for a in ids}
    verdicts: dict[str, str] = {}
    for aid, res in items:
        canonical = aid if aid in ids else by_lower.get(aid.lower())
        if canonical is None:
            continue
        normalized = _normalize_local_result(res)
        if normalized is None:
            return None
        verdicts[canonical] = normalized
    if any(aid not in verdicts for aid in ids):
        return None
    reason = ""
    for key in ("reason", "rationale", "explanation", "justification", "comment"):
        if key in obj:
            reason = _clean_reason(obj[key], 400)
            break
    if not reason:
        brace = content.find("{")
        if brace > 0:
            reason = _prose_before_verdict(content, brace)
    return verdicts, reason
