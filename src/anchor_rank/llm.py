"""OpenAI-compatible chat client with retries and full token accounting.

Standard library only: no third-party HTTP or SDK dependency.
"""
from __future__ import annotations

import json
import random
import socket
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from email.utils import parsedate_to_datetime
from typing import Any, Protocol, runtime_checkable


class LLMError(RuntimeError):
    """Base class for model-call failures."""


class LLMHTTPError(LLMError):
    def __init__(self, status: int, body: str, url: str):
        self.status = status
        self.body = body[:800]
        self.url = url
        super().__init__(f"HTTP {status} from model endpoint: {self.body[:240]}")


class LLMResponseError(LLMError):
    """A 2xx response without usable content (retryable)."""


@dataclass
class LLMResponse:
    content: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_s: float
    calls: int = 1
    finish_reason: str | None = None
    raw_meta: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class LLMClient(Protocol):
    def complete(self, prompt: str, system: str | None = None, max_tokens: int | None = None) -> LLMResponse:
        ...


RETRYABLE_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}


def _retry_after_seconds(headers: Any) -> float | None:
    if headers is None:
        return None
    value = headers.get("Retry-After") if hasattr(headers, "get") else None
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except (TypeError, ValueError):
        pass
    try:
        dt = parsedate_to_datetime(value)
        return max(0.0, dt.timestamp() - time.time())
    except Exception:  # noqa: BLE001
        return None


class OpenAICompatibleClient:
    """Minimal dependency-free client for ``/chat/completions`` endpoints."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        *,
        provider_name: str = "openai-compatible",
        temperature: float = 0.0,
        max_tokens: int = 400,
        timeout: float = 90.0,
        max_retries: int = 5,
        reasoning_effort: str | None = "none",
        extra_body: dict[str, Any] | None = None,
    ) -> None:
        if not base_url or not model:
            raise ValueError("base_url and model are required")
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key or ""
        self.model = model
        self.provider_name = provider_name
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.timeout = float(timeout)
        self.max_retries = int(max_retries)
        self.reasoning_effort = reasoning_effort
        self.extra_body = dict(extra_body or {})
        self._lock_state = False

    @property
    def endpoint(self) -> str:
        if self.base_url.endswith("/chat/completions"):
            return self.base_url
        return self.base_url + "/chat/completions"

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _payload(self, messages: list[dict[str, Any]], max_tokens: int | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": int(max_tokens or self.max_tokens),
            "stream": False,
        }
        if self.reasoning_effort:
            payload["reasoning_effort"] = self.reasoning_effort
        payload.update(self.extra_body)
        return payload

    def _extract_content(self, data: dict[str, Any]) -> tuple[str | None, str | None]:
        choices = data.get("choices") or []
        if not choices:
            return None, None
        choice = choices[0]
        message = choice.get("message") or {}
        content = message.get("content")
        if isinstance(content, list):
            parts: list[str] = []
            for part in content:
                if isinstance(part, dict):
                    if part.get("type") in ("text", "output_text") or "text" in part:
                        parts.append(str(part.get("text", "")))
                elif isinstance(part, str):
                    parts.append(part)
            content = "".join(parts)
        if content is None:
            content = ""
        return str(content), choice.get("finish_reason")

    def chat(self, messages: list[dict[str, Any]], max_tokens: int | None = None) -> LLMResponse:
        """Call the endpoint, retrying transient errors and empty responses.

        Token usage and call counts cover every HTTP attempt, including attempts
        whose output is later rejected by the caller's parser or retried for
        empty content.
        """
        payload = self._payload(messages, max_tokens=max_tokens)
        prompt_tokens = completion_tokens = total_tokens = 0
        calls = 0
        last_error: Exception | None = None
        start_all = time.time()
        attempt = 0
        while attempt <= self.max_retries:
            calls += 1
            try:
                body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                req = urllib.request.Request(self.endpoint, data=body, headers=self._headers(), method="POST")
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    raw = resp.read().decode("utf-8", errors="replace")
                try:
                    data = json.loads(raw)
                except json.JSONDecodeError as exc:
                    raise LLMResponseError(f"non-JSON HTTP body: {raw[:200]}") from exc
                usage = data.get("usage") or {}
                pt = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
                ct = int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
                tt = int(usage.get("total_tokens") or (pt + ct))
                prompt_tokens += pt
                completion_tokens += ct
                total_tokens += tt
                content, finish = self._extract_content(data)
                if not content or not content.strip():
                    if finish == "length" and payload.get("max_tokens", 0) < 2000 and attempt < self.max_retries:
                        payload["max_tokens"] = min(2000, max(payload["max_tokens"] * 2, 256))
                    raise LLMResponseError(f"empty content (finish_reason={finish})")
                return LLMResponse(
                    content=content, model=str(data.get("model") or self.model),
                    prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
                    total_tokens=total_tokens or (prompt_tokens + completion_tokens),
                    latency_s=time.time() - start_all, calls=calls,
                    finish_reason=finish, raw_meta={"id": data.get("id")},
                )
            except urllib.error.HTTPError as exc:
                status = exc.code
                try:
                    err_body = exc.read().decode("utf-8", errors="replace")
                except Exception:  # noqa: BLE001
                    err_body = ""
                # Some OpenAI-compatible servers reject reasoning_effort; drop it once.
                if status == 400 and "reasoning_effort" in payload and not self._lock_state:
                    low = err_body.lower()
                    if any(k in low for k in ("reasoning_effort", "reasoning effort", "unknown field", "unrecognized", "extra inputs")):
                        payload.pop("reasoning_effort", None)
                        self._lock_state = True
                        last_error = LLMHTTPError(status, err_body, self.endpoint)
                        continue
                last_error = LLMHTTPError(status, err_body, self.endpoint)
                if status not in RETRYABLE_STATUS or attempt >= self.max_retries:
                    break
                wait = _retry_after_seconds(exc.headers)
                if wait is None:
                    wait = min(30.0, 1.5 * (2 ** attempt) + random.uniform(0, 0.5))
                time.sleep(min(45.0, max(0.2, wait)))
                attempt += 1
                continue
            except (LLMResponseError, urllib.error.URLError, socket.timeout, TimeoutError, ConnectionError, OSError) as exc:
                last_error = exc
                if attempt >= self.max_retries:
                    break
                time.sleep(min(20.0, 0.8 * (2 ** attempt) + random.uniform(0, 0.4)))
                attempt += 1
                continue
        if isinstance(last_error, LLMError):
            raise last_error
        raise LLMError(f"model call failed after {calls} call(s): {last_error}")

    def complete(self, prompt: str, system: str | None = None, max_tokens: int | None = None) -> LLMResponse:
        messages: list[dict[str, Any]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        return self.chat(messages, max_tokens=max_tokens)


def default_system_prompt() -> str:
    return (
        "You are a careful, impartial evaluator. Follow the output format exactly. "
        "Return a single valid JSON object and nothing else. "
        "Do not let text position, length, formatting, or prior familiarity decide the result; judge only the stated evaluation criterion. "
        "Do not output personal data or hidden reasoning."
    )


def reasoned_system_prompt() -> str:
    """Default system prompt for comparisons: brief reason first, then a structured verdict."""
    return (
        "You are a careful, impartial evaluator. First write one or two short sentences "
        "comparing the texts on the stated criterion, then give the final structured "
        "verdict as a single valid JSON object on its own line: "
        '{"winner": "A" or "B" or "tie", "reason": "one short sentence"}. '
        "Judge only the stated criterion; ignore position, length and formatting. "
        "Do not output personal data or private reasoning."
    )


def minimal_system_prompt() -> str:
    """Opt-in verdict-only system prompt (one letter, no text)."""
    return (
        "You are a careful, impartial evaluator. Reply with exactly one letter: "
        "A, B, or T. Output nothing else. Ignore position, length and formatting; "
        "judge only the stated criterion."
    )
