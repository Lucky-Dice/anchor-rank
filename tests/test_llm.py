"""Offline tests for the OpenAI-compatible client's retry logic using a fake transport."""
from __future__ import annotations

import io
import json
import unittest
import urllib.error
from unittest import mock

from anchor_rank.llm import LLMError, LLMHTTPError, OpenAICompatibleClient


class FakeHTTPResponse:
    def __init__(self, payload: dict) -> None:
        self._body = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> "FakeHTTPResponse":
        return self

    def __exit__(self, *exc) -> bool:
        return False


def ok_payload(content: str = '{"winner":"A","reason":"x"}', pt: int = 30, ct: int = 10) -> dict:
    return {
        "id": "cmpl-1",
        "model": "fake-model",
        "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct},
    }


def http_error(status: int, body: str) -> urllib.error.HTTPError:
    return urllib.error.HTTPError("http://example.test/v1/chat/completions", status, "err", {}, io.BytesIO(body.encode("utf-8")))


class LLMClientTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = OpenAICompatibleClient(
            "http://example.test/v1", "test-key", "fake-model",
            max_retries=3, max_tokens=100, reasoning_effort="none",
        )

    def test_success_single_call(self) -> None:
        with mock.patch("anchor_rank.llm.urllib.request.urlopen", return_value=FakeHTTPResponse(ok_payload())) as m:
            resp = self.client.complete("hello")
        self.assertEqual(m.call_count, 1)
        self.assertEqual(resp.calls, 1)
        self.assertEqual(resp.content, '{"winner":"A","reason":"x"}')
        self.assertEqual((resp.prompt_tokens, resp.completion_tokens, resp.total_tokens), (30, 10, 40))

    def test_retries_on_500_then_succeeds(self) -> None:
        effects = [http_error(500, "boom"), FakeHTTPResponse(ok_payload())]
        with mock.patch("anchor_rank.llm.urllib.request.urlopen", side_effect=effects) as m, \
                mock.patch("anchor_rank.llm.time.sleep", return_value=None):
            resp = self.client.complete("hello")
        self.assertEqual(m.call_count, 2)
        self.assertEqual(resp.calls, 2)
        self.assertEqual(resp.content, '{"winner":"A","reason":"x"}')

    def test_retries_on_empty_content(self) -> None:
        empty = ok_payload(content="", pt=11, ct=0)
        good = ok_payload(pt=30, ct=10)
        effects = [FakeHTTPResponse(empty), FakeHTTPResponse(good)]
        with mock.patch("anchor_rank.llm.urllib.request.urlopen", side_effect=effects) as m, \
                mock.patch("anchor_rank.llm.time.sleep", return_value=None):
            resp = self.client.complete("hello")
        self.assertEqual(m.call_count, 2)
        self.assertEqual(resp.calls, 2)
        # Token usage accumulates across both attempts.
        self.assertEqual(resp.prompt_tokens, 41)
        self.assertEqual(resp.completion_tokens, 10)

    def test_drops_reasoning_effort_once_on_400(self) -> None:
        captured: list[dict] = []

        def fake_urlopen(req, timeout=None):
            captured.append(json.loads(req.data.decode("utf-8")))
            if len(captured) == 1:
                raise http_error(400, '{"error":{"message":"Unrecognized request field: reasoning_effort"}}')
            return FakeHTTPResponse(ok_payload())

        with mock.patch("anchor_rank.llm.urllib.request.urlopen", side_effect=fake_urlopen), \
                mock.patch("anchor_rank.llm.time.sleep", return_value=None):
            resp = self.client.complete("hello")
        self.assertEqual(len(captured), 2)
        self.assertIn("reasoning_effort", captured[0])
        self.assertNotIn("reasoning_effort", captured[1])
        self.assertTrue(self.client._lock_state)
        self.assertEqual(resp.calls, 2)

    def test_non_retryable_401_raises_immediately(self) -> None:
        with mock.patch("anchor_rank.llm.urllib.request.urlopen", side_effect=http_error(401, "bad key")) as m, \
                mock.patch("anchor_rank.llm.time.sleep", return_value=None):
            with self.assertRaises(LLMHTTPError) as ctx:
                self.client.complete("hello")
        self.assertEqual(ctx.exception.status, 401)
        self.assertEqual(m.call_count, 1)

    def test_exhausted_retries_raise(self) -> None:
        with mock.patch("anchor_rank.llm.urllib.request.urlopen", side_effect=http_error(503, "down")) as m, \
                mock.patch("anchor_rank.llm.time.sleep", return_value=None):
            with self.assertRaises(LLMError):
                self.client.complete("hello")
        self.assertEqual(m.call_count, 4)  # 1 initial + max_retries=3

    def test_endpoint_normalization(self) -> None:
        self.assertEqual(self.client.endpoint, "http://example.test/v1/chat/completions")
        c2 = OpenAICompatibleClient("http://example.test/v1/chat/completions", "", "m")
        self.assertEqual(c2.endpoint, "http://example.test/v1/chat/completions")
        with self.assertRaises(ValueError):
            OpenAICompatibleClient("", "", "m")


if __name__ == "__main__":
    unittest.main()
