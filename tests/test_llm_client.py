"""Tests for progeny.src.llm_client."""
from __future__ import annotations

import json

import httpx
import pytest

from progeny.src.llm_client import generate, configure, LLMConfig, LLMError, GenerateResult, health_check


@pytest.fixture(autouse=True)
def _use_test_config():
    """Reset to a test config before each test."""
    configure(LLMConfig(host="127.0.0.1", port=19999, timeout_seconds=2.0, retry_attempts=0))
    yield
    configure(LLMConfig())


def _mock_chat_response(content: str) -> dict:
    return {
        "choices": [
            {
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ]
    }


class TestGenerate:
    @pytest.mark.asyncio
    async def test_successful_response(self):
        """Mocked LLM returns valid content."""
        response_body = _mock_chat_response('{"responses": []}')

        # Use httpx mock via monkeypatch
        import httpx as _httpx

        class MockResponse:
            status_code = 200
            def json(self):
                return response_body
            def raise_for_status(self):
                pass

        class MockClient:
            async def __aenter__(self):
                return self
            async def __aexit__(self, *args):
                pass
            async def post(self, url, **kwargs):
                return MockResponse()

        original = _httpx.AsyncClient
        _httpx.AsyncClient = lambda **kw: MockClient()
        try:
            result = await generate([{"role": "user", "content": "test"}])
            assert isinstance(result, GenerateResult)
            assert result.content == '{"responses": []}'
        finally:
            _httpx.AsyncClient = original

    @pytest.mark.asyncio
    async def test_connection_error_raises_llm_error(self):
        """Unreachable server raises LLMError."""
        with pytest.raises(LLMError, match="Connection failed"):
            await generate([{"role": "user", "content": "test"}])

    @pytest.mark.asyncio
    async def test_empty_content_raises_llm_error(self):
        """Empty response content raises LLMError."""
        import httpx as _httpx

        class MockResponse:
            status_code = 200
            def json(self):
                return {"choices": [{"message": {"content": ""}}]}
            def raise_for_status(self):
                pass

        class MockClient:
            async def __aenter__(self):
                return self
            async def __aexit__(self, *args):
                pass
            async def post(self, url, **kwargs):
                return MockResponse()

        original = _httpx.AsyncClient
        _httpx.AsyncClient = lambda **kw: MockClient()
        try:
            with pytest.raises(LLMError, match="Empty"):
                await generate([{"role": "user", "content": "test"}])
        finally:
            _httpx.AsyncClient = original


class TestHealthCheck:
    @pytest.mark.asyncio
    async def test_unreachable_returns_false(self):
        result = await health_check()
        assert result is False


def _patch_client(monkeypatch, body: dict, captured: list):
    """Replace httpx.AsyncClient with a stub that records the request json and returns `body`."""
    class MockResponse:
        status_code = 200
        def json(self):
            return body
        def raise_for_status(self):
            pass

    class MockClient:
        async def __aenter__(self):
            return self
        async def __aexit__(self, *args):
            pass
        async def post(self, url, **kwargs):
            captured.append(kwargs.get("json"))
            return MockResponse()

    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: MockClient())


class TestMaxTokens:
    @pytest.mark.asyncio
    async def test_request_carries_the_configured_cap(self, monkeypatch):
        captured: list = []
        _patch_client(monkeypatch, _mock_chat_response("{}"), captured)
        configure(LLMConfig(host="127.0.0.1", port=19999, retry_attempts=0, max_tokens=300))
        await generate([{"role": "user", "content": "x"}])
        assert captured[0]["max_tokens"] == 300

    @pytest.mark.asyncio
    async def test_zero_means_no_cap(self, monkeypatch):
        captured: list = []
        _patch_client(monkeypatch, _mock_chat_response("{}"), captured)
        configure(LLMConfig(host="127.0.0.1", port=19999, retry_attempts=0, max_tokens=0))
        await generate([{"role": "user", "content": "x"}])
        assert "max_tokens" not in captured[0]

    @pytest.mark.asyncio
    async def test_truncated_reply_is_flagged_and_logged(self, monkeypatch, caplog):
        body = {"choices": [{"message": {"content": '{"responses": [{"agent_id": "Ly'},
                             "finish_reason": "length"}],
                "timings": {"predicted_n": 1024}}
        _patch_client(monkeypatch, body, [])
        configure(LLMConfig(host="127.0.0.1", port=19999, retry_attempts=0, max_tokens=1024))
        with caplog.at_level("WARNING", logger="progeny.src.llm_client"):
            result = await generate([{"role": "user", "content": "x"}])
        assert result.finish_reason == "length"
        assert any("truncated" in r.message for r in caplog.records)

    @pytest.mark.asyncio
    async def test_normal_reply_reports_stop(self, monkeypatch):
        _patch_client(monkeypatch, _mock_chat_response("{}"), [])
        result = await generate([{"role": "user", "content": "x"}])
        assert result.finish_reason == "stop"

    def test_default_and_env_override(self, monkeypatch):
        monkeypatch.delenv("LLM_MAX_TOKENS", raising=False)
        assert LLMConfig().max_tokens == 1024
        monkeypatch.setenv("LLM_MAX_TOKENS", "512")
        assert LLMConfig().max_tokens == 512
