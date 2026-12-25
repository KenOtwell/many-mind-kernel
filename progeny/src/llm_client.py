"""
LLM client for Progeny.

Thin adapter targeting llama.cpp server's OpenAI-compatible API at
/v1/chat/completions. The same interface works with Ollama, vLLM, or
any OpenAI-compatible endpoint — just change host/port.

Each call is stateless and self-contained. The prompt carries all
context. No server-side conversation history. No session state.
"""
from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from typing import Awaitable, Callable, Optional

import httpx

from shared.config import settings
from mindcore.event_log import get_event_log

logger = logging.getLogger(__name__)


def _env(key: str, default: str) -> str:
    return os.environ.get(key, default)


def _env_int(key: str, default: int) -> int:
    return int(os.environ.get(key, str(default)))


def _env_float(key: str, default: float) -> float:
    return float(os.environ.get(key, str(default)))


@dataclass
class LLMConfig:
    """LLM backend configuration.

    Connection settings (host, port, timeout) live here.
    Sampling settings (temperature, top_p) come from the model profile
    in shared.config.settings.model — set via LLM_PROFILE env var.
    """
    host: str = field(default_factory=lambda: _env("LLM_HOST", "127.0.0.1"))
    port: int = field(default_factory=lambda: _env_int("LLM_PORT", 8080))
    timeout_seconds: float = field(default_factory=lambda: _env_float("LLM_TIMEOUT", 180.0))
    retry_attempts: int = field(default_factory=lambda: _env_int("LLM_RETRIES", 1))
    # Hard cap on generated tokens per request (0 = no cap). Without it a runaway reply can run to
    # the context limit, and a reply cut off mid-JSON falls to the plaintext fallback.
    max_tokens: int = field(default_factory=lambda: _env_int("LLM_MAX_TOKENS", 1024))

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    @property
    def chat_url(self) -> str:
        return f"{self.base_url}/v1/chat/completions"


# Module-level default config
_config = LLMConfig()


def configure(config: LLMConfig) -> None:
    """Override the module-level LLM config."""
    global _config
    _config = config


@dataclass
class GenerateResult:
    """LLM response content + backend timing metadata.

    token_logprobs: per-token log probabilities from the LLM generation.
    Each entry is a dict with 'token' (str) and 'logprob' (float).
    None if the backend doesn't support logprobs or the request failed.
    Used by the uncertainty module for per-agent certainty estimation.
    """
    content: str
    prompt_tokens: int = 0
    prompt_ms: float = 0.0
    generated_tokens: int = 0
    generation_ms: float = 0.0
    cache_tokens: int = 0
    token_logprobs: list[dict] | None = None
    finish_reason: str = ""  # "stop", or "length" when the reply hit max_tokens and was truncated


async def generate(
    messages: list[dict[str, str]],
    n_keep: int = 0,
    on_text: Optional[Callable[[str], Awaitable[None] | None]] = None,
) -> GenerateResult:
    """
    Send a chat completion request to the LLM server.

    Args:
        messages: Chat completion messages array (system + user messages).
        n_keep:   Tokens to pin in KV cache (system + stable Layer 1a prefix).
                  Guaranteed not to be evicted under slot pressure.
                  0 = default (opportunistic prefix reuse only).
        on_text:  Given, the reply is STREAMED and this is called with the text so far each time it grows
                  (progeny/src/speech_stream.py reads an NPC's line out of it before the rest is written). The result is the
                  same as without it. A failed stream is retried only if no text had arrived yet: a line already acted on is
                  never generated twice.

    Returns:
        GenerateResult with response text and timing metadata.

    Raises:
        LLMError: If the LLM is unreachable or returns an error after retries.
    """
    profile = settings.model
    payload: dict = {
        "messages": messages,
        "temperature": profile.temperature,
        "top_p": profile.top_p,
        "stream": on_text is not None,
        "logprobs": True,
        "top_logprobs": 3,
    }
    if n_keep > 0:
        payload["n_keep"] = n_keep
    if _config.max_tokens > 0:
        payload["max_tokens"] = _config.max_tokens
    if profile.supports_json_mode:
        payload["response_format"] = {"type": "json_object"}

    # Event log: record the request once (content-addressable — the foundation
    # for the Phase 3 cache). The matching response points back via caused_by.
    event_log = get_event_log()
    req_id = event_log.log_llm_request(
        messages=messages,
        model=profile.name,
        sampling={
            "temperature": profile.temperature,
            "top_p": profile.top_p,
            "n_keep": n_keep,
            "json_mode": profile.supports_json_mode,
        },
    )

    last_error: Exception | None = None
    attempts = 1 + _config.retry_attempts

    received = {"text": False}
    for attempt in range(attempts):
        if received["text"]:
            break                     # a stream that broke after text arrived is not retried: the text has been acted on
        try:
            async with httpx.AsyncClient(timeout=_config.timeout_seconds) as client:
                if on_text is None:
                    response = await client.post(_config.chat_url, json=payload)
                    response.raise_for_status()
                    data = response.json()
                else:
                    data = await _read_stream(client, payload, on_text, received)

                # Extract content from OpenAI-compatible response
                choices = data.get("choices", [])
                if choices:
                    content = choices[0].get("message", {}).get("content", "")
                    if content:
                        result = _build_result(content, data)
                        if result.finish_reason == "length":
                            logger.warning(
                                "LLM reply hit max_tokens (%d) after %d tokens and was truncated; "
                                "the JSON is probably incomplete",
                                _config.max_tokens, result.generated_tokens,
                            )
                        event_log.log_llm_response(
                            result.content,
                            token_logprobs=result.token_logprobs,
                            timings={
                                "prompt_tokens": result.prompt_tokens,
                                "prompt_ms": result.prompt_ms,
                                "generated_tokens": result.generated_tokens,
                                "generation_ms": result.generation_ms,
                                "cache_tokens": result.cache_tokens,
                                "finish_reason": result.finish_reason,
                            },
                            caused_by=req_id,
                        )
                        return result

                logger.warning("LLM returned empty content on attempt %d", attempt + 1)
                last_error = LLMError("Empty response content")

        except httpx.TimeoutException as exc:
            logger.warning("LLM timeout on attempt %d: %s", attempt + 1, exc)
            last_error = LLMError(f"Timeout: {exc}")
        except httpx.HTTPStatusError as exc:
            logger.warning("LLM HTTP error on attempt %d: %s", attempt + 1, exc)
            last_error = LLMError(f"HTTP {exc.response.status_code}: {exc}")
        except httpx.ConnectError as exc:
            logger.warning("LLM connection error on attempt %d: %s", attempt + 1, exc)
            last_error = LLMError(f"Connection failed: {exc}")
        except Exception as exc:
            logger.error("Unexpected LLM error on attempt %d: %s", attempt + 1, exc)
            last_error = LLMError(f"Unexpected: {exc}")

    raise last_error or LLMError("All attempts failed")


async def _read_stream(client: httpx.AsyncClient, payload: dict, on_text: Callable, received: dict) -> dict:
    """POST with stream=true and read the server-sent events; returns the same dict a non-streamed reply would be.

    Each event is `data: {json}` with `choices[0].delta.content` (a few tokens) and `choices[0].logprobs.content`; the last ones carry
    `finish_reason` and llama.cpp's `timings`; `data: [DONE]` ends it. Cancelling the task closes the connection, and the server stops.
    """
    text: list[str] = []
    entries: list = []
    finish_reason, timings, usage = "", {}, {}
    async with client.stream("POST", _config.chat_url, json=payload) as response:
        response.raise_for_status()
        async for line in response.aiter_lines():
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            try:
                chunk = json.loads(body)
            except ValueError:
                continue
            if isinstance(chunk.get("timings"), dict):
                timings = chunk["timings"]
            if isinstance(chunk.get("usage"), dict):
                usage = chunk["usage"]
            choices = chunk.get("choices") or []
            if not choices or not isinstance(choices[0], dict):
                continue
            choice = choices[0]
            if choice.get("finish_reason"):
                finish_reason = choice["finish_reason"]
            lp = choice.get("logprobs")
            if isinstance(lp, dict) and isinstance(lp.get("content"), list):
                entries.extend(lp["content"])
            delta = (choice.get("delta") or {}).get("content")
            if delta:
                text.append(delta)
                received["text"] = True
                try:
                    outcome = on_text("".join(text))
                    if hasattr(outcome, "__await__"):
                        await outcome
                except Exception:                      # a bad listener must never cost the reply
                    logger.exception("on_text listener failed (ignored)")
    return {"choices": [{"message": {"content": "".join(text)}, "finish_reason": finish_reason,
                         "logprobs": {"content": entries} if entries else None}],
            "timings": timings, "usage": usage}


def _build_result(content: str, data: dict) -> GenerateResult:
    """Extract timing metadata and token logprobs from llama.cpp response."""
    # llama.cpp includes timings at top level; OpenAI-compat has usage
    timings = data.get("timings", {})
    usage = data.get("usage", {})

    # Extract per-token logprobs from OAI-compatible response.
    # Format: choices[0].logprobs.content = [{token, logprob, top_logprobs}, ...]
    # Graceful fallback: None if backend doesn't support logprobs.
    token_logprobs = None
    choices = data.get("choices", [])
    finish_reason = ""
    if choices and isinstance(choices[0], dict):
        finish_reason = str(choices[0].get("finish_reason") or "")
    if choices:
        logprobs_obj = choices[0].get("logprobs")
        if isinstance(logprobs_obj, dict):
            raw_content = logprobs_obj.get("content")
            if isinstance(raw_content, list):
                token_logprobs = [
                    {"token": entry.get("token", ""), "logprob": entry.get("logprob", 0.0)}
                    for entry in raw_content
                    if isinstance(entry, dict)
                ]

    return GenerateResult(
        content=content,
        prompt_tokens=timings.get("prompt_n", usage.get("prompt_tokens", 0)),
        prompt_ms=timings.get("prompt_ms", 0.0),
        generated_tokens=timings.get("predicted_n", usage.get("completion_tokens", 0)),
        generation_ms=timings.get("predicted_ms", 0.0),
        cache_tokens=timings.get("cache_n", 0),
        token_logprobs=token_logprobs,
        finish_reason=finish_reason,
    )


async def health_check() -> bool:
    """Check if the LLM server is reachable."""
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            response = await client.get(f"{_config.base_url}/health")
            return response.status_code == 200
    except Exception:
        return False


class LLMError(Exception):
    """Raised when the LLM backend is unreachable or returns an error."""
    pass
