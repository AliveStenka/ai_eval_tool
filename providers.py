"""Model providers for the benchmark.

One public call, ``BaseProvider.complete``, measures latency, reads token
usage, prices the call from ``pricing.py``, and turns API failures into a
result. A timeout or HTTP 429 is retried with exponential backoff. Any
remaining failure is returned on the result so the rest of the run continues.
"""

from __future__ import annotations

import os
import time
from abc import ABC, abstractmethod
from typing import Callable

import anthropic
import openai
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict

from pricing import MODEL_PRICING, estimate_cost_usd

_RETRYABLE_STATUS: frozenset[int] = frozenset({408, 429, 500, 502, 503, 504, 529})
_RETRYABLE_ERROR_NAMES: frozenset[str] = frozenset(
    {
        "APITimeoutError",
        "APIConnectionError",
        "RateLimitError",
        "InternalServerError",
        "OverloadedError",
    }
)


class ProviderResult(BaseModel):
    """Outcome of one model call, including a failed call that was contained."""

    model_config = ConfigDict(frozen=True)

    model: str
    text: str
    latency_sec: float
    input_tokens: int
    output_tokens: int
    cost_usd: float
    ok: bool
    error: str | None = None


class CompletionPayload:
    """Text and token counts from a single successful API response."""

    __slots__ = ("text", "input_tokens", "output_tokens")

    def __init__(self, text: str, input_tokens: int, output_tokens: int) -> None:
        """Store the text and the usage counts from one response."""
        self.text = text
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens


def _require_env(name: str) -> str:
    """Return a non-empty environment variable loaded from the process or ``.env``."""
    load_dotenv()
    value = os.environ.get(name, "").strip()
    if not value:
        raise ValueError(f"{name} is not set; add it to .env")
    return value


def _priced_model(model: str) -> str | None:
    """Return the ``MODEL_PRICING`` key that covers ``model``.

    An exact key wins. Otherwise the longest key that prefixes ``model``
    wins, so a dated mini snapshot is not billed as ``gpt-4o``.
    """
    if model in MODEL_PRICING:
        return model
    prefixes = [key for key in MODEL_PRICING if model.startswith(key)]
    if not prefixes:
        return None
    return max(prefixes, key=len)


def _cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    """Price one call. Models absent from ``pricing.py`` cost 0."""
    priced = _priced_model(model)
    if priced is None:
        return 0.0
    return estimate_cost_usd(priced, input_tokens, output_tokens)


def _status_code(exc: BaseException) -> int | None:
    """Read an HTTP status from an SDK error, if it carries one."""
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        return status
    response = getattr(exc, "response", None)
    code = getattr(response, "status_code", None)
    if isinstance(code, int):
        return code
    return None


def _is_retryable(exc: BaseException) -> bool:
    """Return whether the error is a timeout, a connection drop, 429, or 5xx."""
    if type(exc).__name__ in _RETRYABLE_ERROR_NAMES:
        return True
    status = _status_code(exc)
    return status in _RETRYABLE_STATUS


def _message_text(content: object) -> str:
    """Flatten a string or a list of text blocks into one string."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return str(content)
    chunks: list[str] = []
    for part in content:
        if isinstance(part, str):
            chunks.append(part)
            continue
        piece = getattr(part, "text", None)
        if piece is None and isinstance(part, dict):
            piece = part.get("text")
        if isinstance(piece, str):
            chunks.append(piece)
    return "".join(chunks)


def _token_count(usage: object, *names: str) -> int:
    """Read the first present non-negative usage field, or 0."""
    if usage is None:
        return 0
    for name in names:
        if isinstance(usage, dict):
            raw = usage.get(name)
        else:
            raw = getattr(usage, name, None)
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            continue
        count = int(raw)
        if count >= 0:
            return count
    return 0


def _chat_payload(response: object) -> CompletionPayload:
    """Read text and tokens from an OpenAI-style chat completion."""
    choices = getattr(response, "choices", None) or []
    content: object = None
    if choices:
        message = getattr(choices[0], "message", None)
        content = getattr(message, "content", None)
    input_tokens = _token_count(
        getattr(response, "usage", None),
        "prompt_tokens",
        "input_tokens",
    )
    output_tokens = _token_count(
        getattr(response, "usage", None),
        "completion_tokens",
        "output_tokens",
    )
    return CompletionPayload(_message_text(content), input_tokens, output_tokens)


def _positive(name: str, value: float) -> None:
    """Reject a non-positive timeout, backoff, or token limit."""
    if value <= 0:
        raise ValueError(f"{name} must be positive")


class BaseProvider(ABC):
    """Shared timing, pricing, and retry policy for one model id."""

    def __init__(
        self,
        model: str,
        *,
        timeout_sec: float = 60.0,
        max_retries: int = 3,
        initial_backoff_sec: float = 1.0,
        max_backoff_sec: float = 16.0,
        max_tokens: int = 1024,
        temperature: float = 0.0,
        sleeper: Callable[[float], None] | None = None,
    ) -> None:
        """Store call settings. ``sleeper`` replaces ``time.sleep`` between retries."""
        cleaned = model.strip()
        if not cleaned:
            raise ValueError("model must be a non-empty id")
        _positive("timeout_sec", timeout_sec)
        _positive("initial_backoff_sec", initial_backoff_sec)
        _positive("max_backoff_sec", max_backoff_sec)
        _positive("max_tokens", max_tokens)
        if max_retries < 0:
            raise ValueError("max_retries must be non-negative")
        self.model = cleaned
        self.timeout_sec = timeout_sec
        self.max_retries = max_retries
        self.initial_backoff_sec = initial_backoff_sec
        self.max_backoff_sec = max_backoff_sec
        self.max_tokens = max_tokens
        self.temperature = temperature
        self._sleep = sleeper or time.sleep

    @abstractmethod
    def _complete(self, prompt: str) -> CompletionPayload:
        """Send one prompt. Raise the SDK error on failure."""

    def complete(self, prompt: str) -> ProviderResult:
        """Call the model once, retrying timeouts and rate limits.

        Latency is the duration of the attempt that produced this result,
        measured with ``time.perf_counter`` and excluding backoff sleeps.
        Token counts come from the API usage object. Cost uses ``pricing.py``.
        """
        delay = self.initial_backoff_sec
        for attempt in range(self.max_retries + 1):
            started = time.perf_counter()
            try:
                payload = self._complete(prompt)
            except Exception as exc:
                latency_sec = time.perf_counter() - started
                if not _is_retryable(exc) or attempt >= self.max_retries:
                    return self._failed(latency_sec, exc)
                self._sleep(delay)
                delay = min(delay * 2, self.max_backoff_sec)
                continue
            latency_sec = time.perf_counter() - started
            return ProviderResult(
                model=self.model,
                text=payload.text,
                latency_sec=latency_sec,
                input_tokens=payload.input_tokens,
                output_tokens=payload.output_tokens,
                cost_usd=_cost_usd(
                    self.model,
                    payload.input_tokens,
                    payload.output_tokens,
                ),
                ok=True,
                error=None,
            )
        return self._failed(0.0, RuntimeError("model call produced no result"))

    def _failed(self, latency_sec: float, exc: BaseException) -> ProviderResult:
        """Build a contained failure. The caller keeps running the benchmark."""
        return ProviderResult(
            model=self.model,
            text="",
            latency_sec=latency_sec,
            input_tokens=0,
            output_tokens=0,
            cost_usd=0.0,
            ok=False,
            error=f"{type(exc).__name__}: {exc}",
        )


class OpenAIProvider(BaseProvider):
    """Chat completions on the official OpenAI API. The key comes from ``.env``."""

    def __init__(
        self,
        model: str,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout_sec: float = 60.0,
        max_retries: int = 3,
        initial_backoff_sec: float = 1.0,
        max_backoff_sec: float = 16.0,
        max_tokens: int = 1024,
        temperature: float = 0.0,
        sleeper: Callable[[float], None] | None = None,
    ) -> None:
        """Build a client with SDK retries disabled so backoff stays in one place."""
        super().__init__(
            model,
            timeout_sec=timeout_sec,
            max_retries=max_retries,
            initial_backoff_sec=initial_backoff_sec,
            max_backoff_sec=max_backoff_sec,
            max_tokens=max_tokens,
            temperature=temperature,
            sleeper=sleeper,
        )
        resolved_key = api_key.strip() if api_key else _require_env("OPENAI_API_KEY")
        if not resolved_key:
            raise ValueError("OPENAI_API_KEY is not set; add it to .env")
        self._client = openai.OpenAI(
            api_key=resolved_key,
            base_url=base_url,
            timeout=self.timeout_sec,
            max_retries=0,
        )

    def _complete(self, prompt: str) -> CompletionPayload:
        """Request one chat completion and return its text and usage."""
        response = self._client.chat.completions.create(
            model=self.model,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            messages=[{"role": "user", "content": prompt}],
        )
        return _chat_payload(response)


class AnthropicProvider(BaseProvider):
    """Messages API on Anthropic. The key comes from ``.env``."""

    def __init__(
        self,
        model: str,
        *,
        api_key: str | None = None,
        timeout_sec: float = 60.0,
        max_retries: int = 3,
        initial_backoff_sec: float = 1.0,
        max_backoff_sec: float = 16.0,
        max_tokens: int = 1024,
        temperature: float = 0.0,
        sleeper: Callable[[float], None] | None = None,
    ) -> None:
        """Build a client with SDK retries disabled so backoff stays in one place."""
        super().__init__(
            model,
            timeout_sec=timeout_sec,
            max_retries=max_retries,
            initial_backoff_sec=initial_backoff_sec,
            max_backoff_sec=max_backoff_sec,
            max_tokens=max_tokens,
            temperature=temperature,
            sleeper=sleeper,
        )
        resolved_key = api_key.strip() if api_key else _require_env("ANTHROPIC_API_KEY")
        if not resolved_key:
            raise ValueError("ANTHROPIC_API_KEY is not set; add it to .env")
        self._client = anthropic.Anthropic(
            api_key=resolved_key,
            timeout=self.timeout_sec,
            max_retries=0,
        )

    def _complete(self, prompt: str) -> CompletionPayload:
        """Request one message and return its text and usage."""
        response = self._client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            messages=[{"role": "user", "content": prompt}],
            extra_body={"temperature": self.temperature},
        )
        usage = getattr(response, "usage", None)
        return CompletionPayload(
            _message_text(getattr(response, "content", None)),
            _token_count(usage, "input_tokens"),
            _token_count(usage, "output_tokens"),
        )


class OpenAICompatibleProvider(OpenAIProvider):
    """OpenAI-compatible chat endpoint for a local Ollama or vLLM server.

    The default base URL is Ollama's. Point ``OPENAI_BASE_URL`` at
    ``http://127.0.0.1:8000/v1`` for vLLM. A dummy key is sent when the
    server does not check one. Unlisted local model ids cost 0 USD.
    """

    def __init__(
        self,
        model: str,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout_sec: float = 60.0,
        max_retries: int = 3,
        initial_backoff_sec: float = 1.0,
        max_backoff_sec: float = 16.0,
        max_tokens: int = 1024,
        temperature: float = 0.0,
        sleeper: Callable[[float], None] | None = None,
    ) -> None:
        """Resolve the local base URL and a non-secret placeholder key."""
        load_dotenv()
        resolved_url = (base_url or os.environ.get("OPENAI_BASE_URL", "")).strip()
        if not resolved_url:
            resolved_url = "http://127.0.0.1:11434/v1"
        if api_key is not None and api_key.strip():
            resolved_key = api_key.strip()
        else:
            resolved_key = os.environ.get("OPENAI_COMPATIBLE_API_KEY", "").strip()
            if not resolved_key:
                resolved_key = "ollama"
        super().__init__(
            model,
            api_key=resolved_key,
            base_url=resolved_url,
            timeout_sec=timeout_sec,
            max_retries=max_retries,
            initial_backoff_sec=initial_backoff_sec,
            max_backoff_sec=max_backoff_sec,
            max_tokens=max_tokens,
            temperature=temperature,
            sleeper=sleeper,
        )


def build_provider(model: str, *, backend: str = "auto") -> BaseProvider:
    """Construct the provider that should serve ``model``.

    ``backend`` is ``auto``, ``openai``, ``anthropic``, or
    ``openai_compatible``. ``auto`` selects Anthropic when the id starts
    with ``claude``, and OpenAI otherwise.
    """
    kind = backend.strip().lower()
    if kind == "auto":
        kind = "anthropic" if model.startswith("claude") else "openai"
    if kind == "openai":
        return OpenAIProvider(model)
    if kind == "anthropic":
        return AnthropicProvider(model)
    if kind == "openai_compatible":
        return OpenAICompatibleProvider(model)
    raise ValueError(
        "backend must be auto, openai, anthropic, or openai_compatible"
    )
