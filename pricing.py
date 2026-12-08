"""USD list prices per 1,000,000 tokens for benchmark cost estimates.

Rates are standard (non-batch) API prices for the short context window.
Checked on 2026-12-08:

* OpenAI: https://developers.openai.com/api/docs/pricing
  gpt-4o is $2.50 input / $10.00 output; gpt-4o-mini is $0.15 / $0.60.
* Anthropic list prices effective 2026-05-27, context at most 200K:
  claude-3-5-sonnet is $3.00 / $15.00; claude-3-5-haiku is $0.80 / $4.00.
  Those Claude 3.5 ids are retired on the first-party API; the figures are
  the last published standard rates for the ids used here.
"""

from __future__ import annotations

from typing import TypedDict


class ModelRates(TypedDict):
    """USD charged for one million input tokens and one million output tokens."""

    input_per_1m: float
    output_per_1m: float


MODEL_PRICING: dict[str, ModelRates] = {
    "gpt-4o": {"input_per_1m": 2.50, "output_per_1m": 10.00},
    "gpt-4o-mini": {"input_per_1m": 0.15, "output_per_1m": 0.60},
    "claude-3-5-sonnet": {"input_per_1m": 3.00, "output_per_1m": 15.00},
    "claude-3-5-haiku": {"input_per_1m": 0.80, "output_per_1m": 4.00},
}


def estimate_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    """Return the USD cost of one call from token counts and ``MODEL_PRICING``.

    Args:
        model: Key of ``MODEL_PRICING``.
        input_tokens: Prompt tokens billed at the input rate.
        output_tokens: Completion tokens billed at the output rate.

    Raises:
        KeyError: ``model`` is not present in ``MODEL_PRICING``.
        ValueError: A token count is negative.
    """
    if input_tokens < 0 or output_tokens < 0:
        raise ValueError("token counts must be non-negative")
    rates = MODEL_PRICING[model]
    input_cost = input_tokens * rates["input_per_1m"]
    output_cost = output_tokens * rates["output_per_1m"]
    return (input_cost + output_cost) / 1_000_000
