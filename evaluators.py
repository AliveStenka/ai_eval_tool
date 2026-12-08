"""Score one model answer with a structural check or a cheap judge model.

``json_validator`` and ``substring_check`` return 0.0 or 1.0. ``llm_as_a_judge``
returns a score from 0.0 to 1.0. A judge API failure becomes 0.0 and does not
raise, so the benchmark run continues.
"""

from __future__ import annotations

import json
from typing import Callable

from pydantic import BaseModel, ConfigDict

from providers import BaseProvider

_EVALUATORS: dict[str, str] = {
    "json_schema": "json_validator",
    "json_validator": "json_validator",
    "exact_match": "substring_check",
    "substring_check": "substring_check",
    "llm_judge": "llm_as_a_judge",
    "llm_as_a_judge": "llm_as_a_judge",
}


class Score(BaseModel):
    """Numeric score plus a short reason and any judge-call cost."""

    model_config = ConfigDict(frozen=True)

    score: float
    detail: str
    evaluator: str
    cost_usd: float = 0.0
    latency_sec: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0


def evaluator_name(eval_type: str) -> str:
    """Map a dataset ``eval_type`` to one of the three checkers."""
    name = _EVALUATORS.get(eval_type.strip())
    if name is None:
        raise ValueError(f"unknown eval_type: {eval_type}")
    return name


def json_validator(response: str, expected_output: object) -> Score:
    """Return 1.0 when ``response`` is JSON and satisfies the schema.

    ``expected_output`` is a JSON Schema. The score is 1.0 only when the
    payload parses and every required key is present and matches the
    constraints stored on that schema (type, const, enum, bounds, array size).
    """
    try:
        payload = _parse_json(response)
    except json.JSONDecodeError as exc:
        return _binary("json_validator", 0.0, f"invalid JSON: {exc.msg}")
    if _matches_schema(payload, expected_output):
        return _binary("json_validator", 1.0, "json matches the schema")
    return _binary("json_validator", 0.0, "json is missing required keys or constraints")


def substring_check(response: str, expected_output: object) -> Score:
    """Return 1.0 when the expected bug id or fix string occurs in the answer."""
    needle = expected_output if isinstance(expected_output, str) else ""
    needle = needle.strip()
    if not needle:
        return _binary("substring_check", 0.0, "expected substring is empty")
    if needle in response:
        return _binary("substring_check", 1.0, "expected substring is present")
    return _binary("substring_check", 0.0, "expected substring is absent")


def llm_as_a_judge(
    response: str,
    expected_output: object,
    *,
    judge: BaseProvider | None,
    task_prompt: str = "",
) -> Score:
    """Ask a cheap model to score the answer from 0.0 to 1.0 against criteria.

    The judge is expected to be gpt-4o-mini or claude-3-5-haiku. A missing
    judge, an empty answer, or a judge failure scores 0.0.
    """
    criteria = _criteria(expected_output)
    if not criteria:
        return _judge_score(0.0, "criteria are missing")
    if not response.strip():
        return _judge_score(0.0, "model answer is empty")
    if judge is None:
        return _judge_score(0.0, "judge model is unavailable")
    result = judge.complete(_judge_prompt(task_prompt, response, criteria))
    if not result.ok:
        detail = result.error or "judge call failed"
        return _judge_score(0.0, detail, result.cost_usd, result.latency_sec, result.input_tokens, result.output_tokens)
    parsed = _parse_judge_score(result.text)
    if parsed is None:
        return _judge_score(
            0.0,
            "judge did not return a score",
            result.cost_usd,
            result.latency_sec,
            result.input_tokens,
            result.output_tokens,
        )
    score, reason = parsed
    return _judge_score(
        score,
        reason,
        result.cost_usd,
        result.latency_sec,
        result.input_tokens,
        result.output_tokens,
    )


def evaluate(
    eval_type: str,
    response: str,
    expected_output: object,
    *,
    judge: BaseProvider | None = None,
    task_prompt: str = "",
) -> Score:
    """Score one answer with the checker named by ``eval_type``."""
    try:
        name = evaluator_name(eval_type)
    except ValueError as exc:
        return Score(score=0.0, detail=str(exc), evaluator=eval_type)
    checkers: dict[str, Callable[..., Score]] = {
        "json_validator": lambda: json_validator(response, expected_output),
        "substring_check": lambda: substring_check(response, expected_output),
        "llm_as_a_judge": lambda: llm_as_a_judge(
            response,
            expected_output,
            judge=judge,
            task_prompt=task_prompt,
        ),
    }
    return checkers[name]()


def _binary(evaluator: str, score: float, detail: str) -> Score:
    """Build a 0/1 score that did not call another model."""
    return Score(score=score, detail=detail, evaluator=evaluator)


def _judge_score(
    score: float,
    detail: str,
    cost_usd: float = 0.0,
    latency_sec: float = 0.0,
    input_tokens: int = 0,
    output_tokens: int = 0,
) -> Score:
    """Build a judge score and keep the judge call's usage."""
    return Score(
        score=score,
        detail=detail,
        evaluator="llm_as_a_judge",
        cost_usd=cost_usd,
        latency_sec=latency_sec,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
    )


def _criteria(expected_output: object) -> list[str]:
    """Read the rubric list stored on an llm_judge task."""
    if isinstance(expected_output, dict):
        raw = expected_output.get("criteria")
        if isinstance(raw, list):
            return [str(item) for item in raw if str(item).strip()]
    if isinstance(expected_output, list):
        return [str(item) for item in expected_output if str(item).strip()]
    if isinstance(expected_output, str) and expected_output.strip():
        return [expected_output.strip()]
    return []


def _judge_prompt(task_prompt: str, response: str, criteria: list[str]) -> str:
    """Ask the judge for JSON ``{"score": number, "reason": string}``."""
    lines = "\n".join(f"- {item}" for item in criteria)
    return (
        "Оцени ответ модели строго по критериям. Верни только JSON "
        '{"score": <число от 0 до 1>, "reason": "<одна короткая фраза>"}.\n'
        "1.0 — выполнены все критерии. Снижай score пропорционально пропускам.\n\n"
        f"Задание:\n{task_prompt}\n\n"
        f"Критерии:\n{lines}\n\n"
        f"Ответ модели:\n{response}"
    )


def _parse_judge_score(text: str) -> tuple[float, str] | None:
    """Read a unit score from the judge JSON. Accept a 0–100 percent as well."""
    try:
        payload = _parse_json(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict) or "score" not in payload:
        return None
    score = _unit_score(payload.get("score"))
    if score is None:
        return None
    reason = payload.get("reason", "")
    return score, reason if isinstance(reason, str) and reason.strip() else "judge score"


def _unit_score(raw: object) -> float | None:
    """Clamp a judge score into 0.0–1.0. Values from 1 to 100 are percents."""
    if isinstance(raw, bool) or not isinstance(raw, (int, float, str)):
        return None
    try:
        value = float(raw)
    except ValueError:
        return None
    if value < 0:
        return 0.0
    if value > 1.0:
        value = value / 100.0 if value <= 100.0 else 1.0
    return value


def _parse_json(text: str) -> object:
    """Parse JSON from raw text, a markdown fence, or the first object."""
    stripped = text.strip()
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        pass
    fenced = _fenced_block(stripped)
    if fenced is not None:
        return json.loads(fenced)
    blob = _balanced_object(stripped)
    if blob is None:
        raise json.JSONDecodeError("no JSON object", stripped, 0)
    return json.loads(blob)


def _fenced_block(text: str) -> str | None:
    """Return the body of the first ```json fence, if the text has one."""
    marker = "```"
    start = text.find(marker)
    if start < 0:
        return None
    body = text[start + len(marker):]
    newline = body.find("\n")
    if newline >= 0 and body[:newline].strip().lower() in {"json", ""}:
        body = body[newline + 1:]
    end = body.find(marker)
    if end < 0:
        return None
    return body[:end].strip()


def _balanced_object(text: str) -> str | None:
    """Return the first top-level JSON object, respecting strings."""
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    in_string = False
    escape = False
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start:index + 1]
    return None


def _matches_schema(value: object, schema: object) -> bool:
    """Return whether ``value`` satisfies required keys and schema constraints."""
    if not isinstance(schema, dict):
        return False
    if "const" in schema and value != schema["const"]:
        return False
    allowed = schema.get("enum")
    if isinstance(allowed, list) and value not in allowed:
        return False
    schema_type = schema.get("type")
    if schema_type is not None and not _type_ok(value, schema_type):
        return False
    if isinstance(value, str):
        min_length = schema.get("minLength")
        if isinstance(min_length, int) and len(value) < min_length:
            return False
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if not _in_bounds(value, schema):
            return False
    if _is_object_schema(schema):
        if not isinstance(value, dict):
            return False
        return _object_matches(value, schema)
    if _is_array_schema(schema):
        if not isinstance(value, list):
            return False
        return _array_matches(value, schema)
    return True


def _is_object_schema(schema: dict[str, object]) -> bool:
    """Return whether this schema describes a JSON object."""
    return schema.get("type") == "object" or "properties" in schema or "required" in schema


def _is_array_schema(schema: dict[str, object]) -> bool:
    """Return whether this schema describes a JSON array."""
    return schema.get("type") == "array" or "items" in schema


def _in_bounds(value: float, schema: dict[str, object]) -> bool:
    """Apply numeric minimum and maximum when the schema declares them."""
    minimum = schema.get("minimum")
    maximum = schema.get("maximum")
    if isinstance(minimum, (int, float)) and value < minimum:
        return False
    if isinstance(maximum, (int, float)) and value > maximum:
        return False
    return True


def _object_matches(value: dict[str, object], schema: dict[str, object]) -> bool:
    """Check required keys, extra keys, and nested property schemas."""
    required = schema.get("required", [])
    if isinstance(required, list):
        for key in required:
            if not isinstance(key, str) or key not in value:
                return False
    properties = schema.get("properties", {})
    if not isinstance(properties, dict):
        properties = {}
    if schema.get("additionalProperties") is False:
        if any(key not in properties for key in value):
            return False
    for key, subschema in properties.items():
        if key in value and not _matches_schema(value[key], subschema):
            return False
    return True


def _array_matches(value: list[object], schema: dict[str, object]) -> bool:
    """Check array length and each item against the item schema."""
    minimum_items = schema.get("minItems")
    maximum_items = schema.get("maxItems")
    if isinstance(minimum_items, int) and len(value) < minimum_items:
        return False
    if isinstance(maximum_items, int) and len(value) > maximum_items:
        return False
    item_schema = schema.get("items")
    if item_schema is None:
        return True
    return all(_matches_schema(item, item_schema) for item in value)


def _type_ok(value: object, schema_type: object) -> bool:
    """Return whether ``value`` matches a JSON Schema type or union of types."""
    if isinstance(schema_type, list):
        return any(_type_ok(value, item) for item in schema_type)
    if schema_type == "object":
        return isinstance(value, dict)
    if schema_type == "array":
        return isinstance(value, list)
    if schema_type == "string":
        return isinstance(value, str)
    if schema_type == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if schema_type == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if schema_type == "boolean":
        return isinstance(value, bool)
    if schema_type == "null":
        return value is None
    return True
