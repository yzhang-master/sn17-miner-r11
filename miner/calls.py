from __future__ import annotations

import asyncio
import json
from typing import Any, cast

from openai import APIConnectionError, APIError, APITimeoutError
from openai.types.responses import Response, ResponseInputParam
from witness_client import WitnessError

from .budget import Budget, worst_case
from .views import shrink_part

CONNECTION_WAITS = (15, 45, 90, 150)
TRANSIENT_WAITS = (20, 60, 120, 240)
TRANSIENT_STATUS = frozenset({401, 403, 408, 409, 429})
BODY_LIMIT = 8 * 1024 * 1024 - 16 * 1024
SHRINK_SIDES = (768, 640, 512, 384)


class OutOfBudget(Exception):
    pass


def _chars(instructions: str, content: list[dict[str, Any]]) -> int:
    return len(instructions) + sum(len(c.get("text", "")) for c in content)


def _images(content: list[dict[str, Any]]) -> int:
    return sum(1 for c in content if c.get("type") == "input_image")


def estimate(model: str, instructions: str, content: list[dict[str, Any]], max_output_tokens: int) -> float:
    return worst_case(model, _chars(instructions, content), _images(content), max_output_tokens)


def body_size(params: dict[str, Any]) -> int:
    body = {"tools": [], "service_tier": "default", **{k: v for k, v in params.items() if k != "request_id"},
            "stream": True}
    return len(json.dumps(body, separators=(",", ":"), ensure_ascii=False).encode())


def fit_body(params: dict[str, Any], content: list[dict[str, Any]]) -> None:
    for side in SHRINK_SIDES:
        if body_size(params) <= BODY_LIMIT:
            return
        smaller = [shrink_part(part, side) if part.get("type") == "input_image" else part for part in content]
        params["input"] = cast(ResponseInputParam, [{"role": "user", "content": smaller}])


def transient(error: BaseException) -> bool:
    status = getattr(error, "status_code", None)
    return isinstance(status, int) and (status in TRANSIENT_STATUS or status >= 500)


async def ask(
    witness: Any,
    budget: Budget,
    *,
    request_id: int,
    model: str,
    effort: str,
    instructions: str,
    content: list[dict[str, Any]],
    max_output_tokens: int,
    text: dict[str, Any] | None = None,
) -> Response | None:
    cost = estimate(model, instructions, content, max_output_tokens)
    if not budget.reserve(cost):
        raise OutOfBudget(f"request {request_id} needs up to {cost:.0f} credits")
    params: dict[str, Any] = {
        "request_id": request_id, "model": model, "store": False, "service_tier": "default",
        "reasoning": {"effort": effort}, "max_output_tokens": max_output_tokens, "instructions": instructions,
        "input": cast(ResponseInputParam, [{"role": "user", "content": content}]),
    }
    if text is not None:
        params["text"] = text
    fit_body(params, content)
    connection_waits, transient_waits = list(CONNECTION_WAITS), list(TRANSIENT_WAITS)
    try:
        while True:
            try:
                result = await witness.responses.create(**params)
            except (APIConnectionError, APITimeoutError):
                if not connection_waits:
                    raise
                await asyncio.sleep(connection_waits.pop(0))
                continue
            except (WitnessError, APIError) as error:
                if isinstance(error, WitnessError) and error.source != "provider":
                    raise
                if transient(error):
                    if not transient_waits:
                        raise
                    await asyncio.sleep(transient_waits.pop(0))
                    continue
                return None
            budget.charge(cost, model, getattr(result, "usage", None), request_id)
            cost = 0.0
            return result if result.status == "completed" else None
    finally:
        if cost:
            budget.release(cost)
