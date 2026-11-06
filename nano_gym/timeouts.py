"""Optional cooperative call deadlines; no retry or side-effect rollback."""
import asyncio
import math
from typing import Awaitable, Callable, TypeVar

T = TypeVar("T")


class CallTimeoutError(TimeoutError):
    def __init__(self, stage: str, seconds: float):
        self.stage = stage
        super().__init__(f"{stage} call exceeded its {seconds:g}s deadline")


def validate_timeout(value: float | None) -> float | None:
    if value is None:
        return None
    if type(value) not in (int, float):
        raise ValueError("call timeouts must be finite positive seconds or None")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError("call timeout is too large") from exc
    if not math.isfinite(result) or result <= 0:
        raise ValueError("call timeouts must be finite positive seconds or None")
    return result


async def await_call(factory: Callable[[], Awaitable[T]], seconds: float | None, stage: str) -> T:
    if seconds is None:
        return await factory()
    deadline = asyncio.timeout(seconds)
    try:
        async with deadline:
            result = await factory()
    except TimeoutError as exc:
        if deadline.expired():
            raise CallTimeoutError(stage, seconds) from exc
        raise  # The callee raised its own TimeoutError before our deadline.
    if deadline.expired():
        # A callee swallowed cancellation and returned. The deadline still
        # expired; returning does not retroactively make that call on time.
        raise CallTimeoutError(stage, seconds)
    return result
