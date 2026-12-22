"""Async rate limiting for the concurrent runner."""

from __future__ import annotations

import asyncio
import math
import time
from collections.abc import Awaitable, Callable


class RateLimiter:
    """Spaces call starts at least ``1 / requests_per_second`` apart.

    Each :meth:`acquire` reserves the next free slot synchronously (no ``await`` between
    reading and updating the slot), so concurrent waiters are served in FIFO order without a
    lock and without bursts. ``None`` disables limiting. The clock and sleep function are
    injectable so tests need no real waiting.
    """

    def __init__(
        self,
        requests_per_second: float | None,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        if requests_per_second is not None and not (
            math.isfinite(requests_per_second) and requests_per_second > 0
        ):
            raise ValueError("requests_per_second must be a positive, finite number")
        self.interval = 0.0 if requests_per_second is None else 1.0 / requests_per_second
        self._clock = clock
        self._sleep = sleep
        self._next_slot: float | None = None

    async def acquire(self) -> None:
        if self.interval == 0.0:
            return
        now = self._clock()
        slot = now if self._next_slot is None else max(now, self._next_slot)
        self._next_slot = slot + self.interval
        if slot > now:
            await self._sleep(slot - now)
