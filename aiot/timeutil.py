import time
from datetime import datetime, timezone
from typing import Optional

_WALL0, _MONO0 = time.time(), time.monotonic()


def now() -> float:
    """Epoch seconds that only move forward at the real rate, whatever happens to the wall clock.

    Frame times use it, so confirmation, dwell, cooldown, clip windows and latency all measure real elapsed time."""
    return _WALL0 + (time.monotonic() - _MONO0)


def clock_step() -> float:
    """How far the wall clock was moved since the program started (0 for normal drift below half a second)."""
    step = time.time() - now()
    return step if abs(step) >= 0.5 else 0.0


def iso(ts: float, step: Optional[float] = None) -> str:
    """Frame time -> ISO-8601 in local time with explicit UTC offset, on the wall clock as it is set now
    (``step``: an earlier ``clock_step()``, when several times must agree)."""
    step = clock_step() if step is None else step
    return datetime.fromtimestamp(ts + step, tz=timezone.utc).astimezone().isoformat(timespec="milliseconds")
