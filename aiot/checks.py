"""Checks for numbers: options from the YAML file, and values written to JSON."""
import math
from numbers import Integral, Real


def number(name: str, value, low: float = 0, whole: bool = False):
    """``value`` if it is a finite number >= ``low``, else ValueError.

    NaN must not get through: every comparison with it is False, so an alarm would silently never fire."""
    kind = Integral if whole else Real
    try:
        ok = not isinstance(value, bool) and isinstance(value, kind) and math.isfinite(value) and value >= low
    except OverflowError:         # a whole number too large for a float
        ok = False
    if not ok:
        raise ValueError(f"{name} must be a {'whole' if whole else 'finite'} number >= {low}, got {value!r}")
    return value


def finite(obj):
    """Copy of a JSON-like value with NaN and infinity replaced by None (they are not valid JSON)."""
    if isinstance(obj, dict):
        return {k: finite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [finite(v) for v in obj]
    return None if isinstance(obj, float) and not math.isfinite(obj) else obj
