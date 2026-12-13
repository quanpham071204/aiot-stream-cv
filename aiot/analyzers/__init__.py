"""Pluggable frame analyzers (foam coverage, overflow, room for later features).

Each analyzer sees every processed frame and returns an ``AnalyzerResult``:
- ``measurement``: a continuous value shown on the dashboard (e.g. foam %), or None;
- ``events``: alert payloads stored as events (e.g. one ``overflow`` per spill).

Analyzers are switched on/off per source in config::

    analyzers:
      foam_coverage: {enabled: true, roi: [[x, y], [x, y], [x, y], [x, y]]}
      overflow:      {enabled: true, roi: [[x, y], ...], cooldown_s: 30}

One camera watching several tanks lists them under ``tanks`` (next to or instead of ``analyzers``);
each tank has its own analyzers, and its measurements and events carry its ``tank_id``::

    tanks:
      - id: tank_a
        name: Aeration tank A        # optional, for the dashboard
        analyzers:
          foam_coverage: {roi: [...]}
          overflow:      {roi: [...]}
      - id: tank_b
        analyzers: {...}

``overflow`` may also be a list of check zones (a tank that can spill at several places); each needs its
own ``zone_id``, and the measurement is then a list with one entry per zone::

    overflow:
      - {zone_id: north_wall, roi: [...]}
      - {zone_id: drain,      roi: [...]}

Adding a feature = subclass ``Analyzer`` and add it to ``registry()``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class AnalyzerResult:
    measurement: Optional[dict] = None
    events: list[dict] = field(default_factory=list)


class Analyzer:
    """Base class. Subclasses set ``name`` (and ``event_type`` if they raise alerts)."""

    name = "analyzer"
    event_type: Optional[str] = None
    tank_id: Optional[str] = None      # set by build_analyzers for analyzers listed under ``tanks``
    tank_name: Optional[str] = None
    zone_key: Optional[str] = None     # set when the analyzer was configured as a list (several overflow zones)

    @property
    def key(self) -> str:
        """Unique per source: the analyzer name, prefixed with the tank id and suffixed with the zone id."""
        k = self.name if self.tank_id is None else f"{self.tank_id}.{self.name}"
        return k if self.zone_key is None else f"{k}.{self.zone_key}"

    def process(self, frame: np.ndarray, t: float) -> AnalyzerResult:  # pragma: no cover - interface
        raise NotImplementedError

    def draw(self, frame: np.ndarray) -> None:
        """Draw ROI / state onto the annotated frame in place (optional)."""


def registry() -> dict[str, type[Analyzer]]:
    from .foam import FoamCoverage
    from .overflow import Overflow
    from .water_colour import WaterColour

    return {cls.name: cls for cls in (FoamCoverage, Overflow, WaterColour)}


def _enabled(opts: dict, where: str, name: str) -> bool:
    on = opts.pop("enabled", True)
    if not isinstance(on, bool):       # the text "false" would count as true
        raise ValueError(f"{where}: {name}.enabled must be true or false, got {on!r}")
    return on


LIST_ANALYZERS = {"overflow"}   # analyzers that may be configured as a list of zones


def build_analyzers(cfg: Optional[dict], tanks: Optional[list] = None) -> list[Analyzer]:
    """Create the analyzers enabled in a source's ``analyzers`` block and in each entry of ``tanks``."""
    known = registry()

    def build(block: Optional[dict], where: str) -> list[Analyzer]:
        if block is not None and not isinstance(block, dict):
            raise ValueError(f"{where}: analyzers must be a mapping of analyzer name to options")
        out: list[Analyzer] = []
        for name, opts in (block or {}).items():
            if name not in known:
                raise ValueError(f"{where}: unknown analyzer {name!r}; known: {sorted(known)}")
            if isinstance(opts, list):
                if name not in LIST_ANALYZERS:
                    raise ValueError(f"{where}: only {sorted(LIST_ANALYZERS)} may be a list, not {name!r}")
                zones = [dict(o or {}) for o in opts]
                ids = [z.get("zone_id") for z in zones]
                if any(not isinstance(z, str) or not z.strip() for z in ids):
                    raise ValueError(f"{where}: every {name} zone in a list needs a zone_id")
                if len(set(ids)) != len(ids):
                    raise ValueError(f"{where}: duplicate {name} zone_id in {ids}")
                for z in zones:
                    if _enabled(z, where, name):
                        a = known[name](**z)
                        a.zone_key = z["zone_id"]
                        out.append(a)
                continue
            opts = dict(opts or {})
            if not _enabled(opts, where, name):
                continue
            out.append(known[name](**opts))
        # Resolve the mask dependency within each tank, regardless of YAML key order.
        if any(a.name == "foam_coverage" for a in out):
            out.sort(key=lambda a: a.name == "water_colour")
        return out

    out = build(cfg, "analyzers")
    if tanks is not None and not isinstance(tanks, list):
        raise ValueError("tanks must be a list of {id, analyzers}")
    seen: set[str] = set()
    for i, tank in enumerate(tanks or []):
        tid = tank.get("id") if isinstance(tank, dict) else None
        if not isinstance(tid, str) or not tid.strip():
            raise ValueError(f"tanks[{i}]: needs a non-empty string id")
        if tid in seen:
            raise ValueError(f"tanks: duplicate id {tid!r}")
        seen.add(tid)
        for a in build(tank.get("analyzers"), f"tank {tid!r}"):
            a.tank_id, a.tank_name = tid, tank.get("name")
            out.append(a)
    return out
