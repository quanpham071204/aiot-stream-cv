"""Turn tracks into application observations/events. Pure Python, no model needed."""
from __future__ import annotations

from typing import Iterable, Optional

import numpy as np

from .checks import number
from .vision import Track


def point_in_polygon(pt: tuple[float, float], poly: list) -> bool:
    x, y = pt
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            inside = not inside
    return inside


EVENT_TYPES = ("zone_intrusion", "foreign_object")


class ZoneIntrusionRule:
    """Fire once when a tracked object stays inside a zone for min_dwell_s.

    A track counts as having left only after it has been outside (or unseen)
    for lost_timeout_s, so detector jitter at the border does not re-fire.

    ``event_type`` names what the zone means: ``zone_intrusion`` (a person in a restricted area,
    the default) or ``foreign_object`` (an object detected on the tank surface; the zone is the tank
    and ``classes`` are the foreign-object classes of the model). The logic and payload are the same.

    ``foam_max`` (optional, foreign-object zones): a detection whose inner box (the middle half in
    each direction) is at least this fraction foam is dropped, but only when its confidence is
    below ``foam_below_conf``. The floating-waste model was trained on rivers and calls aeration
    bursts and foam clumps ``floating_waste``; a real object sitting in foam is usually detected
    with higher confidence, so confident boxes are kept. The foam mask comes from the
    ``foam_coverage`` analyzer of the same source (``update(..., foam_mask=...)``).
    """

    def __init__(self, zone_id: str, polygon: list, min_dwell_s: float = 1.0,
                 lost_timeout_s: float = 2.0, classes: Optional[Iterable[str]] = None,
                 event_type: str = "zone_intrusion", foam_max: Optional[float] = None,
                 foam_below_conf: float = 0.5, tank_id: Optional[str] = None):
        if foam_max is not None and not 0 < foam_max <= 1:
            raise ValueError(f"zone {zone_id!r}: foam_max must be in (0, 1] (or omitted to turn it off)")
        if not 0 <= foam_below_conf <= 1:
            raise ValueError(f"zone {zone_id!r}: foam_below_conf must be in [0, 1]")
        self.foam_max = foam_max
        self.foam_below_conf = float(foam_below_conf)
        self.foam_rejected_ids: set[int] = set()
        if event_type not in EVENT_TYPES:
            raise ValueError(f"zone {zone_id!r}: event_type must be one of {list(EVENT_TYPES)}, got {event_type!r}")
        if polygon is None or len(polygon) < 3:
            raise ValueError(f"zone {zone_id!r}: polygon needs at least 3 points")
        number(f"zone {zone_id!r}: min_dwell_s", min_dwell_s)
        number(f"zone {zone_id!r}: lost_timeout_s", lost_timeout_s)
        if isinstance(classes, str):
            raise ValueError(f"zone {zone_id!r}: classes must be a list, got {classes!r}")
        self.event_type = event_type
        self.tank_id = tank_id
        self.zone_id = zone_id
        self.polygon = polygon
        self.min_dwell_s = min_dwell_s
        self.lost_timeout_s = lost_timeout_s
        self.classes = set(classes) if classes else None
        self._state: dict[int, dict] = {}
        self._last_t: Optional[float] = None
        self.inside_ids: set[int] = set()

    def _on_foam(self, tr: Track, foam_mask: np.ndarray) -> bool:
        x0, y0, x1, y1 = tr.bbox
        dx, dy = (x1 - x0) / 4, (y1 - y0) / 4
        h, w = foam_mask.shape[:2]
        xa, xb = int(max(0, x0 + dx)), int(min(w, x1 - dx))
        ya, yb = int(max(0, y0 + dy)), int(min(h, y1 - dy))
        if xb <= xa or yb <= ya:
            return False
        return float(foam_mask[ya:yb, xa:xb].mean()) >= self.foam_max

    def update(self, tracks: Iterable[Track], t: float, foam_mask: Optional[np.ndarray] = None) -> list[dict]:
        """``foam_mask``: boolean foam mask in frame pixels (``FoamCoverage.frame_mask``), used by ``foam_max``."""
        events = []
        self.inside_ids = set()
        self.foam_rejected_ids = set()
        # Clock set back: move the stored times with it, or the dwell time turns negative and nothing fires.
        # Small steps back are normal: an async detection carries the time of its own, older frame.
        if self._last_t is not None and t < self._last_t - max(1.0, self.lost_timeout_s):
            for s in self._state.values():
                s["entered_at"] += t - self._last_t
                s["last_seen"] += t - self._last_t
            self._last_t = t
        self._last_t = t if self._last_t is None else max(t, self._last_t)
        # Expire before observing returning tracks, including gaps with no rule updates.
        for tid in [k for k, s in self._state.items() if t - s["last_seen"] > self.lost_timeout_s]:
            del self._state[tid]
        for tr in tracks:
            if self.classes and tr.cls_name not in self.classes:
                continue
            if not point_in_polygon(tr.anchor, self.polygon):
                continue
            if (self.foam_max is not None and foam_mask is not None and tr.conf < self.foam_below_conf
                    and self._on_foam(tr, foam_mask)):
                self.foam_rejected_ids.add(tr.track_id)
                continue
            self.inside_ids.add(tr.track_id)
            st = self._state.setdefault(tr.track_id, {"entered_at": t, "fired": False})
            st["last_seen"] = t
            dwell = t - st["entered_at"]
            if not st["fired"] and dwell >= self.min_dwell_s:
                st["fired"] = True
                events.append({
                    "zone_id": self.zone_id,
                    "track_id": tr.track_id,
                    "class": tr.cls_name,
                    "confidence": round(tr.conf, 3),
                    "dwell_s": round(dwell, 2),
                    "bbox": [round(v, 1) for v in tr.bbox],
                    **({"tank_id": self.tank_id} if self.tank_id is not None else {}),
                })
        return events
