"""Append-only JSONL events with paged history and durable evidence lifecycle metadata."""
from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
import time
import uuid
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from .checks import finite, number
from .timeutil import clock_step, iso
from .timeutil import now as steady_now

log = logging.getLogger(__name__)


def timestamp(value: str) -> float:
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        raise ValueError("timestamps must include a timezone")
    return dt.timestamp()


def _write_jpeg(path: Path, frame: np.ndarray) -> bool:
    """cv2.imwrite cannot write to a path with Vietnamese letters on Windows."""
    ok, buf = cv2.imencode(".jpg", frame)
    if ok:
        path.write_bytes(buf.tobytes())
    return ok


def _not_json(token: str):
    raise ValueError(f"{token} is not valid JSON")


class EventStore:
    RETRY_S = 5.0          # wait between attempts to write events the disk refused
    MAX_UNSAVED = 1000

    def __init__(self, out_dir: str, keep: int = 500, retention_days: Optional[float] = None,
                 max_evidence_mb: Optional[float] = None):
        self.dir = Path(out_dir)
        (self.dir / "evidence").mkdir(parents=True, exist_ok=True)
        self._metadata = self.dir / "evidence-metadata"
        self._metadata.mkdir(exist_ok=True)
        self.path = self.dir / "events.jsonl"
        self._lock = threading.RLock()
        self._active_clips: set[str] = set()
        self._unsaved: deque[dict] = deque(maxlen=self.MAX_UNSAVED)   # events the log file refused, oldest first
        self._unsaved_meta: dict[str, dict] = {}       # evidence states the disk refused
        # files written by this process -> steady time: their real age, also when the wall clock is corrected later
        self._written: dict[str, float] = {}
        self._retry_at = 0.0
        self.lost = 0          # events dropped because MAX_UNSAVED were already waiting
        for value in (retention_days, max_evidence_mb):
            if value is not None and not number("evidence retention limits", value) > 0:
                raise ValueError("evidence retention limits must be positive or null")
        self.retention_days = retention_days
        self.max_evidence_bytes = None if max_evidence_mb is None else int(max_evidence_mb * 1024 * 1024)
        self._recent: deque[dict] = deque(self._records(), maxlen=keep)

    @staticmethod
    def new_id(source_id: str, occurred_at: float, step: Optional[float] = None) -> str:
        safe_source = re.sub(r"[^\w.-]", "_", source_id)[:60]       # the id is also a file name
        step = clock_step() if step is None else step
        stamp = time.strftime("%Y%m%dT%H%M%S", time.localtime(occurred_at + step))
        return f"{safe_source}-{stamp}-{uuid.uuid4().hex[:6]}"

    def _records(self) -> list[dict]:
        records, seen = [], set()
        if not self.path.exists():
            return list(self._unsaved)
        with self.path.open(encoding="utf-8", errors="replace") as stream:
            for number, line in enumerate(stream, 1):
                try:
                    event = json.loads(line, parse_constant=_not_json)
                    if not isinstance(event, dict) or not isinstance(event.get("result"), dict):
                        raise ValueError("invalid event object")
                    for key in ("event_id", "source_id", "event_type", "occurred_at", "created_at"):
                        if not isinstance(event.get(key), str):
                            raise ValueError(f"invalid {key}")
                    timestamp(event["occurred_at"])
                    timestamp(event["created_at"])
                    event.setdefault("evidence_path", None)
                    event.setdefault("evidence_clip", None)
                    if event["event_id"] not in seen:     # one event, one record
                        seen.add(event["event_id"])
                        records.append(event)
                except (ValueError, TypeError, OverflowError):
                    log.warning("skipping invalid event log line %s", number)
        return records + [ev for ev in self._unsaved if ev["event_id"] not in seen]

    _now = staticmethod(time.monotonic)

    @property
    def unsaved(self) -> int:
        """Events held in memory only, because the log file could not be written."""
        return len(self._unsaved)

    def _append(self, ev: dict) -> None:
        # Separate a crash-truncated last line from the next valid event.
        with self.path.open("a+b") as stream:
            size = stream.tell()
            if size:
                stream.seek(max(0, size - 65536))
                tail = stream.read()
                if not tail.endswith(b"\n"):
                    stream.write(b"\n")
                try:      # an earlier attempt may have failed after the record itself was written
                    if json.loads(tail.rstrip(b"\n").rsplit(b"\n", 1)[-1])["event_id"] == ev["event_id"]:
                        return
                except (ValueError, TypeError, KeyError):
                    pass
            stream.write((json.dumps(ev, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8"))

    def retry_unsaved(self, force: bool = False) -> None:
        """Write events that failed earlier, in order; at most one attempt every RETRY_S. Never raises OSError."""
        if not self._unsaved and not self._unsaved_meta:
            return
        with self._lock:
            if not force and self._now() < self._retry_at:
                return
            try:
                while self._unsaved:
                    self._append(self._unsaved[0])
                    self._unsaved.popleft()
                for event_id in list(self._unsaved_meta):
                    self._write_meta(event_id, self._unsaved_meta[event_id])
                    del self._unsaved_meta[event_id]
                log.info("event log writable again, all events saved")
            except OSError:
                self._retry_at = self._now() + self.RETRY_S

    def _meta_path(self, event_id: str) -> Path:
        return self._metadata / f"{hashlib.sha256(event_id.encode()).hexdigest()}.json"

    def _meta(self, event_id: str) -> dict:
        if event_id in self._unsaved_meta:
            return self._unsaved_meta[event_id]
        try:
            value = json.loads(self._meta_path(event_id).read_text(encoding="utf-8"))
            return value if isinstance(value, dict) else {}
        except (OSError, ValueError):
            return {}

    def _save_meta(self, event_id: str, changes: dict) -> None:
        data = {**self._meta(event_id), **changes}
        try:
            self._write_meta(event_id, data)
            self._unsaved_meta.pop(event_id, None)
        except OSError:                          # keep the state in memory, retry_unsaved() writes it later
            log.exception("evidence state of %s kept in memory", event_id)
            if not self._unsaved_meta and not self._unsaved:
                self._retry_at = self._now() + self.RETRY_S
            self._unsaved_meta[event_id] = data
            if len(self._unsaved_meta) > self.MAX_UNSAVED:
                # "failed" and "expired" cannot be told from the files later: give up another state first
                told = ("failed", "expired")
                drop = next((key for key, m in self._unsaved_meta.items()
                             if m.get("image_status") not in told and m.get("clip_status") not in told),
                            next(iter(self._unsaved_meta)))
                del self._unsaved_meta[drop]
                log.error("too many evidence states waiting for the disk: the state of %s is lost", drop)

    def _write_meta(self, event_id: str, data: dict) -> None:
        path = self._meta_path(event_id)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)

    def evidence_file(self, relative: Optional[str]) -> Optional[Path]:
        if not isinstance(relative, str) or not relative:
            return None
        root = (self.dir / "evidence").resolve()
        try:
            candidate = (self.dir / relative).resolve()
        except (ValueError, OSError):      # e.g. a null byte in the name
            return None
        return candidate if candidate.parent == root else None

    def _decorate(self, event: dict) -> dict:
        meta = self._meta(event["event_id"])
        result = {**event, "clip_error": meta.get("clip_error"), "clip_playable": meta.get("clip_playable")}
        for kind, field in (("image", "evidence_path"), ("clip", "evidence_clip")):
            path = self.evidence_file(event.get(field))
            state = meta.get(f"{kind}_status")
            if state in ("expired", "failed"):
                status = state
            elif kind == "clip" and event["event_id"] in self._active_clips:
                status = "pending"
            elif path is not None and path.is_file():
                status = "ready"
            elif state == "pending":
                status = "interrupted"
            elif path is not None:
                status = "missing"
            else:
                status = "none"
            result[f"{kind}_status"] = status
        return result

    def emit(self, source_id: str, event_type: str, occurred_at: float, result: dict,
             frame: Optional[np.ndarray] = None, event_id: Optional[str] = None,
             clip_name: Optional[str] = None, step: Optional[float] = None) -> dict:
        """``step``: the ``clock_step()`` used for ``event_id``, when the caller made the id."""
        step = clock_step() if step is None else step
        event_id = event_id or self.new_id(source_id, occurred_at, step)
        evidence = None
        if frame is not None:
            rel = f"evidence/{event_id}.jpg"
            path = self.evidence_file(rel)
            try:
                if path is not None and _write_jpeg(path, frame):
                    evidence = rel
                    self._written[path.name] = steady_now()
                else:
                    log.error("failed to write evidence %s", rel)
            except (cv2.error, OSError):
                log.exception("failed to write evidence %s", rel)
        ev = {
            "event_id": event_id, "source_id": source_id, "event_type": event_type,
            "occurred_at": iso(occurred_at, step), "created_at": iso(steady_now(), step), "result": finite(result),
            "evidence_path": evidence, "evidence_clip": f"evidence/{clip_name}" if clip_name else None,
        }
        with self._lock:
            try:
                self._save_meta(event_id, {
                    "image_status": "ready" if evidence else "failed" if frame is not None else "none",
                    "clip_status": "pending" if clip_name else "none",
                })
            except OSError:   # only the evidence status is lost; the event itself is still logged below
                log.exception("failed to write evidence metadata of %s", event_id)
            if clip_name:
                self._active_clips.add(event_id)
            self.retry_unsaved()
            try:
                if self._unsaved:
                    raise OSError("earlier events are still waiting for the disk")   # keep the file in order
                self._append(ev)
            except OSError:
                log.exception("event log not writable, %s kept in memory", event_id)
                if not self._unsaved:
                    self._retry_at = self._now() + self.RETRY_S
                if len(self._unsaved) == self.MAX_UNSAVED:
                    self.lost += 1
                    log.error("too many events waiting for the disk: %s is lost (%d lost so far)",
                              self._unsaved[0]["event_id"], self.lost)
                self._unsaved.append(ev)
            self._recent.append(ev)
        log.info("EVENT %s %s %s", event_type, source_id, result)
        return ev

    def update_clip(self, name: str, status: str, error: Optional[str] = None, playable: bool = False) -> None:
        with self._lock:
            event_id = Path(name).stem
            self._written[name] = steady_now()
            try:
                self._save_meta(event_id, {"clip_status": status, "clip_error": error, "clip_playable": playable})
            finally:
                self._active_clips.discard(event_id)

    def recent(self, limit: int = 50) -> list[dict]:
        with self._lock:
            return [self._decorate(ev) for ev in list(self._recent)[-limit:][::-1]] if limit > 0 else []

    def get(self, event_id: str) -> Optional[dict]:
        with self._lock:
            event = next((event for event in self._records() if event["event_id"] == event_id), None)
            return self._decorate(event) if event else None

    def history(self, limit: Optional[int] = 20, offset: int = 0, source_id: Optional[str] = None,
                event_type: Optional[str] = None, start: Optional[float] = None, end: Optional[float] = None,
                snapshot: Optional[int] = None) -> dict:
        with self._lock:
            records = self._records()
            snapshot = len(records) if snapshot is None else min(snapshot, len(records))
            records = records[:snapshot]
            sources = sorted({ev["source_id"] for ev in records})
            types = sorted({ev["event_type"] for ev in records})
            filtered = [ev for ev in records
                        if (not source_id or ev["source_id"] == source_id)
                        and (not event_type or ev["event_type"] == event_type)
                        and (start is None or timestamp(ev["occurred_at"]) >= start)
                        and (end is None or timestamp(ev["occurred_at"]) <= end)]
            filtered.sort(key=lambda ev: (timestamp(ev["occurred_at"]), timestamp(ev["created_at"]), ev["event_id"]),
                          reverse=True)
            page = filtered[offset:] if limit is None else filtered[offset:offset + limit]
            return {"items": [self._decorate(ev) for ev in page], "total": len(filtered), "limit": limit,
                    "offset": offset, "snapshot": snapshot, "source_ids": sources, "event_types": types}

    def cleanup(self, now: Optional[float] = None) -> int:
        """Opt-in age/size retention of referenced evidence; JSONL history is never deleted."""
        if self.retention_days is None and self.max_evidence_bytes is None:
            return 0
        max_age = None if self.retention_days is None else self.retention_days * 86400
        measured = now is None
        if now is None:
            now = time.time()
            if max_age is not None and abs(now - steady_now()) > 3600:
                log.warning("wall clock moved by over an hour: no evidence is expired by age until a restart")
                max_age = None
        with self._lock:
            files = {}
            for ev in self._records():
                for kind, field in (("image", "evidence_path"), ("clip", "evidence_clip")):
                    path = self.evidence_file(ev.get(field))
                    if path is not None and path.is_file():
                        files.setdefault(path, []).append((ev["event_id"], kind))
            candidates = []
            total = 0
            for path, owners in files.items():
                try:
                    stat = path.stat()
                except OSError:
                    continue
                total += stat.st_size
                if not any(event_id in self._active_clips for event_id, _ in owners):
                    ours = path.name in self._written
                    age = steady_now() - self._written[path.name] if ours and measured else now - stat.st_mtime
                    candidates.append((not ours, age, path, stat.st_size, owners))
            removed = 0
            # oldest first; files of an earlier run come before those of this one, whatever the clock said then
            for _, age, path, size, owners in sorted(candidates, key=lambda c: c[:2], reverse=True):
                too_old = max_age is not None and age > max_age
                too_large = self.max_evidence_bytes is not None and total > self.max_evidence_bytes
                if not too_old and not too_large:
                    continue
                try:
                    path.unlink()
                except OSError:
                    log.exception("could not expire evidence %s", path.name)
                    continue
                total -= size
                removed += 1
                self._written.pop(path.name, None)
                for event_id, kind in owners:
                    self._save_meta(event_id, {f"{kind}_status": "expired"})
            if self.max_evidence_bytes is not None and total > self.max_evidence_bytes:
                log.warning("evidence exceeds size limit; active clips are protected from cleanup")
            return removed
