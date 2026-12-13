"""Run the stream + CV pipeline from a YAML config.

    python run.py                       # config.yaml, API on :8080
    python run.py --show                # also open a preview window
    python run.py --duration 60         # stop after 60 s
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import time

import cv2
import yaml

from aiot.analyzers import build_analyzers
from aiot.api import make_server, serve_in_background
from aiot.async_tracker import AsyncTracker, NullTracker
from aiot.events import EventStore
from aiot.evidence import ClipRecorder
from aiot.pipeline import SourcePipeline
from aiot.rules import ZoneIntrusionRule
from aiot.stabilize import build_stabilizer
from aiot.stream import StreamSource
from aiot.vision import Tracker

KNOWN = {
    "stream": {"buffer_size", "reconnect_initial_s", "reconnect_max_s", "stale_after_s", "offline_grace_s",
               "analyze_fps", "detect_fps", "analyze_warmup_frames"},
    "model": {"enabled", "weights", "classes", "conf", "imgsz", "device", "async"},
    "events": {"dir", "clip", "clip_pre_s", "clip_post_s", "retention_days", "max_evidence_mb", "cleanup_interval_s"},
    "api": {"host", "port"},
}
KNOWN_SOURCE = {"id", "uri", "name", "loop", "realtime", "zones", "analyzers", "tanks", "stabilize", "analyze_fps",
                "detect_fps", "analyze_warmup_frames"}
KNOWN_TANK = {"id", "name", "analyzers"}
KNOWN_ZONE = {"id", "name", "polygon", "min_dwell_s", "lost_timeout_s", "classes", "event_type", "foam_max",
              "foam_below_conf", "tank_id"}


def _warn_unknown(cfg: dict) -> None:
    """A misspelt key ("analysers") would silently switch monitoring off or fall back to a default."""
    def check(where, block, known):
        for key in sorted(map(str, set(block or {}) - known)):
            logging.getLogger("run").warning("config: unknown key %s.%s is ignored", where, key)
    check("config", cfg, {*KNOWN, "sources"})
    for name, known in KNOWN.items():
        check(name, cfg.get(name), known)
    for s in cfg["sources"]:
        check(f"source {s.get('id')}", s, KNOWN_SOURCE)
        for z in s.get("zones", []):
            check(f"zone {z.get('id')}", z, KNOWN_ZONE)
        for i, tank in enumerate(s.get("tanks") or []):
            if isinstance(tank, dict):        # anything else is refused by build_analyzers
                check(f"source {s.get('id')} tank {tank.get('id', i)}", tank, KNOWN_TANK)


def build(cfg: dict) -> tuple[dict[str, SourcePipeline], EventStore]:
    st, m, ev = cfg.get("stream", {}), cfg.get("model", {}), cfg.get("events", {})
    store = EventStore(ev.get("dir", "output"), retention_days=ev.get("retention_days"),
                       max_evidence_mb=ev.get("max_evidence_mb"))
    pipelines = {}
    _warn_unknown(cfg)
    for s in cfg["sources"]:
        if not isinstance(s["id"], str) or not s["id"].strip():
            raise ValueError(f"sources: id must be a non-empty text, got {s['id']!r} (put numbers in quotes)")
        zone_ids = [z["id"] for z in s.get("zones", [])]
        if len(set(zone_ids)) != len(zone_ids):
            raise ValueError(f"source {s['id']!r}: duplicate zone id in {zone_ids}")
        if s["id"] in pipelines:
            raise ValueError(f"sources: duplicate id {s['id']!r}")
        warmup = s.get("analyze_warmup_frames", st.get("analyze_warmup_frames", 10))
        source = StreamSource(
            s["id"], s["uri"],
            buffer_size=st.get("buffer_size", 4),
            reconnect_initial_s=st.get("reconnect_initial_s", 1.0),
            reconnect_max_s=st.get("reconnect_max_s", 30.0),
            stale_after_s=st.get("stale_after_s", 3.0),
            loop=s.get("loop", False),
            realtime=s.get("realtime", True),
            keep_first=warmup,
        )
        if not m.get("enabled", True):
            tracker = NullTracker()
        else:
            tracker = Tracker(m.get("weights", "yolov8n.pt"), m.get("classes"), m.get("conf", 0.35),
                              m.get("imgsz", 640), m.get("device"))
            if m.get("async", False):  # slow model in its own thread; OpenCV analyzers keep full rate
                tracker = AsyncTracker(tracker)
        rules = [ZoneIntrusionRule(z["id"], z["polygon"], z.get("min_dwell_s", 1.0),
                                   z.get("lost_timeout_s", 2.0), z.get("classes"),
                                   z.get("event_type", "zone_intrusion"), z.get("foam_max"),
                                   z.get("foam_below_conf", 0.5), z.get("tank_id"))
                 for z in s.get("zones", [])]
        clips = None
        if ev.get("clip", True):
            clips = ClipRecorder(store.dir / "evidence", ev.get("clip_pre_s", 5.0), ev.get("clip_post_s", 5.0),
                                 on_status=store.update_clip)
        pipelines[s["id"]] = SourcePipeline(source, tracker, rules, store, clips,
                                            offline_grace_s=st.get("offline_grace_s", 10.0),
                                            analyzers=build_analyzers(s.get("analyzers"), s.get("tanks")),
                                            stabilizer=build_stabilizer(s.get("stabilize")),
                                            analyze_fps=s.get("analyze_fps", st.get("analyze_fps")),
                                            detect_fps=s.get("detect_fps", st.get("detect_fps")),
                                            analyze_warmup_frames=warmup)
    return pipelines, store


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--show", action="store_true", help="preview window (press q to quit)")
    ap.add_argument("--duration", type=float, default=0, help="seconds to run, 0 = until Ctrl+C")
    ap.add_argument("--no-api", action="store_true")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    log = logging.getLogger("run")
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    cleanup_interval = float(cfg.get("events", {}).get("cleanup_interval_s", 3600))
    if not math.isfinite(cleanup_interval) or cleanup_interval <= 0:
        raise ValueError("cleanup_interval_s must be positive")

    pipelines, store = build(cfg)
    server = None
    if not args.no_api:
        api = cfg.get("api", {})
        server = make_server(api.get("host", "127.0.0.1"), api.get("port", 8080), pipelines, store)
        serve_in_background(server)
    for p in pipelines.values():
        p.start()

    last_cleanup = -math.inf
    t_start = last_report = time.monotonic()      # the wall clock can jump
    try:
        while True:
            now = time.monotonic()
            if now - last_cleanup >= cleanup_interval:
                try:
                    removed = store.cleanup()
                    if removed:
                        log.info("expired %d evidence files", removed)
                except OSError:
                    log.exception("evidence cleanup failed")
                last_cleanup = now
            if args.duration and now - t_start >= args.duration:
                break
            if all(p.finished for p in pipelines.values()):
                log.info("all sources ended")
                break
            if now - last_report >= 5:
                last_report = now
                for p in pipelines.values():
                    log.info("HEALTH %s", json.dumps(p.health()))
            if args.show:
                for sid, p in pipelines.items():
                    if p.latest_frame is not None:
                        cv2.imshow(sid, p.latest_frame)
                if cv2.waitKey(30) & 0xFF == ord("q"):
                    break
            else:
                time.sleep(0.1)
    except KeyboardInterrupt:
        pass
    finally:
        for p in pipelines.values():
            try:
                p.stop()
                if isinstance(p.tracker, AsyncTracker):
                    p.tracker.stop()
            except Exception:  # noqa: BLE001 - still stop the others and save their events
                log.exception("could not stop %s cleanly", p.source.source_id)
        store.retry_unsaved(force=True)         # last chance for events the disk refused earlier
        if store.unsaved or store.lost:
            log.error("%d events could not be written, %d were dropped earlier", store.unsaved, store.lost)
        if server:
            server.shutdown()
        cv2.destroyAllWindows()
        metrics = [p.metrics() for p in pipelines.values()]
        try:
            (store.dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
        except OSError:
            log.exception("metrics.json not written")
        for m in metrics:
            log.info("METRICS %s", json.dumps(m))
        log.info("stopped; events in %s, metrics in %s", store.path, store.dir / "metrics.json")


if __name__ == "__main__":
    main()
