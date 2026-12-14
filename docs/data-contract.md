# Data contract

This block hands data to the rest of the framework (rules/workflow, backend, dashboard) in three
shapes: **events**, **source health** and **observations**. Field names are stable; new fields may be
added, existing ones are not renamed.

Timestamps are ISO-8601 with milliseconds and an explicit UTC offset, e.g.
`2026-10-22T17:35:12.345+07:00`.

## Event

One JSON object per line in `output/events.jsonl`, also returned by `GET /events`.

```json
{
  "event_id": "cam01-20261022T173512-a1b2c3",
  "source_id": "cam01",
  "event_type": "zone_intrusion",
  "occurred_at": "2026-10-22T17:35:12.345+07:00",
  "created_at": "2026-10-22T17:35:12.391+07:00",
  "result": {
    "zone_id": "restricted_a",
    "track_id": 7,
    "class": "person",
    "confidence": 0.81,
    "dwell_s": 1.03,
    "bbox": [412.0, 188.5, 451.2, 290.7]
  },
  "evidence_path": "evidence/cam01-20261022T173512-a1b2c3.jpg",
  "evidence_clip": "evidence/cam01-20261022T173512-a1b2c3.mp4"
}
```

| Field | Type | Meaning |
|---|---|---|
| `event_id` | string | `<source_id>-<local time>-<random>`; unique, also the evidence file name. The source part is shortened to 60 characters and special characters become `_`: read `source_id`, do not parse the id |
| `source_id` | string | source `id` from the config |
| `event_type` | string | see table below |
| `occurred_at` | string | capture time of the frame that triggered the event; with a detector in its own thread this is the frame the object was seen on, up to a few frames older than the picture. Health events carry the time of the check |
| `created_at` | string | time the event was created; unchanged when the disk was full and the record is written later |
| `result` | object | type-specific payload |
| `evidence_path` | string or null | annotated snapshot, relative to the output directory |
| `evidence_clip` | string or null | video clip, relative to the output directory; recording covers `clip_post_s` seconds after the picture (less if the service stops first), then the file is encoded: use it when `clip_status` is `ready` |

### Event types

| `event_type` | When | `result` |
|---|---|---|
| `zone_intrusion` | a tracked object stays inside a zone for `min_dwell_s`; fires once per visit | `zone_id`, `track_id`, `class`, `confidence`, `dwell_s`, `bbox` (x1, y1, x2, y2 in pixels) |
| `foreign_object` | same rule on a zone configured with `event_type: foreign_object` (the tank surface): a detected object of the zone's `classes` stays on it for `min_dwell_s`; once per object visit | same as `zone_intrusion` |
| `source_offline` | a running source delivers no frame for `stale_after_s`, or a source has not delivered any frame `offline_grace_s` after start | `state`, `last_frame_age_s`, `reconnects`, `last_error` |
| `source_recovered` | an offline source delivers frames again | same as above |
| `source_ended` | a video file reached its end (`loop: false`) | same as above |
| `overflow` | the overflow check zone stays changed (`on_ratio`, `confirm_frames`); at most one per `cooldown_s` ([analyzers](analyzers.md)) | `zone_id`, `changed_ratio` (0–1, share of the zone that changed), `on_ratio` |
| `water_colour_change` | the named water colour changed and the new one held for `confirm_s`; only when `confirm_s` is set in the source's `water_colour` block; at most one per `cooldown_s` | `from`, `to` (colour names), `from_vi`, `to_vi`, `lab` (L*, a*, b*), `hex`, `balanced`; `tank_id` when configured under a tank |

Example `overflow` result: `{"zone_id": "tray_front", "changed_ratio": 1.0, "on_ratio": 0.15}`, with
`evidence_path` and `evidence_clip` like other alerts.

When the source watches several tanks (see [Several tanks on one camera](#several-tanks-on-one-camera)),
`overflow` results and `foreign_object` results of a zone with `tank_id` also carry `tank_id`:
`{"zone_id": "floor", "changed_ratio": 0.556, "on_ratio": 0.15, "tank_id": "tank_b"}`. Events of a
single-tank source have no `tank_id`.

Health events carry no evidence (`null`).

## History, detail and export (P2)

The JSONL log is append-only and remains the source of truth. Recent events are reloaded on startup;
full history queries scan the file, so they are not limited to the 500-event recent cache. Invalid or
crash-truncated lines are logged and skipped. A later append starts on a fresh line. Existing log files
without lifecycle metadata remain readable. Timestamps are compared as instants, including UTC offsets.

- `GET /events?limit=N`: backward-compatible newest-first array, `1 <= N <= 500`, default 50.
- `GET /events/history`: paged history, newest occurrence first (then creation time and event ID).
- `GET /events/{event_id}`: one event with current evidence status, or 404.
- `GET /events/export?format=csv|json`: all matching events, including events outside the current page.

History/export filters: `source_id`, `event_type`, `from`, `to`. Date boundaries are inclusive ISO-8601
instants with a timezone; invalid timestamps and reversed intervals return 400. History supports
`limit` (1–200, default 20), `offset` (>=0), and optional `snapshot` (>=0).

History response:

```json
{
  "items": [], "total": 0, "limit": 20, "offset": 0, "snapshot": 0,
  "source_ids": [], "event_types": []
}
```

The `snapshot` is the number of valid append-only log records visible at the initial query,
plus events still waiting for the disk. Pass it
back on subsequent pages and export to exclude newer appended events and prevent shifting pages.
Omit it to refresh. Facets include all source IDs/event types within that snapshot, including cameras
no longer configured. A snapshot pins event membership, not changing evidence status. Do not externally
rewrite/rotate the log while browsing a snapshot. Exports check `limit` and `offset` but return all pages, and preserve filters/snapshot;
CSV is UTF-8 with BOM, proper quoting, and spreadsheet formula prefixes neutralized.

API events add optional `image_status`, `clip_status`, `clip_error`, and `clip_playable`:

| Status | Meaning |
|---|---|
| `none` | No evidence was requested for this kind (e.g. a source-health event) |
| `pending` | The current process is still collecting or encoding the clip |
| `ready` | The final file exists and can be downloaded |
| `failed` | Snapshot/clip encoding failed; clip details may be in `clip_error` |
| `expired` | Retention deliberately removed the file |
| `missing` | A referenced file is absent, including legacy evidence without metadata |
| `interrupted` | A previous process stopped before finalizing a pending clip |

Lifecycle metadata is stored atomically under `output/evidence-metadata/`, separately from the original
JSONL contract. Preserve this directory with the log/evidence across restarts. Clips are written to
temporary names, which the API does not serve, and published at the final path after encoding. Even if a camera stops sending
frames, its pending clip finishes with available frames after the post-event window. Failed writes are
reported rather than left permanently pending. A crash during writing becomes `interrupted` on restart.

New clips use FFmpeg H.264/yuv420p with `faststart` when FFmpeg/libx264 is available (`clip_playable: true`).
The Docker image includes FFmpeg. Without it, or if conversion fails, a downloadable MPEG-4 clip is kept
with `clip_playable: false`; the UI offers a download fallback. Older clips have unknown playability and
may require an external player. `ready` describes a final file, not guaranteed browser codec support.

`GET /evidence/{file}` supports single byte ranges (`206`, `Content-Range`, `Accept-Ranges`), invalid ranges
return 416, and `?download=1` sets an attachment disposition. Missing files return 404. Clients must show
an image/player error independently of JSON API health.

Retention is opt-in through the `events` configuration:

```yaml
events:
  retention_days: null       # positive days, or null to disable age retention
  max_evidence_mb: null      # positive MiB, or null to disable size retention
  cleanup_interval_s: 3600
```

At startup and periodically, referenced evidence exceeding age limits is removed; if over the size
budget, oldest referenced files are removed first. Active clips and their images are protected. This
is a periodic budget, not a hard disk quota: active/temp/unrelated files may exceed it. Files written since the
service started are aged by elapsed time, older files by their date. While the computer's clock is over an
hour away from where it was at the start, nothing is expired by age. Unrelated files
and the event log are never deleted; removed evidence keeps the status `expired`. While the disk refuses writes, up
to 1,000 evidence states wait in memory; beyond that a state is dropped and logged, `failed` and `expired` last. History and
metadata continue to grow. Large deployments should move querying/indexing and long-term storage to
the planned management backend rather than rely on full JSONL scans/exports in memory.

## Source health

`GET /health` returns `{"time": ..., "sources": [...]}` with one entry per source:

| Field | Meaning |
|---|---|
| `source_id`, `uri` | identity of the source |
| `state` | `connecting`, `running`, `reconnecting`, `ended` or `stopped` |
| `healthy` | `running` and last frame at most `stale_after_s` old |
| `fps` | input frame rate (exponential moving average) |
| `processing_fps` | frames per second finished by the pipeline, averaged over the last frames |
| `frames_received`, `frames_dropped`, `buffered` | ingest counters; drops happen when inference is slower than the source |
| `reconnects`, `last_error` | reconnect attempts and the most recent failure |
| `last_frame_age_s` | seconds since the last frame |

## Observation

`GET /observations` returns the latest result per source:

```json
{
  "cam01": {
    "source_id": "cam01",
    "status": "ok",
    "seq": 1532,
    "measured_at": "2026-10-22T17:35:12.345+07:00",
    "counts": {"person": 3},
    "tracks": [
      {"track_id": 7, "class": "person", "confidence": 0.81,
       "bbox": [412.0, 188.5, 451.2, 290.7], "zones": ["restricted_a"]}
    ],
    "infer_ms": 12.4,
    "latency_ms": 15.0
  }
}
```

Before the first inference result (including a source that never connects), the entry is
`{"source_id": "cam01", "status": "waiting"}`. This is unknown, not zero detections.
Older service versions may return `null` for this state; clients should accept both forms.
`waiting` does not mean the camera is online: use `/health` for camera connectivity.
With `model.async: true` the analyzers start before the first detection ends. The entry is then still
`waiting`, without `tracks` and `counts`, but already has `measured_at` and the configured ones of `analyzers`,
`foam_coverage`, `tanks` and `camera`. The entry goes back to `waiting` when the last detection is too old, or was
made before the camera changed its resolution. An event from such a detection has no picture and no clip.

If inference fails, the entry is `{"status": "error", "error": "...", ...}`. Consumers must treat
this as "unknown", not as "no detections". This also covers a detector thread that fails or has not
answered for 5 s. The entry keeps `analyzers`, `foam_coverage` and `tanks`, which do not depend on the
detector and stay valid, and `camera`; it has no `tracks` and no `counts`.

### Analyzer measurements

When analyzers are configured ([analyzers](analyzers.md)), each observation also has `analyzers`
(one entry per analyzer) and a flat copy `foam_coverage` (the field the dashboard reads):

```json
"analyzers": {
  "foam_coverage": {"status": "ok", "foam_coverage_pct": 94.3, "raw_pct": 96.6,
                    "calibrated": true, "updated_at": "2026-11-22T12:30:03.702+07:00"},
  "overflow": {"status": "ok", "zone_id": "tray_front", "active": false, "changed_ratio": 0.0}
},
"foam_coverage": {"status": "ok", "foam_coverage_pct": 94.3, "raw_pct": 96.6,
                  "calibrated": true, "updated_at": "2026-11-22T12:30:03.702+07:00"}
```

| `status` | Meaning | Show |
|---|---|---|
| `ok` | value is valid | `foam_coverage_pct` (smoothed, 0–100, one decimal); `raw_pct` is this frame only |
| `calibrating` | `foam_coverage` is learning the water level after start-up; `frames_left` frames to go, no % yet | "calibrating" |
| `learning` | `overflow` is learning the empty check zone; no `active` field yet | "learning" |
| `error` | the analyzer failed on this frame; `error` has the message | "unknown", never 0 % |

`overflow` also reports `error` when less than half of its check zone is inside the camera image (camera
moved, see `stabilize`).

`water_colour` reports `status: ok` with `colour`, `colour_vi`, `lab` (L*, a*, b*), `chroma`, `hue_deg`,
`hex`, `balanced` (`true` when the light was corrected with `white_ref`), `pixels` and `updated_at`, or
`status: no_water` with `updated_at` only, when foam or the picture border leaves too few water pixels.

With `stabilize` on, the observation has a `camera` block: `shift_px`, `rotation_deg`, `inliers` and
`lost_frames` (frames where the camera position could not be estimated).

`overflow.active` is `true` while the zone is in alarm. `foam_coverage` is absent when the analyzer is
not configured. Consumers must treat a missing value or a non-`ok` status as unknown, not as 0 %.

### Several tanks on one camera

A source may list `tanks` in its config; each tank has an `id`, an optional display `name` and its own
analyzers (foam ROI, overflow zone, water colour). The observation then has `tanks`, one entry per tank
with an enabled analyzer, in config order, with the same per-analyzer objects as above (also present as `analyzers.tanks`):

```json
"tanks": [
  {"tank_id": "tank_a", "name": "Tank A",
   "foam_coverage": {"status": "ok", "foam_coverage_pct": 60.2, "raw_pct": 60.3, "calibrated": false,
                     "method": "colour", "updated_at": "2026-12-04T14:28:22.160+07:00"}},
  {"tank_id": "tank_b", "name": "Tank B",
   "foam_coverage": {"status": "ok", "foam_coverage_pct": 63.9, "raw_pct": 63.9, "calibrated": false,
                     "method": "colour", "updated_at": "2026-12-04T14:28:22.160+07:00"},
   "overflow": {"status": "ok", "zone_id": "floor", "active": true, "changed_ratio": 0.556}}
]
```

A tank that can spill at several places configures `overflow` as a list of zones. Its `overflow` is then
a list too, one entry per enabled zone in config order (the same applies to a source-level `analyzers.overflow`):

```json
"overflow": [
  {"status": "ok", "zone_id": "floor", "active": true, "changed_ratio": 0.375},
  {"status": "ok", "zone_id": "back_wall", "active": false, "changed_ratio": 0.0}
]
```

The tank is overflowing when any entry is `active`; each zone raises its own `overflow` events (with
`zone_id` and `tank_id`). With one zone configured as an object, `overflow` stays an object, so consumers
should accept both (`Array.isArray`). A tank without an overflow zone has no `overflow` key (do not show it
as "no overflow"). To show "which
tank overflows, with its foam": find the entry whose `overflow.active` is `true`, or match an `overflow`
event's `result.tank_id` to `tanks[].tank_id`. A source configured the old way (one `analyzers` block)
has no `tanks` and works as before; both can be used on one source. `name` falls back to the id.

## Restricted zones

`GET /zones` returns the effective read-only rule configuration, including defaults applied at startup:

```json
{
  "time": "2026-11-18T20:00:00.000+07:00",
  "sources": [
    {
      "source_id": "cam01",
      "zones": [
        {
          "zone_id": "restricted_a",
          "event_type": "zone_intrusion",
          "tank_id": null,
          "polygon": [[380, 215], [560, 215], [580, 330], [360, 330]],
          "min_dwell_s": 1.0,
          "lost_timeout_s": 2.0,
          "classes": ["person"]
        }
      ]
    }
  ]
}
```

Every configured source is included, even offline sources and sources with `zones: []`.
`event_type` is the event the zone raises: `zone_intrusion` (default) or `foreign_object`.
Polygon coordinates are pixels in the original frame. `classes: null` means all tracked classes.
`min_dwell_s` is the time inside a zone before an intrusion event; `lost_timeout_s` is the grace
period outside/unseen before a visit is considered ended. Merely being in a zone is not evidence
that the dwell threshold has been reached. Current occupancy comes from `observations.tracks[].zones`;
count people once per source even if multiple zones overlap. Only use fresh successful observations
from healthy sources for current occupancy. Track IDs are local to the source/tracker session and
may change after lost tracking or process restart.

This endpoint does not edit configuration. Change the YAML configuration and restart the CV service
to apply changes. It contains no camera connection credentials.

## Metrics

`GET /metrics` and `output/metrics.json` (written on exit), one entry per source:
`uptime_s`, `frames_received`, `frames_processed`, `frames_dropped`, `drop_rate`, `input_fps`,
`processing_fps`, `infer_ms` and `latency_ms` (each with `p50`, `p95`, `max`), `analyzer_ms`
(per analyzer, same percentiles), `analyzer_errors` (count per analyzer; tank analyzers are keyed `<tank_id>.<analyzer>`, e.g.
`tank_b.overflow`, and zones of an overflow list `<...>.overflow.<zone_id>`, e.g. `tank_b.overflow.floor`), `reconnects`,
`inference_errors`, `frame_errors` (frames lost to an unexpected fault; the pipeline goes on), `events` (count per type),
`clips_written`, `clips_failed`.
Percentiles cover the last 1000 samples of each metric.

## Clock

`measured_at` / `occurred_at` is the time the frame was grabbed by this process, because the
cameras do not provide a trusted clock. The same convention (`source_id`, `measured_at`,
`received_at`, `quality`) is intended for sensor sources so both streams can be aligned.
