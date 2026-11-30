# Changelog

## Unreleased – branch `quan/analyzers` (2026-11-22)

### Added (2026-11-30)
- `water_colour` analyzer: colour of the water body (foam, glare and sky left out), grey-card white balance
  (`white_ref`), named colour + Lab + hex in `/observations`, optional `water_colour_change` event.
  `scripts/eval_water_colour.py` scores it on the test set and under simulated light changes.
- `water_colour.sample_step` (default 4: every 4th pixel, 42.6 -> 4.6 ms per frame, same colour).
- Report chapter of the CV subsystem (English, LaTeX): `docs/report/cv_chapter.tex`, figures and the
  scripts that make them (`make_figures.py`, `measure_dev.py`); preview `docs/report/cv_preview.pdf`.
- `analyze_fps` / `detect_fps` / `analyze_warmup_frames` (per source or under `stream:`): analyzers and the
  object model run on fewer frames per second while the preview and evidence clips keep the camera rate.
  `Stabilizer.warp` reuses the last transform between analysed frames. Metrics: `frames_analysed`,
  `frames_detected`. `SourcePipeline.run_until_end` and `on_observation` hook for evaluation.
- `foam_coverage.smooth_tau_s`: moving average in seconds (same result at any analysis rate).
- Frozen test set `testset/` (8 clips never used for tuning, labels, frames to label),
  `scripts/eval_testset.py` (one score for every analyzer / model on the same set),
  `scripts/split_by_source.py` and `aiot/testset.py` (split image datasets by source, no augmented image in
  test). See `testset/README.md`.

### Added (2026-11-29)
- `foam_coverage` `method: reference`: per-pixel comparison with the clean tank (no false foam from sky
  reflections or turbid water); `polygon` (exact water outline) and `exclude` boxes.
- Camera stabilisation per source (`stabilize:`, `aiot/stabilize.py`); `camera` field in `/observations`.
- Zone options `foam_max` / `foam_below_conf`: low-confidence foreign-object boxes that are mostly foam are
  dropped (the foam analyzer now runs before the zone rules; `FoamCoverage.frame_mask`).
- `data/gemini/`: 4 recorded test clips (foam, aeration, overflow, foreign objects) and
  `config.demo.gemini.yaml`; results in `data/gemini/README.md` and `docs/demo/`.

### Fixed (2026-11-29)
- `foam_coverage.roi` corner order: a quad with a corner outside the frame (x < 0) was turned by 90°.

### Added
- Analyzer framework: analyzers switched on/off per source in config; failures reported as
  `status: error`, never as 0 %. See [docs/analyzers.md](docs/analyzers.md).
- `foam_coverage`: % of the tank surface covered by foam (perspective ROI, HSV presets white/brown/
  grey/shadow, water-level calibration from start-up frames or a clean-tank photo, local brightness
  filters, smoothing) in `/observations`.
- `overflow`: change detection in a check zone outside the tank wall with hysteresis, confirmation
  and cooldown; `overflow` events with snapshot and clip.
- YOLO in its own thread (`model.async: true`) and `model.enabled: false`; model warm-up before the
  stream starts (the first GPU call took 8.4 s).
- `scripts/pick_roi.py` (pick regions on a camera frame, print YAML), `scripts/foam_eval.py` and
  `scripts/foam_rois.json` (accuracy on the advisor's 29 photos: MAE 8.6 points).
- `foreign_object` events: zones take `event_type: foreign_object` (default `zone_intrusion`); `/zones`
  shows it. Example config has a tank-surface zone.
- `analyzer_ms` and `analyzer_errors` in metrics. 158 tests in `tests/` (this base had no tests; the 16 older
  pipeline tests are being restored separately).

## 0.2.0 – 2026-10-22

### Added
- Evidence clips: an in-memory JPEG ring buffer and an `.mp4` clip per event
  (`clip_pre_s` before, `clip_post_s` after); events carry `evidence_clip`.
- Run metrics at `GET /metrics` and in `output/metrics.json`: throughput, inference time and
  latency percentiles, drop rate, event and clip counts.
- `source_ended` event when a video file finishes.
- Pipeline tests for health events, clips and metrics (16 tests in total).
- Data contract, status page, third-party notices, asset download script, CI workflow.

### Fixed
- A source that never delivered a frame (for example an unreachable RTSP camera) was never reported
  as offline. It is now reported once after `offline_grace_s`.

## 0.1.0 – 2026-10-22

### Added
- Stream ingest from webcam, RTSP or file with timestamps, bounded buffer, reconnect with backoff
  and per-source health.
- YOLOv8n + ByteTrack person tracking.
- Restricted-zone rule with dwell time and de-duplication.
- JSONL event store with snapshot evidence and an HTTP API.
