# Changelog

## Unreleased – branch `quan/analyzers` (2026-11-22)

### Fixed (2026-12-13, fifth review)

- One frame on which the overflow zone is hidden breaks the confirmation; two short signals around it are not one spill.
- Evidence written since the start is aged by elapsed time, so correcting the clock by less than an hour does not
  delete new files. The id and the times of an event always agree.
- `waiting` is also reported when the last detection has expired or was made before a change of resolution. Boxes
  from the old resolution are not drawn on the new picture.
- A clip is closed on time when its frames cannot be encoded. A video file does not rush after the computer slept.
- `.inf` and `.nan` are refused for `buffer_size`, `analyze_fps` and `detect_fps`. Misspelt keys in `tanks` are logged.
- A long source id keeps its picture. When the disk stays full, `failed` and `expired` states are given up last.
- Exports contain no `Infinity`. The API does not serve clips that are still being written.

### Fixed (2026-12-13, fourth review)

- Frame times advance with the monotonic clock: setting the computer's clock, back or forward, no longer changes
  confirmation, dwell, cooldown, clip length or latency. Times are written on the corrected clock.
- Evidence pictures are saved when the folder or the source id has Vietnamese letters (Windows).
- A spill is still stored, without a picture, when memory for the overlay runs out.
- Clips include frames still waiting in the buffer; shutdown waits for the encoder; a clip is written in the
  pipeline thread when no new thread can be started.
- An asynchronous result or failure is used at the next frame, not at the next submitted one, and the event carries
  the time of the frame the object was seen on. `/observations` says `waiting` until the first detection.
- A hidden overflow zone breaks the confirmation. Foam outside the picture is not measured.
- After a change of resolution the learning frames are kept again and analysed one after the other.
- A looping video keeps its pace; a backend fault while opening is retried; an empty picture is not a frame.
- Event log: no duplicate after a disk error at the end of a record, no `NaN`, evidence states kept in memory while
  the disk is full, cleanup stops at the size budget, and a moved clock does not expire new evidence.
- Configuration: impossible values, numeric or blank source ids and duplicate zone ids stop the service; unknown
  keys outside the analyzers are logged.

### Fixed (2026-12-13)

- Camera health, video pacing, time-outs and the run duration use the monotonic clock, so setting the wall clock
  back cannot hide a hung camera, freeze a video or keep old detections alive.
- A failing or hung asynchronous detector gives `status: error` in `/observations`; error entries keep the
  analyzer measurements.
- A fault in one zone rule, in drawing or in one frame no longer ends the pipeline thread (`frame_errors` in
  `/metrics`). Boxes with non-finite coordinates are ignored.
- The warm-up frames are never dropped, so references are not learnt from a spill on an overloaded computer.
- Duplicate source ids are refused. The API answers 500 instead of closing the connection.

- Clock set back: overflow and water colour cooldowns, zone dwell times and evidence clips keep their elapsed time.
- Frames that share a timestamp count as one overflow sample instead of resetting the count.
- A clip survives an unreadable first frame. Events still in memory are written when the service stops, and
  events dropped beyond `MAX_UNSAVED` are logged and counted.
- A failing detector keeps to `detect_fps`, and its error stays in `/observations` until a detection succeeds.
- A video file that ends early sets `last_error`. A capture that returns after `stop()` no longer revives the source.
- A late stabiliser reference is logged and counted in `lost_frames`.
- Document `water_colour`, `water_colour_change` and `camera` in the data contract.

- Keep tank analysis running on synchronous detector failures and count asynchronous errors.
- Wait for a new frame on reconnect, handle clock rollback and reject repeated overflow timestamps.
- Reset colour confirmation after missing or stale samples. Apply foam masks before water colour.
- Restrict foam calibration to measured pixels, check calibration geometry, retry an unusable first
  stabilisation anchor and preserve evidence frames after resolution changes.
- Add 14 regression cases and update [measurement notes](docs/verification.md).
- `overflow.confirm_s`: confirm a spill by time, for slow analysis rates (at 2 fps the alarm comes 0.5 s earlier).
- `overflow` leaves the stabiliser's black border out (it could raise a false alarm); a zone less than half
  visible is an `error`; high frames more than 10 s apart no longer confirm each other.
- Zone rules count one finished async detection once (one slow detection could fill `min_dwell_s`).
- A decoder, drawing, foam-mask, clip or storage fault no longer stops a source. Events the disk refuses are
  kept in memory and written later (`EventStore.retry_unsaved`).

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
- Frozen test set `testset/` (8 clips, how they were used: `testset/README.md`; labels, frames to label),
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
