# Implementation status

Updated 2026-12-13. This worktree contains tests and evaluation tools.
See [reproduction commands](verification.md) for the 484 default tests and three opt-in tests.
The demo uses four AI-generated development clips and the river model
`models/rac-noi/rac-noi_n640.pt`. Consult `config.demo.gemini.yaml` for the active weights and
the CV chapter for current results. Earlier model and clip README measurements describe older runs.

## Available features

- Webcam, RTSP/HTTP and video-file ingestion with bounded buffers, reconnect and source health.
- Configurable YOLOv8 and ByteTrack detection, plus foam, overflow and water colour analyzers.
- Restricted-zone dwell rules and duplicate suppression, including re-entry after long frame gaps.
- Annotated JPEG evidence and pre/post-event clips; FFmpeg H.264 with a download fallback.
- Persistent JSONL history, camera/type/time filters, pagination and CSV/JSON export.
- Evidence lifecycle metadata and optional age/size retention; event history is preserved.
- Read APIs for health, observations, zones, metrics, snapshots, history and evidence.
- Sibling frontend provides camera details, live/demo modes, history and local file validation.

## Known limits and remaining work

- Detection accuracy has not been measured against independently labelled video.
- CPU/GPU and physical-camera capacity require longer measurements on deployment hardware.
- Camera sources and zone polygons are configured in YAML; changes require a CV restart.
- History/export scans JSONL and is intended for the prototype scale.
- Authentication, permissions, device management, sensor ingestion and workflow are later phases.
- PPE and line-crossing detection are not implemented.

See [the data contract](data-contract.md) for API fields and storage behavior, and the project
README for installation and startup instructions.
