"""Foreign-object events with and without the foam filter, on all twelve clips, for the report.

    python docs/report/measure_foam_filter.py      (from aiot-stream-cv/; writes docs/report/logs/foam_filter.json)

Both rules see the same detections, at every frame. Only clip 4 contains real objects.
"""
import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).parent))
from make_step_figures import CFG, DEV, LOG, ROOT, replay  # noqa: E402

from aiot.rules import ZoneIntrusionRule  # noqa: E402
from aiot.vision import Tracker  # noqa: E402

clips = DEV + yaml.safe_load((ROOT / "testset/manifest.yaml").read_text(encoding="utf-8"))["test"]
mod, out = CFG["model"], {}
for n, c in enumerate(clips, 1):
    z = c["zones"][0]
    rules = {name: ZoneIntrusionRule(z["id"], z["polygon"], z["min_dwell_s"], z["lost_timeout_s"], z.get("classes"),
                                     z["event_type"], fm, z["foam_below_conf"])
             for name, fm in (("without", None), ("with", z["foam_max"]))}
    trk = Tracker(str(ROOT / mod["weights"]), None, mod["conf"], mod["imgsz"], None)
    out[f"clip{n}"] = {k: [] for k in rules}
    for t, g, an, _, _ in replay({**c, "analyzers": {"foam_coverage": c["analyzers"]["foam_coverage"]}}):
        tracks, mask = trk.update(g), an["foam_coverage"].frame_mask(g.shape)
        for k, rule in rules.items():
            out[f"clip{n}"][k] += [{"t": round(t, 2), "track": e["track_id"], "conf": e["confidence"]}
                                   for e in rule.update(tracks, t, mask)]
    print(f"clip{n}", {k: len(v) for k, v in out[f"clip{n}"].items()}, flush=True)
LOG.mkdir(exist_ok=True)
(LOG / "foam_filter.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
