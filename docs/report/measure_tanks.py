"""Several tanks and several spill zones on one camera, for the report.

    python docs/report/measure_tanks.py      (from aiot-stream-cv/; writes docs/report/logs/two_tanks.json)

Development clip 3 with its tank surface cut into two halves: tank A has foam coverage only, tank B has foam
coverage and two spill zones (the floor, where the water lands, and a patch of the back wall that stays dry).
The clip runs through the pipeline itself at 2 analysed frames per second.
"""
import json
import sys
import tempfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from eval_testset import ClipSource  # noqa: E402

from aiot.analyzers import build_analyzers  # noqa: E402
from aiot.async_tracker import NullTracker  # noqa: E402
from aiot.events import EventStore  # noqa: E402
from aiot.evidence import percentile  # noqa: E402
from aiot.pipeline import SourcePipeline  # noqa: E402
from aiot.stabilize import build_stabilizer  # noqa: E402

cfg = yaml.safe_load((ROOT / "config.demo.gemini.yaml").read_text(encoding="utf-8"))
s = next(s for s in cfg["sources"] if s["id"] == "gemini3_tran_be")
foam, floor = s["analyzers"]["foam_coverage"], s["analyzers"]["overflow"]
MID = 560       # x of the cut
left, right = [0, 0, MID, 720], [MID, 0, 1280, 720]
wall = {**floor, "zone_id": "back_wall", "roi": [[560, 25], [660, 35], [660, 65], [560, 55]]}
tanks = [{"id": "tank_a", "name": "A", "analyzers": {"foam_coverage": {**foam, "exclude": foam["exclude"] + [right]}}},
         {"id": "tank_b", "name": "B", "analyzers": {"foam_coverage": {**foam, "exclude": foam["exclude"] + [left]},
                                                     "overflow": [floor, wall]}}]
seen, events = {"tank_a": [], "tank_b": []}, []


class Pipeline(SourcePipeline):
    def _emit(self, event_type, t, result, frame=None, occurred_at=None):
        if event_type == "overflow":
            events.append({"t": round(t, 2), **result})
        return super()._emit(event_type, t, result, None, occurred_at=occurred_at)


with tempfile.TemporaryDirectory() as tmp:
    p = Pipeline(ClipSource(s["id"], ROOT / s["uri"]), NullTracker(), [], EventStore(tmp),
                 analyzers=build_analyzers(None, tanks), stabilizer=build_stabilizer(s["stabilize"]), analyze_fps=2)
    zones = {}

    def on_obs(obs, frame):
        for tank in obs["tanks"]:
            m = tank["foam_coverage"]
            if m["status"] == "ok":
                seen[tank["tank_id"]].append(m["foam_coverage_pct"])
            for z in tank.get("overflow", []):
                zones.setdefault(z["zone_id"], []).append(bool(z.get("active")))

    p.on_observation = on_obs
    p.run_until_end()
out = {"foam_pct_range": {k: [min(v), max(v)] for k, v in seen.items()}, "overflow_events": events,
       "zone_ever_active": {k: any(v) for k, v in zones.items()}, "analyzer_errors": dict(p.analyzer_errors),
       "analyzer_ms_p50": {k: round(percentile(list(v), 50), 1) for k, v in p._analyzer_ms.items()}}
print(json.dumps(out, indent=1))
(Path(__file__).parent / "logs").mkdir(exist_ok=True)
(Path(__file__).parent / "logs" / "two_tanks.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
