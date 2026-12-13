"""Processor load of the real service (run.py) on the four development clips, with and without the GPU, for the report.

    python docs/report/measure_load.py [runs]      (from aiot-stream-cv/; writes docs/report/logs/service_load.json)

Configurations, in turn: every frame with the detector on the GPU, 2 fps with the GPU, 2 fps on the processor only.
``cores`` is the processor time used by the service divided by the wall time, from about 2 s to 9 s after the four
10 s clips started, so loading the model and closing the last files are left out. The start is estimated: run.py writes
its first health line at the first check after 5 s, and it starts the sources one after the other just before that count. It is sampled four times per second: a helper process (ffmpeg) that starts and ends between
two samples is not counted, so the value can be somewhat too low. ``evidence`` counts the picture and clip states of
the events.
"""
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import psutil
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from aiot.events import EventStore  # noqa: E402


def cpu_seconds(proc: psutil.Process, seen: dict) -> float:
    """Processor time so far; a child that has ended keeps its last sampled value."""
    for p in [proc, *proc.children(recursive=True)]:
        try:
            seen[p.pid, p.create_time()] = sum(p.cpu_times()[:2])
        except psutil.NoSuchProcess:
            pass
    return sum(seen.values())


runs = []
with tempfile.TemporaryDirectory() as tmp:
    for i in range(int(sys.argv[1]) if len(sys.argv) > 1 else 5):
        for fps, device in ((None, 0), (2, 0), (2, "cpu")):
            cfg = yaml.safe_load((ROOT / "config.demo.gemini.yaml").read_text(encoding="utf-8"))
            cfg["stream"]["analyze_fps"], cfg["model"]["device"] = fps, device
            d = Path(tmp) / f"{fps}_{device}_{i}"
            cfg["events"]["dir"] = str(d)
            path = d.with_suffix(".yaml")
            path.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
            hide = {"CUDA_VISIBLE_DEVICES": "-1"} if device == "cpu" else {}     # the GPU does not exist then
            before = psutil.cpu_percent(interval=2)
            with open(d.with_suffix(".log"), "w+", encoding="utf-8", errors="replace") as log:
                child = subprocess.Popen([sys.executable, "run.py", "--config", str(path), "--duration", "14",
                                          "--no-api"], cwd=ROOT, stdout=log, stderr=log,
                                         env={**os.environ, **hide})
                proc = psutil.Process(child.pid)
                samples, seen = [], {}
                while child.poll() is None:
                    try:
                        samples.append((time.time(), cpu_seconds(proc, seen)))
                    except psutil.NoSuchProcess:
                        break
                    time.sleep(0.25)
                child.wait()
            text = d.with_suffix(".log").read_text(encoding="utf-8", errors="replace")
            first = re.search(r"^(\S+ \S+) INFO run: HEALTH", text, re.M).group(1)
            t0 = datetime.strptime(first, "%Y-%m-%d %H:%M:%S,%f").timestamp() - 5
            win = [s for s in samples if t0 + 2 <= s[0] <= t0 + 9]
            cores = (win[-1][1] - win[0][1]) / (win[-1][0] - win[0][0])
            metrics = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
            items = EventStore(d).history(limit=None)["items"]
            runs.append({"at": time.strftime("%Y-%m-%d %H:%M:%S"), "analyze_fps": fps,
                         "device": "cpu" if device == "cpu" else "gpu",
                         "exit_code": child.returncode, "cpu_before_pct": before, "cores": round(cores, 2),
                         "window_s": round(win[-1][0] - win[0][0], 2),
                         "drop_rate": [m["drop_rate"] for m in metrics], "events": [m["events"] for m in metrics],
                         **{k: [m[k] for m in metrics]
                            for k in ("inference_errors", "frame_errors", "analyzer_errors")},
                         "evidence": Counter(f"{e['event_type']}/{e.get('image_status')}/{e.get('clip_status')}"
                                             for e in items)})
            print({k: v for k, v in runs[-1].items() if k != "at"}, flush=True)
(Path(__file__).parent / "logs" / "service_load.json").write_text(json.dumps(runs, indent=1), encoding="utf-8")
