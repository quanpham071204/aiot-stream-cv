"""Processor load of the real service (run.py) on the four development clips, with and without the GPU, for the report.

    python docs/report/measure_load.py [runs]      (from aiot-stream-cv/; writes docs/report/logs/service_load.json)

Configurations, in turn: every frame with the detector on the GPU, 2 fps with the GPU, 2 fps on the processor only.
``cores`` is the processor time used by the service divided by the wall time, from 11.5 s to 5 s before the
service ends (it runs for 14 s), so loading the model is left out. ``evidence`` counts the picture and clip states of
the events.
"""
import json
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

import psutil
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from aiot.events import EventStore  # noqa: E402


def cpu_seconds(proc: psutil.Process) -> float:
    return sum(sum(p.cpu_times()[:2]) for p in [proc, *proc.children(recursive=True)])


runs = []
with tempfile.TemporaryDirectory() as tmp:
    for i in range(int(sys.argv[1]) if len(sys.argv) > 1 else 3):
        for fps, device in ((None, None), (2, None), (2, "cpu")):
            cfg = yaml.safe_load((ROOT / "config.demo.gemini.yaml").read_text(encoding="utf-8"))
            cfg["stream"]["analyze_fps"], cfg["model"]["device"] = fps, device
            d = Path(tmp) / f"{fps}_{device}_{i}"
            cfg["events"]["dir"] = str(d)
            path = d.with_suffix(".yaml")
            path.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
            before = psutil.cpu_percent(interval=2)
            with open(d.with_suffix(".log"), "w+", encoding="utf-8", errors="replace") as log:
                child = subprocess.Popen([sys.executable, "run.py", "--config", str(path), "--duration", "14",
                                          "--no-api"], cwd=ROOT, stdout=log, stderr=log)
                proc, t_start, samples = psutil.Process(child.pid), time.monotonic(), []
                while child.poll() is None:
                    try:
                        samples.append((time.monotonic() - t_start, cpu_seconds(proc)))
                    except psutil.NoSuchProcess:
                        break
                    time.sleep(0.25)
                child.wait()
            end = samples[-1][0]                     # run.py stops 14 s after the start: count back from its end
            win = [s for s in samples if end - 11.5 <= s[0] <= end - 5]
            cores = (win[-1][1] - win[0][1]) / (win[-1][0] - win[0][0])
            metrics = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
            items = EventStore(d).history(limit=None)["items"]
            runs.append({"at": time.strftime("%Y-%m-%d %H:%M:%S"), "analyze_fps": fps, "device": device or "gpu",
                         "exit_code": child.returncode, "cpu_before_pct": before, "cores": round(cores, 2),
                         "drop_rate": [m["drop_rate"] for m in metrics], "events": [m["events"] for m in metrics],
                         "inference_errors": [m["inference_errors"] for m in metrics],
                         "evidence": Counter(f"{e['event_type']}/{e.get('image_status')}/{e.get('clip_status')}"
                                             for e in items)})
            print({k: v for k, v in runs[-1].items() if k != "at"}, flush=True)
(Path(__file__).parent / "logs" / "service_load.json").write_text(json.dumps(runs, indent=1), encoding="utf-8")
