"""Throughput of the real service (run.py) on the four development clips, for the report.

    python docs/report/measure_service.py [runs]      (from aiot-stream-cv/; writes docs/report/logs/service_runs.json)

Two configurations are run in turn, ``runs`` times each (default 5), so both see the same background load:
every frame analysed, and the demo setting (analyze_fps 2). Each run lasts 14 s and covers the 10 s clips once.
The CPU load of the computer just before each run is stored with it.
"""
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import psutil
import yaml

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).parent / "logs" / "service_runs.json"
KEEP = ("source_id", "frames_received", "frames_processed", "frames_analysed", "frames_dropped", "drop_rate",
        "latency_ms", "analyzer_ms", "events", "frame_errors", "inference_errors")

runs = []
with tempfile.TemporaryDirectory() as tmp:
    for i in range(int(sys.argv[1]) if len(sys.argv) > 1 else 5):
        for fps in (None, 2):
            cfg = yaml.safe_load((ROOT / "config.demo.gemini.yaml").read_text(encoding="utf-8"))
            cfg["stream"]["analyze_fps"] = fps
            cfg["events"]["dir"] = str(Path(tmp) / f"{fps}_{i}")
            path = Path(tmp) / f"{fps}_{i}.yaml"
            path.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
            load = psutil.cpu_percent(interval=2)
            code = subprocess.run([sys.executable, "run.py", "--config", str(path), "--duration", "14", "--no-api"],
                                  cwd=ROOT, capture_output=True).returncode
            metrics = json.loads((Path(cfg["events"]["dir"]) / "metrics.json").read_text(encoding="utf-8"))
            runs.append({"at": time.strftime("%Y-%m-%d %H:%M:%S"), "analyze_fps": fps, "exit_code": code,
                         "cpu_before_pct": load, "sources": [{k: m[k] for k in KEEP} for m in metrics]})
            print(fps, f"cpu {load:.0f} %", [round(100 * m["drop_rate"], 1) for m in metrics],
                  [m["events"] for m in metrics], flush=True)
OUT.parent.mkdir(exist_ok=True)
OUT.write_text(json.dumps(runs, indent=1), encoding="utf-8")
