"""Two checks of the tests themselves, for the report.

    python docs/report/measure_robustness.py [seeds]   (from aiot-stream-cv/; writes docs/report/logs/robustness.json)

1. The randomised fault test of tests/test_cv_robust.py with many seeds (default 300) instead of its 12.
2. Sixteen faults planted one at a time; the regression tests of review rounds 4 and 5 must fail for each.
Everything runs in a temporary copy: the project itself is never changed.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FAULTS = [
    ("aiot/pipeline.py", "**(self._partial or {})}", "}"),
    ("aiot/events.py", 'if event["event_id"] not in seen:', "if True:"),
    ("aiot/api.py", "json.dumps(finite(obj)", "json.dumps((obj)"),
    ("aiot/api.py", "events = finite(", "events = ("),
    ("aiot/analyzers/overflow.py", "            self._streak, self._high_t0, self._high_t = 0, None, None\n", ""),
    ("aiot/pipeline.py", "        self.clips.finish_due(t)            # a", "        # a"),
    ("aiot/pipeline.py", "(result_t is None or outdated)", "(result_t is None)"),
    ("aiot/pipeline.py", "None if outdated else annotated", "annotated"),
    ("aiot/pipeline.py", "        if background and (result_t is None or outdated)",
     "        if background and outdated"),
    ("aiot/stream.py", "                    t0 -= wait\n", "                    pass\n"),
    ("aiot/events.py", "[:60]", ""),
    ("aiot/events.py", "if ours and measured else", "if False else"),
    ("aiot/events.py", "(not ours, age,", "(False, now - stat.st_mtime,"),
    ("aiot/events.py", 'm.get("clip_status") not in told', "True"),
    ("aiot/evidence.py", "            th.join(timeout=max(0.0, end - time.monotonic()))", "            pass"),
    ("aiot/pipeline.py", "clip_name=clip, step=step)", "clip_name=clip)"),
]
seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 300
out = {"seeds": seeds, "faults": []}
with tempfile.TemporaryDirectory() as tmp:
    for d in ("aiot", "tests"):
        shutil.copytree(ROOT / d, Path(tmp) / d, ignore=shutil.ignore_patterns("__pycache__"))
    for f in [*ROOT.glob("*.py"), *ROOT.glob("*.toml"), *ROOT.glob("*.yaml")]:
        shutil.copy(f, tmp)
    env = {**os.environ, "PYTHONPATH": tmp, "PYTHONDONTWRITEBYTECODE": "1"}

    def tests(*args):
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--tb=short", *args],
                           cwd=tmp, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
        return r.returncode, r.stdout.strip().splitlines()

    rounds = ("tests/test_cv_review4.py", "tests/test_cv_review5.py")
    code, lines = tests(*rounds)
    assert code == 0, lines[-5:]                      # the unchanged copy must pass first
    robust = Path(tmp) / "tests/test_cv_robust.py"
    text = robust.read_text(encoding="utf-8")
    assert text.count('"seed", range(12)') == 1
    robust.write_text(text.replace('"seed", range(12)', f'"seed", range({seeds})'), encoding="utf-8")
    _, lines = tests(str(robust), "-k", "test_random_faults_never_lose_a_spill")
    out["random"] = re.sub(r" in .*", "", lines[-1])
    print(out["random"], flush=True)
    for name, a, b in FAULTS:
        f = Path(tmp) / name
        good = f.read_text(encoding="utf-8")
        assert good.count(a) == 1, (name, a, good.count(a))
        f.write_text(good.replace(a, b), encoding="utf-8")
        code, lines = tests("-x", *rounds)
        f.write_text(good, encoding="utf-8")
        failed = next((x.split(" - ")[0] for x in lines if x.startswith("FAILED")), None)
        why = " ".join(x[1:].strip() for x in lines if x.startswith("E  "))[:400]     # the assertion, all its lines
        out["faults"].append({"file": name, "removed": a.strip()[:60], "caught": code == 1, "by": failed, "why": why})
        print("caught" if code == 1 else "MISSED", name, failed, "|", why, flush=True)
out["caught"] = sum(f["caught"] for f in out["faults"])
(Path(__file__).parent / "logs" / "robustness.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
