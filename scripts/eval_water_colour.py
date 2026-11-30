"""Water colour on the frozen test set: named colour vs label, and how much it moves when the light changes.

    python scripts/eval_water_colour.py                 # -> output/eval/water_colour/ket_qua.md + .json

For every test clip with a ``water_colour`` block in testset/manifest.yaml, one frame per second is measured:
- as recorded, without and with the white reference (``white_ref``);
- under 5 simulated lights applied to the whole frame in linear RGB (wall and water alike, like a real change
  of light): warm (tungsten), cool (shade), green (fluorescent), dim (x0.4), bright (x1.8, clips highlights).
Scores: the named colour of the clip (median Lab over time) vs the label; per light, the mean colour shift
from the recorded frame (Delta E 1976, < 2.3 is barely visible, > 10 is another colour) and how often the
named colour stays the same. Foam is left out with the clip's foam_coverage mask, as in the pipeline.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from aiot.analyzers.foam import FoamCoverage  # noqa: E402
from aiot.analyzers.water_colour import WaterColour, classify, linear_to_srgb, srgb_to_linear  # noqa: E402

# linear-light gains in OpenCV order (B, G, R)
LIGHTS = {"warm": (0.60, 1.00, 1.35), "cool": (1.35, 1.00, 0.75), "green": (0.85, 1.15, 0.85),
          "dim": (0.40, 0.40, 0.40), "bright": (1.80, 1.80, 1.80)}


def relight(frame: np.ndarray, gains) -> np.ndarray:
    lin = srgb_to_linear(frame.astype(np.float32)) * np.float32(gains)
    return np.round(linear_to_srgb(lin)).astype(np.uint8)


def evaluate(clip: dict, every_s: float) -> dict:
    wc_cfg = clip["analyzers"]["water_colour"]
    fc = FoamCoverage(**clip["analyzers"]["foam_coverage"])
    common = {k: v for k, v in wc_cfg.items() if k != "white_ref"}
    meters = {"raw": WaterColour(**{**common, "smooth_tau_s": 0}),
              "balanced": WaterColour(**{**common, "smooth_tau_s": 0, "white_ref": wc_cfg["white_ref"]})}
    cap = cv2.VideoCapture(str(ROOT / clip["uri"]))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    step = max(1, int(round(every_s * fps)))
    lab = {m: {v: [] for v in ["recorded", *LIGHTS]} for m in meters}
    i = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        fc.process(f, i / fps)
        if i >= 10 and i % step == 0:
            mask = fc.frame_mask(f.shape)
            for v in ["recorded", *LIGHTS]:
                g = f if v == "recorded" else relight(f, LIGHTS[v])
                for name, m in meters.items():
                    m.foam_mask = mask
                    r = m.measure(g)
                    lab[name][v].append(None if r is None else r["lab"])
        i += 1

    out = {"id": clip["id"], "label": clip.get("labels", {}).get("water_colour"), "samples": 0}
    for name in meters:
        rec = [x for x in lab[name]["recorded"] if x is not None]
        out["samples"] = len(rec)
        med = np.median(np.array(rec), axis=0)
        names = [classify(*x) for x in rec]
        res = {"lab": [round(float(x), 1) for x in med], "colour": classify(*med),
               "stable_pct": round(100 * Counter(names).most_common(1)[0][1] / len(names)), "lights": {}}
        for v in LIGHTS:
            both = zip(lab[name]["recorded"], lab[name][v], strict=True)
            pairs = [(a, b) for a, b in both if a is not None and b is not None]
            de = [float(np.linalg.norm(np.asarray(a) - np.asarray(b))) for a, b in pairs]
            same = [classify(*a) == classify(*b) for a, b in pairs]
            res["lights"][v] = {"delta_e": round(float(np.mean(de)), 1), "same_colour_pct": round(100 * np.mean(same))}
        out[name] = res
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default=str(ROOT / "testset" / "manifest.yaml"))
    ap.add_argument("--every", type=float, default=1.0, help="seconds between measured frames")
    ap.add_argument("--out", default=str(ROOT / "output" / "eval" / "water_colour"))
    a = ap.parse_args()
    man = yaml.safe_load(Path(a.manifest).read_text(encoding="utf-8"))
    clips = [c for c in man["test"] if "water_colour" in c.get("analyzers", {})]
    res = []
    for c in clips:
        r = evaluate(c, a.every)
        res.append(r)
        ok = "?" if not r["label"] else ("ok" if r["raw"]["colour"] in r["label"] else "SAI")
        print(f"{r['id']:<20} label {r['label']}  raw {r['raw']['colour']} {r['raw']['lab']} [{ok}]  "
              f"balanced {r['balanced']['colour']} {r['balanced']['lab']}", flush=True)

    def mean_over(kind, light, key):
        return round(float(np.mean([r[kind]["lights"][light][key] for r in res])), 1)

    summary = {
        "frozen": str(man.get("frozen")), "clips": res,
        "raw_correct": sum(1 for r in res if r["label"] and r["raw"]["colour"] in r["label"]),
        "balanced_correct": sum(1 for r in res if r["label"] and r["balanced"]["colour"] in r["label"]),
        "labelled": sum(1 for r in res if r["label"]),
        "lights": {v: {k: {"delta_e": mean_over(k, v, "delta_e"), "same_colour_pct": mean_over(k, v, "same_colour_pct")}
                       for k in ("raw", "balanced")} for v in LIGHTS},
    }
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "ket_qua.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    L = [f"# Màu nước trên tập test (khóa {man.get('frozen')})", "",
         f"Tên màu đúng so với nhãn: không cân bằng {summary['raw_correct']}/{summary['labelled']}, "
         f"có cân bằng theo thành bể {summary['balanced_correct']}/{summary['labelled']}.", "",
         "| Clip | Nhãn | Không cân bằng | Có cân bằng |", "|---|---|---|---|"]
    for r in res:
        L.append(f"| {r['id']} | {', '.join(r['label'] or ['–'])} | {r['raw']['colour']} {r['raw']['lab']} | "
                 f"{r['balanced']['colour']} {r['balanced']['lab']} |")
    L += ["", "Khi đổi ánh sáng (trung bình 8 clip): độ lệch màu ΔE so với lúc quay, và % lần giữ nguyên tên màu.", "",
          "| Ánh sáng | ΔE không cân bằng | ΔE có cân bằng | Giữ tên màu (không / có) |", "|---|---|---|---|"]
    for v, d in summary["lights"].items():
        L.append(f"| {v} | {d['raw']['delta_e']} | {d['balanced']['delta_e']} | "
                 f"{d['raw']['same_colour_pct']} % / {d['balanced']['same_colour_pct']} % |")
    (out / "ket_qua.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    for v, d in summary["lights"].items():
        print(f"{v:<7} dE raw {d['raw']['delta_e']:>5}  balanced {d['balanced']['delta_e']:>5}   same colour "
              f"{d['raw']['same_colour_pct']}% / {d['balanced']['same_colour_pct']}%")


if __name__ == "__main__":
    main()
