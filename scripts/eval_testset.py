"""Evaluate the CV analyzers (and optionally the object model) on the frozen test set.

    python scripts/eval_testset.py                                   # test split, every frame analysed
    python scripts/eval_testset.py --analyze-fps 2                   # what the MVP runs (1-2 fps)
    python scripts/eval_testset.py --model models/rac-noi/rac-noi_n640.pt --conf 0.2   # + foreign objects
    python scripts/eval_testset.py --export-frames                   # write the frames to label (labelme)

Every clip runs through aiot.pipeline.SourcePipeline itself (same stabiliser, analyzers, zone rules and
analyze_fps logic as run.py), frame by frame at the clip's own clock. The value scored at a label time is the
last analysed observation at or before it, i.e. what the dashboard shows at that moment.
Results: <out>/ket_qua.md and ket_qua.json. Manifest and rules: testset/README.md.
"""
from __future__ import annotations

import argparse
import json
import queue
import sys
import time
from pathlib import Path
from statistics import mean

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from aiot.analyzers import build_analyzers  # noqa: E402
from aiot.async_tracker import NullTracker  # noqa: E402
from aiot.events import EventStore  # noqa: E402
from aiot.evidence import percentile  # noqa: E402
from aiot.pipeline import SourcePipeline  # noqa: E402
from aiot.rules import ZoneIntrusionRule  # noqa: E402
from aiot.stabilize import build_stabilizer  # noqa: E402
from aiot.stream import FramePacket, State  # noqa: E402
from aiot.testset import coverage_pct, iou, labelme_mask, match_events, region_mask  # noqa: E402


class ClipSource:
    """A video file read as fast as possible, with capture time = frame index / clip fps."""

    def __init__(self, source_id: str, path: Path):
        self.source_id, self.path, self.state = source_id, path, State.CONNECTING
        self.q: queue.Queue = queue.Queue()

    def start(self):
        cap = cv2.VideoCapture(str(self.path))
        if not cap.isOpened():
            raise FileNotFoundError(self.path)
        self.fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        self._cap, self._i, self.state = cap, 0, State.RUNNING

    def stop(self):
        pass

    def read(self, timeout=0.5):
        ok, frame = self._cap.read()
        if not ok:
            self._cap.release()
            self.state = State.ENDED
            return None
        pkt = FramePacket(self.source_id, self._i, self._i / self.fps, time.time(), frame)
        self._i += 1
        return pkt

    def health(self):
        return {"source_id": self.source_id, "state": self.state, "healthy": True, "fps": None,
                "frames_received": self._i if hasattr(self, "_i") else 0, "frames_dropped": 0, "reconnects": 0,
                "last_frame_age_s": 0.0, "last_error": None}


class EvalPipeline(SourcePipeline):
    """Records every event with its clip time."""

    def _emit(self, event_type, t, result, frame=None, occurred_at=None):
        self.emitted.append((event_type, round(t if occurred_at is None else occurred_at, 2)))
        return super()._emit(event_type, t, result, None, occurred_at=occurred_at)


def build_tracker(args):
    if not args.model:
        return NullTracker()
    from aiot.vision import Tracker
    return Tracker(args.model, None, args.conf, 640, None)


def evaluate(clip: dict, args, out: Path) -> dict:
    cid = clip["id"]
    labels = clip.get("labels", {})
    times = sorted(float(t) for t in (labels.get("foam_pct", {}).get("at") or {}))
    mask_dir = ROOT / labels["foam_masks"] if labels.get("foam_masks") else None
    mask_times = sorted({float(p.stem) for ext in ("*.json", "*.png") for p in mask_dir.glob(ext)}) \
        if mask_dir and mask_dir.is_dir() else []
    times = sorted(set(times) | set(mask_times))
    fc_cfg = clip.get("analyzers", {}).get("foam_coverage")
    surface_refine = getattr(args, "surface_refine", None)
    if fc_cfg is not None and (args.smooth_tau is not None or surface_refine is not None):
        fc_new = dict(fc_cfg)
        if args.smooth_tau is not None:
            fc_new["smooth_tau_s"] = args.smooth_tau
        if surface_refine is not None:
            fc_new["surface_refine"] = surface_refine
        clip = {**clip, "analyzers": {**clip["analyzers"], "foam_coverage": fc_new}}

    rules = [ZoneIntrusionRule(z["id"], z["polygon"], z.get("min_dwell_s", 1.0), z.get("lost_timeout_s", 2.0),
                               z.get("classes"), z.get("event_type", "zone_intrusion"), z.get("foam_max"),
                               z.get("foam_below_conf", 0.5)) for z in clip.get("zones", [])] if args.model else []
    p = EvalPipeline(ClipSource(cid, ROOT / clip["uri"]), build_tracker(args), rules,
                     EventStore(str(out / "events" / cid)), analyzers=build_analyzers(clip.get("analyzers")),
                     stabilizer=build_stabilizer(clip.get("stabilize")), analyze_fps=args.analyze_fps,
                     detect_fps=args.detect_fps,
                     analyze_warmup_frames=args.warmup)
    p.emitted = []
    foam = next((a for a in p.analyzers if a.name == "foam_coverage"), None)
    shown: dict[float, dict] = {}            # label time -> what the dashboard showed then
    prev: dict = {}
    pending = list(times)

    def on_obs(obs, frame):
        t = (obs["seq"] + 0.5) / p.source.fps   # capture time of this frame (+ half a frame for rounding)
        while pending and pending[0] < t - 0.5 / p.source.fps:
            shown[pending.pop(0)] = dict(prev)
        m = obs["analyzers"].get("foam_coverage", {})
        prev.clear()
        prev.update(pct=m.get("foam_coverage_pct") if m.get("status") == "ok" else None,
                    mask=foam.frame_mask(frame.shape) if foam is not None and m.get("status") == "ok" else None,
                    shape=frame.shape)
        if args.export_frames and any(abs(obs["seq"] - round(x * p.source.fps)) < 1 for x in times):
            d = ROOT / "testset" / "frames" / cid
            d.mkdir(parents=True, exist_ok=True)
            x = min(times, key=lambda x: abs(obs["seq"] - x * p.source.fps))
            cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tofile(str(d / f"{x:g}.jpg"))

    p.on_observation = on_obs
    t0 = time.time()
    p.run_until_end()
    wall = time.time() - t0
    for x in pending:
        shown[x] = dict(prev)

    rows, errs, ious = [], [], []
    region = None
    for x in times:
        s = shown.get(x, {})
        truth, src, tiou = None, None, None
        mfile = mask_dir / f"{x:g}.json" if mask_dir else None
        pfile = mask_dir / f"{x:g}.png" if mask_dir else None   # painted mask: non-zero = foam
        if mfile is not None and (mfile.exists() or pfile.exists()) and fc_cfg and s.get("shape") is not None:
            region = region if region is not None else region_mask(s["shape"], fc_cfg["polygon"],
                                                                   fc_cfg.get("exclude", ()))
            if mfile.exists():
                gt = labelme_mask(mfile, s["shape"])
            else:
                gt = cv2.imdecode(np.fromfile(str(pfile), np.uint8), cv2.IMREAD_GRAYSCALE) > 0
                if gt.shape != s["shape"][:2]:
                    gt = cv2.resize(gt.astype(np.uint8), (s["shape"][1], s["shape"][0]),
                                    interpolation=cv2.INTER_NEAREST) > 0
            truth, src = coverage_pct(gt, region), "mask"
            if s.get("mask") is not None:
                tiou = iou(s["mask"], gt, region)
                if args.save_masks:   # system mask at a hand-labelled time, for side-by-side figures
                    d = out / "masks" / cid
                    d.mkdir(parents=True, exist_ok=True)
                    cv2.imencode(".png", (s["mask"] > 0).astype(np.uint8) * 255)[1].tofile(str(d / f"{x:g}.png"))
        elif x in {float(k) for k in labels.get("foam_pct", {}).get("at", {})}:
            truth = float({float(k): v for k, v in labels["foam_pct"]["at"].items()}[x])
            src = labels["foam_pct"].get("source", "?")
        pred = s.get("pct")
        err = None if pred is None or truth is None else abs(pred - truth)
        if err is not None:
            errs.append(err)
        if tiou is not None:
            ious.append(tiou)
        rows.append({"t": x, "truth": truth, "pred": None if pred is None else round(pred, 1),
                     "abs_err": None if err is None else round(err, 1), "iou": tiou, "label": src})

    res = {"id": cid, "method": (fc_cfg or {}).get("method"), "rows": rows,
           "foam_mae": round(mean(errs), 1) if errs else None, "foam_max_err": round(max(errs), 1) if errs else None,
           "foam_iou": mean(ious) if ious else None,
           "labels": sorted({r["label"] for r in rows if r["label"]}),
           "frames": p.frames_processed, "frames_analysed": p.frames_analysed,
           "analyzer_ms_p50": {k: round(percentile(list(v), 50) or 0, 1) for k, v in p._analyzer_ms.items()},
           "wall_s": round(wall, 1)}
    if "overflow" in clip.get("analyzers", {}):
        pred = [t for e, t in p.emitted if e == "overflow"]
        res["overflow"] = {**match_events(pred, labels.get("overflow", []), args.tol), "pred_s": pred}
    if args.model:
        obj = [t for e, t in p.emitted if e == "foreign_object"]
        res["foreign_object"] = {"events": len(obj), "expected": labels.get("foreign_objects"), "at_s": obj}
    return res


def fmt(v, nd=1):
    return "–" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default=str(ROOT / "testset" / "manifest.yaml"))
    ap.add_argument("--split", default="test", choices=["test"])
    ap.add_argument("--only", nargs="*", help="clip ids to run (default: all)")
    ap.add_argument("--analyze-fps", type=float, default=None, help="analyzers rate; None = every frame")
    ap.add_argument("--detect-fps", type=float, default=None, help="object detector rate; None = every frame")
    ap.add_argument("--warmup", type=int, default=10, help="frames always analysed at the start")
    ap.add_argument("--smooth-tau", type=float, default=None,
                    help="override foam_coverage smooth_tau_s (seconds) on every clip")
    ap.add_argument("--surface-refine", action=argparse.BooleanOptionalAction, default=None,
                    help="override foam_coverage surface_refine on every clip")
    ap.add_argument("--model", help="object model weights; without it foreign_object is not scored")
    ap.add_argument("--conf", type=float, default=0.20)
    ap.add_argument("--tol", type=float, default=2.0, help="event time tolerance (s)")
    ap.add_argument("--export-frames", action="store_true", help="save the label-time frames to testset/frames/")
    ap.add_argument("--save-masks", action="store_true", help="save the system foam mask at hand-labelled times")
    ap.add_argument("--out", default=str(ROOT / "output" / "eval"))
    args = ap.parse_args()

    man = yaml.safe_load(Path(args.manifest).read_text(encoding="utf-8"))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    clips = [c for c in man[args.split] if not args.only or c["id"] in args.only]
    results = []
    for c in clips:
        r = evaluate(c, args, out)
        results.append(r)
        print(f"{r['id']:<22} {fmt(r['method']):<9} MAE {fmt(r['foam_mae']):>5}  max {fmt(r['foam_max_err']):>5}  "
              f"IoU {fmt(r['foam_iou'], 2):>4}  analysed {r['frames_analysed']}/{r['frames']}"
              + (f"  objects {r['foreign_object']['events']}/{r['foreign_object']['expected']}" if args.model else ""),
              flush=True)

    maes = [r["foam_mae"] for r in results if r["foam_mae"] is not None]
    summary = {"manifest": str(Path(args.manifest).relative_to(ROOT)) if Path(args.manifest).is_relative_to(ROOT)
               else args.manifest, "frozen": str(man.get("frozen")), "split": args.split,
               "analyze_fps": args.analyze_fps, "detect_fps": args.detect_fps, "smooth_tau_s": args.smooth_tau,
               "surface_refine": args.surface_refine,
               "model": args.model, "conf": args.conf if args.model else None,
               "foam_mae_mean": round(mean(maes), 1) if maes else None, "clips": results}
    (out / "ket_qua.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    L = [f"# Kết quả trên tập test ({args.split}, khóa {man.get('frozen')})", "",
         f"- analyze_fps: {args.analyze_fps or 'mọi khung'}; detect_fps: {args.detect_fps or 'mọi khung'}; "
         f"smooth_tau_s: {args.smooth_tau or 'theo manifest'}; "
         f"surface_refine: {args.surface_refine if args.surface_refine is not None else 'theo manifest'}; "
         f"model vật lạ: {args.model or 'không chạy'}",
         f"- MAE bọt trung bình: **{fmt(summary['foam_mae_mean'])} điểm %** trên {len(maes)} clip", "",
         "| Clip | Cách đo | MAE | Sai lớn nhất | IoU | Nhãn | Khung phân tích"
         + (" | Vật lạ (sự kiện/đúng)" if args.model else "") + " |",
         "|---|---|---|---|---|---|---" + ("|---" if args.model else "") + "|"]
    for r in results:
        L.append(f"| {r['id']} | {fmt(r['method'])} | {fmt(r['foam_mae'])} | {fmt(r['foam_max_err'])} | "
                 f"{fmt(r['foam_iou'], 2)} | {', '.join(r['labels']) or '–'} | {r['frames_analysed']}/{r['frames']}"
                 + (f" | {r['foreign_object']['events']}/{r['foreign_object']['expected']}" if args.model else "")
                 + " |")
    L += ["", "Nhãn `claude_eye` là ước lượng bằng mắt, chưa phải nhãn chuẩn; `mask` là vùng bọt gán bằng labelme."]
    (out / "ket_qua.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"mean foam MAE {fmt(summary['foam_mae_mean'])}  ->  {out / 'ket_qua.md'}")


if __name__ == "__main__":
    main()
