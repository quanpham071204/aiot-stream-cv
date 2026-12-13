"""Figures that explain each step of the pipeline, drawn with the analyzers' own code and settings.

    python docs/report/make_step_figures.py [name ...]      (from aiot-stream-cv/; names: the functions below)

Needs the clips of data/gemini and, for ``objects``, the floating-waste weights. The numbers quoted in the chapter
next to these figures are printed and kept in docs/report/logs/step_figures.json.
"""
import json
import sys
from collections import deque
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from aiot.analyzers import build_analyzers  # noqa: E402
from aiot.analyzers.foam import FoamCoverage  # noqa: E402
from aiot.analyzers.water_colour import lab_of_bgr  # noqa: E402
from aiot.pipeline import SourcePipeline  # noqa: E402
from aiot.stabilize import build_stabilizer  # noqa: E402
from aiot.testset import coverage_pct, region_mask  # noqa: E402

FIG, LOG = Path(__file__).parent / "figures", Path(__file__).parent / "logs"
BLUE, ORANGE, GREEN, INK, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#333333", "#8a8a8a"
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": GREY, "axes.linewidth": 0.6, "xtick.color": INK, "ytick.color": INK,
                     "axes.titlesize": 8, "legend.frameon": False, "legend.fontsize": 7, "lines.linewidth": 1.4})
CFG = yaml.safe_load((ROOT / "config.demo.gemini.yaml").read_text(encoding="utf-8"))
DEV = CFG["sources"]
NUM: dict = {}


def rgb(im):
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def show(ax, im, title=None, **kw):
    ax.imshow(im, **kw)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    if title:
        ax.set_title(title, loc="left")


def tint(im, mask, colour=(230, 40, 120), a=0.55):
    out = rgb(im).astype(float)
    out[mask] = (1 - a) * out[mask] + a * np.array(colour)
    return out.astype(np.uint8)


def save(fig, name, **kw):
    fig.savefig(FIG / name, dpi=200, bbox_inches="tight", pad_inches=0.03, **kw)
    plt.close(fig)
    print("wrote", name)


def frames(uri):
    cap = cv2.VideoCapture(str(ROOT / uri))
    i = 0
    while True:
        ok, f = cap.read()
        if not ok:
            return
        yield i, f
        i += 1


def replay(src, fps=None):
    """(t, stabilised frame, {analyzer: object}, measurements, events) for every analysed frame of a clip."""
    an, st = build_analyzers(src["analyzers"]), build_stabilizer(src.get("stabilize"))
    p = SourcePipeline(None, None, [], None, analyzers=an, analyze_fps=fps)
    last, n = None, 0
    for i, f in frames(src["uri"]):
        t = i / 24
        if not p._due(t, fps, last, n):
            continue
        n, last = n + 1, t
        g = st.apply(f) if st else f
        m, ev, _ = p._run_analyzers(g, t, valid=st.valid_mask(g.shape) if st else None)
        yield t, g, {a.name: a for a in an}, m, ev


def stream():
    """Delay of the frame being processed, for a consumer slower than the camera (computed, not measured)."""
    def run(limit, rate_in=24.0, rate_out=8.0, seconds=10):
        buf, t_free, out, i, dropped = deque(), 0.0, [], 0, 0
        while t_free < seconds:
            while i / rate_in <= t_free:
                buf.append(i / rate_in)
                i += 1
                while limit and len(buf) > limit:
                    buf.popleft()
                    dropped += 1
            if not buf:
                t_free = i / rate_in
                continue
            t0 = buf.popleft()
            t_free += 1 / rate_out
            out.append((t_free, t_free - t0))
        return np.array(out), dropped / i

    a, _ = run(None)
    b, drop = run(4)
    NUM["stream"] = {"unbounded_delay_at_10s": round(a[-1, 1], 2), "bounded_delay_at_10s": round(b[-1, 1], 2),
                     "dropped_share": round(drop, 2)}
    fig, ax = plt.subplots(figsize=(4.2, 1.9))
    ax.plot(*a.T, color=ORANGE)
    ax.plot(*b.T, color=BLUE)
    ax.text(5.6, 5.0, "unlimited queue", color=INK, ha="right")
    ax.text(10, 0.75, "queue of 4, oldest dropped", color=INK, ha="right")
    ax.set(xlabel="time (s)", ylabel="age of the result (s)", xlim=(0, 10.2), ylim=(0, 7))
    ax.grid(axis="y", color="#e6e6e6", lw=0.5)
    fig.tight_layout(pad=0.3)
    save(fig, "step_stream.pdf")


def stabilise(at=144):
    man = yaml.safe_load((ROOT / "testset/manifest.yaml").read_text(encoding="utf-8"))
    c = next(c for c in man["test"] if c["id"] == "g10_camera_lia")
    poly = np.array(c["analyzers"]["foam_coverage"]["polygon"], np.int32)
    st = build_stabilizer(c["stabilize"])
    track = []
    for i, f in frames(c["uri"]):
        st.update(f)
        track.append((i / 24, st.shift_px))
        if i == 0:
            f0 = f
        if i == at:
            m1 = cv2.warpPerspective(st._mask, st.h, (1280, 720), flags=cv2.INTER_NEAREST)
            k1, d1 = st._orb.detectAndCompute(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), m1)
            ms = st._bf.match(st._d0, d1)
            p0 = np.float32([st._k0[m.queryIdx].pt for m in ms])
            p1 = np.float32([k1[m.trainIdx].pt for m in ms])
            h = st.h.copy()
            err = np.linalg.norm(cv2.transform(p0[None], h[:2])[0] - p1, axis=1)
            ok, cur, back = err <= st.ransac_px, f, st.warp(f)
    s, th = np.hypot(h[0, 0], h[1, 0]), np.degrees(np.arctan2(h[1, 0], h[0, 0]))
    NUM["stabilise"] = {"frame": at, "t": at / 24, "anchor_features": len(st._k0), "matches": len(ms),
                        "within_4px": int(ok.sum()), "scale": round(float(s), 4), "rotation_deg": round(float(th), 2),
                        "tx": round(h[0, 2], 1), "ty": round(h[1, 2], 1), "lost": st.lost,
                        "max_shift_px": round(max(x[1] for x in track), 1)}
    fig, ax = plt.subplots(2, 2, figsize=(6.3, 4.1))
    show(ax[0, 0], tint(f0, st._mask == 0, (200, 60, 60), 0.4), "(a) anchor frame: features on still parts only")
    pts = np.float32([k.pt for k in st._k0])
    ax[0, 0].scatter(*pts.T, s=1.2, color=GREEN, lw=0)
    pair = np.hstack([rgb(f0), rgb(cur)])
    show(ax[0, 1], pair, "(b) matches: RANSAC inliers (blue), outliers (orange)")
    rng = np.random.default_rng(0)
    for good, col, n in ((False, ORANGE, 25), (True, BLUE, 45)):
        idx = np.flatnonzero(ok == good)
        for j in rng.choice(idx, min(n, len(idx)), replace=False):
            ax[0, 1].plot([p0[j, 0], p1[j, 0] + 1280], [p0[j, 1], p1[j, 1]], color=col, lw=0.45)
    for a, im, title, col in ((ax[1, 0], cur, "(c) raw frame: the polygon has left the water", ORANGE),
                              (ax[1, 1], back, "(d) after the inverse warp: aligned again", BLUE)):
        show(a, rgb(im), title)
        a.plot(*np.vstack([poly, poly[:1]]).T, color=col, lw=1.6)
        a.set(xlim=(0, 1280), ylim=(720, 0))
    fig.tight_layout(pad=0.3)
    save(fig, "step_stabilise.jpg", pil_kwargs={"quality": 85})


def foam_reference(at=8.5):
    for t, _g, an, m, _ in replay(DEV[0]):  # noqa: B007
        if t >= at:
            break
    fc = an["foam_coverage"]
    s = fc.surface(_g)
    hsv = cv2.cvtColor(s, cv2.COLOR_BGR2HSV).astype(int)
    area = fc._area(_g.shape)
    dv = np.where(area, hsv[:, :, 2] - fc.ref_v, 0)
    NUM["foam_reference"] = {"t": round(t, 2), "pct": m["foam_coverage"]["raw_pct"]}
    fig, ax = plt.subplots(1, 4, figsize=(6.3, 1.55))
    show(ax[0], fc.ref_v, r"(a) $V_{\rm ref}$, clean tank", cmap="gray", vmin=0, vmax=255)
    show(ax[1], rgb(s), f"(b) surface at {t:.1f} s")
    show(ax[2], dv, r"(c) $V-V_{\rm ref}$ (0 to 150)", cmap="Blues_r", vmin=0, vmax=150)
    show(ax[3], tint(s, fc.last_mask > 0), f"(d) foam: {m['foam_coverage']['raw_pct']:.1f} %")
    fig.tight_layout(pad=0.3)
    save(fig, "step_foam_reference.jpg", pil_kwargs={"quality": 88})


def _refine_parts(fc, g):
    """The quantities _refine_surface() computes inside, for display."""
    s = fc.surface(g)
    hsv = cv2.cvtColor(s, cv2.COLOR_BGR2HSV)
    area = fc._area(g.shape)
    area = np.ones(s.shape[:2], bool) if area is None else area
    light = cv2.cvtColor(s, cv2.COLOR_BGR2LAB)[:, :, 0]
    _, near = cv2.distanceTransformWithLabels((~area).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    light = light[area][near - 1]
    detail, resp = cv2.GaussianBlur(light, (3, 3), 0), np.zeros_like(light)
    for k in fc.VEIN_SCALES:
        op = cv2.morphologyEx(detail, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        resp = np.maximum(resp, cv2.min(cv2.subtract(detail, op), cv2.subtract(light, op)))
    x = light[area].astype(float)
    thr, _ = cv2.threshold(light[area], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    hi = x > thr
    w, gap = hi.mean(), x[hi].mean() - x[~hi].mean()
    return s, hsv, area, x, resp, thr, gap, w * (1 - w) * gap * gap / x.var()


def foam_refine(at=3.0):
    for t, g, an, m, _ in replay(DEV[2]):  # noqa: B007
        if t >= at:
            break
    fc = an["foam_coverage"]
    s, hsv, area, x, resp, thr, gap, eta = _refine_parts(fc, g)
    plain = {**DEV[2]["analyzers"]["foam_coverage"], "surface_refine": False}
    before = FoamCoverage(**plain)
    before.valid_mask = fc.valid_mask
    p0, p1 = before.coverage(g), m["foam_coverage"]["raw_pct"]
    NUM["foam_refine"] = {"t": round(t, 2), "before_pct": round(p0, 1), "after_pct": p1, "otsu": float(thr),
                          "mode_gap": round(gap, 1), "eta": round(eta, 2)}
    new, old = (fc.last_mask > 0) & area, (before.last_mask > 0) & area
    NUM["foam_refine"].update(added_points=round(100 * float((new & ~old).sum() / area.sum()), 1),
                              removed_points=round(100 * float((old & ~new).sum() / area.sum()), 1))
    grey = np.where(area[..., None], s, 235)
    fig = plt.figure(figsize=(6.3, 3.8))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 0.95])
    show(fig.add_subplot(gs[0, 0]), rgb(grey.astype(np.uint8)), f"(a) tank surface at {t:.1f} s")
    show(fig.add_subplot(gs[0, 1]), tint(grey.astype(np.uint8), (before.last_mask > 0) & area),
         f"(b) colour rules only: {p0:.1f} %")
    show(fig.add_subplot(gs[0, 2]), tint(grey.astype(np.uint8), (fc.last_mask > 0) & area),
         f"(c) after refinement: {p1:.1f} %")
    show(fig.add_subplot(gs[1, 0]), np.where(area, resp, 0), "(d) top-hat response (0 to 100)", cmap="Blues_r",
         vmin=0, vmax=100)
    ax = fig.add_subplot(gs[1, 1:])
    bins = np.arange(0, 257, 4)
    ax.hist(x[x <= thr], bins, color=BLUE)
    ax.hist(x[x > thr], bins, color=ORANGE)
    ax.axvline(thr, color=INK, lw=0.9)
    top = ax.get_ylim()[1]
    ax.set_ylim(0, top * 1.5)
    ax.text(thr + 3, top * 1.38, f"Otsu threshold {thr:.0f}", color=INK)
    for v, name in ((x[x <= thr].mean(), "dark mode: water"), (x[x > thr].mean(), "bright mode: foam")):
        ax.plot([v], [top * 0.03], "^", color="white", mec=INK, ms=5)
        ax.text(v, top * 1.05, f"{name}\nmean {v:.0f}", ha="center", va="bottom", color=INK)
    ax.set(xlabel="lightness $L$ (0 to 255)", ylabel="pixels", xlim=(0, 255), yticks=[])
    ax.set_title(f"(e) two modes {gap:.0f} levels apart, separability {eta:.2f}", loc="left")
    fig.tight_layout(pad=0.3)
    fig.subplots_adjust(hspace=0.22)
    save(fig, "step_foam_refine.jpg", pil_kwargs={"quality": 88})


def colour(at=7.0):
    meds = []
    for j, src in enumerate(DEV):
        for t, g, an, m, _ in replay(src):  # noqa: B007
            if t >= at:
                break
        wc = an["water_colour"]
        meds.append(m["water_colour"])
        if j == 0:
            keep = (g, wc, cv2.cvtColor(g, cv2.COLOR_BGR2RGB))
            water, _ = wc.masks(g.shape)
            if wc.valid_mask is not None:
                water = water & wc.valid_mask
            foam = wc.foam_mask
            samp = np.zeros_like(water)
            samp[::4, ::4] = True
            cand = water & ~foam & samp
            L = lab_of_bgr(g[cand].astype(np.float32))[:, 0]
            lo, hi = np.quantile(L, [0.03, 0.4])
            counts = [int(water.sum()), int((water & ~foam).sum()), int(cand.sum()), int(wc.last_water.sum())]
    NUM["colour"] = {"t": at, "pixels_water_nofoam_sampled_kept": counts, "L_cuts": [round(float(lo), 1),
                     round(float(hi), 1)], "dev": [{k: m[k] for k in ("colour", "lab", "chroma", "hue_deg")}
                                                       for m in meds]}
    g, wc, im = keep
    fig, ax = plt.subplots(1, 3, figsize=(6.3, 1.95), gridspec_kw={"width_ratios": [1.5, 1.1, 1.1]})
    near = cv2.dilate(wc.last_water.astype(np.uint8), np.ones((4, 4), np.uint8)) > 0
    out = im.astype(float)
    out[~near] = 0.35 * out[~near] + 0.65 * 255
    out[near] = 0.35 * out[near] + 0.65 * np.array([42, 120, 214])
    show(ax[0], out.astype(np.uint8), "(a) pixels used (blue)")
    b = np.arange(0, 100, 2)
    sel = (L >= lo) & (L <= hi)
    ax[1].hist(L[~sel], b, color="#c9c9c9")
    ax[1].hist(L[sel], b, color=BLUE)
    ax[1].set(xlabel="$L^*$ of the candidates", yticks=[])
    ax[1].set_title("(b) 3rd to 40th percentile", loc="left")
    a = ax[2]
    for ang in (45, 100, 200, 300):
        r = np.radians(ang)
        a.plot([7 * np.cos(r), 18 * np.cos(r)], [7 * np.sin(r), 18 * np.sin(r)], color=GREY, lw=0.6)
    a.add_patch(plt.Circle((0, 0), 7, fc="#eeeeee", ec=GREY, lw=0.6))
    for ang, name in ((56, "brown"), (150, "green"), (250, "blue"), (352, "red")):
        r = np.radians(ang)
        a.text(14.2 * np.cos(r), 14.2 * np.sin(r), name, ha="center", va="center", color=INK, fontsize=7)
    a.text(0, -4.3, "grey", ha="center", va="center", color=INK, fontsize=7)
    off = {0: (6, -2), 1: (5, -7), 2: (-2, 5), 3: (-9, -2)}
    for j, m in enumerate(meds):
        a.plot(m["lab"][1], m["lab"][2], "o", color=ORANGE, mec="white", ms=5, mew=0.7)
        a.annotate(str(j + 1), (m["lab"][1], m["lab"][2]), textcoords="offset points", xytext=off[j], fontsize=7)
    a.set(xlim=(-18, 18), ylim=(-18, 18), aspect="equal", xlabel="$a^*$", ylabel="$b^*$", xticks=[-15, 0, 15],
          yticks=[-15, 0, 15])
    a.set_title("(c) dev clips 1 to 4", loc="left")
    fig.tight_layout(pad=0.3)
    save(fig, "step_colour.jpg", pil_kwargs={"quality": 90})


def overflow():
    runs = {}
    for j, src in enumerate(DEV, 1):
        for fps in (None, 2):
            ts, rs, ev, crops = [], [], [], {}
            for t, g, an, m, e in replay(src, fps):
                if m["overflow"]["status"] != "ok":
                    continue
                ts.append(t)
                rs.append(100 * m["overflow"]["changed_ratio"])
                ev += [t for n, _ in e if n == "overflow"]
                if j == 3 and fps is None:
                    for want in (2.0, 4.4, 5.0, 6.4):
                        if want not in crops and t >= want - 1e-6:
                            o = an["overflow"]
                            ch = (np.abs(o._gray(g) - o.reference) > o.diff_thresh) & o._mask.astype(bool)
                            crops[want] = (tint(g, ch, (235, 104, 52), 0.6), rs[-1])
            runs[j, fps] = (ts, rs, ev)
            if crops:
                cuts, poly = crops, an["overflow"].polygon
    NUM["overflow"] = {f"clip{j}@{f or 'all'}": {"events": [round(x, 2) for x in v[2]],
                                                  "max_ratio": round(max(v[1]), 1)}
                       for (j, f), v in runs.items()}
    fig = plt.figure(figsize=(6.3, 3.7))
    top, bot = fig.subfigures(2, 1, height_ratios=[1, 1.15])
    ax = top.subplots(1, 4)
    for a, (want, (im, r)) in zip(ax, cuts.items(), strict=True):
        show(a, im, f"{want:.1f} s: {r:.0f} % changed")
        a.plot(*np.vstack([poly, poly[:1]]).T, color=BLUE, lw=1.2)
        a.set(xlim=(820, 1090), ylim=(660, 410))
    top.subplots_adjust(left=0.01, right=0.99, top=0.88, bottom=0.02, wspace=0.05)
    ax = bot.subplots(1, 4, sharey=True)
    for j, a in enumerate(ax, 1):
        a.axhspan(5, 15, color="#eeeeee", lw=0)
        a.plot(runs[j, None][0], runs[j, None][1], color=BLUE)
        a.plot(runs[j, 2][0], runs[j, 2][1], "o", color=ORANGE, ms=2.6)
        for f, col in ((None, BLUE), (2, ORANGE)):
            for x in runs[j, f][2]:
                a.axvline(x, color=col, lw=1, ls="--")
        a.set(xlim=(0, 10), ylim=(-2, 100), xlabel="time (s)", xticks=[0, 5, 10])
        a.set_title(f"clip {j}", loc="left")
    ax[0].set_ylabel("zone changed (%)")
    ax[3].plot([], [], color=BLUE, label="every frame")
    ax[3].plot([], [], "o", color=ORANGE, ms=2.6, label="2 frames/s")
    ax[3].plot([], [], "--", color=GREY, lw=1, label="alarm")
    ax[3].fill_between([], [], [], color="#eeeeee", label="5 to 15 % band")
    ax[3].legend(loc="upper right")
    bot.subplots_adjust(left=0.08, right=0.99, top=0.88, bottom=0.21, wspace=0.12)
    save(fig, "step_overflow.jpg", pil_kwargs={"quality": 90})


def testset():
    man = yaml.safe_load((ROOT / "testset/manifest.yaml").read_text(encoding="utf-8"))["test"]
    names = ["foam spreads", "sun glare", "grey foam", "thick yellow foam", "cream foam", "camera pans", "overcast",
             "no foam"]
    fig, ax = plt.subplots(2, 4, figsize=(6.3, 2.9), sharex=True, sharey=True)
    for a, c, name in zip(ax.flat, man, names, strict=True):
        src = {**c, "analyzers": {"foam_coverage": c["analyzers"]["foam_coverage"]}}
        for fps, sty in ((None, {"color": BLUE}), (2, {"color": ORANGE, "marker": "o", "ms": 2.6, "ls": "none"})):
            pts = [(t, m["foam_coverage"]["foam_coverage_pct"]) for t, _, _, m, _ in replay(src, fps)
                   if m["foam_coverage"]["status"] == "ok"]
            a.plot(*zip(*pts, strict=True), **sty)
        at = {float(k): v for k, v in c["labels"]["foam_pct"]["at"].items()}
        a.plot(list(at), list(at.values()), "s", mfc="white", mec=INK, ms=3.6, mew=0.8)
        png = ROOT / "testset/labels" / c["id"] / "6.5.png"
        if png.exists():
            fc = c["analyzers"]["foam_coverage"]
            gt = cv2.imdecode(np.fromfile(str(png), np.uint8), cv2.IMREAD_GRAYSCALE) > 0
            a.plot([6.5], [coverage_pct(gt, region_mask(gt.shape, fc["polygon"], fc.get("exclude", ())))], "D",
                   color=GREEN, mec="white", ms=6, mew=0.7)
        a.set_title(f"{c['id'].split('_')[0][1:].lstrip('0')}: {name}", loc="left")
        a.set(xlim=(0, 10.2), ylim=(0, 92), xticks=[0, 5, 10])
        a.grid(axis="y", color="#ececec", lw=0.5)
    for a in ax[1]:
        a.set_xlabel("time (s)")
    for a in ax[:, 0]:
        a.set_ylabel("foam (%)")
    h = [plt.Line2D([], [], color=BLUE), plt.Line2D([], [], color=ORANGE, marker="o", ms=3, ls=""),
         plt.Line2D([], [], marker="s", mfc="white", mec=INK, ms=4, ls=""),
         plt.Line2D([], [], marker="D", color=GREEN, mec="white", ms=6, ls="")]
    fig.legend(h, ["system, every frame", "system, 2 frames/s", "visual label", "hand-painted mask"], ncol=4,
               loc="lower center")
    fig.tight_layout(pad=0.3, rect=(0, 0.07, 1, 1))
    save(fig, "testset_foam.pdf")


def rate():
    """Foam error: logs/foam_rate.json; alarm times: logs/step_figures.json ('overflow_rate')."""
    d = json.loads((LOG / "foam_rate.json").read_text(encoding="utf-8"))
    al = {}
    for j in (1, 3):
        for fps in (None, 2, 1):
            al[f"clip{j}@{fps or 'all'}"] = [round(t, 2) for t, _, _, _, e in replay(
                {**DEV[j - 1], "analyzers": {"overflow": DEV[j - 1]["analyzers"]["overflow"]}}, fps)
                for n, _ in e if n == "overflow"]
            three = {**DEV[j - 1]["analyzers"]["overflow"], "confirm_s": None}
            al[f"clip{j}@{fps or 'all'} 3 frames"] = [round(t, 2) for t, _, _, _, e in replay(
                {**DEV[j - 1], "analyzers": {"overflow": three}}, fps) for n, _ in e if n == "overflow"]
    NUM["overflow_rate"] = al
    ticks = ["every\nframe", "2 per s", "1 per s"]
    fig, ax = plt.subplots(1, 3, figsize=(6.3, 2.0), gridspec_kw={"width_ratios": [1.2, 1, 1]})
    x = np.arange(3)
    for k, col, lab, up in (("per_frame", ORANGE, "fixed weight per frame", 0.45),
                            ("per_second", BLUE, "weight from elapsed time", -0.95)):
        ax[0].plot(x, d[k], "o-", color=col, ms=4, label=lab)
        for i, v in enumerate(d[k]):
            if i or k == "per_second":
                ax[0].text(i, v + up, f"{v:.1f}", ha="center", color=INK, fontsize=7)
    ax[0].set(ylabel="foam MAE (points)", ylim=(0, 9.5), xticks=x, xticklabels=ticks, xlim=(-0.3, 2.3))
    ax[0].legend(loc="lower left")
    ax[0].set_title("(a) foam, 8 test clips", loc="left")
    for a, j, pan in ((ax[1], 1, "b"), (ax[2], 3, "c")):
        for suf, col, lab, up in ((" 3 frames", ORANGE, "3 frames", 0.3), ("", BLUE, "3 frames or 0.25 s", -0.75)):
            v = [al[f"clip{j}@{k}{suf}"][0] for k in ("all", 2, 1)]
            a.plot(x, v, "o-", color=col, ms=4, label=lab)
            for i, y in enumerate(v):
                if i or not suf:
                    a.text(i, y + up, f"{y:.2f}", ha="center", color=INK, fontsize=7)
        a.set(ylim=(0, 9), xticks=x, xticklabels=ticks, xlim=(-0.3, 2.35))
        a.set_title(f"({pan}) overflow alarm, clip {j}", loc="left")
        a.legend(loc="lower left")
    ax[1].set_ylabel("alarm time (s)")
    fig.tight_layout(pad=0.4)
    save(fig, "analysis_rate.pdf")


def objects():
    from aiot.rules import ZoneIntrusionRule
    from aiot.vision import Tracker
    src, mod = DEV[3], CFG["model"]
    z = src["zones"][0]
    rules = [ZoneIntrusionRule(z["id"], z["polygon"], z["min_dwell_s"], z["lost_timeout_s"], None, z["event_type"], fm,
                               z["foam_below_conf"]) for fm in (None, z["foam_max"])]
    trk = Tracker(str(ROOT / mod["weights"]), None, mod["conf"], mod["imgsz"], None)
    got = {}
    for t, g, an, _, _ in replay(src):
        tracks = trk.update(g)
        mask = an["foam_coverage"].frame_mask(g.shape)
        for k, r in enumerate(rules):
            for e in r.update(tracks, t, mask):
                x0, y0, x1, y1 = e["bbox"]
                dx, dy = (x1 - x0) / 4, (y1 - y0) / 4
                core = mask[int(y0 + dy):int(y1 - dy), int(x0 + dx):int(x1 - dx)]
                got.setdefault(e["track_id"], {"t": round(t, 2), "conf": e["confidence"], "bbox": e["bbox"],
                                               "foam_in_centre": round(float(core.mean()), 2), "img": g.copy(),
                                               "kept": False})
                if k == 1:
                    got[e["track_id"]]["kept"] = True
    NUM["objects"] = {str(k): {a: b for a, b in v.items() if a != "img"} for k, v in got.items()}
    fig, ax = plt.subplots(1, len(got), figsize=(6.3, 1.75))
    for a, (tid, v) in zip(ax, got.items(), strict=True):
        x0, y0, x1, y1 = v["bbox"]
        cx, cy, h = (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0) * 0.85
        show(a, rgb(v["img"]), f"track {tid}, {v['t']:.1f} s\n{'event' if v['kept'] else 'dropped by foam rule'}")
        a.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], color=BLUE if v["kept"] else ORANGE, lw=1.6)
        cy = min(max(cy, h), 720 - h)
        a.set(xlim=(cx - h, cx + h), ylim=(cy + h, cy - h))
        a.set_xlabel(f"conf. {v['conf']:.2f}, foam {100 * v['foam_in_centre']:.0f} %")
    fig.tight_layout(pad=0.3)
    save(fig, "step_objects.jpg", pil_kwargs={"quality": 90})


if __name__ == "__main__":
    LOG.mkdir(exist_ok=True)
    path = LOG / "step_figures.json"
    NUM.update(json.loads(path.read_text(encoding="utf-8")) if path.exists() else {})
    for name in sys.argv[1:] or ("stream", "stabilise", "foam_reference", "foam_refine", "colour", "overflow",
                                 "testset",
                                 "rate", "objects"):
        globals()[name]()
    path.write_text(json.dumps(NUM, indent=1), encoding="utf-8")
    print(json.dumps(NUM, indent=1))
