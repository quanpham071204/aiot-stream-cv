"""Build the report figures that are not copies of docs/demo images.

    python docs/report/make_figures.py      (from aiot-stream-cv/)

- figures/water_colour_light.pdf: 4 test clips, recorded vs warm light, and the measured water colour
  swatch under 6 lights without / with the white reference.
- copies of demo images, re-encoded smaller.
The figures of the single pipeline steps and analysis_rate.pdf come from make_step_figures.py.
"""
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from eval_water_colour import LIGHTS, relight  # noqa: E402

from aiot.analyzers.foam import FoamCoverage  # noqa: E402
from aiot.analyzers.water_colour import WaterColour, classify  # noqa: E402

FIG = Path(__file__).parent / "figures"
FIG.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 8, "font.family": "serif"})


def lab_to_rgb(lab):
    bgr = cv2.cvtColor(np.float32([[lab]]), cv2.COLOR_Lab2BGR)[0, 0]
    return np.clip(bgr[::-1], 0, 1)


def water_colour_figure():
    man = yaml.safe_load((ROOT / "testset/manifest.yaml").read_text(encoding="utf-8"))
    clips = {c["id"]: c for c in man["test"]}
    ids = ["g09_suc_khi_bot_kem", "g05_bot_lan", "g11_u_am", "g12_khong_bot"]
    lights = ["recorded", *LIGHTS]
    fig, axes = plt.subplots(len(ids), 4, figsize=(7.2, 1.45 * len(ids)),
                             gridspec_kw={"width_ratios": [1.6, 1.6, 2.2, 2.2]})
    for r, cid in enumerate(ids):
        c = clips[cid]
        fc = FoamCoverage(**c["analyzers"]["foam_coverage"])
        wc_cfg = c["analyzers"]["water_colour"]
        base = {k: v for k, v in wc_cfg.items() if k != "white_ref"}
        raw = WaterColour(**base, smooth_tau_s=0)
        bal = WaterColour(**base, smooth_tau_s=0, white_ref=wc_cfg["white_ref"])
        cap = cv2.VideoCapture(str(ROOT / c["uri"]))
        for i in range(121):
            ok, f = cap.read()
            fc.process(f, i / 24)
        mask = fc.frame_mask(f.shape)
        sw = {"raw": [], "bal": []}
        for v in lights:
            g = f if v == "recorded" else relight(f, LIGHTS[v])
            for k, m in (("raw", raw), ("bal", bal)):
                m.foam_mask = mask
                sw[k].append(m.measure(g)["lab"])
        axes[r, 0].imshow(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
        axes[r, 1].imshow(cv2.cvtColor(relight(f, LIGHTS["warm"]), cv2.COLOR_BGR2RGB))
        for col, k, title in ((2, "raw", "no white reference"), (3, "bal", "wall as white reference")):
            strip = np.array([[lab_to_rgb(x) for x in sw[k]]])
            axes[r, col].imshow(strip, aspect="auto")
            for j, x in enumerate(sw[k]):
                axes[r, col].text(j, 0, classify(*x), ha="center", va="center", fontsize=6,
                                  color="white" if x[0] < 55 else "black", rotation=90)
            if r == 0:
                axes[r, col].set_title(title, fontsize=8)
                axes[r, col].set_xticks(range(len(lights)))
                axes[r, col].set_xticklabels(lights, fontsize=6, rotation=45)
                axes[r, col].xaxis.set_ticks_position("top")
        axes[r, 0].set_ylabel(cid.split("_")[0], fontsize=8)
        if r == 0:
            axes[r, 0].set_title("recorded", fontsize=8)
            axes[r, 1].set_title("warm light (simulated)", fontsize=8)
        for a in axes[r]:
            a.set_yticks([])
            if not (r == 0 and a in (axes[r, 2], axes[r, 3])):
                a.set_xticks([])
    fig.tight_layout(pad=0.3)
    fig.savefig(FIG / "water_colour_light.pdf")
    plt.close(fig)


def copy_demo_images():
    for src, dst, width in (("5-10_bot_tong_quan.jpg", "foam_overlay.jpg", 1280),
                            ("run_py_su_kien.jpg", "pipeline_events.jpg", 1280),
                            ("5-10_vat_la_sau_loc.jpg", "foam_filter_events.jpg", 1200),
                            ("4_vat_la_so_sanh_model.jpg", "model_compare.jpg", 1600)):
        im = cv2.imdecode(np.fromfile(str(ROOT / "docs/demo" / src), np.uint8), cv2.IMREAD_COLOR)  # non-ASCII path
        if im.shape[1] > width:
            im = cv2.resize(im, (width, int(im.shape[0] * width / im.shape[1])), interpolation=cv2.INTER_AREA)
        cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tofile(str(FIG / dst))


if __name__ == "__main__":
    copy_demo_images()
    water_colour_figure()
    print(sorted(p.name for p in FIG.iterdir()))
