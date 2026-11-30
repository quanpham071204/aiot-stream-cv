"""Fixed test set: split by source, no augmented image in test, labels, metrics, eval script end to end."""
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from aiot.analyzers.foam import FoamCoverage
from aiot.testset import (
    coverage_pct,
    iou,
    labelme_mask,
    leaks,
    match_events,
    region_mask,
    source_key,
    split_files,
    split_of,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("name, key, aug", [
    ("IMG_12_jpg.rf.ab12cd.jpg", "img_12", False),     # Roboflow export copy
    ("tank3_f0012.jpg", "tank3", False),                # frame cut from a video
    ("tank3_frame7_aug2.png", "tank3", True),
    ("bottle-flip.jpg", "bottle", True),
    ("clip5_t4.5s.jpg", "clip5", False),
    ("IMG_2041.jpg", "img_2041", False),                # a bare number is a different photo, not a frame
])
def test_source_key(name, key, aug):
    assert source_key(name) == (key, aug)


def test_split_by_source_never_leaks_and_drops_augmented_test_copies():
    names = [f"vid{v}_f{i:04d}.jpg" for v in range(40) for i in range(5)]
    names += [f"vid{v}_f0000_aug{k}.jpg" for v in range(40) for k in range(2)]
    names += [f"IMG_{p}_jpg.rf.{h}.jpg" for p in range(30) for h in ("aa11", "bb22", "cc33")]
    s = split_files(names, test_ratio=0.2, val_ratio=0.1)
    assert not leaks(s["train"], s["test"]) and not leaks(s["train"], s["val"])
    assert s["test"] and all(not source_key(n)[1] for n in s["test"] + s["val"])   # no augmented image
    tested = {source_key(n)[0] for n in s["test"]}
    assert all(source_key(n)[0] in tested | {source_key(m)[0] for m in s["val"]} for n in s["dropped"])
    # one copy per Roboflow photo in test
    rf = [n for n in s["test"] if ".rf." in n]
    assert len(rf) == len({source_key(n)[0] for n in rf})
    assert sorted(s["train"] + s["val"] + s["test"] + s["dropped"]) == sorted(names)


def test_split_is_stable_when_new_sources_arrive():
    old = split_files([f"v{i}_f1.jpg" for i in range(50)], 0.2)
    new = split_files([f"v{i}_f1.jpg" for i in range(80)], 0.2)
    assert set(old["test"]) <= set(new["test"]) and split_of("v3", 0.2) == split_of("v3", 0.2)
    with pytest.raises(ValueError):
        split_of("x", 0.6, 0.5)


def test_groups_override_for_names_that_do_not_tell_the_source():
    s = split_files(["a.jpg", "b.jpg"], 0.5, groups={"a.jpg": "same", "b.jpg": "same"})
    assert s["groups"] == {"a.jpg": "same", "b.jpg": "same"}
    assert len(s["train"]) == 2 or len(s["test"]) + len(s["dropped"]) == 2


def test_masks_coverage_iou_and_events(tmp_path):
    region = region_mask((100, 200), [[0, 0], [200, 0], [200, 100], [0, 100]], exclude=[[150, 0, 200, 100]])
    assert region.sum() == 150 * 100
    f = tmp_path / "4.5.json"
    f.write_text(json.dumps({"shapes": [{"label": "foam", "shape_type": "polygon",
                                         "points": [[0, 0], [74.5, 0], [74.5, 99], [0, 99]]},
                                        {"label": "pipe", "points": [[100, 0], [140, 0], [140, 99]]}]}))
    gt = labelme_mask(f, (100, 200))
    assert coverage_pct(gt, region) == pytest.approx(50, abs=1)
    assert iou(gt, gt, region) == 1.0 and iou(np.zeros_like(gt), np.zeros_like(gt), region) is None
    r = match_events([4.0, 9.0], [3.6], tol_s=2)
    assert (r["tp"], r["fp"], r["fn"]) == (1, 1, 0) and r["delay_s"] == pytest.approx([0.4])
    assert match_events([], [3.6], 2)["fn"] == 1


def test_smooth_tau_is_the_same_at_any_analysis_rate():
    f0, f1 = np.zeros((120, 160, 3), np.uint8), np.full((120, 160, 3), 240, np.uint8)
    out = {}
    for fps in (24, 2):
        fc = FoamCoverage(kernel_px=1, smooth_tau_s=1.0)
        fc.process(f0, 0.0)
        for i in range(1, int(fps) + 1):          # 1 s of all-white frames
            m = fc.process(f1, i / fps).measurement
        out[fps] = m["foam_coverage_pct"]
    assert out[24] == pytest.approx(out[2], abs=0.5) and out[24] == pytest.approx(100 * (1 - np.exp(-1)), abs=1)
    with pytest.raises(ValueError):
        FoamCoverage(smooth_tau_s=-1)


def test_eval_script_on_a_tiny_clip(tmp_path):
    """White foam fills the right half from 1 s; a mask label says 50 % and the eye label says so too.
    The first 10 frames (the reference) are analysed one by one (warm-up), then 2 fps."""
    clip = tmp_path / "c.mp4"
    w = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 10, (160, 120))
    for i in range(30):
        f = np.full((120, 160, 3), 40, np.uint8)
        if i >= 10:
            f[:, 80:] = 240
        w.write(f)
    w.release()
    poly = [[0, 0], [160, 0], [160, 120], [0, 120]]
    (tmp_path / "labels").mkdir()
    (tmp_path / "labels" / "2.json").write_text(json.dumps({"shapes": [
        {"label": "foam", "points": [[79.5, 0], [160, 0], [160, 120], [79.5, 120]]}]}))
    man = {"frozen": "2026-11-30", "test": [{
        "id": "tiny", "uri": str(clip),
        "analyzers": {"foam_coverage": {"method": "reference", "polygon": poly, "kernel_px": 1,
                                        "smooth_tau_s": 0}},
        "labels": {"foam_pct": {"source": "claude_eye", "at": {0.5: 0, 2.5: 50}},
                   "foam_masks": str(tmp_path / "labels"), "overflow": []}}]}
    (tmp_path / "m.yaml").write_text(yaml.safe_dump(man))
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "eval_testset.py"), "--manifest",
                        str(tmp_path / "m.yaml"), "--analyze-fps", "2", "--warmup", "10", "--out", str(tmp_path / "o")],
                       cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    res = json.loads((tmp_path / "o" / "ket_qua.json").read_text(encoding="utf-8"))["clips"][0]
    by_t = {row["t"]: row for row in res["rows"]}
    assert by_t[0.5]["truth"] == 0 and by_t[0.5]["pred"] is None     # still learning the clean tank: no value
    assert by_t[2.0]["label"] == "mask" and by_t[2.0]["truth"] == pytest.approx(50, abs=1)
    assert by_t[2.0]["iou"] > 0.9 and by_t[2.5]["abs_err"] < 2
    assert res["frames"] == 30 and res["frames_analysed"] < 30
