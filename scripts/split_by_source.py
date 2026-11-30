"""Split an image dataset into train / val / test BY SOURCE (original photo or video), never by image.

    python scripts/split_by_source.py D:/datasets/tank/images --test 0.15 --val 0.1 --out D:/datasets/tank/splits
    python scripts/split_by_source.py IMAGES --groups-csv sources.csv ...   # file,group when names do not tell

Writes train.txt / val.txt / test.txt (absolute image paths, one per line: Ultralytics YOLO accepts them as
``train: <path>/train.txt`` in the data yaml), groups.csv (image -> source) and dropped.txt (augmented copies
of test/val sources, left out on purpose). The split of a source depends only on a hash of its name, so adding
images later never moves an existing source to the other side. Rules and naming: testset/README.md.
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aiot.testset import leaks, split_files  # noqa: E402

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", help="folder with the images (searched recursively)")
    ap.add_argument("--test", type=float, default=0.15, help="share of SOURCES in test")
    ap.add_argument("--val", type=float, default=0.10, help="share of SOURCES in val")
    ap.add_argument("--seed", default="hk261", help="keep it fixed, or the split changes")
    ap.add_argument("--groups-csv", help="CSV with columns file,group (overrides the name rules)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    files = sorted(p for p in Path(a.images).rglob("*") if p.suffix.lower() in EXTS)
    if not files:
        sys.exit(f"no images under {a.images}")
    by_name = {p.name: p for p in files}
    if len(by_name) != len(files):
        sys.exit("two images share a file name in different folders; rename them or split each folder")
    groups = None
    if a.groups_csv:
        with open(a.groups_csv, encoding="utf-8") as f:
            groups = {row["file"]: row["group"] for row in csv.DictReader(f)}
    s = split_files(by_name, a.test, a.val, a.seed, groups)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for k in ("train", "val", "test", "dropped"):
        (out / f"{k}.txt").write_text("".join(f"{by_name[n].resolve().as_posix()}\n" for n in s[k]),
                                      encoding="utf-8")
    with open(out / "groups.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "group", "split"])
        where = {n: k for k in ("train", "val", "test", "dropped") for n in s[k]}
        for n, g in s["groups"].items():
            w.writerow([n, g, where[n]])

    src = {k: len({s["groups"][n] for n in s[k]}) for k in ("train", "val", "test")}
    print(f"{len(files)} images, {len(set(s['groups'].values()))} sources")
    for k in ("train", "val", "test"):
        print(f"  {k:<5} {len(s[k]):>6} images  {src[k]:>5} sources")
    print(f"  dropped {len(s['dropped'])} augmented / duplicate copies of val/test sources")
    biggest = Counter(s["groups"].values()).most_common(3)
    print(f"  biggest sources: {biggest}  (one huge group = names not parsed: use --groups-csv)")
    bad = leaks(s["train"], s["test"]) + leaks(s["train"], s["val"]) if not groups else []
    if bad:
        sys.exit(f"LEAK: sources on both sides: {bad[:10]}")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
