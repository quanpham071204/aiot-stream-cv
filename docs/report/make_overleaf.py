"""Packs the CV chapter for the team's Overleaf project: docs/report/cv_overleaf.zip.

    python docs/report/make_overleaf.py

The zip has the folders of that project (chapter3/ch3_quan.tex and figures/), drafts of the shared chapters (shared/),
the references that its references.tex does not have yet, and the steps to follow.
"""

import re
import zipfile
from pathlib import Path

HERE = Path(__file__).parent
OUT = HERE / "cv_overleaf.zip"
# keys of references.tex in the Overleaf project, read on 19/12/2026
TEAM_KEYS = {"yolov8", "bytetrack", "orb", "ransac", "fairchild", "floatingwaste", "opencv", "otsu"}

HOW = """How to put the CV chapter into the team's Overleaf project (needs edit access)

1. Replace the text of chapter3/ch3_quan.tex with the file of the same name in this zip.
2. Upload the pictures of figures/ into the project's figures/ folder; answer "overwrite" for the old ones.
3. Paste references_add.tex into references.tex, before \\end{thebibliography}.
4. DRAFTS for the team, replace the files of the same name once everybody agrees: chapter1.tex, chapter2.tex,
   chapter4.tex, chapter5.tex. Look first whether somebody has written in them in the meantime.
5. front_matter.tex has the declaration, the acknowledgements and the abstract (drafts as well). Copy each part over
   the matching \\reportplaceholder block in main.tex. All four members must read the declaration.
6. Recompile. format.tex needs no change.

The label ch:quan-cv is kept, because chapter3/ch3_duy.tex refers to it.
"""


def main() -> None:
    tex = (HERE / "cv_chapter.tex").read_text(encoding="utf-8")
    shared = {f.name: f.read_text(encoding="utf-8") for f in sorted((HERE / "shared").glob("*.tex"))}
    refs = (HERE / "references_add.tex").read_text(encoding="utf-8") + "\n" + shared.pop("references_add_shared.tex")
    texts = [tex, *shared.values()]
    cited = {k.strip() for t in texts for m in re.findall(r"\\cite\{([^}]*)\}", t) for k in m.split(",")}
    added = set(re.findall(r"\\bibitem\{([^}]*)\}", refs))
    assert cited <= TEAM_KEYS | added, f"no reference for {cited - TEAM_KEYS - added}"
    assert added <= cited, f"not cited: {added - cited}"
    assert "ch:quan-cv" in tex, "ch3_duy.tex refers to this label"
    assert "arraybackslash" not in tex, "format.tex does not load the array package"
    figures = sorted(set(re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]*)\}", tex)))
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("chapter3/ch3_quan.tex", tex)
        for name, text in shared.items():
            z.writestr(name, text)
        z.writestr("references_add.tex", refs)
        z.writestr("HOW_TO_MERGE.txt", HOW)
        for name in figures:
            z.write(HERE / "figures" / name, f"figures/{name}")
    print(f"{OUT.name}: CV chapter, {len(shared)} shared files, {len(figures)} figures, {len(added)} references to add")


if __name__ == "__main__":
    main()
