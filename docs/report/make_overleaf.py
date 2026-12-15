"""Packs the CV chapter for the team's Overleaf project: docs/report/cv_overleaf.zip.

    python docs/report/make_overleaf.py

Everything sits in a folder cv/ so nothing clashes with the other chapters: the chapter, its figures and its
bibliography, with every citation key prefixed by ``cv-`` (``orb`` becomes ``cv-orb``). main.tex at the top compiles
the chapter alone, to check the upload; cv/HOW_TO_MERGE.txt says what to copy into the team's main file.
"""
import re
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "cv_overleaf.zip"

PREAMBLE = r"""\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{array}
\usepackage{amsmath}
\usepackage{float}
\usepackage{caption}
\usepackage{tikz}
\usetikzlibrary{arrows.meta,positioning}
\usepackage{url}
\usepackage[hidelinks]{hyperref}
\graphicspath{{cv/figures/}}"""

MAIN = r"""% Compiles the CV chapter alone, to check the upload (Overleaf: set this file as the main document once).
\documentclass[12pt,a4paper]{report}
\usepackage[margin=2.5cm]{geometry}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
PREAMBLE
\begin{document}
\input{cv/cv_chapter}
\bibliographystyle{plain}
\bibliography{cv/cv_refs}
\end{document}
""".replace("PREAMBLE", PREAMBLE)

HOW = r"""How to put the CV chapter into the team report (Overleaf)
=========================================================

1. Upload cv_overleaf.zip to the project (New file > Upload, or unzip and drag the cv folder in).
   Keep the folder name cv/. main.tex at the top only checks that the chapter compiles alone; delete it afterwards
   if the project already has a main file.

2. In the team's main file, before \begin{document}, add what is not there yet:

PREAMBLE

   If the project already sets \graphicspath, add {cv/figures/} inside it instead of a second \graphicspath.
   Packages already loaded need not be loaded twice; hyperref should stay the last package.

3. Where the chapter goes:

\input{cv/cv_chapter}

4. Bibliography. Every key of this chapter starts with cv- so it cannot clash with the others.
   - With BibTeX and \bibliography{...}: add the file, e.g. \bibliography{refs,cv/cv_refs}.
   - With biblatex: \addbibresource{cv/cv_refs.bib}.

5. Labels all start with cv- (ch:cv, sec:cv-..., fig:cv-..., tab:cv-..., eq:cv-...). The chapter needs the
   report or book class (it uses \chapter). Compile with pdfLaTeX; the chapter is in English.
""".replace("PREAMBLE", PREAMBLE)


def main():
    tex = (HERE / "cv_chapter.tex").read_text(encoding="utf-8")
    bib = (HERE / "cv_refs.bib").read_text(encoding="utf-8")
    keys = re.findall(r"^@\w+\{([^,\s]+)", bib, re.M)
    for k in keys:
        bib = re.sub(r"^(@\w+\{)%s," % re.escape(k), r"\g<1>cv-%s," % k, bib, flags=re.M)

    def prefix(m):
        return m.group(1) + ",".join("cv-" + k.strip() for k in m.group(2).split(",")) + "}"
    tex, n = re.subn(r"(\\cite(?:\[[^\]]*\])?\{)([^}]*)\}", prefix, tex)
    used = set(re.findall(r"cv-([\w-]+)", " ".join(re.findall(r"\\cite(?:\[[^\]]*\])?\{[^}]*\}", tex))))
    assert used <= set(keys), used - set(keys)
    figures = sorted(set(re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex)))
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("main.tex", MAIN)
        z.writestr("cv/cv_chapter.tex", tex)
        z.writestr("cv/cv_refs.bib", bib)
        z.writestr("cv/HOW_TO_MERGE.txt", HOW)
        for f in figures:
            z.write(HERE / "figures" / f, f"cv/figures/{f}")
    print(f"{OUT.name}: {len(figures)} figures, {n} citations, {len(keys)} references")


if __name__ == "__main__":
    main()
