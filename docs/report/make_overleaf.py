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

1. Unzip and upload only the folder cv/ into the team project, keeping its name. Do not upload main.tex into a
   project that already has one: main.tex only checks, in an empty project, that the chapter compiles alone.

2. In the team's main file, before \begin{document}, add what is not there yet:

PREAMBLE

   If the project already sets \graphicspath, add {cv/figures/} inside it instead of a second one, for example
   \graphicspath{{figures/}{cv/figures/}}.
   Packages already loaded need not be loaded twice; hyperref should stay the last package.

3. Where the chapter goes:

\input{cv/cv_chapter}

4. Bibliography. Every key of this chapter starts with cv- so it cannot clash with the others.
   - With BibTeX and \bibliography{...}: add the file, e.g. \bibliography{refs,cv/cv_refs}.
   - With biblatex: in the preamble, one \addbibresource line per file, e.g. \addbibresource{refs.bib} and
     \addbibresource{cv/cv_refs.bib}; compile with Biber and print with \printbibliography.

5. Labels carry cv after the colon (ch:cv, sec:cv-..., fig:cv-..., tab:cv-..., eq:cv-...), so they do not clash
   either. The chapter needs the report or book class (it uses \chapter). Compile with pdfLaTeX; it is in English.

6. Page width. The tables were laid out for A4, 12 pt, 2.5 cm margins (geometry), T1 and Latin Modern, as in main.tex.
   With the narrower text of the plain report class some tables run into the margin. If the team keeps other
   margins, tell Quan: the widths of those tables should be adjusted, not the margins of the whole report.
""".replace("PREAMBLE", PREAMBLE)


def main():
    tex = (HERE / "cv_chapter.tex").read_text(encoding="utf-8")
    bib = (HERE / "cv_refs.bib").read_text(encoding="utf-8")
    cited = {k.strip() for group in re.findall(r"\\cite(?:\[[^\]]*\])?\{([^}]*)\}", tex) for k in group.split(",")}
    entries = [e for e in re.split(r"\n(?=@)", bib.strip()) if e.startswith("@")]
    keys = [re.match(r"@\w+\{([^,\s]+)", e).group(1) for e in entries]
    kept = [e for e, k in zip(entries, keys, strict=True) if k in cited]
    bib = "\n\n".join(re.sub(r"^(@\w+\{)", r"\g<1>cv-", e) for e in kept) + "\n"
    keys = [k for k in keys if k in cited]              # an entry nobody cites is left out

    def prefix(m):
        return m.group(1) + ",".join("cv-" + k.strip() for k in m.group(2).split(",")) + "}"
    tex, n = re.subn(r"(\\cite(?:\[[^\]]*\])?\{)([^}]*)\}", prefix, tex)
    used = set(re.findall(r"cv-([\w-]+)", " ".join(re.findall(r"\\cite(?:\[[^\]]*\])?\{[^}]*\}", tex))))
    assert used == set(keys), used ^ set(keys)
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
