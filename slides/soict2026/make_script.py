#!/usr/bin/env python3
"""Turn the speaker notes of main.tex into a printable talk script (script.tex).

Each frame with a note becomes one section: slide number, frame title, the
\\say text and, if present, the \\ifasked text. Run from this directory, then
xelatex script.tex. compile.sh does both.
"""
import re
from pathlib import Path

src = Path(__file__).with_name("main.tex").read_text(encoding="utf-8")
body = src.split("\\appendix")[0]

items = []
title_note = re.search(r"\\maketitle\s*\\note\{(.*?)\}\n", body, re.S)
items.append(("Title slide", title_note.group(1)))
for m in re.finditer(r"\\begin\{frame\}(?:\[[^\]]*\])?\{(.*?)\}\n(.*?)\\end\{frame\}", body, re.S):
    title, content = m.group(1), m.group(2)
    n = re.search(r"\\note\{(\\say.*)\}\s*$", content, re.S)
    if n:
        items.append((title, n.group(1)))

out = [r"""\documentclass[11pt]{article}
\usepackage[a4paper, margin=2cm]{geometry}
\usepackage{fontspec, xcolor, parskip}
\setmainfont{Helvetica Neue}
\newcommand{\say}{\textbf{Say:} }
\newcommand{\ifasked}{\par\smallskip\textbf{\color{gray!60!black}If asked:} }
\newcommand{\pron}[1]{{\color{gray!60!black}\itshape[#1]}}
\newcommand{\num}[1]{#1}
\pagestyle{plain}
\begin{document}
{\Large\bfseries SOICT 2026 --- talk script}\par
\small A Distributed Real-Time IDS on a Jetson Orin Nano Super Edge Cluster
using Kafka and PySpark. About 9 minutes. Section pages (I, II, III) are
clicked through without speaking.\par\normalsize\medskip
"""]
for i, (title, note) in enumerate(items, 1):
    out.append(f"\\subsection*{{{i}. {title}}}\n{note.strip()}\n")
out.append("\\end{document}\n")
Path(__file__).with_name("script.tex").write_text("".join(out), encoding="utf-8")
print(f"script.tex: {len(items)} slides")
