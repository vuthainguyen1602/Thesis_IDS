#!/bin/bash
# Convenience wrapper: build only this deck, then the printable talk script
# (output/pdfs/SOICT2026_script.pdf) from its speaker notes.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
"$HERE/../build_slides.sh" soict2026
cd "$HERE"
python3 make_script.py
xelatex -interaction=nonstopmode -halt-on-error script.tex >/dev/null
cp script.pdf ../../output/pdfs/SOICT2026_script.pdf
echo "    $(cd ../../output/pdfs && pwd)/SOICT2026_script.pdf"
