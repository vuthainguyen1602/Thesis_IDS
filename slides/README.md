# Slides

Five Beamer decks built from the same results as the manuscripts and the thesis.
The English decks are the conference talks. The Vietnamese conference decks are
not translations: they cover more of each paper, one message per slide in plain
language, with the statistics and caveats in the speaker notes and backup slides.
Numbers must match the manuscripts in every deck.

| Deck | Language | Length | Output PDF |
|---|---|---|---|
| `soict2026/` | English | ~9:00 of a 15-min slot (title + outline + 10 talk slides + 3 section pages + references + thank-you = 17 pages; 7 backup slides in `backup.tex`, left out) | `output/pdfs/SOICT2026_slides.pdf` |
| `soict2026_vi/` | Vietnamese | ~12:30, detailed (14 talk slides + 3 section pages + references + 6 backup = 26 pages) | `output/pdfs/SOICT2026_slides_vi.pdf` |
| `fair2026/` | English | 7 min (8 talk slides + 3 section pages + references + 5 backup = 19 pages) | `output/pdfs/FAIR2026_slides.pdf` |
| `fair2026_vi/` | Vietnamese | ~10 min, detailed (outline + 11 talk slides + 3 section pages + references + 10 backup = 28 pages) | `output/pdfs/FAIR2026_slides_vi.pdf` |
| `defense/` | Vietnamese | 15 min (16 talk slides + 5 section pages + title/outline/refs/thanks + backup index + 16 backup frames for 15 questions = 43 pages) | `output/pdfs/LuanVan_BaoVe_slides.pdf` |

The SOICT 2026 **A0 poster** (portrait, 841 × 1189 mm) lives in
`soict2026_poster/`. It is a single XeLaTeX page, not a Beamer deck, so
`build_slides.sh` skips it: run `soict2026_poster/compile.sh`, which fails if the
poster spills onto a second page and writes `output/pdfs/SOICT2026_poster.pdf`
and `.pptx` (one full-bleed 200 dpi image; the organisers asked for both formats).
The two columns sit in a zero-height holder so TeX cannot break the page; the log
line `POSTER top=… colL=… colR=…` gives the real heights, and `\colheight` must
stay between the taller column and the space left under the header.
`soict2026_poster/measure.sh` prints the columns' natural heights (fixed 8 mm
gaps instead of `\vfill`), which is what to compare against `\colheight`
after changing text or font sizes.

## Building

```bash
./build_slides.sh                 # all five decks
./build_slides.sh defense         # one deck
NOTES=1 ./build_slides.sh         # also build the *_notes.pdf versions
```

Each deck also has a `compile.sh` wrapper. Requires **XeLaTeX** (fontspec, for
Vietnamese diacritics) plus the `beamer`, `beamertheme-metropolis` and
`appendixnumberbeamer` packages.

`xelatex` under `-interaction=nonstopmode` exits 0 even when it bailed out on a
real error, so the script scans each log for `! ` and checks the page count
before publishing — a collapsed build fails loudly instead of shipping a
one-page PDF.

`common/preamble.tex` holds the shared theme: 16:9, metropolis, Okabe-Ito
accents matching the manuscript TikZ colours, and a Vietnamese-capable sans
font fallback chain (TeX Gyre Heros → Helvetica Neue → Arial → TeX Gyre Termes).

## Speaker notes

Every content frame carries a `\note{}` with what to say and what to emphasise.
In `fair2026_vi` and `soict2026` each note has two parts: `\say` is a script that can be read
almost verbatim, `\ifasked` holds the detail to use only if a question comes.
`NOTES=1` builds a two-screen PDF (slide left, notes right) for presenter mode
in a PDF viewer that supports it. The plain PDF is unaffected.

## Layout guards

Two failure modes bite Beamer silently — neither raises an error, both only
show up in the rendered PDF:

- **A table wider than its column is not clipped**, it overprints the
  neighbouring column. Every `tabular` is therefore wrapped in `\fitwidth{...}`
  (see `common/preamble.tex`), which scales a box down only when it would
  otherwise overflow. Keep new tables wrapped the same way.
- **Content that overruns the text area runs into the footer**, so the frame
  number gets printed on top of the last line. After editing, check the log:
  `grep "Overfull \\\\vbox" <deck>/main.log`. A few points of overrun stay
  invisible; past ~11 pt the footer starts colliding with the last line and that
  frame needs a line or two cut. The FAIR decks are currently under that bar —
  the worst entry is ~7.2 pt on `fair2026`'s *Result 3* frame and `fair2026_vi`
  peaks at ~10.4 pt on its *Kết quả 5* frame (right column, still clear of the footer) — so treat a new entry above ~11 pt as
  something you introduced. The Vietnamese deck sits closest to the bar because
  Vietnamese sets longer than English at the same font size.

- **An image constrained only by `height` can still be wider than the text
  block** and stick out sideways. Every `\includegraphics` here passes both
  `height` and `width=\textwidth` with `keepaspectratio`.

Also note that a `tabular` leaves TeX in horizontal mode: text placed after it
without an explicit `\par` is typeset *beside* the table, not below it. And
Vietnamese offers few hyphenation points, so the preamble sets
`\emergencystretch` — without it a long run of words fails to break and
overflows the line.

## Slide numbering and backup navigation

Backup slides sit after `\appendix`, where `appendixnumberbeamer` restarts the
count, and metropolis' section page carries no footline at all, so neither
inflates the denominator: the fraction runs `1/9 … 9/9` in `fair2026`
(8 talk slides + references), `1/12 … 12/12` in `soict2026` (outline + 10 talk
slides + references) and `1/18 … 18/18` in the defense deck.
Section titles are Roman-numbered and upper-case in all decks.

`fair2026_vi` departs from this on purpose: it opens with a *Nội dung trình
bày* outline slide, its section pages are numbered and carry a footline
(`\AtBeginSection{\frame[c]{\sectionpage}}` overrides metropolis'
`[plain,noframenumbering]`), and the footer's left side names the current
section via `\secfooter`, which is set immediately *before* each `\section`
so the section page itself already shows the new name. Its fraction therefore
runs `1/16 … 16/16`.

The defense deck opens its backup section with a **clickable index** keyed by
the question a committee member is likely to ask, so the right slide is one
click away mid-answer. Each backup frame carries a `label=bk-*` and the index
reaches it with `\hyperlink`; if you add a backup slide, give it a label and a
row in that index.

## Timing

Each deck's header comment carries a per-slide timing plan. The paper decks are
built to the 7-minute slot requested; note the conference norms if the slot
changes:

- **SOICT 2025** ran oral presentations in 20-minute programme blocks
  (≈15 min talk + Q&A). To stretch a 7-minute deck, promote the backup slides
  on the gate operating curve, the model-selection bridge table and the
  measurement protocol into the main flow.
- **FAIR 2025** allowed a maximum of 15 minutes per paper plus 3–5 minutes of
  discussant comments, with the first author presenting.

## Figures

The decks pull PNGs straight from `results/` and `papers/soict2026/`, so they
stay in sync when the pipeline is re-run. Figures that may not exist yet are
wrapped in `\IfFileExists` and degrade to a labelled placeholder box instead of
failing the build.

## PowerPoint export

```bash
python3 slides/pdf2pptx.py slides/fair2026_vi/main.pdf output/pdfs/FAIR2026_slides_vi.pptx --last 17 --dpi 600   # drop the backup slides
python3 slides/pdf2pptx.py slides/soict2026/main.pdf output/pdfs/SOICT2026_slides.pptx --dpi 600   # backups already left out of main.pdf
python3 slides/defense/make_title_slide.py   # only after changing the cover
python3 slides/pdf2pptx.py slides/defense/main.pdf output/pdfs/LuanVan_BaoVe_slides.pptx --cover slides/defense/img/title_slide.png
```

`pdf2pptx.py` renders each PDF page as a full-bleed image (300 dpi by default; 600 keeps footnote-size text sharp on a full-HD or Retina screen) on a 16:9
slide (needs `pdftoppm`, `pdftohtml` from poppler and `python-pptx`). If the
deck's `main_notes.pdf` sits next to `main.pdf`, the note text of each page is
copied into the PowerPoint speaker notes, so build with `NOTES=1` first. The
slides are images, not editable text; edit the `.tex` and re-export. `--cover` swaps
slide 1 for a sharper picture: the defense deck's cover comes from the
faculty template (`slides/defense/make_title_slide.py`), and its 3840-px render
keeps the small logo text legible.
