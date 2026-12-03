#!/usr/bin/env python3
"""Fill the faculty's title-slide template and render it for the Beamer deck.

The template (Silde_đầu_LVTS_11.03.2026.pptx) holds two copies of the cover,
one per defense day; the 08/12/2026 one is kept. Output:
  img/title_slide.pptx  the filled slide, editable in PowerPoint
  img/title_slide.pdf   the same slide rendered by LibreOffice, used by main.tex

Usage: python3 make_title_slide.py   (needs python-pptx and soffice)
"""
import copy, shutil, subprocess, tempfile
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Emu, Pt

HERE = Path(__file__).resolve().parent
TEMPLATE = HERE / "Silde_đầu_LVTS_11.03.2026.pptx"
OUT_PPTX = HERE / "img" / "title_slide.pptx"
OUT_PDF = HERE / "img" / "title_slide.pdf"

KEEP_DATE = "ngày 08 tháng 12 năm 2026"
TITLE = ["PHÁT HIỆN XÂM NHẬP (IDS) DỰA TRÊN APACHE SPARK", "CHO BẢO MẬT MẠNG IoT"]
SUPERVISORS = ["TS. Nguyễn Văn Dũ", "TS. Đỗ Trí Nhựt"]
LABEL_BOX_W = Emu(1_750_000)  # holds "GVHD:" at 29 pt with room to spare
STUDENT = ["220201014 - Bùi Văn Dũng"]
NAVY = RGBColor(49, 52, 147)


def box(slide, text):
    for sh in slide.shapes:
        if sh.has_text_frame and sh.text_frame.text.strip().startswith(text):
            return sh.text_frame
    raise KeyError(text)


def set_lines(tf, lines, size=None, color=None):
    """Replace the box's text, keeping the first run's formatting for every line."""
    p0 = tf.paragraphs[0]
    for p in tf.paragraphs[1:]:
        p._p.getparent().remove(p._p)
    p0.runs[0].text = lines[0]
    for r in p0.runs[1:]:
        r._r.getparent().remove(r._r)
    for line in lines[1:]:
        new_p = copy.deepcopy(p0._p)
        tf._txBody.append(new_p)
        tf.paragraphs[-1].runs[0].text = line
    for p in tf.paragraphs:
        for r in p.runs:
            if size: r.font.size = size
            if color: r.font.color.rgb = color


prs = Presentation(TEMPLATE)
# Drop the cover for the other day.
ids = prs.slides._sldIdLst
for sld_id, slide in list(zip(list(ids), list(prs.slides))):
    if KEEP_DATE not in "".join(sh.text_frame.text for sh in slide.shapes if sh.has_text_frame):
        prs.part.drop_rel(sld_id.rId)
        ids.remove(sld_id)
assert len(prs.slides) == 1, "expected exactly one cover with the kept date"
slide = prs.slides[0]

tf = box(slide, "TÊN ĐỀ TÀI")
set_lines(tf, ["TÊN ĐỀ TÀI:", *TITLE])
for p in tf.paragraphs[1:]:
    p.runs[0].font.size = Pt(34)
    p.runs[0].font.color.rgb = NAVY

# "GVHD:" goes in a box of its own, right-aligned; the names go in the
# template's box, left-aligned, so both "TS." start at the box edge whatever
# font PowerPoint or LibreOffice substitutes.
names = next(sh for sh in slide.shapes if sh.has_text_frame and sh.text_frame.text.startswith("GVHD"))
label_el = copy.deepcopy(names._element)
names._element.addprevious(label_el)
label = next(sh for sh in slide.shapes if sh._element is label_el)
label.width = LABEL_BOX_W
set_lines(label.text_frame, ["GVHD:"])
label.text_frame.paragraphs[0].alignment = PP_ALIGN.RIGHT
label.name = "GVHD label"

GAP = Pt(10)  # the template boxes have no side insets: a word space after "GVHD:"
names.left, names.width = names.left + LABEL_BOX_W + GAP, names.width - LABEL_BOX_W - GAP
set_lines(names.text_frame, SUPERVISORS)
for p in names.text_frame.paragraphs:
    p.alignment = PP_ALIGN.LEFT
set_lines(box(slide, "MSHV"), STUDENT)

OUT_PPTX.parent.mkdir(exist_ok=True)
prs.save(OUT_PPTX)

with tempfile.TemporaryDirectory() as tmp:
    subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", tmp, str(OUT_PPTX)],
                   check=True, capture_output=True)
    shutil.copy(Path(tmp) / "title_slide.pdf", OUT_PDF)
print(OUT_PPTX); print(OUT_PDF)
