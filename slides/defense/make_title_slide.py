#!/usr/bin/env python3
"""Fill the faculty's title-slide template and render it for the Beamer deck.

The template (Silde_đầu_LVTS_11.03.2026.pptx) holds two copies of the cover,
one per defense day; the 08/12/2026 one is kept. Output:
  img/title_slide.pptx  the filled slide, editable in PowerPoint
  img/title_slide.pdf   the same slide rendered by LibreOffice, used by main.tex
  img/title_slide.png   the cover at 3840 px, slide 1 of the PPTX export
  img/vnuhcm_logo.png   the VNU-HCM logo rebuilt at 4x (see sharp_vnuhcm_logo)

Usage: python3 make_title_slide.py   (needs python-pptx and soffice)
"""
import copy, io, shutil, subprocess, tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Emu, Pt

HERE = Path(__file__).resolve().parent
TEMPLATE = HERE / "Silde_đầu_LVTS_11.03.2026.pptx"
OUT_PPTX = HERE / "img" / "title_slide.pptx"
OUT_PDF = HERE / "img" / "title_slide.pdf"
OUT_PNG = HERE / "img" / "title_slide.png"

KEEP_DATE = "ngày 08 tháng 12 năm 2026"
TITLE = ["PHÁT HIỆN XÂM NHẬP (IDS) DỰA TRÊN APACHE SPARK", "CHO BẢO MẬT MẠNG IoT"]
SUPERVISORS = ["TS. Nguyễn Văn Dũ", "TS. Đỗ Trí Nhựt"]
LABEL_BOX_W = Emu(1_750_000)  # holds "GVHD:" at 29 pt with room to spare
STUDENT = ["220201014 - Bùi Văn Dũng"]
NAVY = RGBColor(49, 52, 147)
VNU_SYMBOL = HERE.parent / "soict2026_poster" / "img" / "logo_vnuhcm.png"
OUT_LOGO = HERE / "img" / "vnuhcm_logo.png"


def sharp_vnuhcm_logo(old_png: bytes) -> bytes:
    """Redraw the template's VNU-HCM logo at 4x its 807x256 pixels.

    In the template the wordmark is a small bitmap, so the accents of
    "TP. HỒ CHÍ MINH" blur together on the slide. The symbol comes from the
    high-resolution poster logo; the three text lines are set in Avenir Next
    Bold at the template's positions and colour (measured from the bitmap).
    """
    w0, h0 = Image.open(io.BytesIO(old_png)).size
    K = 4
    canvas = Image.new("RGBA", (w0 * K, h0 * K), (0, 0, 0, 0))

    sym = Image.open(VNU_SYMBOL).convert("RGB")
    a = np.asarray(sym).astype(float)
    # White background -> transparent, with a soft edge instead of a halo.
    alpha = np.clip((255 - a.min(axis=2)) / 40, 0, 1)
    rgb = np.clip((a - 255 * (1 - alpha[..., None])) / np.maximum(alpha[..., None], 1e-3), 0, 255)
    sym = Image.fromarray(np.dstack([rgb, alpha * 255]).astype("uint8"), "RGBA")
    sym = sym.crop(sym.getbbox()).resize(((403 - 3) * K, (250 - 3) * K), Image.LANCZOS)
    canvas.alpha_composite(sym, (3 * K, 3 * K))

    def bold(size):
        for i in range(16):
            f = ImageFont.truetype("/System/Library/Fonts/Avenir Next.ttc", size, index=i)
            if f.getname()[1] == "Bold":
                return f
        raise RuntimeError("Avenir Next Bold not found")

    draw, ink = ImageDraw.Draw(canvas), (39, 49, 107, 255)
    x0, x1 = 435 * K, 804 * K           # text column in the template bitmap
    big = bold(int(40 * K / 0.708))     # cap height 40 px; Avenir caps are 0.708 em
    small = bold(int(32 * K / 0.708))
    while draw.textlength("TP. HỒ CHÍ MINH", font=small) > x1 - x0:
        small = bold(small.size - 2)
    draw.text((x0, 70 * K), "ĐẠI HỌC", font=big, fill=ink, anchor="ls")
    draw.text((x0, 145 * K), "QUỐC GIA", font=big, fill=ink, anchor="ls")
    draw.text((x0, 206 * K), "TP. HỒ CHÍ MINH", font=small, fill=ink, anchor="ls")
    canvas.save(OUT_LOGO)
    return OUT_LOGO.read_bytes()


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

# The VNU-HCM logo is the 807x256 picture (the faculty/UIT logo is larger).
for rel in slide.part.rels.values():
    if "image" in rel.reltype and rel.target_part.blob and Image.open(io.BytesIO(rel.target_part.blob)).size == (807, 256):
        rel.target_part._blob = sharp_vnuhcm_logo(rel.target_part.blob)
        break
else:
    raise RuntimeError("VNU-HCM logo not found in the template")

OUT_PPTX.parent.mkdir(exist_ok=True)
prs.save(OUT_PPTX)

with tempfile.TemporaryDirectory() as tmp:
    # By default LibreOffice re-encodes pictures as JPEG and downsamples them
    # to 300 ppi, which blurs the logos again; keep them as they are.
    pdf_filter = ('pdf:impress_pdf_Export:{'
                  '"ReduceImageResolution":{"type":"boolean","value":"false"},'
                  '"UseLosslessCompression":{"type":"boolean","value":"true"}}')
    subprocess.run(["soffice", "--headless", "--convert-to", pdf_filter, "--outdir", tmp, str(OUT_PPTX)],
                   check=True, capture_output=True)
    shutil.copy(Path(tmp) / "title_slide.pdf", OUT_PDF)
# A 3840-px picture of the cover, for the PPTX export (pdf2pptx.py --cover):
# the deck's own 300-dpi raster is only ~1900 px wide.
subprocess.run(["pdftoppm", "-png", "-singlefile", "-scale-to-x", "3840", "-scale-to-y", "-1",
                str(OUT_PDF), str(OUT_PNG.with_suffix(""))], check=True)
print(OUT_PPTX); print(OUT_PDF); print(OUT_PNG)
