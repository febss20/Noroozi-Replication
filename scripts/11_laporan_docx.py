"""M10: bangun laporan DOCX dari Laporan_Replikasi_Noroozi_2023.md.

Markdown adalah sumber tunggal. Pandoc mengubahnya ke DOCX (rumus LaTeX menjadi
OMML), lalu python-docx menambahkan sampul, daftar isi statis, nomor halaman,
dan format tabel. Nomor halaman daftar isi diambil dari hasil render LibreOffice
(dua kali build).

Pemakaian (python sistem, butuh python-docx, pandoc, soffice, pdftotext):
  python3 scripts/11_laporan_docx.py          format MLRC
  python3 scripts/11_laporan_docx.py --bab    format BAB (abstrak, daftar tabel dan gambar, nomor romawi)
Keluaran:
  ../Laporan_Replikasi_Noroozi_2023.{docx,pdf}
  ../Laporan_Replikasi_Noroozi_2023_BAB.{docx,pdf}
"""

import copy
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_TAB_ALIGNMENT, WD_TAB_LEADER
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

BASE = Path(__file__).resolve().parents[2]
SRC = BASE / "Laporan_Replikasi_Noroozi_2023.md"
OUT = BASE / "Laporan_Replikasi_Noroozi_2023.docx"
BAB = False
FONT = "Times New Roman"
MONO = "Courier New"


def front_matter(text: str):
    m = re.match(r"---\n(.*?)\n---\n", text, re.S)
    meta = {"author": []}
    for line in m.group(1).splitlines():
        if line.strip().startswith("- "):
            meta["author"].append(line.strip()[2:].strip().strip('"'))
        elif ":" in line and not line.startswith(" "):
            k, v = line.split(":", 1)
            if v.strip():
                meta[k.strip()] = v.strip().strip('"')
    return meta, text[m.end():]


def set_font(style, size=None, bold=None, color=True, name=FONT):
    style.font.name = name
    rpr = style.element.get_or_add_rPr()
    fonts = rpr.find(qn("w:rFonts"))
    if fonts is None:
        fonts = OxmlElement("w:rFonts")
        rpr.insert(0, fonts)
    for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        fonts.set(qn(a), name)
    for a in ("w:asciiTheme", "w:hAnsiTheme", "w:cstheme", "w:eastAsiaTheme"):
        if fonts.get(qn(a)) is not None:
            del fonts.attrib[qn(a)]
    if size:
        style.font.size = Pt(size)
    if bold is not None:
        style.font.bold = bold
    if color:
        style.font.color.rgb = RGBColor(0, 0, 0)


def reference_doc(path: Path):
    data = subprocess.run(["pandoc", "--print-default-data-file", "reference.docx"], capture_output=True, check=True).stdout
    path.write_bytes(data)
    doc = Document(path)
    st = {x.name: x for x in doc.styles}
    for name in ("Normal", "Body Text", "First Paragraph", "Compact"):
        s = st[name]
        set_font(s, 12)
        pf = s.paragraph_format
        pf.line_spacing = 1.5
        pf.space_before = Pt(0)
        pf.space_after = Pt(6)
        if name != "Compact":
            pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    st["Compact"].paragraph_format.space_after = Pt(2)
    for lvl, size in ((1, 14), (2, 12), (3, 12)):
        s = st[f"Heading {lvl}"]
        set_font(s, size, bold=True)
        s.font.italic = lvl == 3
        pf = s.paragraph_format
        pf.space_before = Pt(18 if lvl == 1 else 12)
        pf.space_after = Pt(6)
        pf.line_spacing = 1.15
        pf.keep_with_next = True
    for name in ("Table Caption", "Image Caption"):
        s = st[name]
        set_font(s, 11, bold=False)
        s.font.italic = False
        s.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
        s.paragraph_format.line_spacing = 1.15
        s.paragraph_format.space_before = Pt(6)
        s.paragraph_format.space_after = Pt(10)
    st["Table Caption"].paragraph_format.keep_with_next = True
    for name in ("Figure", "Captioned Figure"):
        if name in st:
            st[name].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
            st[name].paragraph_format.keep_with_next = True
    set_font(st["Verbatim Char"], 10.5, color=False, name=MONO)
    for name in ("Hyperlink",):
        st[name].font.color.rgb = RGBColor(0, 0, 0)
        st[name].font.underline = False
    doc.save(path)


def shade(cell, fill):
    tcpr = cell._tc.get_or_add_tcPr()
    sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear")
    sh.set(qn("w:color"), "auto")
    sh.set(qn("w:fill"), fill)
    tcpr.append(sh)


def format_table(tbl):
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tblpr = tbl._tbl.tblPr
    for old in tblpr.findall(qn("w:tblBorders")):
        tblpr.remove(old)
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        e = OxmlElement(f"w:{edge}")
        e.set(qn("w:val"), "single")
        e.set(qn("w:sz"), "4")
        e.set(qn("w:color"), "808080")
        borders.append(e)
    tblpr.append(borders)
    w = tblpr.find(qn("w:tblW"))
    if w is None:
        w = OxmlElement("w:tblW")
        tblpr.append(w)
    w.set(qn("w:type"), "pct")
    w.set(qn("w:w"), "5000")
    for i, row in enumerate(tbl.rows):
        if i == 0:
            trpr = row._tr.get_or_add_trPr()
            h = OxmlElement("w:tblHeader")
            trpr.append(h)
        cant = OxmlElement("w:cantSplit")
        row._tr.get_or_add_trPr().append(cant)
        for cell in row.cells:
            if i == 0:
                shade(cell, "E7E6E6")
            for p in cell.paragraphs:
                p.paragraph_format.line_spacing = 1.0
                p.paragraph_format.space_after = Pt(1)
                p.paragraph_format.space_before = Pt(1)
                p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
                p.paragraph_format.keep_with_next = i < len(tbl.rows) - 1 and len(tbl.rows) <= 10
                for r in p.runs:
                    mono = r.style is not None and r.style.name == "Verbatim Char"
                    r.font.size = Pt(9 if mono else 10)
                    if i == 0:
                        r.font.bold = True


def page_field(par):
    r = par.add_run()
    for kind, text in (("begin", None), (None, " PAGE "), ("end", None)):
        if kind:
            el = OxmlElement("w:fldChar")
            el.set(qn("w:fldCharType"), kind)
        else:
            el = OxmlElement("w:instrText")
            el.set(qn("xml:space"), "preserve")
            el.text = text
        r._r.append(el)
    r.font.size = Pt(11)
    r.font.name = FONT


def setup_section(sec, numbered: bool, fmt: str | None = None, title_page: bool = False):
    sec.page_width, sec.page_height = Cm(21), Cm(29.7)
    sec.left_margin, sec.top_margin, sec.right_margin, sec.bottom_margin = Cm(4), Cm(4), Cm(3), Cm(3)
    sec.footer_distance = Cm(1.5)
    sec.footer.is_linked_to_previous = False
    for p in sec.footer.paragraphs:
        p.clear()
    if numbered:
        p = sec.footer.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        page_field(p)
        pg = sec._sectPr.find(qn("w:pgNumType"))
        if pg is None:
            pg = OxmlElement("w:pgNumType")
            sec._sectPr.append(pg)
        pg.set(qn("w:start"), "1")
        if fmt:
            pg.set(qn("w:fmt"), fmt)
    if title_page:
        sec.different_first_page_header_footer = True
        sec.first_page_footer.is_linked_to_previous = False
        for p in sec.first_page_footer.paragraphs:
            p.clear()


def headings(doc):
    out = []
    for p in doc.paragraphs:
        if p.style.name in ("Heading 1", "Heading 2"):
            if BAB and p.text.strip() == "ABSTRAK":
                continue
            out.append((int(p.style.name[-1]), p.text.strip()))
    return out


def captions(doc, style):
    out = []
    for p in doc.paragraphs:
        if p.style.name == style:
            m = re.match(r"^((?:Tabel|Gambar) [A-Z0-9.]+ .*?\.)(\s|$)", p.text.strip())
            out.append((2, m.group(1) if m else p.text.strip()))
    return out


def build(meta, md_body: str, pages: dict | None, tmp: Path) -> Path:
    md = tmp / "body.md"
    md.write_text(md_body, encoding="utf-8")
    ref = tmp / "reference.docx"
    if not ref.exists():
        reference_doc(ref)
    raw = tmp / "pandoc.docx"
    subprocess.run(["pandoc", str(md), "-f", "markdown-implicit_figures+implicit_figures", "-t", "docx",
                    "--reference-doc", str(ref), "--resource-path", str(BASE), "-o", str(raw)], check=True)
    doc = Document(raw)
    body = doc.element.body
    first = body[0]

    # Tabel dan gambar
    from docx.text.paragraph import Paragraph
    for t in doc.tables:
        format_table(t)
        nxt = t._tbl.getnext()
        if nxt is not None and nxt.tag == qn("w:p"):
            Paragraph(nxt, doc._body).paragraph_format.space_before = Pt(10)
    for p in doc.paragraphs:
        if p.style.name in ("Figure", "Captioned Figure"):
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.keep_with_next = True
        if p.style.name in ("Image Caption", "Table Caption"):
            for r in p.runs:
                r.font.italic = False

    # Daftar pustaka: hanging indent, rata kiri
    in_ref = False
    for p in doc.paragraphs:
        if p.style.name == "Heading 1":
            in_ref = p.text.strip() in ("Daftar Pustaka", "DAFTAR PUSTAKA")
            continue
        if in_ref and p.text.strip():
            pf = p.paragraph_format
            pf.left_indent, pf.first_line_indent = Cm(1), Cm(-1)
            pf.alignment = WD_ALIGN_PARAGRAPH.LEFT
            pf.line_spacing = 1.15
            pf.space_after = Pt(8)
    # Heading 1 selalu mulai di halaman baru kecuali yang pertama
    h1 = [p for p in doc.paragraphs if p.style.name == "Heading 1"]
    for p in h1[1:]:
        if BAB or p.text.strip() in ("Daftar Pustaka", "Lampiran", "1. Pendahuluan", "3. Metodologi", "4. Hasil",
                              "5. Analisis Sensitivitas", "6. Diskusi", "7. Kesimpulan"):
            p.paragraph_format.page_break_before = True

    # Sampul dan daftar isi, disisipkan sebelum isi
    toc_items = headings(doc)
    tab_items = captions(doc, "Table Caption") if BAB else []
    fig_items = captions(doc, "Image Caption") if BAB else []
    if BAB:
        for p in h1:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            m = re.match(r"^(BAB [IVX]+) (.+)$", p.text.strip())
            if m:
                for r in list(p.runs):
                    r._r.getparent().remove(r._r)
                r = p.add_run(m.group(1))
                r.add_break()
                p.add_run(m.group(2))
        bab1 = next(p for p in h1 if p.text.startswith("BAB I"))
    front = []

    def para(text="", size=12, bold=False, align=WD_ALIGN_PARAGRAPH.CENTER, before=0, after=0, italic=False):
        p = doc.add_paragraph()
        p.alignment = align
        p.paragraph_format.space_before = Pt(before)
        p.paragraph_format.space_after = Pt(after)
        p.paragraph_format.line_spacing = 1.15
        p.paragraph_format.first_line_indent = Cm(0)
        if text:
            r = p.add_run(text)
            r.font.size, r.font.bold, r.font.italic, r.font.name = Pt(size), bold, italic, FONT
        front.append(p)
        return p

    para("LAPORAN REPLIKASI", 14, True, before=36, after=18)
    title = meta["title"].split(": ", 1)[-1]
    para(title, 16, True, after=12)
    para(meta.get("subtitle", ""), 13, after=6)
    para("Replikasi terhadap Noroozi, Orooji, dan Erfannia (2023), Scientific Reports 13:22588", 11, italic=True, after=96)
    para("Disusun oleh:", 12, after=6)
    for a in meta["author"]:
        para(a, 12, after=2)
    para("", after=96)
    for line in meta.get("date", "").split(", "):
        para(line, 12, True, after=2)
    br = para()
    br.add_run().add_break(WD_BREAK.PAGE)

    if BAB:
        # sampul di depan abstrak, daftar isi dan daftar tabel/gambar sesudah abstrak
        for p in front:
            first.addprevious(p._p)
        front = []

    lists = [("DAFTAR ISI", toc_items)]
    if BAB:
        lists += [("DAFTAR TABEL", tab_items), ("DAFTAR GAMBAR", fig_items)]
    for heading, items in lists:
        hp = para(heading, 14, True, after=18)
        if BAB:
            hp.paragraph_format.page_break_before = True
        list_entries(doc, items, pages, front, lists=heading != "DAFTAR ISI")

    # Pindahkan paragraf depan ke awal body (MLRC) atau tepat sebelum BAB I (BAB)
    anchor = bab1._p if BAB else first
    for p in front:
        anchor.addprevious(p._p)

    # Section break: halaman depan tanpa nomor, isi bernomor mulai 1
    last_front = front[-1]
    ppr = last_front._p.get_or_add_pPr()
    sect = copy.deepcopy(body.find(qn("w:sectPr")))
    for ref_el in sect.findall(qn("w:footerReference")) + sect.findall(qn("w:headerReference")):
        sect.remove(ref_el)
    ppr.append(sect)
    doc_sections = doc.sections
    setup_section(doc_sections[0], numbered=BAB, fmt="lowerRoman" if BAB else None, title_page=BAB)
    setup_section(doc_sections[1], numbered=True)
    doc_sections[1].start_type = WD_SECTION.NEW_PAGE

    core = doc.core_properties
    core.title = meta["title"]
    core.author = "; ".join(a.split(" (")[0] for a in meta["author"])
    core.language = "id-ID"
    out = tmp / "laporan.docx"
    doc.save(out)
    json.dump(toc_items + tab_items + fig_items, open(tmp / "toc.json", "w"), ensure_ascii=False)
    return out


def list_entries(doc, items, pages, front, lists=False):
    for lvl, text in items:
        p = doc.add_paragraph()
        pf = p.paragraph_format
        pf.left_indent = Cm(0 if (lvl == 1 or lists) else 0.8)
        pf.space_after = Pt(3 if (lvl == 1 or lists) else 1)
        pf.space_before = Pt(6 if lvl == 1 else 0)
        pf.line_spacing = 1.15
        if lists:
            pf.left_indent, pf.first_line_indent = Cm(2.2), Cm(-2.2)
        pf.tab_stops.add_tab_stop(Cm(14), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)
        num = (pages or {}).get(text, "0")
        r = p.add_run(f"{text}\t{num}")
        r.font.name, r.font.size, r.font.bold = FONT, Pt(12 if lvl == 1 else 11.5), lvl == 1
        front.append(p)


def to_pdf(docx: Path, outdir: Path) -> Path:
    subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", str(outdir), str(docx)],
                   check=True, capture_output=True)
    return outdir / (docx.stem + ".pdf")


def norm(s):
    return re.sub(r"\s+", " ", s).strip()


def page_map(pdf: Path, toc) -> dict:
    n = int(re.search(r"Pages:\s+(\d+)", subprocess.run(["pdfinfo", str(pdf)], capture_output=True,
                                                          text=True).stdout).group(1))
    pages = []
    for i in range(1, n + 1):
        t = subprocess.run(["pdftotext", "-f", str(i), "-l", str(i), "-layout", str(pdf), "-"],
                           capture_output=True, text=True).stdout
        lines = [x.strip() for x in t.splitlines() if x.strip()]
        pages.append((lines[-1] if lines else "", norm(t)))
    start = next(i for i, (num, _) in enumerate(pages) if num == "1" and i > 0)
    res, cur, group = {}, start, None
    for _, h in toc:
        g = h.split(" ", 1)[0] if h.startswith(("Tabel ", "Gambar ")) else "judul"
        if g != group:
            cur, group = start, g
        for j in range(cur, n):
            # baris judul biasanya diawali di awal baris, cari teks normal
            key = norm(h)[:40] if g != "judul" else norm(h)
            if key in pages[j][1]:
                res[h] = pages[j][0]
                cur = j
                break
        else:
            print("TIDAK DITEMUKAN:", h)
    return res, n


def main() -> int:
    global BAB, SRC, OUT
    if "--bab" in sys.argv:
        BAB = True
        SRC = SRC.with_name(SRC.stem + "_BAB.md")
        OUT = OUT.with_name(OUT.stem + "_BAB.docx")
    meta, body = front_matter(SRC.read_text(encoding="utf-8"))
    assert "<!--NESTED" not in body, "placeholder nested belum diisi"
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        out = build(meta, body, None, tmp)
        pdf = to_pdf(out, tmp)
        toc = json.load(open(tmp / "toc.json"))
        pages, _ = page_map(pdf, toc)
        out = build(meta, body, pages, tmp)
        pdf = to_pdf(out, tmp)
        pages2, n = page_map(pdf, toc)
        assert pages == pages2, "nomor halaman berubah setelah build kedua"
        shutil.copy(out, OUT)
        shutil.copy(pdf, OUT.with_suffix(".pdf"))
    print(f"{OUT.name}: {n} halaman PDF, {len(pages)}/{len(toc)} judul di daftar isi")
    return 0


if __name__ == "__main__":
    sys.exit(main())
