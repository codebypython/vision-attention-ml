"""Reusable DUT Word document styling, tables, figures, equations, and TOC/LOT/LOF helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

from PIL import Image

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor
from lxml import etree

from scripts.ml_omml import build_omath_para

NAVY_HEX = "1F4E79"
DARK_NAVY_HEX = "1B365D"
ZEBRA_HEX = "F2F6FA"
CALLOUT_HEX = "F0F5FA"
BORDER_HEX = "CBD5E1"

NAVY_RGB = RGBColor(0x1F, 0x4E, 0x79)
DARK_NAVY_RGB = RGBColor(0x1B, 0x36, 0x5D)
TEXT_RGB = RGBColor(0x11, 0x18, 0x27)
MUTED_RGB = RGBColor(0x47, 0x55, 0x69)

_SEQ_COUNTERS = {"table": 0, "figure": 0}


def set_run_font(run, name: str = "Times New Roman", size_pt: float = 13.0, bold: bool = False, italic: bool = False, color: RGBColor | None = None) -> None:
    run.font.name = name
    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rFonts.set(qn(attr), name)
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.italic = italic
    if color is not None:
        run.font.color.rgb = color


def add_field(p, instr: str, placeholder: str = "1", font_size_pt: float = 11.0, bold: bool = False, italic: bool = False, color: RGBColor = TEXT_RGB) -> None:
    """Insert a live Word field (PAGE, SEQ, TOC) into paragraph p."""
    r_beg = p.add_run()
    set_run_font(r_beg, size_pt=font_size_pt, bold=bold, italic=italic, color=color)
    r_beg._r.append(parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="begin"/>'))

    r_instr = p.add_run()
    set_run_font(r_instr, size_pt=font_size_pt, bold=bold, italic=italic, color=color)
    instr_el = OxmlElement("w:instrText")
    instr_el.set(qn("xml:space"), "preserve")
    instr_el.text = f" {instr} "
    r_instr._r.append(instr_el)

    r_sep = p.add_run()
    set_run_font(r_sep, size_pt=font_size_pt, bold=bold, italic=italic, color=color)
    r_sep._r.append(parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="separate"/>'))

    r_val = p.add_run(placeholder)
    set_run_font(r_val, size_pt=font_size_pt, bold=bold, italic=italic, color=color)

    r_end = p.add_run()
    set_run_font(r_end, size_pt=font_size_pt, bold=bold, italic=italic, color=color)
    r_end._r.append(parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="end"/>'))


def configure_dut_document(
    header_text: str = "Học máy và Ứng dụng  |  Nhóm 6",
    footer_text: str = "Nguyễn Trung Kiên, Phan Thị Như Ngọc, Nguyễn Thanh Huyền, Lê Nguyễn Châu Anh",
) -> Document:
    """Create and configure a Document matching DUT academic standards."""
    _SEQ_COUNTERS["table"] = 0
    _SEQ_COUNTERS["figure"] = 0
    doc = Document()
    sec = doc.sections[0]
    sec.page_width = Cm(21.0)
    sec.page_height = Cm(29.7)
    sec.top_margin = Cm(2.3)
    sec.bottom_margin = Cm(2.3)
    sec.left_margin = Cm(2.8)
    sec.right_margin = Cm(2.0)
    sec.header_distance = Cm(1.2)
    sec.footer_distance = Cm(1.2)
    sec.different_first_page_header_footer = True

    # Cover page border (firstPage only) & page number start=0
    sectPr = sec._sectPr
    pg_borders = parse_xml(
        f'<w:pgBorders {nsdecls("w")} w:display="firstPage" w:offsetFrom="page">'
        f'<w:top w:val="thinThickThinSmallGap" w:sz="24" w:space="24" w:color="{NAVY_HEX}"/>'
        f'<w:left w:val="thinThickThinSmallGap" w:sz="24" w:space="24" w:color="{NAVY_HEX}"/>'
        f'<w:bottom w:val="thinThickThinSmallGap" w:sz="24" w:space="24" w:color="{NAVY_HEX}"/>'
        f'<w:right w:val="thinThickThinSmallGap" w:sz="24" w:space="24" w:color="{NAVY_HEX}"/>'
        f'</w:pgBorders>'
    )
    sectPr.append(pg_borders)
    pg_num = parse_xml(f'<w:pgNumType {nsdecls("w")} w:start="0"/>')
    sectPr.append(pg_num)

    settings_el = doc.settings.element
    if settings_el.find(qn("w:updateFields")) is None:
        settings_el.append(parse_xml(f'<w:updateFields {nsdecls("w")} w:val="true"/>'))

    # Normal style
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(13)
    normal.font.color.rgb = TEXT_RGB
    rPr = normal.element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rFonts.set(qn(attr), "Times New Roman")
    normal.paragraph_format.line_spacing = 1.5
    normal.paragraph_format.space_after = Pt(8.0)
    normal.paragraph_format.space_before = Pt(0)

    # Headings
    h1 = doc.styles["Heading 1"]
    h1.font.name = "Times New Roman"
    h1.font.size = Pt(16)
    h1.font.bold = True
    h1.font.color.rgb = NAVY_RGB
    h1.paragraph_format.space_before = Pt(6)
    h1.paragraph_format.space_after = Pt(10)
    h1.paragraph_format.keep_with_next = True
    h1.paragraph_format.page_break_before = True

    h2 = doc.styles["Heading 2"]
    h2.font.name = "Times New Roman"
    h2.font.size = Pt(14)
    h2.font.bold = True
    h2.font.color.rgb = NAVY_RGB
    h2.paragraph_format.space_before = Pt(12)
    h2.paragraph_format.space_after = Pt(6)
    h2.paragraph_format.keep_with_next = True

    h3 = doc.styles["Heading 3"]
    h3.font.name = "Times New Roman"
    h3.font.size = Pt(13)
    h3.font.bold = True
    h3.font.italic = True
    h3.font.color.rgb = DARK_NAVY_RGB
    h3.paragraph_format.space_before = Pt(9)
    h3.paragraph_format.space_after = Pt(4)
    h3.paragraph_format.keep_with_next = True

    # Running Header & Footer (pages >= 1)
    hp = sec.header.paragraphs[0]
    hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    hrun = hp.add_run(header_text)
    set_run_font(hrun, size_pt=10.5, italic=True, color=MUTED_RGB)
    pBdr = parse_xml(f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="6" w:space="4" w:color="{BORDER_HEX}"/></w:pBdr>')
    hp._p.get_or_add_pPr().append(pBdr)

    fp = sec.footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.LEFT
    pBdr_f = parse_xml(f'<w:pBdr {nsdecls("w")}><w:top w:val="single" w:sz="6" w:space="4" w:color="{BORDER_HEX}"/></w:pBdr>')
    fp._p.get_or_add_pPr().append(pBdr_f)
    # Add right tab stop at 16.2 cm for page number
    tabs = parse_xml(f'<w:tabs {nsdecls("w")}><w:tab w:val="right" w:pos="9185"/></w:tabs>')
    fp._p.get_or_add_pPr().append(tabs)
    frun = fp.add_run(f"{footer_text}\tTrang ")
    set_run_font(frun, size_pt=10.0, italic=True, color=MUTED_RGB)
    add_field(fp, "PAGE", placeholder="1", font_size_pt=10.0, bold=True, color=NAVY_RGB)

    return doc


def add_body_p(doc: Document, text: str, bold_prefix: str | None = None, space_after: float = 8.0):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_after = Pt(space_after)
    if bold_prefix:
        rb = p.add_run(bold_prefix)
        set_run_font(rb, size_pt=13.0, bold=True, color=TEXT_RGB)
    r = p.add_run(text)
    set_run_font(r, size_pt=13.0, color=TEXT_RGB)
    return p


def add_bullet_p(doc: Document, text: str, bold_prefix: str | None = None):
    p = doc.add_paragraph(style="List Bullet")
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.line_spacing = 1.2
    p.paragraph_format.space_after = Pt(4)
    if bold_prefix:
        rb = p.add_run(bold_prefix)
        set_run_font(rb, size_pt=12.5, bold=True, color=TEXT_RGB)
    r = p.add_run(text)
    set_run_font(r, size_pt=12.5, color=TEXT_RGB)
    return p


def add_callout_box(doc: Document, title: str, body_lines: Sequence[str]) -> None:
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = tbl.cell(0, 0)
    cell.width = Cm(16.0)
    tcPr = cell._tc.get_or_add_tcPr()
    tcPr.append(parse_xml(f'<w:shd {nsdecls("w")} w:val="clear" w:color="auto" w:fill="{CALLOUT_HEX}"/>'))
    tcPr.append(
        parse_xml(
            f'<w:tcBorders {nsdecls("w")}>'
            f'<w:top w:val="single" w:sz="4" w:space="0" w:color="{BORDER_HEX}"/>'
            f'<w:left w:val="single" w:sz="24" w:space="0" w:color="{NAVY_HEX}"/>'
            f'<w:bottom w:val="single" w:sz="4" w:space="0" w:color="{BORDER_HEX}"/>'
            f'<w:right w:val="single" w:sz="4" w:space="0" w:color="{BORDER_HEX}"/>'
            f'</w:tcBorders>'
        )
    )
    tcPr.append(
        parse_xml(
            f'<w:tcMar {nsdecls("w")}><w:top w:w="120" w:type="dxa"/><w:bottom w:w="120" w:type="dxa"/>'
            f'<w:left w:w="180" w:type="dxa"/><w:right w:w="160" w:type="dxa"/></w:tcMar>'
        )
    )
    p0 = cell.paragraphs[0]
    p0.paragraph_format.space_after = Pt(4)
    r0 = p0.add_run(title)
    set_run_font(r0, size_pt=12.5, bold=True, color=NAVY_RGB)
    for idx, line in enumerate(body_lines):
        p = cell.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.line_spacing = 1.15
        p.paragraph_format.space_after = Pt(2 if idx < len(body_lines) - 1 else 0)
        r = p.add_run(line)
        set_run_font(r, size_pt=12.0, color=TEXT_RGB)
    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(4)


def add_equation(doc: Document, elements: Iterable[etree._Element], eq_num: str, note: str | None = None) -> None:
    """Add a centered OMML display equation with right-aligned equation number (C.N)."""
    tbl = doc.add_table(rows=1, cols=2)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    tblPr = tbl._tbl.tblPr
    tblPr.append(
        parse_xml(
            f'<w:tblBorders {nsdecls("w")}>'
            '<w:top w:val="none"/><w:left w:val="none"/><w:bottom w:val="none"/>'
            '<w:right w:val="none"/><w:insideH w:val="none"/><w:insideV w:val="none"/>'
            '</w:tblBorders>'
        )
    )
    c0, c1 = tbl.cell(0, 0), tbl.cell(0, 1)
    c0.width = Cm(14.2)
    c1.width = Cm(1.8)
    c0.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
    c1.vertical_alignment = WD_ALIGN_VERTICAL.CENTER

    p0 = c0.paragraphs[0]
    p0.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p0.paragraph_format.space_before = Pt(3)
    p0.paragraph_format.space_after = Pt(3)
    p0._p.append(build_omath_para(elements))

    p1 = c1.paragraphs[0]
    p1.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    p1.paragraph_format.space_before = Pt(3)
    p1.paragraph_format.space_after = Pt(3)
    r1 = p1.add_run(f"({eq_num})")
    set_run_font(r1, size_pt=12.0, color=MUTED_RGB)

    if note:
        pn = doc.add_paragraph()
        pn.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        pn.paragraph_format.space_before = Pt(2)
        pn.paragraph_format.space_after = Pt(6)
        rn = pn.add_run(note)
        set_run_font(rn, size_pt=12.0, italic=True, color=MUTED_RGB)


def add_styled_table(
    doc: Document,
    caption: str,
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    col_widths_cm: Sequence[float] | None = None,
    font_size_pt: float = 10.0,
    highlight_row_indices: set[int] | None = None,
) -> None:
    """Add a publication-grade table with SEQ Bảng caption above."""
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.space_before = Pt(8)
    cap.paragraph_format.space_after = Pt(4)
    cap.paragraph_format.keep_with_next = True
    _SEQ_COUNTERS["table"] += 1
    r_lbl = cap.add_run("Bảng ")
    set_run_font(r_lbl, size_pt=11.5, bold=True, color=NAVY_RGB)
    add_field(cap, 'SEQ Bảng \\* ARABIC', placeholder=str(_SEQ_COUNTERS["table"]), font_size_pt=11.5, bold=True, color=NAVY_RGB)
    r_txt = cap.add_run(f". {caption}")
    set_run_font(r_txt, size_pt=11.5, bold=True, color=NAVY_RGB)

    tbl = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    tbl._tbl.tblPr.append(
        parse_xml(
            f'<w:tblBorders {nsdecls("w")}>'
            f'<w:top w:val="single" w:sz="10" w:space="0" w:color="{NAVY_HEX}"/>'
            f'<w:bottom w:val="single" w:sz="10" w:space="0" w:color="{NAVY_HEX}"/>'
            f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="{BORDER_HEX}"/>'
            '<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
            '</w:tblBorders>'
        )
    )

    def _style_cell(cell, text: str, is_header: bool = False, shade: str | None = None, bold: bool = False, width_cm: float | None = None) -> None:
        if width_cm is not None:
            cell.width = Cm(width_cm)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        tcPr = cell._tc.get_or_add_tcPr()
        if shade:
            tcPr.append(parse_xml(f'<w:shd {nsdecls("w")} w:val="clear" w:color="auto" w:fill="{shade}"/>'))
        tcPr.append(
            parse_xml(
                f'<w:tcMar {nsdecls("w")}><w:top w:w="70" w:type="dxa"/><w:bottom w:w="70" w:type="dxa"/>'
                f'<w:left w:w="90" w:type="dxa"/><w:right w:w="90" w:type="dxa"/></w:tcMar>'
            )
        )
        p = cell.paragraphs[0]
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = 1.08
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER if is_header else WD_ALIGN_PARAGRAPH.LEFT
        r = p.add_run(str(text))
        set_run_font(r, size_pt=font_size_pt, bold=(is_header or bold), color=(RGBColor(0xFF, 0xFF, 0xFF) if is_header else TEXT_RGB))

    # Header row
    hdr_row = tbl.rows[0]
    hdr_trPr = hdr_row._tr.get_or_add_trPr()
    hdr_trPr.append(parse_xml(f'<w:tblHeader {nsdecls("w")}/>'))
    hdr_trPr.append(parse_xml(f'<w:cantSplit {nsdecls("w")}/>'))
    for j, htxt in enumerate(headers):
        w = col_widths_cm[j] if col_widths_cm else None
        _style_cell(hdr_row.cells[j], htxt, is_header=True, shade=NAVY_HEX, width_cm=w)

    hi_set = highlight_row_indices or set()
    for i, row_vals in enumerate(rows):
        row = tbl.rows[i + 1]
        row._tr.get_or_add_trPr().append(parse_xml(f'<w:cantSplit {nsdecls("w")}/>'))
        is_hi = i in hi_set
        shade = "E6F0FA" if is_hi else (ZEBRA_HEX if i % 2 == 1 else None)
        for j, val in enumerate(row_vals):
            w = col_widths_cm[j] if col_widths_cm else None
            _style_cell(row.cells[j], str(val), is_header=False, shade=shade, bold=is_hi, width_cm=w)

    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(4)


def _prepare_docx_image(img_path: str | Path, max_px_width: int = 1550) -> Path:
    """Downscale ultra-high-res 600-DPI images for crisp, fast Word COM export."""
    src = Path(img_path)
    is_photo_grid = any(tok in src.stem for tok in ("gcam", "fusion", "directional_profiles"))
    with Image.open(src) as im:
        w, h = im.size
        if w <= max_px_width and not is_photo_grid:
            return src
        cache_dir = src.resolve().parent
        while cache_dir.name != "reports" and cache_dir.parent != cache_dir:
            cache_dir = cache_dir.parent
        out_dir = (cache_dir / "assets/_docx_300dpi_cache") if cache_dir.name == "reports" else src.parent
        out_dir.mkdir(parents=True, exist_ok=True)
        ext = ".jpg" if is_photo_grid else ".png"
        out_path = out_dir / f"{src.stem}_300dpi{ext}"
        if not out_path.is_file() or out_path.stat().st_mtime < src.stat().st_mtime:
            target_w = min(w, max_px_width)
            new_h = max(1, int(round(h * (target_w / float(w)))))
            resized = im.convert("RGB").resize((target_w, new_h), Image.Resampling.LANCZOS)
            if is_photo_grid:
                resized.save(out_path, format="JPEG", quality=92, subsampling=0, optimize=True)
            else:
                resized.save(out_path, format="PNG", optimize=True)
        return out_path


def add_figure(
    doc: Document,
    img_path: str | Path,
    caption: str,
    width_cm: float = 15.6,
    max_height_cm: float = 13.5,
) -> None:
    """Embed a centered figure with height cap, keep_with_next, and SEQ Hình caption."""
    embed_path = _prepare_docx_image(img_path)
    with Image.open(embed_path) as im:
        w_px, h_px = im.size
    eff_width = min(width_cm, max_height_cm * (w_px / float(max(1, h_px))))
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(6)
    p_img.paragraph_format.space_after = Pt(3)
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(str(embed_path), width=Cm(eff_width))

    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.space_before = Pt(2)
    cap.paragraph_format.space_after = Pt(8)
    _SEQ_COUNTERS["figure"] += 1
    r_lbl = cap.add_run("Hình ")
    set_run_font(r_lbl, size_pt=11.0, bold=True, italic=True, color=DARK_NAVY_RGB)
    add_field(cap, 'SEQ Hình \\* ARABIC', placeholder=str(_SEQ_COUNTERS["figure"]), font_size_pt=11.0, bold=True, italic=True, color=DARK_NAVY_RGB)
    r_txt = cap.add_run(f". {caption}")
    set_run_font(r_txt, size_pt=11.0, italic=True, color=DARK_NAVY_RGB)
