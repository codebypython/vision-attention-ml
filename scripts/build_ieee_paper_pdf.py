"""Build two-column IEEE publication PDF from reports/IEEE_Paper_CA_MS_MobileNetV2.md and render viewer pages."""

from __future__ import annotations

import argparse
import re
from copy import deepcopy as cdeepcopy
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

import pymupdf
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch, mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BalancedColumns,
    BaseDocTemplate,
    Frame,
    HRFlowable,
    Image,
    Indenter,
    KeepTogether,
    NextPageTemplate,
    PageTemplate,
    Paragraph,
    Preformatted,
    Spacer,
    Table,
    TableStyle,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MD_PATH = PROJECT_ROOT / "reports" / "IEEE_Paper_CA_MS_MobileNetV2.md"
DEFAULT_PDF_PATH = PROJECT_ROOT / "reports" / "IEEE_Paper_CA_MS_MobileNetV2.pdf"
DEFAULT_PAGES_DIR = PROJECT_ROOT / "reports" / "ieee_viewer" / "paper_pages"

PAGE_W, PAGE_H = letter
MARGIN_L = 0.50 * inch
MARGIN_R = 0.50 * inch
MARGIN_T = 0.56 * inch
MARGIN_B = 0.52 * inch
CONTENT_W = PAGE_W - MARGIN_L - MARGIN_R
COL_GAP = 0.17 * inch

# Academic Editorial Light + IEEE Semantic Palette matching tokens.json
INK = colors.HexColor("#0F172A")
TEXT_PRIMARY = colors.HexColor("#18181B")
TEXT_SECONDARY = colors.HexColor("#3F3F46")
TEXT_MUTED = colors.HexColor("#64748B")
ACCENT_BLUE = colors.HexColor("#1D4ED8")
IEEE_CRIMSON = colors.HexColor("#B91C1C")
BORDER_SUBTLE = colors.HexColor("#E4E4E7")
BORDER_STRONG = colors.HexColor("#CBD5E1")
BG_CANVAS = colors.HexColor("#F4F4F5")
BG_ACCENT_SUBTLE = colors.HexColor("#EFF6FF")
BG_PROPOSED_SUBTLE = colors.HexColor("#FEF2F2")

# Per-figure full-width target bounding boxes (width_mm, height_mm) tuned for 9-10 IEEE pages
_FIGURE_SIZE_PRESETS_MM: dict[str, tuple[float, float]] = {
    "fig01_architecture_overview.png": (124.0, 85.0),
    "fig02_preprocessing_fusion_grid.png": (136.0, 72.0),
    "fig03_dataset_distribution_enrichment.png": (156.0, 52.0),
    "fig04_training_dynamics_80ep.png": (156.0, 52.0),
    "fig05_data_ablation_progression.png": (156.0, 52.0),
    "fig06_confusion_matrices_comparison.png": (168.0, 50.0),
    "fig07_roc_pr_curves.png": (156.0, 52.0),
    "fig08_per_class_f1_radar_bar.png": (156.0, 53.0),
    "fig09_progressive_stress_degradation.png": (152.0, 56.0),
    "fig10_gradcam_ca_directional_profiles.png": (114.0, 99.0),
    "fig11_tsne_feature_space.png": (168.0, 50.0),
    "fig12_pareto_accuracy_latency_params.png": (156.0, 52.0),
}

_CODE_TOKEN_FMT = "\ue000CODE{idx}\ue000"
_CODE_SPAN_RE = re.compile(r"`([^`]+)`")
_BOLD_RE = re.compile(r"\*\*([^\s*](?:.*?[^\s*])?)\*\*")
_ITALIC_RE = re.compile(r"(?<!\*)\*([^\s*](?:[^*]*?[^\s*])?)\*(?!\*)")
_IMAGE_RE = re.compile(r"^!\[([^\]]*)\]\(([^)]+)\)\s*\Z")
_ORDERED_RE = re.compile(r"^(\s*)(\d+)\.\s+(.*)\Z")
_BULLET_RE = re.compile(r"^(\s*)[-*]\s+(.*)\Z")
_REF_RE = re.compile(r"^\[(\d+)\]\s+(.*)\Z")
_ALIGN_RE = re.compile(r"^\|?(?:\s*:?-+:?\s*\|)+\s*\Z")
_FIG_CAPTION_PREFIX_RE = re.compile(r"^(Fig\.\s*\d+\.)\s*(.*)\Z")
_SPLIT_FUZZ = 1e-6


class IeeeBalancedColumns(BalancedColumns):
    """BalancedColumns subclass that guarantees section headings never orphan at column bottoms."""

    def _generated_content(self, aW: float, aH: float) -> tuple[float, list[Any]]:
        fh, generated = super()._generated_content(aW, aH)
        if generated and type(generated[-1]) is BalancedColumns:
            tail = generated[-1]
            generated[-1] = IeeeBalancedColumns(
                tail._content,
                nCols=tail._nCols,
                needed=self._needed + 1e-6,
                spaceBefore=tail.spaceBefore,
                spaceAfter=tail.spaceAfter,
                showBoundary=tail.showBoundary,
                leftPadding=tail._leftPadding,
                innerPadding=tail._innerPadding,
                rightPadding=tail._rightPadding,
                topPadding=tail._topPadding,
                bottomPadding=tail._bottomPadding,
                name=tail.name,
                endSlack=tail.endSlack,
            )
        return fh, generated

    def _findSplit(
        self,
        canv: Any,
        availWidth: float,
        availHeight: float,
        mergeSpace: int = 1,
        obj: Any = None,
        content: Any = None,
        paraFix: bool = True,
    ) -> tuple[float, float, list[Any], list[Any]]:
        W = 0.0
        H = 0.0
        pS = 0.0
        atTop = 1
        F = self._getContent(content)
        for i, f in enumerate(F):
            if hasattr(f, "frameAction"):
                if isinstance(f, Indenter):
                    availWidth -= f.left + f.right
                continue
            w, h = f.wrapOn(canv, availWidth, 0xFFFFFFF)
            if w <= _SPLIT_FUZZ or h <= _SPLIT_FUZZ:
                continue
            W = max(W, w)
            if not atTop:
                s = f.getSpaceBefore()
                if mergeSpace:
                    s = max(s - pS, 0.0)
                H += s
            else:
                if obj is not None:
                    obj._spaceBefore = f.getSpaceBefore()
                atTop = 0

            def _pull_back_headings(split_idx: int) -> tuple[list[Any], list[Any]]:
                j = split_idx
                while j > 0 and getattr(F[j - 1], "_is_ieee_heading", False):
                    j -= 1
                # Guard against empty column if the entire chunk starts with headings
                if j == 0 and split_idx > 0:
                    j = split_idx
                return F[:j], F[j:]

            if H >= availHeight or w > availWidth:
                left, right = _pull_back_headings(i)
                return W, availHeight, left, right

            H += h
            if H > availHeight:
                aH = availHeight - (H - h)
                if paraFix and isinstance(f, (Paragraph, Preformatted)):
                    leading = f.style.leading
                    nH = leading * int(aH / float(leading)) + _SPLIT_FUZZ
                    if nH < aH:
                        nH += leading
                    availHeight += nH - aH
                    aH = nH
                # Require at least ~2 lines (20pt) of body text after a preceding heading
                if i > 0 and getattr(F[i - 1], "_is_ieee_heading", False) and aH < 20.0:
                    left, right = _pull_back_headings(i)
                    return W, availHeight, left, right
                try:
                    S = cdeepcopy(f).splitOn(canv, availWidth, aH)
                except Exception:
                    S = None
                if not S:
                    left, right = _pull_back_headings(i)
                    return W, availHeight, left, right
                return W, availHeight, F[:i] + S[:1], S[1:] + F[i + 1 :]

            pS = f.getSpaceAfter()
            H += pS

        if obj is not None:
            obj._spaceAfter = pS
        return W, H - pS, F, []


def register_ieee_fonts() -> None:
    """Register Windows Times New Roman and Consolas TrueType fonts for IEEE typesetting."""
    fonts_dir = Path(r"C:\Windows\Fonts")
    font_files = {
        "Times": fonts_dir / "times.ttf",
        "Times-Bold": fonts_dir / "timesbd.ttf",
        "Times-Italic": fonts_dir / "timesi.ttf",
        "Times-BoldItalic": fonts_dir / "timesbi.ttf",
        "Consolas": fonts_dir / "consola.ttf",
        "Consolas-Bold": fonts_dir / "consolab.ttf",
    }
    for font_name, font_path in font_files.items():
        if not font_path.is_file():
            raise FileNotFoundError(f"Required TrueType font not found: {font_path}")
        pdfmetrics.registerFont(TTFont(font_name, str(font_path)))

    pdfmetrics.registerFontFamily(
        "Times",
        normal="Times",
        bold="Times-Bold",
        italic="Times-Italic",
        boldItalic="Times-BoldItalic",
    )
    pdfmetrics.registerFontFamily(
        "Consolas",
        normal="Consolas",
        bold="Consolas-Bold",
        italic="Consolas",
        boldItalic="Consolas-Bold",
    )


def build_ieee_styles() -> dict[str, ParagraphStyle]:
    """Create dense IEEE Transactions/Access typography styles tuned for crisp 8-10 page flow."""
    return {
        "kicker": ParagraphStyle(
            "kicker",
            fontName="Times-Bold",
            fontSize=7.5,
            leading=9.2,
            textColor=ACCENT_BLUE,
            alignment=TA_CENTER,
            spaceAfter=2.2,
        ),
        "title": ParagraphStyle(
            "title",
            fontName="Times-Bold",
            fontSize=15.0,
            leading=17.8,
            textColor=INK,
            alignment=TA_CENTER,
            spaceAfter=3.8,
        ),
        "authors": ParagraphStyle(
            "authors",
            fontName="Times-Bold",
            fontSize=9.4,
            leading=11.4,
            textColor=TEXT_PRIMARY,
            alignment=TA_CENTER,
            spaceAfter=1.5,
        ),
        "affiliation": ParagraphStyle(
            "affiliation",
            fontName="Times-Italic",
            fontSize=8.2,
            leading=10.0,
            textColor=TEXT_SECONDARY,
            alignment=TA_CENTER,
            spaceAfter=4.2,
        ),
        "abstract": ParagraphStyle(
            "abstract",
            fontName="Times",
            fontSize=8.1,
            leading=9.9,
            textColor=TEXT_PRIMARY,
            alignment=TA_JUSTIFY,
            spaceAfter=2.5,
        ),
        "index_terms": ParagraphStyle(
            "index_terms",
            fontName="Times",
            fontSize=7.9,
            leading=9.6,
            textColor=TEXT_SECONDARY,
            alignment=TA_JUSTIFY,
            spaceAfter=1.0,
        ),
        "h1_ieee": ParagraphStyle(
            "h1_ieee",
            fontName="Times-Bold",
            fontSize=9.3,
            leading=11.0,
            textColor=INK,
            alignment=TA_CENTER,
            spaceBefore=5.2,
            spaceAfter=2.0,
            keepWithNext=True,
        ),
        "h2_ieee": ParagraphStyle(
            "h2_ieee",
            fontName="Times-BoldItalic",
            fontSize=8.6,
            leading=10.2,
            textColor=ACCENT_BLUE,
            alignment=TA_LEFT,
            spaceBefore=3.8,
            spaceAfter=1.4,
            keepWithNext=True,
        ),
        "body": ParagraphStyle(
            "body",
            fontName="Times",
            fontSize=8.15,
            leading=9.65,
            textColor=TEXT_PRIMARY,
            alignment=TA_JUSTIFY,
            spaceAfter=2.2,
        ),
        "bullet": ParagraphStyle(
            "bullet",
            fontName="Times",
            fontSize=8.05,
            leading=9.5,
            textColor=TEXT_PRIMARY,
            alignment=TA_JUSTIFY,
            leftIndent=9.5,
            firstLineIndent=-6.5,
            spaceAfter=1.6,
        ),
        "table_title": ParagraphStyle(
            "table_title",
            fontName="Times-Bold",
            fontSize=7.9,
            leading=9.4,
            textColor=INK,
            alignment=TA_CENTER,
            spaceBefore=2.2,
            spaceAfter=1.0,
            keepWithNext=True,
        ),
        "table_subtitle": ParagraphStyle(
            "table_subtitle",
            fontName="Times-Bold",
            fontSize=7.3,
            leading=8.8,
            textColor=TEXT_SECONDARY,
            alignment=TA_CENTER,
            spaceAfter=2.0,
            keepWithNext=True,
        ),
        "table_note": ParagraphStyle(
            "table_note",
            fontName="Times-Italic",
            fontSize=7.2,
            leading=8.8,
            textColor=TEXT_SECONDARY,
            alignment=TA_JUSTIFY,
            spaceBefore=1.6,
            spaceAfter=2.0,
        ),
        "fig_caption": ParagraphStyle(
            "fig_caption",
            fontName="Times",
            fontSize=7.55,
            leading=9.15,
            textColor=TEXT_PRIMARY,
            alignment=TA_CENTER,
            spaceBefore=1.8,
            spaceAfter=2.8,
        ),
        "ref_item": ParagraphStyle(
            "ref_item",
            fontName="Times",
            fontSize=7.0,
            leading=8.35,
            textColor=TEXT_PRIMARY,
            alignment=TA_JUSTIFY,
            leftIndent=15.5,
            firstLineIndent=-15.5,
            spaceAfter=1.35,
        ),
    }


def format_inline_markup(
    text: str,
    code_size: float = 7.9,
    code_color: str = "#0F172A",
) -> str:
    """Convert inline Markdown bold, italic, and backtick code to ReportLab XML safely."""
    normalized = text.replace("<br>", "\n").replace("<br/>", "\n")
    code_tokens: dict[str, str] = {}

    def _replace_code(match: re.Match[str]) -> str:
        idx = len(code_tokens)
        key = _CODE_TOKEN_FMT.format(idx=idx)
        inner = escape(match.group(1)).replace("\n", "<br/>")
        code_tokens[key] = (
            f'<font name="Consolas" size="{code_size:.1f}" color="{code_color}">{inner}</font>'
        )
        return key

    masked = _CODE_SPAN_RE.sub(_replace_code, normalized)
    escaped = escape(masked)
    escaped = _BOLD_RE.sub(r"<b>\1</b>", escaped)
    escaped = _ITALIC_RE.sub(r"<i>\1</i>", escaped)
    escaped = escaped.replace("\n", "<br/>")

    for key, tag in code_tokens.items():
        escaped = escaped.replace(key, tag)
    return escaped


def _strip_md(text: str) -> str:
    """Strip inline Markdown delimiters for column width measurement."""
    cleaned = text.replace("<br>", "\n").replace("<br/>", "\n")
    return re.sub(r"[`*]", "", cleaned)


def _split_table_row(line: str) -> list[str]:
    """Split a Markdown pipe table row into trimmed cell strings."""
    raw = line.strip()
    if raw.startswith("|"):
        raw = raw[1:]
    if raw.endswith("|"):
        raw = raw[:-1]
    return [cell.strip() for cell in raw.split("|")]


def _compute_table_layout(
    header: list[str],
    rows: list[list[str]],
    max_width: float,
) -> tuple[float, float, float, float, list[float]]:
    """Measure Times font metrics to allocate clean IEEE table widths without awkward wraps."""
    num_cols = len(header)
    if num_cols <= 7:
        base_fs, pad_h, pad_v = 7.1, 3.0, 1.9
    elif num_cols <= 9:
        base_fs, pad_h, pad_v = 6.7, 2.3, 1.8
    else:
        base_fs, pad_h, pad_v = 6.3, 1.8, 1.7

    def _measure_bounds(fs: float, hpad: float) -> tuple[list[float], list[float]]:
        min_ws: list[float] = []
        pref_ws: list[float] = []
        for col_idx in range(num_cols):
            h_clean = _strip_md(header[col_idx])
            h_tokens = [tok for ln in h_clean.splitlines() for tok in ln.split()] or [""]
            c_tokens: list[str] = []
            c_lines: list[str] = []
            for row in rows:
                cell_txt = _strip_md(row[col_idx]) if col_idx < len(row) else ""
                cell_txt = cell_txt.replace(" +/- ", "\u00a0+/-\u00a0")
                for ln in cell_txt.splitlines():
                    c_lines.append(ln)
                    c_tokens.extend(ln.split())

            longest_tok_w = max(
                pdfmetrics.stringWidth(tok, "Times-Bold", fs)
                for tok in (h_tokens + [t for t in c_tokens if len(t) <= 32])
            )
            min_w = longest_tok_w + 2.0 * hpad + 2.0
            max_line_w = max(
                [pdfmetrics.stringWidth(ln, "Times-Bold", fs) for ln in (h_clean.splitlines() or [""])]
                + [pdfmetrics.stringWidth(ln, "Times", fs) for ln in c_lines]
            )
            pref_w = min(max_line_w + 2.0 * hpad + 2.5, max_width * 0.34)
            min_ws.append(min_w)
            pref_ws.append(max(pref_w, min_w))
        return min_ws, pref_ws

    font_size = base_fs
    min_ws, pref_ws = _measure_bounds(font_size, pad_h)
    while sum(min_ws) > max_width and font_size > 5.4:
        font_size -= 0.15
        pad_h = max(1.2, pad_h - 0.1)
        min_ws, pref_ws = _measure_bounds(font_size, pad_h)

    leading = font_size * 1.18
    if sum(min_ws) >= max_width:
        scale = max_width / sum(min_ws)
        return font_size, leading, pad_h, pad_v, [w * scale for w in min_ws]

    if sum(pref_ws) <= max_width:
        extra = max_width - sum(pref_ws)
        weights = [max(w, 1.0) for w in pref_ws]
        w_sum = sum(weights)
        return (
            font_size,
            leading,
            pad_h,
            pad_v,
            [pw + extra * (wt / w_sum) for pw, wt in zip(pref_ws, weights)],
        )

    remaining = max_width - sum(min_ws)
    slacks = [max(pw - mw, 0.0) for mw, pw in zip(min_ws, pref_ws)]
    slack_sum = sum(slacks)
    if slack_sum > 0:
        col_widths = [mw + remaining * (sl / slack_sum) for mw, sl in zip(min_ws, slacks)]
    else:
        col_widths = list(min_ws)
    return font_size, leading, pad_h, pad_v, col_widths


def _build_ieee_table(
    header: list[str],
    aligns: list[str],
    rows: list[list[str]],
) -> Table:
    """Build an IEEE booktabs-style full-width Table with repeating header and subtle row highlight."""
    num_cols = len(header)
    font_size, leading, pad_h, pad_v, col_widths = _compute_table_layout(header, rows, CONTENT_W)
    code_size = max(5.5, font_size - 0.5)
    align_map = {"left": TA_LEFT, "center": TA_CENTER, "right": TA_RIGHT}

    table_data: list[list[Paragraph]] = []
    header_cells: list[Paragraph] = []
    for col_idx, h_text in enumerate(header):
        h_style = ParagraphStyle(
            f"ieee_th_{col_idx}",
            fontName="Times-Bold",
            fontSize=font_size,
            leading=leading,
            textColor=INK,
            alignment=align_map.get(aligns[col_idx], TA_CENTER),
        )
        header_cells.append(
            Paragraph(
                format_inline_markup(h_text, code_size=code_size, code_color="#0F172A"),
                h_style,
            )
        )
    table_data.append(header_cells)

    highlight_rows: list[int] = []
    for r_idx, row in enumerate(rows, start=1):
        row_joined = " ".join(row)
        is_highlight = (
            "CA-MS-MobileNetV2 (Proposed" in row_joined
            or "**CA-MS-MobileNetV2**" in row_joined
            or "Config D:" in row_joined
        )
        if is_highlight:
            highlight_rows.append(r_idx)

        row_cells: list[Paragraph] = []
        for col_idx in range(num_cols):
            cell_raw = row[col_idx] if col_idx < len(row) else ""
            # Keep numeric "mean +/- std" ranges together on a single line
            cell_safe = cell_raw.replace(" +/- ", "\u00a0+/-\u00a0")
            c_style = ParagraphStyle(
                f"ieee_td_{r_idx}_{col_idx}",
                fontName="Times-Bold" if (is_highlight and col_idx == 0) else "Times",
                fontSize=font_size,
                leading=leading,
                textColor=INK if is_highlight else TEXT_PRIMARY,
                alignment=align_map.get(aligns[col_idx], TA_LEFT),
            )
            row_cells.append(
                Paragraph(
                    format_inline_markup(cell_safe, code_size=code_size, code_color="#0F172A"),
                    c_style,
                )
            )
        table_data.append(row_cells)

    tbl = Table(table_data, colWidths=col_widths, repeatRows=1)
    style_cmds: list[Any] = [
        ("BACKGROUND", (0, 0), (-1, 0), BG_CANVAS),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), pad_v),
        ("BOTTOMPADDING", (0, 0), (-1, -1), pad_v),
        ("LEFTPADDING", (0, 0), (-1, -1), pad_h),
        ("RIGHTPADDING", (0, 0), (-1, -1), pad_h),
        ("LINEABOVE", (0, 0), (-1, 0), 1.1, INK),
        ("LINEBELOW", (0, 0), (-1, 0), 0.7, INK),
        ("LINEBELOW", (0, -1), (-1, -1), 1.0, INK),
        ("LINEBELOW", (0, 1), (-1, -2), 0.25, BORDER_SUBTLE),
    ]
    for r_idx in range(1, len(table_data)):
        if r_idx in highlight_rows:
            style_cmds.append(("BACKGROUND", (0, r_idx), (-1, r_idx), BG_PROPOSED_SUBTLE))
        elif r_idx % 2 == 0:
            style_cmds.append(("BACKGROUND", (0, r_idx), (-1, r_idx), colors.HexColor("#FAFAF9")))
        else:
            style_cmds.append(("BACKGROUND", (0, r_idx), (-1, r_idx), colors.white))

    tbl.setStyle(TableStyle(style_cmds))
    return tbl


def _build_ieee_figure(
    caption: str,
    rel_path: str,
    md_dir: Path,
    styles: dict[str, ParagraphStyle],
) -> KeepTogether:
    """Embed a 600-DPI IEEE figure spanning both columns cleanly with formatted caption."""
    img_path = (md_dir / rel_path).resolve()
    if not img_path.is_file():
        raise FileNotFoundError(f"Embedded figure not found: {img_path}")

    with PILImage.open(img_path) as pil_img:
        px_w, px_h = pil_img.size

    preset = _FIGURE_SIZE_PRESETS_MM.get(img_path.name)
    if preset is not None:
        max_w = min(CONTENT_W, preset[0] * mm)
        max_h = preset[1] * mm
    else:
        aspect = float(px_w) / max(1.0, float(px_h))
        if aspect < 1.3:
            max_w = CONTENT_W * 0.68
            max_h = 108.0 * mm
        elif aspect < 2.0:
            max_w = CONTENT_W * 0.78
            max_h = 78.0 * mm
        else:
            max_w = CONTENT_W * 0.92
            max_h = 58.0 * mm

    scale = min(max_w / float(px_w), max_h / float(px_h))
    draw_w = float(px_w) * scale
    draw_h = float(px_h) * scale

    rl_img = Image(str(img_path), width=draw_w, height=draw_h)
    framed = Table([[rl_img]], colWidths=[draw_w + 2.4 * mm])
    framed.setStyle(
        TableStyle(
            [
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("BOX", (0, 0), (-1, -1), 0.4, BORDER_STRONG),
                ("BACKGROUND", (0, 0), (-1, -1), colors.white),
                ("TOPPADDING", (0, 0), (-1, -1), 0.8 * mm),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 0.8 * mm),
                ("LEFTPADDING", (0, 0), (-1, -1), 0.8 * mm),
                ("RIGHTPADDING", (0, 0), (-1, -1), 0.8 * mm),
            ]
        )
    )
    framed.hAlign = "CENTER"

    cap_match = _FIG_CAPTION_PREFIX_RE.match(caption.strip())
    if cap_match:
        cap_xml = f"<b>{escape(cap_match.group(1))}</b> {format_inline_markup(cap_match.group(2))}"
    else:
        cap_xml = format_inline_markup(caption)
    cap_para = Paragraph(cap_xml, styles["fig_caption"])

    return KeepTogether([Spacer(1, 1.0 * mm), framed, cap_para])


def parse_ieee_markdown(md_path: Path, styles: dict[str, ParagraphStyle]) -> list[Any]:
    """Parse IEEE Markdown into full-width title/tables/figures interspersed with two-column prose."""
    lines = md_path.read_text(encoding="utf-8").splitlines()
    story: list[Any] = []
    col_buf: list[Any] = []

    def _add_col_flowable(flowable: Any, is_heading: bool = False) -> None:
        if is_heading:
            flowable._is_ieee_heading = True
        col_buf.append(flowable)

    def _flush_columns() -> None:
        if not col_buf:
            return
        story.append(
            IeeeBalancedColumns(
                list(col_buf),
                nCols=2,
                needed=48,
                spaceBefore=0,
                spaceAfter=1,
                leftPadding=0,
                rightPadding=0,
                topPadding=0,
                bottomPadding=0,
                innerPadding=COL_GAP,
            )
        )
        col_buf.clear()

    # Extract Title, Authors, Affiliation, Abstract, and Index Terms into clean IEEE top span.
    title_text = ""
    author_lines: list[str] = []
    abstract_paras: list[str] = []
    index_terms_text = ""

    idx = 0
    while idx < len(lines):
        s = lines[idx].strip()
        if s.startswith("# ") and not title_text:
            title_text = s[2:].strip()
            idx += 1
            while idx < len(lines) and lines[idx].strip() != "---":
                al = lines[idx].strip()
                if al:
                    author_lines.append(al)
                idx += 1
            break
        idx += 1

    while idx < len(lines):
        s = lines[idx].strip()
        if s == "## Abstract":
            idx += 1
            while idx < len(lines) and lines[idx].strip() != "---":
                al = lines[idx].strip()
                if al.startswith("**Index Terms**"):
                    index_terms_text = al
                elif al:
                    abstract_paras.append(al)
                idx += 1
            idx += 1
            break
        idx += 1

    story.append(Paragraph("IEEE ACCESS / TRANSACTIONS FORMAT PREPRINT (NOVEMBER 2026)", styles["kicker"]))
    story.append(Paragraph(format_inline_markup(title_text), styles["title"]))
    if author_lines:
        story.append(Paragraph(format_inline_markup(author_lines[0]), styles["authors"]))
    if len(author_lines) > 1:
        affil = "  |  ".join(author_lines[1:])
        story.append(Paragraph(format_inline_markup(affil), styles["affiliation"]))

    abs_body = " ".join(abstract_paras).strip()
    abs_box_rows = [
        [
            Paragraph(
                f"<b><i>Abstract</i>—</b>{format_inline_markup(abs_body)}",
                styles["abstract"],
            )
        ]
    ]
    if index_terms_text:
        cleaned_terms = re.sub(r"^\*\*Index Terms\*\*\s*[—-]?\s*", "", index_terms_text)
        abs_box_rows.append(
            [
                Paragraph(
                    f"<b><i>Index Terms</i>—</b>{format_inline_markup(cleaned_terms)}",
                    styles["index_terms"],
                )
            ]
        )

    abs_box = Table(abs_box_rows, colWidths=[CONTENT_W])
    abs_box.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), BG_CANVAS),
                ("LINEABOVE", (0, 0), (-1, 0), 1.2, ACCENT_BLUE),
                ("LINEBELOW", (0, -1), (-1, -1), 0.9, INK),
                ("TOPPADDING", (0, 0), (-1, -1), 3.6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3.6),
                ("LEFTPADDING", (0, 0), (-1, -1), 6.0),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6.0),
            ]
        )
    )
    story.append(abs_box)
    story.append(Spacer(1, 2.0 * mm))
    story.append(NextPageTemplate("BodyPage"))

    in_references = False
    para_buf: list[str] = []
    pending_table_title: list[str] = []

    def _flush_para() -> None:
        nonlocal pending_table_title
        if not para_buf:
            return
        joined = " ".join(part.strip() for part in para_buf).strip()
        para_buf.clear()
        if not joined:
            return

        if joined.startswith("**TABLE "):
            pending_table_title = [joined]
            return

        if joined.startswith("*") and joined.endswith("*") and not joined.startswith("**"):
            _add_col_flowable(Paragraph(format_inline_markup(joined), styles["table_note"]))
            return

        _add_col_flowable(Paragraph(format_inline_markup(joined), styles["body"]))

    i = idx
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            _flush_para()
            i += 1
            continue

        if stripped == "---":
            _flush_para()
            i += 1
            continue

        img_match = _IMAGE_RE.match(stripped)
        if img_match:
            _flush_para()
            _flush_columns()
            caption_txt, rel_img = img_match.group(1), img_match.group(2)
            story.append(_build_ieee_figure(caption_txt, rel_img, md_path.parent, styles))
            i += 1
            continue

        if stripped.startswith("|") and i + 1 < len(lines) and _ALIGN_RE.match(lines[i + 1].strip()):
            _flush_para()
            _flush_columns()
            header_cells = _split_table_row(lines[i])
            align_raw = _split_table_row(lines[i + 1])
            aligns: list[str] = []
            for tok in align_raw:
                t = tok.strip()
                if t.startswith(":") and t.endswith(":"):
                    aligns.append("center")
                elif t.endswith(":"):
                    aligns.append("right")
                else:
                    aligns.append("left")
            i += 2
            body_rows: list[list[str]] = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                body_rows.append(_split_table_row(lines[i]))
                i += 1

            # Capture an immediately following italic table footnote cleanly with the table.
            trailing_note_lines: list[str] = []
            look = i
            while look < len(lines) and not lines[look].strip():
                look += 1
            if look < len(lines):
                cand = lines[look].strip()
                if cand.startswith("*") and not cand.startswith("**"):
                    note_buf = [cand]
                    k = look + 1
                    while (
                        k < len(lines)
                        and lines[k].strip()
                        and not lines[k].strip().startswith("#")
                        and not lines[k].strip().startswith("|")
                    ):
                        note_buf.append(lines[k].strip())
                        if lines[k].strip().endswith("*"):
                            k += 1
                            break
                        k += 1
                    merged_note = " ".join(note_buf).strip()
                    if merged_note.startswith("*") and merged_note.endswith("*"):
                        trailing_note_lines = [merged_note]
                        i = k

            tbl = _build_ieee_table(header_cells, aligns, body_rows)
            block_items: list[Any] = [Spacer(1, 0.9 * mm)]
            if pending_table_title:
                raw_title = pending_table_title[0]
                pending_table_title.clear()
                parts = [p.strip() for p in re.split(r"\*\*\s+\*\*", raw_title)]
                if len(parts) >= 2:
                    t_num = parts[0].strip("*")
                    t_sub = parts[1].strip("*")
                    block_items.append(Paragraph(escape(t_num), styles["table_title"]))
                    block_items.append(Paragraph(format_inline_markup(t_sub), styles["table_subtitle"]))
                else:
                    clean_title = raw_title.strip().strip("*").strip()
                    if ":" in clean_title and clean_title.upper().startswith("TABLE "):
                        t_num, t_sub = [x.strip() for x in clean_title.split(":", 1)]
                        block_items.append(Paragraph(escape(t_num), styles["table_title"]))
                        block_items.append(Paragraph(format_inline_markup(t_sub), styles["table_subtitle"]))
                    else:
                        block_items.append(Paragraph(format_inline_markup(raw_title), styles["table_title"]))
            block_items.append(tbl)
            if trailing_note_lines:
                block_items.append(
                    Paragraph(format_inline_markup(trailing_note_lines[0]), styles["table_note"])
                )
            block_items.append(Spacer(1, 1.4 * mm))

            if len(body_rows) <= 12:
                story.append(KeepTogether(block_items))
            else:
                story.extend(block_items)
            continue

        if stripped.startswith("## "):
            _flush_para()
            heading_txt = stripped[3:].strip()
            in_references = heading_txt.upper() == "REFERENCES"
            _add_col_flowable(
                Paragraph(format_inline_markup(heading_txt.upper()), styles["h1_ieee"]),
                is_heading=True,
            )
            i += 1
            continue

        if stripped.startswith("### "):
            _flush_para()
            _add_col_flowable(
                Paragraph(format_inline_markup(stripped[4:].strip()), styles["h2_ieee"]),
                is_heading=True,
            )
            i += 1
            continue

        ref_match = _REF_RE.match(stripped)
        if in_references and ref_match:
            _flush_para()
            ref_num, ref_body = ref_match.group(1), ref_match.group(2)
            _add_col_flowable(
                Paragraph(
                    f"[{escape(ref_num)}] {format_inline_markup(ref_body)}",
                    styles["ref_item"],
                )
            )
            i += 1
            continue

        ord_match = _ORDERED_RE.match(line)
        if ord_match:
            _flush_para()
            num_str, item_body = ord_match.group(2), ord_match.group(3)
            _add_col_flowable(
                Paragraph(
                    f"<b>{escape(num_str)}.</b> {format_inline_markup(item_body)}",
                    styles["bullet"],
                )
            )
            i += 1
            continue

        bul_match = _BULLET_RE.match(line)
        if bul_match:
            _flush_para()
            item_body = bul_match.group(2)
            _add_col_flowable(
                Paragraph(
                    f"\u2022 {format_inline_markup(item_body)}",
                    styles["bullet"],
                )
            )
            i += 1
            continue

        if stripped.startswith("**TABLE ") and line.endswith("  "):
            _flush_para()
            next_line = lines[i + 1].strip() if i + 1 < len(lines) else ""
            if next_line.startswith("**"):
                pending_table_title = [f"{stripped} {next_line}"]
                i += 2
                continue

        para_buf.append(stripped)
        i += 1

    _flush_para()
    _flush_columns()
    return story


def _draw_first_page_chrome(canvas: Any, _doc: Any) -> None:
    """Draw first-page IEEE preprint footer and page number."""
    canvas.saveState()
    y_ftr = 0.34 * inch
    canvas.setStrokeColor(BORDER_STRONG)
    canvas.setLineWidth(0.45)
    canvas.line(MARGIN_L, y_ftr + 7.5, PAGE_W - MARGIN_R, y_ftr + 7.5)
    canvas.setFont("Times", 7.4)
    canvas.setFillColor(TEXT_MUTED)
    canvas.drawString(
        MARGIN_L,
        y_ftr,
        "DUT Faculty of Information Technology — Machine Learning & Applications Benchmark (2026)",
    )
    canvas.setFont("Times-Bold", 7.6)
    canvas.setFillColor(INK)
    canvas.drawRightString(PAGE_W - MARGIN_R, y_ftr, "Page 1")
    canvas.restoreState()


def _draw_body_page_chrome(canvas: Any, _doc: Any) -> None:
    """Draw running IEEE header, subtle divider, and page number for Pages 2..N."""
    canvas.saveState()
    page_num = canvas.getPageNumber()

    y_hdr = PAGE_H - 0.38 * inch
    canvas.setFont("Times-Italic", 7.5)
    canvas.setFillColor(TEXT_MUTED)
    canvas.drawString(
        MARGIN_L,
        y_hdr,
        "CA-MS-MobileNetV2: Hot-Rolled Steel Surface Defect Classification under Conveyor Stress",
    )
    canvas.setFont("Times-Bold", 7.5)
    canvas.setFillColor(INK)
    canvas.drawRightString(PAGE_W - MARGIN_R, y_hdr, f"Page {page_num}")
    canvas.setStrokeColor(BORDER_STRONG)
    canvas.setLineWidth(0.45)
    canvas.line(MARGIN_L, y_hdr - 3.0, PAGE_W - MARGIN_R, y_hdr - 3.0)

    y_ftr = 0.34 * inch
    canvas.line(MARGIN_L, y_ftr + 7.5, PAGE_W - MARGIN_R, y_ftr + 7.5)
    canvas.setFont("Times", 7.3)
    canvas.setFillColor(TEXT_MUTED)
    canvas.drawString(MARGIN_L, y_ftr, "22-Run 80-Epoch Scratch Benchmark | Seeds 42, 123, 2026")
    canvas.drawRightString(PAGE_W - MARGIN_R, y_ftr, "IEEE Two-Column Manuscript")
    canvas.restoreState()


def render_pdf_pages_to_png(pdf_path: Path, pages_dir: Path, dpi: int = 165) -> list[Path]:
    """Render every page of the generated IEEE PDF into page_NN.png previews for the viewer."""
    pages_dir.mkdir(parents=True, exist_ok=True)
    rendered: list[Path] = []
    expected_names: set[str] = set()
    zoom = float(dpi) / 72.0
    mat = pymupdf.Matrix(zoom, zoom)
    with pymupdf.open(str(pdf_path)) as pdf_doc:
        for idx, page in enumerate(pdf_doc, start=1):
            pix = page.get_pixmap(matrix=mat, alpha=False)
            out_png = pages_dir / f"page_{idx:02d}.png"
            expected_names.add(out_png.name)
            pix.save(str(out_png))
            rendered.append(out_png)
    for stale in pages_dir.glob("page_*.png"):
        if stale.name not in expected_names:
            try:
                stale.unlink()
            except PermissionError:
                pass
    return rendered


def build_ieee_pdf(
    md_path: Path,
    pdf_path: Path,
    pages_dir: Path | None = DEFAULT_PAGES_DIR,
    render_dpi: int = 165,
) -> tuple[Path, list[Path]]:
    """Compile two-column IEEE manuscript PDF and optionally render PNG page previews."""
    if not md_path.is_file():
        raise FileNotFoundError(f"Markdown manuscript not found: {md_path}")

    register_ieee_fonts()
    styles = build_ieee_styles()
    story = parse_ieee_markdown(md_path, styles)

    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    main_frame = Frame(
        MARGIN_L,
        MARGIN_B,
        CONTENT_W,
        PAGE_H - MARGIN_T - MARGIN_B,
        leftPadding=0,
        rightPadding=0,
        topPadding=0,
        bottomPadding=0,
        id="ieee_main_frame",
    )
    doc = BaseDocTemplate(
        str(pdf_path),
        pagesize=letter,
        title="Lightweight CA-MS-MobileNetV2 for Hot-Rolled Steel Surface Defect Classification",
        author="Machine Learning & Applications Research Group",
        pageTemplates=[
            PageTemplate(id="FirstPage", frames=[main_frame], onPage=_draw_first_page_chrome),
            PageTemplate(id="BodyPage", frames=[main_frame], onPage=_draw_body_page_chrome),
        ],
    )
    doc.build(story)

    rendered_pages: list[Path] = []
    if pages_dir is not None:
        rendered_pages = render_pdf_pages_to_png(pdf_path, pages_dir, dpi=render_dpi)
    return pdf_path, rendered_pages


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for IEEE PDF generation and preview page rendering."""
    parser = argparse.ArgumentParser(description="Build two-column IEEE PDF and page PNGs.")
    parser.add_argument("--md", type=Path, default=DEFAULT_MD_PATH, help="Source IEEE Markdown file.")
    parser.add_argument("--pdf", type=Path, default=DEFAULT_PDF_PATH, help="Destination PDF path.")
    parser.add_argument(
        "--pages-dir",
        type=Path,
        default=DEFAULT_PAGES_DIR,
        help="Output folder for rendered page_NN.png images.",
    )
    parser.add_argument("--dpi", type=int, default=165, help="DPI for rendered viewer page PNGs.")
    return parser.parse_args()


def main() -> int:
    """CLI entrypoint."""
    args = parse_args()
    out_pdf, page_pngs = build_ieee_pdf(
        md_path=args.md,
        pdf_path=args.pdf,
        pages_dir=args.pages_dir,
        render_dpi=args.dpi,
    )
    print(
        f"[OK] Built IEEE PDF: {out_pdf} ({out_pdf.stat().st_size:,} bytes, {len(page_pngs)} pages)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
