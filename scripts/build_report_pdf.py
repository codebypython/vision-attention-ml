"""Build publication-grade Vietnamese PDF report from reports/Bao_Cao_Do_An.md using ReportLab."""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    HRFlowable,
    Image,
    KeepTogether,
    NextPageTemplate,
    PageBreak,
    PageTemplate,
    Paragraph,
    Preformatted,
    Spacer,
    Table,
    TableStyle,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MD_PATH = PROJECT_ROOT / "reports" / "Bao_Cao_Do_An.md"
DEFAULT_PDF_PATH = PROJECT_ROOT / "reports" / "Bao_Cao_Do_An.pdf"

PAGE_W, PAGE_H = A4
MARGIN_L = 18 * mm
MARGIN_R = 16 * mm
MARGIN_T = 22 * mm
MARGIN_B = 19 * mm
CONTENT_W = PAGE_W - MARGIN_L - MARGIN_R

NAVY = colors.HexColor("#0F172A")
BLUE_ACCENT = colors.HexColor("#0284C7")
BLUE_DARK = colors.HexColor("#1E3A8A")
SLATE_TEXT = colors.HexColor("#1E293B")
SLATE_MUTED = colors.HexColor("#64748B")
BORDER_LIGHT = colors.HexColor("#CBD5E1")
BG_ZEBRA = colors.HexColor("#F8FAFC")
BG_HIGHLIGHT = colors.HexColor("#EFF6FF")
BG_CODE = colors.HexColor("#F1F5F9")

_CODE_TOKEN_FMT = "\ue000CODE{idx}\ue000"
_CODE_SPAN_RE = re.compile(r"`([^`]+)`")
_BOLD_RE = re.compile(r"\*\*([^\s*](?:.*?[^\s*])?)\*\*")
_ITALIC_RE = re.compile(r"(?<!\*)\*([^\s*](?:[^*]*?[^\s*])?)\*(?!\*)")
_IMAGE_RE = re.compile(r"^!\[([^\]]*)\]\(([^)]+)\)\s*\Z")
_ORDERED_RE = re.compile(r"^(\s*)(\d+)\.\s+(.*)\Z")
_BULLET_RE = re.compile(r"^(\s*)[-*]\s+(.*)\Z")
_REF_RE = re.compile(r"^\[(\d+)\]\s+(.*)\Z")
_ALIGN_RE = re.compile(r"^\|?(?:\s*:?-+:?\s*\|)+\s*\Z")


def register_windows_unicode_fonts() -> None:
    """Register Windows Arial and Consolas TrueType fonts for full Vietnamese diacritics."""
    fonts_dir = Path(r"C:\Windows\Fonts")
    font_files = {
        "Arial": fonts_dir / "arial.ttf",
        "Arial-Bold": fonts_dir / "arialbd.ttf",
        "Arial-Italic": fonts_dir / "ariali.ttf",
        "Arial-BoldItalic": fonts_dir / "arialbi.ttf",
        "Consolas": fonts_dir / "consola.ttf",
        "Consolas-Bold": fonts_dir / "consolab.ttf",
    }
    for font_name, font_path in font_files.items():
        if not font_path.is_file():
            raise FileNotFoundError(f"Required Unicode TrueType font not found: {font_path}")
        pdfmetrics.registerFont(TTFont(font_name, str(font_path)))

    pdfmetrics.registerFontFamily(
        "Arial",
        normal="Arial",
        bold="Arial-Bold",
        italic="Arial-Italic",
        boldItalic="Arial-BoldItalic",
    )
    pdfmetrics.registerFontFamily(
        "Consolas",
        normal="Consolas",
        bold="Consolas-Bold",
        italic="Consolas",
        boldItalic="Consolas-Bold",
    )


def build_styles() -> dict[str, ParagraphStyle]:
    """Create consistent academic typography styles using Unicode Arial and Consolas."""
    return {
        "cover_kicker": ParagraphStyle(
            "cover_kicker",
            fontName="Arial-Bold",
            fontSize=10.5,
            leading=14,
            textColor=BLUE_ACCENT,
            spaceAfter=8,
        ),
        "cover_title": ParagraphStyle(
            "cover_title",
            fontName="Arial-Bold",
            fontSize=19.5,
            leading=26,
            textColor=NAVY,
            spaceAfter=10,
        ),
        "cover_subtitle": ParagraphStyle(
            "cover_subtitle",
            fontName="Arial-Italic",
            fontSize=11.0,
            leading=16,
            textColor=SLATE_MUTED,
            spaceAfter=14,
        ),
        "cover_card_title": ParagraphStyle(
            "cover_card_title",
            fontName="Arial-Bold",
            fontSize=10.5,
            leading=14,
            textColor=colors.white,
        ),
        "cover_card_body": ParagraphStyle(
            "cover_card_body",
            fontName="Arial",
            fontSize=9.1,
            leading=12.6,
            textColor=SLATE_TEXT,
        ),
        "h1": ParagraphStyle(
            "h1",
            fontName="Arial-Bold",
            fontSize=14.5,
            leading=19.5,
            textColor=NAVY,
            spaceBefore=3,
            spaceAfter=6,
            keepWithNext=True,
        ),
        "h2": ParagraphStyle(
            "h2",
            fontName="Arial-Bold",
            fontSize=11.8,
            leading=16,
            textColor=BLUE_DARK,
            spaceBefore=9,
            spaceAfter=4,
            keepWithNext=True,
        ),
        "h3": ParagraphStyle(
            "h3",
            fontName="Arial-Bold",
            fontSize=10.3,
            leading=14.5,
            textColor=NAVY,
            spaceBefore=7,
            spaceAfter=3,
            keepWithNext=True,
        ),
        "body": ParagraphStyle(
            "body",
            fontName="Arial",
            fontSize=9.7,
            leading=13.8,
            textColor=SLATE_TEXT,
            alignment=TA_JUSTIFY,
            spaceAfter=4,
        ),
        "note": ParagraphStyle(
            "note",
            fontName="Arial-Italic",
            fontSize=9.0,
            leading=13,
            textColor=SLATE_MUTED,
            alignment=TA_LEFT,
            spaceAfter=5,
        ),
        "table_caption": ParagraphStyle(
            "table_caption",
            fontName="Arial-Bold",
            fontSize=9.3,
            leading=13,
            textColor=NAVY,
            alignment=TA_LEFT,
            spaceBefore=5,
            spaceAfter=3,
            keepWithNext=True,
        ),
        "fig_caption": ParagraphStyle(
            "fig_caption",
            fontName="Arial-Italic",
            fontSize=9.0,
            leading=12.5,
            textColor=SLATE_TEXT,
            alignment=TA_CENTER,
            spaceBefore=4,
            spaceAfter=8,
        ),
        "bullet": ParagraphStyle(
            "bullet",
            fontName="Arial",
            fontSize=9.6,
            leading=13.3,
            textColor=SLATE_TEXT,
            alignment=TA_LEFT,
            leftIndent=14,
            firstLineIndent=-9,
            spaceAfter=2.8,
        ),
        "sub_bullet": ParagraphStyle(
            "sub_bullet",
            fontName="Arial",
            fontSize=9.4,
            leading=13.5,
            textColor=SLATE_TEXT,
            alignment=TA_LEFT,
            leftIndent=26,
            firstLineIndent=-9,
            spaceAfter=3,
        ),
        "ref_item": ParagraphStyle(
            "ref_item",
            fontName="Arial",
            fontSize=9.3,
            leading=13.5,
            textColor=SLATE_TEXT,
            alignment=TA_LEFT,
            leftIndent=22,
            firstLineIndent=-22,
            spaceAfter=5,
        ),
        "code": ParagraphStyle(
            "code",
            fontName="Consolas",
            fontSize=8.0,
            leading=11.2,
            textColor=NAVY,
            alignment=TA_LEFT,
        ),
    }


def format_inline_markup(
    text: str,
    code_size: float = 8.8,
    code_color: str = "#0F172A",
) -> str:
    """Convert inline Markdown bold, italic, and backtick code to ReportLab XML without splitting tags."""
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
    """Strip inline Markdown delimiters for column width estimation."""
    cleaned = text.replace("<br>", "\n").replace("<br/>", "\n")
    cleaned = re.sub(r"[`*]", "", cleaned)
    return cleaned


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
) -> tuple[float, float, float, float, list[float]]:
    """Compute font size, paddings, and column widths using measured font metrics to avoid mid-word wraps."""
    num_cols = len(header)
    if num_cols <= 5:
        base_fs, pad_h, pad_v = 8.4, 5.0, 4.5
    elif num_cols <= 8:
        base_fs, pad_h, pad_v = 7.7, 3.6, 4.0
    elif num_cols <= 10:
        base_fs, pad_h, pad_v = 7.1, 2.8, 3.6
    else:
        base_fs, pad_h, pad_v = 6.2, 1.8, 3.2

    def _measure_col_bounds(fs: float, hpad: float) -> tuple[list[float], list[float]]:
        min_ws: list[float] = []
        pref_ws: list[float] = []
        for col_idx in range(num_cols):
            h_clean = _strip_md(header[col_idx])
            h_tokens = [tok for ln in h_clean.splitlines() for tok in ln.split()] or [""]
            c_tokens: list[str] = []
            c_lines: list[str] = []
            for row in rows:
                cell_txt = _strip_md(row[col_idx]) if col_idx < len(row) else ""
                for ln in cell_txt.splitlines():
                    c_lines.append(ln)
                    c_tokens.extend(ln.split())

            # Longest single unbreakable token in header/cells (skip long slash paths in wide descriptive cells)
            longest_tok_w = max(
                pdfmetrics.stringWidth(tok, "Arial-Bold", fs)
                for tok in (h_tokens + [t for t in c_tokens if len(t) <= 30 and "/" not in t])
            )
            # Also protect numeric Mean +/- Std headers or tight identifiers when columns <= 10
            if num_cols <= 10:
                max_h_line_w = max(
                    (pdfmetrics.stringWidth(ln, "Arial-Bold", fs) for ln in (h_clean.splitlines() or [""])),
                    default=0.0,
                )
                min_token_w = max(longest_tok_w, min(max_h_line_w, 62.0))
            else:
                min_token_w = longest_tok_w

            min_w = min_token_w + 2.0 * hpad + 2.5

            max_line_w = max(
                [pdfmetrics.stringWidth(ln, "Arial-Bold", fs) for ln in (h_clean.splitlines() or [""])]
                + [pdfmetrics.stringWidth(ln, "Arial", fs) for ln in c_lines]
            )
            pref_w = min(max_line_w + 2.0 * hpad + 3.0, CONTENT_W * 0.44)
            min_ws.append(min_w)
            pref_ws.append(max(pref_w, min_w))
        return min_ws, pref_ws

    font_size = base_fs
    min_ws, pref_ws = _measure_col_bounds(font_size, pad_h)
    while sum(min_ws) > CONTENT_W and font_size > 5.7:
        font_size -= 0.15
        pad_h = max(1.4, pad_h - 0.1)
        min_ws, pref_ws = _measure_col_bounds(font_size, pad_h)

    leading = font_size * 1.34
    if sum(min_ws) >= CONTENT_W:
        scale = CONTENT_W / sum(min_ws)
        col_widths = [w * scale for w in min_ws]
        return font_size, leading, pad_h, pad_v, col_widths

    if sum(pref_ws) <= CONTENT_W:
        extra = CONTENT_W - sum(pref_ws)
        weights = [max(w, 1.0) for w in pref_ws]
        w_sum = sum(weights)
        col_widths = [pw + extra * (wt / w_sum) for pw, wt in zip(pref_ws, weights)]
        return font_size, leading, pad_h, pad_v, col_widths

    # Distribute remaining budget above min_ws proportionally to (pref_w - min_w)
    remaining = CONTENT_W - sum(min_ws)
    slacks = [max(pw - mw, 0.0) for mw, pw in zip(min_ws, pref_ws)]
    slack_sum = sum(slacks)
    if slack_sum > 0:
        col_widths = [mw + remaining * (sl / slack_sum) for mw, sl in zip(min_ws, slacks)]
    else:
        col_widths = list(min_ws)
    return font_size, leading, pad_h, pad_v, col_widths


def _build_styled_table(
    header: list[str],
    aligns: list[str],
    rows: list[list[str]],
) -> Table:
    """Build an overflow-free ReportLab Table with wrapped Paragraph cells and adaptive widths."""
    num_cols = len(header)
    font_size, leading, pad_h, pad_v, col_widths = _compute_table_layout(header, rows)
    code_size = max(5.6, font_size - 0.4)

    align_map = {
        "left": TA_LEFT,
        "center": TA_CENTER,
        "right": TA_RIGHT,
    }

    table_data: list[list[Paragraph]] = []
    header_cells: list[Paragraph] = []
    for col_idx, h_text in enumerate(header):
        h_style = ParagraphStyle(
            f"th_{col_idx}",
            fontName="Arial-Bold",
            fontSize=font_size,
            leading=leading,
            textColor=colors.white,
            alignment=align_map.get(aligns[col_idx], TA_CENTER),
        )
        header_cells.append(
            Paragraph(
                format_inline_markup(h_text, code_size=code_size, code_color="#F8FAFC"),
                h_style,
            )
        )
    table_data.append(header_cells)

    highlight_rows: list[int] = []
    for r_idx, row in enumerate(rows, start=1):
        row_joined = " ".join(row)
        is_highlight = (
            "CA-MS-MobileNetV2 (Đề xuất)" in row_joined
            or "CA-MS-MobileNetV2 (Stage 4-6" in row_joined
            or "Config D:" in row_joined
            or "Tổng hợp nhất" in row_joined
        )
        if is_highlight:
            highlight_rows.append(r_idx)

        row_cells: list[Paragraph] = []
        for col_idx in range(num_cols):
            cell_raw = row[col_idx] if col_idx < len(row) else ""
            c_style = ParagraphStyle(
                f"td_{r_idx}_{col_idx}",
                fontName="Arial-Bold" if (is_highlight and col_idx == 0) else "Arial",
                fontSize=font_size,
                leading=leading,
                textColor=NAVY if is_highlight else SLATE_TEXT,
                alignment=align_map.get(aligns[col_idx], TA_LEFT),
            )
            row_cells.append(
                Paragraph(
                    format_inline_markup(cell_raw, code_size=code_size, code_color="#0F172A"),
                    c_style,
                )
            )
        table_data.append(row_cells)

    tbl = Table(table_data, colWidths=col_widths, repeatRows=1)
    style_cmds: list[Any] = [
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), pad_v),
        ("BOTTOMPADDING", (0, 0), (-1, -1), pad_v),
        ("LEFTPADDING", (0, 0), (-1, -1), pad_h),
        ("RIGHTPADDING", (0, 0), (-1, -1), pad_h),
        ("GRID", (0, 0), (-1, -1), 0.4, BORDER_LIGHT),
        ("LINEBELOW", (0, 0), (-1, 0), 1.2, BLUE_ACCENT),
    ]
    for r_idx in range(1, len(table_data)):
        if r_idx in highlight_rows:
            style_cmds.append(("BACKGROUND", (0, r_idx), (-1, r_idx), BG_HIGHLIGHT))
        elif r_idx % 2 == 0:
            style_cmds.append(("BACKGROUND", (0, r_idx), (-1, r_idx), BG_ZEBRA))
        else:
            style_cmds.append(("BACKGROUND", (0, r_idx), (-1, r_idx), colors.white))

    tbl.setStyle(TableStyle(style_cmds))
    return tbl


def _build_figure_block(
    caption: str,
    rel_path: str,
    md_dir: Path,
    styles: dict[str, ParagraphStyle],
) -> KeepTogether:
    """Embed a high-resolution PNG figure preserving aspect ratio together with its caption."""
    img_path = (md_dir / rel_path).resolve()
    if not img_path.is_file():
        raise FileNotFoundError(f"Embedded figure not found: {img_path}")

    with PILImage.open(img_path) as pil_img:
        px_w, px_h = pil_img.size

    max_w = CONTENT_W - 6 * mm
    max_h = 148 * mm
    scale = min(max_w / float(px_w), max_h / float(px_h))
    draw_w = float(px_w) * scale
    draw_h = float(px_h) * scale

    rl_img = Image(str(img_path), width=draw_w, height=draw_h)
    framed = Table([[rl_img]], colWidths=[draw_w + 4 * mm])
    framed.setStyle(
        TableStyle(
            [
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("BOX", (0, 0), (-1, -1), 0.5, BORDER_LIGHT),
                ("BACKGROUND", (0, 0), (-1, -1), colors.white),
                ("TOPPADDING", (0, 0), (-1, -1), 2 * mm),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2 * mm),
                ("LEFTPADDING", (0, 0), (-1, -1), 2 * mm),
                ("RIGHTPADDING", (0, 0), (-1, -1), 2 * mm),
            ]
        )
    )
    framed.hAlign = "CENTER"
    cap_para = Paragraph(format_inline_markup(caption), styles["fig_caption"])
    return KeepTogether([Spacer(1, 3 * mm), framed, cap_para, Spacer(1, 2 * mm)])


def _build_code_block(code_lines: list[str], styles: dict[str, ParagraphStyle]) -> Table:
    """Render a fenced code or mathematical derivation block in a styled container."""
    code_text = "\n".join(code_lines)
    pre = Preformatted(code_text, styles["code"])
    box = Table([[pre]], colWidths=[CONTENT_W])
    box.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), BG_CODE),
                ("LINEBEFORE", (0, 0), (0, -1), 2.5, BLUE_ACCENT),
                ("BOX", (0, 0), (-1, -1), 0.4, BORDER_LIGHT),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("LEFTPADDING", (0, 0), (-1, -1), 9),
                ("RIGHTPADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )
    return box


def _build_cover_story(styles: dict[str, ParagraphStyle]) -> list[Any]:
    """Create a structured Swiss-academic cover page matching verified metrics."""
    story: list[Any] = [
        Spacer(1, 4 * mm),
        Paragraph("BÁO CÁO KHOA HỌC ĐỒ ÁN MÔN HỌC HỌC MÁY VÀ ỨNG DỤNG", styles["cover_kicker"]),
        Paragraph(
            "PHÂN LOẠI KHUYẾT TẬT VI MÔ BỀ MẶT THÉP CÁN NÓNG TRÊN BĂNG CHUYỀN BẰNG MẠNG NƠ-RON TÍCH CHẬP SIÊU NHẸ CA-MS-MOBILENETV2",
            styles["cover_title"],
        ),
        Paragraph(
            "Hot-Rolled Steel Surface Micro-Defect Classification on High-Speed Conveyor Belts using Lightweight CA-MS-MobileNetV2",
            styles["cover_subtitle"],
        ),
        HRFlowable(width="100%", thickness=1.8, color=BLUE_ACCENT, spaceAfter=5 * mm),
    ]

    summary_rows = [
        [Paragraph("CHỈ SỐ CỐT LÕI VÀ ĐÓNG GÓP ĐƯỢC KIỂM CHỨNG", styles["cover_card_title"]), ""],
        [
            Paragraph("<b>Đóng góp Dữ liệu (Bảng 1)</b>", styles["cover_card_body"]),
            Paragraph(
                "2,850 ảnh gốc đa nguồn (1,800 NEU-DET + 700 Severstal + 350 X-SDD) -> 6,600 mẫu Train (BORDER_REFLECT_101, 0 rò rỉ); 3-seed Enriched F1 tăng từ 26.42% / 29.00% lên 86.45% (Config C) và 87.50% (Config D 3-Ch Fusion); Blur F1 tăng từ 54.03% lên 58.44%.",
                styles["cover_card_body"],
            ),
        ],
        [
            Paragraph("<b>Kiến trúc Đề xuất (Bảng 2)</b>", styles["cover_card_body"]),
            Paragraph(
                "CA-MS-MobileNetV2 (Channel-Split DW 3x3 + 5x5 & Coordinate Attention tại Stage 4-6): 2.612M Params, 0.338G FLOPs/MACs, file .pth 10.25 MB, tốc độ 21.86 ms/ảnh (46.0 FPS) trên RTX 3050 GPU (nhanh hơn CBAM 26.48 ms / 37.8 FPS).",
                styles["cover_card_body"],
            ),
        ],
        [
            Paragraph("<b>Độ bền & Tách biệt (Bảng 2, 4)</b>", styles["cover_card_body"]),
            Paragraph(
                "80-epoch 3-Seed Mean +/- Std: NEU_Clean F1 99.45 +/- 0.28% (đỉnh); Enriched F1 87.75 +/- 2.96% (đỉnh); Glare F1 98.52 +/- 0.70% (chỉ giảm -0.93%); Blur F1 62.01 +/- 1.18% (độ lệch chuẩn thấp gấp 9 lần CBAM +/- 10.68%); OvR ROC-AUC = 0.9534, PR-AP = 0.8767.",
                styles["cover_card_body"],
            ),
        ],
        [
            Paragraph("<b>Thẩm định Tái lập (Ch. 5)</b>", styles["cover_card_body"]),
            Paragraph(
                "22/22 checkpoint 80-epoch (FP32); 5 bảng chuẩn hóa (Tables 1-5); 12/12 biểu đồ IEEE 600 DPI (PNG + vector PDF); 2 Jupyter Notebooks tự chứa (0 phụ thuộc src/) vượt qua Clean-Room Run All (exit code 0).",
                styles["cover_card_body"],
            ),
        ],
    ]
    summary_tbl = Table(summary_rows, colWidths=[46 * mm, CONTENT_W - 46 * mm])
    summary_tbl.setStyle(
        TableStyle(
            [
                ("SPAN", (0, 0), (1, 0)),
                ("BACKGROUND", (0, 0), (1, 0), NAVY),
                ("BACKGROUND", (0, 1), (1, -1), BG_ZEBRA),
                ("BOX", (0, 0), (-1, -1), 0.7, BORDER_LIGHT),
                ("INNERGRID", (0, 1), (-1, -1), 0.4, BORDER_LIGHT),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 4.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
                ("LEFTPADDING", (0, 0), (-1, -1), 7),
                ("RIGHTPADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )
    story.append(summary_tbl)
    story.append(Spacer(1, 6 * mm))

    meta_rows = [
        [Paragraph("<b>Hạng mục</b>", styles["cover_card_body"]), Paragraph("<b>Đặc tả Thực nghiệm</b>", styles["cover_card_body"])],
        [Paragraph("Bài toán & Nhãn", styles["cover_card_body"]), Paragraph("Phân loại 6 lớp khuyết tật bề mặt thép cán nóng (crazing, inclusion, patches, pitted_surface, rolled-in_scale, scratches)", styles["cover_card_body"])],
        [Paragraph("Chuỗi mô hình đối chứng", styles["cover_card_body"]), Paragraph("MobileNetV2 (Baseline) -> CBAM-MobileNetV2 (Reference) -> CA-MS-MobileNetV2 (Proposed, Stage 4-6)", styles["cover_card_body"])],
        [Paragraph("Quy chuẩn huấn luyện", styles["cover_card_body"]), Paragraph("Train from Scratch (Kaiming He), 80 epochs (patience=0), AdamW (wd=5e-4), 5-ep Warmup + Cosine LR, val_loss tie-break, NCHW contiguous DataLoader, Seeds [42, 123, 2026]", styles["cover_card_body"])],
        [Paragraph("Phần cứng & Phần mềm", styles["cover_card_body"]), Paragraph("Python 3.11.9 | PyTorch 2.6.0+cu124 | NVIDIA GeForce RTX 3050 Laptop GPU | Intel64 CPU", styles["cover_card_body"])],
        [Paragraph("Thời điểm hoàn thiện", styles["cover_card_body"]), Paragraph("Tháng 11/2026", styles["cover_card_body"])],
    ]
    meta_tbl = Table(meta_rows, colWidths=[46 * mm, CONTENT_W - 46 * mm])
    meta_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), BG_HIGHLIGHT),
                ("BOX", (0, 0), (-1, -1), 0.5, BORDER_LIGHT),
                ("INNERGRID", (0, 0), (-1, -1), 0.4, BORDER_LIGHT),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 3.8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3.8),
                ("LEFTPADDING", (0, 0), (-1, -1), 7),
                ("RIGHTPADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )
    story.append(meta_tbl)
    story.append(NextPageTemplate("BodyPage"))
    story.append(PageBreak())
    return story


def parse_markdown_to_flowables(md_path: Path, styles: dict[str, ParagraphStyle]) -> list[Any]:
    """Parse reports/Bao_Cao_Do_An.md into ReportLab flowables starting after the cover header."""
    lines = md_path.read_text(encoding="utf-8").splitlines()
    story: list[Any] = _build_cover_story(styles)

    start_idx = 0
    for idx, line in enumerate(lines):
        if line.strip().startswith("## LỜI CẢM ƠN"):
            start_idx = idx
            break

    i = start_idx
    in_references = False
    para_buf: list[str] = []
    pending_table_caption: Paragraph | None = None

    def _flush_pending_caption() -> None:
        nonlocal pending_table_caption
        if pending_table_caption is not None:
            story.append(pending_table_caption)
            pending_table_caption = None

    def _flush_paragraph() -> None:
        nonlocal pending_table_caption
        if not para_buf:
            return
        joined = " ".join(part.strip() for part in para_buf).strip()
        para_buf.clear()
        if not joined:
            return
        if joined.startswith("**Bảng") and ":" in joined[:45]:
            _flush_pending_caption()
            pending_table_caption = Paragraph(format_inline_markup(joined), styles["table_caption"])
        elif joined.startswith("*(") and joined.endswith(")*"):
            _flush_pending_caption()
            story.append(Paragraph(format_inline_markup(joined), styles["note"]))
        else:
            _flush_pending_caption()
            story.append(Paragraph(format_inline_markup(joined), styles["body"]))

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            _flush_paragraph()
            i += 1
            continue

        if stripped == "---":
            _flush_paragraph()
            _flush_pending_caption()
            story.append(HRFlowable(width="100%", thickness=0.5, color=BORDER_LIGHT, spaceBefore=3, spaceAfter=5))
            i += 1
            continue

        if stripped.startswith("```"):
            _flush_paragraph()
            _flush_pending_caption()
            i += 1
            code_lines: list[str] = []
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            i += 1
            story.append(Spacer(1, 2 * mm))
            story.append(KeepTogether([_build_code_block(code_lines, styles)]))
            story.append(Spacer(1, 2.5 * mm))
            continue

        img_match = _IMAGE_RE.match(stripped)
        if img_match:
            _flush_paragraph()
            _flush_pending_caption()
            caption_txt, rel_img = img_match.group(1), img_match.group(2)
            story.append(_build_figure_block(caption_txt, rel_img, md_path.parent, styles))
            i += 1
            continue

        if stripped.startswith("|") and i + 1 < len(lines) and _ALIGN_RE.match(lines[i + 1].strip()):
            _flush_paragraph()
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

            tbl = _build_styled_table(header_cells, aligns, body_rows)
            cap = pending_table_caption
            pending_table_caption = None
            block_items: list[Any] = []
            if cap is not None:
                block_items.append(cap)
            block_items.append(tbl)
            block_items.append(Spacer(1, 3.5 * mm))

            # Keep compact tables together with their captions (and immediately preceding h2/h3) so headings never orphan
            if len(body_rows) <= 10:
                if (
                    story
                    and isinstance(story[-1], Paragraph)
                    and story[-1].style.name in ("h2", "h3")
                ):
                    block_items.insert(0, story.pop())
                story.append(KeepTogether(block_items))
            else:
                story.extend(block_items)
            continue

        if stripped.startswith("## "):
            _flush_paragraph()
            _flush_pending_caption()
            heading_txt = stripped[3:].strip()
            in_references = "TÀI LIỆU THAM KHẢO" in heading_txt.upper()
            if (
                heading_txt.startswith("CHƯƠNG ")
                or heading_txt.startswith("MỤC LỤC")
                or in_references
            ):
                story.append(PageBreak())
            story.append(
                KeepTogether(
                    [
                        Paragraph(format_inline_markup(heading_txt), styles["h1"]),
                        HRFlowable(width="100%", thickness=1.0, color=BLUE_ACCENT, spaceBefore=0, spaceAfter=5),
                    ]
                )
            )
            i += 1
            continue

        if stripped.startswith("### "):
            _flush_paragraph()
            _flush_pending_caption()
            story.append(Paragraph(format_inline_markup(stripped[4:].strip()), styles["h2"]))
            i += 1
            continue

        if stripped.startswith("#### "):
            _flush_paragraph()
            _flush_pending_caption()
            story.append(Paragraph(format_inline_markup(stripped[5:].strip()), styles["h3"]))
            i += 1
            continue

        ref_match = _REF_RE.match(stripped)
        if in_references and ref_match:
            _flush_paragraph()
            _flush_pending_caption()
            ref_num, ref_body = ref_match.group(1), ref_match.group(2)
            story.append(
                Paragraph(
                    f"<b>[{escape(ref_num)}]</b> {format_inline_markup(ref_body)}",
                    styles["ref_item"],
                )
            )
            i += 1
            continue

        ord_match = _ORDERED_RE.match(line)
        if ord_match:
            _flush_paragraph()
            _flush_pending_caption()
            indent, num_str, item_body = ord_match.group(1), ord_match.group(2), ord_match.group(3)
            style_key = "sub_bullet" if len(indent) >= 2 else "bullet"
            story.append(
                Paragraph(
                    f"<b>{escape(num_str)}.</b> {format_inline_markup(item_body)}",
                    styles[style_key],
                )
            )
            i += 1
            continue

        bul_match = _BULLET_RE.match(line)
        if bul_match:
            _flush_paragraph()
            _flush_pending_caption()
            indent, item_body = bul_match.group(1), bul_match.group(2)
            style_key = "sub_bullet" if len(indent) >= 2 else "bullet"
            bullet_char = "-" if style_key == "sub_bullet" else "\u2022"
            story.append(
                Paragraph(
                    f"{bullet_char} {format_inline_markup(item_body)}",
                    styles[style_key],
                )
            )
            i += 1
            continue

        para_buf.append(stripped)
        i += 1

    _flush_paragraph()
    _flush_pending_caption()
    return story


def _draw_cover_decor(canvas: Any, _doc: Any) -> None:
    """Draw clean executive accent bars on the cover page without page number."""
    canvas.saveState()
    canvas.setFillColor(NAVY)
    canvas.rect(0, PAGE_H - 9 * mm, PAGE_W, 9 * mm, stroke=0, fill=1)
    canvas.setFillColor(BLUE_ACCENT)
    canvas.rect(0, PAGE_H - 10.5 * mm, PAGE_W, 1.5 * mm, stroke=0, fill=1)
    canvas.setFillColor(NAVY)
    canvas.rect(0, 0, PAGE_W, 5 * mm, stroke=0, fill=1)
    canvas.restoreState()


def _draw_body_header_footer(canvas: Any, _doc: Any) -> None:
    """Draw running academic header and footer with Vietnamese font and page number."""
    canvas.saveState()
    page_num = canvas.getPageNumber()

    y_hdr = PAGE_H - 13 * mm
    canvas.setFont("Arial-Bold", 8.2)
    canvas.setFillColor(NAVY)
    canvas.drawString(MARGIN_L, y_hdr, "Đồ án Học máy & Ứng dụng  |  CA-MS-MobileNetV2")
    canvas.setFont("Arial", 8.2)
    canvas.setFillColor(SLATE_MUTED)
    canvas.drawRightString(PAGE_W - MARGIN_R, y_hdr, "Phân loại Khuyết tật Bề mặt Thép Cán nóng")
    canvas.setStrokeColor(BORDER_LIGHT)
    canvas.setLineWidth(0.5)
    canvas.line(MARGIN_L, y_hdr - 3, PAGE_W - MARGIN_R, y_hdr - 3)

    y_ftr = 11.5 * mm
    canvas.line(MARGIN_L, y_ftr + 9, PAGE_W - MARGIN_R, y_ftr + 9)
    canvas.setFont("Arial", 8.2)
    canvas.setFillColor(SLATE_MUTED)
    canvas.drawString(MARGIN_L, y_ftr, "Báo cáo Khoa học Đồ án (2026)")
    canvas.setFont("Arial-Bold", 8.2)
    canvas.setFillColor(NAVY)
    canvas.drawRightString(PAGE_W - MARGIN_R, y_ftr, f"Trang {page_num}")

    canvas.restoreState()


def build_pdf(md_path: Path, pdf_path: Path) -> Path:
    """Compile Markdown scientific report into styled Unicode A4 PDF."""
    if not md_path.is_file():
        raise FileNotFoundError(f"Markdown source not found: {md_path}")

    register_windows_unicode_fonts()
    styles = build_styles()
    story = parse_markdown_to_flowables(md_path, styles)

    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    frame = Frame(
        MARGIN_L,
        MARGIN_B,
        CONTENT_W,
        PAGE_H - MARGIN_T - MARGIN_B,
        leftPadding=0,
        rightPadding=0,
        topPadding=0,
        bottomPadding=0,
        id="main_frame",
    )
    doc = BaseDocTemplate(
        str(pdf_path),
        pagesize=A4,
        title="Phân loại Khuyết tật Vi mô Bề mặt Thép Cán nóng bằng CA-MS-MobileNetV2",
        author="Nhóm Đồ án Học máy và Ứng dụng",
        pageTemplates=[
            PageTemplate(id="CoverPage", frames=[frame], onPage=_draw_cover_decor),
            PageTemplate(id="BodyPage", frames=[frame], onPage=_draw_body_header_footer),
        ],
    )
    doc.build(story)
    return pdf_path


def parse_args() -> argparse.Namespace:
    """Parse CLI options."""
    parser = argparse.ArgumentParser(description="Build Vietnamese PDF scientific report.")
    parser.add_argument("--md", type=Path, default=DEFAULT_MD_PATH, help="Input Markdown file.")
    parser.add_argument("--pdf", type=Path, default=DEFAULT_PDF_PATH, help="Output PDF file.")
    return parser.parse_args()


def main() -> int:
    """CLI entrypoint."""
    args = parse_args()
    out_pdf = build_pdf(args.md, args.pdf)
    print(f"[OK] Built PDF report: {out_pdf} ({out_pdf.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
