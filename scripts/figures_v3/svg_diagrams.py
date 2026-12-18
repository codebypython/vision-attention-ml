"""Deep multi-panel vector SVG blueprints for pipeline and 4 team architectures."""

from __future__ import annotations

from pathlib import Path
from xml.sax.saxutils import escape

from .style import PALETTE, render_svg_batch


def _svg_header(w: int, h: int) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">\n'
        '<defs>\n'
        '  <style>\n'
        '    .t { font-family: "DejaVu Sans", "Segoe UI", Arial, sans-serif; fill: #0F172A; }\n'
        '    .sub { font-family: "DejaVu Sans", "Segoe UI", Arial, sans-serif; fill: #334155; }\n'
        '    .mono { font-family: "DejaVu Sans", "Segoe UI", Arial, sans-serif; fill: #1E293B; }\n'
        '    .bold { font-weight: 700; }\n'
        '    .semi { font-weight: 600; }\n'
        '  </style>\n'
        '  <marker id="arr-slate" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">\n'
        '    <path d="M 0 1.5 L 8 5 L 0 8.5 z" fill="#475569"/>\n'
        '  </marker>\n'
        '  <marker id="arr-navy" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">\n'
        '    <path d="M 0 1.5 L 8 5 L 0 8.5 z" fill="#1F5A8A"/>\n'
        '  </marker>\n'
        '  <marker id="arr-teal" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">\n'
        '    <path d="M 0 1.5 L 8 5 L 0 8.5 z" fill="#0F766E"/>\n'
        '  </marker>\n'
        '  <marker id="arr-ochre" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">\n'
        '    <path d="M 0 1.5 L 8 5 L 0 8.5 z" fill="#B45309"/>\n'
        '  </marker>\n'
        '  <marker id="arr-rose" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">\n'
        '    <path d="M 0 1.5 L 8 5 L 0 8.5 z" fill="#A62C5B"/>\n'
        '  </marker>\n'
        '  <marker id="arr-plum" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">\n'
        '    <path d="M 0 1.5 L 8 5 L 0 8.5 z" fill="#6B4C7A"/>\n'
        '  </marker>\n'
        '</defs>\n'
        f'<rect width="{w}" height="{h}" fill="#FFFFFF"/>\n'
    )


def _box(
    x: float,
    y: float,
    w: float,
    h: float,
    fill: str,
    stroke: str,
    sw: float = 1.5,
    rx: float = 8,
    dash: str = "",
) -> str:
    d_attr = f' stroke-dasharray="{dash}"' if dash else ""
    return (
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" '
        f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{d_attr}/>\n'
    )


def _txt(
    x: float,
    y: float,
    text: str,
    size: float = 11.0,
    cls: str = "t",
    anchor: str = "middle",
    fill: str | None = None,
) -> str:
    f_attr = f' fill="{fill}"' if fill else ""
    return f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" class="{cls}"{f_attr}>{escape(text)}</text>\n'


def _arrow(d: str, color: str = "#475569", marker: str = "arr-slate", sw: float = 1.6, dash: str = "") -> str:
    d_attr = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{sw}"{d_attr} marker-end="url(#{marker})"/>\n'


def _line(d: str, color: str = "#475569", sw: float = 1.6, dash: str = "") -> str:
    d_attr = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{sw}"{d_attr}/>\n'


def _op_circle(cx: float, cy: float, r: float, sym: str, stroke: str, fill: str = "#FFFFFF") -> str:
    return (
        f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="{fill}" stroke="{stroke}" stroke-width="1.8"/>\n'
        f'<text x="{cx}" y="{cy + 4.8}" font-size="14" text-anchor="middle" class="t bold" fill="{stroke}">{escape(sym)}</text>\n'
    )


def _panel_card(x: float, y: float, w: float, h: float, title: str, title_color: str = "#0F172A") -> str:
    out = _box(x, y, w, h, "#F8FAFC", "#CBD5E1", 1.3, 10)
    out += _txt(x + w / 2, y + 26, title, 13.0, "t bold", fill=title_color)
    out += _line(f"M {x + 16} {y + 38} L {x + w - 16} {y + 38}", "#E2E8F0", 1.1)
    return out


def _spec_rows(x: float, y: float, w: float, rows: list[tuple[str, str, str]]) -> str:
    out = ""
    row_h = 34
    gap = 8
    for idx, (k, v, vc) in enumerate(rows):
        ry = y + idx * (row_h + gap)
        out += _box(x, ry, w, row_h, "#FFFFFF", "#CBD5E1", 1.0, 6)
        out += _txt(x + 12, ry + 21, k, 10.5, "sub semi", anchor="start")
        out += _txt(x + w - 12, ry + 21, v, 10.8, "t bold", anchor="end", fill=vc)
    return out


def build_pipeline_fusion_svg() -> tuple[str, int, int]:
    """Build fig_arch_00_pipeline_fusion: 1240x470 end-to-end Fairness Contract diagram."""
    w, h = 1240, 470
    s = [_svg_header(w, h)]
    s.append(_txt(w / 2, 28, "Tổng quan Luồng Dữ liệu Đa nguồn, Tiền xử lý 3 Kênh và Hợp đồng Công bằng", 15.5, "t bold"))
    s.append(_txt(w / 2, 47, "Chuẩn hóa đồng nhất roi224-v1.0.0 — Huấn luyện từ đầu (weights=None) qua 3 hạt giống (42, 123, 2026)", 10.8, "sub"))

    # Column 1: Data Sources & Anti-leakage (x=18..258)
    s.append(_panel_card(18, 66, 240, 386, "(1) Dữ liệu & Chống rò rỉ", PALETTE["navy_stroke"]))
    sources = [
        ("NEU-DET (Chuẩn)", "1,800 ảnh | 6 lớp (300/lớp)", PALETTE["navy_fill"], PALETTE["navy_stroke"]),
        ("Severstal (+Làm giàu)", "4 lớp: Craz, Pat, Pit, Scr", PALETTE["teal_fill"], PALETTE["teal_stroke"]),
        ("X-SDD (+Làm giàu)", "2 lớp: Incl, Rolled-in Scale", PALETTE["ochre_fill"], PALETTE["ochre_stroke"]),
    ]
    for i, (t1, t2, fc, ec) in enumerate(sources):
        by = 118 + i * 74
        s.append(_box(34, by, 208, 56, fc, ec, 1.3, 7))
        s.append(_txt(138, by + 23, t1, 11.0, "t bold", fill=ec))
        s.append(_txt(138, by + 42, t2, 9.8, "sub"))
    s.append(_box(34, 348, 208, 86, "#FFFFFF", PALETTE["slate_stroke"], 1.4, 8))
    s.append(_txt(138, 371, "Group-Disjoint Split", 11.0, "t bold"))
    s.append(_txt(138, 390, "Khóa SHA256 (MANIFEST_LOCK)", 9.6, "sub"))
    s.append(_txt(138, 408, "Train Raw: 1,938 | Val: 342", 9.6, "mono"))
    s.append(_txt(138, 424, "0 rò rỉ origin_id giữa các tập", 9.6, "t bold", fill=PALETTE["teal"]))

    # Arrow Col 1 -> Col 2
    s.append(_arrow("M 258 256 L 284 256", PALETTE["navy_stroke"], "arr-navy", 1.8))

    # Column 2: 3-Channel Fusion & Reflect-101 (x=286..546)
    s.append(_panel_card(286, 66, 260, 386, "(2) Biểu diễn fusion_3ch", PALETTE["teal_stroke"]))
    chans = [
        ("Kênh 0: Grayscale Gốc", "Bảo toàn cường độ sáng bề mặt", PALETTE["slate_fill"], PALETTE["slate_stroke"]),
        ("Kênh 1: CLAHE (2.0, 8x8)", "Nổi bật rạn mảnh tương phản yếu", PALETTE["navy_fill"], PALETTE["navy_stroke"]),
        ("Kênh 2: Bilateral + Sobel", "Lọc hạt (d=5) + trích xuất biên", PALETTE["teal_fill"], PALETTE["teal_stroke"]),
    ]
    for i, (t1, t2, fc, ec) in enumerate(chans):
        by = 118 + i * 66
        s.append(_box(302, by, 228, 52, fc, ec, 1.3, 7))
        s.append(_txt(416, by + 21, t1, 10.6, "t bold", fill=ec))
        s.append(_txt(416, by + 39, t2, 9.5, "sub"))

    s.append(_box(302, 322, 228, 52, "#FFFFFF", PALETTE["slate_stroke"], 1.2, 7))
    s.append(_txt(416, 342, "Chuẩn hóa Z-score (train_aug)", 10.4, "t bold"))
    s.append(_txt(416, 360, "mu=[0.467, 0.491, 0.093]", 9.4, "mono"))

    s.append(_box(302, 384, 228, 52, PALETTE["ochre_fill"], PALETTE["ochre_stroke"], 1.3, 7))
    s.append(_txt(416, 405, "Tăng cường Reflect-101 (Offline)", 10.5, "t bold", fill=PALETTE["ochre"]))
    s.append(_txt(416, 423, "1,938 -> 6,600 ảnh (1,100/lớp)", 9.6, "sub"))

    # Arrow Col 2 -> Col 3
    s.append(_arrow("M 546 256 L 572 256", PALETTE["teal_stroke"], "arr-teal", 1.8))

    # Column 3: Fairness Contract & 4 Architectures (x=574..944)
    s.append(_panel_card(574, 66, 370, 386, "(3) Hợp đồng Công bằng (4 Họ Mô hình)", PALETTE["rose_stroke"]))
    s.append(_box(590, 114, 338, 66, "#FFFFFF", PALETTE["rose_stroke"], 1.3, 8, "5,3"))
    s.append(_txt(759, 134, "Khóa cứng Siêu tham số Dùng chung", 10.8, "t bold", fill=PALETTE["rose"]))
    s.append(_txt(759, 152, "weights=None | 80 Epoch | bs=32 | AdamW(1e-3, wd=5e-4)", 9.4, "mono"))
    s.append(_txt(759, 168, "Warmup 5 ep + Cosine (1e-5) | LS=0.05 | 3 Seeds", 9.4, "mono"))

    models = [
        ("CA-ResNet-18 (Phan Thị Như Ngọc)", "11.606M | 1.824G | CA3/CA4 + DropPath + Fusion", PALETTE["navy_fill"], PALETTE["navy"]),
        ("MSF-EffNet-B0 V5 (Nguyễn Thanh Huyền)", "4.263M | 0.444G | MSF 14x14 + DW3/5 + CA", PALETTE["teal_fill"], PALETTE["teal"]),
        ("MobileViT-S V9 Clean (Lê Nguyễn Châu Anh)", "5.511M (Deploy) | 1.472G | BlurPool+RepMS+DropPath", PALETTE["ochre_fill"], PALETTE["ochre"]),
        ("CA-MS-MobileNetV2 v2 (Nguyễn Trung Kiên)", "3.125M (Deploy) | 0.457G | BlurPool+RepMSDW+FastCA", PALETTE["rose_fill"], PALETTE["rose"]),
    ]
    for i, (m_t, m_s, fc, ec) in enumerate(models):
        by = 194 + i * 62
        s.append(_box(590, by, 338, 50, fc, ec, 1.4, 7))
        s.append(_txt(759, by + 20, m_t, 10.6, "t bold", fill=ec))
        s.append(_txt(759, by + 38, m_s, 9.5, "sub"))

    # Arrow Col 3 -> Col 4
    s.append(_arrow("M 944 256 L 970 256", PALETTE["rose_stroke"], "arr-rose", 1.8))

    # Column 4: Evaluation & Statistical Tests (x=972..1222)
    s.append(_panel_card(972, 66, 250, 386, "(4) Đánh giá & Kiểm định", PALETTE["plum_stroke"]))
    evals = [
        ("Test_NEU_Clean (360)", "Trong miền chuẩn sạch", PALETTE["navy_fill"], PALETTE["navy_stroke"]),
        ("Test_Enriched (210)", "Ngoài miền Severstal + X-SDD", PALETTE["teal_fill"], PALETTE["teal_stroke"]),
        ("Test_Blur 7px+11px (720)", "Stress nhòe băng chuyền", PALETTE["rose_fill"], PALETTE["rose_stroke"]),
        ("Test_Glare Amp=0.35 (360)", "Stress phản quang cục bộ", PALETTE["ochre_fill"], PALETTE["ochre_stroke"]),
    ]
    for i, (e1, e2, fc, ec) in enumerate(evals):
        by = 118 + i * 62
        s.append(_box(988, by, 218, 50, fc, ec, 1.3, 7))
        s.append(_txt(1097, by + 21, e1, 10.5, "t bold", fill=ec))
        s.append(_txt(1097, by + 38, e2, 9.5, "sub"))

    s.append(_box(988, 372, 218, 64, "#FFFFFF", PALETTE["plum_stroke"], 1.4, 8))
    s.append(_txt(1097, 393, "Chuẩn Kaggle Tesla T4", 10.6, "t bold", fill=PALETTE["plum"]))
    s.append(_txt(1097, 411, "Đánh giá đồng chuẩn 3 seeds", 9.6, "sub"))
    s.append(_txt(1097, 427, "McNemar + Bootstrap 95% CI", 9.5, "sub"))

    s.append("</svg>\n")
    return "".join(s), w, h


def build_resnet18_svg() -> tuple[str, int, int]:
    """Build fig_arch_01_resnet18: 1240x650 3-panel architecture blueprint."""
    w, h = 1240, 650
    s = [_svg_header(w, h)]
    s.append(_txt(w / 2, 28, "Kiến trúc Nâng cấp CA-ResNet-18 (Phan Thị Như Ngọc)", 15.5, "t bold", fill=PALETTE["navy"]))
    s.append(_txt(w / 2, 47, "ResNet-18 + DropPath (0.15) + Coordinate Attention (CA3/CA4) + Hợp nhất Stage 3-4 (768 -> 512)", 10.8, "sub"))

    # Panel (a) Macro Flow (x=18..438)
    s.append(_panel_card(18, 66, 420, 566, "(a) Luồng vĩ mô CA-ResNet-18", PALETTE["navy"]))
    stages = [
        ("Đầu vào [B, 3, 224, 224]", "Biểu diễn fusion_3ch (Z-score)", PALETTE["slate_fill"], PALETTE["slate_stroke"], 46),
        ("Stem: Conv 7x7 s=2 + BN + ReLU", "MaxPool 3x3 s=2 -> [64 x 56 x 56] (0.09%)", PALETTE["navy_fill"], PALETTE["navy_stroke"], 54),
        ("Stage 1: 2x BasicBlock (C=64)", "[64 x 56 x 56] | RF: 19->27 px | 1.27%", "#FFFFFF", PALETTE["navy_stroke"], 52),
        ("Stage 2: 2x DropPath BasicBlock (C=128)", "[128 x 28 x 28] | s=2 | 4.53%", "#FFFFFF", PALETTE["navy_stroke"], 52),
        ("Stage 3: 2x DropPath + CA3 (r=32)", "[256 x 14 x 14] | Nhánh p3 -> Fusion", "#FFFFFF", PALETTE["navy_stroke"], 52),
        ("Stage 4: 2x DropPath + CA4 (r=32)", "[512 x 7 x 7] | Nhánh p4 -> Grad-CAM", PALETTE["plum_fill"], PALETTE["plum_stroke"], 54),
        ("Linear(768->512)+BN+ReLU + Drop + FC", "Hợp nhất p3+p4 -> 6 lớp (426K params)", PALETTE["teal_fill"], PALETTE["teal_stroke"], 46),
    ]
    cy = 114
    centers_y = []
    for i, (t1, t2, fc, ec, bh) in enumerate(stages):
        s.append(_box(42, cy, 372, bh, fc, ec, 1.4, 7))
        s.append(_txt(228, cy + bh / 2 - 4, t1, 10.8, "t bold", fill=ec if ec != PALETTE["slate_stroke"] else PALETTE["ink"]))
        s.append(_txt(228, cy + bh / 2 + 13, t2, 9.6, "sub"))
        centers_y.append((cy, cy + bh))
        cy += bh + 20
    for i in range(len(centers_y) - 1):
        y1 = centers_y[i][1]
        y2 = centers_y[i + 1][0]
        s.append(_arrow(f"M 228 {y1} L 228 {y2}", PALETTE["navy_stroke"], "arr-navy", 1.5))

    # Panel (b) BasicBlock Micro-Anatomy (x=456..886)
    s.append(_panel_card(456, 66, 430, 566, "(b) Giải phẫu vi mô khối BasicBlock", PALETTE["navy"]))
    s.append(_box(560, 118, 222, 40, PALETTE["slate_fill"], PALETTE["slate_stroke"], 1.3, 7))
    s.append(_txt(671, 142, "Tensor đầu vào x [B, C_in, H, W]", 10.6, "t bold"))
    s.append(_arrow("M 671 158 L 671 190", PALETTE["navy_stroke"], "arr-navy", 1.6))

    # Main path blocks
    main_b = [
        ("Conv 3x3 (stride = s, pad = 1)", PALETTE["navy_fill"], PALETTE["navy_stroke"]),
        ("BatchNorm2d + ReLU", "#FFFBEB", PALETTE["ochre_stroke"]),
        ("Conv 3x3 (stride = 1, pad = 1)", PALETTE["navy_fill"], PALETTE["navy_stroke"]),
        ("BatchNorm2d", "#FFFFFF", PALETTE["slate_stroke"]),
    ]
    by = 192
    for idx, (label, fc, ec) in enumerate(main_b):
        s.append(_box(556, by, 230, 42, fc, ec, 1.4, 7))
        s.append(_txt(671, by + 25, label, 10.6, "t bold"))
        if idx < len(main_b) - 1:
            s.append(_arrow(f"M 671 {by + 42} L 671 {by + 60}", PALETTE["navy_stroke"], "arr-navy", 1.5))
        by += 62

    # Residual addition circle
    s.append(_arrow(f"M 671 {by - 20} L 671 {by + 8}", PALETTE["navy_stroke"], "arr-navy", 1.6))
    s.append(_op_circle(671, by + 24, 15, "+", PALETTE["navy_stroke"]))
    s.append(_arrow(f"M 671 {by + 39} L 671 {by + 64}", PALETTE["navy_stroke"], "arr-navy", 1.6))
    s.append(_box(576, by + 66, 190, 38, "#FFFBEB", PALETTE["ochre_stroke"], 1.4, 7))
    s.append(_txt(671, by + 89, "Hàm kích hoạt ReLU", 10.6, "t bold"))
    s.append(_arrow(f"M 671 {by + 104} L 671 {by + 128}", PALETTE["navy_stroke"], "arr-navy", 1.6))
    s.append(_box(556, by + 130, 230, 38, PALETTE["teal_fill"], PALETTE["teal_stroke"], 1.4, 7))
    s.append(_txt(671, by + 153, "Đầu ra y [B, C_out, H/s, W/s]", 10.5, "t bold", fill=PALETTE["teal"]))

    # Left Identity Skip (s=1)
    s.append(_arrow(f"M 560 138 L 494 138 L 494 {by + 24} L 656 {by + 24}", PALETTE["teal_stroke"], "arr-teal", 1.6, "5,3"))
    s.append('<text x="484" y="308" font-size="10.2" text-anchor="middle" class="t bold" fill="#0F766E" transform="rotate(-90 484 308)">Nhánh tắt đồng nhất I(x) khi s=1</text>\n')

    # Right Projection Skip (s=2)
    s.append(_line("M 782 138 L 832 138 L 832 280", PALETTE["plum_stroke"], 1.5, "5,3"))
    s.append(_box(792, 280, 82, 54, PALETTE["plum_fill"], PALETTE["plum_stroke"], 1.3, 6))
    s.append(_txt(833, 303, "Conv 1x1", 9.8, "t bold", fill=PALETTE["plum"]))
    s.append(_txt(833, 320, "s=2 + BN", 9.4, "sub"))
    s.append(_arrow(f"M 832 334 L 832 {by + 24} L 686 {by + 24}", PALETTE["plum_stroke"], "arr-plum", 1.5, "5,3"))

    # Panel (c) Specs & Inductive Bias (x=904..1222)
    s.append(_panel_card(904, 66, 318, 566, "(c) Tài nguyên & Đặc trưng quy nạp", PALETTE["navy"]))
    s.append(_spec_rows(920, 120, 286, [
        ("Tổng số tham số", "11.606M", PALETTE["navy"]),
        ("Chi phí tính toán (MACs)", "1.824G", PALETTE["navy"]),
        ("Dung lượng checkpoint", "44.36 MB", PALETTE["slate_dark"]),
        ("Độ trễ Kaggle Tesla T4", "3.79 ms", PALETTE["teal"]),
        ("DropPath / CA3-CA4", "0.15 / r=32", PALETTE["navy"]),
        ("Test_NEU_Clean (3 seeds)", "99.81 +/- 0.16%", PALETTE["navy"]),
        ("Test_Enriched (3 seeds)", "88.14 +/- 2.65%", PALETTE["teal"]),
        ("Test_Blur / Glare", "68.64% / 99.54%", PALETTE["teal"]),
    ]))
    s.append(_box(920, 466, 286, 150, PALETTE["navy_fill"], PALETTE["navy_stroke"], 1.4, 8))
    s.append(_txt(1063, 490, "Phân tích Thực nghiệm", 11.5, "t bold", fill=PALETTE["navy"]))
    s.append(_txt(934, 514, "• Dẫn đầu Test_Glare (99.54%) và tốc", 10.0, "sub", anchor="start"))
    s.append(_txt(934, 532, "  độ GPU (3.79 ms T4), Enriched +2.51 pp.", 10.0, "sub", anchor="start"))
    s.append(_txt(934, 554, "• Đánh đổi: CA3 (nén 32:1) trước", 10.0, "sub", anchor="start"))
    s.append(_txt(934, 572, "  layer4 làm Blur giảm -6.50 pp so", 10.0, "sub", anchor="start"))
    s.append(_txt(934, 590, "  với ResNet-18 gốc (75.14%).", 10.0, "sub", anchor="start"))

    s.append("</svg>\n")
    return "".join(s), w, h


def build_efficientnet_b0_svg() -> tuple[str, int, int]:
    """Build fig_arch_02_efficientnet_b0: 1240x650 3-panel architecture blueprint."""
    w, h = 1240, 650
    s = [_svg_header(w, h)]
    s.append(_txt(w / 2, 28, "Kiến trúc Nâng cấp MSF-EfficientNet-B0 V5 (Nguyễn Thanh Huyền)", 15.5, "t bold", fill=PALETTE["teal"]))
    s.append(_txt(w / 2, 47, "Hợp nhất đa tỷ lệ tại 14x14 (Stages 3, 5, 8) + MultiScaleFuse (DW 3x3 + DW 5x5) + Coordinate Attention (r=8)", 10.8, "sub"))

    # Panel (a) Macro Flow (x=18..438)
    s.append(_panel_card(18, 66, 420, 566, "(a) Luồng vĩ mô MSF-EfficientNet-B0 V5", PALETTE["teal"]))
    stages = [
        ("Đầu vào [B, 3, 224, 224]", "Biểu diễn fusion_3ch (Z-score)", PALETTE["slate_fill"], PALETTE["slate_stroke"], 44),
        ("Stem + Stages 1-3 (MBConv)", "f3 [40x28x28] -> proj3 + AvgPool -> 96x14^2", PALETTE["navy_fill"], PALETTE["navy_stroke"], 48),
        ("Stages 4-5 + CA5 (r=8)", "f5 [112x14x14] -> proj5 (DW 3x3) -> 96x14^2", PALETTE["teal_fill"], PALETTE["teal_stroke"], 46),
        ("Stages 6-8 (MBConv6 + Conv1x1)", "f8 [1280x7x7] -> proj8 + Upsample -> 96x14^2", PALETTE["teal_fill"], PALETTE["teal_stroke"], 50),
        ("Concat [288x14x14] + MultiScaleFuse", "Split 144|144 (DW 3x3 + DW 5x5) -> 256x14^2", PALETTE["ochre_fill"], PALETTE["ochre_stroke"], 50),
        ("CoordAtt (256, r=8) + Downsample", "DW 3x3 + AvgPool s=2 -> [256 x 7 x 7]", PALETTE["teal_fill"], PALETTE["teal_stroke"], 52),
        ("GAP + Drop(0.2) + Linear (256 -> 6)", "Đầu ra 6 lớp chuẩn (Single CE Loss)", PALETTE["navy_fill"], PALETTE["navy_stroke"], 50),
    ]
    cy = 114
    ys = []
    for t1, t2, fc, ec, bh in stages:
        s.append(_box(42, cy, 372, bh, fc, ec, 1.4, 7))
        s.append(_txt(228, cy + bh / 2 - 4, t1, 10.6, "t bold", fill=ec if ec != PALETTE["slate_stroke"] else PALETTE["ink"]))
        s.append(_txt(228, cy + bh / 2 + 13, t2, 9.5, "sub"))
        ys.append((cy, cy + bh))
        cy += bh + 22
    for i in range(len(ys) - 1):
        s.append(_arrow(f"M 228 {ys[i][1]} L 228 {ys[i + 1][0]}", PALETTE["teal_stroke"], "arr-teal", 1.5))

    # Panel (b) Micro-Anatomy MBConv6 + SE (x=456..886)
    s.append(_panel_card(456, 66, 430, 566, "(b) Giải phẫu vi mô khối MBConv6 + SE", PALETTE["teal"]))
    s.append(_box(518, 114, 196, 36, PALETTE["slate_fill"], PALETTE["slate_stroke"], 1.3, 7))
    s.append(_txt(616, 136, "Đầu vào [B, C, H, W]", 10.5, "t bold"))
    s.append(_arrow("M 616 150 L 616 172", PALETTE["teal_stroke"], "arr-teal", 1.5))

    s.append(_box(504, 174, 224, 40, PALETTE["navy_fill"], PALETTE["navy_stroke"], 1.4, 7))
    s.append(_txt(616, 198, "Expand Conv 1x1 (C -> 6C) + SiLU", 10.2, "t bold"))
    s.append(_arrow("M 616 214 L 616 236", PALETTE["teal_stroke"], "arr-teal", 1.5))

    s.append(_box(504, 238, 224, 42, PALETTE["teal_fill"], PALETTE["teal_stroke"], 1.4, 7))
    s.append(_txt(616, 263, "DWConv kxk (3x3 / 5x5) + BN + SiLU", 10.2, "t bold"))
    s.append(_arrow("M 616 280 L 616 364", PALETTE["teal_stroke"], "arr-teal", 1.5))

    # SE side branch (right side x=744..874)
    s.append(_box(742, 238, 132, 166, "#FFFBEB", PALETTE["ochre_stroke"], 1.3, 8, "4,3"))
    s.append(_txt(808, 258, "Nhánh SE (r=4)", 10.2, "t bold", fill=PALETTE["ochre"]))
    s.append(_box(752, 270, 112, 28, "#FFFFFF", PALETTE["ochre_stroke"], 1.1, 5))
    s.append(_txt(808, 288, "GAP (1x1)", 9.5, "sub semi"))
    s.append(_arrow("M 808 298 L 808 312", PALETTE["ochre_stroke"], "arr-ochre", 1.2))
    s.append(_box(752, 314, 112, 32, "#FFFFFF", PALETTE["ochre_stroke"], 1.1, 5))
    s.append(_txt(808, 334, "FC(C/4)+SiLU", 9.3, "sub semi"))
    s.append(_arrow("M 808 346 L 808 360", PALETTE["ochre_stroke"], "arr-ochre", 1.2))
    s.append(_box(752, 362, 112, 32, "#FFFFFF", PALETTE["ochre_stroke"], 1.1, 5))
    s.append(_txt(808, 382, "FC(6C)+Sigm", 9.3, "sub semi"))
    s.append(_arrow("M 728 259 L 742 259", PALETTE["ochre_stroke"], "arr-ochre", 1.3))

    # Channel scale op circle
    s.append(_op_circle(616, 379, 14, "x", PALETTE["ochre_stroke"]))
    s.append(_arrow("M 752 379 L 631 379", PALETTE["ochre_stroke"], "arr-ochre", 1.4))

    s.append(_arrow("M 616 393 L 616 420", PALETTE["teal_stroke"], "arr-teal", 1.5))
    s.append(_box(504, 422, 224, 40, "#FFFFFF", PALETTE["navy_stroke"], 1.4, 7))
    s.append(_txt(616, 446, "Project Conv 1x1 (6C -> C_out) + BN", 10.1, "t bold"))
    s.append(_arrow("M 616 462 L 616 486", PALETTE["teal_stroke"], "arr-teal", 1.5))
    s.append(_box(526, 488, 180, 32, PALETTE["rose_fill"], PALETTE["rose_stroke"], 1.2, 6))
    s.append(_txt(616, 508, "DropConnect (Stochastic Depth)", 9.8, "t bold", fill=PALETTE["rose"]))
    s.append(_arrow("M 616 520 L 616 544", PALETTE["teal_stroke"], "arr-teal", 1.5))
    s.append(_op_circle(616, 558, 14, "+", PALETTE["teal_stroke"]))
    s.append(_arrow("M 616 572 L 616 594", PALETTE["teal_stroke"], "arr-teal", 1.5))
    s.append(_txt(616, 612, "Đầu ra [B, C_out, H/s, W/s]", 10.4, "t bold", fill=PALETTE["teal"]))

    # Residual skip on left
    s.append(_arrow("M 518 132 L 478 132 L 478 558 L 601 558", PALETTE["slate_stroke"], "arr-slate", 1.5, "5,3"))
    s.append('<text x="469" y="350" font-size="9.8" text-anchor="middle" class="sub semi" transform="rotate(-90 469 350)">Skip khi s=1 và C=C_out</text>\n')

    # Panel (c) Specs & Empirical Insights (x=904..1222)
    s.append(_panel_card(904, 66, 318, 566, "(c) Tài nguyên & Đặc trưng quy nạp", PALETTE["teal"]))
    s.append(_spec_rows(920, 120, 286, [
        ("Tổng số tham số", "4.263M", PALETTE["teal"]),
        ("Chi phí tính toán (MACs)", "0.444G", PALETTE["teal"]),
        ("Dung lượng checkpoint", "16.57 MB", PALETTE["slate_dark"]),
        ("Độ trễ Kaggle Tesla T4", "9.74 ms", PALETTE["teal"]),
        ("Độ phân giải MSF / CA", "14x14 / r=8", PALETTE["navy"]),
        ("Test_NEU_Clean (3 seeds)", "99.81 +/- 0.16%", PALETTE["navy"]),
        ("Test_Enriched (3 seeds)", "89.76 +/- 1.08%", PALETTE["teal"]),
        ("Test_Blur / Glare", "63.50% / 98.89%", PALETTE["teal"]),
    ]))
    s.append(_box(920, 466, 286, 150, PALETTE["teal_fill"], PALETTE["teal_stroke"], 1.4, 8))
    s.append(_txt(1063, 490, "Phân tích Thực nghiệm", 11.5, "t bold", fill=PALETTE["teal"]))
    s.append(_txt(934, 514, "• Hợp nhất 14x14 + DW 3x3/5x5 giúp", 10.0, "sub", anchor="start"))
    s.append(_txt(934, 532, "  Blur tăng +9.40 pp (63.50% vs B0).", 10.0, "sub", anchor="start"))
    s.append(_txt(934, 554, "• Khôi phục Glare ổn định (98.89%).", 10.0, "sub", anchor="start"))
    s.append(_txt(934, 572, "• Crazing Blur vẫn nhạy cảm (8.70%,", 10.0, "sub", anchor="start"))
    s.append(_txt(934, 590, "  2/3 seeds đạt 0.00% dưới Blur).", 10.0, "t bold", anchor="start", fill=PALETTE["rose"]))

    s.append("</svg>\n")
    return "".join(s), w, h


def build_mobilevit_s_svg() -> tuple[str, int, int]:
    """Build fig_arch_03_mobilevit_s: 1240x660 3-panel hybrid CNN-Transformer blueprint."""
    w, h = 1240, 660
    s = [_svg_header(w, h)]
    s.append(_txt(w / 2, 28, "Kiến trúc Nâng cấp MobileViT-S V9 Clean (Lê Nguyễn Châu Anh)", 15.5, "t bold", fill=PALETTE["ochre"]))
    s.append(_txt(w / 2, 47, "MobileViT-S + BlurPool (5-tap/3-tap) + RepMSDW + DropPath(0.05) + SE + ResCA + Hợp nhất Đa tầng 0.35 (Mean+Std)", 10.8, "sub"))

    # Panel (a) Macro Flow (x=18..438)
    s.append(_panel_card(18, 66, 420, 576, "(a) Luồng vĩ mô MobileViT-S V9 Clean", PALETTE["ochre"]))
    stages = [
        ("Đầu vào [B, 3, 224, 224]", "Biểu diễn fusion_3ch (Z-score)", PALETTE["slate_fill"], PALETTE["slate_stroke"], 44),
        ("Stem: Conv 3x3 s=1 + BlurPool(5-tap)", "[16 x 112 x 112] | Chống aliasing sớm", PALETTE["ochre_fill"], PALETTE["ochre_stroke"], 46),
        ("Stage 1-2: MV2 + BlurPool(3-tap)", "[32x112^2 -> 64x56^2] | Khử răng cưa s=2", PALETTE["ochre_fill"], PALETTE["ochre_stroke"], 48),
        ("Stage 3: MV2 + MViT-1 + RepMS + SE + CA", "[96 x 28 x 28] | DropPath(0.05) -> Pool 1", "#FFF7ED", PALETTE["ochre_stroke"], 52),
        ("Stage 4: MV2 + MViT-2 + RepMS + SE + CA", "[128 x 14 x 14] | DropPath(0.05) -> Pool 2", "#FFF7ED", PALETTE["ochre_stroke"], 52),
        ("Stage 5: MV2 + MViT-3 + RepMS + SE + CA", "[160 x 7 x 7] | DropPath(0.05) -> Pool 3", "#FFEDD5", PALETTE["ochre_stroke"], 52),
        ("Conv 1x1 + 0.35*Fusion(Mean+Std) -> FC", "[640-D] -> 6 lớp (5.511M Deploy)", PALETTE["teal_fill"], PALETTE["teal_stroke"], 50),
    ]
    cy = 114
    ys = []
    for t1, t2, fc, ec, bh in stages:
        s.append(_box(42, cy, 372, bh, fc, ec, 1.4, 7))
        s.append(_txt(228, cy + bh / 2 - 4, t1, 10.6, "t bold", fill=ec if ec != PALETTE["slate_stroke"] else PALETTE["ink"]))
        s.append(_txt(228, cy + bh / 2 + 13, t2, 9.5, "sub"))
        ys.append((cy, cy + bh))
        cy += bh + 22
    for i in range(len(ys) - 1):
        s.append(_arrow(f"M 228 {ys[i][1]} L 228 {ys[i + 1][0]}", PALETTE["ochre_stroke"], "arr-ochre", 1.5))

    # Panel (b) Micro-Anatomy MobileViT Block (x=456..886)
    s.append(_panel_card(456, 66, 430, 576, "(b) Giải phẫu khối MobileViT Block", PALETTE["ochre"]))
    s.append(_box(560, 114, 220, 36, PALETTE["slate_fill"], PALETTE["slate_stroke"], 1.3, 7))
    s.append(_txt(670, 136, "Đầu vào X [B, C, H, W]", 10.5, "t bold"))
    s.append(_arrow("M 670 150 L 670 172", PALETTE["ochre_stroke"], "arr-ochre", 1.5))

    s.append(_box(534, 174, 272, 44, PALETTE["ochre_fill"], PALETTE["ochre_stroke"], 1.4, 7))
    s.append(_txt(670, 193, "Biểu diễn cục bộ (Local Rep)", 10.3, "t bold", fill=PALETTE["ochre"]))
    s.append(_txt(670, 210, "Conv 3x3 (C->C) -> Conv 1x1 (C->d)", 9.6, "sub"))
    s.append(_arrow("M 670 218 L 670 238", PALETTE["ochre_stroke"], "arr-ochre", 1.5))

    s.append(_box(534, 240, 272, 40, "#FFFFFF", PALETTE["navy_stroke"], 1.3, 7))
    s.append(_txt(670, 258, "Unfold (Patch P = 2x2)", 10.3, "t bold", fill=PALETTE["navy"]))
    s.append(_txt(670, 273, "Biến đổi thành chuỗi [B, 4, N, d]", 9.4, "mono"))
    s.append(_arrow("M 670 280 L 670 302", PALETTE["navy_stroke"], "arr-navy", 1.5))

    # Transformer container
    s.append(_box(526, 304, 288, 92, PALETTE["navy_fill"], PALETTE["navy_stroke"], 1.4, 8, "5,3"))
    s.append(_txt(670, 323, "L lớp Transformer Encoder (L=2,4,3)", 10.4, "t bold", fill=PALETTE["navy"]))
    s.append(_box(542, 333, 256, 24, "#FFFFFF", PALETTE["navy_stroke"], 1.0, 5))
    s.append(_txt(670, 349, "LayerNorm -> MHSA (4-Head) + Skip", 9.6, "sub semi"))
    s.append(_box(542, 363, 256, 24, "#FFFFFF", PALETTE["navy_stroke"], 1.0, 5))
    s.append(_txt(670, 379, "LayerNorm -> FFN (SiLU) + Skip", 9.6, "sub semi"))
    s.append(_arrow("M 670 396 L 670 416", PALETTE["navy_stroke"], "arr-navy", 1.5))

    s.append(_box(534, 418, 272, 38, "#FFFFFF", PALETTE["navy_stroke"], 1.3, 7))
    s.append(_txt(670, 441, "Fold (2x2) -> Conv 1x1 (d -> C)", 10.2, "t bold", fill=PALETTE["navy"]))
    s.append(_arrow("M 670 456 L 670 480", PALETTE["ochre_stroke"], "arr-ochre", 1.5))

    s.append(_op_circle(670, 496, 15, "||", PALETTE["ochre_stroke"]))
    s.append(_txt(756, 500, "Concat [2C, H, W]", 9.8, "mono"))
    s.append(_arrow("M 670 511 L 670 534", PALETTE["ochre_stroke"], "arr-ochre", 1.5))

    s.append(_box(534, 536, 272, 42, PALETTE["teal_fill"], PALETTE["teal_stroke"], 1.4, 7))
    s.append(_txt(670, 555, "Fusion Conv 3x3 (2C -> C)", 10.4, "t bold", fill=PALETTE["teal"]))
    s.append(_txt(670, 571, "Đầu ra Y [B, C, H, W]", 9.5, "sub"))

    # Bypass arrow X -> Concat ||
    s.append(_arrow("M 560 132 L 490 132 L 490 496 L 655 496", PALETTE["slate_stroke"], "arr-slate", 1.5, "5,3"))
    s.append('<text x="480" y="320" font-size="9.8" text-anchor="middle" class="sub semi" transform="rotate(-90 480 320)">Nhánh tắt đặc trưng gốc X [C,H,W]</text>\n')

    # Panel (c) Specs & Empirical Insights (x=904..1222)
    s.append(_panel_card(904, 66, 318, 576, "(c) Tài nguyên & Đặc trưng quy nạp", PALETTE["ochre"]))
    s.append(_spec_rows(920, 120, 286, [
        ("Tham số (Deploy)", "5.511M", PALETTE["ochre"]),
        ("Chi phí (MACs Deploy)", "1.472G", PALETTE["ochre"]),
        ("Dung lượng deploy .pth", "21.32 MB", PALETTE["slate_dark"]),
        ("Độ trễ T4 (Deploy)", "12.05 ms", PALETTE["ochre"]),
        ("DropPath / Fusion", "0.05 / 0.35x(M+S)", PALETTE["navy"]),
        ("Test_NEU_Clean (3 seeds)", "99.72 +/- 0.28%", PALETTE["navy"]),
        ("Test_Enriched (3 seeds)", "92.05 +/- 1.11%", PALETTE["teal"]),
        ("Test_Blur / Glare", "63.65% / 98.70%", PALETTE["ochre"]),
    ]))
    s.append(_box(920, 474, 286, 152, PALETTE["ochre_fill"], PALETTE["ochre_stroke"], 1.4, 8))
    s.append(_txt(1063, 498, "Phân tích Thực nghiệm", 11.5, "t bold", fill=PALETTE["ochre"]))
    s.append(_txt(934, 522, "• Bước nhảy lớn từ V1: Enriched đạt", 10.0, "sub", anchor="start"))
    s.append(_txt(934, 540, "  đỉnh toàn nhóm 92.05% (+11.83 pp),", 10.0, "t bold", anchor="start", fill=PALETTE["teal"]))
    s.append(_txt(934, 562, "  Blur +9.68 pp (63.65%) & Glare +3.89 pp.", 10.0, "sub", anchor="start"))
    s.append(_txt(934, 580, "• Vẫn nặng MACs nhất (3.22x V2-D)", 10.0, "sub", anchor="start"))
    s.append(_txt(934, 598, "  và crazing Blur còn thấp (1.63%).", 10.0, "t bold", anchor="start", fill=PALETTE["rose"]))

    s.append("</svg>\n")
    return "".join(s), w, h


def build_cams_v2_svg() -> tuple[str, int, int]:
    """Build fig_arch_04_cams_v2: 1280x790 2-tier deep blueprint for V2-D."""
    w, h = 1280, 790
    s = [_svg_header(w, h)]
    s.append(_txt(w / 2, 28, "Kiến trúc Đề xuất CA-MS-MobileNetV2 v2 — Cấu hình Tối ưu V2-D (Nguyễn Trung Kiên)", 15.5, "t bold", fill=PALETTE["rose"]))
    s.append(_txt(w / 2, 47, "Tích hợp Anti-Aliased Wide Stem + BlurPool2d, Tái tham số hóa Đa tỷ lệ RepMSDW (5->1) và FastCoordinateAttention (width_mult = 1.10)", 10.8, "sub"))

    # Tier 1: Macro 7-Stage Pipeline (x=18..1262, y=64..266)
    s.append(_box(18, 64, 1244, 202, "#F8FAFC", "#CBD5E1", 1.3, 10))
    s.append(_txt(36, 86, "(a) Luồng Xử lý Vĩ mô 7 Giai đoạn (last_channel = 1280 | Khóa trần <= 3.95M Params, <= 0.55G MACs)", 12.0, "t bold", anchor="start", fill=PALETTE["rose"]))

    macro_cards = [
        ("Đầu vào", "3 x 224 x 224", "fusion_3ch", "(Z-score)", PALETTE["slate_fill"], PALETTE["slate_stroke"]),
        ("Wide Stem", "Conv 3x3 s=1", "BlurPool s=2", "DW 5x5 [40x112^2]", PALETTE["navy_fill"], PALETTE["navy_stroke"]),
        ("Stage 1-2", "IR (t=1, 6)", "BlurPool s=2", "[24x112^2->32x56^2]", PALETTE["navy_fill"], PALETTE["navy_stroke"]),
        ("Stage 3", "3x RepMSDW", "BlurPool s=2", "[40 x 28 x 28]", PALETTE["rose_fill"], PALETTE["rose_stroke"]),
        ("Stage 4-6", "RepMSDW + BlurPool", "+ FastCA (100%)", "[72->104->176x7^2]", PALETTE["rose_fill"], PALETTE["rose"]),
        ("Stage 7 + Head", "IR [352 x 7 x 7]", "Conv 1x1", "[1280 x 7 x 7]", PALETTE["navy_fill"], PALETTE["navy_stroke"]),
        ("Phân lớp", "GAP + Drop(0.2)", "Linear 1280 -> 6", "(6 lớp khuyết tật)", PALETTE["teal_fill"], PALETTE["teal_stroke"]),
    ]
    cw = 152
    cgap = 22
    start_x = 40
    for i, (t0, t1, t2, t3, fc, ec) in enumerate(macro_cards):
        cx = start_x + i * (cw + cgap)
        cy = 102
        ch = 112
        s.append(_box(cx, cy, cw, ch, fc, ec, 1.6 if i in (3, 4) else 1.4, 8))
        s.append(_txt(cx + cw / 2, cy + 22, t0, 11.2, "t bold", fill=ec if ec != PALETTE["slate_stroke"] else PALETTE["ink"]))
        s.append(_txt(cx + cw / 2, cy + 46, t1, 10.0, "sub semi"))
        s.append(_txt(cx + cw / 2, cy + 66, t2, 10.0, "sub"))
        s.append(_txt(cx + cw / 2, cy + 88, t3, 9.6, "mono"))
        if i < len(macro_cards) - 1:
            ax1 = cx + cw + 2
            ax2 = cx + cw + cgap - 2
            s.append(_arrow(f"M {ax1} {cy + ch / 2} L {ax2} {cy + ch / 2}", PALETTE["rose_stroke"] if i in (2, 3, 4) else PALETTE["navy_stroke"], "arr-rose" if i in (2, 3, 4) else "arr-navy", 1.7))

    # Summary metric ribbon
    s.append(_box(40, 224, 1200, 32, "#FFFFFF", PALETTE["rose_stroke"], 1.1, 6))
    s.append(_txt(640, 244, "Train: 3.305M -> Deploy: 3.125M (-5.4%)   |   0.457G MACs   |   13.19 MB   |   Kaggle T4: 10.04 ms   |   NEU: 99.91%  ·  Glare: 98.89%  ·  Blur: 69.85%", 10.4, "t bold", fill=PALETTE["ink"]))

    # Tier 2 Left: RepMSDW 5 -> 1 (x=18..568, y=282..772)
    s.append(_panel_card(18, 282, 550, 490, "(b) Cơ chế Tái tham số hóa RepMSDW (100% Kênh -> 1 Nhánh Deploy)", PALETTE["ochre"]))
    s.append(_box(36, 336, 178, 34, PALETTE["slate_fill"], PALETTE["slate_stroke"], 1.2, 6))
    s.append(_txt(125, 357, "Đầu vào [B, C_exp, H, W]", 10.0, "t bold"))

    branches = [
        ("DWConv 5x5 + BN", PALETTE["ochre_fill"], PALETTE["ochre_stroke"]),
        ("DWConv 3x3 + BN", PALETTE["ochre_fill"], PALETTE["ochre_stroke"]),
        ("DWConv 1x5 + BN", PALETTE["navy_fill"], PALETTE["navy_stroke"]),
        ("DWConv 5x1 + BN", PALETTE["navy_fill"], PALETTE["navy_stroke"]),
        ("Identity + BN (s=1)", PALETTE["slate_fill"], PALETTE["slate_stroke"]),
    ]
    for idx, (blbl, fc, ec) in enumerate(branches):
        by = 382 + idx * 45
        s.append(_box(38, by, 168, 34, fc, ec, 1.3, 6))
        s.append(_txt(122, by + 21, blbl, 9.8, "t bold", fill=ec if ec != PALETTE["slate_stroke"] else PALETTE["ink"]))
        # Route all 5 branches cleanly into the + circle at (260, 488) without crossing ReLU6
        ym = by + 17
        if idx < 2:
            s.append(_line(f"M 206 {ym} L 228 {ym} L 260 474", ec, 1.2))
        elif idx == 2:
            s.append(_line(f"M 206 {ym} L 245 488", ec, 1.2))
        else:
            s.append(_line(f"M 206 {ym} L 228 {ym} L 260 502", ec, 1.2))

    s.append(_arrow("M 122 370 L 122 380", PALETTE["slate_stroke"], "arr-slate", 1.3))
    s.append(_op_circle(260, 488, 14, "+", PALETTE["ochre_stroke"]))
    s.append(_arrow("M 260 502 L 260 594", PALETTE["ochre_stroke"], "arr-ochre", 1.4))
    s.append(_box(220, 596, 80, 32, "#FFFBEB", PALETTE["ochre_stroke"], 1.2, 6))
    s.append(_txt(260, 616, "ReLU6", 10.0, "t bold"))

    # Transformation arrow Train -> Deploy
    s.append(_arrow("M 288 488 L 368 488", PALETTE["teal_stroke"], "arr-teal", 2.4))
    s.append(_txt(328, 466, "switch_to_deploy()", 9.8, "t bold", fill=PALETTE["teal"]))
    s.append(_txt(328, 510, "Zero-pad + Hợp nhất BN", 9.0, "sub"))

    # Deploy single branch (right side of b)
    s.append(_box(382, 416, 168, 184, PALETTE["teal_fill"], PALETTE["teal_stroke"], 1.5, 8))
    s.append(_txt(466, 442, "Suy luận Tái tham số", 10.8, "t bold", fill=PALETTE["teal"]))
    s.append(_box(396, 460, 140, 56, "#FFFFFF", PALETTE["teal_stroke"], 1.4, 7))
    s.append(_txt(466, 483, "1x DWConv 5x5", 10.8, "t bold", fill=PALETTE["teal"]))
    s.append(_txt(466, 502, "(groups=C, bias=True)", 9.4, "mono"))
    s.append(_arrow("M 466 516 L 466 538", PALETTE["teal_stroke"], "arr-teal", 1.4))
    s.append(_box(416, 540, 100, 32, "#FFFBEB", PALETTE["ochre_stroke"], 1.2, 6))
    s.append(_txt(466, 560, "ReLU6", 10.0, "t bold"))

    # Verification badge at bottom of RepMSDW card
    s.append(_box(36, 650, 514, 102, "#FFFFFF", PALETTE["teal_stroke"], 1.3, 8))
    s.append(_txt(293, 675, "Ưu thế so với CA-MS v1 (Chia đôi 50/50 kênh)", 10.8, "t bold", fill=PALETTE["ochre"]))
    s.append(_txt(52, 699, "• Chạy song song 5 nhánh trên 100% số kênh mở rộng lúc huấn luyện.", 9.8, "sub", anchor="start"))
    s.append(_txt(52, 718, "• Gộp đại số thành 1 lớp DW 5x5 duy nhất lúc suy luận (0 nhánh thừa).", 9.8, "sub", anchor="start"))
    s.append(_txt(52, 738, "• Kiểm chứng toán học thực tế: sai số max |y_train - y_deploy| <= 3.58e-7.", 9.8, "t bold", anchor="start", fill=PALETTE["teal"]))

    # Tier 2 Center: FastCoordinateAttention (x=584..958, y=282..772)
    s.append(_panel_card(584, 282, 374, 490, "(c) Khối FastCoordinateAttention (FastCA)", PALETTE["rose"]))
    s.append(_box(682, 336, 178, 34, PALETTE["slate_fill"], PALETTE["slate_stroke"], 1.2, 6))
    s.append(_txt(771, 357, "Đầu vào X [B, C, H, W]", 10.0, "t bold"))

    # Split to AvgPool H and AvgPool W
    s.append(_arrow("M 730 370 L 730 388 L 692 388 L 692 406", PALETTE["rose_stroke"], "arr-rose", 1.4))
    s.append(_arrow("M 812 370 L 812 388 L 850 388 L 850 406", PALETTE["rose_stroke"], "arr-rose", 1.4))

    s.append(_box(628, 408, 128, 38, PALETTE["rose_fill"], PALETTE["rose_stroke"], 1.3, 6))
    s.append(_txt(692, 425, "AvgPool (H, 1)", 9.8, "t bold", fill=PALETTE["rose"]))
    s.append(_txt(692, 439, "[C, H, 1]", 9.0, "mono"))

    s.append(_box(786, 408, 128, 38, PALETTE["rose_fill"], PALETTE["rose_stroke"], 1.3, 6))
    s.append(_txt(850, 425, "AvgPool (1, W)", 9.8, "t bold", fill=PALETTE["rose"]))
    s.append(_txt(850, 439, "[C, 1, W]", 9.0, "mono"))

    s.append(_arrow("M 692 446 L 692 464 L 771 464 L 771 478", PALETTE["rose_stroke"], "arr-rose", 1.4))
    s.append(_arrow("M 850 446 L 850 464 L 771 464 L 771 478", PALETTE["rose_stroke"], "arr-rose", 1.4))

    s.append(_box(646, 480, 250, 44, "#FFFFFF", PALETTE["rose_stroke"], 1.4, 7))
    s.append(_txt(771, 499, "Concat -> Conv 1x1 (C -> C/32)", 10.0, "t bold"))
    s.append(_txt(771, 515, "+ BN + nn.Hardswish (Native GPU)", 9.4, "sub"))

    s.append(_arrow("M 730 524 L 730 544 L 692 544 L 692 560", PALETTE["rose_stroke"], "arr-rose", 1.4))
    s.append(_arrow("M 812 524 L 812 544 L 850 544 L 850 560", PALETTE["rose_stroke"], "arr-rose", 1.4))

    s.append(_box(628, 562, 128, 42, PALETTE["navy_fill"], PALETTE["navy_stroke"], 1.3, 6))
    s.append(_txt(692, 580, "Conv_h 1x1", 9.8, "t bold", fill=PALETTE["navy"]))
    s.append(_txt(692, 596, "+ Hardsigmoid (a_h)", 9.1, "sub"))

    s.append(_box(786, 562, 128, 42, PALETTE["navy_fill"], PALETTE["navy_stroke"], 1.3, 6))
    s.append(_txt(850, 580, "Conv_w 1x1", 9.8, "t bold", fill=PALETTE["navy"]))
    s.append(_txt(850, 596, "+ Hardsigmoid (a_w)", 9.1, "sub"))

    s.append(_arrow("M 692 604 L 692 628 L 756 628", PALETTE["navy_stroke"], "arr-navy", 1.4))
    s.append(_arrow("M 850 604 L 850 628 L 786 628", PALETTE["navy_stroke"], "arr-navy", 1.4))
    s.append(_op_circle(771, 628, 15, "x", PALETTE["rose_stroke"]))

    # Bypass X -> multiply circle
    s.append(_arrow("M 682 353 L 604 353 L 604 628 L 756 628", PALETTE["slate_stroke"], "arr-slate", 1.4, "5,3"))
    s.append(_arrow("M 771 643 L 771 670", PALETTE["rose_stroke"], "arr-rose", 1.5))

    s.append(_box(634, 672, 274, 78, PALETTE["rose_fill"], PALETTE["rose_stroke"], 1.3, 8))
    s.append(_txt(771, 695, "Y = X * a_h * a_w  (Stage 4, 5, 6)", 10.6, "t bold", fill=PALETTE["rose"]))
    s.append(_txt(771, 716, "Giữ nguyên tọa độ trục ngang/dọc cho vết", 9.5, "sub"))
    s.append(_txt(771, 734, "xước dài và rạn crazing; tăng tốc T4/RTX.", 9.5, "sub"))

    # Tier 2 Right: BlurPool2d Anti-Aliasing (x=974..1262, y=282..772)
    s.append(_panel_card(974, 282, 288, 490, "(d) Lọc BlurPool2d Khử Răng Cưa", PALETTE["navy"]))
    s.append(_box(992, 336, 252, 66, PALETTE["rose_fill"], PALETTE["rose_stroke"], 1.3, 7))
    s.append(_txt(1118, 358, "Giảm mẫu cũ (stride = 2 trực tiếp)", 10.0, "t bold", fill=PALETTE["rose"]))
    s.append(_txt(1118, 377, "Vi phạm định lý Nyquist -> Răng cưa", 9.5, "sub"))
    s.append(_txt(1118, 393, "aliasing làm gãy nứt crazing mảnh", 9.5, "sub"))

    s.append(_arrow("M 1118 402 L 1118 424", PALETTE["navy_stroke"], "arr-navy", 1.6))

    s.append(_box(992, 426, 252, 68, PALETTE["teal_fill"], PALETTE["teal_stroke"], 1.4, 7))
    s.append(_txt(1118, 448, "V2-D: DWConv s=1 -> BlurPool s=2", 10.1, "t bold", fill=PALETTE["teal"]))
    s.append(_txt(1118, 467, "Làm mượt thông thấp trước khi lấy", 9.5, "sub"))
    s.append(_txt(1118, 483, "mẫu tại Stem & Stage 2, 3, 4, 6", 9.5, "sub"))

    # 3x3 Kernel grid visualization
    s.append(_txt(1118, 522, "Bộ lọc 2D cố định K = 1/16 x", 10.2, "t bold", fill=PALETTE["navy"]))
    kvals = [["1", "2", "1"], ["2", "4", "2"], ["1", "2", "1"]]
    gx0, gy0, cell = 1046, 536, 48
    for r in range(3):
        for c in range(3):
            fill_c = PALETTE["navy_fill"] if (r == 1 and c == 1) else ("#F8FAFC" if (r + c) % 2 == 1 else "#FFFFFF")
            s.append(_box(gx0 + c * cell, gy0 + r * cell, cell, cell, fill_c, PALETTE["navy_stroke"], 1.2, 4))
            s.append(_txt(gx0 + c * cell + cell / 2, gy0 + r * cell + 30, kvals[r][c], 12.5, "t bold", fill=PALETTE["navy"]))

    s.append(_box(992, 698, 252, 54, "#FFFFFF", PALETTE["navy_stroke"], 1.2, 7))
    s.append(_txt(1118, 720, "0 tham số học (Registered Buffer)", 9.8, "t bold", fill=PALETTE["navy"]))
    s.append(_txt(1118, 738, "Tự cast FP16 AMP, xử lý kích thước lẻ", 9.4, "sub"))

    s.append("</svg>\n")
    return "".join(s), w, h


def generate_all_svg_diagrams(fig_dir: Path, scale: float = 3.0) -> list[Path]:
    """Write all 5 SVG blueprints and render them to high-DPI PNGs."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    builders = [
        ("fig_arch_00_pipeline_fusion", build_pipeline_fusion_svg),
        ("fig_arch_01_resnet18", build_resnet18_svg),
        ("fig_arch_02_efficientnet_b0", build_efficientnet_b0_svg),
        ("fig_arch_03_mobilevit_s", build_mobilevit_s_svg),
        ("fig_arch_04_cams_v2", build_cams_v2_svg),
    ]
    jobs: list[tuple[Path, Path, int, int]] = []
    png_paths: list[Path] = []
    for stem, fn in builders:
        svg_str, w, h = fn()
        svg_p = fig_dir / f"{stem}.svg"
        png_p = fig_dir / f"{stem}.png"
        svg_p.write_text(svg_str, encoding="utf-8")
        jobs.append((svg_p, png_p, w, h))
        png_paths.append(png_p)
    render_svg_batch(jobs, scale=scale)
    return png_paths
