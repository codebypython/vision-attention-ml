"""Front matter: DUT cover page, task allocation, acknowledgments, abstract, TOC/LOT/LOF."""

from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls
from docx.shared import Cm, Pt

from scripts.docx_theme import (
    NAVY_RGB,
    DARK_NAVY_RGB,
    TEXT_RGB,
    MUTED_RGB,
    add_body_p,
    add_field,
    add_styled_table,
    set_run_font,
)


def _center_p(doc: Document, text: str, size_pt: float, bold: bool = False, italic: bool = False, color=TEXT_RGB, space_after: float = 4.0) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.15
    r = p.add_run(text)
    set_run_font(r, size_pt=size_pt, bold=bold, italic=italic, color=color)


def build_front_matter(doc: Document, project_root: Path, main_stats: dict) -> None:
    """Build DUT Cover Page, Task Allocation, Acknowledgments, Abstract, TOC, Glossary, LOT, LOF."""
    # ------------------------------------------------------------------
    # 1. COVER PAGE (matches CV_report_final.docx)
    # ------------------------------------------------------------------
    _center_p(doc, "TRƯỜNG ĐẠI HỌC BÁCH KHOA – ĐẠI HỌC ĐÀ NẴNG", 14.0, bold=True, color=NAVY_RGB, space_after=2)
    _center_p(doc, "KHOA CÔNG NGHỆ THÔNG TIN", 13.5, bold=True, color=NAVY_RGB, space_after=14)

    logo_path = project_root / "reports/assets/dut_logo.png"
    if logo_path.is_file():
        p_logo = doc.add_paragraph()
        p_logo.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_logo.paragraph_format.space_after = Pt(14)
        p_logo.add_run().add_picture(str(logo_path), width=Cm(3.0))

    _center_p(doc, "BÁO CÁO ĐỒ ÁN HỌC MÁY VÀ ỨNG DỤNG", 16.0, bold=True, color=NAVY_RGB, space_after=10)
    _center_p(doc, "ĐỀ TÀI", 13.0, bold=True, color=DARK_NAVY_RGB, space_after=8)
    _center_p(
        doc,
        "PHÂN LOẠI KHUYẾT TẬT VI MÔ BỀ MẶT THÉP CÁN NÓNG TRÊN BĂNG CHUYỀN: NGHIÊN CỨU ĐỐI CHỨNG ĐA HỌ KIẾN TRÚC VÀ ĐỀ XUẤT CA-MS-MOBILENETV2 V2",
        15.0,
        bold=True,
        color=NAVY_RGB,
        space_after=8,
    )
    _center_p(
        doc,
        "Hot-Rolled Steel Surface Micro-Defect Classification on High-Speed Conveyor Belts: A Multi-Family Comparative Study and Lightweight CA-MS-MobileNetV2 v2",
        11.5,
        italic=True,
        color=MUTED_RGB,
        space_after=22,
    )

    # Supervisor & Student block (borderless aligned table, NO MSSV)
    meta_tbl = doc.add_table(rows=6, cols=2)
    meta_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    meta_tbl.autofit = False
    meta_tbl._tbl.tblPr.append(
        parse_xml(
            f'<w:tblBorders {nsdecls("w")}>'
            '<w:top w:val="none"/><w:left w:val="none"/><w:bottom w:val="none"/>'
            '<w:right w:val="none"/><w:insideH w:val="none"/><w:insideV w:val="none"/>'
            '</w:tblBorders>'
        )
    )
    cover_rows = [
        ("Người hướng dẫn:", "PGS.TS. Phạm Công Thắng"),
        ("Nhóm thực hiện:", "Nhóm 6"),
        ("Sinh viên 1:", "Nguyễn Trung Kiên   —   Lớp: 23T_Nhat1"),
        ("Sinh viên 2:", "Phan Thị Như Ngọc   —   Lớp: 23T_Nhat1"),
        ("Sinh viên 3:", "Nguyễn Thanh Huyền   —   Lớp: 23T_Nhat2"),
        ("Sinh viên 4:", "Lê Nguyễn Châu Anh   —   Lớp: 23T_Nhat2"),
    ]
    for i, (k, v) in enumerate(cover_rows):
        c0, c1 = meta_tbl.cell(i, 0), meta_tbl.cell(i, 1)
        c0.width, c1.width = Cm(4.8), Cm(10.5)
        p0 = c0.paragraphs[0]
        p0.paragraph_format.space_after = Pt(4)
        set_run_font(p0.add_run(k), size_pt=12.5, bold=True, color=DARK_NAVY_RGB)
        p1 = c1.paragraphs[0]
        p1.paragraph_format.space_after = Pt(4)
        set_run_font(p1.add_run(v), size_pt=12.5, bold=(i <= 1), color=TEXT_RGB)

    p_sp = doc.add_paragraph()
    p_sp.paragraph_format.space_after = Pt(42)
    _center_p(doc, "Đà Nẵng, 12/2026", 13.0, bold=True, color=NAVY_RGB, space_after=0)

    # ------------------------------------------------------------------
    # 2. PHÂN CÔNG CÔNG VIỆC
    # ------------------------------------------------------------------
    doc.add_heading("PHÂN CÔNG CÔNG VIỆC", level=1)
    add_body_p(
        doc,
        "Toàn bộ bốn thành viên của Nhóm 6 cùng tuân thủ một Hợp đồng Công bằng (Fairness Contract) thống nhất trên bộ dữ liệu chuẩn roi224-v1.0.0 (chế độ hợp nhất 3 kênh miền fusion_3ch), huấn luyện từ đầu 80 epoch với kích thước lô 32, bộ tối ưu AdamW (lr = 1e-3, weight_decay = 5e-4), lịch trình 5-epoch warmup + Cosine Annealing (eta_min = 1e-5), làm mịn nhãn 0.05 và 3 hạt giống ngẫu nhiên (42, 123, 2026). Mỗi thành viên chịu trách nhiệm độc lập thiết kế, huấn luyện, kiểm chứng và phân tích sâu một họ kiến trúc có thiên kiến quy nạp (Inductive Bias) khác nhau:",
    )
    alloc_rows = [
        [
            "Nguyễn Trung Kiên\n(Lớp: 23T_Nhat1)",
            "• Thiết kế và khóa cứng pipeline trích xuất ROI đa nguồn (NEU-DET + Severstal + X-SDD, 2.850 ảnh gốc, 6.600 ảnh huấn luyện tăng cường BORDER_REFLECT_101) với MANIFEST_LOCK SHA256 chống rò rỉ.\n"
            "• Xây dựng chuỗi đối chứng nội bộ (MobileNetV2 Baseline, CBAM-MobileNetV2, CA-MS-MobileNetV2 v1) và đề xuất kiến trúc CA-MS-MobileNetV2 v2 (V2-D: BlurPool2d + RepMSDW + FastCA).\n"
            "• Chịu trách nhiệm tích hợp Unified Same-Device Benchmark (21 checkpoint), kiểm định thống kê McNemar/Bootstrap, XAI Grad-CAM & đóng gói hồ sơ nộp bài.",
            "https://github.com/codebypython/vision-attention-ml (nhánh feat/ca-ms-v2)",
        ],
        [
            "Phan Thị Như Ngọc\n(Lớp: 23T_Nhat1)",
            "• Nghiên cứu, triển khai và huấn luyện độc lập 3 seeds (42, 123, 2026) họ kiến trúc Classic Heavy Residual CNN với mô hình ResNet-18 (11.180M tham số, 1.824G MACs, Stem 7x7 + 4 tầng BasicBlock skip connection).\n"
            "• Phân tích vai trò kết nối phần dư và trường tiếp nhận lớn trong khả năng chống chịu nhòe chuyển động (Motion Blur 7px & 11px) và xuất bộ Confusion Matrix / Grad-CAM đối chứng.",
            "https://github.com/nhungoc16005/vision-attention-ml/tree/feat/resnet18 (Release resnet18-v1.0.0)",
        ],
        [
            "Nguyễn Thanh Huyền\n(Lớp: 23T_Nhat2)",
            "• Nghiên cứu, triển khai và huấn luyện độc lập 3 seeds (42, 123, 2026) họ kiến trúc Compound-Scaled MBConv + Squeeze-and-Excitation với mô hình EfficientNet-B0 (4.015M tham số, 0.414G MACs).\n"
            "• Khảo sát độ nhạy của cơ chế chú ý kênh toàn cục (SE) trên tập đa nguồn ngoài miền Test_Enriched và điểm gãy độ nhạy trên lớp khuyết tật vi mô crazing dưới điều kiện nhòe chuyển động.",
            "https://github.com/Chizk23/efficientnet_b0_results (nhánh main)",
        ],
        [
            "Lê Nguyễn Châu Anh\n(Lớp: 23T_Nhat2)",
            "• Nghiên cứu, triển khai và huấn luyện độc lập 3 seeds (42, 123, 2026) họ kiến trúc Hybrid CNN – Vision Transformer với mô hình MobileViT-S (4.929M tham số, 1.420G MACs, kết hợp MV2 cục bộ và Multi-Head Self-Attention).\n"
            "• Phân tích hạn chế về thiên kiến quy nạp không gian của khối Self-Attention khi huấn luyện từ đầu trên tập dữ liệu công nghiệp cỡ vừa (6.600 ảnh) và đánh giá chi phí suy luận CPU/GPU.",
            "https://github.com/lemonsodacute/vision-attention-ml/tree/codex/mobilevit-s-colab (Release mobilevit-s-bs32-3seeds-80ep)",
        ],
    ]
    add_styled_table(
        doc,
        "Bảng phân công nhiệm vụ chi tiết 4 thành viên Nhóm 6",
        ["Thành viên", "Nội dung công việc và đóng góp khoa học", "Kho lưu trữ độc lập"],
        alloc_rows,
        col_widths_cm=[3.5, 8.7, 3.8],
        font_size_pt=9.5,
    )

    # ------------------------------------------------------------------
    # 3. LỜI CẢM ƠN
    # ------------------------------------------------------------------
    doc.add_heading("LỜI CẢM ƠN", level=1)
    add_body_p(
        doc,
        "Nhóm 6 xin bày tỏ lòng biết ơn sâu sắc tới PGS.TS. Phạm Công Thắng, giảng viên hướng dẫn học phần Học máy và Ứng dụng tại Khoa Công nghệ Thông tin, Trường Đại học Bách khoa – Đại học Đà Nẵng, đã tận tình định hướng phương pháp luận nghiên cứu khoa học chặt chẽ, yêu cầu tính minh bạch thực nghiệm và công bằng giữa các mô hình đối chứng.",
    )
    add_body_p(
        doc,
        "Nhóm cũng trân trọng cảm ơn cộng đồng nghiên cứu mã nguồn mở đã công bố các bộ dữ liệu chuẩn công nghiệp NEU-DET, Severstal Steel Defect Detection và X-SDD, cùng nền tảng tính toán GPU Kaggle Tesla T4 giúp nhóm hoàn tất quá trình huấn luyện độc lập 3 hạt giống cho toàn bộ các họ kiến trúc và đối chuẩn đồng nhất trên phần cứng cục bộ NVIDIA GeForce RTX 3050.",
    )

    # ------------------------------------------------------------------
    # 4. TÓM TẮT ĐỀ TÀI
    # ------------------------------------------------------------------
    doc.add_heading("TÓM TẮT ĐỀ TÀI", level=1)
    v2d = main_stats["ca_ms_mobilenetv2_v2"]
    r18 = main_stats["resnet18"]
    eb0 = main_stats["efficientnet_b0"]
    mvt = main_stats["mobilevit_s"]

    add_body_p(
        doc,
        "Kiểm tra chất lượng tự động bề mặt thép cán nóng trên dây chuyền sản xuất tốc độ cao (10 – 20 m/s) đòi hỏi hệ thống thị giác máy tính phải đồng thời cân bằng ba áp lực: (i) độ trễ suy luận thời gian thực tính bằng mili-giây trên thiết bị biên; (ii) biến thiên hình thái lớn giữa các vết nứt vi mô (crazing, pitted_surface) và khuyết tật kéo dài hoặc mảng lớn (scratches, patches); và (iii) nhiễu công nghiệp khắc nghiệt gồm nhòe chuyển động (Motion Blur) cùng lóa sáng phản quang (Specular Glare). Đồng thời, bộ dữ liệu phổ biến NEU-DET (1.800 ảnh sạch) thường gây hiện tượng bão hòa hiệu năng quanh 99%, làm mờ nhạt sự khác biệt thực chất giữa các họ kiến trúc.",
    )
    add_body_p(
        doc,
        "Đồ án giải quyết bài toán trên qua ba trụ cột: (1) Mở rộng dữ liệu đa nguồn chống rò rỉ từ NEU-DET, Severstal và X-SDD lên 2.850 ROI gốc (475 ảnh/lớp) và 6.600 ảnh huấn luyện tăng cường đệm phản chiếu gương, kết hợp biểu diễn 3 kênh miền fusion_3ch [Grayscale | CLAHE | Bilateral+Sobel]; (2) Tổ chức nghiên cứu đối chứng công bằng 4 họ kiến trúc độc lập do 4 thành viên phụ trách (ResNet-18, EfficientNet-B0, MobileViT-S, CA-MS-MobileNetV2 v2) cùng 3 mốc nội bộ (tổng 21 checkpoint, 3 seeds 42, 123, 2026) trên cùng phần cứng; và (3) Đề xuất CA-MS-MobileNetV2 v2 (V2-D) tích hợp Anti-Aliased Wide Stem + BlurPool2d, tích chập sâu đa tỷ lệ tái tham số hóa RepMSDW (gộp đại số 5 nhánh thành 1 lớp DWConv 5x5 khi suy luận với sai số <= 3.58e-7) và FastCoordinateAttention.",
    )
    add_body_p(
        doc,
        f"Kết quả đánh giá đồng nhất trên RTX 3050 cho thấy cấu trúc đánh đổi Pareto rõ nét: CA-MS-MobileNetV2 v2 (V2-D, 3.125M tham số, 0.457G MACs, 14.01 ms GPU) dẫn đầu Val Macro-F1 ({v2d['val_f1_mean']:.2f}%), Test_NEU_Clean ({v2d['neu_clean_f1_mean']:.2f}%) và Test_Glare ({v2d['glare_f1_mean']:.2f}%), đồng thời đạt Test_Blur {v2d['blur_f1_mean']:.2f}% (tăng +7.84 điểm phần trăm so với CA-MS v1 và vượt +15.75 đến +15.88 điểm phần trăm so với EfficientNet-B0 và MobileViT-S). ResNet-18 (11.180M, 1.824G MACs, 3.14 ms) dẫn đầu khả năng kháng nhòe ({r18['blur_f1_mean']:.2f}%) nhưng đánh đổi kích thước gấp 3.58 lần; EfficientNet-B0 (4.015M, 0.414G MACs) dẫn đầu sát nút trên Test_Enriched ({eb0['enriched_f1_mean']:.2f}% so với {v2d['enriched_f1_mean']:.2f}% của V2-D) nhưng sụp đổ trên lớp crazing khi nhòe; còn MobileViT-S (4.929M, 1.420G MACs) đạt {mvt['neu_clean_f1_mean']:.2f}% trên tập sạch nhưng giảm xuống {mvt['enriched_f1_mean']:.2f}% (Enriched) và {mvt['blur_f1_mean']:.2f}% (Blur) do thiếu thiên kiến quy nạp không gian khi huấn luyện từ đầu.",
    )

    # ------------------------------------------------------------------
    # 5. MỤC LỤC, DANH MỤC THUẬT NGỮ, BẢNG, HÌNH
    # ------------------------------------------------------------------
    doc.add_heading("MỤC LỤC", level=1)
    p_toc = doc.add_paragraph()
    add_field(p_toc, 'TOC \\o "1-3" \\h \\z \\u', placeholder="Nhấn Update Field trong Word hoặc chạy script Word COM để cập nhật Mục lục tự động.", font_size_pt=12.0, italic=True, color=MUTED_RGB)

    doc.add_heading("DANH MỤC THUẬT NGỮ VÀ TỪ VIẾT TẮT", level=1)
    glossary_rows = [
        ["AMP", "Automatic Mixed Precision", "Huấn luyện độ chính xác hỗn hợp FP16/FP32 tự động"],
        ["BN", "Batch Normalization", "Chuẩn hóa theo lô"],
        ["CA", "Coordinate Attention", "Cơ chế chú ý theo hai trục tọa độ không gian (H, 1) và (1, W)"],
        ["CBAM", "Convolutional Block Attention Module", "Mô-đun chú ý tuần tự kênh và không gian"],
        ["CLAHE", "Contrast Limited Adaptive Histogram Equalization", "Cân bằng biểu đồ mức xám thích nghi có giới hạn độ tương phản"],
        ["CNN", "Convolutional Neural Network", "Mạng nơ-ron tích chập"],
        ["DBI", "Davies-Bouldin Index", "Chỉ số đánh giá độ tách biệt cụm đặc trưng (càng thấp càng tốt)"],
        ["DWConv", "Depthwise Convolution", "Tích chập tách chiều sâu theo từng kênh độc lập"],
        ["FastCA", "Fast Coordinate Attention", "Biến thể CA dùng Hardswish và Hardsigmoid gốc tối ưu phần cứng"],
        ["FPR / TPR", "False / True Positive Rate", "Tỷ lệ dương tính giả / dương tính thật trên đường cong ROC"],
        ["GAP", "Global Average Pooling", "Gộp trung bình toàn cục theo chiều không gian"],
        ["Grad-CAM", "Gradient-weighted Class Activation Mapping", "Bản đồ kích hoạt lớp có trọng số gradient giải thích mô hình"],
        ["MACs", "Multiply-Accumulate Operations", "Số phép tính nhân-cộng (G = Giga, 10^9 phép tính)"],
        ["MBConv", "Mobile Inverted Bottleneck Convolution", "Khối nút thắt cổ chai đảo ngược dùng trong MobileNetV2/EfficientNet"],
        ["MHSA", "Multi-Head Self-Attention", "Cơ chế tự chú ý đa đầu trong Transformer"],
        ["NEU-DET", "Northeastern University Surface Defect Dataset", "Bộ dữ liệu chuẩn 6 lớp khuyết tật bề mặt thép (1.800 ảnh)"],
        ["OMML", "Office Math Markup Language", "Ngôn ngữ biểu diễn công thức toán học chuẩn của Microsoft Word"],
        ["OvR", "One-vs-Rest", "Chiến lược đánh giá đa lớp một-chống-phần-còn-lại"],
        ["PR-AP", "Precision-Recall Average Precision", "Diện tích dưới đường cong Precision-Recall"],
        ["PSF", "Point Spread Function", "Hàm lan tỏa điểm mô hình hóa nhòe chuyển động tuyến tính"],
        ["RepMSDW", "Reparameterizable Multi-Scale Depthwise Conv", "Tích chập sâu đa tỷ lệ 5 nhánh tái tham số hóa khi suy luận"],
        ["ROC-AUC", "Receiver Operating Characteristic Area Under Curve", "Diện tích dưới đường cong ROC"],
        ["ROI", "Region of Interest", "Vùng ảnh quan tâm kích thước chuẩn 224 x 224 pixel"],
        ["SE", "Squeeze-and-Excitation", "Cơ chế chú ý kênh nén-và-kích-thích trong EfficientNet"],
        ["SGD / AdamW", "Adaptive Moment Estimation with Decoupled Weight Decay", "Thuật toán tối ưu hóa tách rời suy giảm trọng số"],
        ["SHA256", "Secure Hash Algorithm 256-bit", "Hàm băm mật mã khóa cứng tính toàn vẹn tập dữ liệu"],
        ["t-SNE", "t-Distributed Stochastic Neighbor Embedding", "Phương pháp giảm chiều phi tuyến trực quan hóa không gian đặc trưng"],
        ["ViT", "Vision Transformer", "Kiến trúc Transformer áp dụng cho thị giác máy tính"],
        ["X-SDD", "Xsteel Surface Defect Dataset", "Bộ dữ liệu khuyết tật bề mặt thép cán nóng mở rộng"],
    ]
    add_styled_table(
        doc,
        "Danh mục thuật ngữ và chữ viết tắt sử dụng trong báo cáo",
        ["Viết tắt", "Thuật ngữ Tiếng Anh", "Giải nghĩa Tiếng Việt"],
        glossary_rows,
        col_widths_cm=[2.6, 6.2, 7.2],
        font_size_pt=9.5,
    )

    doc.add_heading("DANH MỤC BẢNG", level=1)
    p_lot = doc.add_paragraph()
    add_field(p_lot, 'TOC \\h \\z \\c "Bảng"', placeholder="Danh mục Bảng được cập nhật tự động bởi Microsoft Word.", font_size_pt=12.0, italic=True, color=MUTED_RGB)

    doc.add_heading("DANH MỤC HÌNH ẢNH", level=1)
    p_lof = doc.add_paragraph()
    add_field(p_lof, 'TOC \\h \\z \\c "Hình"', placeholder="Danh mục Hình ảnh được cập nhật tự động bởi Microsoft Word.", font_size_pt=12.0, italic=True, color=MUTED_RGB)
