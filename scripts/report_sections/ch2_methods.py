"""Chapter 2: Data, Preprocessing, 4 Model Architectures (with OMML), Optimization & Metrics."""

from __future__ import annotations

from pathlib import Path

from docx import Document

from scripts.docx_theme import (
    add_body_p,
    add_bullet_p,
    add_callout_box,
    add_equation,
    add_figure,
    add_styled_table,
)
from scripts.ml_omml import macc, mdelim, mfrac, mnary, mop, mr, msqrt, msub, msubsup, msup, mtext


def build_chapter2(doc: Document, project_root: Path, layer_profiles: dict) -> None:
    """Build Chapter 2 (~28-32 pages) with full OMML equations and symmetric 4-model depth."""
    deep_figs = project_root / "reports/unified_4models/deep_figures"
    rep_figs = project_root / "reports/figures"

    doc.add_heading("CHƯƠNG 2. DỮ LIỆU VÀ PHƯƠNG PHÁP NGHIÊN CỨU", level=1)

    # ------------------------------------------------------------------
    # 2.1. Tổng quan khuyết tật & Nghiên cứu liên quan
    # ------------------------------------------------------------------
    doc.add_heading("2.1. Tổng quan Khuyết tật Thép và Các Nghiên cứu Liên quan", level=2)
    add_body_p(
        doc,
        "Sáu lớp khuyết tật chuẩn công nghiệp trên dải thép cán nóng mang đặc trưng hình thái, cơ chế hình thành luyện kim và phổ tần số không gian khác nhau rõ rệt. Việc hiểu rõ bản chất vật lý từng lớp giúp lý giải vì sao một số kiến trúc nhạy với biên thô (ResNet-18) hay nhạy với vết nứt vi mô (CA-MS v2) lại thể hiện khác nhau khi chuyển miền hoặc gặp nhiễu băng chuyền:",
    )
    defect_rows = [
        ["0", "crazing", "Mạng lưới vết nứt rạn vi mô đan chéo dày đặc, độ tương phản thấp, dễ bị xóa nhòa khi có Motion Blur."],
        ["1", "inclusion", "Tạp chất phi kim loại (oxit, xỉ) dạng đốm tối kéo dài hoặc cụm nhỏ rải rác trên nền hạt kim loại."],
        ["2", "patches", "Mảng bám/oxy hóa diện tích rộng, hình dạng bất quy tắc, đường biên mờ và phân bố cường độ thấp."],
        ["3", "pitted_surface", "Bề mặt rỗ tổ ong gồm nhiều hốc lõm li ti mật độ cao, dễ nhầm với nền nhiễu hạt của tấm thép thô."],
        ["4", "rolled-in_scale", "Vảy oxit bị trục cán ép dẹt xuống bề mặt tạo vân sọc hoặc đốm vảy có hướng gần song song phương cán."],
        ["5", "scratches", "Vết trầy xước mảnh kéo dài theo trục ngang hoặc dọc, đòi hỏi trường tiếp nhận dị hướng dài."],
    ]
    add_styled_table(
        doc,
        "Đặc trưng hình thái 6 lớp khuyết tật bề mặt thép cán nóng",
        ["Mã", "Tên lớp", "Đặc trưng vật lý và thách thức thị giác máy tính"],
        defect_rows,
        col_widths_cm=[1.2, 3.3, 11.5],
        font_size_pt=10.0,
    )
    add_body_p(
        doc,
        "Ở góc độ xử lý tín hiệu ảnh, sáu lớp khuyết tật trên phân tách thành ba nhóm tần số không gian: (1) Nhóm tần số cao vi mô gồm crazing và pitted_surface, nơi biên vết nứt chỉ rộng 1 – 3 pixel nên rất nhạy với bộ lọc thông thấp hoặc nhòe chuyển động; (2) Nhóm dị hướng kéo dài gồm scratches và rolled-in_scale, đòi hỏi mô hình có khả năng tổng hợp ngữ cảnh dài dọc theo trục ngang (W) hoặc trục dọc (H); và (3) Nhóm cấu trúc vùng rộng gồm patches và inclusion, phụ thuộc mạnh vào tương phản cục bộ và trường tiếp nhận lớn ở các tầng sâu.",
    )

    add_body_p(
        doc,
        "Trong y văn học sâu áp dụng cho kiểm tra bề mặt kim loại, bốn hướng tiếp cận kiến trúc tiêu biểu đã định hình nên bức tranh nghiên cứu hiện tại: (i) Nhóm mạng phần dư cổ điển (ResNet-18, He và cs., 2016) giải quyết suy giảm gradient bằng kết nối tắt đồng nhất; (ii) Nhóm mạng di động tích chập tách chiều sâu (MobileNetV2, Sandler và cs., 2018; EfficientNet-B0, Tan và Le, 2019) tối ưu hóa cân bằng MACs/tham số thông qua nút thắt đảo ngược MBConv và chú ý kênh Squeeze-and-Excitation (SE); (iii) Nhóm mạng chú ý tọa độ và tái tham số hóa (Coordinate Attention, Hou và cs., 2021; RepVGG, Ding và cs., 2021; BlurPool, Zhang, 2019) khắc phục điểm mù định hướng không gian và răng cưa khi giảm mẫu; và (iv) Nhóm mạng lai CNN – Transformer (MobileViT, Mehta và Rastegari, 2021) đưa cơ chế tự chú ý toàn cục vào thiết bị di động.",
    )
    lit_rows = [
        ["He và cs. (2016)", "ResNet-18", "ImageNet / Công nghiệp", "Skip connection giải quyết thoái hóa mạng sâu", "11.18M params; Stem 7x7 giữ biên lớn nhưng nặng"],
        ["Sandler và cs. (2018)", "MobileNetV2", "Phân loại di động", "Inverted Residual + Linear Bottleneck", "DWConv 3x3 đơn tỷ lệ thiếu định hướng trục"],
        ["Woo và cs. (2018)", "CBAM", "Attention nhẹ", "Channel + Spatial Attention tuần tự", "Pooling 2D làm mất tọa độ chính xác"],
        ["Zhang (2019)", "BlurPool", "Chống aliasing CNN", "Lọc thông thấp [1,2,1] trước khi stride=2", "0 tham số học; giữ bất biến dịch chuyển"],
        ["Tan & Le (2019)", "EfficientNet-B0", "Compound Scaling", "MBConv + SE + mở rộng (d, w, r)", "Nhạy với Motion Blur trên hạt vi mô"],
        ["Ding và cs. (2021)", "RepVGG", "Structural Reparam", "Đa nhánh khi train, gộp 1 nhánh khi deploy", "Chưa tích hợp chú ý tọa độ & đa tỷ lệ 1D"],
        ["Hou và cs. (2021)", "Coordinate Attn", "Attention định hướng", "Gộp 1D theo (H,1) và (1,W) giữ vị trí", "Chưa giải quyết aliasing & đa tỷ lệ DWConv"],
        ["Mehta & Rastegari (2021)", "MobileViT-S", "Hybrid CNN-ViT", "Unfold -> MHSA Transformer -> Fold", "Thiếu thiên kiến quy nạp khi dữ liệu vừa"],
        ["Đề xuất Nhóm 6 (2026)", "CA-MS v2 (V2-D)", "Thép cán nóng đa nguồn", "BlurPool + RepMSDW (5->1) + FastCA", "3.125M deploy; cân bằng sạch, Enriched, Blur & Glare"],
    ]
    add_styled_table(
        doc,
        "Tổng hợp các nghiên cứu nền tảng và vị trí đóng góp của đề tài",
        ["Công trình", "Kiến trúc", "Miền áp dụng", "Cơ chế cốt lõi", "Hạn chế / Khoảng trống"],
        lit_rows,
        col_widths_cm=[2.8, 2.5, 2.7, 4.2, 3.8],
        font_size_pt=9.0,
        highlight_row_indices={8},
    )
    add_figure(doc, deep_figs / "fig_arch_00_pipeline_fusion.png", "Sơ đồ tổng quan luồng dữ liệu đa nguồn, tiền xử lý 3 kênh vật lý và Hợp đồng Công bằng cho 4 họ kiến trúc.", width_cm=16.0)

    # ------------------------------------------------------------------
    # 2.2. Bộ dữ liệu đa nguồn chống rò rỉ
    # ------------------------------------------------------------------
    doc.add_heading("2.2. Bộ Dữ liệu Đa nguồn Chống Rò rỉ (roi224-v1.0.0)", level=2)
    add_body_p(
        doc,
        "Để triệt tiêu hiệu ứng bão hòa trần của NEU-DET (1.800 ảnh sạch) và bổ sung biến thiên đa nhà máy luyện kim, nhóm xây dựng bộ dữ liệu hợp nhất roi224-v1.0.0 kết hợp ba nguồn chuẩn: (1) NEU-DET đóng góp 1.800 ảnh gốc (300 ảnh/lớp x 6 lớp); (2) Severstal Steel Defect Detection đóng góp 700 ROI đơn nhãn (175 ảnh/lớp cho 4 lớp crazing, patches, pitted_surface, scratches); và (3) X-SDD đóng góp 350 ROI (175 ảnh/lớp cho 2 lớp inclusion và rolled-in_scale). Tổng cộng thu được 2.850 ROI gốc 224 x 224 px cân bằng tuyệt đối 475 ảnh/lớp (+58.3% so với NEU-DET).",
    )
    add_body_p(
        doc,
        "Quy trình chống rò rỉ dữ liệu được khóa cứng bằng tập lệnh xác minh MANIFEST_LOCK.json (11 tệp CSV với chữ ký SHA256 độc lập): toàn bộ 2.850 ROI gốc được phân tầng theo cặp (nguồn, lớp) thành các tập rời nhau tuyệt đối theo mã định danh ảnh gốc origin_id trước khi thực hiện bất kỳ phép biến đổi hình học nào. Cụ thể: tập huấn luyện gốc train_raw gồm 1.938 ROI (sau đó tăng cường 12 phép xoay/lật bằng BORDER_REFLECT_101 lên 6.600 ảnh trong train_aug), tập val gồm 342 ROI, tập kiểm thử trong miền sạch test_neu_clean gồm 360 ROI (60 ảnh/lớp từ NEU-DET), tập kiểm thử ngoài miền test_enriched gồm 210 ROI (35 ảnh/lớp từ Severstal và X-SDD). Giao thức kiểm tra tự động xác nhận giao tập origin_id giữa train_aug, val, test_neu_clean và test_enriched bằng 0.",
    )
    add_equation(
        doc,
        [
            msub([mr("S")], [mtext("train")]), mop(" ∩ "), msub([mr("S")], [mtext("val")]), mop(" = ∅ , "),
            msub([mr("S")], [mtext("train")]), mop(" ∩ "), msub([mr("S")], [mtext("clean")]), mop(" = ∅ , "),
            msub([mr("S")], [mtext("train")]), mop(" ∩ "), msub([mr("S")], [mtext("enr")]), mop(" = ∅"),
        ],
        "2.0a",
        note="Ràng buộc bất biến tập gốc origin_id rời nhau hoàn toàn trước bước tăng cường xoay/lật BORDER_REFLECT_101.",
    )
    split_rows = [
        ["train_raw.csv", "1.938", "323 / lớp", "NEU + Severstal + X-SDD", "Tập huấn luyện gốc chưa tăng cường"],
        ["train_aug.csv", "6.600", "1.100 / lớp", "NEU + Severstal + X-SDD", "Tập huấn luyện chính thức (xoay/lật phản chiếu gương)"],
        ["val.csv", "342", "57 / lớp", "NEU + Severstal + X-SDD", "Chọn checkpoint tốt nhất (Val Macro-F1, hòa chọn val_loss)"],
        ["test_neu_clean.csv", "360", "60 / lớp", "NEU-DET", "Đánh giá trong miền chuẩn sạch"],
        ["test_enriched.csv", "210", "35 / lớp", "Severstal + X-SDD", "Đánh giá khả năng tổng quát hóa ngoài miền nhà máy"],
        ["test_blur.csv", "720", "120 / lớp", "NEU-DET (7px + 11px)", "Stress test nhòe chuyển động băng chuyền (360 x 2 mức)"],
        ["test_glare.csv", "360", "60 / lớp", "NEU-DET (Glare 0.35)", "Stress test lóa sáng phản quang cục bộ"],
    ]
    add_styled_table(
        doc,
        "Phân bố dữ liệu chuẩn hóa và khóa SHA256 trong gói roi224-v1.0.0",
        ["Tệp Manifest", "Tổng mẫu", "Cân bằng lớp", "Nguồn dữ liệu", "Vai trò trong thực nghiệm"],
        split_rows,
        col_widths_cm=[3.2, 1.8, 2.2, 3.6, 5.2],
        font_size_pt=9.5,
    )
    add_figure(doc, deep_figs / "fig_data_01_eda_splits.png", "Phân bố mẫu đa nguồn (NEU-DET, Severstal, X-SDD), tăng cường Reflect-101 và quy mô 7 tập dữ liệu chuẩn hóa.", width_cm=15.8)

    # ------------------------------------------------------------------
    # 2.3. Tiền xử lý 3 kênh miền & Mô hình nhiễu băng chuyền
    # ------------------------------------------------------------------
    doc.add_heading("2.3. Tiền xử lý 3 Kênh Miền và Mô hình Hóa Nhiễu Băng chuyền", level=2)
    add_body_p(
        doc,
        "Thay vì nhân bản ảnh xám 1 kênh thành 3 kênh giống hệt nhau (gray_3ch) gây dư thừa thông tin, hệ thống áp dụng biểu diễn hợp nhất 3 kênh miền vật lý fusion_3ch = [Grayscale | CLAHE | Bilateral + Sobel] trên từng ROI 224 x 224 px. Kênh 1 giữ nguyên phân bố cường độ sáng gốc; Kênh 2 áp dụng cân bằng biểu đồ mức xám thích nghi giới hạn tương phản (CLAHE, clipLimit = 2.0, lưới 8 x 8) phân phối lại phần vượt ngưỡng cắt T_clip đều trên L = 256 mức xám để làm nổi các vết nứt crazing tương phản yếu mà không khuếch đại quá mức nhiễu hạt; Kênh 3 lọc song phương (Bilateral Filter: d = 5, sigma_color = 35, sigma_space = 35) nhằm bảo toàn biên khuyết tật trong khi triệt tiêu nhiễu hạt bề mặt, sau đó tính độ lớn gradient Sobel 2 chiều:",
    )
    add_equation(
        doc,
        [
            msub([mr("h")], [mtext("CLAHE")]), mdelim([mr("k")]),
            mop(" = "),
            mtext("min"), mdelim([mr("h"), mdelim([mr("k")]), mop(","), msub([mr("T")], [mtext("clip")])]),
            mop(" + "),
            mfrac([mnary([mtext("max"), mdelim([mr("0"), mop(","), mr("h"), mdelim([mr("j")]), mop("-"), msub([mr("T")], [mtext("clip")])])], sub=[mr("j"), mop("="), mr("0")], sup=[mr("L"), mop("-"), mr("1")], chr_val="\u2211")], [mr("L")]),
        ],
        "2.0",
        note="Phép cắt ngưỡng và tái phân phối biểu đồ mức xám cục bộ trong Kênh 2 (CLAHE).",
    )
    add_equation(
        doc,
        [
            mr("W"), mdelim([mr("p"), mop(","), mr("q")]), mop(" = "),
            mtext("exp"), mdelim([mop("-"), mfrac([msup([mop("‖"), mr("p"), mop("-"), mr("q"), mop("‖")], [mr("2")])], [mr("2"), msup([mr("σ")], [mr("s"), mr("2")])])]),
            mop(" · "),
            mtext("exp"),
            mdelim([mop("-"), mfrac([msup([mdelim([msub([mr("I")], [mr("p")]), mop("-"), msub([mr("I")], [mr("q")])], beg="|", end="|")], [mr("2")])], [mr("2"), msup([mr("σ")], [mr("r"), mr("2")])])]),
        ],
        "2.1",
        note="Trọng số lọc song phương (Bilateral Filter) kết hợp khoảng cách không gian sigma_s và chênh lệch cường độ sigma_r.",
    )
    add_equation(
        doc,
        [
            msub([mr("G")], [mtext("Sobel")]),
            mdelim([mr("x"), mop(","), mr("y")]),
            mop(" = "),
            msqrt([msup([mdelim([msub([mr("G")], [mr("x")])])], [mr("2")]), mop(" + "), msup([mdelim([msub([mr("G")], [mr("y")])])], [mr("2")])]),
            mop(" , "),
            msub([mr("G")], [mr("x")]), mop(" = "), msub([mr("K")], [mr("x")]), mop(" * "), msub([mr("I")], [mtext("bilat")]),
            mop(" , "),
            msub([mr("G")], [mr("y")]), mop(" = "), msub([mr("K")], [mr("y")]), mop(" * "), msub([mr("I")], [mtext("bilat")]),
        ],
        "2.2",
        note="Độ lớn biên Sobel hai chiều trích xuất trực tiếp cấu trúc vết xước và rạn nứt cho Kênh 3.",
    )
    add_body_p(
        doc,
        "Khi tăng cường xoay ảnh trên tập huấn luyện, thay vì đệm viền đen (BORDER_CONSTANT = 0) tạo cạnh giả nhân tạo ở bốn góc ảnh, pipeline sử dụng phép đệm phản chiếu gương cv2.BORDER_REFLECT_101. Ngoài ra, để mô phỏng trung thực điều kiện nhà xưởng trong tập Test_Conveyor_Stress, hai mô hình suy giảm vật lý được định nghĩa bằng toán tử chập PSF nhòe chuyển động tuyến tính L (7 px, 11 px và dải lũy tiến 3 – 15 px) và mô hình lóa sáng Gaussian 2D biên độ A (0.35 và dải 0.20 – 0.50):",
    )
    add_equation(
        doc,
        [
            msub([mr("I")], [mtext("blur")]),
            mop(" = "),
            mr("I"), mop(" * "), msub([mr("K")], [mtext("PSF")]),
            mdelim([mr("L"), mop(","), mr("θ")]),
            mop(" , "),
            mnary([msub([mr("K")], [mtext("PSF")]), mdelim([mr("u"), mop(","), mr("v")])], sub=[mr("u"), mop(","), mr("v")], chr_val="\u2211"),
            mop(" = 1 , "),
            msub([mr("I")], [mtext("glare")]),
            mop(" = "),
            mtext("clip"),
            mdelim([mr("I"), mop(" + "), mr("255"), mr("A"), mtext("exp"), mdelim([mop("-"), mfrac([msup([mdelim([mr("x"), mop("-"), msub([mr("x")], [mr("0")])])], [mr("2")]), mop(" + "), msup([mdelim([mr("y"), mop("-"), msub([mr("y")], [mr("0")])])], [mr("2")])], [mr("2"), msup([mr("σ")], [mr("g"), mr("2")])])])], beg="(", end=")"),
        ],
        "2.3",
        note="Mô hình suy giảm băng chuyền: (trái) tích chập PSF nhòe chuyển động góc theta và chiều dài L; (phải) lóa sáng phản quang biên độ A.",
    )
    add_equation(
        doc,
        [
            msub([mr("z")], [mr("c")]),
            mop(" = "),
            mfrac([msub([mr("x")], [mr("c")]), mop(" - "), msub([mr("μ")], [mr("c")])], [msub([mr("σ")], [mr("c")])]),
            mop(" , "),
            mr("μ"), mop(" = "), mdelim([mr("0.4670"), mop(","), mr("0.4912"), mop(","), mr("0.0927")]),
            mop(" , "),
            mr("σ"), mop(" = "), mdelim([mr("0.2002"), mop(","), mr("0.1891"), mop(","), mr("0.1134")]),
        ],
        "2.3b",
        note="Chuẩn hóa Z-score theo thống kê thực nghiệm của tập train_aug (fusion_3ch) đồng nhất cho cả 4 mô hình.",
    )
    add_figure(doc, deep_figs / "fig_data_02_fusion_reflect.png", "Minh họa biểu diễn 3 kênh vật lý fusion_3ch [Grayscale | CLAHE | Bilateral+Sobel] và đối chiếu phép xoay phản chiếu Reflect-101 với Zero-Padding.", width_cm=15.8)

    # ------------------------------------------------------------------
    # 2.4. Thiết kế chi tiết 4 họ kiến trúc đối chứng (CÔNG BẰNG 100%)
    # ------------------------------------------------------------------
    doc.add_heading("2.4. Thiết kế Chi tiết Bốn Họ Kiến trúc Đối chứng", level=2)
    add_body_p(
        doc,
        "Điểm cốt lõi của đồ án là nghiên cứu đối chứng bốn họ kiến trúc mang bốn triết lý thiết kế hoàn toàn khác nhau dưới cùng một Hợp đồng Công bằng. Toàn bộ thông số tầng và số tham số thực tế trong các bảng dưới đây được trích xuất trực tiếp từ các thực thể PyTorch đã khởi tạo và đối soát với file checkpoint.",
    )

    # 2.4.1 CA-ResNet-18
    doc.add_heading("2.4.1. Họ Residual CNN Nâng cấp: CA-ResNet-18 (Phan Thị Như Ngọc)", level=3)
    add_body_p(
        doc,
        "Xuất phát từ xương sống ResNet-18 cổ điển (Stem Conv 7 x 7 s=2 + MaxPool 3 x 3 s=2 kết hợp kết nối tắt đồng nhất bảo toàn biên thô), phiên bản nâng cấp CA-ResNet-18 (11.606M tham số, 1.824G MACs) bổ sung ba cải tiến: (1) Stochastic Depth (DropPath tuyến tính tới 0.15) trên Stage 2–4 để chống quá khớp khi train từ đầu; (2) Hai khối Coordinate Attention (CA3 tỷ lệ nén 32:1 tại Stage 3 14 x 14, CA4 tại Stage 4 7 x 7); và (3) Hợp nhất đa tầng Stage 3 (256-D) + Stage 4 (512-D) qua Linear(768 -> 512) + BN + ReLU trước bộ phân lớp:",
    )
    add_equation(
        doc,
        [
            msub([mr("y")], [mr("l")]),
            mop(" = "),
            mr("σ"),
            mdelim([msub([mr("W")], [mr("l"), mop(","), mr("2")]), mop(" · "), mr("σ"), mdelim([msub([mr("W")], [mr("l"), mop(","), mr("1")]), msub([mr("x")], [mr("l")])]), mop(" + "), msub([mr("W")], [mr("s")]), msub([mr("x")], [mr("l")])]),
        ],
        "2.4",
        note="Phương trình khối BasicBlock trong ResNet-18, với W_s là ánh xạ đồng nhất I hoặc tích chập 1x1 khi đổi kích thước.",
    )
    add_equation(
        doc,
        [
            mfrac([mr("∂"), mr("L")], [mr("∂"), msub([mr("x")], [mr("l")])]),
            mop(" = "),
            mfrac([mr("∂"), mr("L")], [mr("∂"), msub([mr("x")], [mr("L")])]),
            mdelim([mr("1"), mop(" + "), mfrac([mr("∂")], [mr("∂"), msub([mr("x")], [mr("l")])]), mnary([mr("F"), mdelim([msub([mr("x")], [mr("i")]), mop(","), msub([mr("W")], [mr("i")])])], sub=[mr("i"), mop("="), mr("l")], sup=[mr("L"), mop("-"), mr("1")], chr_val="\u2211")]),
        ],
        "2.4b",
        note="Dòng truyền gradient trực tiếp qua các kết nối phần dư giúp mạng hội tụ ổn định khi huấn luyện từ đầu.",
    )
    add_body_p(
        doc,
        "Ở tầng đầu vào Stem, bộ lọc Conv 7 x 7 bước nhảy 2 kết hợp MaxPool 3 x 3 bước nhảy 2 đóng vai trò bộ tích phân không gian vùng rộng (Receptive Field = 11 px ngay trước Stage 1). Khi tín hiệu ảnh bị nhòe chuyển động tuyến tính làm suy giảm mạnh biên tần số cao của crazing, cấu trúc phần dư vẫn bảo toàn được biên cường độ bậc thấp và truyền qua các khối BasicBlock mà không bị triệt tiêu bởi phép gộp kênh toàn cục.",
    )
    r18_rows = [[s["stage"], f"{s['params']:,}", f"{s['pct']:.2f}%"] for s in layer_profiles["resnet18"]["stages"]]
    add_styled_table(
        doc,
        f"Cấu trúc tầng và phân bố tham số thực tế của ResNet-18 (Tổng: {layer_profiles['resnet18']['total_params']:,} tham số)",
        ["Tầng / Giai đoạn", "Số tham số", "Tỷ trọng (%)"],
        r18_rows,
        col_widths_cm=[10.2, 3.2, 2.6],
        font_size_pt=9.5,
    )
    rf_rows = [
        ["Stem (Conv 7x7 s=2)", "112 x 112", "7 px", "Tích hợp ngữ cảnh vùng rộng ban đầu"],
        ["MaxPool (3x3 s=2)", "56 x 56", "11 px", "Giảm nhiễu hạt vi mô trước các khối dư"],
        ["Stage 1 (2x BasicBlock 3x3)", "56 x 56", "19 -> 27 px", "Bắt trọn đốm rỗ và rạn nứt vừa"],
        ["Stage 2 (BasicBlock s=2)", "28 x 28", "43 -> 59 px", "Bao phủ vết xước trung bình"],
        ["Stage 3 (BasicBlock s=2)", "14 x 14", "99 -> 131 px", "Tổng hợp hình thái vảy cán và mảng bám"],
        ["Stage 4 (BasicBlock s=2)", "7 x 7", "211 -> 275 px", "Trường tiếp nhận vượt toàn ảnh 224x224"],
    ]
    add_styled_table(
        doc,
        "Tiến trình mở rộng trường tiếp nhận lý thuyết (Receptive Field) qua các tầng ResNet-18",
        ["Giai đoạn", "Độ phân giải", "Trường tiếp nhận", "Ý nghĩa trích xuất khuyết tật thép"],
        rf_rows,
        col_widths_cm=[4.2, 2.5, 3.1, 6.2],
        font_size_pt=9.2,
    )
    add_figure(doc, deep_figs / "fig_arch_01_resnet18.png", "Sơ đồ kiến trúc nâng cấp CA-ResNet-18 (11.606M tham số, 1.824G MACs, DropPath 0.15 + CA3/CA4 + hợp nhất Stage 3–4).", width_cm=16.0)

    # 2.4.2 MSF-EfficientNet-B0 V5
    doc.add_heading("2.4.2. Họ Compound-Scaled CNN Nâng cấp: MSF-EfficientNet-B0 V5 (Nguyễn Thanh Huyền)", level=3)
    add_body_p(
        doc,
        "Để khắc phục điểm yếu của EfficientNet-B0 gốc (GAP trong SE làm mất tọa độ không gian khi nhòe chuyển động), phiên bản MSF-EfficientNet-B0 V5 (4.263M tham số, 0.444G MACs) trích xuất đặc trưng tại ba độ phân giải (Stage 3: 40 x 28 x 28, Stage 5 + CA5: 112 x 14 x 14, Stage 8: 1280 x 7 x 7), chiếu đồng bộ về 96 x 14 x 14 rồi trộn qua khối _MultiScaleFuse (chia đôi 144 | 144 qua DWConv 3 x 3 và DWConv 5 x 5) kèm Coordinate Attention (r = 8) trước đầu phân loại 256-D (giữ nguyên Single Cross-Entropy Loss, không EMA):",
    )
    add_equation(
        doc,
        [
            mr("d"), mop(" = "), msup([mr("α")], [mr("ϕ")]), mop(" , "),
            mr("w"), mop(" = "), msup([mr("β")], [mr("ϕ")]), mop(" , "),
            mr("r"), mop(" = "), msup([mr("γ")], [mr("ϕ")]), mop(" , "),
            mtext("s.t. "), mr("α"), mop(" · "), msup([mr("β")], [mr("2")]), mop(" · "), msup([mr("γ")], [mr("2")]), mop(" ≈ "), mr("2"),
        ],
        "2.5",
        note="Ràng buộc mở rộng đồng đều Compound Scaling của EfficientNet (alpha=1.2, beta=1.1, gamma=1.15 tại B0 với phi=1).",
    )
    add_body_p(
        doc,
        "Khối tính toán cốt lõi của EfficientNet-B0 là MBConv6 tích hợp cơ chế chú ý kênh Squeeze-and-Excitation (SE). Phép Squeeze nén toàn bộ bản đồ đặc trưng H x W thành một vector 1 x 1 x C qua Global Average Pooling, sau đó tái hiệu chuẩn tầm quan trọng từng kênh bằng hai lớp Linear (tỷ lệ nén r_se = 4) với hàm kích hoạt SiLU/Swish và Sigmoid. Cơ chế SE giúp EfficientNet-B0 cực kỳ nhạy bén trong việc chọn lọc các kênh đặc trưng mang dấu ấn chuyển miền khi đánh giá trên Test_Enriched, nhưng đồng thời việc gộp 2D toàn cục thành một điểm 1 x 1 khiến mô hình mất định vị không gian khi cạnh vi mô crazing bị làm nhòe.",
    )
    add_equation(
        doc,
        [
            msub([mr("s")], [mtext("SE")]),
            mop(" = "),
            mr("σ"),
            mdelim([msub([mr("W")], [mr("2")]), mop(" · "), mtext("SiLU"), mdelim([msub([mr("W")], [mr("1")]), mop(" · "), mtext("GAP"), mdelim([mr("X")])])]),
            mop(" , "),
            macc([mr("X")], "\u02dc"),
            mop(" = "),
            msub([mr("s")], [mtext("SE")]), mop(" ⊙ "), mr("X"),
        ],
        "2.6",
        note="Cơ chế chú ý kênh Squeeze-and-Excitation (SE) trong mỗi khối MBConv của EfficientNet-B0.",
    )
    add_equation(
        doc,
        [
            mtext("SiLU"), mdelim([mr("x")]),
            mop(" = "),
            mr("x"), mop(" · "), mr("σ"), mdelim([mr("x")]),
            mop(" = "),
            mfrac([mr("x")], [mr("1"), mop(" + "), msup([mr("e")], [mop("-"), mr("x")])]),
        ],
        "2.6b",
        note="Hàm kích hoạt trơn không đơn điệu SiLU/Swish trong EfficientNet-B0 giúp gradient mượt quanh vùng 0.",
    )
    add_equation(
        doc,
        [
            msub([mr("Y")], [mtext("MBConv")]),
            mop(" = "),
            mr("X"), mop(" + "),
            mtext("Drop"),
            mdelim([msub([mr("W")], [mtext("proj")]), mop(" · "), mtext("SE"), mdelim([mtext("DWConv"), mdelim([msub([mr("W")], [mtext("exp")]), mr("X")])])]),
        ],
        "2.6c",
        note="Luồng biến đổi tensor đầy đủ trong khối MBConv6: mở rộng kênh 1x1, tích chập sâu, chú ý SE và chiếu tuyến tính.",
    )
    eb0_rows = [[s["stage"], f"{s['params']:,}", f"{s['pct']:.2f}%"] for s in layer_profiles["efficientnet_b0"]["stages"]]
    add_styled_table(
        doc,
        f"Cấu trúc tầng và phân bố tham số thực tế của EfficientNet-B0 (Tổng: {layer_profiles['efficientnet_b0']['total_params']:,} tham số)",
        ["Tầng / Giai đoạn", "Số tham số", "Tỷ trọng (%)"],
        eb0_rows,
        col_widths_cm=[10.2, 3.2, 2.6],
        font_size_pt=9.5,
    )
    add_figure(doc, deep_figs / "fig_arch_02_efficientnet_b0.png", "Sơ đồ kiến trúc nâng cấp MSF-EfficientNet-B0 V5 với hợp nhất đa tỷ lệ 14 x 14 và Coordinate Attention (4.263M tham số, 0.444G MACs).", width_cm=16.0)

    # 2.4.3 MobileViT-S V9 Clean
    doc.add_heading("2.4.3. Họ Hybrid CNN – Vision Transformer Nâng cấp: MobileViT-S V9 Clean (Lê Nguyễn Châu Anh)", level=3)
    add_body_p(
        doc,
        "Để giải quyết hạn chế thiếu thiên kiến quy nạp không gian của MobileViT-S V1 khi huấn luyện từ đầu trên 6.600 ảnh, phiên bản MobileViT-S V9 Clean (5.511M deploy, 1.472G MACs) tích hợp đồng thời: (1) BlurPool chống aliasing (nhân 5-tap tại Stem và 3-tap tại Stages 1–4); (2) RepMSDW (5 nhánh -> 1 nhánh deploy) + DropPath(0.05) + Squeeze-and-Excitation + Residual Coordinate Attention tại Stages 2–4; và (3) Hợp nhất thống kê Mean + Std liên tầng (deep + 0.35 * fusion):",
    )
    add_equation(
        doc,
        [
            mtext("Attn"), mdelim([mr("Q"), mop(","), mr("K"), mop(","), mr("V")]),
            mop(" = "),
            mtext("softmax"),
            mdelim([mfrac([mr("Q"), msup([mr("K")], [mr("T")])], [msqrt([msub([mr("d")], [mr("k")])])])]),
            mr("V"),
            mop(" , "),
            msub([mr("X")], [mtext("G")]), mop(" = "), mtext("Fold"), mdelim([mtext("Transformer"), mdelim([mtext("Unfold"), mdelim([msub([mr("X")], [mtext("L")])])])]),
        ],
        "2.7",
        note="Cơ chế tự chú ý toàn cục giữa các token không gian trong khối MobileViT Block trước khi gấp lại (Fold) và hợp nhất.",
    )
    add_equation(
        doc,
        [
            msub([mr("C")], [mtext("MHSA")]),
            mop(" = "),
            mr("O"),
            mdelim([msup([mr("N")], [mr("2")]), mr("d"), mop(" + "), mr("N"), msup([mr("d")], [mr("2")])]),
            mop(" , "),
            mr("N"), mop(" = "), mfrac([mr("H"), mr("W")], [msup([mr("P")], [mr("2")])]),
        ],
        "2.7b",
        note="Độ phức tạp bậc hai theo số token không gian N trong MobileViT Block (P = 2x2) lý giải chi phí CPU 72.80 ms.",
    )
    add_equation(
        doc,
        [
            msub([mr("Z")], [mtext("out")]),
            mop(" = "),
            msub([mr("W")], [mtext("fuse")]),
            mdelim([mtext("Concat"), mdelim([mr("X"), mop(","), msub([mr("X")], [mtext("G")])])]),
            mop(" , "),
            mtext("FFN"), mdelim([mr("z")]),
            mop(" = "),
            msub([mr("W")], [mr("2")]),
            mtext("SiLU"), mdelim([msub([mr("W")], [mr("1")]), mr("z")]),
        ],
        "2.7b2",
        note="Khối hợp nhất cục bộ-toàn cục và mạng truyền thẳng FFN trong MobileViT-S.",
    )
    add_body_p(
        doc,
        "Về mặt lý thuyết, cơ chế tự chú ý toàn cục giúp MobileViT-S có trường tiếp nhận toàn ảnh ngay từ tầng giữa. Tuy nhiên, khác với tích chập thuần túy sở hữu thiên kiến quy nạp mạnh về tính bất biến dịch chuyển (translation equivariance) và lân cận cục bộ, lớp Transformer trong MobileViT-S đòi hỏi tập dữ liệu cực lớn hoặc tiền huấn luyện ImageNet để hội tụ tối ưu. Thực nghiệm Chương 3 sẽ kiểm chứng giả thuyết này dưới điều kiện huấn luyện từ đầu (6.600 ảnh).",
    )
    mvt_rows = [[s["stage"], f"{s['params']:,}", f"{s['pct']:.2f}%"] for s in layer_profiles["mobilevit_s"]["stages"]]
    add_styled_table(
        doc,
        f"Cấu trúc tầng và phân bố tham số thực tế của MobileViT-S (Tổng: {layer_profiles['mobilevit_s']['total_params']:,} tham số)",
        ["Tầng / Giai đoạn", "Số tham số", "Tỷ trọng (%)"],
        mvt_rows,
        col_widths_cm=[10.2, 3.2, 2.6],
        font_size_pt=9.5,
    )
    add_figure(doc, deep_figs / "fig_arch_03_mobilevit_s.png", "Sơ đồ kiến trúc nâng cấp MobileViT-S V9 Clean tích hợp BlurPool, RepMSDW, DropPath(0.05) và hợp nhất đa tầng (5.511M deploy, 1.472G MACs).", width_cm=16.0)

    # 2.4.4 CA-MS-MobileNetV2 v1 & v2 (V2-D)
    doc.add_heading("2.4.4. Họ Lightweight Attention CNN Đề xuất: CA-MS-MobileNetV2 v1 -> v2 (Nguyễn Trung Kiên)", level=3)
    add_body_p(
        doc,
        "Xuất phát từ xương sống MobileNetV2 chuẩn (2.232M tham số, 0.326G MACs), thế hệ CA-MS-MobileNetV2 v1 thay thế tích chập sâu DWConv 3 x 3 đơn tỷ lệ tại Stage 4–6 (28 x 28 và 14 x 14) bằng nhánh chia đôi kênh 50/50 (Channel-Split DWConv 3 x 3 + 5 x 5) kết hợp Coordinate Attention (CA). Trong khối Inverted Residual chuẩn của MobileNetV2, tensor đầu vào được mở rộng kênh theo hệ số t = 6, lọc không gian bằng DWConv 3 x 3 rồi chiếu tuyến tính về chiều nhỏ hơn (Linear Bottleneck) để tránh mất thông tin do ReLU6:",
    )
    add_equation(
        doc,
        [
            msub([mr("Y")], [mtext("MV2")]),
            mop(" = "),
            mr("X"), mop(" + "),
            msub([mr("W")], [mtext("proj")]),
            mop(" · "),
            mtext("DWConv"),
            mdelim([mtext("ReLU6"), mdelim([msub([mr("W")], [mtext("exp")]), mr("X")])]),
        ],
        "2.7b3",
        note="Khối Inverted Residual + Linear Bottleneck nền tảng của MobileNetV2 (không đặt ReLU6 sau phép chiếu cuối).",
    )
    add_body_p(
        doc,
        "Để đối chứng trực tiếp, biến thể CBAM-MobileNetV2 bổ sung cơ chế chú ý tuần tự kênh và không gian (Channel + Spatial Attention):",
    )
    add_equation(
        doc,
        [
            msub([mr("M")], [mr("c")]), mdelim([mr("F")]),
            mop(" = "),
            mr("σ"), mdelim([mtext("MLP"), mdelim([mtext("AvgPool"), mdelim([mr("F")])]), mop(" + "), mtext("MLP"), mdelim([mtext("MaxPool"), mdelim([mr("F")])])]),
            mop(" , "),
            msub([mr("M")], [mr("s")]), mdelim([mr("F'")]),
            mop(" = "),
            mr("σ"), mdelim([msup([mr("f")], [mtext("7x7")]), mdelim([mtext("Concat"), mdelim([mtext("AvgPool"), mdelim([mr("F'")]), mop(","), mtext("MaxPool"), mdelim([mr("F'")])])])]),
        ],
        "2.7b4",
        note="Cơ chế chú ý kênh và không gian tuần tự trong CBAM-MobileNetV2; gộp 2D làm mất tọa độ trục chính xác.",
    )
    add_body_p(
        doc,
        "Tuy CA-MS v1 đã vượt MobileNetV2 và CBAM trên tập sạch (99.45%) và Glare (98.52%), v1 vẫn vấp phải ba điểm nghẽn: (1) giảm mẫu bằng stride=2 gây răng cưa aliasing làm vỡ các vết nứt crazing mảnh; (2) chia đôi kênh 50/50 làm giảm một nửa mật độ biểu diễn ở mỗi tỷ lệ lọc; và (3) hàm Hardswish tự viết làm chậm suy luận GPU.",
    )

    add_body_p(
        doc,
        "Thế hệ CA-MS-MobileNetV2 v2 (cấu hình tối ưu V2-D) khắc phục triệt để cả ba điểm nghẽn trên thông qua ba cải tiến đồng bộ với width_mult = 1.10 và khóa cứng last_channel = 1280:",
    )
    add_equation(
        doc,
        [
            msub([mr("K")], [mtext("BlurPool")]),
            mop(" = "),
            mfrac([mr("1")], [mr("16")]),
            mdelim([mr("1"), mop(" "), mr("2"), mop(" "), mr("1")], beg="[", end="]"),
            msup([mdelim([mr("1"), mop(" "), mr("2"), mop(" "), mr("1")], beg="[", end="]")], [mr("T")]),
        ],
        "2.7c",
        note="Bộ lọc thông thấp 2D cố định [1,2,1] x [1,2,1]^T / 16 trong BlurPool2d (0 tham số học) khử răng cưa trước bước stride=2.",
    )
    add_bullet_p(
        doc,
        "Tại Wide Stem và mọi bước giảm độ phân giải stride = 2 (Stage 2, 3, 4, 6), phép tích chập được tách thành DWConv stride=1 theo sau bởi BlurPool2d(stride=2) dùng bộ lọc thông thấp cố định tách rời [1, 2, 1] x [1, 2, 1]^T / 16 (0 tham số học), triệt tiêu răng cưa tần số cao trước khi lấy mẫu dưới.",
        bold_prefix="(1) Anti-Aliased Wide Stem & BlurPool2d: ",
    )
    add_bullet_p(
        doc,
        "Đặt tại Stage 3–6: trong pha huấn luyện, khối chạy song song 5 nhánh trên 100% số kênh (DW 5x5 + BN, DW 3x3 + BN, DW 1x5 + BN, DW 5x1 + BN và Identity + BN khi stride=1) để học đồng thời cả đặc trưng đẳng hướng đa tỷ lệ lẫn vết xước dị hướng 1x5/5x1. Khi suy luận, phương thức switch_to_deploy() gộp đại số toàn bộ 5 nhánh thành duy nhất một lớp DWConv 5 x 5 có bias (sai số toán học thực nghiệm <= 3.58e-7):",
        bold_prefix="(2) Tái tham số hóa Cấu trúc RepMSDW (5 nhánh -> 1 nhánh): ",
    )
    add_equation(
        doc,
        [
            msub([mr("W")], [mtext("fused")]),
            mop(" = "),
            mfrac([mr("γ")], [msqrt([msup([mr("σ")], [mr("2")]), mop(" + "), mr("ε")])]),
            mr("W"),
            mop(" , "),
            msub([mr("b")], [mtext("fused")]),
            mop(" = "),
            mr("β"), mop(" - "),
            mfrac([mr("γ"), mr("μ")], [msqrt([msup([mr("σ")], [mr("2")]), mop(" + "), mr("ε")])]),
        ],
        "2.7d",
        note="Bước 1 của RepMSDW: gộp tuyến tính từng nhánh Conv (hoặc Identity) với lớp BatchNorm đi kèm.",
    )
    add_equation(
        doc,
        [
            msub([mr("W")], [mtext("deploy")]),
            mop(" = "),
            mnary(
                [mtext("Pad5x5"), mdelim([msub([mr("W")], [mtext("fused"), mop(","), mr("k")])])],
                sub=[mr("k"), mop("∈"), mdelim([mtext("5x5,3x3,1x5,5x1,Id")], beg="{", end="}")],
                chr_val="\u2211",
            ),
            mop(" , "),
            msub([mr("b")], [mtext("deploy")]),
            mop(" = "),
            mnary(
                [msub([mr("b")], [mtext("fused"), mop(","), mr("k")])],
                sub=[mr("k")],
                chr_val="\u2211",
            ),
        ],
        "2.8",
        note="Bước 2 của RepMSDW: đệm không (zero-padding) về tâm 5x5 và cộng đại số thành 1 lớp DWConv 5x5 duy nhất lúc suy luận.",
    )
    add_bullet_p(
        doc,
        "Đặt tại Stage 4–6 (all_blocks): phân rã gộp toàn cục 2D thành hai luồng 1D theo trục ngang (H, 1) và dọc (1, W) nhằm giữ chính xác tọa độ vết xước dài hoặc đốm vi mô, sử dụng nn.Hardswish và nn.Hardsigmoid gốc của PyTorch để tối ưu nhân CUDA khi triển khai:",
        bold_prefix="(3) FastCoordinateAttention (FastCA): ",
    )
    add_equation(
        doc,
        [
            msubsup([mr("z")], [mr("c")], [mr("h")]), mdelim([mr("h")]),
            mop(" = "),
            mfrac([mr("1")], [mr("W")]),
            mnary([msub([mr("x")], [mr("c")]), mdelim([mr("h"), mop(","), mr("i")])], sub=[mr("0"), mop("≤"), mr("i"), mop("<"), mr("W")], chr_val="\u2211"),
            mop(" , "),
            msubsup([mr("z")], [mr("c")], [mr("w")]), mdelim([mr("w")]),
            mop(" = "),
            mfrac([mr("1")], [mr("H")]),
            mnary([msub([mr("x")], [mr("c")]), mdelim([mr("j"), mop(","), mr("w")])], sub=[mr("0"), mop("≤"), mr("j"), mop("<"), mr("H")], chr_val="\u2211"),
            mop(" , "),
            msub([mr("y")], [mr("c")]),
            mop(" = "),
            msub([mr("x")], [mr("c")]), mop(" ⊙ "), msup([mr("g")], [mr("h")]), mop(" ⊙ "), msup([mr("g")], [mr("w")]),
        ],
        "2.9",
        note="Phân rã gộp tọa độ 1D theo chiều cao/rộng và nhân trọng số chú ý hai chiều trong FastCA.",
    )
    add_equation(
        doc,
        [
            mtext("Hardswish"), mdelim([mr("x")]),
            mop(" = "),
            mr("x"), mop(" · "),
            mfrac([mtext("ReLU6"), mdelim([mr("x"), mop(" + "), mr("3")])], [mr("6")]),
            mop(" , "),
            mtext("Hardsigmoid"), mdelim([mr("x")]),
            mop(" = "),
            mfrac([mtext("ReLU6"), mdelim([mr("x"), mop(" + "), mr("3")])], [mr("6")]),
        ],
        "2.9b",
        note="Hàm kích hoạt tuyến tính từng đoạn gốc PyTorch trong FastCA loại bỏ phép tính exp() tốn kém khi suy luận.",
    )
    v2_rows = [[s["stage"], f"{s['params']:,}", f"{s['pct']:.2f}%"] for s in layer_profiles["ca_ms_mobilenetv2_v2"]["stages"]]
    add_styled_table(
        doc,
        f"Cấu trúc tầng và phân bố tham số thực tế của CA-MS-MobileNetV2 v2 V2-D (Train: {layer_profiles['ca_ms_mobilenetv2_v2']['total_params']:,} -> Deploy: {layer_profiles['ca_ms_mobilenetv2_v2']['deploy_params']:,} tham số)",
        ["Tầng / Giai đoạn", "Số tham số (Train)", "Tỷ trọng (%)"],
        v2_rows,
        col_widths_cm=[10.2, 3.2, 2.6],
        font_size_pt=9.5,
    )
    add_figure(doc, deep_figs / "fig_arch_04_cams_v2.png", "Sơ đồ kiến trúc đề xuất CA-MS-MobileNetV2 v2 (V2-D) tích hợp BlurPool2d, RepMSDW (5 nhánh -> 1 nhánh) và FastCA.", width_cm=16.0)

    # 2.4.5 Theoretical comparison matrix
    doc.add_heading("2.4.5. Bảng Tổng hợp So sánh Lý thuyết 4 Họ Kiến trúc", level=3)
    theo_rows = [
        ["CA-ResNet-18", "Residual + CA Fusion", "11.606M / 1.824G", "Conv 7x7 + MaxPool", "CA3/CA4 (r=32)", "Mạnh (DropPath 0.15)", "Thấp GPU (3.79 ms T4)"],
        ["MSF-EffNet-B0 V5", "Compound + MSF 14^2", "4.263M / 0.444G", "Conv 3x3 s=2 + MSF", "SE + CA5 + Head CA", "Tốt (DW 3x3 + 5x5)", "Trung bình (9.74 ms T4)"],
        ["MobileViT-S V9", "Hybrid CNN-ViT + RepMS", "5.511M / 1.472G", "BlurPool 5-tap/3-tap", "MHSA + SE + ResCA", "Mạnh (Mean+Std 0.35)", "Cao MACs (12.05 ms T4)"],
        ["CA-MS v2 (V2-D)", "Lightweight Attn CNN", "3.125M / 0.457G", "Wide 3x3+BlurPool+5x5", "FastCA (tọa độ 1D)", "Mạnh + chống aliasing", "Nhẹ nhất (10.04 ms T4)"],
    ]
    add_styled_table(
        doc,
        "So sánh đặc tính lý thuyết và thiên kiến quy nạp của 4 họ kiến trúc chính thức",
        ["Mô hình", "Họ kiến trúc", "Params / MACs", "Stem & Downsample", "Cơ chế Attention", "Thiên kiến quy nạp", "Chi phí suy luận"],
        theo_rows,
        col_widths_cm=[2.5, 2.5, 2.4, 2.5, 2.3, 2.1, 1.7],
        font_size_pt=8.8,
        highlight_row_indices={3},
    )

    # ------------------------------------------------------------------
    # 2.5. Hợp đồng tối ưu hóa
    # ------------------------------------------------------------------
    doc.add_heading("2.5. Chiến lược Huấn luyện, Tối ưu hóa và Vá lỗi AMP Scheduler", level=2)
    add_body_p(
        doc,
        "Toàn bộ các mô hình được huấn luyện từ đầu (khởi tạo Kaiming He) trọn vẹn 80 epoch (không dừng sớm) nhằm bảo đảm nhánh Cosine Annealing đi hết chu kỳ hội tụ mịn. Hàm mục tiêu sử dụng Cross-Entropy có làm mịn nhãn (Label Smoothing epsilon = 0.05) để chống tự tin thái quá trên dữ liệu đa nguồn, kết hợp bộ tối ưu AdamW (lr_max = 1e-3, weight_decay = 5e-4, cắt chuẩn gradient <= 2.0):",
    )
    add_equation(
        doc,
        [
            mtext("Var"), mdelim([msub([mr("W")], [mr("l")])]),
            mop(" = "),
            mfrac([mr("2")], [msub([mr("n")], [mtext("in"), mop(","), mr("l")])]),
            mop(" , "),
            msub([mr("W")], [mr("l")]), mop(" ~ "), mr("N"), mdelim([mr("0"), mop(","), mfrac([mr("2")], [msub([mr("n")], [mtext("in"), mop(","), mr("l")])])]),
        ],
        "2.9c",
        note="Khởi tạo trọng số Kaiming He bảo toàn phương sai tín hiệu qua các tầng ReLU/ReLU6 khi huấn luyện từ đầu.",
    )
    add_equation(
        doc,
        [
            msub([mr("L")], [mtext("LS")]),
            mop(" = - "),
            mnary(
                [mdelim([mdelim([mr("1"), mop(" - "), mr("ε")]), msub([mr("y")], [mr("c")]), mop(" + "), mfrac([mr("ε")], [mr("K")])]), mtext("log"), mdelim([msub([mr("p")], [mr("c")])])],
                sub=[mr("c"), mop("="), mr("1")],
                sup=[mr("K")],
                chr_val="\u2211",
            ),
        ],
        "2.10",
        note="Hàm mất mát Cross-Entropy làm mịn nhãn (K=6, epsilon=0.05) chống quá khớp tự tin trên dữ liệu đa nguồn.",
    )
    add_equation(
        doc,
        [
            mr("η"), mdelim([mr("t")]),
            mop(" = "),
            msub([mr("η")], [mtext("max")]),
            mop(" · "),
            mfrac([mr("t")], [msub([mr("T")], [mr("w")])]),
            mop("  (1 ≤ t ≤ "), msub([mr("T")], [mr("w")]), mop(")"),
        ],
        "2.10a1",
        note="Pha khởi động tuyến tính (Linear Warmup) trong 5 epoch đầu từ 0.0002 lên 0.0010.",
    )
    add_equation(
        doc,
        [
            mr("η"), mdelim([mr("t")]),
            mop(" = "),
            msub([mr("η")], [mtext("min")]),
            mop(" + "),
            mfrac([mr("1")], [mr("2")]),
            mdelim([msub([mr("η")], [mtext("max")]), mop(" - "), msub([mr("η")], [mtext("min")])]),
            mdelim([mr("1"), mop(" + "), mtext("cos"), mdelim([mfrac([mr("π"), mdelim([mr("t"), mop(" - "), msub([mr("T")], [mr("w")])])], [mr("T"), mop(" - "), msub([mr("T")], [mr("w")])])])]),
        ],
        "2.10a",
        note="Lịch trình hạ tốc độ học Cosine Annealing sau T_w = 5 epoch Linear Warmup (eta_max = 1e-3, eta_min = 1e-5).",
    )
    hp_rows = [
        ["Số epoch & Dừng sớm", "80 epoch cố định; early_stopping_patience = 0", "Bảo đảm Cosine Annealing đi hết chu kỳ mịn"],
        ["Kích thước lô (Batch)", "32 (nhất quán cho Train, Val, Test)", "Công bằng gradient noise giữa 4 họ mô hình"],
        ["Bộ tối ưu & Weight Decay", "AdamW (lr_max = 1e-3, wd = 5e-4)", "Tách rời suy giảm trọng số chống quá khớp"],
        ["Lịch trình Learning Rate", "5-epoch Linear Warmup -> Cosine (eta_min = 1e-5)", "Ổn định khởi đầu từ đầu (weights=None)"],
        ["Làm mịn nhãn & Cắt Grad", "Label Smoothing = 0.05; grad_clip_norm = 2.0", "Giảm tự tin thái quá trên dữ liệu đa nguồn"],
        ["Hòa chọn Checkpoint", "Val Macro-F1 cao nhất; hòa chọn Val Loss thấp nhất", "Loại bỏ nhiễu lượng tử hóa F1 trên 342 mẫu Val"],
    ]
    add_styled_table(
        doc,
        "Bảng khóa cứng siêu tham số huấn luyện theo Hợp đồng Công bằng cho cả 4 mô hình",
        ["Siêu tham số", "Giá trị khóa cứng", "Cơ sở kỹ thuật"],
        hp_rows,
        col_widths_cm=[4.2, 5.8, 6.0],
        font_size_pt=9.5,
    )
    add_equation(
        doc,
        [
            msub([mr("θ")], [mr("t"), mop("+"), mr("1")]),
            mop(" = "),
            msub([mr("θ")], [mr("t")]),
            mop(" - "),
            msub([mr("η")], [mr("t")]),
            mdelim([mfrac([macc([mr("m")], "\u0302"), mop(" ")], [msqrt([macc([mr("v")], "\u0302")]), mop(" + "), mr("ε")]), mop(" + "), mr("λ"), msub([mr("θ")], [mr("t")])]),
        ],
        "2.10b",
        note="Cập nhật tham số AdamW tách rời hệ số suy giảm trọng số lambda = 5e-4 (decoupled weight decay).",
    )
    add_body_p(
        doc,
        "Một phát hiện kỹ thuật quan trọng khi chạy huấn luyện AMP FP16 trên PyTorch 2.11+ (Kaggle Tesla T4): thuộc tính nội bộ optimizer._step_count không còn phản ánh đúng việc bỏ qua bước cập nhật khi tràn số GradScaler. Nhóm đã vá trực tiếp bộ lập lịch trong src/engine/trainer.py bằng cách so sánh scale_before và scaler.get_scale() sau scaler.step(optimizer) + scaler.update(), chỉ gọi scheduler.step() khi bước tối ưu thực sự được thực thi, bảo toàn chính xác dải học từ 0.0002 (epoch 1) lên 0.0010 (epoch 5) và hạ mịn về 1.04e-5 ở epoch 80.",
    )

    # ------------------------------------------------------------------
    # 2.6. Độ đo đánh giá, Kiểm định thống kê & XAI
    # ------------------------------------------------------------------
    doc.add_heading("2.6. Độ đo Đánh giá, Kiểm định Thống kê và Giải thích XAI", level=2)
    add_body_p(
        doc,
        "Hiệu năng phân loại được đánh giá bằng Macro-F1 (trung bình cộng đều trên cả 6 lớp), OvR ROC-AUC, OvR PR-AP và độ lệch chuẩn mẫu (ddof = 1) qua 3 seeds. Chất lượng tách cụm trong không gian đặc trưng trước lớp Linear được lượng hóa bằng hệ số Silhouette (càng gần +1 càng tốt) và chỉ số Davies-Bouldin DBI (càng nhỏ càng tốt):",
    )
    add_equation(
        doc,
        [
            msub([mr("P")], [mr("c")]), mop(" = "), mfrac([msub([mtext("TP")], [mr("c")])], [msub([mtext("TP")], [mr("c")]), mop(" + "), msub([mtext("FP")], [mr("c")])]),
            mop(" , "),
            msub([mr("R")], [mr("c")]), mop(" = "), mfrac([msub([mtext("TP")], [mr("c")])], [msub([mtext("TP")], [mr("c")]), mop(" + "), msub([mtext("FN")], [mr("c")])]),
            mop(" , "),
            mtext("Macro-F1"), mop(" = "), mfrac([mr("1")], [mr("K")]),
            mnary([mfrac([mr("2"), msub([mr("P")], [mr("c")]), msub([mr("R")], [mr("c")])], [msub([mr("P")], [mr("c")]), mop(" + "), msub([mr("R")], [mr("c")])])], sub=[mr("c"), mop("="), mr("1")], sup=[mr("K")], chr_val="\u2211"),
        ],
        "2.11",
        note="Hệ thống độ đo Precision, Recall từng lớp và Macro-F1 cân bằng trên K = 6 lớp khuyết tật.",
    )
    add_equation(
        doc,
        [
            mr("s"), mdelim([mr("i")]), mop(" = "),
            mfrac([mr("b"), mdelim([mr("i")]), mop(" - "), mr("a"), mdelim([mr("i")])], [mtext("max"), mdelim([mr("a"), mdelim([mr("i")]), mop(","), mr("b"), mdelim([mr("i")])])]),
            mop(" , "),
            mtext("DBI"), mop(" = "), mfrac([mr("1")], [mr("K")]),
            mnary([mtext("max"), msub([mtext("")], [mr("j"), mop("≠"), mr("i")]), mfrac([msub([mr("S")], [mr("i")]), mop(" + "), msub([mr("S")], [mr("j")])], [msub([mr("M")], [mr("i"), mop(","), mr("j")])])], sub=[mr("i"), mop("="), mr("1")], sup=[mr("K")], chr_val="\u2211"),
        ],
        "2.11a",
        note="Hệ số Silhouette s(i) và chỉ số Davies-Bouldin (DBI) đánh giá chất lượng tách cụm trong không gian đặc trưng.",
    )
    add_equation(
        doc,
        [
            msub([mr("p")], [mtext("McNemar")]), mop(" = "), mr("2"),
            mnary([mtext("C"), mdelim([mr("b"), mop(" + "), mr("c"), mop(";"), mr("k")], beg="(", end=")"), msup([mr("0.5")], [mr("b"), mop("+"), mr("c")])], sub=[mr("k"), mop("="), mr("0")], sup=[mtext("min"), mdelim([mr("b"), mop(","), mr("c")])], chr_val="\u2211"),
            mop(" , "),
            msub([mtext("CI")], [mtext("95%")]), mop(" = "), mdelim([msub([mr("Δ")], [mr("0.025")]), mop(","), msub([mr("Δ")], [mr("0.975")])], beg="[", end="]"),
        ],
        "2.11b",
        note="Kiểm định McNemar chính xác hai phía và khoảng tin cậy Bootstrap 95% (B = 2.000) cho độ lệch Delta Macro-F1.",
    )
    add_body_p(
        doc,
        "Để khẳng định chênh lệch hiệu năng giữa các cặp mô hình không phải do ngẫu nhiên và tránh lỗi giả lặp thống kê (pseudoreplication) khi gộp nhiều hạt giống, báo cáo thực hiện kiểm định phi tham số McNemar chính xác hai phía trên đúng N ảnh độc lập của từng tập kiểm thử dựa trên dự đoán tổng hợp xác suất trung bình 3 hạt giống (b: chỉ mô hình A đúng, c: chỉ mô hình B đúng), kèm tỷ lệ nhất quán k/3 hạt giống đạt p < 0.05. Song song đó, khoảng tin cậy 95% của độ lệch Delta Macro-F1 được ước lượng bằng Paired Image-Level Cluster Bootstrap (B = 2.000 lần lấy mẫu lại theo đúng chỉ số ảnh độc lập). Bản đồ giải thích Grad-CAM sử dụng trọng số gradient dòng chảy ngược tại tầng conv_head cuối cùng (retained gradient forward hook) để trực quan hóa vùng chú ý trên cả ảnh sạch và ảnh nhòe chuyển động:",
    )
    add_equation(
        doc,
        [
            msubsup([mr("α")], [mr("k")], [mr("c")]),
            mop(" = "),
            mfrac([mr("1")], [mr("Z")]),
            mnary([mnary([mfrac([mr("∂"), msup([mr("y")], [mr("c")])], [mr("∂"), msubsup([mr("A")], [mr("i"), mr("j")], [mr("k")])])], chr_val="\u2211")], chr_val="\u2211"),
            mop(" -> "),
            msubsup([mr("L")], [mtext("Grad-CAM")], [mr("c")]),
            mop(" = "),
            mtext("ReLU"),
            mdelim([mnary([msubsup([mr("α")], [mr("k")], [mr("c")]), msup([mr("A")], [mr("k")])], sub=[mr("k")], chr_val="\u2211")]),
        ],
        "2.12",
        note="Công thức tính bản đồ giải thích Grad-CAM tại lớp đặc trưng không gian cuối cùng của từng mô hình.",
    )
    add_equation(
        doc,
        [
            msub([mr("P")], [mtext("H")]), mdelim([mr("h")]),
            mop(" = "),
            mfrac([mr("1")], [mr("C")]),
            mnary([msubsup([mr("g")], [mr("c")], [mr("h")]), mdelim([mr("h")])], sub=[mr("c"), mop("="), mr("1")], sup=[mr("C")], chr_val="\u2211"),
            mop(" , "),
            msub([mr("P")], [mtext("W")]), mdelim([mr("w")]),
            mop(" = "),
            mfrac([mr("1")], [mr("C")]),
            mnary([msubsup([mr("g")], [mr("c")], [mr("w")]), mdelim([mr("w")])], sub=[mr("c"), mop("="), mr("1")], sup=[mr("C")], chr_val="\u2211"),
        ],
        "2.12b",
        note="Hồ sơ định hướng Coordinate Attention dọc theo trục dọc H và trục ngang W tại Stage 5.",
    )
