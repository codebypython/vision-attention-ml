"""Chapter 1: Introduction, Problem Motivation, Research Gaps, Fairness Contract & Scope."""

from __future__ import annotations

from docx import Document

from scripts.docx_theme import add_body_p, add_bullet_p, add_callout_box, add_styled_table


def build_chapter1(doc: Document, main_stats: dict) -> None:
    """Build Chapter 1 (~7-8 pages)."""
    doc.add_heading("CHƯƠNG 1. GIỚI THIỆU ĐỀ TÀI", level=1)

    doc.add_heading("1.1. Bối cảnh Công nghiệp và Lý do Chọn Đề tài", level=2)
    add_body_p(
        doc,
        "Trong ngành luyện kim và chế tạo cơ khí chính xác, thép tấm cán nóng là vật liệu nền tảng cho kết cấu hạ tầng, đóng tàu, công nghiệp ô tô và năng lượng. Trên dây chuyền cán nóng hiện đại, dải phôi thép di chuyển liên tục qua các giá cán tinh với vận tốc cao từ 10 đến 20 m/s dưới điều kiện nhiệt độ khắc nghiệt, hơi nước, bụi oxit sắt và nguồn chiếu sáng nhân tạo công suất lớn. Sự biến động cơ lý tính của phôi, độ mài mòn trục cán và dao động nhiệt độ dễ làm phát sinh sáu dạng khuyết tật bề mặt phổ biến: vết nứt rạn mạng nhện (crazing), tạp chất lẫn xỉ (inclusion), mảng bám bất thường (patches), bề mặt rỗ tổ ong (pitted_surface), vảy cán lăn ép (rolled-in_scale) và vết trầy xước định hướng (scratches).",
    )
    add_body_p(
        doc,
        "Phương pháp kiểm tra thủ công bằng mắt thường của công nhân QC không thể theo kịp tốc độ băng chuyền cao và nhanh chóng suy giảm độ nhạy khi quan sát liên tục các khuyết tật vi mô kích thước dưới milimet. Vì vậy, các hệ thống thị giác máy tính công nghiệp (Machine Vision QC) dựa trên mạng nơ-ron học sâu trở thành giải pháp tất yếu. Tuy nhiên, việc triển khai mô hình học sâu ngoài thực tế nhà máy đặt ra ba ràng buộc kỹ thuật đồng thời mà nhiều nghiên cứu học thuật thuần túy chưa giải quyết triệt để:",
    )
    add_bullet_p(
        doc,
        "Với tốc độ băng chuyền 10 – 20 m/s, mỗi khung hình ROI 224 x 224 pixel cần được phân loại trong vài mili-giây trên phần cứng công nghiệp hoặc GPU nhúng có bộ nhớ và ngân sách phép tính hạn chế (dưới 0.55 Giga MACs và dưới 4 triệu tham số cho nhánh siêu nhẹ).",
        bold_prefix="Áp lực thời gian thực và ngân sách biên: ",
    )
    add_bullet_p(
        doc,
        "Các lớp khuyết tật thép sở hữu hình thái cực kỳ bất đối xứng: crazing và pitted_surface gồm các hạt/vết nứt vi mô tần số không gian cao, trong khi scratches kéo dài mảnh theo một trục tọa độ (ngang hoặc dọc), còn patches lại chiếm diện tích mảng rộng tương phản thấp. Một bộ lọc tích chập đơn tỷ lệ cố định khó có thể trích xuất tối ưu đồng thời cả hai thái cực hình thái này.",
        bold_prefix="Độ lệch hình thái đa tỷ lệ và dị hướng: ",
    )
    add_bullet_p(
        doc,
        "Camera gắn trên dây chuyền rung lắc tạo ra nhòe chuyển động tuyến tính (Motion Blur), còn đèn chiếu góc nghiêng trên bề mặt kim loại bóng dầu gây lóa sáng phản quang (Specular Glare). Những mô hình chỉ tối ưu trên ảnh phòng thí nghiệm sạch thường suy sụp nghiêm trọng khi gặp hai dạng nhiễu này.",
        bold_prefix="Suy giảm chất lượng ảnh công nghiệp: ",
    )

    doc.add_heading("1.2. Phân tích Khoảng trống Nghiên cứu Hiện tại", level=2)
    add_body_p(
        doc,
        "Qua khảo sát các công trình công bố gần đây về phân loại khuyết tật bề mặt thép, Nhóm 6 xác định bốn khoảng trống phương pháp luận cần được giải quyết trực diện:",
    )
    add_bullet_p(
        doc,
        "Phần lớn bài báo chỉ huấn luyện và đánh giá trên 1.800 ảnh sạch của tập NEU-DET. Trên tập này, ngay cả kiến trúc chuẩn MobileNetV2 hay ResNet-18 cũng dễ dàng đạt 98.5% – 99.5% Macro-F1, tạo ra hiệu ứng bão hòa trần (ceiling effect) khiến người nghiên cứu không phân biệt được cải tiến kiến trúc nào thực sự mang lại giá trị tổng quát hóa.",
        bold_prefix="Bão hòa điểm số trên NEU-DET sạch: ",
    )
    add_bullet_p(
        doc,
        "Một số nghiên cứu tăng cường dữ liệu xoay/lật hoặc cắt lát trước khi chia tập train/val/test, khiến các phiên bản biến đổi của cùng một ảnh gốc lọt vào cả tập huấn luyện và tập kiểm thử (data leakage), thổi phồng độ chính xác một cách giả tạo.",
        bold_prefix="Rủi ro rò rỉ dữ liệu qua gốc ảnh: ",
    )
    add_bullet_p(
        doc,
        "Khi so sánh các họ kiến trúc khác nhau (như ResNet, EfficientNet, MobileViT, MobileNetV2), nhiều báo cáo chép lại số liệu từ các nguồn có kích thước ảnh, tiền xử lý, bộ tối ưu, số epoch, hoặc phần cứng đo độ trễ khác nhau, dẫn tới kết luận thiếu cơ sở khoa học.",
        bold_prefix="So sánh chéo thiếu hợp đồng công bằng: ",
    )
    add_bullet_p(
        doc,
        "Các mô hình thương mại thường chỉ công bố độ chính xác trên tập kiểm thử sạch mà bỏ qua kịch bản suy giảm lũy tiến (nhòe chuyển động 3 – 15 px, lóa sáng biên độ 0.20 – 0.50) và không có kiểm định thống kê hay bản đồ giải thích Grad-CAM để kỹ sư nhà máy tin cậy.",
        bold_prefix="Thiếu kiểm thử stress và khả năng giải thích (XAI): ",
    )

    doc.add_heading("1.3. Mục tiêu Nghiên cứu và Hợp đồng Công bằng 4 Thành viên", level=2)
    add_body_p(
        doc,
        "Để khắc phục triệt để bốn khoảng trống trên và đảm bảo mỗi thành viên trong nhóm làm chủ hoàn toàn một họ kiến trúc độc lập, Nhóm 6 thiết lập bốn mục tiêu nghiên cứu cụ thể và khóa cứng Hợp đồng Công bằng (Fairness Contract) cho toàn bộ đề tài (dùng chung gói dữ liệu roi224-v1.0.0 với 2.850 ROI gốc, chế độ fusion_3ch chuẩn hóa Z-score, huấn luyện từ đầu weights=None đủ 80 epoch, batch_size=32, AdamW lr=1e-3, wd=5e-4, 5-epoch warmup + Cosine Annealing, label_smoothing=0.05 và 3 hạt giống 42, 123, 2026 trên nền tảng Kaggle/Colab Tesla T4):",
    )
    add_body_p(
        doc,
        "Bốn mục tiêu khoa học trọng tâm của đồ án bao gồm: (1) Xây dựng pipeline làm giàu dữ liệu đa nguồn chống rò rỉ và biểu diễn 3 kênh miền; (2) Huấn luyện và đối chứng công bằng bốn kiến trúc nâng cấp đại diện bốn họ mô hình gồm CA-ResNet-18, MSF-EfficientNet-B0 V5, MobileViT-S V9 Clean và CA-MS-MobileNetV2 v2 (V2-D); (3) Thiết kế kiến trúc V2-D giải quyết điểm yếu nhòe chuyển động của mạng nhẹ thông qua Anti-Aliased BlurPool2d, RepMSDW tái tham số hóa cấu trúc và FastCA trong giới hạn <= 3.95M tham số và <= 0.55G MACs (kèm nghiên cứu cắt bỏ từng thành phần V2 trên Kaggle T4); và (4) Kiểm chứng toàn diện bằng suy giảm lũy tiến, không gian đặc trưng t-SNE/Silhouette/DBI, kiểm định thống kê McNemar/Cluster Bootstrap không giả lặp và Grad-CAM.",
    )

    rq_rows = [
        ["RQ1 (Dữ liệu & Miền)", "Làm giàu đa nguồn (NEU-DET + Severstal + X-SDD) và hợp nhất 3 kênh miền fusion_3ch cải thiện bao nhiêu độ tổng quát hóa ngoài miền và độ bền nhòe?", "Tăng mạnh Enriched F1 (> +50 điểm %) và nâng độ nhạy biên dưới Motion Blur nặng so với ảnh xám thuần túy."],
        ["RQ2 (Thiên kiến Quy nạp)", "Dưới cùng Hợp đồng Công bằng (huấn luyện từ đầu 80 epoch, 6.600 ảnh), bốn họ kiến trúc khác nhau thể hiện điểm mạnh/yếu ra sao trên ảnh sạch, ngoài miền và stress?", "ResNet-18 kháng nhòe tốt nhờ Stem 7x7; EfficientNet-B0 nhạy ngoài miền; MobileViT-S gặp bất lợi khi thiếu pretrain."],
        ["RQ3 (Kiến trúc V2-D)", "Kết hợp BlurPool2d, RepMSDW (5 nhánh -> 1 nhánh) và FastCA có khắc phục được điểm yếu nhòe chuyển động của CA-MS v1 trong ngân sách <= 3.95M / <= 0.55G?", "V2-D vượt CA-MS v1 rõ rệt trên Test_Blur mà vẫn giữ kích thước deploy nhẹ hơn EfficientNet-B0 và nhanh hơn v1."],
        ["RQ4 (Ý nghĩa & XAI)", "Sự khác biệt hiệu năng có ý nghĩa thống kê (p < 0.05) không và vùng chú ý Grad-CAM phản ánh đúng vị trí khuyết tật vật lý dưới nhiễu?", "Kiểm định McNemar/Bootstrap xác nhận khác biệt có ý nghĩa; Grad-CAM giữ được điểm bám chính xác trên Clean & Blur."],
    ]
    add_styled_table(
        doc,
        "Hệ thống Câu hỏi Nghiên cứu (RQ1–RQ4) và Giả thuyết Kiểm chứng",
        ["Câu hỏi", "Nội dung câu hỏi nghiên cứu", "Giả thuyết khoa học dự kiến"],
        rq_rows,
        col_widths_cm=[2.8, 6.8, 6.4],
        font_size_pt=9.5,
    )

    doc.add_heading("1.4. Đối tượng, Phạm vi và Phương pháp luận Nghiên cứu", level=2)
    scope_rows = [
        ["Đối tượng phân loại", "6 lớp khuyết tật thép cán nóng: crazing, inclusion, patches, pitted_surface, rolled-in_scale, scratches (ROI 224 x 224 px)."],
        ["Nguồn dữ liệu", "NEU-DET (1.800 ảnh), Severstal Steel (700 ROI đơn nhãn cho 4 lớp), X-SDD (350 ROI cho 2 lớp) -> 2.850 ROI gốc (475/lớp)."],
        ["Phân chia tập mẫu", "train_aug (6.600), val (342), test_neu_clean (360), test_enriched (210), test_blur (720: 7px+11px), test_glare (360)."],
        ["5 Mô hình đối chứng", "MobileNetV2 (Baseline gốc) + 4 kiến trúc nâng cấp chính thức: CA-ResNet-18 (Ngọc), MSF-EfficientNet-B0 V5 (Huyền), MobileViT-S V9 Clean (Châu Anh), CA-MS v2 V2-D (Kiên)."],
        ["Ablation nội bộ CA-MS", "CBAM-MobileNetV2 & CA-MS-MobileNetV2 v1 (chỉ dùng trong Mục 3.6 để kiểm chứng tiến hóa kiến trúc lên V2-D)."],
        ["Phương pháp kiểm chứng", "Đánh giá 3 seeds (Mean +/- Std, ddof=1), OvR ROC-AUC/PR-AP, McNemar exact test, Paired Bootstrap 95% CI (B=2000), t-SNE, Grad-CAM."],
    ]
    add_styled_table(
        doc,
        "Tóm tắt đối tượng, phạm vi dữ liệu và giao thức nghiên cứu của Nhóm 6",
        ["Hạng mục", "Quy cách khóa cứng trong đồ án"],
        scope_rows,
        col_widths_cm=[4.5, 11.5],
        font_size_pt=10.5,
    )

    add_body_p(
        doc,
        "Ở góc độ kinh tế – kỹ thuật nhà máy (Industrial Metrology Cost), sai số bỏ sót khuyết tật vi mô như crazing hay pitted_surface (False Negative) hoặc phân loại nhầm sang vết xước nhẹ khiến cuộn thép lỗi lọt qua khâu giao nhận, gây rủi ro nứt gãy kết cấu hoặc bị khách hàng trả lại toàn bộ lô hàng. Ngược lại, cảnh báo nhầm quá nhiều (False Positive) do lóa đèn hoặc hạt oxit vô hại làm tăng chi phí dừng dây chuyền kiểm tra lại. Do đó, bài toán phân loại 6 lớp được phát biểu chính thức là tìm ánh xạ tối ưu từ không gian ảnh hợp nhất 3 kênh miền X thuộc R^(3 x 224 x 224) sang phân phối xác suất 6 lớp khuyết tật, đồng thời thỏa mãn ràng buộc ngân sách tính toán biên (<= 3.95M tham số, <= 0.55G MACs cho nhánh siêu nhẹ) và độ ổn định dưới suy giảm băng chuyền.",
    )

    doc.add_heading("1.5. Ý nghĩa Khoa học, Thực tiễn và Bố cục Báo cáo", level=2)
    add_body_p(
        doc,
        f"Về mặt khoa học, báo cáo làm rõ bản chất đánh đổi Pareto giữa bốn kiến trúc nâng cấp khi huấn luyện từ đầu dưới cùng Hợp đồng Công bằng: CA-ResNet-18 ({main_stats['resnet18']['glare_f1_mean']:.2f}% Glare, 3.79 ms T4) đạt đỉnh lóa sáng và tốc độ GPU; MSF-EfficientNet-B0 V5 ({main_stats['efficientnet_b0']['blur_f1_mean']:.2f}% Blur, +9.40 pp so với B0 gốc) cải thiện mạnh độ bền nhòe với 0.444G MACs; MobileViT-S V9 Clean ({main_stats['mobilevit_s']['enriched_f1_mean']:.2f}% Enriched, +11.83 pp so với V1 gốc) dẫn đầu tổng quát hóa ngoài miền; trong khi CA-MS-MobileNetV2 v2 (V2-D, 3.125M deploy) nhẹ nhất về tham số và dẫn đầu đồng thời Clean ({main_stats['ca_ms_mobilenetv2_v2']['neu_clean_f1_mean']:.2f}%) lẫn Test_Blur ({main_stats['ca_ms_mobilenetv2_v2']['blur_f1_mean']:.2f}%, +7.84 pp so với v1).",
    )
    add_body_p(
        doc,
        "Về mặt thực tiễn, toàn bộ mã nguồn, bộ kiểm thử hợp đồng tự động (24/24 unit test), quy trình benchmark đồng nhất và cặp notebook chạy sẵn đầu ra đã được đóng gói hoàn chỉnh để dễ dàng tái lập hoặc triển khai demo trực tiếp trên GPU biên.",
    )
    add_body_p(
        doc,
        "Bố cục phần còn lại của báo cáo gồm 3 chương: Chương 2 trình bày cơ sở dữ liệu đa nguồn, tiền xử lý 3 kênh miền, thiết kế toán học và cấu trúc chi tiết của cả 4 họ kiến trúc cùng giao thức tối ưu hóa; Chương 3 báo cáo toàn bộ kết quả thực nghiệm đối chứng công bằng 5 mô hình (15 checkpoint chính thức + 6 checkpoint ablation nội bộ nhánh CA-MS ở Mục 3.6), phân tích sâu từng mô hình theo cấu trúc đối xứng, kiểm định thống kê bắt cặp và giải thích XAI; Chương 4 tổng kết đóng góp, phân tích hạn chế và đề xuất hướng phát triển tiếp theo.",
    )
