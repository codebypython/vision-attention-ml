"""Chapter 4: Conclusion, Limitations, Future Directions & IEEE References."""

from __future__ import annotations

from pathlib import Path

from docx import Document

from scripts.docx_theme import add_body_p, add_bullet_p, add_styled_table


def build_chapter4(doc: Document, main_stats: dict) -> None:
    """Build Chapter 4 (~4-5 pages) and IEEE References."""
    v2d = main_stats["ca_ms_mobilenetv2_v2"]
    r18 = main_stats["resnet18"]
    eb0 = main_stats["efficientnet_b0"]
    mvt = main_stats["mobilevit_s"]

    doc.add_heading("CHƯƠNG 4. KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN", level=1)

    doc.add_heading("4.1. Tổng kết Kết quả Đạt được", level=2)
    add_body_p(
        doc,
        "Đồ án đã hoàn thành toàn diện mục tiêu nghiên cứu đối chứng năm mô hình (MobileNetV2 Baseline làm gốc và bốn họ kiến trúc học sâu độc lập do 4 thành viên phụ trách) cho bài toán phân loại sáu lớp khuyết tật bề mặt thép cán nóng trên dây chuyền tốc độ cao, tuân thủ nghiêm ngặt Hợp đồng Công bằng (roi224-v1.0.0, fusion_3ch, 80 epoch từ đầu, 3 seeds 42, 123, 2026) trên nền tảng Kaggle/Colab Tesla T4:",
    )
    add_bullet_p(
        doc,
        "Mở rộng dữ liệu đa nguồn (NEU-DET + Severstal + X-SDD) lên 2.850 ROI gốc (475 ảnh/lớp) và 6.600 ảnh huấn luyện tăng cường BORDER_REFLECT_101, khóa cứng 11 tệp manifest bằng SHA256 (0 rò rỉ origin_id). Hợp nhất 3 kênh miền fusion_3ch giúp nâng rõ rệt hiệu năng ngoài miền và độ bền nhòe nặng.",
        bold_prefix="1. Đóng góp Dữ liệu và Tiền xử lý: ",
    )
    add_bullet_p(
        doc,
        f"ResNet-18 (Phan Thị Như Ngọc, 11.180M, 1.824G MACs) dẫn đầu tuyệt đối về độ bền nhòe chuyển động ({r18['blur_f1_mean']:.2f}% Blur F1) và tốc độ GPU trên Kaggle Tesla T4 (3.36 ms/ảnh). EfficientNet-B0 (Nguyễn Thanh Huyền, 4.015M, 0.414G MACs, 8.30 ms T4) dẫn đầu sát nút trên tập ngoài miền Enriched ({eb0['enriched_f1_mean']:.2f}%) nhưng sụp đổ về 0.00% ở lớp crazing khi gặp Blur 7px/11px. MobileViT-S (Lê Nguyễn Châu Anh, 4.929M, 1.420G MACs) đạt {mvt['neu_clean_f1_mean']:.2f}% trên tập sạch nhưng giảm xuống {mvt['enriched_f1_mean']:.2f}% trên Enriched và {mvt['blur_f1_mean']:.2f}% trên Blur khi huấn luyện từ đầu.",
        bold_prefix="2. Đối chứng Công bằng 4 Họ Kiến trúc: ",
    )
    add_bullet_p(
        doc,
        f"CA-MS-MobileNetV2 v2 V2-D (Nguyễn Trung Kiên, 3.125M deploy, 0.457G MACs, 10.04 ms Kaggle Tesla T4) đạt Pareto tối ưu cho triển khai biên: dẫn đầu Val Macro-F1 ({v2d['val_f1_mean']:.2f}%), Test_NEU_Clean ({v2d['neu_clean_f1_mean']:.2f}%, 2/3 seeds đạt 100.00%), Test_Glare ({v2d['glare_f1_mean']:.2f}%), chất lượng cụm NEU_Clean (Silhouette 0.8740, DBI 0.1964), đồng thời nâng Test_Blur lên {v2d['blur_f1_mean']:.2f}% (+7.84 điểm % so với v1).",
        bold_prefix="3. Đề xuất Kiến trúc CA-MS-MobileNetV2 v2 (V2-D): ",
    )

    contrib_rows = [
        ["Nguyễn Trung Kiên (23T_Nhat1)", "CA-MS-MobileNetV2 v2 (V2-D) + Chuỗi v1/Baseline", "Đề xuất BlurPool2d + RepMSDW + FastCA; đạt 99.91% NEU_Clean, 98.89% Glare, 69.85% Blur với 3.125M tham số (10.04 ms T4); xây dựng pipeline chống rò rỉ & benchmark 5 mô hình (15 checkpoint)."],
        ["Phan Thị Như Ngọc (23T_Nhat1)", "ResNet-18 (Classic Residual CNN)", "Huấn luyện 3 seeds độc lập; xác lập kỷ lục 75.14% Blur F1 & 3.36 ms Kaggle Tesla T4 nhờ Stem 7x7 và skip connection bảo toàn biên thô."],
        ["Nguyễn Thanh Huyền (23T_Nhat2)", "EfficientNet-B0 (Compound MBConv + SE)", "Huấn luyện 3 seeds độc lập; dẫn đầu sát nút ngoài miền Test_Enriched (89.93%) và phân tích rõ điểm gãy độ nhạy lớp crazing dưới Motion Blur."],
        ["Lê Nguyễn Châu Anh (23T_Nhat2)", "MobileViT-S (Hybrid CNN – Transformer)", "Huấn luyện 3 seeds độc lập; cung cấp bằng chứng thực nghiệm rõ ràng về hạn chế thiếu thiên kiến quy nạp của nhánh Transformer khi train từ đầu trên 6.600 ảnh."],
    ]
    add_styled_table(
        doc,
        "Tổng hợp đóng góp khoa học độc lập của 4 thành viên Nhóm 6",
        ["Thành viên", "Mô hình phụ trách", "Kết luận khoa học chính đóng góp vào đồ án"],
        contrib_rows,
        col_widths_cm=[3.8, 4.2, 8.0],
        font_size_pt=9.5,
    )

    doc.add_heading("4.2. Đánh giá Những Hạn chế Còn Tồn tại", level=2)
    project_root = Path(__file__).resolve().parents[2]
    v2_abl_exists = (project_root / "checkpoints/v2/ablation/outputs_ca_ms_v2/eval_summary.json").is_file()
    v2_abl_lim = (
        "Đã hoàn tất thí nghiệm cắt bỏ thành phần cho V2-D trên Kaggle T4 (wo_blurpool, wo_repms, wo_fastca); tuy nhiên quy mô đánh giá cắt bỏ vẫn thực hiện trên hạt giống chuẩn Seed 42."
        if v2_abl_exists
        else "Báo cáo hiện có bảng cắt bỏ thành phần cho thế hệ v1 và bảng sàng lọc V2-A..D, nhưng bộ cắt bỏ từng mô-đun cho V2-D (wo_blurpool, wo_repms, wo_fastca) hiện đang chờ chạy bổ sung trên Kaggle T4."
    )
    lim_rows = [
        ["Sụp đổ lớp crazing dưới Blur nặng", "Cả EfficientNet-B0 (0.00%), MobileViT-S và V2-D (10.64 +/- 10.45% trên tổng Test_Blur 7px+11px, trong đó Seed 123 sụp về 0.00%) đều suy giảm mạnh trên crazing khi vết nứt mảnh bị san phẳng bởi tích chập PSF dài."],
        ["Độ trễ batch=1 thực tế của V2-D trên GPU", "Dù gọn nhẹ nhất về tham số (3.125M deploy) và MACs (0.457G), độ trễ suy luận thực tế của V2-D trên Kaggle Tesla T4 (10.04 ms) vẫn chậm hơn ResNet-18 (3.36 ms) và EfficientNet-B0 (8.30 ms) do chi phí khởi tạo kernel của 10 khối FastCA + BlurPool2d."],
        ["Thiên lệch chọn mô hình & Cỡ mẫu ngoài miền", "Hạt giống Seed 42 của V2-D được tái sử dụng từ vòng sàng lọc 4 ứng viên V2-A..D (tiềm ẩn Winner's Curse), và tập chuyển miền Test_Enriched có quy mô còn khiêm tốn (N = 210 ảnh, 35 ảnh/lớp)."],
        ["Trạng thái Ablation thành phần V2", v2_abl_lim],
        ["Khác biệt phần cứng biên nhúng thực tế", "Độ trễ đã được đo chuẩn xác trên GPU Kaggle Tesla T4 và CPU, nhưng chưa triển khai lượng tử hóa INT8 trên TensorRT/Jetson Orin Nano."],
        ["Bài toán đơn nhãn vs đa nhãn", "Severstal có ảnh chứa nhiều khuyết tật cùng lúc; đồ án lọc ROI đơn nhãn để công bằng với NEU-DET và X-SDD, chưa mở rộng sang phát hiện đa nhãn (Multi-label / Object Detection)."],
    ]
    add_styled_table(
        doc,
        "Tổng kết các hạn chế kỹ thuật còn tồn tại của hệ thống",
        ["Hạn chế", "Phân tích nguyên nhân và phạm vi ảnh hưởng"],
        lim_rows,
        col_widths_cm=[4.8, 11.2],
        font_size_pt=10.0,
    )

    doc.add_heading("4.3. Hướng Phát triển Tiếp theo", level=2)
    add_bullet_p(
        doc,
        "Huấn luyện nhận thức suy giảm (Degradation-Aware Training) bằng cách đưa một tỷ lệ nhỏ nhiễu Motion Blur và Glare có kiểm soát vào tập train_aug để nâng độ nhạy lớp crazing từ ~10-20% lên >70% ở mức nhòe 11px mà không làm giảm độ chính xác tập sạch.",
        bold_prefix="1. Tăng cường Nhận thức Nhiễu Băng chuyền: ",
    )
    add_bullet_p(
        doc,
        "Chuyển đổi mô hình V2-D sau switch_to_deploy() sang định dạng ONNX và TensorRT FP16/INT8 để kiểm chứng tốc độ suy luận >150 FPS trên thiết bị biên công nghiệp Jetson Orin.",
        bold_prefix="2. Lượng tử hóa và Triển khai ONNX/TensorRT Biên: ",
    )
    add_bullet_p(
        doc,
        "Mở rộng nhánh tiền huấn luyện tự giám sát (Self-Supervised Pretraining như MAE/SimCLR trên ảnh thép không nhãn) cho MobileViT-S nhằm giải quyết điểm yếu thiếu thiên kiến quy nạp khi dữ liệu có nhãn cỡ vừa.",
        bold_prefix="3. Tiền huấn luyện Tự giám sát cho Nhánh Transformer: ",
    )

    # ------------------------------------------------------------------
    # TÀI LIỆU THAM KHẢO
    # ------------------------------------------------------------------
    doc.add_heading("TÀI LIỆU THAM KHẢO", level=1)
    refs = [
        "[1] K. He, X. Zhang, S. Ren, and J. Sun, 'Deep Residual Learning for Image Recognition,' Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition (CVPR), pp. 770-778, 2016.",
        "[2] M. Sandler, A. Howard, M. Zhu, A. Zhmoginov, and L.-C. Chen, 'MobileNetV2: Inverted Residuals and Linear Bottlenecks,' Proc. IEEE/CVF CVPR, pp. 4510-4520, 2018.",
        "[3] M. Tan and Q. V. Le, 'EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks,' Proc. Int. Conf. Machine Learning (ICML), pp. 6105-6114, 2019.",
        "[4] S. Mehta and M. Rastegari, 'MobileViT: Light-weight, General-purpose, and Mobile-friendly Vision Transformer,' Proc. Int. Conf. Learning Representations (ICLR), 2022.",
        "[5] Q. Hou, D. Zhou, and J. Feng, 'Coordinate Attention for Efficient Mobile Network Design,' Proc. IEEE/CVF CVPR, pp. 13713-13722, 2021.",
        "[6] X. Ding, X. Zhang, N. Ma, J. Han, G. Ding, and J. Sun, 'RepVGG: Making VGG-style ConvNets Great Again,' Proc. IEEE/CVF CVPR, pp. 13733-13742, 2021.",
        "[7] R. Zhang, 'Making Convolutional Networks Shift-Invariant Again,' Proc. Int. Conf. Machine Learning (ICML), pp. 7324-7334, 2019.",
        "[8] S. Woo, J. Park, J.-Y. Lee, and I. S. Kweon, 'CBAM: Convolutional Block Attention Module,' Proc. European Conf. Computer Vision (ECCV), pp. 3-19, 2018.",
        "[9] R. R. Selvaraju, M. Cogswell, A. Das, R. Vedantam, D. Parikh, and D. Batra, 'Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization,' Proc. IEEE ICCV, pp. 618-626, 2017.",
        "[10] K. Song and Y. Yan, 'A noise robust method based on completed local binary patterns for hot-rolled steel strip surface defects,' Applied Surface Science, vol. 285, pp. 858-864, 2013 (NEU-DET Dataset).",
        "[11] Severstal, 'Severstal: Steel Defect Detection Challenge,' Kaggle Competition Dataset, 2019.",
        "[12] X. Feng, X. Gao, and L. Luo, 'X-SDD: A New Benchmark for Hot Rolled Steel Strip Surface Defects Detection,' Symmetry, vol. 13, no. 4, p. 706, 2021.",
        "[13] J. Hu, L. Shen, and G. Sun, 'Squeeze-and-Excitation Networks,' Proc. IEEE/CVF CVPR, pp. 7132-7141, 2018.",
        "[14] I. Loshchilov and F. Hutter, 'Decoupled Weight Decay Regularization,' Proc. ICLR, 2019 (AdamW).",
        "[15] C. Szegedy, V. Vanhoucke, S. Ioffe, J. Shlens, and Z. Wojna, 'Rethinking the Inception Architecture for Computer Vision,' Proc. IEEE CVPR, pp. 2818-2826, 2016 (Label Smoothing).",
        "[16] C. Tomasi and R. Manduchi, 'Bilateral Filtering for Gray and Color Images,' Proc. IEEE ICCV, pp. 839-846, 1998.",
        "[17] S. M. Pizer et al., 'Adaptive Histogram Equalization and Its Variations,' Computer Vision, Graphics, and Image Processing, vol. 39, pp. 355-368, 1987 (CLAHE).",
        "[18] L. van der Maaten and G. Hinton, 'Visualizing Data using t-SNE,' Journal of Machine Learning Research, vol. 9, pp. 2579-2605, 2008.",
        "[19] P. J. Rousseeuw, 'Silhouettes: A graphical aid to the interpretation and validation of cluster analysis,' Journal of Computational and Applied Mathematics, vol. 20, pp. 53-65, 1987.",
        "[20] D. L. Davies and D. W. Bouldin, 'A Cluster Separation Measure,' IEEE Trans. Pattern Analysis and Machine Intelligence, vol. PAMI-1, no. 2, pp. 224-227, 1979.",
        "[21] Q. McNemar, 'Note on the sampling error of the difference between correlated proportions or percentages,' Psychometrika, vol. 12, pp. 153-157, 1947.",
        "[22] B. Efron and R. J. Tibshirani, An Introduction to the Bootstrap, Chapman & Hall/CRC, 1993.",
    ]
    for r in refs:
        add_body_p(doc, r, space_after=4.0)
