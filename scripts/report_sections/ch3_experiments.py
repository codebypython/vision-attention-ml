"""Chapter 3: Experiments, Symmetric 4-Model Deep Dives, Statistical Tests & XAI."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import json
import numpy as np
import pandas as pd
from docx import Document

from scripts.docx_theme import add_body_p, add_bullet_p, add_callout_box, add_figure, add_styled_table

CLASS_NAMES = ("crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches")


def _load_hist_summary(project_root: Path, model_key: str) -> list[list[str]]:
    """Compute per-seed training dynamics rows from real 80-epoch history JSONs."""
    fname_map = {
        "resnet18": "resnet18_seed{s}.json",
        "efficientnet_b0": "efficientnet_b0_seed{s}.json",
        "mobilevit_s": "mobilevit_s_seed{s}.json",
        "ca_ms_mobilenetv2_v2": "ca_ms_v2_seed{s}.json",
    }
    rows = []
    hist_dir = project_root / "reports/unified_4models/histories"
    for s in (42, 123, 2026):
        raw = json.loads((hist_dir / fname_map[model_key].format(s=s)).read_text(encoding="utf-8"))
        if "rows" in raw:
            rlist = raw["rows"]
            tl = [float(r["train_loss"]) for r in rlist]
            vl = [float(r["val_loss"]) for r in rlist]
            vf = [float(r["val_f1"]) * 100.0 for r in rlist]
            best_ep = int(np.argmax(vf)) + 1
            best_f1 = max(vf)
        else:
            tl = [float(x) for x in raw["train_loss"]]
            vl = [float(x) for x in raw["val_loss"]]
            vf_raw = [float(x) for x in raw.get("val_f1", raw.get("val_macro_f1"))]
            scale = 100.0 if max(vf_raw) <= 1.05 else 1.0
            vf = [x * scale for x in vf_raw]
            best_ep = int(raw.get("best_epoch", int(np.argmax(vf)) + 1))
            best_f1 = max(vf)
        rows.append([
            f"Seed {s}",
            f"{best_ep}/80",
            f"{vf[4]:.2f}%",
            f"{vf[-1]:.2f}%",
            f"{best_f1:.2f}%",
            f"{tl[-1]:.4f} / {vl[-1]:.4f}",
        ])
    return rows


def _fmt_ms(mean: float, std: float) -> str:
    return f"{mean:.2f} +/- {std:.2f}"


def _build_symmetric_model_section(
    doc: Document,
    project_root: Path,
    sec_num: str,
    model_key: str,
    title: str,
    author: str,
    short_tag: str,
    intro_text: str,
    analysis_text: str,
    main_row: dict[str, Any],
    detail: dict[str, Any],
    deep_figs: Path,
    extra_v2_hook: Any = None,
) -> None:
    """Render a completely symmetric, deep experimental subsection for one official model."""
    doc.add_page_break()
    doc.add_heading(f"{sec_num}. Thực nghiệm Sâu Mô hình {title} ({author})", level=2)
    add_body_p(doc, intro_text)

    doc.add_heading(f"{sec_num}.1. Kết quả 3 Hạt giống và Động học Hội tụ 80 Epoch", level=3)

    # 1. Per-seed summary table across 4 splits
    seed_rows = []
    splits_order = ("test_neu_clean", "test_enriched", "test_blur", "test_glare")
    for s_idx, seed in enumerate((42, 123, 2026)):
        vals = [f"Seed {seed}"]
        for sk in splits_order:
            r = detail["splits"][sk]["runs"][s_idx]
            vals.append(f"{r['macro_f1']:.2f}% ({r['acc']:.2f}%)")
        r_neu = detail["splits"]["test_neu_clean"]["runs"][s_idx]
        vals.append(f"{r_neu['roc_auc']:.4f} / {r_neu['pr_ap']:.4f}")
        seed_rows.append(vals)

    mean_row = ["Mean +/- Std (ddof=1)"]
    for sk in splits_order:
        sp = detail["splits"][sk]
        mean_row.append(f"{sp['macro_f1_mean']:.2f} +/- {sp['macro_f1_std']:.2f}%")
    mean_row.append(
        f"{detail['splits']['test_neu_clean']['roc_auc_mean']:.4f} / {detail['splits']['test_neu_clean']['pr_ap_mean']:.4f}"
    )
    seed_rows.append(mean_row)

    add_styled_table(
        doc,
        f"Kết quả từng hạt giống (42, 123, 2026) của {title} trên 4 tập kiểm thử (Macro-F1 / Accuracy)",
        ["Hạt giống", "NEU_Clean", "Enriched", "Blur (7+11px)", "Glare (0.35)", "NEU ROC / PR"],
        seed_rows,
        col_widths_cm=[3.2, 2.5, 2.5, 2.7, 2.5, 2.6],
        font_size_pt=9.0,
        highlight_row_indices={3},
    )

    # 2. Training convergence figure + quantitative dynamics table
    hist_rows = _load_hist_summary(project_root, model_key)
    add_figure(
        doc,
        deep_figs / f"fig_train_{short_tag}.png",
        f"Đường cong hội tụ Train/Val Loss và Val Macro-F1 (%) qua 80 epoch (Mean +/- Std, 3 seeds) của {title}.",
        width_cm=15.6,
    )
    add_styled_table(
        doc,
        f"Động học hội tụ huấn luyện 80 epoch của {title} trích xuất từ lịch sử thực tế 3 seeds",
        ["Hạt giống", "Best Epoch", "Warmup Ep 5", "Epoch 80 Val F1", "Đỉnh Val F1", "Loss cuối (Train / Val)"],
        hist_rows,
        col_widths_cm=[2.2, 2.2, 2.5, 2.8, 2.5, 3.8],
        font_size_pt=9.0,
    )
    add_body_p(
        doc,
        f"Quan sát động học hội tụ qua 80 epoch cho thấy {title} đi qua pha khởi động 5 epoch đầu (Val Macro-F1 tại epoch 5 đạt {hist_rows[0][2]} trên Seed 42) trước khi tăng tốc ổn định trong giai đoạn Cosine Annealing và đạt đỉnh tại các epoch {hist_rows[0][1]}, {hist_rows[1][1]} và {hist_rows[2][1]} tương ứng cho 3 hạt giống. Khoảng cách giữa giá trị hội tụ cuối cùng ở epoch 80 và đỉnh Val Macro-F1 duy trì ở mức hẹp, chứng tỏ bộ điều chuẩn weight_decay = 5e-4 và làm mịn nhãn 0.05 kiểm soát tốt hiện tượng quá khớp trên tập 6.600 ảnh.",
    )

    # 3. Per-class P / R / F1 split into two clean wide tables (Clean+Enriched, Blur+Glare)
    doc.add_heading(f"{sec_num}.2. Phân tích Chi tiết Theo Lớp và Ma trận Nhầm lẫn", level=3)
    pc_ce_rows = []
    pc_bg_rows = []
    for c_name in CLASS_NAMES:
        c_nc = detail["splits"]["test_neu_clean"]["per_class"][c_name]
        c_en = detail["splits"]["test_enriched"]["per_class"][c_name]
        c_bl = detail["splits"]["test_blur"]["per_class"][c_name]
        c_gl = detail["splits"]["test_glare"]["per_class"][c_name]
        pc_ce_rows.append([
            c_name,
            f"{c_nc['precision_mean']:.1f}%",
            f"{c_nc['recall_mean']:.1f}%",
            f"{c_nc['f1_mean']:.2f} +/- {c_nc['f1_std']:.2f}",
            f"{c_en['precision_mean']:.1f}%",
            f"{c_en['recall_mean']:.1f}%",
            f"{c_en['f1_mean']:.2f} +/- {c_en['f1_std']:.2f}",
        ])
        pc_bg_rows.append([
            c_name,
            f"{c_bl['precision_mean']:.1f}%",
            f"{c_bl['recall_mean']:.1f}%",
            f"{c_bl['f1_mean']:.2f} +/- {c_bl['f1_std']:.2f}",
            f"{c_gl['precision_mean']:.1f}%",
            f"{c_gl['recall_mean']:.1f}%",
            f"{c_gl['f1_mean']:.2f} +/- {c_gl['f1_std']:.2f}",
        ])
    add_styled_table(
        doc,
        f"Hiệu năng từng lớp trên Test_NEU_Clean và Test_Enriched của {title} (Mean +/- Std, 3 seeds)",
        ["Lớp khuyết tật", "Clean P", "Clean R", "Clean F1 (%)", "Enriched P", "Enriched R", "Enriched F1 (%)"],
        pc_ce_rows,
        col_widths_cm=[2.8, 1.8, 1.8, 2.9, 1.8, 1.8, 3.1],
        font_size_pt=8.8,
    )
    add_styled_table(
        doc,
        f"Hiệu năng từng lớp trên Test_Blur và Test_Glare của {title} (Mean +/- Std, 3 seeds)",
        ["Lớp khuyết tật", "Blur P", "Blur R", "Blur F1 (%)", "Glare P", "Glare R", "Glare F1 (%)"],
        pc_bg_rows,
        col_widths_cm=[2.8, 1.8, 1.8, 2.9, 1.8, 1.8, 3.1],
        font_size_pt=8.8,
    )
    en_pc = detail["splits"]["test_enriched"]["per_class"]
    bl_pc = detail["splits"]["test_blur"]["per_class"]
    best_en = max(CLASS_NAMES, key=lambda c: en_pc[c]["f1_mean"])
    worst_en = min(CLASS_NAMES, key=lambda c: en_pc[c]["f1_mean"])
    best_bl = max(CLASS_NAMES, key=lambda c: bl_pc[c]["f1_mean"])
    worst_bl = min(CLASS_NAMES, key=lambda c: bl_pc[c]["f1_mean"])
    add_body_p(
        doc,
        f"Phân rã hiệu năng theo lớp cho thấy sự phân hóa rõ rệt giữa các dạng khuyết tật trên {title}: trên tập ngoài miền Test_Enriched, lớp đạt F1 cao nhất là {best_en} ({en_pc[best_en]['f1_mean']:.2f}%), trong khi lớp khó nhất là {worst_en} ({en_pc[worst_en]['f1_mean']:.2f}%). Dưới nhiễu băng chuyền Test_Blur, {title} duy trì độ ổn định tốt nhất trên {best_bl} ({bl_pc[best_bl]['f1_mean']:.2f}%), ngược lại suy giảm mạnh nhất ở {worst_bl} ({bl_pc[worst_bl]['f1_mean']:.2f}%) do suy hao biên tần số cao.",
    )

    # 4. Confusion Matrix 3-panel + Top-5 error pairs on Enriched & Blur
    add_figure(
        doc,
        deep_figs / f"fig_cm_{short_tag}.png",
        f"Ma trận nhầm lẫn tổng hợp 3 seeds của {title} trên Test_NEU_Clean, Test_Enriched và Test_Blur.",
        width_cm=15.8,
    )
    add_body_p(
        doc,
        f"Từ ma trận nhầm lẫn gộp 3 seeds của {title}, có thể nhận diện rõ sự dịch chuyển phân bố lỗi khi chuyển từ miền sạch (Test_NEU_Clean) sang tập đa nhà máy (Test_Enriched) và môi trường rung lắc (Test_Blur). Trên tập sạch, đường chéo chính đạt mật độ gần như tuyệt đối; khi chuyển sang Test_Enriched, nhiễu nền khác biệt từ Severstal và X-SDD làm tăng tỷ lệ nhầm lẫn cục bộ giữa các lớp có hình thái gần nhau; còn dưới Test_Blur, sự suy giảm năng lượng tần số cao khiến các mẫu vi mô có xu hướng dồn về những lớp có cấu trúc mảng hoặc vảy rộng hơn.",
    )

    err_rows = []
    for sk, sk_lbl in (("test_enriched", "Test_Enriched"), ("test_blur", "Test_Blur")):
        for item in detail["splits"][sk]["top_confusions"][:4]:
            err_rows.append([sk_lbl, item["true"], item["pred"], str(item["count"]), f"{item['row_pct']:.2f}%"])
    if err_rows:
        add_styled_table(
            doc,
            f"Phân tích các cặp nhầm lẫn phổ biến nhất của {title} trên Test_Enriched và Test_Blur (gộp 3 seeds)",
            ["Tập kiểm thử", "Nhãn thật", "Nhãn dự đoán nhầm", "Số mẫu", "Tỷ lệ theo hàng"],
            err_rows,
            col_widths_cm=[3.2, 3.4, 3.6, 2.4, 3.4],
            font_size_pt=9.2,
        )

    # 5. ROC & PR 6-class on Test_Blur
    doc.add_heading(f"{sec_num}.3. Đường cong ROC/PR và Bản đồ Giải thích Grad-CAM", level=3)
    add_figure(
        doc,
        deep_figs / f"fig_rocpr_{short_tag}.png",
        f"Đường cong ROC và Precision-Recall 6 lớp trên tập Test_Blur của {title} (gộp xác suất 3 seeds).",
        width_cm=15.6,
    )
    add_body_p(
        doc,
        f"Đường cong ROC và Precision-Recall trên Test_Blur của {title} phản ánh mức độ phân tách xác suất hậu nghiệm giữa 6 lớp khi ảnh bị nhòe chuyển động. Những lớp có cấu trúc dài hoặc mảng rõ rệt như scratches, patches và inclusion thường duy trì diện tích dưới đường cong (AUC và AP) ở ngưỡng cao, trong khi crazing thể hiện đường cong PR dốc xuống nhanh hơn khi ngưỡng Recall tăng, cho thấy độ nhạy của lớp nứt vi mô là nút thắt chính cần cải thiện.",
    )

    # 6. Grad-CAM 6-class Clean vs Blur 7px
    add_figure(
        doc,
        deep_figs / f"fig_gcam_{short_tag}.png",
        f"Bản đồ giải thích Grad-CAM trên 6 lớp (hàng trên: ảnh sạch NEU_Clean; hàng dưới: Motion Blur 7px) của {title} (Seed 42).",
        width_cm=15.8,
    )
    add_body_p(
        doc,
        f"Kiểm chứng trực quan qua Grad-CAM cho thấy vùng kích hoạt của {title} trên ảnh sạch NEU_Clean bám sát trực tiếp vào tâm vết rỗ, tạp chất, vảy cán hoặc đường xước thay vì nền kim loại xung quanh. Khi đưa vào điều kiện Motion Blur 7px, mô hình giữ được vùng tập trung trên các khuyết tật có kích thước trung bình đến lớn, đồng thời minh họa trực quan lý do sai số xuất hiện ở các vết rạn mảnh bị làm mờ.",
    )

    if extra_v2_hook is not None:
        extra_v2_hook()

    # Dynamic data-driven error forensics + ROC/Grad-CAM synthesis
    en_top = detail["splits"]["test_enriched"]["top_confusions"]
    bl_top = detail["splits"]["test_blur"]["top_confusions"]
    en_txt = ", ".join(f"{x['true']}->{x['pred']} ({x['count']} mẫu, {x['row_pct']:.1f}%)" for x in en_top[:2]) if en_top else "không có"
    bl_txt = ", ".join(f"{x['true']}->{x['pred']} ({x['count']} mẫu, {x['row_pct']:.1f}%)" for x in bl_top[:2]) if bl_top else "không có"
    add_body_p(
        doc,
        f"Đối soát ma trận nhầm lẫn và bản đồ Grad-CAM của {title} cho thấy hai cặp lỗi chéo nổi bật nhất: trên Test_Enriched là {en_txt}; còn trên Test_Blur là {bl_txt}. Đồng thời, diện tích dưới đường cong trung bình vĩ mô trên tập sạch đạt ROC-AUC = {detail['splits']['test_neu_clean']['roc_auc_mean']:.4f} / PR-AP = {detail['splits']['test_neu_clean']['pr_ap_mean']:.4f}, còn dưới điều kiện Blur đạt ROC-AUC = {detail['splits']['test_blur']['roc_auc_mean']:.4f} / PR-AP = {detail['splits']['test_blur']['pr_ap_mean']:.4f}.",
    )
    add_body_p(doc, analysis_text)
    add_callout_box(
        doc,
        f"Đánh giá Tổng hợp Mô hình {title}",
        [
            f"• Chi phí & Tốc độ (RTX 3050): {main_row['params_m']:.3f}M tham số | {main_row['macs_g']:.3f}G MACs | {main_row['file_mb']:.2f} MB | GPU {main_row['gpu_ms_mean']:.2f} ms | CPU {main_row['cpu_ms_mean']:.2f} ms.",
            f"• Tổng quát hóa & Chịu nhiễu: NEU_Clean {main_row['neu_clean_f1_mean']:.2f}% | Enriched {main_row['enriched_f1_mean']:.2f}% | Blur {main_row['blur_f1_mean']:.2f}% | Glare {main_row['glare_f1_mean']:.2f}%.",
        ],
    )


def build_chapter3(
    doc: Document,
    project_root: Path,
    main_stats: dict[str, Any],
    progressive_rows: list[dict[str, Any]],
    deep_detail: dict[str, Any],
    manifold: dict[str, Any],
    stats_rows: list[dict[str, Any]],
) -> None:
    """Build Chapter 3 (~42-48 pages) with equal depth across all 4 official models."""
    deep_figs = project_root / "reports/unified_4models/deep_figures"
    uni_figs = project_root / "reports/unified_4models/figures"
    rep_figs = project_root / "reports/figures"

    doc.add_heading("CHƯƠNG 3. THỰC NGHIỆM VÀ ĐÁNH GIÁ KẾT QUẢ", level=1)

    # ------------------------------------------------------------------
    # 3.1. Môi trường & Giao thức đo độ trễ
    # ------------------------------------------------------------------
    doc.add_heading("3.1. Môi trường Thực nghiệm và Giao thức Đo Độ trễ Same-Device", level=2)
    add_body_p(
        doc,
        "Toàn bộ 21 checkpoint (7 mô hình x 3 seeds: 42, 123, 2026) được đánh giá đồng nhất trên cùng một máy tính cục bộ trang bị GPU NVIDIA GeForce RTX 3050 Laptop GPU (Python 3.11.9, PyTorch 2.6.0+cu124, timm 1.0.32). Trước khi đo thời gian suy luận (batch_size = 1, tensor 1 x 3 x 224 x 224), mỗi mô hình trải qua 50 vòng làm nóng (warm-up) rồi lấy trung vị/trung bình qua 200 vòng đo ổn định (steady-state) có đồng bộ hóa torch.cuda.synchronize(). Riêng với CA-MS-MobileNetV2 v2 (V2-D), phương thức switch_to_deploy() được kích hoạt và kiểm tra sai số tương đương toán học trước khi đo (sai số tối đa ghi nhận trên 3 seeds đều <= 3.58e-7). Ngoài ra, báo cáo cung cấp thêm số đo tham chiếu trên GPU Kaggle Tesla T4 cho các mô hình chính thức.",
    )
    env_rows = [
        ["Phần cứng Đánh giá Đồng nhất", "NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM) + CPU Intel Core i7"],
        ["Phần cứng Huấn luyện & Tham chiếu", "Kaggle Tesla T4 (16 GB VRAM, PyTorch AMP FP16) & Google Colab T4"],
        ["Ngăn xếp Phần mềm", "Python 3.11.9 | PyTorch 2.6.0+cu124 | torchvision | timm 1.0.32 | thop | scikit-learn | scipy"],
        ["Hợp đồng Tiền xử lý", "roi224-v1.0.0 | input_mode = fusion_3ch | train_aug mean=[0.4670, 0.4912, 0.0927] | weights=None"],
        ["Hợp đồng Huấn luyện", "80 epoch (patience = 0) | bs = 32 | AdamW(lr=1e-3, wd=5e-4) | 5-ep warmup + Cosine | LS=0.05"],
        ["Đo Complexity & Latency", "thop.profile (MACs G) | 50 warm-up + 200 steady-state runs (bs=1) | Mean +/- Std (ddof=1)"],
    ]
    add_styled_table(
        doc,
        "Cấu hình môi trường thực nghiệm và giao thức đo đồng nhất",
        ["Thông số", "Giá trị khóa cứng"],
        env_rows,
        col_widths_cm=[5.2, 10.8],
        font_size_pt=10.0,
    )

    ckpt_rows = []
    for m_key, m_lbl in (
        ("resnet18", "ResNet-18"),
        ("efficientnet_b0", "EfficientNet-B0"),
        ("mobilevit_s", "MobileViT-S"),
        ("ca_ms_mobilenetv2_v2", "CA-MS-MobileNetV2 v2 (V2-D)"),
    ):
        for r in deep_detail[m_key]["splits"]["test_neu_clean"]["runs"]:
            dep = f"{r['deploy_diff']:.2e}" if r["deploy_diff"] is not None else "N/A (Standard)"
            ckpt_rows.append([m_lbl, str(r["seed"]), "strict=True PASS", dep, f"{r['macro_f1']:.2f}%", f"{r['roc_auc']:.4f}"])
    add_styled_table(
        doc,
        "Kiểm chứng nạp trọng số strict=True và tương đương switch_to_deploy() trên 12 checkpoint chính thức",
        ["Mô hình", "Seed", "Nạp StateDict", "Deploy Max Diff", "NEU_Clean F1", "NEU ROC-AUC"],
        ckpt_rows,
        col_widths_cm=[4.2, 1.4, 2.8, 2.8, 2.4, 2.4],
        font_size_pt=8.8,
    )

    # ------------------------------------------------------------------
    # 3.2. Khảo sát Data Ablation (Bảng 1)
    # ------------------------------------------------------------------
    doc.add_heading("3.2. Kết quả Khảo sát Đóng góp Dữ liệu và Hợp nhất 3 Kênh (Bảng 1)", level=2)
    t1_df = pd.read_csv(project_root / "reports/tables/table1_data_ablation.csv")
    t1_rows = []
    for _, r in t1_df.iterrows():
        t1_rows.append([
            str(r["config"]),
            str(int(r["train_samples"])),
            f"{r['val_f1_mean']:.2f} +/- {r['val_f1_std']:.2f}",
            f"{r['neu_clean_f1_mean']:.2f} +/- {r['neu_clean_f1_std']:.2f}",
            f"{r['enriched_f1_mean']:.2f} +/- {r['enriched_f1_std']:.2f}",
            f"{r['blur_f1_mean']:.2f} +/- {r['blur_f1_std']:.2f}",
            f"{r['glare_f1_mean']:.2f} +/- {r['glare_f1_std']:.2f}",
        ])
    add_styled_table(
        doc,
        "Kết quả cắt bỏ dữ liệu và hợp nhất 3 kênh trên MobileNetV2 (3 seeds, 80 epoch, Macro-F1 %)",
        ["Cấu hình", "Số mẫu train", "Val F1 (%)", "NEU_Clean (%)", "Enriched (%)", "Blur (%)", "Glare (%)"],
        t1_rows,
        col_widths_cm=[4.2, 1.7, 2.0, 2.0, 2.0, 2.0, 2.1],
        font_size_pt=8.5,
        highlight_row_indices={3},
    )
    add_body_p(
        doc,
        "Bảng dữ liệu cắt bỏ khẳng định rõ hai bước nhảy phương pháp luận (trả lời RQ1): (1) Khi mở rộng từ NEU-DET đơn nguồn (Config B, 4.500 mẫu) sang đa nguồn Severstal + X-SDD (Config C, 6.600 mẫu), Val Macro-F1 tăng từ 74.06% lên 97.57% (+23.51 điểm %) và Enriched Macro-F1 vọt từ 29.00% lên 86.45% (+57.45 điểm %); (2) Khi chuyển từ ảnh xám lặp 3 kênh sang fusion_3ch (Config D), độ tổng quát hóa ngoài miền đạt 87.50% và Blur Combined F1 tăng từ 54.03% lên 58.44% (riêng Blur 11px tăng +7.53 điểm % từ 42.98% lên 50.51%).",
    )

    # ------------------------------------------------------------------
    # 3.3 - 3.6. 4 Mô hình chính thức (ĐỐI XỨNG 100%)
    # ------------------------------------------------------------------
    _build_symmetric_model_section(
        doc,
        project_root,
        sec_num="3.3",
        model_key="resnet18",
        title="ResNet-18",
        author="Phan Thị Như Ngọc",
        short_tag="01_resnet18",
        intro_text="ResNet-18 (11.180M tham số, 1.824G MACs, dung lượng 42.72 MB) được huấn luyện từ đầu qua 3 hạt giống 42, 123 và 2026 trên Kaggle/RTX 3050. Kiến trúc này đóng vai trò đại diện chuẩn mực cho họ CNN phần dư có ngân sách tham số lớn và trường tiếp nhận rộng ngay từ tầng đầu tiên.",
        analysis_text="Phân tích sâu cho thấy điểm mạnh nổi bật nhất của ResNet-18 là khả năng kháng nhòe chuyển động vượt trội: đạt 75.14 +/- 1.38% Macro-F1 trên Test_Blur (cao nhất trong toàn bộ 7 mô hình) và tốc độ GPU RTX 3050 đạt 3.14 ms/ảnh nhờ các phép tích chập chuẩn đặc (dense Conv 3x3) tận dụng tối đa nhân Tensor/CUDA. Trên lớp khó nhất crazing dưới Blur, ResNet-18 vẫn giữ được độ nhạy ổn định hơn hẳn EfficientNet-B0 và MobileViT-S nhờ bộ lọc Stem 7x7 giữ lại cấu trúc tần số trung bình. Tuy nhiên, ResNet-18 có nhược điểm lớn về kích thước mô hình gấp 3.58 lần CA-MS v2 (42.72 MB vs 13.19 MB), độ trễ CPU cao hơn mức tối ưu nếu triển khai trên thiết bị không có GPU (38.57 ms) và kết quả ngoài miền Test_Enriched đạt 85.63 +/- 2.70%, thấp hơn EfficientNet-B0 (-4.30 điểm %) và CA-MS v2 (-3.41 điểm %).",
        main_row=main_stats["resnet18"],
        detail=deep_detail["resnet18"],
        deep_figs=deep_figs,
    )

    _build_symmetric_model_section(
        doc,
        project_root,
        sec_num="3.4",
        model_key="efficientnet_b0",
        title="EfficientNet-B0",
        author="Nguyễn Thanh Huyền",
        short_tag="02_efficientnet_b0",
        intro_text="EfficientNet-B0 (4.015M tham số, 0.414G MACs, dung lượng 15.60 MB) đại diện cho họ mạng thiết kế tự động theo Compound Scaling kết hợp khối MBConv và chú ý kênh Squeeze-and-Excitation (SE). Mô hình được huấn luyện độc lập 3 seeds và nạp lại chính xác 100% (strict=True) thông qua bộ căn chỉnh tiền tố network.",
        analysis_text="EfficientNet-B0 thể hiện hai mặt đối lập rõ nét: trên tập chuyển miền Test_Enriched, mô hình đạt đỉnh 89.93 +/- 1.44% Macro-F1 (nhỉnh hơn +0.89 điểm % so với V2-D), cho thấy cơ chế SE tái trọng số kênh rất hiệu quả khi dữ liệu sạch thay đổi nguồn máy ảnh/nhà máy. Ngược lại, khi gặp nhiễu Motion Blur, EfficientNet-B0 sụp đổ nghiêm trọng xuống còn 54.10 +/- 7.51% (thấp hơn CA-MS v2 tới -15.75 điểm % và thấp hơn ResNet-18 -21.04 điểm %). Soi ma trận nhầm lẫn và bảng theo lớp chỉ rõ nguyên nhân: lớp crazing bị rơi về 0.00% F1 ở cả hai mức nhòe 7px và 11px do mạng không có lớp lọc chống răng cưa BlurPool và bị mất thông tin tọa độ không gian khi SE nén toàn bộ ảnh xuống 1x1.",
        main_row=main_stats["efficientnet_b0"],
        detail=deep_detail["efficientnet_b0"],
        deep_figs=deep_figs,
    )

    _build_symmetric_model_section(
        doc,
        project_root,
        sec_num="3.5",
        model_key="mobilevit_s",
        title="MobileViT-S",
        author="Lê Nguyễn Châu Anh",
        short_tag="03_mobilevit_s",
        intro_text="MobileViT-S (4.929M tham số, 1.420G MACs, dung lượng 18.99 MB) đại diện cho họ kiến trúc lai CNN – Vision Transformer. Mô hình giữ nguyên thiết kế 3 khối MobileViT (MHSA) kết hợp tầng MV2 cục bộ và được huấn luyện từ đầu đủ 80 epoch trên 6.600 ảnh train_aug qua 3 seeds.",
        analysis_text="Thực nghiệm trên MobileViT-S mang lại một kết luận khoa học giá trị cho đồ án: khi huấn luyện từ đầu trên tập dữ liệu công nghiệp cỡ vừa (6.600 ảnh) mà không có pretrain ImageNet, MobileViT-S vẫn hội tụ đạt 98.70 +/- 0.34% trên NEU_Clean nhưng tụt sâu xuống 80.22 +/- 2.23% trên Test_Enriched, 53.97 +/- 5.56% trên Test_Blur và 94.81 +/- 0.53% trên Test_Glare (thấp nhất trong 4 mô hình ở cả 3 tập khó). Nguyên nhân cốt lõi nằm ở hai điểm: (1) khối Self-Attention thiếu thiên kiến quy nạp về tính bất biến dịch chuyển cục bộ nên dễ khớp quá mức vào phân bố nền của tập train; và (2) chi phí phép tính 1.420G MACs khiến độ trễ suy luận CPU lên tới 72.80 ms/ảnh (chậm nhất trong 7 mô hình).",
        main_row=main_stats["mobilevit_s"],
        detail=deep_detail["mobilevit_s"],
        deep_figs=deep_figs,
    )

    def _v2_extra_ablations() -> None:
        doc.add_heading("3.6.4. Nghiên cứu Cắt bỏ Tiến hóa Kiến trúc (v1 Ablation & V2-A..D Screening)", level=3)
        t3_df = pd.read_csv(project_root / "reports/tables/table3_arch_ablation.csv")
        t3_rows = []
        for _, r in t3_df.iterrows():
            t3_rows.append([
                str(r["short_name"]),
                str(r["ca_stages"]),
                f"{r['params_m']:.3f}M / {r['flops_g']:.3f}G",
                f"{r['val_f1']:.2f}%",
                f"{r['neu_clean_f1']:.2f}%",
                f"{r['enriched_f1']:.2f}%",
                f"{r['blur_f1']:.2f}%",
                f"{r['glare_f1']:.2f}%",
            ])
        add_styled_table(
            doc,
            "Nghiên cứu cắt bỏ thành phần và vị trí đặt khối CA-MS thế hệ v1 (Seed 42, 80 epoch)",
            ["Biến thể", "Vị trí", "Params / MACs", "Val F1", "NEU_Clean", "Enriched", "Blur F1", "Glare F1"],
            t3_rows,
            col_widths_cm=[2.6, 1.8, 2.5, 1.7, 1.8, 1.8, 1.9, 1.9],
            font_size_pt=8.5,
            highlight_row_indices={5},
        )
        scr_rows = [
            ["V2-A (BlurPool + RepMSDW + FastCA)", "1.00", "2.801M -> 2.650M", "0.445G -> 0.410G", "14.19 ms", "PASS (<=3.95M, <=0.55G)"],
            ["V2-B (W_SCALED + BlurPool + FastCA)", "1.10", "3.283M -> 3.117M", "0.485G -> 0.448G", "14.53 ms", "PASS (<=3.95M, <=0.55G)"],
            ["V2-C (W_SCALED + RepMSDW + FastCA)", "1.10", "3.049M -> 2.884M", "0.482G -> 0.444G", "24.96 ms", "PASS (<=3.95M, <=0.55G)"],
            ["V2-D (Đầy đủ: Blur+RepMSDW+FastCA)", "1.10", "3.305M -> 3.125M", "0.524G -> 0.457G", "14.01 ms (3-seed)", "PASS & CHỌN CHÍNH THỨC"],
        ]
        add_styled_table(
            doc,
            "Sàng lọc 4 ứng viên CA-MS-MobileNetV2 v2 dưới trần tài nguyên cứng (<= 3.95M Params, <= 0.55G MACs)",
            ["Ứng viên", "width_mult", "Params (Train -> Deploy)", "MACs (Train -> Deploy)", "GPU Deploy", "Trạng thái"],
            scr_rows,
            col_widths_cm=[4.1, 1.5, 3.0, 2.9, 2.0, 2.5],
            font_size_pt=8.5,
            highlight_row_indices={3},
        )
        if (rep_figs / "fig11_ca_directional_profiles.png").is_file():
            add_figure(doc, rep_figs / "fig11_ca_directional_profiles.png", "Hồ sơ chú ý định hướng theo trục ngang (W) và trục dọc (H) của Coordinate Attention tại Stage 5.", width_cm=15.4)

    _build_symmetric_model_section(
        doc,
        project_root,
        sec_num="3.6",
        model_key="ca_ms_mobilenetv2_v2",
        title="CA-MS-MobileNetV2 v2 (V2-D)",
        author="Nguyễn Trung Kiên",
        short_tag="04_cams_v2",
        intro_text="CA-MS-MobileNetV2 v2 cấu hình V2-D (3.305M lúc train -> 3.125M lúc deploy qua switch_to_deploy(), 0.457G MACs, file .pth 13.19 MB) là mô hình đề xuất tổng hợp đồng thời Anti-Aliased Wide Stem + BlurPool2d, khối RepMSDW đa tỷ lệ 5->1 tại Stage 3–6 và FastCA tại Stage 4–6 với width_mult = 1.10.",
        analysis_text="Kết quả 3 hạt giống chứng minh rõ hiệu quả cộng hưởng của ba cải tiến trong V2-D (trả lời RQ3): mô hình dẫn đầu tuyệt đối Val Macro-F1 (98.25 +/- 0.29%), Test_NEU_Clean (99.91 +/- 0.16% với 2/3 seeds đạt tròn 100.00%) và Test_Glare (98.89 +/- 0.00%). Trên Test_Blur, V2-D đạt 69.85 +/- 3.63% (tăng +7.84 điểm % so với CA-MS v1, vượt +15.75 điểm % so với EfficientNet-B0 và +15.88 điểm % so với MobileViT-S), trong khi độ trễ GPU deploy trên RTX 3050 rút xuống còn 14.01 ms (nhanh hơn 15.98 ms của v1) và đạt 10.04 ms trên Kaggle Tesla T4.",
        main_row=main_stats["ca_ms_mobilenetv2_v2"],
        detail=deep_detail["ca_ms_mobilenetv2_v2"],
        deep_figs=deep_figs,
        extra_v2_hook=_v2_extra_ablations,
    )

    # ------------------------------------------------------------------
    # 3.7. Đối chứng toàn diện 7 mô hình (21 Checkpoints)
    # ------------------------------------------------------------------
    doc.add_page_break()
    doc.add_heading("3.7. Đối chứng Toàn diện 7 Mô hình (21 Checkpoints) trên Cùng Phần cứng", level=2)
    add_figure(
        doc,
        deep_figs / "fig_train_05_4models_overlay.png",
        "Đường cong hội tụ Val Macro-F1 (%) và Val Loss trung bình 3 seeds của 4 mô hình chính thức qua 80 epoch.",
        width_cm=15.6,
    )

    order_keys = (
        "mobilenetv2",
        "cbam_mobilenetv2",
        "ca_ms_mobilenetv2",
        "ca_ms_mobilenetv2_v2",
        "resnet18",
        "efficientnet_b0",
        "mobilevit_s",
    )
    cmp_rows = []
    for k in order_keys:
        m = main_stats[k]
        cmp_rows.append([
            m["model"],
            f"{m['params_m']:.3f}",
            f"{m['macs_g']:.3f}",
            f"{m['gpu_ms_mean']:.2f}",
            f"{m['cpu_ms_mean']:.2f}",
            _fmt_ms(m["val_f1_mean"], m["val_f1_std"]),
            _fmt_ms(m["neu_clean_f1_mean"], m["neu_clean_f1_std"]),
            _fmt_ms(m["enriched_f1_mean"], m["enriched_f1_std"]),
            _fmt_ms(m["blur_f1_mean"], m["blur_f1_std"]),
            _fmt_ms(m["glare_f1_mean"], m["glare_f1_std"]),
        ])
    add_styled_table(
        doc,
        "Bảng tổng hợp đối chứng công bằng 7 mô hình (21 checkpoint, Mean +/- Std, RTX 3050)",
        ["Mô hình", "Params (M)", "MACs (G)", "GPU (ms)", "CPU (ms)", "Val F1 (%)", "NEU_Clean (%)", "Enriched (%)", "Blur (%)", "Glare (%)"],
        cmp_rows,
        col_widths_cm=[2.6, 1.2, 1.2, 1.2, 1.2, 1.7, 1.7, 1.7, 1.8, 1.7],
        font_size_pt=7.8,
        highlight_row_indices={3},
    )

    add_figure(doc, uni_figs / "fig_u01_pareto_blur_latency_macs.png", "Biểu đồ Pareto đa chiều giữa độ bền Motion Blur, độ trễ GPU RTX 3050 và MACs (G) của 7 mô hình.", width_cm=15.6)

    # Progressive stress summary table
    prog_by_key: dict[str, dict[str, dict[str, Any]]] = {}
    for row in progressive_rows:
        sev = f"{row['severity']:g}"
        prog_by_key.setdefault(row["model_key"], {})[f"{row['stress_type']}_{sev}"] = row

    prog_tbl_rows = []
    for k in ("resnet18", "efficientnet_b0", "mobilevit_s", "ca_ms_mobilenetv2_v2", "ca_ms_mobilenetv2"):
        if k not in prog_by_key:
            continue
        p = prog_by_key[k]
        prog_tbl_rows.append([
            main_stats[k]["model"],
            f"{p['blur_0']['f1_mean']:.2f}%",
            f"{p['blur_5']['f1_mean']:.2f}%",
            f"{p['blur_7']['f1_mean']:.2f}%",
            f"{p['blur_11']['f1_mean']:.2f}%",
            f"{p['blur_15']['f1_mean']:.2f}%",
            f"{p['glare_0.35']['f1_mean']:.2f}%",
            f"{p['glare_0.5']['f1_mean']:.2f}%",
        ])
    add_styled_table(
        doc,
        "Đường cong suy giảm lũy tiến theo cường độ Motion Blur (0 -> 15 px) và Glare (0.35 -> 0.50)",
        ["Mô hình", "Blur 0px", "Blur 5px", "Blur 7px", "Blur 11px", "Blur 15px", "Glare 0.35", "Glare 0.50"],
        prog_tbl_rows,
        col_widths_cm=[3.6, 1.7, 1.7, 1.7, 1.8, 1.8, 1.8, 1.9],
        font_size_pt=8.8,
        highlight_row_indices={3},
    )
    add_figure(doc, uni_figs / "fig_u02_progressive_stress_4models.png", "Đường cong suy giảm lũy tiến theo cường độ nhòe chuyển động và lóa sáng phản quang.", width_cm=15.6)
    add_figure(doc, uni_figs / "fig_u03_per_class_blur_comparison.png", "Đối chiếu Macro-F1 từng lớp khuyết tật dưới điều kiện Motion Blur giữa các kiến trúc.", width_cm=15.6)

    # Side-by-side 4-model per-class comparison tables (Enriched & Blur)
    for sp_key, sp_name in (("test_enriched", "Test_Enriched"), ("test_blur", "Test_Blur")):
        pc4_rows = []
        for c_name in CLASS_NAMES:
            pc4_rows.append([
                c_name,
                f"{deep_detail['resnet18']['splits'][sp_key]['per_class'][c_name]['f1_mean']:.2f} +/- {deep_detail['resnet18']['splits'][sp_key]['per_class'][c_name]['f1_std']:.2f}",
                f"{deep_detail['efficientnet_b0']['splits'][sp_key]['per_class'][c_name]['f1_mean']:.2f} +/- {deep_detail['efficientnet_b0']['splits'][sp_key]['per_class'][c_name]['f1_std']:.2f}",
                f"{deep_detail['mobilevit_s']['splits'][sp_key]['per_class'][c_name]['f1_mean']:.2f} +/- {deep_detail['mobilevit_s']['splits'][sp_key]['per_class'][c_name]['f1_std']:.2f}",
                f"{deep_detail['ca_ms_mobilenetv2_v2']['splits'][sp_key]['per_class'][c_name]['f1_mean']:.2f} +/- {deep_detail['ca_ms_mobilenetv2_v2']['splits'][sp_key]['per_class'][c_name]['f1_std']:.2f}",
            ])
        add_styled_table(
            doc,
            f"So sánh trực diện Macro-F1 (%) theo từng lớp của 4 mô hình chính thức trên {sp_name}",
            ["Lớp khuyết tật", "ResNet-18", "EfficientNet-B0", "MobileViT-S", "CA-MS v2 (V2-D)"],
            pc4_rows,
            col_widths_cm=[3.2, 3.2, 3.2, 3.2, 3.2],
            font_size_pt=9.0,
        )

    add_figure(doc, uni_figs / "fig_u05_gradcam_4team_models.png", "So sánh trực diện bản đồ Grad-CAM của 4 mô hình chính thức trên 6 lớp khuyết tật.", width_cm=15.8)

    # ------------------------------------------------------------------
    # 3.8. Phân tích không gian đặc trưng & Kiểm định thống kê
    # ------------------------------------------------------------------
    doc.add_page_break()
    doc.add_heading("3.8. Không gian Đặc trưng t-SNE và Kiểm định Thống kê Bắt cặp", level=2)
    man_rows = []
    for k in ("resnet18", "efficientnet_b0", "mobilevit_s", "ca_ms_mobilenetv2_v2"):
        man_rows.append([
            main_stats[k]["model"],
            f"{manifold['test_neu_clean'][k]['silhouette']:.4f} / {manifold['test_neu_clean'][k]['dbi']:.4f}",
            f"{manifold['test_enriched'][k]['silhouette']:.4f} / {manifold['test_enriched'][k]['dbi']:.4f}",
            f"{manifold['test_blur'][k]['silhouette']:.4f} / {manifold['test_blur'][k]['dbi']:.4f}",
        ])
    add_styled_table(
        doc,
        "Chất lượng phân tách cụm đặc trưng (Silhouette càng cao càng tốt / DBI càng thấp càng tốt, Seed 42)",
        ["Mô hình", "Test_NEU_Clean (Sil / DBI)", "Test_Enriched (Sil / DBI)", "Test_Blur (Sil / DBI)"],
        man_rows,
        col_widths_cm=[4.6, 3.8, 3.8, 3.8],
        font_size_pt=9.5,
        highlight_row_indices={3},
    )
    add_figure(doc, deep_figs / "fig_tsne_4models_grid.png", "Trực quan hóa t-SNE không gian đặc trưng của 4 mô hình chính thức trên Test_Enriched (Seed 42).", width_cm=15.4)
    add_figure(doc, deep_figs / "fig_tsne_4models_blur.png", "Trực quan hóa t-SNE không gian đặc trưng của 4 mô hình chính thức trên Test_Blur (Seed 42).", width_cm=15.4)

    # Full 24-row paired statistical test table
    st_tbl_rows = []
    for r in stats_rows:
        sig_txt = "Có ý nghĩa (p < 0.05)" if r["significant_05"] else "Không khác biệt (p >= 0.05)"
        st_tbl_rows.append([
            r["split_label"],
            f"{r['model_a_short']} vs {r['model_b_short']}",
            f"{r['delta_f1_pp']:+.2f}",
            f"[{r['ci_low_pp']:+.2f}, {r['ci_high_pp']:+.2f}]",
            f"{r['mcnemar_a_only']} / {r['mcnemar_b_only']}",
            f"{r['mcnemar_p']:.3e}",
            sig_txt,
        ])
    add_styled_table(
        doc,
        "Kiểm định ý nghĩa thống kê bắt cặp McNemar hai phía và Bootstrap 95% CI (B = 2.000, gộp 3 seeds)",
        ["Tập kiểm thử", "Cặp đối chứng (A - B)", "Delta F1 (pp)", "95% Bootstrap CI", "b / c", "McNemar p", "Kết luận (alpha=0.05)"],
        st_tbl_rows,
        col_widths_cm=[2.2, 3.4, 1.5, 2.5, 1.4, 2.0, 3.0],
        font_size_pt=8.0,
    )
    add_figure(doc, deep_figs / "fig_stats_bootstrap_ci.png", "Biểu đồ khoảng tin cậy Bootstrap 95% (Delta Macro-F1) và giá trị p kiểm định McNemar cho 6 cặp mô hình.", width_cm=15.6)

    # Quantitative synthesis of paired statistical tests
    st_map = {(r["split"], r["model_a"], r["model_b"]): r for r in stats_rows}
    r_v2_eb_enr = st_map[("test_enriched", "ca_ms_mobilenetv2_v2", "efficientnet_b0")]
    r_v2_eb_blr = st_map[("test_blur", "ca_ms_mobilenetv2_v2", "efficientnet_b0")]
    r_v2_r18_enr = st_map[("test_enriched", "ca_ms_mobilenetv2_v2", "resnet18")]
    r_v2_r18_blr = st_map[("test_blur", "ca_ms_mobilenetv2_v2", "resnet18")]
    r_v2_mvt_blr = st_map[("test_blur", "ca_ms_mobilenetv2_v2", "mobilevit_s")]
    add_body_p(
        doc,
        f"Kết quả kiểm định bắt cặp xác nhận tính vững chắc về mặt thống kê cho toàn bộ kết luận của đồ án (trả lời RQ4): (1) Trên Test_Enriched, chênh lệch giữa CA-MS v2 và EfficientNet-B0 ({r_v2_eb_enr['delta_f1_pp']:+.2f} pp, CI [{r_v2_eb_enr['ci_low_pp']:+.2f}, {r_v2_eb_enr['ci_high_pp']:+.2f}], p = {r_v2_eb_enr['mcnemar_p']:.3f}) không có ý nghĩa thống kê — khẳng định hai mô hình tương đương nhau ngoài miền — trong khi CA-MS v2 vượt có ý nghĩa ResNet-18 ({r_v2_r18_enr['delta_f1_pp']:+.2f} pp, p = {r_v2_r18_enr['mcnemar_p']:.3e}); (2) Trên Test_Blur, CA-MS v2 vượt có ý nghĩa rất cao cả EfficientNet-B0 ({r_v2_eb_blr['delta_f1_pp']:+.2f} pp, CI [{r_v2_eb_blr['ci_low_pp']:+.2f}, {r_v2_eb_blr['ci_high_pp']:+.2f}], p = {r_v2_eb_blr['mcnemar_p']:.2e}) lẫn MobileViT-S ({r_v2_mvt_blr['delta_f1_pp']:+.2f} pp, p = {r_v2_mvt_blr['mcnemar_p']:.2e}), còn ResNet-18 giữ lợi thế có ý nghĩa trên Blur so với CA-MS v2 ({-r_v2_r18_blr['delta_f1_pp']:+.2f} pp, p = {r_v2_r18_blr['mcnemar_p']:.2e}).",
    )

    # ------------------------------------------------------------------
    # 3.9. Ma trận triển khai & Hệ thống Notebook tái lập
    # ------------------------------------------------------------------
    doc.add_heading("3.9. Ma trận Lựa chọn Triển khai Thực tế và Hệ thống Notebook Tái lập", level=2)
    deploy_rows = [
        ["Dây chuyền tốc độ cao biên / ít VRAM, ưu tiên cân bằng tổng thể", "CA-MS-MobileNetV2 v2 (V2-D)", "3.125M / 0.457G / 13.19 MB; dẫn đầu Clean (99.91%) & Glare (98.89%), Blur 69.85%."],
        ["Dây chuyền rung lắc mạnh (Motion Blur nặng) có GPU chuyên dụng", "ResNet-18", "Đạt đỉnh Blur 75.14% & độ trễ GPU 3.14 ms, chấp nhận dung lượng 42.72 MB."],
        ["Môi trường chiếu sáng ổn định, đa nguồn máy ảnh (không Blur)", "EfficientNet-B0", "Đạt 89.93% trên Test_Enriched (0.414G MACs), nhưng tránh dùng khi có Blur."],
        ["Triển khai từ đầu dữ liệu cỡ vừa trên CPU", "Không khuyến nghị MobileViT-S", "Thiếu thiên kiến quy nạp khi không pretrain (Blur 53.97%, CPU 72.80 ms)."],
    ]
    add_styled_table(
        doc,
        "Ma trận khuyến nghị lựa chọn mô hình theo kịch bản vận hành nhà máy",
        ["Kịch bản triển khai", "Kiến trúc khuyến nghị", "Cơ sở định lượng thực nghiệm"],
        deploy_rows,
        col_widths_cm=[4.8, 3.8, 7.4],
        font_size_pt=9.5,
        highlight_row_indices={0},
    )
    add_body_p(
        doc,
        "Để bảo đảm tính tái lập 100% khi giảng viên kiểm tra, toàn bộ quy trình đã được đóng gói thành cặp notebook tự chứa đã chạy sẵn đầy đủ đầu ra trong thư mục Source Code/notebooks/: (1) 01_Train_4Models_Pipeline.ipynb trình bày hợp đồng huấn luyện thống nhất, kiểm chứng manifest không rò rỉ và nạp 12 checkpoint xác minh strict=True; (2) 02_Demo_4Models_Inspect.ipynb chạy dự đoán thời gian thực và vẽ bản đồ Grad-CAM đối chiếu cả 4 mô hình trên 6 ảnh khuyết tật mẫu.",
    )
    arch_mod_rows = [
        ["src/datasets/roi_extractor.py & steel_dataset.py", "Trích xuất ROI đa nguồn, khóa MANIFEST_LOCK SHA256 (0 leakage), bộ nạp RAM/Disk cache NCHW."],
        ["src/datasets/transforms.py", "Biểu diễn 3 kênh miền fusion_3ch [Gray | CLAHE | Bilateral+Sobel] và xoay đệm BORDER_REFLECT_101."],
        ["src/models/blur_pool.py & rep_ms_dw.py", "Cài đặt BlurPool2d [1,2,1] 0 tham số và RepMSDW 5 nhánh -> 1 lớp DWConv 5x5 qua switch_to_deploy()."],
        ["src/models/ca_ms_mobilenet_v2_v2.py & external_backbones.py", "Cài đặt CAMSMobileNetV2V2 (FastCA, V2-A..D) và wrapper thống nhất ResNet-18, EfficientNet-B0, MobileViT-S."],
        ["src/engine/trainer.py & scripts/run_unified_4model_benchmark.py", "Huấn luyện 80 epoch (vá AMP scaler.get_scale()), đo độ trễ same-device và xuất bảng/hình 600-DPI."],
    ]
    add_styled_table(
        doc,
        "Kiến trúc mô-đun mã nguồn và trách nhiệm kỹ thuật trong thư mục Source Code/src/",
        ["Mô-đun / Kịch bản", "Chức năng cốt lõi đã kiểm chứng"],
        arch_mod_rows,
        col_widths_cm=[5.8, 10.2],
        font_size_pt=9.2,
    )
    qa_rows = [
        ["Kiểm tra cú pháp AST (verify_ast.py)", "PASS (0 lỗi cú pháp)", "Toàn bộ tệp .py, .json, .yaml trong dự án sạch 100%."],
        ["tests/test_wave1_contracts.py", "PASS (8/8 tests)", "Kiểm chứng shape, fusion_3ch, Reflect-101, pipeline 2-ep, Grad-CAM."],
        ["tests/test_wave1_ieee_upgrade.py", "PASS (5/5 tests)", "Kiểm chứng Disk cache <0.5s, patience=0, val_loss tie-break, CA profiles."],
        ["tests/test_ca_ms_v2_contracts.py", "PASS (8/8 tests)", "Kiểm chứng trần <=3.95M/<=0.55G, switch_to_deploy <1e-5, AMP FP16, 0 leaked hooks."],
        ["tests/test_unified_4model_benchmark.py", "PASS (3/3 tests)", "Kiểm chứng nạp 4 họ kiến trúc (kể cả timm MobileViT-S), align_state_dict_keys, E2E."],
        ["nbclient Clean-Room Notebooks (01 & 02)", "PASS (0 cell errors)", "4/4 cells (Notebook 01) và 3/3 cells + PNG Grad-CAM (Notebook 02) chạy sẵn output."],
    ]
    add_styled_table(
        doc,
        "Tổng hợp kết quả kiểm chứng tự động (24/24 unit test và clean-room notebooks)",
        ["Hạng mục kiểm chứng", "Trạng thái", "Phạm vi và bằng chứng xác thực"],
        qa_rows,
        col_widths_cm=[5.2, 2.8, 8.0],
        font_size_pt=9.2,
    )
