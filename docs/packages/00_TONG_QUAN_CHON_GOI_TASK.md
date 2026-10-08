# Phiếu Tổng quan Chọn Gói Công việc (4 Thành viên — 14 Ngày)

[INFO] Tài liệu này giúp 4 thành viên đối chiếu nhanh sở trường, khối lượng code, mức tiêu thụ GPU, thời điểm cao điểm và đầu ra bắt buộc của từng gói trước khi chốt người phụ trách.
**Lưu ý trước khi chọn gói:** Đọc [00_MO_TA_DU_AN_VA_DINH_HUONG_Y_TUONG.md](../00_MO_TA_DU_AN_VA_DINH_HUONG_Y_TUONG.md) để nắm trọn bối cảnh bài toán, 5 ý tưởng cốt lõi và mục tiêu cuối kỳ của cả nhóm.
**Nguyên tắc phân công Chữ T (70/30):** Gói công việc là **mũi nhọn đóng góp chính (70%)** theo thế mạnh của mỗi người, nhưng **30% quỹ thời gian** phải thực hiện review chéo, chạy thử chéo và phản biện báo cáo theo đúng hướng dẫn tại [00B_LUONG_PHOI_HOP_VA_HIEU_CHEO_DU_AN.md](00B_LUONG_PHOI_HOP_VA_HIEU_CHEO_DU_AN.md) để **cả 4 thành viên đều hiểu sâu toàn bộ dự án**. Mỗi thành viên chọn **1 gói mũi nhọn** và dùng file `GOI_0X_*.md` tương ứng làm sổ tay thực thi trong 14 ngày.

---

## 1. Bảng Đối chiếu Ngang 4 Gói Công việc

| Tiêu chí Đối chiếu | [GOI_01: Data & Tiền xử lý](GOI_01_DATA_VA_TIEN_XU_LY.md) | [GOI_02: Baseline, CBAM & Trainer](GOI_02_MO_HINH_GOC_CBAM_VA_TRAINER.md) | [GOI_03: Kiến trúc Đề xuất CA-MS & Ablation](GOI_03_KIEN_TRUC_DE_XUAT_CA_MS_VA_ABLATION.md) | [GOI_04: Đánh giá, XAI & Demo](GOI_04_DANH_GIA_GIAI_THICH_XAI_VA_DEMO.md) |
| :--- | :--- | :--- | :--- | :--- |
| **Nhánh Git riêng** | `feat/data-pipeline` | `feat/baseline-cbam` | `feat/ca-ms-model` | `feat/eval-demo` |
| **Thiên hướng kỹ năng** | OpenCV, xử lý ảnh công nghiệp, giải mã RLE mask, chống rò rỉ dữ liệu | PyTorch cốt lõi, vòng lặp training chuẩn, Optimizer & LR Scheduler | Thiết kế CNN tùy biến (Multi-Scale DW + Coordinate Attention), tư duy Ablation | Trực quan hóa khoa học (`Grad-CAM`, `t-SNE`), đo Latency, đóng gói `.ipynb` |
| **Module code sở hữu (~250-350 dòng/gói)** | `src/datasets/roi_extractor.py`<br>`src/datasets/transforms.py`<br>`src/datasets/steel_dataset.py`<br>`src/engine/stress_generator.py` | `configs/default.yaml`<br>`src/models/mobilenet_v2_base.py`<br>`src/models/cbam_mobilenet_v2.py`<br>`src/engine/trainer.py` | `src/models/coordinate_attention.py`<br>`src/models/ca_ms_mobilenet_v2.py`<br>`src/models/factory.py` | `src/evaluation/metrics.py`<br>`src/evaluation/gradcam.py`<br>`src/evaluation/plots.py`<br>`notebooks/01_Train_Pipeline.ipynb`<br>`notebooks/02_Demo_Upload_Inspect.ipynb` |
| **Mức dùng GPU Kaggle** | Thấp - Trung bình (~4 - 6 giờ cho Bảng 1) | Khá (~8 - 10 giờ cho 6 lượt train 3 seeds) | Khá (~10 - 12 giờ cho 3 seeds + Ablation) | Thấp (~2 - 4 giờ XAI; dư quota hỗ trợ Gói 02/03) |
| **Nhịp độ cao điểm** | **Nặng Tuần 1 (Ngày 1 - 7)**, nhẹ Tuần 2 | **Đều cả 2 tuần** | **Đều cả 2 tuần** | Nhẹ Tuần 1, **Nặng Tuần 2 (Ngày 10 - 14)** |
| **Sản phẩm thực nghiệm & Đồ họa nộp** | **Bảng 1** (Data Ablation)<br>**Hình 1** (Phân bố 6 lớp đa nguồn)<br>**Hình 2** (Lưới ảnh CLAHE 3 kênh & Reflect) | **6 file `.pth`** chuẩn của Model 1 & Model 2 (3 seeds `42, 123, 2026`) + log JSON | **3 file `.pth`** chuẩn của Model 3 (3 seeds)<br>**Bảng 3** (Ablation & Vị trí lớp)<br>**Hình 3** (Sơ đồ khối `CA-MS`) | **Bảng 2** (So sánh 3 model `Mean +/- Std`)<br>**Bảng 4** (Conveyor Stress Test)<br>**Hình 4, 5, 6, 7, 8** (300 DPI) |
| **Phần Báo cáo sở hữu (~5-7 trang/người)** | Chương 3 (Mục 3.1 - 3.3) & phân tích Bảng 1 trong Chương 4 | Chương 1, Chương 2 & Chương 3 (Mục 3.4) | Chương 3 (Mục 3.5) & Chương 4 (Mục 4.3) | Chương 4 (Mục 4.1, 4.2, 4.4), Chương 5, Chương 6 & Tổng biên tập PDF |
| **Task ID nghiệm thu** | `TASK-02`, `TASK-03`, `TASK-07`, `TASK-08` | `TASK-04`, `TASK-06`, `TASK-09` (nhánh M1/M2) | `TASK-05`, `TASK-09` (nhánh M3), `TASK-10` | `TASK-11`, `TASK-12` |

---

## 2. Cơ chế Cân đối Khối lượng & Hỗ trợ Quota GPU

- Để không có gói nào quá nặng hay quá nhàn:
  - **Gói 01** làm nặng nhất vào **Tuần 1** để khóa sạch dữ liệu đầu vào cho cả nhóm trước Ngày 7; sang Tuần 2 chỉ chạy Bảng 1 và viết phần Dữ liệu.
  - **Gói 02** và **Gói 03** chịu phần lớn thời gian chạy GPU Kaggle (`MobileNetV2`, `CBAM-MobileNetV2`, `CA-MS-MobileNetV2` qua 3 seeds và Ablation).
  - **Gói 04** tốn ít GPU nhất nên đảm nhận **5/8 biểu đồ**, **2 bảng tổng hợp (Bảng 2, Bảng 4)**, **2 Notebook độc lập**, phần viết **Chương 4-5-6** và vai trò **Tổng biên tập PDF**; đồng thời sẵn sàng cho Gói 02/03 mượn lượt GPU Kaggle (30 giờ/tuần/tài khoản) để chạy song song 1-2 seeds nếu thiếu quota.

---

## 3. Quy ước Phối hợp tại 4 Cổng Kiểm soát (Milestone Gates)

| Cổng (Gate) | Thời điểm | Người chủ trì Bàn giao | Đầu ra Bắt buộc để Cả Nhóm Đi tiếp |
| :--- | :--- | :--- | :--- |
| **Gate 1** | Cuối Ngày 4 | Gói 01 + Gói 02 + Gói 03 | Merge code vào nhánh tích hợp, chạy thử 15 epochs trên NEU-DET thuần không lỗi shape, lưu/đọc lại `.pth` thành công |
| **Gate 2** | Cuối Ngày 7 | **Gói 01** | Khóa vĩnh viễn thư mục `manifests/` (`train.csv`, `val.csv`, `test_neu_clean.csv`, `test_enriched.csv`) và `stress_test/`. Mọi người dùng chung đúng bộ này |
| **Gate 3** | Cuối Ngày 10 | **Gói 02 + Gói 03** | Nộp đủ 9 file `.pth` chính thức (3 model x 3 seeds `42, 123, 2026`), file log JSON lịch sử và Bảng 1, Bảng 3 cho Gói 04 tổng hợp |
| **Gate 4** | Cuối Ngày 13 | **Gói 04 + Cả nhóm** | Chạy test chéo 2 Notebook (`01_Train_Pipeline.ipynb`, `02_Demo_Upload_Inspect.ipynb`) trên phiên Kaggle/Colab trắng và chốt Báo cáo PDF |

---

## 4. Bảng Đăng ký Nhận Gói Công việc

Sau khi các thành viên đọc chi tiết từng gói, điền tên vào bảng dưới đây trước buổi họp Ngày 1:

| Gói Công việc | Thành viên Đăng ký | Tài khoản Git / Kaggle | Cam kết Thời gian Bận Rộn Chính |
| :--- | :--- | :--- | :--- |
| **Gói 01 — Data & Tiền xử lý** | *(Điền tên)* | *(Điền username)* | Tuần 1 (Ngày 1 - 7) |
| **Gói 02 — Baseline, CBAM & Trainer** | *(Điền tên)* | *(Điền username)* | Đều cả 2 tuần |
| **Gói 03 — CA-MS-MobileNetV2 & Ablation** | *(Điền tên)* | *(Điền username)* | Đều cả 2 tuần |
| **Gói 04 — Đánh giá, XAI & Demo** | *(Điền tên)* | *(Điền username)* | Tuần 2 (Ngày 10 - 14) |

---

## 5. Tài liệu Tham chiếu Chung

- **Đọc đầu tiên (Mô tả dự án, ý tưởng & mục tiêu cần đạt):** [00_MO_TA_DU_AN_VA_DINH_HUONG_Y_TUONG.md](../00_MO_TA_DU_AN_VA_DINH_HUONG_Y_TUONG.md)
- **Sơ đồ luồng phụ thuộc ("Ai đợi Ai") & Cơ chế hiểu chéo 70/30:** [00B_LUONG_PHOI_HOP_VA_HIEU_CHEO_DU_AN.md](00B_LUONG_PHOI_HOP_VA_HIEU_CHEO_DU_AN.md)
- Hợp đồng kỹ thuật toàn dự án: [01_TECHNICAL_DESIGN_AND_CONTRACT.md](../01_TECHNICAL_DESIGN_AND_CONTRACT.md)
- Lịch trình tổng & Ma trận Rubric: [02_WBS_14DAYS_AND_EVALUATION_RUBRIC.md](../02_WBS_14DAYS_AND_EVALUATION_RUBRIC.md)
- Bảng theo dõi tiến độ nhóm: [PROGRESS.md](../../PROGRESS.md)
