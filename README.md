# Phân loại Khuyết tật Vi mô Bề mặt Kim loại trên Băng chuyền bằng CA-MS-MobileNetV2

[INFO] Đồ án môn học Học máy và Ứng dụng (Thời gian triển khai: 14 ngày | Quy mô nhóm: 4 thành viên).

## 1. Mục tiêu Khoa học & Đóng góp Cốt lõi

Dự án giải quyết bài toán kiểm tra chất lượng (QC) tự động trên băng chuyền thép cán nóng với yêu cầu mô hình họ CNN **siêu nhẹ**, độ trễ suy luận tính bằng mili-giây nhưng vẫn giữ độ chính xác cao với các vết lỗi hình học phức tạp (vết xước dài, mạng nứt mảnh, vết rỗ li ti) và nhiễu ánh sáng phản quang.

Chuỗi đóng góp của nhóm đáp ứng đầy đủ 2 trục yêu cầu của môn học:

1. **Đóng góp về Dữ liệu (Data Enrichment & Domain Preprocessing):**
   - **Làm giàu đa nguồn cân bằng 6 lớp:** Kế thừa bộ gốc **NEU-DET** (1,800 ảnh, 6 lớp x 300 ảnh) và thu thập bổ sung ROI `224 x 224` từ **Severstal Steel** (4 lớp trùng khớp: `Pitted Surface`, `Crazing`, `Scratches`, `Patches`) kết hợp **X-SDD** (2 lớp bổ khuyết cùng miền thép cán nóng: `Inclusion`, `Rolled-in Scale`).
   - **Hợp nhất 3 kênh đặc trưng miền (`3-Channel Domain Feature Fusion`):** Biểu diễn đầu vào gồm `[Kênh 0: Grayscale chuẩn hóa | Kênh 1: CLAHE (clipLimit=2.0, tile=8x8) | Kênh 2: Bilateral Filter + Sobel Edge]`, khắc phục nhược điểm khuếch đại nhiễu hạt và mất sắc độ nền của CLAHE đơn kênh.
   - **Tăng cường hình học chống rò rỉ dữ liệu:** Xoay góc `x` (`+/-15 độ`, `+/-30 độ`, `90/180/270 độ`) kết hợp lật ảnh sử dụng đệm phản chiếu gương (`cv2.BORDER_REFLECT_101`), chỉ thực hiện trên tập `Train` sau khi đã khóa cứng `Val` và `Test`.

2. **Đóng góp về Kiến trúc Mô hình (`CA-MS-MobileNetV2`):**
   - Chuỗi đối chứng 3 cấp: **Model 1 (`MobileNetV2` gốc)** -> **Model 2 (`CBAM-MobileNetV2` tham chiếu)** -> **Model 3 (`CA-MS-MobileNetV2` đề xuất)**.
   - Thay tích chập sâu đơn tỷ lệ `3 x 3` bằng **Channel-Split Multi-Scale Depthwise Conv** (chia đôi kênh mở rộng `C_exp / 2` cho `DWConv 3 x 3` và `C_exp / 2` cho `DWConv 5 x 5`, giữ FLOPs tương đương bản gốc).
   - Thay `CBAM` bằng **Coordinate Attention (CA)** tại **Stage 4–6** (`28 x 28` và `14 x 14`) để bảo toàn thông tin tọa độ không gian theo 2 trục `(X, Y)` của các vết xước dài thay vì nén mất vị trí như Global Average Pooling.
   - Huấn luyện **Train from Scratch** (khởi tạo Kaiming He, 3 random seeds) và kiểm thử cả trên **Clean Test** lẫn **Conveyor Stress Test** (Motion Blur + Specular Glare) để phá trần bão hòa 99% của NEU-DET.

---

## 2. Đối chiếu Nhanh Chuỗi 3 Mô hình CNN

| Vai trò | Tên Mô hình | Cơ chế Chú ý (Attention) | Tỷ lệ Trích xuất Đặc trưng | Điểm Khác biệt Cốt lõi |
| :--- | :--- | :--- | :--- | :--- |
| **Model 1 (Gốc)** | `MobileNetV2` | Không có | Đơn tỷ lệ (`DWConv 3 x 3`) | Kiến trúc chuẩn 17 khối Inverted Residual |
| **Model 2 (Cải tiến tham chiếu)** | `CBAM-MobileNetV2` | `CBAM` (Channel + Spatial 7x7) | Đơn tỷ lệ (`DWConv 3 x 3`) | Nén GAP/GMP toàn cục, mất tọa độ dài vết xước |
| **Model 3 (Đề xuất nhóm)** | `CA-MS-MobileNetV2` | `Coordinate Attention (CA)` tại Stage 4-6 | Đa tỷ lệ chia kênh (`DW 3 x 3` + `DW 5 x 5`) | Giữ tọa độ `(X, Y)` vết xước dài & đa tỷ lệ tại tầng trung gian |

---

## 3. Cấu trúc Thư mục Dự án Chuẩn

Các thành viên khởi tạo đúng cây thư mục dưới đây để code song song không xung đột:

```text
Machine Learning/
├── README.md
├── PROGRESS.md
├── docs/
│   ├── 00_MO_TA_DU_AN_VA_DINH_HUONG_Y_TUONG.md # ĐỌC ĐẦU TIÊN: Mô tả dự án, 5 ý tưởng cốt lõi & mục tiêu cần đạt
│   ├── 01_TECHNICAL_DESIGN_AND_CONTRACT.md   # Hợp đồng dữ liệu, kiến trúc & API code
│   └── 02_WBS_14DAYS_AND_EVALUATION_RUBRIC.md # Phân công 4 người, lịch 14 ngày, rubric & đề cương báo cáo
├── configs/
│   └── default.yaml                          # Siêu tham số cố định dùng chung
├── data/                                     # KHÔNG đẩy ảnh nặng lên Git (.gitignore)
│   ├── raw/                                  # neu_det/, severstal/, xsdd/
│   ├── processed/                            # roi_224/, manifests/ (train.csv, val.csv, test_*.csv)
│   └── stress_test/                          # Ảnh test nhiễu Motion Blur & Glare cố định
├── src/
│   ├── datasets/                             # Thành viên 1 sở hữu
│   │   ├── roi_extractor.py                  # Trích ROI Severstal & lọc X-SDD
│   │   ├── transforms.py                     # 3-Channel CLAHE+Sobel & Reflect Rotation
│   │   └── steel_dataset.py                  # PyTorch Dataset & build_dataloaders()
│   ├── models/                               # Thành viên 2 & 3 sở hữu
│   │   ├── mobilenet_v2_base.py              # Model 1: MobileNetV2 (from scratch)
│   │   ├── cbam_mobilenet_v2.py              # Model 2: CBAM-MobileNetV2
│   │   ├── coordinate_attention.py           # Khối Coordinate Attention (TV3)
│   │   ├── ca_ms_mobilenet_v2.py             # Model 3: CA-MS-MobileNetV2 (TV3)
│   │   └── factory.py                        # build_model(model_name, num_classes, ...)
│   ├── engine/                               # Thành viên 2 sở hữu chính
│   │   ├── trainer.py                        # train_one_epoch(), evaluate(), seed lock
│   │   └── stress_generator.py               # Sinh tập Test_Conveyor_Stress (TV1 + TV4)
│   └── evaluation/                           # Thành viên 4 sở hữu
│       ├── metrics.py                        # Accuracy, Macro-F1, Params, FLOPs, Latency ms
│       ├── gradcam.py                        # Bản đồ nhiệt Grad-CAM đối chiếu 3 mô hình
│       └── plots.py                          # Trực quan hóa 8 biểu đồ chuẩn báo cáo
├── notebooks/                                # Thành viên 4 đóng gói nộp cuối kỳ
│   ├── 01_Train_Pipeline.ipynb               # Chạy độc lập 100% trên Kaggle/Colab -> xuất .pth
│   └── 02_Demo_Upload_Inspect.ipynb          # Nạp .pth + upload ảnh test -> suy luận & Grad-CAM
├── checkpoints/                              # Trọng số .pth (best_seed42.pth, ...)
└── reports/                                  # Hình ảnh biểu đồ (.png/.pdf) & Báo cáo cuối kỳ
```

---

## 4. Quy ước Nhánh Git (Tránh Xung đột 4 Thành viên)

- `main`: Chỉ chứa code đã vượt qua kiểm thử contract, lịch sử sạch. Cấm push trực tiếp lên `main`.
- `feat/data-pipeline` (Thành viên 1): Chỉ thao tác trong `src/datasets/`, `src/engine/stress_generator.py` và manifest CSV.
- `feat/baseline-cbam` (Thành viên 2): Chỉ thao tác trong `src/models/mobilenet_v2_base.py`, `cbam_mobilenet_v2.py`, `src/engine/trainer.py`.
- `feat/ca-ms-model` (Thành viên 3): Chỉ thao tác trong `src/models/coordinate_attention.py`, `ca_ms_mobilenet_v2.py`, `src/models/factory.py`.
- `feat/eval-demo` (Thành viên 4): Chỉ thao tác trong `src/evaluation/` và `notebooks/`.

---

## 5. Danh mục Tài liệu Điều phối

1. **[00_MO_TA_DU_AN_VA_DINH_HUONG_Y_TUONG.md](docs/00_MO_TA_DU_AN_VA_DINH_HUONG_Y_TUONG.md) (Đọc đầu tiên cho cả nhóm)** — Mô tả chi tiết nội dung dự án, toàn bộ 5 ý tưởng cốt lõi về dữ liệu/mô hình, hệ thống kiến thức môn học áp dụng và mục tiêu cần đạt cuối kỳ.
2. [01_TECHNICAL_DESIGN_AND_CONTRACT.md](docs/01_TECHNICAL_DESIGN_AND_CONTRACT.md) — Đặc tả kỹ thuật đầy đủ: giải pháp chống bẫy 99%, hợp đồng dữ liệu 3 nguồn, cấu trúc chi tiết `CA-MS-MobileNetV2`, chữ ký hàm Python chuẩn và schema `.pth`.
3. [02_WBS_14DAYS_AND_EVALUATION_RUBRIC.md](docs/02_WBS_14DAYS_AND_EVALUATION_RUBRIC.md) — Phân công 4 thành viên theo mô hình sở hữu dọc, lịch trình 14 ngày, ma trận 4 bảng thí nghiệm, 8 biểu đồ bắt buộc, rubric vấn đáp và đề cương báo cáo 6 chương.
4. **Bộ 4 Gói Công việc Tự chọn & Luồng Phối hợp (`docs/packages/`):**
   - [00_TONG_QUAN_CHON_GOI_TASK.md](docs/packages/00_TONG_QUAN_CHON_GOI_TASK.md) — Phiếu đối chiếu nhanh 4 gói để các thành viên xem và đăng ký.
   - [00B_LUONG_PHOI_HOP_VA_HIEU_CHEO_DU_AN.md](docs/packages/00B_LUONG_PHOI_HOP_VA_HIEU_CHEO_DU_AN.md) — Sơ đồ luồng phụ thuộc ("Ai đợi Ai" từ Ngày 1-14) và cơ chế 70/30 đảm bảo cả nhóm hiểu sâu toàn bộ dự án.
   - [GOI_01_DATA_VA_TIEN_XU_LY.md](docs/packages/GOI_01_DATA_VA_TIEN_XU_LY.md) — Gói 01: Data, Làm giàu đa nguồn & CLAHE 3 kênh.
   - [GOI_02_MO_HINH_GOC_CBAM_VA_TRAINER.md](docs/packages/GOI_02_MO_HINH_GOC_CBAM_VA_TRAINER.md) — Gói 02: Baseline `MobileNetV2`, `CBAM-MobileNetV2` & Trainer Engine.
   - [GOI_03_KIEN_TRUC_DE_XUAT_CA_MS_VA_ABLATION.md](docs/packages/GOI_03_KIEN_TRUC_DE_XUAT_CA_MS_VA_ABLATION.md) — Gói 03: Kiến trúc Đề xuất `CA-MS-MobileNetV2` & Ablation vị trí lớp.
   - [GOI_04_DANH_GIA_GIAI_THICH_XAI_VA_DEMO.md](docs/packages/GOI_04_DANH_GIA_GIAI_THICH_XAI_VA_DEMO.md) — Gói 04: Đánh giá, `Grad-CAM`/`t-SNE` & Đóng gói 2 Notebook Demo.
5. [PROGRESS.md](PROGRESS.md) — Điểm neo chuyển giao trạng thái và bảng nghiệm thu `Default-FAIL` cho toàn bộ các đầu việc trong 14 ngày.
