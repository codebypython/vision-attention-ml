# Sơ đồ Luồng Phối hợp Phụ thuộc & Cơ chế Hiểu Chéo Toàn Dự án (Mô hình Chữ T 70/30)

[INFO] Tài liệu này giải quyết hai câu hỏi cốt lõi khi làm việc nhóm 4 người:
1. **Luồng thực thi & điểm đợi:** Ai được phép chạy song song ngay không cần đợi, và ở thời điểm nào người này **bắt buộc phải đợi** đầu ra của người kia mới được chạy tiếp?
2. **Làm chủ toàn dự án:** Làm sao để chia gói mũi nhọn theo thế mạnh từng người nhưng **cả 4 thành viên đều hiểu sâu toàn bộ dự án** (từ Data, MobileNetV2/CBAM, CA-MS đến Grad-CAM/Demo) để không bị "mù mảng của bạn" khi giảng viên hỏi chéo lúc vấn đáp?

---

## Phần 1: Sơ đồ Luồng Thực thi & Phụ thuộc Công việc (Ngày 1 -> Ngày 14)

### 1.1. Sơ đồ Luồng Phụ thuộc Toàn Cục (Mermaid)

```mermaid
flowchart TD
    D1["Ngày 1 - D1: Cả 4 gói họp 30p khóa Contract chung (CLASS_NAMES, Tensor 224x224, Schema .pth)"]

    D1 --> P1_N2["Gói 01 (Ngày 2-3): Code roi_extractor, transforms, build_dataloaders (NEU-DET thô)"]
    D1 --> P2_N2["Gói 02 (Ngày 2-3): Code Model 1, Model 2, trainer.py (Test bằng Mock Tensor 2x3x224x224)"]
    D1 --> P3_N2["Gói 03 (Ngày 2-3): Code CoordinateAttention, Model 3, factory.py (Test shape & FLOPs)"]
    D1 --> P4_N2["Gói 04 (Ngày 2-3): Code metrics, gradcam, plots, khung Báo cáo (Test bằng Dummy .pth)"]

    P1_N2 --> G1["Ngày 4 - GATE 1 (D2): Gói 02 đợi Data NEU từ Gói 01 + factory.py từ Gói 03 -> Chạy thử 15 epochs"]
    P2_N2 --> G1
    P3_N2 --> G1

    G1 --> P4_N4["Ngày 4 (cuối ngày): Gói 04 đợi 1 file .pth mẫu từ Gói 02 để xác thực nạp weight & Grad-CAM"]
    G1 --> P1_N5["Gói 01 (Ngày 5-7): Trích ROI Severstal + X-SDD, xoay Reflect, sinh Stress Test, vẽ Hình 1 & 2"]
    G1 --> P2_N5["Gói 02 (Ngày 5-7): Chạy thăm dò seed 42 trên NEU gốc, hoàn thiện Chương 1-2"]
    G1 --> P3_N5["Gói 03 (Ngày 5-7): Thử nghiệm Model 3, đo thop, vẽ nháp Hình 3"]

    P1_N5 --> G2["Cuối Ngày 7 - GATE 2 (D3 Nút chặn cứng): Khóa vĩnh viễn manifests/ & stress_test/"]

    G2 --> P1_N8["Gói 01 (Ngày 8-9): Đợi trainer ổn định của Gói 02 -> Tự chạy Bảng 1 (Data Ablation A-D)"]
    G2 --> P2_N8["Gói 02 (Ngày 8-10): Đợi manifest khóa từ Gói 01 -> Chạy chính thức Model 1 & 2 (3 seeds = 6 .pth)"]
    G2 --> P3_N8["Gói 03 (Ngày 8-10): Đợi manifest khóa từ Gói 01 -> Chạy Model 3 (3 seeds = 3 .pth) & Bảng 3 Ablation"]
    P2_N5 --> P1_N8

    P1_N8 --> G3["Cuối Ngày 10 - GATE 3 (D4): Gom 9 .pth + Log JSON + Bảng 1 & Bảng 3 + Code chốt từ Gói 01/02/03"]
    P2_N8 --> G3
    P3_N8 --> G3
    P4_N4 --> G3

    G3 --> P4_N10["Gói 04 (Ngày 10-12): Xuất Bảng 2, Bảng 4, Hình 4-8 (300 DPI) & Đóng gói 2 file .ipynb độc lập"]
    P4_N10 --> G4["Ngày 12-13 - GATE 4 (D5): Gói 01, 02, 03 đợi 2 .ipynb & bản PDF gộp từ Gói 04 -> Test chéo Colab/Kaggle & Đổi vai vấn đáp"]
```

### 1.2. Sơ đồ Luồng Theo Trục Thời gian (Dễ Theo dõi Theo Từng Ngày)

```text
NGÀY 1 (Đồng bộ đầu vào - 30 phút)
  [Cả 4 gói] ──> Khóa CLASS_NAMES (0..5), input (B,3,224,224), schema .pth & link Kaggle Dataset

NGÀY 2 - 3 (CHẠY SONG SONG ĐỘC LẬP — KHÔNG AI PHẢI ĐỢI AI)
  ├── Gói 01: Code transforms (CLAHE 3 kênh + Reflect) & build_dataloaders trên NEU-DET
  ├── Gói 02: Code MobileNetV2, CBAM-MobileNetV2, trainer.py (test bằng tensor giả torch.randn)
  ├── Gói 03: Code CA-MS-MobileNetV2 & factory.py (test bằng tensor giả + đo thop FLOPs)
  └── Gói 04: Code metrics.py, gradcam.py, plots.py (test bằng model/weight giả) + dựng sườn PDF

NGÀY 4 — GATE 1 (ĐIỂM HỘI TỤ ĐẦU TIÊN)
  [Gói 01 (NEU loader)] + [Gói 03 (factory)] ──> Mở khóa cho [Gói 02] chạy thông 15 epochs
                                                      │
                                                      └──> Xuất 1 file .pth mẫu mở khóa cho [Gói 04] test Grad-CAM

NGÀY 5 - 7 (CHIA NHÁNH LÀM VIỆC SONG SONG)
  ├── Gói 01: Trích ROI Severstal + X-SDD, sinh Stress Test, vẽ Hình 1 & 2  ──┐
  ├── Gói 02: Tinh chỉnh Trainer trên NEU gốc + viết Chương 1 & 2             │
  ├── Gói 03: Tinh chỉnh Model 3 + vẽ Hình 3 + viết khung Mục 3.5            │
  └── Gói 04: Dựng sẵn 2 khung Notebook + viết trước khung Chương 4 & 5      │
                                                                             ▼
CUỐI NGÀY 7 — GATE 2 (NÚT CHẶN QUAN TRỌNG NHẤT: KHÓA DATA) <─────────────────┘
  [Gói 01] Khóa vĩnh viễn manifests/ (train, val, test_neu_clean, test_enriched) & stress_test/

NGÀY 8 - 10 (CHẠY THỰC NGHIỆM CHÍNH THỨC)
  ├── [Gói 01] (đợi trainer của Gói 02) ──> Chạy Bảng 1 (Data Ablation A->D) ──────────┐
  ├── [Gói 02] (đợi manifests của Gói 01) ──> Chạy Model 1 & 2 x 3 seeds (6 .pth) ─────┼──> GATE 3 (Ngày 10)
  └── [Gói 03] (đợi manifests của Gói 01) ──> Chạy Model 3 x 3 seeds + Bảng 3 ─────────┘
        (Gói 04 góp quota GPU Kaggle hỗ trợ chạy phụ 1-2 seeds nếu Gói 02/03 thiếu giờ)

NGÀY 10 - 12 (TỔNG HỢP XAI & ĐÓNG GÓI DEMO)
  [Gói 04] (đợi đủ 9 .pth + log JSON + Bảng 1 & 3 + code sạch của Gói 01/02/03)
     └──> Xuất Bảng 2, Bảng 4, Hình 4-8 (300 DPI) + Đóng gói 01_Train_Pipeline & 02_Demo_Upload_Inspect (.ipynb)

NGÀY 12 - 14 — GATE 4 (TEST CHÉO & PHÒNG THỦ TOÀN ĐỘI)
  [Gói 01, 02, 03] (đợi 2 .ipynb & PDF gộp của Gói 04)
     └──> Tải .ipynb + .pth up lên Kaggle/Colab trắng chạy test chéo -> Đọc phản biện chéo -> Diễn tập Đổi vai
```

### 1.3. Bảng 5 Điểm Đợi Bắt buộc (`Blocking Dependencies D1 -> D5`)

| Mã Điểm Đợi | Ai Phải Đợi Ai? | Đợi Đầu Ra Cụ Thể Nào? | Trong Lúc Chờ Thì Làm Gì (Không Ngồi Chơi)? | Hậu Quả Nếu Chạy Vượt Rào Trước Khi Mở Khóa |
| :--- | :--- | :--- | :--- | :--- |
| **D1** (Ngày 1) | Cả 4 gói đợi nhau | Chốt chung `CLASS_NAMES`, `build_dataloaders()`, `build_model()`, schema `.pth` | Đọc `01_TECHNICAL_DESIGN_AND_CONTRACT.md` (chỉ mất 30 phút họp) | Gắn nhầm thứ tự cột/nhãn, lúc ghép code ở Ngày 4 bị lệch index hoặc lỗi shape |
| **D2** (Ngày 4 - Gate 1) | **Gói 02** đợi Gói 01 & 03;<br>**Gói 04** đợi Gói 02 | `build_dataloaders` (NEU gốc) từ Gói 01 + `factory.py` từ Gói 03 -> Gói 02 xuất 1 `.pth` mẫu cho Gói 04 | Gói 02 & 03 tự test bằng `torch.randn(2, 3, 224, 224)`; Gói 04 test bằng checkpoint giả tự sinh | Chưa xác nhận được thông mạch End-to-End trước khi làm nặng |
| **D3** (Ngày 7 - Gate 2) | **Gói 02 & Gói 03** đợi **Gói 01**;<br>**Gói 01** đợi **Gói 02** | Gói 02 & 03 đợi Gói 01 khóa `manifests/` & `stress_test/`; Gói 01 đợi `trainer.py` chốt từ Gói 02 để chạy Bảng 1 | Gói 02/03 chạy thử trên NEU-DET thô & viết xong Chương 1, Chương 2, khung Mục 3.5 | Nếu Gói 02/03 chạy 3 seeds trước Gate 2 rồi Gói 01 sửa dữ liệu -> mất trắng toàn bộ kết quả cũ và đốt oan giờ GPU |
| **D4** (Ngày 10 - Gate 3) | **Gói 04** đợi **Gói 01, 02, 03** | Đủ 9 `.pth` chính thức + log JSON (Gói 02/03), kết quả Bảng 1 (Gói 01), Bảng 3 (Gói 03) và code sạch cuối cùng để nhúng vào `.ipynb` | Gói 04 hoàn thiện toàn bộ script `metrics.py`, `gradcam.py`, `plots.py` và hỗ trợ Gói 02/03 chạy phụ 1-2 seeds | Đưa nhầm file `.pth` thử nghiệm cũ vào `Confusion Matrix` và `02_Demo_Upload_Inspect.ipynb` gây lệch số liệu báo cáo |
| **D5** (Ngày 12 - Gate 4) | **Gói 01, 02, 03** đợi **Gói 04** | Bộ 2 file `.ipynb` tự chứa hoàn chỉnh và bản ghép `Bao_Cao_Do_An.pdf` nháp | Gói 01/02/03 hoàn tất phần viết chương của mình và chuẩn bị ảnh lỗi lạ để thử thách Demo | Không phát hiện ra lỗi thiếu thư viện/lỗi đường dẫn khi giảng viên tải `.ipynb` up lên môi trường sạch |

---

## Phần 2: Cơ chế Chữ T (`70% Mũi nhọn Sở trường + 30% Thấu hiểu Toàn Dự án`)

Để tránh tình trạng "mạnh ai nấy làm, xong việc mình thì không biết phần bạn viết gì", nhóm áp dụng mô hình **Thành viên chữ T**:
- **70% (Nét dọc):** Gói công việc bạn đăng ký là **mũi nhọn đóng góp chính** (bạn là người thiết kế sâu nhất và chịu trách nhiệm cuối cùng về chất lượng đầu ra gói đó).
- **30% (Thanh ngang):** Bắt buộc luân chuyển review, thực hành chạy thử và phản biện chéo 3 mảng còn lại để **cả 4 người đều hiểu rõ bản chất khoa học của toàn bộ đồ án**.

### 2.1. Vòng tròn Review Code & Chạy Thử Chéo (Không Merge PR Nếu Chưa Chạy Thử Phần Bạn)

Mọi Pull Request trước khi gộp từ nhánh `feat/*` vào `main` đều bắt buộc phải qua 1 người ở gói kế tiếp **pull code về chạy kiểm tra thực tế**:

```text
[Gói 01: Data] ──(Gói 02 review & chạy xuất ảnh)──> [Gói 02: Baseline/Trainer]
      ▲                                                        │
      │                                        (Gói 03 review CBAM & trainer.py)
(Gói 01 chạy test Grad-CAM & metrics)                          ▼
[Gói 04: Eval/Demo] <──(Gói 04 review CA-MS & factory)── [Gói 03: CA-MS-MobileNetV2]
```

- **Gói 02 kiểm tra Gói 01:** Tự chạy `transforms.py` trên máy/Colab mình để xem trực quan 3 kênh `[Gray | CLAHE | Bilateral+Sobel]` và kiểm tra tập `test_neu_clean.csv` không trùng ID với `train`.
- **Gói 03 kiểm tra Gói 02:** Đọc hiểu code `CBAM` và `trainer.py` (nắm chắc `AdamW`, `CosineAnnealingLR`, `Kaiming He` init) vì chính Gói 03 dùng lại `trainer.py` để train Model 3.
- **Gói 04 kiểm tra Gói 03:** Đọc hiểu chi tiết khối `CA_MS_InvertedResidual` và hàm `build_model()` (nắm chắc cơ chế `Channel-Split` và `X-Pool/Y-Pool`) vì Gói 04 là người viết lại code này vào `01_Train_Pipeline.ipynb` và `02_Demo_Upload_Inspect.ipynb`.
- **Gói 01 kiểm tra Gói 04:** Chạy thử `metrics.py` và `gradcam.py` trên 1 checkpoint mẫu để hiểu cách đo `Latency ms` và đọc bản đồ nhiệt của các lỗi mình đã tiền xử lý.

### 2.2. Điểm Chạm Thực hành Chéo (Ai Cũng Tự Tay Chạm Đủ Data -> Train -> Demo)

1. **Người làm Data (Gói 01)** không chỉ cắt ảnh xong rồi nghỉ: sang Ngày 8-9 phải **trực tiếp tự cấu hình và chạy huấn luyện 4 lượt** (Bảng 1) qua `trainer.py` để hiểu quá trình loss hội tụ và tác động của CLAHE lên mạng CNN.
2. **Người làm Đánh giá & Demo (Gói 04)** không chỉ ngồi đợi số liệu cuối kỳ: trong Ngày 8-10 trực tiếp dùng tài khoản GPU Kaggle của mình **chạy huấn luyện ít nhất 1-2 seeds chính thức** (phụ Gói 02/03), đồng thời tự tay ghép toàn bộ pipeline từ Data đến Model vào `01_Train_Pipeline.ipynb`.
3. **Hai người làm Mô hình (Gói 02 & Gói 03)** trực tiếp tham gia chạy `02_Demo_Upload_Inspect.ipynb` với các ảnh khuyết tật mới thu thập/nhiễu nặng ở Ngày 12 để tự kiểm chứng xem mô hình của mình nhìn vào đúng vết xước trên `Grad-CAM` hay bị lệch sang nền thép.

### 2.3. Cặp đôi Viết Chính & Đọc Phản biện Báo cáo (`Author + Internal Reviewer`)

Không để 1 người viết xong một chương rồi gửi thẳng lên bản cuối. Mỗi chương bắt buộc có **1 Người Viết Chính** (chủ sở hữu gói) và **1 Người Phản Biện Nội Bộ** (ở gói khác, có nhiệm vụ đọc kiểm tra tính dễ hiểu và đặt câu hỏi chỗ nào mơ hồ):

| Chương / Mục Báo cáo | Người Viết Chính (70%) | Người Đọc Phản biện Nội bộ (30%) | Mục tiêu Hiểu Chéo |
| :--- | :--- | :--- | :--- |
| **Chương 1 & Chương 2** (Lý thuyết CNN, MobileNetV2, CBAM) | **Gói 02** | **Gói 01** | Giúp người làm Data hiểu sâu cấu trúc CNN phía sau |
| **Chương 3 (Mục 3.1 - 3.3)** (Làm giàu Data, CLAHE 3 kênh, Stress Test) | **Gói 01** | **Gói 03** | Giúp người thiết kế Model hiểu rõ đặc tính 3 kênh đầu vào |
| **Chương 3 (Mục 3.4 - 3.5)** (Train from Scratch & Kiến trúc CA-MS) | **Gói 02 & Gói 03** | **Gói 04** | Giúp người Demo & tổng biên tập giải thích được thiết kế mạng |
| **Chương 4, Chương 5, Chương 6** (Thực nghiệm, Grad-CAM, Demo, Kết luận) | **Gói 04** (+ Gói 01 & 03) | **Gói 02 & Gói 03** | Đảm bảo người viết code model nắm chắc ý nghĩa từng biểu đồ |

### 2.4. Phiên "Giải phẫu Chéo 20 phút" & Diễn tập Đổi Vai Vấn Đáp (Ngày 13)

- **Tại mỗi Gate (Ngày 4, 7, 10):** Cả nhóm họp trực tuyến ngắn 20 phút để **người sở hữu Gate đó thuyết minh nhanh cho 3 người còn lại** (ví dụ: ở Gate 2, Gói 01 chiếu ảnh gốc -> 3 kênh CLAHE -> ảnh Stress Test giải thích vì sao phải dùng `BORDER_REFLECT_101`).
- **Tại buổi Diễn tập Vấn đáp Ngày 13 (Bài test Đổi Vai — Role-Swap Mock Viva):** Cố tình hỏi chéo trái sở trường để kiểm tra mức độ hiểu toàn dự án của cả 4 thành viên:
  - **Hỏi Gói 01** về kiến trúc `CA-MS-MobileNetV2` và lý do chọn Stage 4-6.
  - **Hỏi Gói 02** về cách giải thích bản đồ nhiệt `Grad-CAM`, `t-SNE` và quy trình đo Latency.
  - **Hỏi Gói 03** về cách ghép nhãn `Severstal + X-SDD` và quy trình chống Data Leakage.
  - **Hỏi Gói 04** về `Linear Bottleneck`, `CBAM` và lý do phải `Train from Scratch`.

---

## Phần 3: Kiến thức Toàn Dự án Tối thiểu Mọi Thành viên Phải Trả lời Được

Trước khi bước vào phòng bảo vệ/vấn đáp cuối kỳ, **cả 4 thành viên đều phải tự tin trả lời trôi chảy 4 câu hỏi xương sống sau**:

| Trụ cột Dự án | Câu hỏi Cốt lõi Mà Bất kỳ Thành viên Nào Cũng Phải Nắm |
| :--- | :--- |
| **1. Bài toán & Dữ liệu** | Vì sao phải ghép `NEU-DET + Severstal (4 lớp) + X-SDD (2 lớp)`? Vì sao ghép 3 kênh `[Gray | CLAHE | Bilateral+Sobel]` và xoay dùng `BORDER_REFLECT_101` chỉ trên tập Train? |
| **2. Mô hình Gốc & Tham chiếu** | Vì sao chọn `MobileNetV2` cho băng chuyền? `CBAM` hoạt động thế nào và tại sao `GAP` của CBAM lại làm mờ tọa độ vết xước dài? |
| **3. Mô hình Đề xuất `CA-MS`** | `Channel-Split 3x3 + 5x5` giúp gì cho `FLOPs`? `Coordinate Attention` giữ tọa độ `(X, Y)` ra sao và tại sao đặt ở **Stage 4-6** (`28x28`, `14x14`) chứ không phải Stage 7? |
| **4. Thực nghiệm & Kiểm chứng** | Vì sao `Train from Scratch` thay vì ImageNet? Chứng minh qua 4 bảng nào (Data Ablation, 3 Models, Vị trí lớp, Stress Test) và kiểm chứng lại qua `02_Demo_Upload_Inspect.ipynb` thế nào? |
