# Kế hoạch 14 Ngày, Phân công 4 Thành viên & Tiêu chuẩn Kiểm tra Cuối kỳ

[INFO] Tài liệu điều phối thực thi cho nhóm 4 thành viên có trình độ Python/PyTorch tương đương, áp dụng mô hình **Sở hữu Dọc (Vertical Ownership)**: mỗi thành viên chịu trách nhiệm trọn gói từ viết code module, chạy nhánh thực nghiệm của mình cho đến viết chương báo cáo tương ứng.

---

## 1. Phân công Công việc Chi tiết (4 Thành viên Ngang sức)

| Thành viên | Phân hệ Sở hữu Chính | Đầu việc Code & Thực nghiệm | Phần Báo cáo Khoa học Phụ trách |
| :--- | :--- | :--- | :--- |
| **TV1 (Data Owner)** | `src/datasets/` & `stress_generator.py` | - Tải và chuẩn hóa NEU-DET, trích ROI `224 x 224` từ Severstal RLE (4 lớp) và X-SDD (2 lớp).<br>- Xây pipeline chia tập `Train / Val / Test_NEU_Clean / Test_Enriched` chống data leakage.<br>- Cài đặt bộ tiền xử lý `3-Channel Fusion (Gray + CLAHE + Bilateral/Sobel)` và xoay góc `x` (`BORDER_REFLECT_101`).<br>- Sinh tập `Test_Conveyor_Stress` (Motion Blur + Specular Glare).<br>- Chạy thực nghiệm **Bảng 1 (Data Ablation)**. | **Chương 3 (Mục 3.1 - 3.3):** Mô tả bộ dữ liệu gốc, quy trình làm giàu đa nguồn, phương pháp tiền xử lý CLAHE 3 kênh, tăng cường xoay ảnh và bảng thống kê phân bố mẫu. |
| **TV2 (Baseline & Engine Owner)** | `mobilenet_v2_base.py`, `cbam_mobilenet_v2.py`, `src/engine/trainer.py` | - Cài đặt **Model 1 (`MobileNetV2`)** from scratch (Kaiming He).<br>- Cài đặt **Model 2 (`CBAM-MobileNetV2`)** tham chiếu theo tài liệu công nghiệp.<br>- Xây dựng bộ `trainer.py` dùng chung (AdamW, Warmup + Cosine Annealing, Early Stopping, lưu checkpoint đúng schema `.pth`).<br>- Chạy huấn luyện đủ 3 seeds (`42, 123, 2026`) cho Model 1 & Model 2 trên dữ liệu gốc và dữ liệu làm giàu. | **Chương 1 & Chương 2 + Chương 3 (Mục 3.4):** Đặt vấn đề QC băng chuyền, tổng quan lý thuyết CNN, Inverted Residual, cơ chế SE/CBAM và thiết lập siêu tham số huấn luyện. |
| **TV3 (Proposed Model Owner)** | `coordinate_attention.py`, `ca_ms_mobilenet_v2.py`, `factory.py` | - Cài đặt khối **Coordinate Attention (CA)** và khối **Channel-Split Multi-Scale DWConv (`3 x 3` + `5 x 5`)**.<br>- Lắp ráp **Model 3 (`CA-MS-MobileNetV2`)** vào Stage 4-6 và xuất factory chung.<br>- Chạy huấn luyện đủ 3 seeds cho Model 3.<br>- Chủ trì toàn bộ thí nghiệm **Bảng 3 (Ablation Study)**: tách `+MS-DW`, `+CA`, và đối chứng **vị trí đặt lớp** (`Stage 7` vs `Stage 2-7` vs `Stage 4-6`). | **Chương 3 (Mục 3.5) & Chương 4 (Mục 4.3):** Phân tích nhược điểm GAP của CBAM, chứng minh toán học & kiến trúc `CA-MS-MobileNetV2`, lập luận lựa chọn vị trí lớp Stage 4-6 và phân tích Ablation Study. |
| **TV4 (Eval, Explainability & Demo Owner)** | `src/evaluation/` & `notebooks/` | - Cài đặt `metrics.py` (Accuracy, Macro-F1, Precision/Recall từng lớp, Params, FLOPs bằng `thop`, Latency `ms/image` CPU/GPU).<br>- Cài đặt `gradcam.py` (trích bản đồ nhiệt so sánh 3 mô hình trên cùng ảnh lỗi) và `t-SNE` cụm đặc trưng.<br>- Sinh **8 biểu đồ chuẩn** cho báo cáo và chạy **Bảng 2 + Bảng 4 (Stress Test)**.<br>- Đóng gói **2 file `.ipynb` độc lập 100%** (`01_Train_Pipeline.ipynb` và `02_Demo_Upload_Inspect.ipynb`). | **Chương 4 (Mục 4.1, 4.2, 4.4) & Chương 5:** Trình bày kết quả đối chiếu 3 mô hình, phân tích Confusion Matrix & Grad-CAM, đánh giá độ bền băng chuyền, kết luận & hướng phát triển; biên tập thống nhất toàn bộ báo cáo. |

---

## 2. Lịch trình Thực thi 14 Ngày & 4 Cổng Kiểm soát (Milestone Gates)

### Tuần 1: Xây nền, Khóa Hợp đồng & Chạy Pipeline Khép kín

- **Ngày 1 (Khởi động & Khóa Contract):**
  - Cả nhóm đọc kỹ `01_TECHNICAL_DESIGN_AND_CONTRACT.md`, tạo repo Git, phân quyền 4 nhánh `feat/*`.
  - TV1 tạo tài khoản/dataset Kaggle gồm `NEU-DET`, `Severstal`, `X-SDD`.
- **Ngày 2 - Ngày 3 (Code Song song Độc lập):**
  - TV1: Code `roi_extractor.py`, `transforms.py`, `steel_dataset.py` + kiểm tra ảnh xuất ra bằng mắt (không lỗi viền đen, không vỡ nhãn).
  - TV2: Code `mobilenet_v2_base.py`, `cbam_mobilenet_v2.py`, `trainer.py` (test chạy với tensor giả `(2, 3, 224, 224)`).
  - TV3: Code `coordinate_attention.py`, `ca_ms_mobilenet_v2.py`, `factory.py` (test kích thước tensor qua từng Stage 1-7 và đếm Params/FLOPs).
  - TV4: Code khung `metrics.py`, `gradcam.py`, `plots.py` (test chạy với model giả và checkpoint mẫu) + dựng sẵn khung LaTeX/Word cho Báo cáo.
- **Ngày 4 — GATE 1 (Tích hợp Lần 1 trên Dữ liệu NEU-DET Thuần):**
  - Merge 4 nhánh vào nhánh tích hợp; test `build_dataloaders()` nối thẳng vào `build_model()` và `run_experiment()`.
  - Chạy nhanh 15 epochs kiểm tra loss giảm đều, không lỗi shape, checkpoint lưu đúng schema.
- **Ngày 5 - Ngày 6 (Chạy Baseline & Hoàn tất Làm giàu Dữ liệu):**
  - TV1 hoàn tất trích ROI Severstal + X-SDD, khóa cứng `manifests/` (`train.csv`, `val.csv`, `test_neu_clean.csv`, `test_enriched.csv`) và tạo `Test_Conveyor_Stress`.
  - TV2 hoàn tất chạy Model 1 & Model 2 (seed 42) trên `NEU-DET thuần` để có mốc đối chiếu trước làm giàu.
  - TV3 chạy thử nghiệm Model 3 (seed 42) và tinh chỉnh nếu loss không hội tụ mượt.
- **Ngày 7 — GATE 2 (Chốt Bộ Dữ liệu Chuẩn & Sơ kết Tuần 1):**
  - Khóa vĩnh viễn toàn bộ tập `manifests/` và `stress_test/`. Mọi thí nghiệm từ Ngày 8 trở đi chỉ dùng đúng bộ dữ liệu đã khóa này.
  - TV1 bàn giao xong phần viết nháp Chương 3 (Dữ liệu).

### Tuần 2: Thực nghiệm Toàn diện, Đóng gói Demo & Hoàn thiện Báo cáo

- **Ngày 8 - Ngày 9 (Đợt Chạy Thí nghiệm Chính thức — 3 Random Seeds):**
  - TV1 chạy Data Ablation (Bảng 1: `NEU gốc` vs `NEU + Severstal/X-SDD` vs `+ CLAHE 3 kênh + Xoay góc x`).
  - TV2 chạy đủ 3 seeds (`42, 123, 2026`) cho Model 1 và Model 2 trên dữ liệu làm giàu.
  - TV3 chạy đủ 3 seeds cho Model 3 + chạy loạt biến thể **Ablation Study** (Bảng 3: tách `+MS-DW`, `+CA`, và vị trí đặt lớp `Stage 7`, `Stage 2-7`, `Stage 4-6`).
- **Ngày 10 — GATE 3 (Đóng băng Kết quả Thực nghiệm):**
  - TV4 thu thập toàn bộ `.pth` và log JSON từ TV1/TV2/TV3, chạy đánh giá đồng bộ trên `Clean Test` và `Stress Test` (Bảng 2 & Bảng 4).
  - Xuất đồng loạt **8 biểu đồ phân tích** độ phân giải `300 DPI`.
- **Ngày 11 - Ngày 12 (Đóng gói 2 Notebook Nộp & Kiểm thử Tải về / Up lên lại):**
  - TV4 đóng gói `01_Train_Pipeline.ipynb` và `02_Demo_Upload_Inspect.ipynb` hoàn toàn tự chứa (không phụ thuộc file `.py` rời bên ngoài, hoặc tải trực tiếp code sạch trong notebook).
  - **Bài test bắt buộc (TV2 & TV3 thực hiện chéo):** Tải 2 file `.ipynb` và trọng số `.pth` về máy tính, sau đó upload lên một phiên Kaggle/Colab hoàn toàn mới không có dữ liệu cũ, bấm `Run All` để xác minh chạy mượt từ đầu đến cuối không lỗi `ImportError` hay `FileNotFoundError`.
  - Toàn nhóm hoàn thiện phần viết các chương báo cáo.
- **Ngày 13 — GATE 4 (Rà soát Báo cáo & Diễn tập Vấn đáp):**
  - TV4 biên tập hợp nhất báo cáo (đồng bộ số liệu giữa bảng và biểu đồ, kiểm tra trích dẫn tài liệu tham khảo).
  - Cả nhóm họp chạy thử buổi Demo giả lập và hỏi đáp chéo 5 câu phản biện kỹ thuật.
- **Ngày 14 (Dự phòng & Nộp bài):**
  - Xử lý nốt lỗi trình bày/định dạng (nếu có), xuất PDF báo cáo, nén gói nộp gồm: `Bao_Cao_Do_An.pdf`, `01_Train_Pipeline.ipynb`, `02_Demo_Upload_Inspect.ipynb`, và thư mục trọng số `checkpoints/*.pth`.

---

## 3. Ma trận 4 Bảng Thí nghiệm & 8 Biểu đồ Bắt buộc

### 3.1. Bốn Bảng Số liệu Khoa học Bắt buộc trong Báo cáo

1. **Bảng 1 — Đánh giá Đóng góp Dữ liệu (Chạy trên cùng Model 1 `MobileNetV2`):**
   - `Cấu hình A`: NEU-DET gốc (1,800 ảnh, ảnh xám 3 kênh, không xoay).
   - `Cấu hình B`: NEU-DET + Xoay góc `x` (`BORDER_REFLECT_101`).
   - `Cấu hình C`: NEU + Severstal + X-SDD (làm giàu đa nguồn + xoay góc `x`).
   - `Cấu hình D`: Cấu hình C + Biểu diễn 3 kênh `[Gray, CLAHE, Bilateral+Sobel]` (chỉ số tăng dần chứng minh rõ từng bước đóng góp dữ liệu).

2. **Bảng 2 — So sánh Chính thức Chuỗi 3 Mô hình (Mean +/- Std qua 3 seeds trên Dữ liệu Hoàn chỉnh):**
   - Cột: `Model` | `Params (M)` | `FLOPs (G)` | `Kích thước (.pth MB)` | `Latency GPU (ms)` | `Latency CPU (ms)` | `Accuracy (%)` | `Macro-F1 (%)`.
   - Các dòng: `MobileNetV2 (Gốc)` -> `CBAM-MobileNetV2 (Tham chiếu)` -> `CA-MS-MobileNetV2 (Đề xuất)`.

3. **Bảng 3 — Nghiên cứu Cắt bỏ & Điều chỉnh Vị trí Lớp (`Ablation Study`):**
   - `MobileNetV2` (Baseline).
   - `+ MS-DW (3x3 + 5x5 chia kênh)` (không Attention).
   - `+ Coordinate Attention (CA)` (không MS-DW).
   - `CA-MS-MobileNetV2` đặt tại **Stage 7** (`7 x 7`) — chứng minh đặt quá sâu mất phân giải không gian.
   - `CA-MS-MobileNetV2` đặt tại **Stage 2–7** (toàn bộ) — chứng minh đặt ở tầng nông tốn chi phí, nhiễu chi tiết nền.
   - `CA-MS-MobileNetV2` đặt tại **Stage 4–6** (`28 x 28` & `14 x 14`) — cấu hình tối ưu nhất.

4. **Bảng 4 — Kiểm thử Độ bền Băng chuyền (`Conveyor Stress Test`):**
   - So sánh `Accuracy / Macro-F1` của cả 3 mô hình trên `Test_NEU_Clean`, `Test_Stress_MotionBlur` và `Test_Stress_Glare` -> chứng minh độ sụt giảm hiệu năng của `CA-MS-MobileNetV2` thấp nhất.

### 3.2. Danh mục 8 Biểu đồ Phân tích Kết quả (Độ phân giải 300 DPI)

1. **Hình 1 — Phân bố số lượng mẫu 6 lớp theo nguồn dữ liệu (`Grouped Bar Chart`):** Trước và sau làm giàu `NEU + Severstal + X-SDD + Augmentation`.
2. **Hình 2 — Minh họa trực quan Pipeline Tiền xử lý (`Image Grid`):** Ảnh gốc -> C0 Gray -> C1 CLAHE -> C2 Sobel -> Ảnh xoay góc `x` dùng Reflect Padding (đối chiếu với lỗi viền đen nếu không dùng Reflect).
3. **Hình 3 — Sơ đồ Kiến trúc Chi tiết `CA_MS_InvertedResidual`:** Hình vẽ khối kỹ thuật thể hiện chia kênh `C/2` và phân rã `X-Pool / Y-Pool` của Coordinate Attention.
4. **Hình 4 — Đường cong Hội tụ Huấn luyện (`Training & Validation Loss/Macro-F1 Curves`):** Vẽ chung 3 mô hình trên cùng trục tọa độ (kèm dải mờ `+/- Std` của 3 seeds) để chứng minh tốc độ hội tụ và không overfitting.
5. **Hình 5 — Ma trận Nhầm lẫn Chuẩn hóa (`Normalized Confusion Matrix`):** Đặt cạnh nhau của Model 1 và Model 3 trên tập Test, khoanh rõ các cặp hay nhầm lẫn trước đây (`Crazing` vs `Rolled-in Scale`, `Scratches` vs `Inclusion`) đã giảm tỷ lệ nhầm ra sao.
6. **Hình 6 — Bản đồ Nhiệt Giải thích `Grad-CAM` (`Visual Attention Comparison`):** Lấy 4 ảnh đại diện (`Scratches`, `Crazing`, `Pitted Surface`, `Patches`) đặt 4 cột `[Ảnh gốc | MobileNetV2 | CBAM-MobileNetV2 | CA-MS-MobileNetV2]`. Cho thấy rõ `CA-MS` ôm sát dọc theo toàn bộ chiều dài vết xước thay vì chỉ chấm một điểm giữa ảnh.
7. **Hình 7 — Biểu đồ Giảm chiều Đặc trưng `t-SNE` (Tầng trước Classifier `1280-D`):** Đối chiếu cụm phân tách 6 lớp của Model 1 (còn giao thoa) vs Model 3 (tách cụm rõ rệt).
8. **Hình 8 — Biểu đồ Đánh đổi Hiệu năng & Độ phức tạp (`Accuracy vs FLOPs / Latency Scatter Plot`) & Độ bền Stress Test:** Khẳng định mô hình nằm ở góc tối ưu ("Chính xác cao nhất - Chi phí nhẹ tương đương").

---

## 4. Hình thức Kiểm tra, Rubric Chấm điểm & Kịch bản Vấn đáp

### 4.1. Hình thức Kiểm tra & Quy cách File Nộp
- **Nộp sản phẩm:** Báo cáo PDF hoàn chỉnh + `01_Train_Pipeline.ipynb` + `02_Demo_Upload_Inspect.ipynb` + bộ trọng số `.pth`.
- **Kiểm tra chất lượng trực tiếp (Live Demo):** Giảng viên (hoặc nhóm tự thao tác trên máy chiếu) tải notebook demo lên Colab/Jupyter, upload file `.pth` đã lưu và đưa vào ảnh bề mặt kim loại bất kỳ (gồm cả ảnh sạch và ảnh có nhiễu/chói sáng). Notebook phải xuất ra trong 1 lần chạy:
  1. Bảng xác suất Top-3 nhãn dự đoán và nhãn kết luận.
  2. Ảnh trực quan **Grad-CAM** chỉ rõ mô hình đang nhìn vào vùng khuyết tật nào trên ảnh vừa upload.
  3. Thời gian suy luận trung bình (`ms/image` và ước lượng `FPS` trên băng chuyền).
  4. Tùy chọn chạy đánh giá nhanh lại trên một thư mục ảnh test để tái hiện `Accuracy`, `Macro-F1` và `Confusion Matrix`.

### 4.2. Đối chiếu Tiêu chí Đánh giá Môn học

| Tiêu chí Môn học Yêu cầu | Cách Dự án Đáp ứng Trọn vẹn | Bằng chứng Kiểm chứng |
| :--- | :--- | :--- |
| **Vận dụng kiến thức họ CNN** | Phân tích Depthwise Separable Conv, Inverted Residual, Linear Bottleneck, Channel/Spatial/Coordinate Attention, Initialization, Regularization, Cosine LR | Chương 2 & Chương 3 + Code sạch có chú thích công thức |
| **Bài toán có tính mới / thực tiễn** | QC tốc độ cao trên băng chuyền thép cán nóng (yêu cầu độ trễ ms + chịu mờ chuyển động & lóa sáng) | Thiết lập bài toán, đo FPS & Stress Test |
| **Chuỗi 3 mô hình (Gốc -> Cải tiến -> Đề xuất)** | `MobileNetV2` -> `CBAM-MobileNetV2` -> `CA-MS-MobileNetV2` (Channel-Split MS-DW + CA tại Stage 4-6) | Bảng 2 & Bảng 3 (Ablation Study + Vị trí lớp) |
| **Đóng góp về Dữ liệu** | Ghép đa nguồn (`NEU + Severstal + X-SDD`), tiền xử lý 3 kênh CLAHE/Sobel, xoay góc `x` chống viền đen & chống data leakage | Bảng 1 (Data Ablation) + Hình 1 & Hình 2 |
| **Chất lượng qua Biểu đồ & Demo tải về/up lại** | 8 biểu đồ 300 DPI + 2 Notebook độc lập chạy lại được trên môi trường sạch từ file `.pth` | Bài test chéo upload notebook trắng trên Colab/Kaggle |

### 4.3. Kịch bản Phòng thủ 5 Câu hỏi Phản biện Khó của Giảng viên

1. **Câu hỏi 1:** *"Tại sao các em không dùng Pretrained ImageNet để đạt 99% luôn, mà lại Train from Scratch ra kết quả thấp hơn (~93-95%)?"*
   - **Trả lời:** Vì mục tiêu khoa học của đồ án là kiểm chứng hiệu quả thực sự của việc cải tiến kiến trúc (`CBAM` và `CA-MS`). Trên NEU-DET, trọng số ImageNet làm bão hòa cả 3 mô hình ở mức ~99% (chênh lệch dưới 0.3% là nhiễu ngẫu nhiên). Train from Scratch với cùng bộ khởi tạo Kaiming He loại bỏ thiên vị trọng số có sẵn, phản ánh đúng năng lực trích xuất đặc trưng của từng kiến trúc mới; đồng thời tập dữ liệu làm giàu 3 kênh `[Gray, CLAHE, Sobel]` cũng khác phân bố ảnh tự nhiên RGB của ImageNet.
2. **Câu hỏi 2:** *"Khi thêm nhánh tích chập `5 x 5` song song với `3 x 3`, mô hình có bị nặng lên và mất tính siêu nhẹ của MobileNetV2 không?"*
   - **Trả lời:** Nhóm áp dụng kỹ thuật **chia đôi kênh (`Channel-Split C/2 + C/2`)** trước hai nhánh `DWConv 3 x 3` và `5 x 5` thay vì chạy đúp trên toàn bộ số kênh. Nhờ vậy, phần nhánh `3 x 3` giảm một nửa chi phí, bù đắp cho nhánh `5 x 5`, giúp tổng FLOPs chỉ tăng không đáng kể (~5-8%) và file `.pth` vẫn dưới 10 MB, giữ tốc độ suy luận mili-giây.
3. **Câu hỏi 3:** *"Tại sao đặt Coordinate Attention và Multi-Scale ở Stage 4–6 mà không đặt ở toàn bộ các Stage hoặc ở Stage 7 cuối cùng?"*
   - **Trả lời:** Nhóm đã thực nghiệm đối chứng tại Bảng 3 (Ablation Study): đặt ở các tầng nông Stage 1-3 (`112 x 112`, `56 x 56`) tốn chi phí tính toán lớn trên feature map rộng nhưng đặc trưng còn thô, dễ chú ý vào nhiễu hạt nền thép; đặt dồn ở Stage 7 (`7 x 7`) thì bản đồ không gian đã bị nén quá nhỏ, Coordinate Attention không còn đủ độ phân giải tọa độ `(X, Y)` để định hướng vết xước dài. Stage 4-6 (`28 x 28` và `14 x 14`) là điểm cân bằng tối ưu giữa ngữ nghĩa và tọa độ không gian.
4. **Câu hỏi 4:** *"Làm sao chứng minh khi ghép thêm dữ liệu Severstal, X-SDD và xoay ảnh không bị rò rỉ dữ liệu (Data Leakage) giữa Train và Test?"*
   - **Trả lời:** Quy trình chia tập của nhóm khóa cứng tập `Test_NEU_Clean` (360 ảnh gốc), `Test_Enriched` và `Val` ngay trên danh sách ảnh nguyên bản trước khi chạy bất kỳ phép xoay góc `x` hay lật ảnh nào. Mọi biến thể xoay/lật của một ảnh gốc chỉ tồn tại duy nhất trong tập `Train`. Tập Test giữ nguyên bản gốc không augment.
5. **Câu hỏi 5:** *"Áp dụng CLAHE lên ảnh bề mặt rỗ (Pitted Surface) thường làm tăng nhiễu hạt nền, nhóm xử lý thế nào?"*
   - **Trả lời:** Nhóm không thay thế hoàn toàn ảnh gốc bằng CLAHE (hay nhân bản `[CLAHE, CLAHE, CLAHE]`), mà giữ nguyên ảnh xám gốc chuẩn hóa ở **Kênh 0**, đặt CLAHE ở **Kênh 1** và biên Sobel đã lọc nhiễu Bilateral ở **Kênh 2**. Mạng CNN tự học trọng số kết hợp thông tin sắc độ nền (từ Kênh 0) và tương phản vết nứt mờ (từ Kênh 1-2), điều này được chứng minh tăng điểm ở Bảng 1 (Data Ablation).

---

## 5. Đề cương Chi tiết Bản Báo cáo Khoa học (6 Chương Chuẩn)

- **Trang bìa, Lời cảm ơn, Mục lục, Danh mục Hình ảnh & Bảng biểu, Tóm tắt (Abstract).**
- **Chương 1. Giới thiệu Đề tài:** Bối cảnh QC công nghiệp -> Khó khăn của khuyết tật vi mô kim loại -> Lý do chọn họ mạng nhẹ MobileNet -> Tóm tắt đóng góp Dữ liệu & Mô hình của nhóm.
- **Chương 2. Cơ sở Lý thuyết & Nghiên cứu Liên quan:** Mạng CNN & Depthwise Separable Conv -> Kiến trúc `MobileNetV2` (Inverted Residual & Linear Bottleneck) -> Cơ chế chú ý `SE` và `CBAM` (điểm mạnh và hạn chế mất tọa độ không gian của GAP) -> Các nghiên cứu liên quan trên NEU-DET / Severstal.
- **Chương 3. Phương pháp Đề xuất:**
  - *3.1 - 3.3 (TV1):* Bộ dữ liệu NEU-DET, quy trình trích ROI Severstal & lọc X-SDD, kiến trúc tiền xử lý 3 kênh `[Gray, CLAHE, Bilateral+Sobel]`, xoay góc `x` dùng `BORDER_REFLECT_101` và thiết kế tập `Stress Test`.
  - *3.4 (TV2):* Quy chuẩn huấn luyện công bằng (Train from Scratch, Loss, AdamW, Cosine Annealing, 3 Seeds).
  - *3.5 (TV3):* Thiết kế chi tiết `CA-MS-MobileNetV2` (Sơ đồ khối, công thức Channel-Split `3x3 + 5x5`, công thức Coordinate Attention, lập luận chọn vị trí Stage 4-6).
- **Chương 4. Thực nghiệm & Phân tích Kết quả (TV4 chủ trì, TV1/TV2/TV3 cung cấp phân tích phần mình):**
  - Môi trường phần cứng/phần mềm & chỉ số đánh giá.
  - Phân tích **Bảng 1** (Data Ablation) + **Hình 1, Hình 2**.
  - Phân tích **Bảng 2** (Đối chiếu 3 mô hình: Accuracy, Macro-F1, Params, FLOPs, Latency) + **Hình 4, Hình 5**.
  - Phân tích **Bảng 3** (Ablation thành phần & vị trí lớp Stage 4-6 vs Stage 7 vs Stage 2-7).
  - Phân tích trực quan **Grad-CAM** (**Hình 6**), **t-SNE** (**Hình 7**) và kiểm thử độ bền **Stress Test** (**Bảng 4, Hình 8**).
- **Chương 5. Hệ thống Demo & Kiểm thử Chất lượng Tái lập:** Mô tả luồng hoạt động của `01_Train_Pipeline.ipynb` và `02_Demo_Upload_Inspect.ipynb`, hướng dẫn tải về/up lại kiểm thử trên ảnh thực tế.
- **Chương 6. Kết luận & Hướng Phát triển:** Tổng kết kết quả đạt được, nhìn nhận trung thực các giới hạn còn tồn tại (ví dụ: giới hạn với ảnh đa nhãn phức tạp hoặc triển khai lượng tử hóa INT8 trên thiết bị biên thực tế Jetson/Raspberry Pi).
- **Tài liệu Tham khảo (IEEE format):** Trích dẫn tối thiểu 8–10 bài báo chuẩn (MobileNetV2 - Sandler et al. 2018; CBAM - Woo et al. 2018; Coordinate Attention - Hou et al. 2021; NEU-DET - Song & Yan 2013; X-SDD - Feng et al. 2021; các bài báo CBAM-MobileNetV2 trên khuyết tật thép).
