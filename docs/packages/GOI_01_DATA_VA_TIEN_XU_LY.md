# GÓI 01: Kỹ thuật Dữ liệu, Làm giàu Đa nguồn & Tiền xử lý CLAHE 3 Kênh

[INFO] Đây là bản kế hoạch tự chứa dành riêng cho thành viên chọn **Gói 01**. Bạn chịu trách nhiệm trọn gói từ khâu lọc dữ liệu 3 nguồn, thiết kế pipeline tiền xử lý 3 kênh, tăng cường xoay góc không rò rỉ dữ liệu, chạy thí nghiệm **Bảng 1** đến viết phần dữ liệu trong **Chương 3** của báo cáo.

---

## 1. Hồ sơ Gói & Chân dung Phù hợp

- **Ai nên chọn gói này:** Thành viên thích làm việc với xử lý ảnh (`OpenCV`, `NumPy`, `Pandas`), có tư duy cẩn trọng về tính sạch của dữ liệu (tránh Data Leakage, kiểm tra ảnh lỗi bằng mắt) và muốn giải quyết dứt điểm phần lớn công việc ngay trong **Tuần 1**.
- **Mức sử dụng GPU Kaggle:** Thấp - Trung bình (~4 - 6 giờ cho 4 cấu hình của **Bảng 1** trên Model 1).
- **Nhịp độ công việc:** Cao điểm tập trung vào **Ngày 1 - Ngày 7** (vì cả nhóm cần dữ liệu khóa cứng của bạn ở Gate 2). Sang Tuần 2 khá nhẹ, chỉ rà soát số liệu và hỗ trợ diễn tập.
- **Đầu ra cốt lõi:** Bộ `manifests/` khóa cứng không rò rỉ dữ liệu + bộ `Test_Conveyor_Stress` + **Bảng 1** + **Hình 1, Hình 2** + **Chương 3 (Mục 3.1 - 3.3)**.

---

## 2. Phạm vi Sở hữu Mã nguồn & Nhánh Git

- **Nhánh Git làm việc:** `feat/data-pipeline` (chỉ chỉnh sửa các tệp trong phạm vi bên dưới, tuyệt đối không sửa file model của Gói 02/03 để tránh xung đột merge).
- **Danh sách tệp bạn sở hữu (~250 - 350 dòng code sạch):**
  - `src/datasets/roi_extractor.py`: Giải mã RLE mask Severstal, lọc ảnh X-SDD, chuẩn hóa kích thước `224 x 224` và chia manifest chống Data Leakage.
  - `src/datasets/transforms.py`: Biến đổi 3 kênh `[Gray | CLAHE | Bilateral+Sobel]`, biến đổi baseline đối chứng (`gray_3ch`, `clahe_3ch`) và xoay góc `x` đệm phản chiếu gương `BORDER_REFLECT_101`.
  - `src/datasets/steel_dataset.py`: Lớp PyTorch `Dataset` và hàm `build_dataloaders(...)` xuất cho toàn nhóm sử dụng.
  - `src/engine/stress_generator.py`: Sinh cố định 2 phiên bản kiểm thử băng chuyền (`Motion Blur` và `Specular Glare`) từ `Test_NEU_Clean`.
  - Thư mục đầu ra dữ liệu: `data/processed/manifests/` (`train_raw.csv`, `train_aug.csv`, `val.csv`, `test_neu_clean.csv`, `test_enriched.csv`) và `data/stress_test/`.

---

## 3. Đặc tả Kỹ thuật & Hợp đồng Input/Output Riêng của Gói 01

### 3.1. Bảng Ánh xạ Nhãn Cố định (`CLASS_NAMES`)

Mọi script trong toàn dự án phải giữ nguyên thứ tự index `0..5` sau (sắp xếp theo alphabet):

```python
CLASS_NAMES = [
    "crazing",          # 0 - Nứt mạng nhện
    "inclusion",        # 1 - Tạp chất lẫn xỉ
    "patches",          # 2 - Mảng bám bề mặt
    "pitted_surface",   # 3 - Rỗ bề mặt
    "rolled-in_scale",  # 4 - Vảy cán ép
    "scratches",        # 5 - Vết xước dài
]
CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASS_NAMES)}
```

### 3.2. Quy tắc Thu thập & Làm giàu Đa nguồn (Tránh Bẫy Lệch Nhãn)

| Nguồn | Mục tiêu Số mẫu Gốc | Quy tắc Ánh xạ Nhãn | Quy tắc Trích xuất ROI `224 x 224` |
| :--- | :--- | :--- | :--- |
| **NEU-DET** | 1,800 ảnh (300/lớp) | Toàn bộ 6 lớp (`0..5`) | Ảnh gốc `200 x 200` -> `cv2.resize(..., (224, 224), interpolation=cv2.INTER_LINEAR)` |
| **Severstal Steel** | ~600 - 800 ROI (~150-200/lớp cho 4 lớp) | `Class 1 -> pitted_surface`<br>`Class 2 -> crazing`<br>`Class 3 -> scratches`<br>`Class 4 -> patches` | Giải mã `EncodedPixels` (RLE) từ `train.csv` của Severstal -> **Chỉ lấy ảnh đơn nhãn** (loại ảnh có >1 lớp lỗi để tránh nhiễu nhãn đa mục tiêu) -> Tìm connected components có diện tích `>= 256 px` (tối thiểu `16 x 16`) -> Crop cửa sổ vuông tối thiểu `224 x 224` quanh tâm bounding box (nếu chạm biên thì pad bằng `cv2.BORDER_REFLECT_101`), sau đó resize về `224 x 224` |
| **X-SDD** | ~300 - 400 ảnh (~150-200/lớp cho 2 lớp) | `Slag Inclusion -> inclusion`<br>`Plate System Oxide Scale -> rolled-in_scale` | Đọc ảnh thang xám -> Pad gương thành hình vuông nếu lệch tỷ lệ -> Resize về `224 x 224` |

### 3.3. Trình tự Chia tập Chống Rò rỉ Dữ liệu (Zero Data Leakage Protocol)

**Bắt buộc thực hiện đúng thứ tự 5 bước sau trong `roi_extractor.py`:**
1. **Khóa `Test_NEU_Clean`:** Chia phân tầng (`Stratified`) lấy đúng **20% NEU-DET = 360 ảnh (60 ảnh/lớp)** với `random_state=42`. Tuyệt đối không động vào tập này khi augment.
2. **Khóa `Test_Enriched`:** Chia phân tầng lấy **20% từ tập ROI Severstal + X-SDD** (~200 ảnh).
3. **Chia `Train_Raw` / `Val`:** Số ảnh gốc còn lại của 3 nguồn (~2,200 - 2,400 ảnh) chia **85% `Train_Raw` / 15% `Val`** (phân tầng theo cặp `class_id` + `source`).
4. **Xoay góc `x` chỉ trên `Train_Raw`:**
   - Góc xoay chuẩn: `angles = [-30, -15, +15, +30, 90, 180, 270]` kèm `FlipH` và `FlipV`.
   - Dùng `cv2.warpAffine(..., borderMode=cv2.BORDER_REFLECT_101)` — **CẤM tuyệt đối** đệm viền đen `zeros` ở 4 góc xoay vì CNN sẽ học nhầm tam giác đen làm vết nứt.
   - Đảm bảo mọi phiên bản xoay của cùng 1 ảnh gốc chỉ nằm trong `Train`, không bao giờ xuất hiện ở `Val` hay `Test`.
5. **Sinh cố định `Test_Conveyor_Stress` (trong `stress_generator.py`):** Từ 360 ảnh `Test_NEU_Clean`, sinh và lưu ra đĩa 2 thư mục test nhiễu băng chuyền dùng `seed=42`:
   - `Test_Stress_MotionBlur`: Kernel làm mờ chuyển động ngang (`length = 7 px` và `11 px`).
   - `Test_Stress_Glare`: Mặt nạ đốm sáng phản quang 2D Gaussian cộng tính (`amplitude = 0.35`, `sigma = 45 px`).

### 3.4. Công thức Biểu diễn 3 Kênh Đầu vào (`3-Channel Domain Feature Fusion`)

Để giải quyết nhược điểm của CLAHE đơn kênh (khuếch đại nhiễu hạt ở `pitted_surface` và làm mất sắc độ nền tối ở `patches`), từ ảnh xám `gray` (`uint8`, `224 x 224`) tạo tensor 3 kênh theo thứ tự:

```text
Kênh 0 (C0 - Intensity):      gray gốc (bảo toàn mức xám nền)
Kênh 1 (C1 - Local Contrast): cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
Kênh 2 (C2 - Edge Structure):
    blur = cv2.bilateralFilter(gray, d=5, sigmaColor=35, sigmaSpace=35)
    gx   = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    gy   = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
    mag  = np.clip(cv2.magnitude(gx, gy), 0, 255).astype(np.uint8)
```

- Tính `mean = [m0, m1, m2]` và `std = [s0, s1, s2]` **chỉ trên tập `Train`** và trả ra qua `norm_stats` để cả nhóm chuẩn hóa đồng nhất.

### 3.5. Chữ ký Hàm Phải Bàn giao (`src/datasets/steel_dataset.py`)

```python
def build_dataloaders(
    manifest_dir: str,
    batch_size: int = 32,
    num_workers: int = 2,
    input_mode: str = "fusion_3ch",  # "fusion_3ch" | "gray_3ch" | "clahe_3ch"
    use_enriched_train: bool = True,
    use_offline_aug: bool = True,
    seed: int = 42,
) -> tuple[dict[str, DataLoader], dict[str, list[float]]]:
    """
    Trả về:
      - loaders: {"train", "val", "test_neu_clean", "test_enriched", "test_blur", "test_glare"}
      - norm_stats: {"mean": [m0, m1, m2], "std": [s0, s1, s2]}
    """
```

---

## 4. Thực nghiệm, Bảng Số liệu & Biểu đồ Phải Nộp

### 4.1. Bảng 1 — Đánh giá Đóng góp Dữ liệu (`Data Ablation`)
Bạn sử dụng hàm `run_experiment()` từ Gói 02 chạy **cùng 1 mô hình gốc (`mobilenetv2`, seed 42)** qua 4 mức dữ liệu để chứng minh định lượng từng đóng góp dữ liệu:
1. **Cấu hình A:** `use_enriched_train=False`, `use_offline_aug=False`, `input_mode="gray_3ch"` (NEU-DET thuần, ảnh xám 3 kênh).
2. **Cấu hình B:** `use_enriched_train=False`, `use_offline_aug=True`, `input_mode="gray_3ch"` (NEU-DET + xoay góc `x` dùng Reflect Padding).
3. **Cấu hình C:** `use_enriched_train=True`, `use_offline_aug=True`, `input_mode="gray_3ch"` (NEU + Severstal + X-SDD + xoay góc `x`).
4. **Cấu hình D:** `use_enriched_train=True`, `use_offline_aug=True`, `input_mode="fusion_3ch"` (Cấu hình hoàn chỉnh với 3 kênh `[Gray | CLAHE | Bilateral+Sobel]`).
*(Đánh giá cả 4 cấu hình trên cùng tập `test_neu_clean` và `test_blur`/`test_glare` để thấy rõ mức tăng `Accuracy` và `Macro-F1`).*

### 4.2. Hai Biểu đồ Bắt buộc (Xuất file PNG/PDF 300 DPI vào `reports/`)
- **Hình 1 — Biểu đồ Cột Nhóm Phân bố Mẫu 6 Lớp (`Grouped Bar Chart`):** So sánh số lượng ảnh của từng lớp theo nguồn (`NEU-DET gốc` vs `Severstal/X-SDD bổ sung` vs `Sau tăng cường xoay góc x`).
- **Hình 2 — Lưới Ảnh Minh họa Pipeline Tiền xử lý (`Image Grid`):** Lấy 3 lớp lỗi điển hình (`scratches`, `crazing`, `pitted_surface`) hiển thị 5 cột: `[Ảnh gốc | C0 Gray | C1 CLAHE | C2 Bilateral+Sobel | Xoay 30 độ dùng Reflect vs Zero Padding lỗi]`.

---

## 5. Đề cương Chi tiết Phần Báo cáo Phụ trách

Bạn viết trọn vẹn **Chương 3 (Mục 3.1, 3.2, 3.3)** và **Mục Phân tích Bảng 1 trong Chương 4**:
- **3.1. Bài toán & Bộ dữ liệu gốc NEU-DET:** Trình bày đặc điểm 6 lớp lỗi thép cán nóng, phân tích độ khó của từng lớp (`crazing` tương phản thấp, `pitted_surface` dễ lẫn nhiễu hạt, `scratches` dạng đường mảnh dài).
- **3.2. Làm giàu Dữ liệu Đa nguồn (Severstal & X-SDD):** Giải thích bài toán lệch nhãn 4 lớp của Severstal, lý do chọn X-SDD (cùng nguồn ĐH Đông Bắc) để bù `inclusion` và `rolled-in_scale`, thuật toán lọc ROI `>= 256 px` từ RLE mask.
- **3.3. Tiền xử lý 3 Kênh Miền & Tăng cường Chống Rò rỉ Dữ liệu:** Công thức CLAHE (`clipLimit=2.0`, `tile=8x8`), lý do ghép `[Gray | CLAHE | Bilateral+Sobel]` thay vì CLAHE thuần, sơ đồ trình tự chia `Train/Val/Test` chống Data Leakage, lý do chọn `BORDER_REFLECT_101` khi xoay góc `x` và thiết kế bộ `Test_Conveyor_Stress`.
- **Phân tích Bảng 1 (đưa sang Chương 4 cho Gói 04 ghép):** Giải thích mức tăng chỉ số từ Cấu hình A -> B -> C -> D bằng số liệu thực nghiệm và tham chiếu Hình 1, Hình 2.

---

## 6. Lịch trình Cá nhân Ngày 1 -> Ngày 14 & Phối hợp Liên gói

| Mốc thời gian | Việc bạn cần làm | Phối hợp với Gói khác |
| :--- | :--- | :--- |
| **Ngày 1** | Họp nhóm chốt gói, tạo nhánh `feat/data-pipeline`, gắn bộ `NEU-DET`, `Severstal`, `X-SDD` lên Kaggle Dataset chung của nhóm. | Chia sẻ link Kaggle Dataset cho Gói 02, 03, 04. |
| **Ngày 2 - Ngày 3** | Code `roi_extractor.py`, `transforms.py`, `steel_dataset.py`; kiểm tra trực quan 20 ảnh mẫu bảo đảm không viền đen, không mất vết xước. | Chốt sớm đường dẫn manifest thử nghiệm trên NEU-DET thuần cho Gói 02/03 test trước. |
| **Ngày 4 (Gate 1)** | Merge `build_dataloaders()` cho Gói 02/03 chạy thử 15 epochs trên NEU-DET gốc. | Cùng Gói 02, 03 xác nhận tensor `(B, 3, 224, 224)` khớp hoàn toàn. |
| **Ngày 5 - Ngày 7 (Gate 2)** | Hoàn tất trích ROI Severstal + X-SDD, sinh `Test_Conveyor_Stress`, xuất **Hình 1 & Hình 2**. **Cuối Ngày 7 khóa vĩnh viễn `manifests/`.** | Bàn giao bộ `manifests/` và `stress_test/` cố định cho cả Gói 02, 03, 04. |
| **Ngày 8 - Ngày 9** | Chạy **Bảng 1 (Data Ablation: Cấu hình A -> D)** bằng hàm `run_experiment()` của Gói 02; viết xong nháp Chương 3 (3.1 - 3.3). | Gửi kết quả CSV/JSON của Bảng 1 cho Gói 04 đưa vào báo cáo tổng. |
| **Ngày 10 - Ngày 14** | Kiểm tra chéo 2 file `.ipynb` của Gói 04 (chú ý cell giải mã/tiền xử lý ảnh upload lúc demo có khớp 100% `fusion_3ch` không), sửa câu chữ Chương 3 và tập phản biện. | Hỗ trợ Gói 04 test thực tế `02_Demo_Upload_Inspect.ipynb` với các ảnh lỗi ngoài tập train. |

---

## 7. Checklist Nghiệm thu Cá nhân (`Default-FAIL`) & Câu hỏi Vấn đáp Riêng

### Checklist tự kiểm tra trước khi báo cáo xong
- `[ ] TASK-02`: Chạy script xác minh tập `test_neu_clean.csv`, `test_enriched.csv`, `val.csv` và `train_aug.csv` có **0 ảnh trùng ID gốc** giữa các tập (`Intersection == 0`).
- `[ ] TASK-03`: Xuất lưới ảnh kiểm chứng tensor `(B, 3, 224, 224)` của `fusion_3ch` không có `NaN`, giá trị sau chuẩn hóa hợp lý và ảnh xoay góc `+/-30` độ không có viền đen tam giác.
- `[ ] TASK-07 (Gate 2)`: Cả 3 thành viên còn lại tải/đọc được đúng bộ `manifests/` và `stress_test/` khóa cứng vào cuối Ngày 7.
- `[ ] TASK-08`: Hoàn thành đủ 4 dòng kết quả Cấu hình A -> D trong **Bảng 1** và xuất đủ **Hình 1, Hình 2** ở 300 DPI.

### Câu hỏi Giảng viên Thường Hỏi Phần của Gói 01 (Chuẩn bị trước)
1. *"Làm sao chứng minh khi xoay góc `x` và ghép Severstal + X-SDD không bị rò rỉ ảnh sang tập Test?"* -> Trình bày quy trình khóa `Test_NEU_Clean` (360 ảnh) và `Val` ngay từ bảng danh sách gốc trước bước augment, mỗi ảnh gốc có ID duy nhất chỉ xuất hiện trong một split.
2. *"Vì sao không áp CLAHE trực tiếp lên ảnh xám mà phải ghép 3 kênh `[Gray | CLAHE | Bilateral+Sobel]`?"* -> Chỉ ra ảnh minh họa Hình 2: CLAHE đơn thuần làm nổ nhiễu hạt trên bề mặt rỗ (`pitted_surface`) và mất độ tương phản tối nền của mảng bám (`patches`), trong khi ghép 3 kênh cho phép CNN tự học trọng số dung hòa cả sắc độ nền lẫn biên vết nứt.
3. *"Bộ Severstal chỉ có 4 lớp, vậy 2 lớp `Inclusion` và `Rolled-in Scale` lấy ở đâu để không lệch?"* -> Nêu rõ quy tắc chỉ ánh xạ đúng 4 lớp khớp bản chất luyện kim từ Severstal và lấy bù 2 lớp từ bộ X-SDD (cùng phòng thí nghiệm Đại học Đông Bắc với NEU-DET).
