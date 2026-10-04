# Tài liệu Thiết kế Kỹ thuật & Hợp đồng Giao tiếp Code (Technical Design & Contract)

[INFO] Tài liệu này là nguồn chân lý duy nhất (Single Source of Truth) cho toàn bộ 4 thành viên. Mọi module Python và Notebook phải tuân thủ chính xác tên lớp, ánh xạ nhãn, kích thước tensor và schema checkpoint dưới đây để ghép nối trơn tru vào Ngày 6.

---

## 1. Phân tích 3 Rủi ro Kỹ thuật Cốt lõi & Giải pháp Hóa giải

Trước khi viết dòng code đầu tiên, nhóm cần khóa chặt 3 bẫy kỹ thuật thường khiến các đồ án phân loại ảnh bề mặt kim loại bị mất điểm khi hội đồng/giảng viên phản biện:

### 1.1. Bẫy Bão hòa Độ chính xác 99% (Ceiling Effect)
- **Thực trạng:** Bộ NEU-DET chỉ có 1,800 ảnh nền tương đối sạch. Nếu dùng trọng số Pretrained ImageNet (`weights="IMAGENET1K_V1"`), ngay cả `MobileNetV2` gốc đã dễ dàng chạm `98.5% - 99.2%`. Khi đó `CBAM-MobileNetV2` đạt `99.3%` và `CA-MS-MobileNetV2` đạt `99.5%` — độ chênh chỉ tương đương 1-2 ảnh test, không đủ ý nghĩa thống kê để kết luận cải tiến mô hình hiệu quả.
- **Giải pháp đã chốt:**
  1. **Huấn luyện từ đầu (`Train from Scratch`):** Khởi tạo trọng số Kaiming He đồng nhất cho cả 3 kiến trúc (`weights=None`). Theo thực nghiệm tham chiếu trên NEU, `MobileNetV2` train from scratch thường đạt khoảng `85% - 88%`, tạo khoảng biên độ cải thiện rộng và công bằng tuyệt đối khi so sánh thiết kế khối tích chập mới.
  2. **Kiểm thử Kép (Dual Evaluation):** Ngoài tập `Test_NEU_Clean`, đánh giá cả 3 mô hình trên tập `Test_Conveyor_Stress` (mô phỏng rung lắc băng chuyền bằng Motion Blur định hướng và chói đèn bằng Specular Glare) để chứng minh `CA-MS-MobileNetV2` giữ được độ ổn định vượt trội trong điều kiện nhà máy thực tế.

### 1.2. Bẫy Lệch nhãn khi Ghép Severstal Steel vào NEU-DET
- **Thực trạng:** Bộ Severstal trên Kaggle có 4 lớp đánh số `ClassId = 1, 2, 3, 4` nhưng không có `Inclusion` và `Rolled-in Scale`. Nhiều nhóm ghép bừa dẫn tới sai lệch nhãn nghiêm trọng.
- **Giải pháp đã chốt:** Chỉ trích xuất 4 lớp trùng khớp bản chất luyện kim từ Severstal, và lấy bù 2 lớp còn lại từ bộ **X-SDD** (do chính nhóm tác giả NEU-DET tại Đại học Đông Bắc công bố cho thép cán nóng).

### 1.3. Bẫy CLAHE Khuếch đại Nhiễu & Viền Đen khi Xoay Góc
- **Thực trạng:** Áp CLAHE đồng loạt lên cả 3 kênh khiến nhiễu hạt nền của lớp `pitted_surface` bị biến thành đốm rỗ giả, đồng thời làm mờ ranh giới sắc độ tối tự nhiên của lớp `patches`. Ngoài ra, xoay góc `+/-15` hoặc `+/-30` độ bằng padding màu đen (`0`) tạo ra cạnh tam giác sắc nét ở 4 góc, khiến CNN học nhầm thành vết nứt.
- **Giải pháp đã chốt:**
  1. Ghép 3 kênh đặc trưng bổ trợ thay vì nhân bản `[CLAHE, CLAHE, CLAHE]`.
  2. Bắt buộc dùng `cv2.BORDER_REFLECT_101` khi xoay ảnh ở bất kỳ góc `x` nào.

---

## 2. Hợp đồng Dữ liệu (Data Contract)

### 2.1. Bảng Ánh xạ Nhãn Cố định (6 Lớp Chuẩn NEU-DET)

Toàn bộ script tiền xử lý, training và demo phải dùng chính xác từ điển ánh xạ sau (sắp xếp theo thứ tự alphabet):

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
IDX_TO_CLASS = {idx: name for idx, name in enumerate(CLASS_NAMES)}
```

### 2.2. Quy tắc Thu thập & Làm giàu Đa nguồn (`Data Enrichment`)

| Nguồn Dữ liệu | Số lượng Mục tiêu (Gốc trước Augment) | Ánh xạ vào Hệ nhãn Chuẩn | Quy tắc Lọc & Trích xuất ROI `224 x 224` |
| :--- | :--- | :--- | :--- |
| **NEU-DET** | 1,800 ảnh (300/lớp) | Toàn bộ 6 lớp (`0..5`) | Ảnh gốc kích thước `200 x 200` -> Resize nội suy song tuyến (`cv2.INTER_LINEAR`) lên `224 x 224` |
| **Severstal Steel** | ~600 - 800 ROI sạch (~150-200/lớp cho 4 lớp) | `Class 1 -> pitted_surface`<br>`Class 2 -> crazing`<br>`Class 3 -> scratches`<br>`Class 4 -> patches` | Giải mã `EncodedPixels` (RLE) thành mask nhị phân; chỉ chọn ảnh **đơn nhãn** (tránh chồng lấn đa nhãn); tìm bounding box của connected component có diện tích `>= 256 px` (tối thiểu `16 x 16`); crop cửa sổ vuông tối thiểu `224 x 224` lấy tâm theo bbox (pad `BORDER_REFLECT_101` nếu sát biên) rồi resize về `224 x 224` |
| **X-SDD** | ~300 - 400 ảnh bổ khuyết (~150-200/lớp cho 2 lớp) | `Slag Inclusion -> inclusion`<br>`Plate System Oxide Scale -> rolled-in_scale` | Đưa về thang xám, kiểm tra tỷ lệ khung hình; crop/pad phản chiếu gương giữ trung tâm vết lỗi rồi resize về `224 x 224` |

[INFO] Tổng tập dữ liệu hợp nhất trước khi chia và xoay tăng cường đạt khoảng **2,700 - 3,000 ảnh** phân bố cân bằng giữa 6 lớp (khoảng `450 - 500` ảnh/lớp), nâng quy mô dữ liệu gốc lên **+50% đến +66%** so với NEU-DET thuần.

### 2.3. Quy trình Chia tập Chống Rò rỉ Dữ liệu (Zero Data Leakage Protocol)

**Quy tắc bất di bất dịch:** Tuyệt đối cấm tăng cường xoay/lật ảnh trước khi chia `Train / Val / Test`. Nếu xoay trước mới chia, các phiên bản xoay của cùng một vết xước sẽ nằm rải rác ở cả `Train` và `Test`, gây gian lận độ chính xác ảo.

Trình tự thực thi bắt buộc trong `manifest_builder`:
1. **Bước 1 — Khóa tập `Test_NEU_Clean`:** Lấy ngẫu nhiên phân tầng (`Stratified`) đúng **20% của NEU-DET = 360 ảnh (60 ảnh/lớp)** làm tập kiểm thử chuẩn đối chiếu bài báo. Khóa cố định bằng `seed=42`, không bao giờ đụng vào trong quá trình train/tune.
2. **Bước 2 — Khóa tập `Test_Enriched_Clean`:** Lấy ngẫu nhiên phân tầng **20% từ nguồn bổ sung Severstal + X-SDD** (~200 ảnh). Gộp chung hoặc báo cáo tách biệt cùng `Test_NEU_Clean`.
3. **Bước 3 — Chia `Train_Raw` và `Val`:** Phần ảnh còn lại (~2,200 - 2,400 ảnh) chia theo tỷ lệ **85% `Train_Raw` / 15% `Val`** (phân tầng theo cả `class_id` và `source` để không bị lệch nguồn).
4. **Bước 4 — Tăng cường Xoay góc `x` chỉ trên `Train_Raw`:**
   - Tập góc xoay hình học chuẩn: `angles = [-30, -15, +15, +30, 90, 180, 270]` kèm phép lật ngang (`FlipH`) và lật dọc (`FlipV`).
   - Sử dụng hàm biến đổi affine với `borderMode=cv2.BORDER_REFLECT_101` để triệt tiêu viền đen ở 4 góc.
   - Có thể sinh cố định bộ `Train_Enriched_Offline` (~`6,000 - 8,000` mẫu train cân bằng 6 lớp) hoặc thực hiện online rotation theo cấu hình thống nhất trong `configs/default.yaml`, bảo đảm **cả 3 mô hình chạy trên đúng cùng một tập Train và Val**.
5. **Bước 5 — Sinh tập `Test_Conveyor_Stress`:** Từ `Test_NEU_Clean` (360 ảnh), lưu cố định các phiên bản kiểm thử độ bền:
   - `Test_Stress_MotionBlur`: Tích chập kernel làm mờ chuyển động theo phương ngang (`length = 7 px` mức vừa, `11 px` mức nặng) mô phỏng băng chuyền chạy tốc độ cao.
   - `Test_Stress_Glare`: Cộng mặt nạ phản quang 2D Gaussian sáng chói ngẫu nhiên có định seed (`amplitude = 0.35`, `sigma = 45 px`) mô phỏng ánh đèn nhà xưởng phản chiếu trên thép bóng.

### 2.4. Hợp đồng Biểu diễn 3 Kênh Đầu vào (`3-Channel Domain Feature Fusion`)

Mọi ảnh trước khi đưa vào `ToTensor` và chuẩn hóa được xử lý từ ảnh xám `gray` (`uint8`, shape `(224, 224)`) thành tensor 3 kênh `(3, 224, 224)` như sau:

```text
Input Gray (224 x 224, uint8)
  ├── Channel 0 (C0 - Intensity):      gray (giữ nguyên sắc độ nền cho Patches & Scale)
  ├── Channel 1 (C1 - Local Contrast): CLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
  └── Channel 2 (C2 - Edge Structure):
        blur = cv2.bilateralFilter(gray, d=5, sigmaColor=35, sigmaSpace=35)
        gx   = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
        gy   = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
        mag  = np.clip(cv2.magnitude(gx, gy), 0, 255).astype(np.uint8)
```

- **Chuẩn hóa Tensor (`Normalize`):** Tính `mean` và `std` thực nghiệm của từng kênh `(C0, C1, C2)` **chỉ trên tập `Train`** rồi lưu vào metadata của checkpoint `.pth` (không dùng ImageNet `mean/std` vì đây là ảnh luyện kim 3 kênh đặc trưng riêng và huấn luyện from scratch).

---

## 3. Đặc tả Kiến trúc Chuỗi 3 Mô hình CNN

### 3.1. Bảng Cấu trúc Xương sống (`MobileNetV2` Chuẩn 224 x 224)

Cả 3 mô hình dùng chung bộ xương 7 Stage (17 khối Inverted Residual) với `width_mult = 1.0`:

| Stage | Kích thước Đầu vào | Toán tử Mặc định (Model 1) | Hệ số Mở rộng `t` | Số Kênh Ra `c` | Số Khối `n` | Stride `s` | Nâng cấp trên Model 2 (`CBAM`) | Nâng cấp trên Model 3 (`CA-MS`) |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :--- | :--- |
| Stem | `224 x 224 x 3` | `Conv2d 3x3` | - | 32 | 1 | 2 | Giữ nguyên | Giữ nguyên |
| Stage 1 | `112 x 112 x 32` | `InvertedResidual` | 1 | 16 | 1 | 1 | Giữ nguyên | Giữ nguyên |
| Stage 2 | `112 x 112 x 16` | `InvertedResidual` | 6 | 24 | 2 | 2 | Giữ nguyên | Giữ nguyên |
| Stage 3 | `56 x 56 x 24` | `InvertedResidual` | 6 | 32 | 3 | 2 | + CBAM cuối khối | Giữ nguyên (hoặc thí nghiệm đối chứng) |
| **Stage 4** | **`28 x 28 x 32`** | `InvertedResidual` | **6** | **64** | **4** | **2** | **+ CBAM cuối khối** | **`CA_MS_InvertedResidual` (Tất cả 4 khối)** |
| **Stage 5** | **`14 x 14 x 64`** | `InvertedResidual` | **6** | **96** | **3** | **1** | **+ CBAM cuối khối** | **`CA_MS_InvertedResidual` (Tất cả 3 khối)** |
| **Stage 6** | **`14 x 14 x 96`** | `InvertedResidual` | **6** | **160** | **3** | **2** | **+ CBAM cuối khối** | **`CA_MS_InvertedResidual` (Tất cả 3 khối)** |
| Stage 7 | `7 x 7 x 160` | `InvertedResidual` | 6 | 320 | 1 | 1 | + CBAM cuối khối | Giữ nguyên (đối chứng với đặt ở Stage 7) |
| Head | `7 x 7 x 320` | `Conv 1x1` -> `GAP` -> `Dropout(0.2)` -> `Linear(1280, 6)` | - | 1280 -> 6 | 1 | 1 | Giữ nguyên | Giữ nguyên |

### 3.2. Thiết kế Khối Đề xuất `CA_MS_InvertedResidual` (Model 3)

Cơ sở khoa học của 2 điểm cải tiến:
1. **Channel-Split Multi-Scale Depthwise Conv (`MS-DW`):** Trong khối Inverted Residual có tỷ lệ mở rộng `t = 6`, số kênh trung gian `C_exp = C_in * 6` rất dồi dào (`192` đến `960` kênh). Thay vì chạy song song 2 lớp DWConv tốn gấp đôi phép tính, ta chia đôi `C_exp` theo chiều kênh:
   - Nhánh 1 (`C_exp // 2` kênh): `Depthwise Conv 3 x 3` -> nhạy với khuyết tật vi mô sắc cạnh (`pitted_surface`, `crazing` mảnh).
   - Nhánh 2 (`C_exp - C_exp // 2` kênh): `Depthwise Conv 5 x 5` (padding=2) -> trường nhìn rộng hơn, nhạy với vết xước dài và mảng biến màu (`scratches`, `patches`).
   - Sau khi `Concat` hai nhánh theo chiều kênh, lớp `1 x 1` Linear Projection phía sau sẽ tự động trộn thông tin liên kênh giữa 2 tỷ lệ `3 x 3` và `5 x 5`.
2. **Coordinate Attention (`CA`) tại Stage 4-6 (`28 x 28` và `14 x 14`):**
   - `CBAM` dùng Global Average/Max Pooling toàn khung `H x W` thành `1 x 1` nên làm mất thông tin phương hướng và tọa độ vị trí.
   - `CA` phân rã phép gộp 2D thành hai phép gộp 1D độc lập: `AdaptiveAvgPool2d((H, 1))` (gom đặc trưng theo chiều ngang, giữ nguyên tọa độ dọc `Y`) và `AdaptiveAvgPool2d((1, W))` (gom theo chiều dọc, giữ nguyên tọa độ ngang `X`), qua một lớp `Conv 1 x 1` chung với tỷ lệ nén `reduction = 32` (tối thiểu `8` kênh) rồi tách ra 2 nhánh trọng số `a_h` và `a_w` nhân lại vào feature map.
   - Đặt tại **Stage 4–6** là tối ưu vì bản đồ đặc trưng `28 x 28` và `14 x 14` đủ sâu để mang ngữ nghĩa lỗi nhưng vẫn giữ độ phân giải không gian đủ mịn cho `CA` định vị vết xước (tránh đặt dồn vào Stage 7 `7 x 7` nơi không gian đã quá thô).

Sơ đồ luồng tensor bên trong một khối `CA_MS_InvertedResidual`:

```text
Input x: (B, C_in, H, W)
  │
  ├──[1x1 Conv + BN + ReLU6]──> (B, C_exp, H', W')  [stride s nếu áp dụng ở DW]
  │
  ├── Split theo chiều kênh: x1, x2 = torch.chunk(feat, 2, dim=1)
  │     ├── x1 (C_exp/2) ──> DWConv 3x3 (stride s, pad=1) + BN + ReLU6 ──┐
  │     └── x2 (C_exp/2) ──> DWConv 5x5 (stride s, pad=2) + BN + ReLU6 ──┼──> Concat (B, C_exp, H', W')
  │
  ├── Coordinate Attention (CA):
  │     ├── X-Pool (H', 1) & Y-Pool (1, W') -> Concat (B, C_exp, H'+W', 1)
  │     ├── Shared Conv 1x1 (C_exp -> mip) + BN + h_swish
  │     └── Split -> Conv_h 1x1 + Sigmoid (a_h) & Conv_w 1x1 + Sigmoid (a_w)
  │     └── out_ca = feat_ms * a_h * a_w
  │
  └──[1x1 Linear Conv + BN]──> (B, C_out, H', W')
  │
  └── (+ x nếu stride == 1 và C_in == C_out) ──> Output
```

**Ước lượng Ngân sách Tài nguyên & Giá trị Thực đo Chính thức (`thop`):**
- `MobileNetV2` (Model 1): Thực đo `2.232M` (`2.2316M`) Params | `0.326G` (`0.3263G`) MACs | `.pth` `8.74 MB` (ước lượng trước code: `~2.23M` Params | `~0.31 GFLOPs`).
- `CBAM-MobileNetV2` (Model 2): Thực đo `2.261M` (`2.2612M`) Params | `0.327G` (`0.3269G`) MACs | `.pth` `8.87 MB` (ước lượng trước code: `~2.32M` Params | `~0.31 GFLOPs`).
- `CA-MS-MobileNetV2` (Model 3, Stage 4-6): Thực đo `2.612M` (`2.6118M`) Params | `0.338G` (`0.3375G`) MACs | `.pth` `10.25 MB` (`< 12 MB`, tăng `+17.0%` Params và chỉ `+3.4%` MACs so với MobileNetV2 gốc, đạt tiêu chuẩn siêu nhẹ cho băng chuyền; ước lượng ban đầu trước code: `~2.38M - 2.48M` Params | `~0.32 - 0.34 GFLOPs` | `< 10 MB`).

---

## 4. Hợp đồng Giao tiếp Code (Python API & Checkpoint Schema)

### 4.1. Chữ ký Hàm Chuẩn giữa 4 Thành viên

1. **Module Dữ liệu (`src/datasets/steel_dataset.py` — Thành viên 1):**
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
      - norm_stats: {"mean": [m0, m1, m2], "std": [s0, s1, s2]} tính trên tập Train
    """
```

2. **Module Tạo Mô hình (`src/models/factory.py` — Thành viên 2 & 3):**
```python
def build_model(
    model_name: str,  # "mobilenetv2" | "cbam_mobilenetv2" | "ca_ms_mobilenetv2" | các biến thể ablation
    num_classes: int = 6,
    width_mult: float = 1.0,
    dropout: float = 0.2,
    ca_stages: tuple[int, ...] = (4, 5, 6),  # Tham số điều chỉnh vị trí lớp cho Ablation
    use_multiscale: bool = True,             # Bật/tắt DW 5x5 cho Ablation
    use_ca: bool = True,                     # Bật/tắt Coordinate Attention cho Ablation
) -> nn.Module:
    """Khởi tạo từ đầu (Kaiming He), trả về nn.Module nhận tensor (B, 3, 224, 224)."""
```

3. **Module Huấn luyện (`src/engine/trainer.py` — Thành viên 2):**
```python
def run_experiment(
    model_name: str,
    seed: int,
    config: dict,
    save_dir: str,
) -> dict:
    """
    Chạy train + val, lưu best checkpoint theo Val Macro-F1,
    trả về history {"train_loss", "val_loss", "train_acc", "val_acc", "val_f1"} và đường dẫn .pth.
    """
```

4. **Module Đánh giá & Demo (`src/evaluation/metrics.py` — Thành viên 4):**
```python
def evaluate_checkpoint(
    checkpoint_path: str,
    loaders: dict[str, DataLoader],
    device: str = "cuda",
) -> dict:
    """
    Đọc schema chuẩn từ file .pth, đánh giá đủ các tập test,
    đo Params, FLOPs, Latency (ms/image trên GPU & CPU) và xuất confusion matrix + logits.
    """
```

### 4.2. Bộ Siêu tham số Cố định (`configs/default.yaml`)

Để loại bỏ thiên vị khi so sánh 3 mô hình, mọi thí nghiệm chính thức đều chạy chung bộ cấu hình sau:

```yaml
image_size: 224
num_classes: 6
epochs: 80
batch_size: 32
optimizer: AdamW
learning_rate: 0.001
weight_decay: 0.0001
scheduler: CosineAnnealingLR
warmup_epochs: 5
eta_min: 0.00001
loss: CrossEntropyLoss
label_smoothing: 0.05
early_stopping_patience: 15   # Theo dõi Val Macro-F1
grad_clip_norm: 2.0
seeds: [42, 123, 2026]        # Bắt buộc chạy đủ 3 seeds lấy Mean +/- Std
```

### 4.3. Schema Lưu Checkpoint `.pth` Thống nhất

Bắt buộc mọi mô hình khi lưu xuống file `.pth` phải theo đúng từ điển dưới đây để `02_Demo_Upload_Inspect.ipynb` tải về/up lên bất kỳ đâu cũng nạp lại chính xác 100% cấu hình và chuẩn hóa đầu vào:

```python
checkpoint = {
    "model_name": "ca_ms_mobilenetv2",
    "model_kwargs": {
        "num_classes": 6,
        "width_mult": 1.0,
        "dropout": 0.2,
        "ca_stages": [4, 5, 6],
        "use_multiscale": True,
        "use_ca": True,
    },
    "input_mode": "fusion_3ch",
    "norm_mean": [0.485, 0.512, 0.214],  # Ví dụ: thay bằng giá trị thực đo từ tập Train
    "norm_std": [0.221, 0.245, 0.198],
    "class_names": [
        "crazing", "inclusion", "patches",
        "pitted_surface", "rolled-in_scale", "scratches"
    ],
    "seed": 42,
    "best_epoch": 64,
    "val_macro_f1": 0.9412,
    "model_state_dict": model.state_dict(),
}
```
