# GÓI 03: Kiến trúc Đề xuất CA-MS-MobileNetV2 & Nghiên cứu Vị trí Đặt Lớp

[INFO] Đây là bản kế hoạch tự chứa dành riêng cho thành viên chọn **Gói 03**. Bạn là chủ sở hữu kỹ thuật của đóng góp kiến trúc cốt lõi — **Model 3 (`CA-MS-MobileNetV2`)**, chịu trách nhiệm thiết kế khối đa tỷ lệ chia kênh + Coordinate Attention, thực hiện toàn bộ **Bảng 3 (Ablation Study & Vị trí Lớp)**, vẽ **Hình 3** và viết phần mô hình đề xuất (**Mục 3.5 & Mục 4.3**).

---

## 1. Hồ sơ Gói & Chân dung Phù hợp

- **Ai nên chọn gói này:** Thành viên hứng thú với thiết kế kiến trúc mạng CNN (`nn.Module`, thao tác tensor 4D `split/concat/pooling`), thích đọc hiểu cơ chế toán học của Attention và lập luận khoa học về lý do đặt lớp ở tầng nào của mạng.
- **Mức sử dụng GPU Kaggle:** Khá (~10 - 12 giờ GPU T4 cho 3 seeds Model 3 + 4 biến thể Ablation trong Bảng 3). Nếu gần hết quota 30 giờ/tuần, phối hợp với Gói 04 chạy giúp 1-2 biến thể.
- **Nhịp độ công việc:** Trải đều cả 2 tuần (Tuần 1 hoàn thiện kiến trúc & kiểm tra FLOPs/Params; Tuần 2 chạy 3 seeds + Ablation Study và viết phân tích kiến trúc).
- **Đầu ra cốt lõi:** `CA-MS-MobileNetV2` + `factory.py` + **3 file `.pth`** chính thức của Model 3 + **Bảng 3 (Ablation Study 6 cấu hình)** + **Hình 3 (Sơ đồ khối)** + **Chương 3 (Mục 3.5) & Chương 4 (Mục 4.3)**.

---

## 2. Phạm vi Sở hữu Mã nguồn & Nhánh Git

- **Nhánh Git làm việc:** `feat/ca-ms-model` (không sửa code trong `src/datasets/` hay `trainer.py`).
- **Danh sách tệp bạn sở hữu (~250 - 350 dòng code sạch):**
  - `src/models/coordinate_attention.py`: Cài đặt khối **Coordinate Attention (`CoordinateAttention`)** chuẩn CVPR 2021 (Hou et al.).
  - `src/models/ca_ms_mobilenet_v2.py`: Cài đặt khối **Channel-Split Multi-Scale Inverted Residual (`CA_MS_InvertedResidual`)** và lắp ráp hoàn chỉnh mạng `CAMSMobileNetV2`.
  - `src/models/factory.py`: Hàm `build_model(...)` làm cổng gọi thống nhất cho cả 3 mô hình (`mobilenetv2`, `cbam_mobilenetv2`, `ca_ms_mobilenetv2`) và mọi biến thể Ablation.

---

## 3. Đặc tả Kỹ thuật & Hợp đồng Input/Output Riêng của Gói 03

### 3.1. Cơ sở Toán học & Cấu trúc Khối `CA_MS_InvertedResidual`

Mục tiêu kép: **Tăng độ chính xác nhận diện vết xước dài & đa tỷ lệ nhưng KHÔNG làm phình Params/FLOPs** (bảo toàn bản chất siêu nhẹ băng chuyền của MobileNetV2).

1. **Channel-Split Multi-Scale Depthwise Conv (`MS-DW`):**
   - Trong khối Inverted Residual có tỷ lệ mở rộng `t = 6`, lớp `Conv 1x1` đầu tiên mở rộng số kênh lên `C_exp = C_in * 6` (từ `192` đến `960` kênh).
   - Thay vì cho cả nhánh `3 x 3` và nhánh `5 x 5` xử lý toàn bộ `C_exp` kênh (làm FLOPs tăng gấp ~3.5 lần), ta **chia đôi theo chiều kênh**: `x1, x2 = torch.chunk(feat, 2, dim=1)`.
   - `x1` (`C_exp // 2` kênh) đi qua `Depthwise Conv 3 x 3` (`padding=1`) -> bắt chi tiết rỗ nhỏ, nứt li ti.
   - `x2` (`C_exp - C_exp // 2` kênh) đi qua `Depthwise Conv 5 x 5` (`padding=2`) -> trường nhìn rộng, bắt vết xước dài và mảng biến màu lớn.
   - Nối lại `torch.cat([out1, out2], dim=1)` và trộn tự nhiên qua lớp `1 x 1` Linear Projection phía cuối khối.

2. **Coordinate Attention (`CA`):**
   - Khắc phục nhược điểm của `SE` và `CBAM` (dùng gộp toàn cục `H x W -> 1 x 1` làm mất vị trí).
   - Thực hiện 2 phép gộp 1D độc lập trên bản đồ đặc trưng `(B, C_exp, H', W')`:
     - `z_h = F.adaptive_avg_pool2d(out, (H', 1))` -> nén ngang, giữ nguyên tọa độ dọc `Y` shape `(B, C, H', 1)`.
     - `z_w = F.adaptive_avg_pool2d(out, (1, W')).permute(0, 1, 3, 2)` -> nén dọc, giữ nguyên tọa độ ngang `X` shape `(B, C, W', 1)`.
   - Ghép nối theo chiều không gian `y = torch.cat([z_h, z_w], dim=2)` -> đưa qua `Shared Conv 1x1 (C_exp -> mip)` với `mip = max(8, C_exp // reduction)` (`reduction=32`), `BatchNorm2d`, kích hoạt `h_swish`.
   - Tách ngược thành 2 nhánh `a_h` (`Sigmoid`) và `a_w` (`Sigmoid`), nhân vào tensor: `out_ca = out * a_h * a_w`.

Sơ đồ luồng tensor chi tiết của khối:

```text
Input x: (B, C_in, H, W)
  │
  ├──[1x1 Expand Conv + BN + ReLU6]──> (B, C_exp, H, W)
  │
  ├── Channel Split: x1, x2 = torch.chunk(feat, 2, dim=1)
  │     ├── x1 ──> DWConv 3x3 (stride s, pad=1) + BN + ReLU6 ──┐
  │     └── x2 ──> DWConv 5x5 (stride s, pad=2) + BN + ReLU6 ──┼──> Concat (B, C_exp, H', W')
  │
  ├── Coordinate Attention (CA):
  │     ├── X-Pool (H', 1) & Y-Pool (1, W') -> Concat (B, C_exp, H'+W', 1)
  │     ├── Shared Conv 1x1 (C_exp -> mip) + BN + h_swish
  │     └── Split -> Conv_h 1x1 + Sigmoid (a_h) & Conv_w 1x1 + Sigmoid (a_w)
  │     └── feat_ca = feat_ms * a_h * a_w
  │
  └──[1x1 Linear Conv + BN]──> (B, C_out, H', W')
  │
  └── (+ x nếu stride == 1 và C_in == C_out) ──> Output
```

### 3.2. Vị trí Đặt Lớp Mặc định & Tham số Điều chỉnh cho Ablation

- **Cấu hình Mặc định (`ca_stages=(4, 5, 6)`):** Thay thế toàn bộ 10 khối Inverted Residual thuộc **Stage 4** (`28 x 28 -> 14 x 14`, 4 khối), **Stage 5** (`14 x 14`, 3 khối) và **Stage 6** (`14 x 14 -> 7 x 7`, 3 khối) bằng `CA_MS_InvertedResidual`; giữ nguyên Stage 1-3 (tránh nhiễu chi tiết nền & tốn chi phí ở map `112 x 112`, `56 x 56`) và Stage 7 (`7 x 7` không gian quá thô).
- **Ngân sách tài nguyên mục tiêu & thực đo (`thop`):** Ước lượng trước code `~2.38M - 2.48M` Params / `< 10 MB`; giá trị thực đo chính thức bằng `thop` cho bản đề xuất Stage 4-6 là **`2.612M` (`2.6118M`) Params**, **`0.338G` (`0.3375G`) MACs** (chỉ tăng `+3.4%` MACs so với `MobileNetV2` gốc `2.232M` / `0.326G`), kích thước file `.pth` **`10.25 MB`** (`< 12 MB`).

### 3.3. Chữ ký Hàm Phải Bàn giao (`src/models/factory.py`)

```python
def build_model(
    model_name: str,  # "mobilenetv2" | "cbam_mobilenetv2" | "ca_ms_mobilenetv2"
    num_classes: int = 6,
    width_mult: float = 1.0,
    dropout: float = 0.2,
    ca_stages: tuple[int, ...] = (4, 5, 6),  # Thay đổi để chạy Ablation vị trí lớp
    use_multiscale: bool = True,             # False để tách riêng hiệu quả của DW 5x5
    use_ca: bool = True,                     # False để tách riêng hiệu quả của CA
) -> nn.Module:
    """
    Khởi tạo mô hình theo tên, áp dụng khởi tạo Kaiming He đồng nhất (Train from Scratch).
    """
```

---

## 4. Thực nghiệm, Bảng Số liệu & Biểu đồ Phải Nộp

### 4.1. Huấn luyện Chính thức Model 3 (3 Random Seeds)
- Sử dụng `run_experiment()` của Gói 02 chạy **Model 3 (`ca_ms_mobilenetv2`, cấu hình mặc định `ca_stages=(4,5,6), use_multiscale=True, use_ca=True`)** qua đủ 3 seeds `42, 123, 2026` trên bộ dữ liệu đã khóa sau Gate 2.
- Bàn giao **3 file `.pth`** + **3 file `history_m3_seed*.json`** cho Gói 04 vào cuối Ngày 10.

### 4.2. Bảng 3 — Nghiên cứu Cắt bỏ & Vị trí Đặt Lớp (`Ablation Study`, chạy trên seed 42)
Bạn chạy 5 biến thể đối chứng dưới đây (cùng giữ siêu tham số chuẩn) để lập **Bảng 3** chứng minh từng cải tiến và vị trí lớp đều có cơ sở thực nghiệm:

| Biến thể trong Bảng 3 | Tham số truyền vào `build_model()` | Mục đích Chứng minh Khoa học |
| :--- | :--- | :--- |
| **1. Baseline (`MobileNetV2`)** | `model_name="mobilenetv2"` | Mốc nền chưa chỉnh sửa (lấy kết quả seed 42 từ Gói 02) |
| **2. Chỉ thêm Đa tỷ lệ (`+MS-DW`)** | `model_name="ca_ms_mobilenetv2"`, `use_multiscale=True`, `use_ca=False` | Chứng minh riêng việc chia kênh `3x3 + 5x5` giúp tăng độ chính xác mà FLOPs hầu như không đổi |
| **3. Chỉ thêm Chú ý Tọa độ (`+CA`)** | `model_name="ca_ms_mobilenetv2"`, `use_multiscale=False`, `use_ca=True` | Chứng minh riêng `Coordinate Attention` hiệu quả hơn `CBAM` khi giữ tọa độ vết xước |
| **4. Đặt tại Stage 7 cuối (`7 x 7`)** | `ca_stages=(7,)`, `use_multiscale=True`, `use_ca=True` | Chứng minh đặt quá sâu vào `7 x 7` làm mất độ phân giải không gian cho CA |
| **5. Đặt tại toàn mạng Stage 2-7** | `ca_stages=(2, 3, 4, 5, 6, 7)`, `use_multiscale=True`, `use_ca=True` | Chứng minh đặt ở tầng nông (`112 x 112`, `56 x 56`) làm tăng FLOPs/Latency và bị nhiễu hạt nền thép |
| **6. Đề xuất chuẩn (`Stage 4-6`)** | `ca_stages=(4, 5, 6)`, `use_multiscale=True`, `use_ca=True` | Chứng minh `Stage 4-6` đạt điểm cân bằng tối ưu giữa Accuracy, Macro-F1 và Latency |

### 4.3. Biểu đồ Phải Nộp (`reports/`)
- **Hình 3 — Sơ đồ Kiến trúc Chi tiết Khối `CA_MS_InvertedResidual`:** Vẽ sơ đồ khối kỹ thuật sắc nét (bằng Draw.io / Figma / TikZ / Matplotlib xuất PNG/PDF 300 DPI, phong cách tối giản học thuật, không dùng icon màu mè), thể hiện rõ bước `Channel Split (C/2, C/2)` và phân rã `X-Pool / Y-Pool`.

---

## 5. Đề cương Chi tiết Phần Báo cáo Phụ trách

Bạn viết trọn vẹn **Chương 3 (Mục 3.5)** và **Chương 4 (Mục 4.3)**:
- **Mục 3.5 — Kiến trúc Đề xuất `CA-MS-MobileNetV2`:**
  - Phân tích lý thuyết: Tại sao gộp toàn cục `GAP/GMP` của `SE` và `CBAM` làm mất cấu trúc định hướng của vết xước dài (`scratches`) và mạng nứt (`crazing`).
  - Trình bày công thức toán học và sơ đồ khối (chèn **Hình 3**) của khối `CA_MS_InvertedResidual`.
  - Chứng minh toán học vì sao kỹ thuật chia đôi kênh `C_exp / 2` giúp kiểm soát số phép tính (`FLOPs`) khi đưa nhánh `5 x 5` vào mạng.
  - Lập luận nguyên lý chọn **Stage 4-6** (tỷ lệ giữa ngữ nghĩa đặc trưng và độ phân giải không gian `28 x 28` / `14 x 14`).
- **Mục 4.3 — Phân tích Ablation Study & Vị trí Đặt Lớp:**
  - Trình bày **Bảng 3** (gồm cột `Params`, `FLOPs`, `Latency ms`, `Accuracy`, `Macro-F1`).
  - Phân tích mức đóng góp riêng rẽ của `+MS-DW` và `+CA`, sự cộng hưởng khi ghép đôi, và lý giải thực nghiệm vì sao `Stage 4-6` vượt trội hơn `Stage 7` và `Stage 2-7`.

---

## 6. Lịch trình Cá nhân Ngày 1 -> Ngày 14 & Phối hợp Liên gói

| Mốc thời gian | Việc bạn cần làm | Phối hợp với Gói khác |
| :--- | :--- | :--- |
| **Ngày 1** | Tạo nhánh `feat/ca-ms-model`, đọc lại bảng 7 Stage của MobileNetV2 và giấy CVPR của Coordinate Attention. | Chốt chữ ký hàm `build_model()` và danh sách `model_kwargs` với Gói 02, Gói 04. |
| **Ngày 2 - Ngày 3** | Code xong `coordinate_attention.py`, `ca_ms_mobilenet_v2.py` và `factory.py`; viết script test shape từng biến thể Ablation và đếm `Params/FLOPs` bằng `thop`. | Gửi `factory.py` sang nhánh chung để Gói 02 và Gói 04 gọi được cả 3 mô hình. |
| **Ngày 4 (Gate 1)** | Chạy thử 15 epochs Model 3 trên NEU-DET thuần cùng Gói 01 và Gói 02; xác nhận loss giảm đều, tốc độ train ổn định. | Xác minh file `.pth` của Model 3 được Gói 04 đọc lên bằng `build_model(**ckpt["model_kwargs"])` không lỗi. |
| **Ngày 5 - Ngày 7** | Thử nghiệm Model 3 (seed 42) trên bản dữ liệu sơ bộ, vẽ bản nháp **Hình 3** và viết khung Mục 3.5. | Chờ Gói 01 chốt xong bộ dữ liệu chuẩn tại Gate 2 (cuối Ngày 7). |
| **Ngày 8 - Ngày 10 (Gate 3)** | Chạy chính thức 3 seeds Model 3 + chạy đủ loạt biến thể **Bảng 3 (Ablation)**; bàn giao 3 file `.pth` + log JSON Model 3 + kết quả Bảng 3 cho Gói 04. | Nếu thiếu giờ GPU Kaggle, nhờ Gói 04 chạy phụ 1-2 biến thể Ablation bằng cấu hình `ca_stages` có sẵn. |
| **Ngày 11 - Ngày 14** | Hoàn thiện **Hình 3** (300 DPI), hoàn tất Mục 3.5 & 4.3, tham gia test chéo 2 Notebook của Gói 04 và diễn tập vấn đáp Ngày 13. | Đảm bảo Notebook `02_Demo_Upload_Inspect.ipynb` chứa đủ code `CoordinateAttention` & `CA_MS_InvertedResidual` chạy độc lập. |

---

## 7. Checklist Nghiệm thu Cá nhân (`Default-FAIL`) & Câu hỏi Vấn đáp Riêng

### Checklist tự kiểm tra trước khi bàn giao
- `[ ] TASK-05`: Smoke test `build_model()` trả đúng output `(2, 6)` cho cả 6 cấu hình của Bảng 3; `thop` thực đo cho `CA-MS-MobileNetV2` (Stage 4-6) là `2.612M` (`2.6118M`) Params, `0.338G` (`0.3375G`) MACs và kích thước file `.pth` `10.25 MB` (`< 12 MB`; hiệu chỉnh từ ước lượng trước code `<= 2.6M` / `< 10 MB`).
- `[ ] TASK-09 (Nhánh M3)`: Đủ 3 file `.pth` best checkpoint và 3 log JSON của `ca_ms_mobilenetv2` cho `seeds=[42, 123, 2026]`.
- `[ ] TASK-10`: Hoàn thành đầy đủ 6 dòng thực nghiệm của **Bảng 3** và xuất file **Hình 3** (300 DPI).

### Câu hỏi Giảng viên Thường Hỏi Phần của Gói 03 (Chuẩn bị trước)
1. *"Coordinate Attention khác gì CBAM ở công thức toán học?"* -> CBAM gộp toàn cục `H x W` thành `1 x 1` (Channel) rồi mới tính Spatial `7 x 7` độc lập nên đứt gãy thông tin định hướng dài. Coordinate Attention tách thành hai phép gộp 1D `(H, 1)` và `(1, W)` giữ nguyên tọa độ dọc `Y` và ngang `X`, mã hóa trực tiếp vị trí chính xác của vết xước mảnh.
2. *"Tại sao chia đôi kênh `C_exp / 2` cho `3 x 3` và `5 x 5` mà không cộng trực tiếp cả 2 nhánh trên toàn bộ kênh?"* -> Nếu chạy cả `DW 3x3` và `DW 5x5` trên toàn bộ `C_exp` kênh sẽ làm phình mạnh chi phí tính toán và độ trễ suy luận. Chia đôi kênh giúp nửa `3 x 3` giảm một nửa FLOPs để nhường ngân sách cho `5 x 5`, sau đó lớp `1 x 1` Projection kế tiếp vẫn trộn chéo thông tin đầy đủ giữa 2 tỷ lệ.
3. *"Vì sao chỉ sửa ở Stage 4-6 mà không sửa Stage 1-3 hay Stage 7?"* -> Dẫn chứng trực tiếp số liệu **Bảng 3**: Stage 1-3 bản đồ lớn nhưng nhiễu hạt nền cao và làm chậm Latency; Stage 7 bản đồ `7 x 7` quá nhỏ mất độ phân giải định vị cho CA; Stage 4-6 (`28 x 28` và `14 x 14`) cho kết quả cao nhất.
