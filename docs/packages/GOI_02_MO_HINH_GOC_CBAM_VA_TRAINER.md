# GÓI 02: Mô hình Gốc MobileNetV2, CBAM-MobileNetV2 & Engine Huấn luyện

[INFO] Đây là bản kế hoạch tự chứa dành riêng cho thành viên chọn **Gói 02**. Bạn chịu trách nhiệm xây dựng nền tảng huấn luyện chuẩn xác (`configs/default.yaml`, `trainer.py`), cài đặt **Model 1 (`MobileNetV2` gốc)** và **Model 2 (`CBAM-MobileNetV2` tham chiếu)**, chạy huấn luyện chính thức 3 seeds và viết phần cơ sở lý thuyết (**Chương 1, Chương 2, Mục 3.4**).

---

## 1. Hồ sơ Gói & Chân dung Phù hợp

- **Ai nên chọn gói này:** Thành viên vững về `PyTorch` cơ bản (Training loop, Optimizer, Learning Rate Scheduler, Khởi tạo trọng số, Reproducibility), có tính kỷ luật kỹ thuật cao để bảo đảm sự công bằng tuyệt đối giữa 3 mô hình so sánh.
- **Mức sử dụng GPU Kaggle:** Khá (~8 - 10 giờ GPU T4 cho 6 lượt chạy chính thức: 2 mô hình x 3 random seeds). Nếu gần chạm giới hạn 30 giờ/tuần, phối hợp với Gói 04 chạy phụ 1-2 seeds.
- **Nhịp độ công việc:** Trải đều cả 2 tuần (Tuần 1 dựng trainer & chạy baseline trên NEU-DET thuần; Tuần 2 chạy chính thức 3 seeds trên dữ liệu làm giàu và viết Chương 1-2).
- **Đầu ra cốt lõi:** Bộ `trainer.py` dùng chung toàn nhóm + **6 file `.pth`** chuẩn (Model 1 & Model 2 qua 3 seeds) + log JSON hội tụ + **Chương 1, Chương 2, Chương 3 (Mục 3.4)**.

---

## 2. Phạm vi Sở hữu Mã nguồn & Nhánh Git

- **Nhánh Git làm việc:** `feat/baseline-cbam` (không sửa code trong `src/datasets/` hay `ca_ms_mobilenet_v2.py`).
- **Danh sách tệp bạn sở hữu (~250 - 350 dòng code sạch):**
  - `configs/default.yaml`: Lưu cố định siêu tham số dùng chung cho mọi mô hình.
  - `src/models/mobilenet_v2_base.py`: **Model 1 (`MobileNetV2`)** cài đặt rõ từng khối Inverted Residual (khởi tạo Kaiming He, `weights=None` để Train from Scratch).
  - `src/models/cbam_mobilenet_v2.py`: **Model 2 (`CBAM-MobileNetV2`)** chèn khối Channel Attention + Spatial Attention (`7 x 7`) vào sau các khối Inverted Residual ở Stage 3 - Stage 7.
  - `src/engine/trainer.py`: Vòng lặp huấn luyện chuẩn hóa `run_experiment(...)` được dùng chung cho cả Gói 01 (Bảng 1), Gói 02 và Gói 03 (Bảng 3).

---

## 3. Đặc tả Kỹ thuật & Hợp đồng Input/Output Riêng của Gói 02

### 3.1. Kiến trúc Model 1 (`MobileNetV2`) & Model 2 (`CBAM-MobileNetV2`)

Cấu trúc xương sống 7 Stage dùng chung (`input: (B, 3, 224, 224)`, `width_mult=1.0`, `num_classes=6`):

| Stage | Kích thước Feature Map | Tham số `(t, c, n, s)` | Model 1 (`MobileNetV2`) | Model 2 (`CBAM-MobileNetV2`) |
| :---: | :---: | :---: | :--- | :--- |
| Stem | `224 x 224 -> 112 x 112` | `(-, 32, 1, 2)` | `Conv 3x3 + BN + ReLU6` | Giữ nguyên |
| Stage 1 | `112 x 112` | `(1, 16, 1, 1)` | `InvertedResidual` | Giữ nguyên |
| Stage 2 | `112 x 112 -> 56 x 56` | `(6, 24, 2, 2)` | `InvertedResidual` | Giữ nguyên |
| Stage 3 | `56 x 56 -> 28 x 28` | `(6, 32, 3, 2)` | `InvertedResidual` | `+ CBAM` cuối mỗi khối |
| Stage 4 | `28 x 28 -> 14 x 14` | `(6, 64, 4, 2)` | `InvertedResidual` | `+ CBAM` cuối mỗi khối |
| Stage 5 | `14 x 14` | `(6, 96, 3, 1)` | `InvertedResidual` | `+ CBAM` cuối mỗi khối |
| Stage 6 | `14 x 14 -> 7 x 7` | `(6, 160, 3, 2)` | `InvertedResidual` | `+ CBAM` cuối mỗi khối |
| Stage 7 | `7 x 7` | `(6, 320, 1, 1)` | `InvertedResidual` | `+ CBAM` cuối khối |
| Head | `7 x 7 -> 1 x 1` | `1280 -> 6` | `Conv 1x1 -> GAP -> Dropout(0.2) -> Linear(1280, 6)` | Giữ nguyên |

- **Chi tiết khối `CBAM` trong Model 2:**
  1. *Channel Attention:* Dùng song song `AdaptiveAvgPool2d(1)` và `AdaptiveMaxPool2d(1)` đi qua cùng một 2-layer MLP (`Conv 1x1` giảm kênh theo `reduction=16`, `ReLU`, `Conv 1x1` khôi phục kênh), cộng 2 nhánh rồi qua `Sigmoid`.
  2. *Spatial Attention:* Nén theo trục kênh bằng `[Mean(dim=1), Max(dim=1)]` tạo tensor `(B, 2, H, W)` -> `Conv2d(2, 1, kernel_size=7, padding=3, bias=False)` + `Sigmoid` -> nhân lại vào feature map.

### 3.2. Bộ Siêu tham số Chuẩn (`configs/default.yaml`) & Train from Scratch

Để tránh sai lệch kết quả do thiên vị hyperparameter, **bắt buộc cả 3 mô hình chạy chung cấu hình sau**:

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
early_stopping_patience: 15   # Dừng sớm nếu Val Macro-F1 không cải thiện sau 15 epochs
grad_clip_norm: 2.0
seeds: [42, 123, 2026]
```

- **Khởi tạo trọng số (Kaiming He):** Mọi lớp `Conv2d` khởi tạo bằng `nn.init.kaiming_normal_(m.weight, mode="fan_out")`, `BatchNorm2d` có `weight=1, bias=0`, `Linear` dùng `normal_(0, 0.01)`. CẤM nạp pretrained ImageNet (`weights="IMAGENET1K_V1"`) ở luồng thí nghiệm chính thức nhằm triệt tiêu bẫy bão hòa 99%.

### 3.3. Chữ ký Hàm & Schema Lưu Checkpoint `.pth` (`src/engine/trainer.py`)

```python
def run_experiment(
    model_name: str,
    seed: int,
    config: dict,
    save_dir: str,
) -> dict:
    """
    1. Khóa random seed (random, numpy, torch, torch.cuda, cudnn.deterministic=True).
    2. Gọi build_dataloaders() của Gói 01 và build_model() của Gói 03.
    3. Huấn luyện, theo dõi Val Macro-F1 để lưu best checkpoint theo đúng schema chuẩn.
    4. Lưu history JSON (train_loss, val_loss, train_acc, val_acc, val_f1 từng epoch).
    Trả về dict chứa best_metrics và checkpoint_path.
    """
```

**Schema bắt buộc của file `.pth`** (để `02_Demo_Upload_Inspect.ipynb` của Gói 04 đọc tự động không lỗi):

```python
checkpoint = {
    "model_name": model_name,
    "model_kwargs": {
        "num_classes": 6,
        "width_mult": 1.0,
        "dropout": 0.2,
        "ca_stages": ca_stages,          # [] với M1/M2, [4, 5, 6] với M3
        "use_multiscale": use_multiscale,
        "use_ca": use_ca,
    },
    "input_mode": config["input_mode"],  # "fusion_3ch"
    "norm_mean": norm_stats["mean"],
    "norm_std": norm_stats["std"],
    "class_names": [
        "crazing", "inclusion", "patches",
        "pitted_surface", "rolled-in_scale", "scratches"
    ],
    "seed": seed,
    "best_epoch": best_epoch,
    "val_macro_f1": best_val_f1,
    "model_state_dict": model.state_dict(),
}
```

---

## 4. Thực nghiệm & Sản phẩm Bàn giao

- **Tuần 1 (Mốc kiểm tra trên NEU-DET gốc):** Chạy thử Model 1 & Model 2 (seed 42) trên NEU-DET thuần để kiểm tra khả năng hội tụ của `Train from Scratch` và tạo mốc tham chiếu ban đầu.
- **Tuần 2 (Đợt chạy chính thức trên Dữ liệu Hoàn chỉnh sau Gate 2):**
  - Chạy đủ 3 seeds (`42, 123, 2026`) cho **Model 1 (`mobilenetv2`)** -> Nộp **3 file `.pth`** + **3 file `history_m1_seed*.json`**.
  - Chạy đủ 3 seeds (`42, 123, 2026`) cho **Model 2 (`cbam_mobilenetv2`)** -> Nộp **3 file `.pth`** + **3 file `history_m2_seed*.json`**.
- Toàn bộ 6 file `.pth` và 6 file JSON log được bàn giao cho Gói 04 vào cuối Ngày 10 để vẽ **Hình 4 (Learning Curves)** và tổng hợp **Bảng 2, Bảng 4**.

---

## 5. Đề cương Chi tiết Phần Báo cáo Phụ trách

Bạn viết trọn vẹn **Chương 1**, **Chương 2** và **Chương 3 (Mục 3.4)**:
- **Chương 1 (Giới thiệu Đề tài):**
  - Bối cảnh thực tế kiểm tra chất lượng (QC) băng chuyền thép cán nóng đòi hỏi mô hình siêu nhẹ, độ trễ tính bằng mili-giây.
  - Mục tiêu đề tài và tóm tắt 2 đóng góp chính (Làm giàu dữ liệu & Thiết kế `CA-MS-MobileNetV2`).
- **Chương 2 (Cơ sở Lý thuyết & Nghiên cứu Liên quan):**
  - Tích chập tiêu chuẩn vs **Depthwise Separable Convolution** (trình bày công thức giảm chi phí tính toán).
  - Kiến trúc **MobileNetV2**: Inverted Residual Block và vai trò của Linear Bottleneck (vì sao không đặt ReLU6 sau lớp thu hẹp kênh).
  - Cơ chế chú ý **SE (Squeeze-and-Excitation)** và **CBAM** (Channel + Spatial Attention `7 x 7`), phân tích hạn chế của Global Average Pooling khi đánh mất tọa độ không gian theo chiều dài vết xước.
  - Tổng quan các bài báo công nghiệp gần đây kết hợp MobileNetV2 + SE/CBAM trên NEU-DET.
- **Chương 3 (Mục 3.4 — Thiết lập & Chiến lược Huấn luyện):**
  - Lý do chọn **Train from Scratch** (Kaiming He) thay vì Pretrained ImageNet để phá trần bão hòa 99% và công bằng cho kiến trúc mới.
  - Trình bày bảng siêu tham số chuẩn hóa (`AdamW`, `Warmup + CosineAnnealingLR`, `Label Smoothing 0.05`, chạy 3 random seeds).

---

## 6. Lịch trình Cá nhân Ngày 1 -> Ngày 14 & Phối hợp Liên gói

| Mốc thời gian | Việc bạn cần làm | Phối hợp với Gói khác |
| :--- | :--- | :--- |
| **Ngày 1** | Tạo nhánh `feat/baseline-cbam`, viết `configs/default.yaml`. | Thống nhất chữ ký `run_experiment()` và schema `.pth` với Gói 01, 03, 04. |
| **Ngày 2 - Ngày 3** | Code xong `mobilenet_v2_base.py`, `cbam_mobilenet_v2.py` và `trainer.py`; smoke test chạy với batch giả `(2, 3, 224, 224)`. | Chia sẻ `trainer.py` sớm để Gói 01 (Bảng 1) và Gói 03 (Model 3) gọi lại được ngay. |
| **Ngày 4 (Gate 1)** | Nối `build_dataloaders()` của Gói 01 vào `trainer.py`, chạy thử 15 epochs trên NEU-DET gốc, xác minh loss giảm đều và lưu/load `.pth` thành công. | Xác nhận tương thích hoàn toàn với `factory.py` của Gói 03. |
| **Ngày 5 - Ngày 7** | Chạy thăm dò seed 42 trên NEU-DET gốc, tinh chỉnh nếu learning rate/warmup bị dao động; viết xong Chương 1 và bản nháp Chương 2. | Chờ Gói 01 khóa cứng bộ dữ liệu làm giàu ở cuối Ngày 7 (Gate 2). |
| **Ngày 8 - Ngày 10 (Gate 3)** | Chạy chính thức 6 lượt huấn luyện (`Model 1` x 3 seeds + `Model 2` x 3 seeds) trên dữ liệu khóa cứng; bàn giao 6 `.pth` + 6 log JSON cho Gói 04. | Nếu thiếu giờ GPU Kaggle, chuyển 1-2 seeds cho Gói 04 chạy giúp trên cùng `trainer.py`. |
| **Ngày 11 - Ngày 14** | Đọc kiểm tra Mục 3.4, Chương 1-2 khớp số liệu với Gói 04; tham gia bài test chéo tải/up lại 2 file `.ipynb` của Gói 04 trên phiên Kaggle/Colab trắng. | Tham gia diễn tập vấn đáp Ngày 13. |

---

## 7. Checklist Nghiệm thu Cá nhân (`Default-FAIL`) & Câu hỏi Vấn đáp Riêng

### Checklist tự kiểm tra trước khi bàn giao
- `[ ] TASK-04`: `mobilenet_v2_base.py` và `cbam_mobilenet_v2.py` nhận `(2, 3, 224, 224)` trả về `(2, 6)`; `trainer.py` lưu `.pth` đầy đủ mọi khóa trong schema chuẩn.
- `[ ] TASK-06 (Gate 1)`: Chạy đủ 15 epochs không lỗi trên NEU-DET gốc, `val_loss` có xu hướng giảm rõ và load lại được đúng `best_epoch`.
- `[ ] TASK-09 (Nhánh M1/M2)`: Có đủ 6 file `.pth` + 6 log JSON cho `seeds=[42, 123, 2026]` chạy trên đúng bộ `manifests/` sau Gate 2.

### Câu hỏi Giảng viên Thường Hỏi Phần của Gói 02 (Chuẩn bị trước)
1. *"Tại sao nhóm lại Train from Scratch ra ~86-95% thay vì dùng Pretrained ImageNet để được 99%?"* -> Vì trên NEU-DET trọng số ImageNet làm cả 3 mô hình bão hòa ở ~99% (chênh lệch dưới 0.3% là nhiễu ngẫu nhiên, không chứng minh được hiệu quả thiết kế lớp mới). Ngoài ra dữ liệu đầu vào của nhóm là tensor 3 kênh `[Gray | CLAHE | Sobel]` khác phân bố ảnh tự nhiên RGB của ImageNet.
2. *"Tại sao dùng `AdamW + CosineAnnealingLR + Label Smoothing 0.05` mà không dùng SGD thường?"* -> `Label Smoothing 0.05` chống tự tin thái quá với các lớp ranh giới mờ như `Crazing` vs `Rolled-in Scale`; `Warmup 5 epochs` giúp ổn định các lớp chú ý `CBAM`/`CA` khởi tạo từ đầu trước khi giảm mượt theo Cosine.
3. *"Trong MobileNetV2, Linear Bottleneck có tác dụng gì?"* -> Khi giảm số chiều kênh xuống thấp bằng `Conv 1 x 1`, hàm phi tuyến `ReLU` sẽ cắt bỏ phần giá trị âm gây mất mát thông tin nghiêm trọng ở không gian ít chiều, nên lớp Projection cuối mỗi khối phải giữ tuyến tính (chỉ `Conv 1x1 + BN`, không dùng `ReLU6`).
