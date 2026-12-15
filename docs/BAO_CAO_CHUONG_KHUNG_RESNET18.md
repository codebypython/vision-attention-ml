# BÁO CÁO HỌC PHẦN HỌC MÁY VÀ ỨNG DỤNG
**Đề tài:** Hệ thống nhận diện và phân loại khuyết tật bề mặt thép bằng hình ảnh  
**Giảng viên hướng dẫn:** PGS.TS. Phạm Công Thắng  
**Nhóm thực hiện:**
| Họ và tên sinh viên | Lớp sinh hoạt |
|---|---|
| Nguyễn Trung Kiên | 23T_Nhat1 |
| Phan Thị Như Ngọc | 23T_Nhat1 |
| Lê Nguyễn Châu Anh | 23T_Nhat2 |
| Nguyễn Thanh Huyền | 23T_Nhat2 |

Đà Nẵng, 12/2026

---

## TÓM TẮT
Trong sản xuất thép, việc phát hiện sớm các lỗi trên bề mặt tấm thép như vết nứt, rỗ bề mặt, mảng bám hay vết xước đóng vai trò quan trọng để kiểm soát chất lượng sản phẩm. Tuy nhiên, nếu kiểm tra bằng mắt thường sẽ tốn nhiều công sức và dễ sai sót, còn các hệ thống camera tự động lại thường gặp khó khăn khi ảnh bị chói sáng, rung mờ do dây chuyền chuyển động hoặc khi một số loại lỗi có hình dáng khá giống nhau. Vì vậy, nhóm thực hiện đề tài nhằm xây dựng và so sánh hiệu quả của các mô hình học sâu trong việc tự động phân loại 6 nhóm khuyết tật bề mặt thép phổ biến (`crazing`, `inclusion`, `patches`, `pitted_surface`, `rolled-in_scale`, `scratches`).

Thay vì dùng lại các mô hình đã học sẵn trên dữ liệu phổ thông, nhóm tự huấn luyện từ đầu bốn hướng kiến trúc tiêu biểu để đối chiếu công bằng, gồm: **ResNet-18** (mô hình truyền thống kích thước lớn), **chuỗi MobileNetV2 tích hợp cơ chế chú ý (`CBAM`, `CA-MS`)**, **EfficientNet-B0** (mô hình gọn nhẹ tối ưu mở rộng) và **MobileViT-S** (mô hình lai kết hợp Transformer). Dữ liệu được chuẩn hóa từ 1.800 ảnh gốc NEU-DET kết hợp bổ sung từ Severstal Steel (700 ảnh) và X-SDD (350 ảnh) thành 2.850 ảnh gốc (475 ảnh/lớp), kiểm tra kỹ để tránh trùng lặp giữa tập học và tập kiểm thử, sau đó mở rộng thành 6.600 ảnh huấn luyện tăng cường và nhiều kịch bản đánh giá thực tế như ảnh sạch, ảnh đổi điều kiện chụp, ảnh bị lóa sáng và ảnh bị rung mờ ở hai mức độ (7px, 11px). Mỗi mô hình đều được chạy thử 3 lần (`seeds: 42, 123, 2026`) với cùng quy trình 80 epoch.

Kết quả tổng hợp bước đầu cho thấy mỗi kiến trúc có thế mạnh riêng: **CA-MS-MobileNetV2** đạt cân bằng tốt và dẫn đầu trên ảnh sạch (**99,45%**) cũng như lóa sáng (**98,52%**) với kích thước rất nhẹ (`2,612M` tham số); **EfficientNet-B0** đạt đỉnh khả năng tổng quát hóa đa miền ở `Test_Enriched` (**89,93%**) nhưng tụt mạnh khi ảnh rung mờ (**54,10%**); còn **ResNet-18** chống chịu tốt nhất dưới nhiễu rung mờ (**75,14%**, trong đó `7px: 80,86%`, `11px: 68,85%`) nhưng đánh đổi kích thước nặng (**42,72 MB**, `11,18M` tham số) và giảm ở miền mới (**85,63%**). `[CHỜ BỔ SUNG KẾT QUẢ CỦA MobileViT-S VÀ KẾT LUẬN MÔ HÌNH TỐI ƯU SAU VÒNG BENCHMARK CÙNG PHẦN CỨNG]`.

---

## PHÂN CÔNG NHIỆM VỤ
| STT | Họ và tên | Nội dung công việc chi tiết |
|---|---|---|
| 1 | Làm chung | Thống nhất pipeline chuẩn (`roi224-v1.0.0.zip`, `fusion_3ch`, 80 epochs × 3 seeds), đối chiếu kết quả và viết báo cáo. |
| 2 | Nguyễn Trung Kiên | Xây dựng quy trình dữ liệu đa nguồn chống rò rỉ, đề xuất **CA-MS-MobileNetV2** (đối chiếu `MobileNetV2`, `CBAM-MobileNetV2`), xây dựng bộ kiểm thử stress test và benchmark tổng hợp. |
| 3 | Phan Thị Như Ngọc | Nghiên cứu, tích hợp và huấn luyện **ResNet-18** (`src/models/resnet18.py`), đánh giá 3 seeds × 6 splits, xuất Grad-CAM/t-SNE và phân tích chuyên môn. |
| 4 | Lê Nguyễn Châu Anh | `[CHỜ BỔ SUNG TÊN THÀNH VIÊN TƯƠNG ỨNG Chizk23 / lemonsodacute]` |
| 5 | Nguyễn Thanh Huyền | `[CHỜ BỔ SUNG TÊN THÀNH VIÊN TƯƠNG ỨNG Chizk23 / lemonsodacute]` |

---

## CHƯƠNG 1. TỔNG QUAN ĐỀ TÀI

### 1.1 Thực trạng
Trong dây chuyền cán thép nóng, tấm thép di chuyển liên tục ở tốc độ cao dưới điều kiện hơi nước, bụi oxit và ánh sáng nhà xưởng thay đổi. Các khuyết tật vi mô trên bề mặt phôi thép nếu không được phát hiện kịp thời sẽ gây lỗi hàng loạt ở các công đoạn gia công tiếp theo. Việc kiểm tra thủ công bằng mắt thường khó đáp ứng tốc độ sản xuất liên tục và dễ sai sót do mệt mỏi thị giác.

Khi ứng dụng thị giác máy tính công nghiệp, bộ dữ liệu chuẩn `NEU-DET` (1.800 ảnh sạch) thường khiến các mô hình CNN bão hòa quanh ngưỡng ~99%, làm mờ sự khác biệt thực chất giữa các kiến trúc. Để đánh giá đúng năng lực mô hình trong điều kiện thực tế, cần kiểm thử thêm khả năng tổng quát hóa sang nguồn ảnh khác và độ bền trước hai nhiễu đặc trưng trên băng chuyền: **nhòe chuyển động (Motion Blur)** và **lóa sáng phản quang (Specular Glare)**.

### 1.2 Tổng quan về bài toán phân loại khuyết tật bề mặt thép
#### 1.2.1 Đặc điểm 6 lớp khuyết tật chuẩn
| Mã | Nhãn chuẩn | Tên tiếng Việt | Đặc điểm hình thái | Nhầm lẫn phổ biến |
| :---: | :--- | :--- | :--- | :--- |
| 0 | `crazing` | Nứt mạng nhện | Mạng vết nứt mảnh, tương phản thấp | Dễ nhầm với `rolled-in_scale` khi bị nhòe |
| 1 | `inclusion` | Tạp chất lẫn xỉ | Đốm/vệt tạp chất theo thớ cán | Dễ nhầm với `scratches` ngắn hoặc `pitted_surface` |
| 2 | `patches` | Mảng bám bề mặt | Vùng loang màu rộng, ranh giới không đều | Dễ mất tương phản khi biến đổi sáng mạnh |
| 3 | `pitted_surface` | Rỗ bề mặt | Cụm lỗ rỗ vi mô kích thước vài pixel | Nhạy cảm với nhiễu hạt |
| 4 | `rolled-in_scale` | Vảy cán ép | Vảy oxit ép dẹt thành dải gồ ghề | Dễ nhầm với `crazing` hoặc `patches` |
| 5 | `scratches` | Vết xước dài | Vệt hằn tuyến tính mảnh kéo dài | Dễ mất thông tin hướng nếu gộp toàn cục |

#### 1.2.2 Hướng tiếp cận các mô hình học sâu
##### 1.2.2.1 Mô hình ResNet-18 (Phan Thị Như Ngọc)
ResNet-18 sử dụng kiến trúc mạng dư 18 lớp với stem tích chập `7×7` (stride 2), `MaxPool 3×3` và các kết nối tắt (Residual Skip Connections) dạng $y = \mathcal{F}(x) + x$ giúp bảo toàn đặc trưng tầng nông và lan truyền gradient ổn định. Sau 4 tầng dư, đặc trưng `512-D` đi qua `Global Average Pooling`, `Dropout(0,2)` và lớp tuyến tính 6 đầu ra (`11,18M` tham số, `1,824G MACs`).

##### 1.2.2.2 Chuỗi mô hình MobileNetV2, CBAM-MobileNetV2 và CA-MS-MobileNetV2 (Nguyễn Trung Kiên)
- **MobileNetV2 (Baseline):** Kiến trúc gọn nhẹ dựa trên khối Inverted Residual và tích chập tách sâu (`2,232M` tham số, `0,326G MACs`).
- **CBAM-MobileNetV2 (Đối chứng):** Bổ sung khối chú ý kênh và không gian CBAM (`2,261M` tham số, `0,327G MACs`).
- **CA-MS-MobileNetV2 (Đề xuất):** Thay tích chập sâu `3×3` đơn tỷ lệ ở Stage 4–6 bằng nhánh chia đôi kênh đa tỷ lệ (`3×3 || 5×5`) kết hợp **Coordinate Attention** (`r=32`) gộp 1D theo hai trục `(H, 1)` và `(1, W)` để giữ thông tin định hướng cho vết xước dài và vết nứt mảnh (`2,612M` tham số, `0,338G MACs`).

##### 1.2.2.3 Mô hình EfficientNet-B0 (`Chizk23`)
EfficientNet-B0 mở rộng cân bằng chiều sâu, chiều rộng và độ phân giải (Compound Scaling), xây dựng từ các khối `MBConv` tích hợp cơ chế **Squeeze-and-Excitation (SE)** và kỹ thuật điều chuẩn **Stochastic Depth (`0,2`)** (`4,015M` tham số, `0,414G MACs`). Mô hình được giữ nguyên kiến trúc chuẩn `torchvision` (`weights=None`), chỉ thay lớp phân loại cuối thành 6 lớp với `dropout = 0,2`.

##### 1.2.2.4 Mô hình MobileViT-S (`lemonsodacute`)
`[CHỜ BỔ SUNG MÔ TẢ CƠ CHẾ MV2 + UNFOLD-TRANSFORMER-FOLD TỪ THÀNH VIÊN 4]`

#### 1.2.3 So sánh bốn hướng tiếp cận
| Tiêu chí | ResNet-18 | CA-MS-MobileNetV2 | EfficientNet-B0 | MobileViT-S |
|---|---|---|---|---|
| **Kiến trúc** | CNN dư chuẩn (stem `7×7`) | Inverted Residual + Multi-Scale | MBConv + Compound Scaling | `[CHỜ BỔ SUNG]` |
| **Cơ chế chú ý** | Không có | Coordinate Attention 1D (Stage 4–6) | Squeeze-and-Excitation (GAP) | `[CHỜ BỔ SUNG]` |
| **Tham số (M)** | 11,180 | **2,612** | 4,015 | `[CHỜ BỔ SUNG]` |
| **MACs (G)** | 1,824 | **0,338** | 0,414 | `[CHỜ BỔ SUNG]` |
| **Điểm nổi bật** | Bền nhất dưới Motion Blur | Cân bằng hiệu năng – độ nhẹ | Tổng quát hóa đa miền tốt nhất | `[CHỜ BỔ SUNG]` |

### 1.3 Mục tiêu và phạm vi đề tài
- Xây dựng bộ dữ liệu đa nguồn chuẩn hóa `roi224-v1.0.0.zip` (`2.850` ROI gốc → `6.600` mẫu train tăng cường), khóa SHA-256 và `0` rò rỉ `origin_id`.
- Huấn luyện từ đầu và đối chiếu công bằng trên cùng cấu hình 80 epochs × 3 seeds (`42, 123, 2026`), đánh giá trên `Val`, `NEU_Clean`, `Test_Enriched`, `Test_Glare` và `Test_Blur` (`7px`, `11px`).

### 1.4 Khái quát hóa bài toán
Bài toán phân loại đa lớp, đơn nhãn trên 6 lớp khuyết tật bề mặt thép, đầu vào `3 × 224 × 224` (`fusion_3ch`), đầu ra là vector 6 xác suất sau `Softmax`.

---

## CHƯƠNG 2. DỮ LIỆU VÀ PHƯƠNG PHÁP NGHIÊN CỨU

### 2.1 Quy trình thu thập, làm giàu và kiểm toán dữ liệu
- **Nguồn dữ liệu:** Tổng hợp từ **NEU-DET** (1.800 ảnh, 300 ảnh/lớp), bổ sung chọn lọc **Severstal Steel** (700 ROI đơn nhãn cho 4 lớp `crazing`, `patches`, `pitted_surface`, `scratches`) và **X-SDD** (350 ảnh cho 2 lớp `inclusion`, `rolled-in_scale`), đạt **2.850 ROI gốc** (475 ảnh/lớp, tăng +58,3%).
- **Phân chia tập chống rò rỉ:** Chia phân tầng theo `origin_id` trước khi tăng cường dữ liệu:
  - `Train raw`: 1.938 ảnh (323 ảnh/lớp) → tăng cường xoay/lật bằng đệm phản chiếu `cv2.BORDER_REFLECT_101` thành **6.600 ảnh** (`1.100 ảnh/lớp`).
  - `Val`: **342 ảnh** (57 ảnh/lớp).
  - `Test_NEU_Clean`: **360 ảnh** (60 ảnh/lớp).
  - `Test_Enriched`: **210 ảnh** (35 ảnh/lớp, nguồn ngoài NEU).
  - `Test_Glare`: **360 ảnh** (từ `NEU_Clean` với nhiễu lóa Gaussian `amplitude=0,35, sigma=45`).
  - `Test_Blur`: **720 ảnh** (gộp 360 ảnh `7px` và 360 ảnh `11px` từ `NEU_Clean`).
- **Kiểm toán:** Toàn bộ 11 file CSV được khóa bằng `MANIFEST_LOCK.json` (SHA-256), xác nhận **0 trùng lặp `origin_id`** giữa các tập.

### 2.2 Tiền xử lý `fusion_3ch`
Thay vì lặp lại 3 kênh ảnh xám giống nhau, mỗi ảnh `224 × 224` được xếp chồng thành 3 kênh đặc trưng miền `[Grayscale | CLAHE (clipLimit=2.0, 8×8) | Bilateral + Sobel Edge]` và chuẩn hóa theo mean/std tính riêng trên tập `train`.

### 2.3 Cấu hình huấn luyện đồng nhất
Tất cả các mô hình tuân thủ cùng siêu tham số chuẩn (`weights=None`, 80 epochs, `seeds = [42, 123, 2026]`, `batch_size = 32`, `AdamW` với `lr = 0,001`, `weight_decay = 0,0005`, warmup 5 epoch + cosine `eta_min = 1e-5`, `CrossEntropyLoss` với `label_smoothing = 0,05`, `grad_clip_norm = 2,0`, `early_stopping_patience = 0`).

- **ResNet-18 (Phan Thị Như Ngọc):** Cài đặt tại `src/models/resnet18.py`, dùng `LambdaLR`, `dropout = 0,2`, chọn best checkpoint theo `Val Macro-F1` (hòa chọn `Val Loss` thấp hơn).
- **MobileNetV2 / CBAM / CA-MS (Nguyễn Trung Kiên):** Cài đặt tại `src/models/{mobilenet_v2_base,cbam_mobilenet_v2,ca_ms_mobilenet_v2}.py`, `dropout = 0,2`, `width_mult = 1,0`.
- **EfficientNet-B0 (`Chizk23`):** Cài đặt tại `efficientnet_steel.py`, giữ nguyên `dropout = 0,2` và `stochastic_depth_prob = 0,2`, huấn luyện với AMP FP16 trên Tesla T4.
- **MobileViT-S (`lemonsodacute`):** `[CHỜ BỔ SUNG SAU KHI CHẠY XONG 3 SEEDS × 80 EPOCHS]`

---

## CHƯƠNG 3. THỰC NGHIỆM VÀ ĐÁNH GIÁ KẾT QUẢ

### 3.1 Thực nghiệm 1: ResNet-18 (Phan Thị Như Ngọc)
ResNet-18 hoàn tất 80 epoch cho cả 3 seeds (`42, 123, 2026`), best checkpoint lần lượt tại epoch 18 (`97,08%`), epoch 9 (`97,06%`) và epoch 76 (`96,79%`).

**Bảng 3.1. Hiệu suất của ResNet-18 qua 3 seeds (Mean ± Std %)**
| Tập đánh giá | Accuracy (%) | Macro-F1 (%) | Macro-Precision (%) | Macro-Recall (%) |
|---|---|---|---|---|
| `Val` | 96,98 ± 0,17 | 96,97 ± 0,16 | 97,00 ± 0,16 | 96,98 ± 0,17 |
| `NEU_Clean` | 99,17 ± 0,56 | **99,17 ± 0,55** | 99,20 ± 0,52 | 99,17 ± 0,56 |
| `Test_Glare` | 97,50 ± 1,55 | **97,50 ± 1,55** | 97,63 ± 1,47 | 97,50 ± 1,55 |
| `Test_Enriched` | 85,87 ± 2,79 | **85,63 ± 2,70** | 86,30 ± 2,14 | 85,87 ± 2,79 |
| `Test_Blur` (gộp) | 78,56 ± 1,89 | **75,14 ± 1,38** | 87,27 ± 1,45 | 78,56 ± 1,89 |
| `Test_Blur_7px` | 83,33 ± 0,96 | **80,86 ± 2,07** | 89,79 ± 0,93 | 83,33 ± 0,96 |
| `Test_Blur_11px` | 73,80 ± 3,36 | **68,85 ± 3,16** | 68,49 ± 1,90 | 73,80 ± 3,36 |

**Bảng 3.2. F1-score (%) theo từng lớp của ResNet-18 (Mean ± Std)**
| Lớp khuyết tật | `NEU_Clean` | `Test_Glare` | `Test_Enriched` | `Test_Blur_7px` | `Test_Blur_11px` |
|---|---|---|---|---|---|
| `crazing` | 99,45 ± 0,48 | 98,10 ± 1,22 | 92,64 ± 3,53 | 33,53 ± 18,66 | **0,00 ± 0,00** |
| `inclusion` | 98,08 ± 1,21 | 96,59 ± 1,79 | 93,27 ± 3,45 | 92,57 ± 3,94 | 81,80 ± 5,90 |
| `patches` | 99,44 ± 0,49 | 97,11 ± 2,23 | 83,30 ± 2,57 | 97,40 ± 2,35 | 91,53 ± 2,29 |
| `pitted_surface` | 99,16 ± 0,85 | 95,96 ± 2,79 | 76,74 ± 5,80 | 94,24 ± 4,04 | 82,11 ± 5,65 |
| `rolled-in_scale` | 100,00 ± 0,00 | 98,87 ± 1,31 | 99,05 ± 0,83 | 70,83 ± 2,62 | 63,64 ± 1,04 |
| `scratches` | 98,88 ± 0,50 | 98,36 ± 1,42 | **68,79 ± 4,40** | 96,57 ± 0,89 | 93,99 ± 4,51 |

*(Chèn hình `learning_seed*.png`, `confusion_seed*.png`, `gradcam_seed*.png`, `tsne_seed*.png` từ `reports/resnet18/scratch_run01/figures/`)*

**Nhận xét:** Nhờ stem `7×7` (trường tiếp nhận rộng ngay tầng đầu), kết nối tắt bảo toàn đặc trưng tầng nông và dung lượng `11,18M` tham số, ResNet-18 dẫn đầu nhóm dưới Motion Blur (`75,14%`; `7px: 80,86%`; `11px: 68,85%`), giữ vững `scratches` (`93,99%`) và `patches` (`91,53%`) ngay cả ở `11px`. Tuy nhiên, ở `11px`, vết nứt mảnh của `crazing` bị nhòe thành dải vân giống `rolled-in_scale` (ví dụ seed 42: 59/60 mẫu `crazing` bị đoán nhầm thành `rolled-in_scale`), khiến `crazing` sụp về `0,00%`. Đồng thời, ResNet-18 tụt xuống `85,63%` ở `Test_Enriched` (yếu ở `scratches` `68,79%`, `pitted_surface` `76,74%`) và có kích thước nặng (`42,72 MB`, `1,824G MACs`).

---

### 3.2 Thực nghiệm 2: Chuỗi MobileNetV2, CBAM-MobileNetV2 và CA-MS-MobileNetV2 (Nguyễn Trung Kiên)
*(Số liệu trích từ `reports/tables/table2_main_comparison.md` và `table4_stress_test.md` trên GPU RTX 3050 Laptop)*

| Mô hình | Params (M) | MACs (G) | Val F1 (%) | `NEU_Clean` F1 (%) | `Test_Enriched` F1 (%) | `Test_Blur` F1 (%) | `Test_Glare` F1 (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `MobileNetV2` | 2,232 | 0,326 | 97,27 ± 0,61 | 98,44 ± 1,50 | 87,50 ± 2,23 | 58,44 ± 8,29 | 97,60 ± 1,27 |
| `CBAM-MobileNetV2` | 2,261 | 0,327 | 96,00 ± 0,17 | 98,79 ± 0,65 | 84,57 ± 1,38 | 62,16 ± 10,68 | 95,58 ± 2,71 |
| `CA-MS-MobileNetV2` | 2,612 | 0,338 | 96,88 ± 0,17 | **99,45 ± 0,28** | **87,75 ± 2,96** | 62,01 ± 1,18 | **98,52 ± 0,70** |

**Nhận xét:** `CA-MS-MobileNetV2` dẫn đầu tuyệt đối trên `NEU_Clean` (`99,45%`) và `Test_Glare` (`98,52%`), đồng thời giảm độ lệch chuẩn ở `Test_Blur` xuống còn `1,18%` (so với `10,68%` của CBAM và `8,29%` của Baseline) và giữ vững `53,37 ± 1,97%` ở `Blur 11px` với kích thước file chỉ `10,25 MB`.

---

### 3.3 Thực nghiệm 3: EfficientNet-B0 (`Chizk23`)
*(Số liệu trích từ `REPORT_EFFICIENTNET_B0.md` và `tables/per_class_mean_std.md` trên Tesla T4)*

**Bảng 3.x. Hiệu suất của EfficientNet-B0 qua 3 seeds (Mean ± Std %)**
| Tập đánh giá | Accuracy (%) | Macro-F1 (%) | Macro-Precision (%) | Macro-Recall (%) |
|---|---|---|---|---|
| `Val` | 97,47 ± 0,45 | **97,47 ± 0,45** | 97,51 ± 0,42 | 97,47 ± 0,45 |
| `NEU_Clean` | 99,07 ± 0,42 | 99,07 ± 0,42 | 99,10 ± 0,42 | 99,07 ± 0,42 |
| `Test_Enriched` | 90,00 ± 1,43 | **89,93 ± 1,44** | 90,06 ± 1,37 | 90,00 ± 1,43 |
| `Test_Glare` | 97,13 ± 1,12 | 97,12 ± 1,15 | 97,24 ± 1,07 | 97,13 ± 1,12 |
| `Test_Blur` (gộp) | 58,98 ± 7,49 | **54,10 ± 7,51** | 61,33 ± 2,11 | 58,98 ± 7,49 |
| `Test_Blur_7px` | 69,26 ± 5,52 | 63,94 ± 5,21 | 65,90 ± 2,16 | 69,26 ± 5,52 |
| `Test_Blur_11px` | 48,70 ± 9,50 | 42,74 ± 11,49 | 53,92 ± 7,44 | 48,70 ± 9,50 |

**Nhận xét:** EfficientNet-B0 (`4,015M` tham số, `0,414G MACs`, độ trễ `8,30 ms` đo trên Tesla T4) đạt đỉnh trên `Val` (`97,47%`) và khả năng tổng quát hóa đa miền `Test_Enriched` (`89,93 ± 1,44%`, nổi bật ở `inclusion` `99,06%`, `rolled-in_scale` `99,03%`, `patches` `90,89%`) nhờ Compound Scaling kết hợp Stochastic Depth `0,2` giúp chống overfitting. Tuy nhiên, mô hình suy giảm mạnh nhất trước Motion Blur (`54,10 ± 7,51%`; `crazing = 0,00%` ngay từ `7px`) do phép gộp toàn cục Global Average Pooling trong khối SE làm mất thông tin định hướng không gian của các vết nứt mảnh khi bị nhòe, trái ngược với cơ chế gộp 1D theo hai trục `(H, 1)` và `(1, W)` của Coordinate Attention.

---

### 3.4 Thực nghiệm 4: MobileViT-S (`lemonsodacute`)
`[CHỜ BỔ SUNG SAU KHI THÀNH VIÊN 4 HOÀN THÀNH CHẠY ĐỦ 3 SEEDS × 80 EPOCHS]`

---

### 3.5 So sánh và nhận xét tổng hợp
**Bảng 3.x. Đối chiếu sơ bộ các mô hình đã hoàn tất (lưu ý: độ trễ đang đo trên phần cứng riêng, cần thay bằng bảng same-device latency sau khi Kiên chạy gộp)**
| Mô hình | Params (M) | MACs (G) | `Val` F1 (%) | `NEU_Clean` F1 (%) | `Test_Enriched` F1 (%) | `Test_Blur` F1 (%) | `Test_Glare` F1 (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `MobileNetV2` | 2,232 | 0,326 | 97,27 ± 0,61 | 98,44 ± 1,50 | 87,50 ± 2,23 | 58,44 ± 8,29 | 97,60 ± 1,27 |
| `CBAM-MobileNetV2` | 2,261 | 0,327 | 96,00 ± 0,17 | 98,79 ± 0,65 | 84,57 ± 1,38 | 62,16 ± 10,68 | 95,58 ± 2,71 |
| `CA-MS-MobileNetV2` | 2,612 | 0,338 | 96,88 ± 0,17 | **99,45 ± 0,28** | 87,75 ± 2,96 | 62,01 ± 1,18 | **98,52 ± 0,70** |
| `EfficientNet-B0` | 4,015 | 0,414 | **97,47 ± 0,45** | 99,07 ± 0,42 | **89,93 ± 1,44** | 54,10 ± 7,51 | 97,12 ± 1,15 |
| `ResNet-18` | 11,180 | 1,824 | 96,97 ± 0,16 | 99,17 ± 0,55 | 85,63 ± 2,70 | **75,14 ± 1,38** | 97,50 ± 1,55 |
| `MobileViT-S` | `[CHỜ]` | `[CHỜ]` | `[CHỜ]` | `[CHỜ]` | `[CHỜ]` | `[CHỜ]` | `[CHỜ]` |

`[CHỜ BỔ SUNG: Bảng same-device latency trên cùng GPU chuẩn, hình Grad-CAM đặt cạnh nhau và phân tích tổng kết sau khi có kết quả MobileViT-S]`

---

## CHƯƠNG 4. TRIỂN KHAI ỨNG DỤNG / DEMO
`[CHỜ BỔ SUNG TỪ NOTEBOOK 02_Demo_Upload_Inspect.ipynb HOẶC GIAO DIỆN DEMO CỦA NHÓM]`

---

## CHƯƠNG 5. KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN
`[CHỜ BỔ SUNG SAU KHI CÓ ĐẦY ĐỦ KẾT QUẢ MOBILEVIT-S VÀ BẢNG SAME-DEVICE BENCHMARK]`

---

## TÀI LIỆU THAM KHẢO
1. He, K., Zhang, X., Ren, S., & Sun, J. (2016). *Deep Residual Learning for Image Recognition*. CVPR.
2. Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., & Chen, L.-C. (2018). *MobileNetV2: Inverted Residuals and Linear Bottlenecks*. CVPR.
3. Hou, Q., Zhou, D., & Feng, J. (2021). *Coordinate Attention for Efficient Mobile Network Design*. CVPR.
4. Woo, S., Park, J., Lee, J.-Y., & Kweon, I. S. (2018). *CBAM: Convolutional Block Attention Module*. ECCV.
5. Tan, M., & Le, Q. (2019). *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks*. ICML.
6. `[CHỜ BỔ SUNG: Mehta & Rastegari (2022) MobileViT, và nguồn bộ dữ liệu NEU-DET, Severstal Steel, X-SDD]`
