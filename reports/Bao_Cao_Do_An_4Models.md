# PHÂN LOẠI KHUYẾT TẬT VI MÔ BỀ MẶT THÉP CÁN NÓNG TRÊN BĂNG CHUYỀN: NGHIÊN CỨU ĐỐI CHỨNG ĐA HỌ KIẾN TRÚC VÀ ĐỀ XUẤT CA-MS-MOBILENETV2 V2

**Tên đề tài tiếng Anh:** *Hot-Rolled Steel Surface Micro-Defect Classification on High-Speed Conveyor Belts: A Multi-Family Comparative Study and Lightweight CA-MS-MobileNetV2 v2*

**Học phần:** Đồ án Môn học Học máy và Ứng dụng  
**Đối tượng dữ liệu:** 6 lớp khuyết tật chuẩn công nghiệp (`NEU-DET`, `Severstal Steel`, `X-SDD`)  
**Môi trường chuẩn hóa Benchmark đồng nhất:** Python 3.11.9 | PyTorch 2.6.0+cu124 | NVIDIA GeForce RTX 3050 Laptop GPU (`21` checkpoints, `3` seeds `42, 123, 2026`)  
**Thời điểm hoàn thiện:** Tháng 12/2026

---

## BẢNG PHÂN CÔNG THÀNH VIÊN VÀ KHO LƯU TRỮ ĐỘC LẬP

Toàn bộ nhóm 4 thành viên cùng thực thi trên **một bộ chuẩn dữ liệu và hợp đồng công bằng duy nhất** (`roi224-v1.0.0`, `fusion_3ch`, huấn luyện từ đầu `80` epoch, `batch_size=32`, `AdamW`, `3` hạt giống ngẫu nhiên), trong đó mỗi thành viên phụ trách độc lập một họ kiến trúc với thiên kiến quy nạp (Inductive Bias) khác nhau:

| STT | Họ và Tên Sinh viên | Lớp Sinh hoạt | Mô hình & Vai trò Khoa học | Kho Lưu trữ / Nhánh GitHub Độc lập |
| :---: | :--- | :---: | :--- | :--- |
| `1` | **Nguyễn Trung Kiên** | `23T_Nhat1` | **CA-MS-MobileNetV2 v2 (`V2-D`)** + Chuỗi đối chứng nội bộ (`MobileNetV2`, `CBAM-MobileNetV2`, `CA-MS v1`), pipeline dữ liệu & Unified Benchmark | `https://github.com/codebypython/vision-attention-ml` (nhánh `feat/ca-ms-v2`) |
| `2` | **Phan Thị Như Ngọc** | `23T_Nhat1` | **ResNet-18** (Họ Classic Heavy Residual CNN — `11.18M`, Stem `7x7`) | `https://github.com/nhungoc16005/vision-attention-ml/tree/feat/resnet18` (Release `resnet18-v1.0.0`) |
| `3` | **Nguyễn Thanh Huyền** | `23T_Nhat2` | **EfficientNet-B0** (Họ Compound-Scaled MBConv + SE — `4.02M`) | `https://github.com/Chizk23/efficientnet_b0_results` (nhánh `main`) |
| `4` | **Lê Nguyễn Châu Anh** | `23T_Nhat2` | **MobileViT-S** (Họ Hybrid CNN–Vision Transformer — `4.93M`) | `https://github.com/lemonsodacute/vision-attention-ml/tree/codex/mobilevit-s-colab` (Release `mobilevit-s-bs32-3seeds-80ep`) |

---

## TÓM TẮT ĐỀ TÀI (ABSTRACT)

Kiểm tra chất lượng (QC) tự động bề mặt thép cán nóng trên dây chuyền sản xuất tốc độ cao (`10 - 20 m/s`) đòi hỏi mô hình thị giác máy tính phải giải quyết đồng thời ba áp lực kỹ thuật: (i) độ trễ suy luận tính bằng mili-giây trên phần cứng biên; (ii) độ lệch hình thái lớn giữa các khuyết tật vi mô (`pitted_surface`, `crazing`) và vết xước kéo dài (`scratches`) hoặc mảng bám (`patches`); và (iii) nhiễu khắc nghiệt của nhà xưởng gồm nhòe chuyển động (`Motion Blur`) và lóa sáng cục bộ (`Specular Glare`). Mặt khác, bộ dữ liệu chuẩn `NEU-DET` (`1,800` ảnh sạch) dễ dẫn đến bão hòa hiệu năng quanh `99%`, che lấp khác biệt thực chất giữa các kiến trúc.

Đồ án giải quyết bài toán trên qua ba trụ cột:
1. **Làm giàu Dữ liệu Đa nguồn Chống Rò rỉ (`NEU-DET + Severstal + X-SDD`) & Hợp nhất 3 Kênh Miền (`fusion_3ch`):** Mở rộng từ `1,800` lên `2,850` ROI gốc (`475` ảnh/lớp, `+58.3%`), khóa cứng tập chia bằng mã băm `SHA256` trước khi tăng cường xoay/lật đệm phản chiếu gương `BORDER_REFLECT_101` (`6,600` ảnh huấn luyện, `0` rò rỉ `origin_id`), đồng thời hợp nhất `[Grayscale | CLAHE | Bilateral+Sobel]` tại đầu vào.
2. **Nghiên cứu Đối chứng Công bằng 4 Họ Kiến trúc (21 Checkpoints, 3 Seeds `42, 123, 2026`):** Đánh giá toàn diện bốn họ kiến trúc độc lập (`ResNet-18`, `EfficientNet-B0`, `MobileViT-S`, `CA-MS-MobileNetV2 v2`) cùng ba mốc nội bộ (`MobileNetV2`, `CBAM-MobileNetV2`, `CA-MS-MobileNetV2 v1`) trên **cùng một phần cứng** (`NVIDIA RTX 3050` và `CPU`) với cùng đơn vị `MACs (G)` từ `thop`.
3. **Kiến trúc Đề xuất `CA-MS-MobileNetV2 v2 (V2-D)`:** Nâng cấp `CA-MS v1` bằng ba cải tiến nhắm đúng điểm nghẽn: (a) **Anti-Aliased Wide Stem + `BlurPool2d`** khử aliasing khi giảm độ phân giải; (b) **tích chập sâu đa tỷ lệ tái tham số hóa `RepMSDW`** (`5x5 + 3x3 + 1x5 + 5x1 + Identity` trên `100%` kênh khi train, gộp đại số qua `switch_to_deploy()` thành duy nhất `1` lớp `DWConv 5x5` khi suy luận với sai số `<= 3.58e-7`) đặt tại **Stage 3–6**; và (c) **`FastCoordinateAttention`** dùng `Hardswish`/`Hardsigmoid` gốc của PyTorch kết hợp `width_mult = 1.10` và khóa `last_channel = 1280`.

Kết quả thực nghiệm chuẩn hóa đồng nhất qua `3` hạt giống (`Mean +/- Std`, `ddof = 1`) chứng minh cấu trúc đánh đổi Pareto rõ nét:
- **`CA-MS-MobileNetV2 v2 (V2-D)` (`3.125M` tham số, `0.457G` MACs, `.pth` `13.19 MB`, `14.01 ms` GPU RTX 3050 / `10.04 ms` Tesla T4):** Dẫn đầu tuyệt đối cả `Val Macro-F1` (**`98.25 +/- 0.29%`**), `Test_NEU_Clean` (**`99.91 +/- 0.16%`**, với `2/3` seeds đạt `100.00%`), `Test_Glare` (**`98.89 +/- 0.00%`**), `Glare 0.50` (`96.68%`) và chất lượng cụm đặc trưng trên `Test_NEU_Clean` (`Silhouette = 0.8740`, `DBI = 0.1964`, `ROC-AUC = 1.0000`, `PR-AP = 1.0000`). So với `CA-MS v1`, phiên bản `V2-D` tăng **`+7.84 pp`** trên `Test_Blur` (`69.85 +/- 3.63%` vs `62.01%`) và giảm độ trễ GPU từ `15.98 ms` xuống `14.01 ms`. So với `EfficientNet-B0` (`4.015M`) và `MobileViT-S` (`4.929M`), `V2-D` nhẹ hơn `22% - 37%` tham số nhưng vượt **`+15.75 pp`** và **`+15.88 pp`** trên `Test_Blur`.
- **`ResNet-18` (`11.180M`, `1.824G` MACs, `3.14 ms` GPU):** Vô địch chịu nhòe chuyển động (`Test_Blur = 75.14 +/- 1.38%`), nhưng đánh đổi kích thước gấp `3.58x` (`42.72 MB`) và `Test_Enriched` thấp hơn (`85.63%`).
- **`EfficientNet-B0` (`4.015M`, `0.414G` MACs, `11.16 ms` GPU):** Dẫn đầu sát nút trên `Test_Enriched` (**`89.93 +/- 1.44%`** vs `89.04 +/- 1.20%` của `V2-D`), nhưng rất mong manh trước `Motion Blur` (`54.10 +/- 7.51%`, lớp `crazing` sụp về `0.00%` ở cả `7 px` và `11 px`).
- **`MobileViT-S` (`4.929M`, `1.420G` MACs, `11.90 ms` GPU / `72.80 ms` CPU):** Đạt `98.70%` trên `NEU_Clean` nhưng tụt mạnh trên `Enriched` (`80.22%`) và `Blur` (`53.97%`), khẳng định hạn chế thiếu thiên kiến quy nạp không gian của nhánh Transformer lai khi huấn luyện từ đầu trên tập dữ liệu công nghiệp cỡ vừa (`6,600` ảnh).

---

## CHƯƠNG 1. GIỚI THIỆU ĐỀ TÀI

### 1.1. Bối cảnh Kiểm tra Chất lượng Công nghiệp
Trong dây chuyền cán thép nóng hiện đại, phôi thép di chuyển liên tục qua các giá cán ở tốc độ `10 - 20 m/s` trong điều kiện nhiệt độ cao, hơi nước, bụi oxit và góc chiếu sáng thay đổi liên tục. Kiểm tra thủ công bằng mắt thường không thể đáp ứng nhịp độ sản xuất liên tục và dễ sai sót do mệt mỏi thị giác. Việc triển khai camera công nghiệp kết hợp mạng nơ-ron học sâu đặt ra yêu cầu cân bằng chặt chẽ giữa độ chính xác phân loại đa tỷ lệ, khả năng chống chịu suy giảm chất lượng ảnh (nhòe chuyển động, lóa đèn) và ngân sách tham số/phép tính (`MACs`) gọn nhẹ.

### 1.2. Đặc thù 6 Lớp Khuyết tật Chuẩn (`NEU-DET` Taxonomy)

| ID | Nhãn chuẩn | Tên tiếng Việt | Hình thái vật lý & Thách thức thị giác | Cặp lớp dễ nhầm lẫn |
| :---: | :--- | :--- | :--- | :--- |
| `0` | `crazing` | Nứt mạng nhện | Mạng đường nứt mảnh đan xen, tương phản thấp trong vùng thép tối | `rolled-in_scale` khi ảnh bị nhòe ngang |
| `1` | `inclusion` | Tạp chất lẫn xỉ | Đốm/vệt tạp chất tối màu nằm theo phương cán | `scratches` ngắn hoặc `pitted_surface` lớn |
| `2` | `patches` | Mảng bám bề mặt | Vùng loang diện tích rộng, ranh giới không đều, phụ thuộc sắc độ nền | `rolled-in_scale` nếu cân bằng sáng quá gắt |
| `3` | `pitted_surface` | Rỗ bề mặt | Cụm lỗ rỗ vi mô vài pixel phân tán cục bộ | Nhạy cảm cao với nhiễu hạt do CLAHE khuếch đại |
| `4` | `rolled-in_scale` | Vảy cán ép | Vảy oxit ép dẹt thành dải gồ ghề | `crazing` hoặc `patches` |
| `5` | `scratches` | Vết xước dài | Vệt tuyến tính mảnh kéo dài xuyên khung ảnh | Mất thông tin định hướng nếu chỉ dùng Global Pooling |

### 1.3. Động lực Nghiên cứu Đối chứng 4 Họ Kiến trúc
Thay vì chỉ thử nghiệm một mô hình đơn lẻ, đồ án thiết kế bài toán đối chứng công bằng giữa **4 họ kiến trúc đại diện cho 4 triết lý trích xuất đặc trưng khác nhau**:
1. **Classic Heavy Residual CNN (`ResNet-18`):** Kiểm chứng sức mạnh của stem `7x7` + `MaxPool` và các khối tích chập chuẩn dư dung lượng lớn (`11.18M`) trước nhiễu nhòe chuyển động.
2. **Compound-Scaled Depthwise + SE (`EfficientNet-B0`):** Kiểm chứng hiệu quả của tỷ lệ mở rộng cân bằng (`MBConv` + `Squeeze-and-Excitation` + `Stochastic Depth 0.2`) trên dữ liệu đa nguồn ngoài miền.
3. **Hybrid CNN–Vision Transformer (`MobileViT-S`):** Kiểm chứng xem cơ chế Global Self-Attention kết hợp `MV2` có bù đắp được nhược điểm trường nhìn cục bộ khi huấn luyện từ đầu trên `6,600` ảnh hay bị giới hạn bởi tính "khát dữ liệu" của Transformer.
4. **Proposed Lightweight Coordinate-Attentive Multi-Scale CNN (`CA-MS-MobileNetV2 v2`):** Khắc phục trực tiếp các điểm nghẽn đã đo được ở bản `v1` để đạt mô hình biên siêu nhẹ (`3.125M`) nhưng bền bỉ vượt trội trước cả lóa sáng lẫn nhòe chuyển động.

---

## CHƯƠNG 2. CƠ SỞ LÝ THUYẾT VÀ KIẾN TRÚC CÁC MÔ HÌNH

### 2.1. Ba Họ Kiến trúc Đối chứng Độc lập
1. **`ResNet-18` (`512-D` feature head):** Sử dụng lớp đầu vào `Conv 7x7 stride=2` theo sau bởi `MaxPool 3x3 stride=2` và `4` tầng Residual (`[2, 2, 2, 2]` khối `BasicBlock 3x3`), kết thúc bằng `Dropout(0.2) + Linear(512, 6)`. Trường nhìn rộng ngay từ tầng đầu giúp chống chọi tốt khi biên mảnh bị làm mờ, nhưng tiêu tốn `11.180M` tham số và `1.824G` MACs.
2. **`EfficientNet-B0` (`1280-D` feature head):** Xây dựng từ các khối `MBConv` với nhân `3x3` và `5x5`, tích hợp `Squeeze-and-Excitation (SE)` dùng `Global Average Pooling` để tái trọng số kênh và `Stochastic Depth (p=0.2)`. Tuy nhiên, phép gộp toàn cục trong `SE` làm triệt tiêu thông tin tọa độ không gian `(X, Y)` cần thiết cho vết nứt mảnh.
3. **`MobileViT-S` (`640-D` feature head):** Kết hợp các khối `MobileNetV2` ở tầng nông với khối `MobileViT` (`Local Conv -> Unfold -> Transformer Encoder -> Fold -> Fusion`) ở các tầng sâu (`4.929M` tham số, `1.420G` MACs).

### 2.2. Chuỗi Tiến hóa Kiến trúc Đề xuất: `MobileNetV2 -> CBAM -> CA-MS v1 -> CA-MS v2 (V2-D)`
- **`MobileNetV2` (Baseline, `2.232M`):** Dùng khối `InvertedResidual` (`1x1 Expand -> 3x3 DWConv -> 1x1 Linear Bottleneck`) nhằm giảm phép tính, nhưng chỉ có trường nhìn cố định `3x3` và không có cơ chế chú ý lọc nền thép nhiễu.
- **`CBAM-MobileNetV2` (Reference, `2.261M`):** Gắn thêm `Channel Attention` (`GAP + GMP`) và `Spatial Attention 7x7`. Tuy nhiên, phép `GAP/GMP` làm mờ vị trí tọa độ dài, còn cấu trúc song song làm tăng độ trễ suy luận trên GPU (`17.71 ms`).
- **`CA-MS-MobileNetV2 v1` (`2.612M`, Stage 4–6):** Thay `DWConv 3x3` bằng nhánh chia đôi kênh `3x3 || 5x5` (`Channel-Split`) và thay `CBAM` bằng `Coordinate Attention (CA)` phân rã gộp `1D` theo trục `(H, 1)` và `(1, W)`.
- **Chẩn đoán 3 điểm nghẽn từ thực nghiệm `v1` và Thiết kế `CA-MS-MobileNetV2 v2 (V2-D)` (`3.125M`, `0.457G` MACs):**
  Từ dữ liệu cắt bỏ ở `v1`, nhóm phát hiện: (i) chia đôi kênh `3x3 || 5x5` làm giảm dung lượng từng nhánh (`MS-DW Only` tụt `Blur F1` xuống `48.60%`); (ii) stem `3x3 stride=2` gây aliasing tần số cao khiến lớp `crazing` sụp trên `Test_Blur`; và (iii) hàm `h_swish` tự viết lặp lại làm tăng chi phí kernel trên GPU. Để giải quyết triệt để, **`CA-MS-MobileNetV2 v2 (V2-D)`** tích hợp 3 cải tiến:
  1. **Anti-Aliased Wide Stem + `BlurPool2d`:** Dùng bộ lọc thông thấp cố định `[1, 2, 1]` 2D chuẩn hóa (`0` tham số học) trước mọi bước giảm kích thước `stride=2`, kết hợp stem `Conv 3x3 -> BlurPool2d -> DWConv 5x5` nhằm bảo toàn cấu trúc vết nứt tầm trung khi ảnh bị nhòe.
  2. **Tích chập Sâu Đa tỷ lệ Tái tham số hóa `RepMSDW` tại Stage 3–6 (`56x56` đến `14x14`):** Lúc huấn luyện, chạy song song `5` nhánh trên **100% số kênh mở rộng**: `DW 5x5 + BN`, `DW 3x3 + BN`, hai nhánh bất đối xứng định hướng `DW 1x5 + BN` và `DW 5x1 + BN`, cùng nhánh `Identity + BN` (khi `stride=1`). Khi triển khai (`switch_to_deploy()`), toàn bộ 5 nhánh được hợp nhất đại số trong `float64` thành **duy nhất 1 lớp `DWConv 5x5` có bias** (kiểm chứng sai số tuyệt đối `<= 3.58e-7`), triệt tiêu hoàn toàn lệnh `chunk/cat` và giảm độ trễ GPU. Việc mở rộng `RepMSDW` lên **Stage 3 (`56x56`)** giữ lại thông tin vết nứt mảnh trước khi nén độ phân giải.
  3. **`FastCoordinateAttention` & Mở rộng `width_mult = 1.10` (Khóa `last_channel = 1280`):** Thay `h_swish`/`sigmoid` thủ công bằng `nn.Hardswish` và `nn.Hardsigmoid` gốc PyTorch, tăng nhẹ bề rộng lên `width_mult = 1.10` nhưng khóa cứng đầu ra `conv_head = 1280` để vừa giữ kích thước `3.125M` (nhẹ hơn `EfficientNet-B0` `4.015M`) vừa tương thích không gian `1280-D`.

![Sơ đồ kiến trúc CA-MS-MobileNetV2](figures/fig01_architecture_overview.png)

---

## CHƯƠNG 3. DỮ LIỆU, TIỀN XỬ LÝ VÀ HỢP ĐỒNG CÔNG BẰNG THỰC NGHIỆM

### 3.1. Làm giàu Dữ liệu Đa nguồn và Khóa Chống Rò rỉ (`Zero Data Leakage`)
Bộ dữ liệu gốc `NEU-DET` chỉ có `1,800` ảnh (`300` ảnh/lớp, `200x200`). Nhóm tích hợp thêm `Severstal Steel` (`700` ROI đơn nhãn sạch thuộc 4 lớp `crazing`, `patches`, `pitted_surface`, `scratches`, lọc `area >= 256 px` và `max(w, h) <= 384 px`) và `X-SDD` (`350` ảnh bổ khuyết 2 lớp `inclusion` và `rolled-in_scale`), nâng tổng nguồn gốc lên **`2,850` ảnh (`475` ảnh/lớp, `+58.3%`)**.

Quy trình chia tập phân tầng khóa cứng tập `Val` (`342`), `Test_NEU_Clean` (`360`) và `Test_Enriched` (`210`) **trước khi** tăng cường dữ liệu xoay/lật bằng đệm phản chiếu gương `cv2.BORDER_REFLECT_101` (loại bỏ hoàn toàn viền đen giả của zero-padding), tạo ra `6,600` ảnh `train_aug.csv` (`1,100` ảnh/lớp). Toàn bộ `11` tệp manifest CSV được khóa bằng mã băm `SHA256` trong `MANIFEST_LOCK.json` với `0` trùng lặp `origin_id` giữa tập train và các tập val/test.

![Phân bố dữ liệu đa nguồn và chống rò rỉ](figures/fig03_dataset_distribution_enrichment.png)

### 3.2. Hợp nhất 3 Kênh Đặc trưng Miền (`fusion_3ch`)
Thay vì lặp lại 3 kênh xám giống nhau (`gray_3ch`) hoặc áp CLAHE cho cả 3 kênh (làm khuếch đại nhiễu hạt ở `pitted_surface`), đầu vào `(3, 224, 224)` kết hợp ba góc nhìn bổ trợ:
- **Kênh 0 (`Grayscale`):** Giữ sắc độ nền tự nhiên giúp phân biệt `patches` và `rolled-in_scale`.
- **Kênh 1 (`CLAHE`, `clipLimit=2.0`, `8x8`):** Tăng cường tương phản cục bộ cho vết nứt mảnh `crazing` và `scratches`.
- **Kênh 2 (`Bilateral d=5 + Sobel`):** Lọc mịn nhiễu hạt trước khi trích xuất biên cạnh khuyết tật sắc nét.

![Lưới minh họa 3 kênh đặc trưng miền và xoay Reflect-101](figures/fig02_preprocessing_fusion_grid.png)

### 3.3. Hợp đồng Công bằng Thực nghiệm & Giải trình Minh bạch
Toàn bộ `21` checkpoint chính thức (`7` mô hình x `3` seeds `42, 123, 2026`) tuân thủ tuyệt đối cùng một giao thức:
- **Huấn luyện từ đầu (`weights = None`):** `80` epochs trọn vẹn (`early_stopping_patience = 0`), `batch_size = 32`, `AdamW (lr = 0.001, weight_decay = 0.0005)`, `5` epochs linear warmup (`0.0002 -> 0.001`) + cosine decay (`eta_min = 1e-5`), `CrossEntropyLoss (label_smoothing = 0.05)`, `grad_clip_norm = 2.0`, thống kê chuẩn hóa tính duy nhất trên tập train. **Cấm tuyệt đối** đưa ảnh Blur/Glare vào quá trình huấn luyện.
- **Giải trình 3 điểm kỹ thuật minh bạch:**
  1. *Đo độ trễ cùng phần cứng:* Trong quá trình train riêng lẻ trên Kaggle (`Tesla T4`), `ResNet-18` đạt `3.36 ms`, `EfficientNet-B0` đạt `8.30 ms`, `V2-D` đạt `10.04 ms`. Để so sánh công bằng tuyệt đối, toàn bộ `21` checkpoint (sau khi `V2-D` gọi `switch_to_deploy()`) được nạp vào cùng một script benchmark (`scripts/run_unified_4model_benchmark.py`) đo trên **cùng 1 GPU `NVIDIA RTX 3050` và cùng `CPU`**, dùng chung hàm `thop` báo cáo chính xác đơn vị **`MACs (G)`** (không đánh đồng với FLOPs).
  2. *Stochastic Depth của `EfficientNet-B0`:* Bản `EfficientNet-B0` giữ tham số mặc định `stochastic_depth_prob = 0.2` của thư viện chuẩn `torchvision`.
  3. *Tập `Val` ở Bảng 1 Data Ablation:* Khi train chỉ trên `NEU-DET` (`Configs A/B`), `Val Macro-F1` chỉ đạt `74 - 76%` dù `NEU_Clean F1` đạt `99%` vì tập `val.csv` là tập đa nguồn (`NEU + Severstal + X-SDD`); đây là bằng chứng định lượng trực tiếp cho hiện tượng lệch miền (`domain shift`) khi thiếu làm giàu dữ liệu.

---

## CHƯƠNG 4. THỰC NGHIỆM VÀ PHÂN TÍCH KẾT QUẢ

### 4.1. Bảng 1: Đóng góp Dữ liệu Đa nguồn và Hợp nhất 3 Kênh (`MobileNetV2`, 3 Seeds)

| Cấu hình Dữ liệu (`MobileNetV2`, `80` epochs) | Val F1 (%) | NEU_Clean F1 (%) | Enriched F1 (%) | Blur Combined F1 (%) | Glare F1 (%) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `Config A`: NEU Raw (`1,224` ảnh, `gray_3ch`) | `75.87 +/- 0.68` | `98.98 +/- 0.16` | `26.42 +/- 1.39` | `61.42 +/- 4.02` | `95.22 +/- 0.72` |
| `Config B`: NEU + Reflect Aug (`4,500` ảnh, `gray_3ch`) | `74.06 +/- 0.28` | `99.72 +/- 0.28` | `29.00 +/- 2.17` | `51.32 +/- 6.08` | `95.07 +/- 2.66` |
| `Config C`: Enriched + Reflect (`6,600` ảnh, `gray_3ch`) | `97.57 +/- 0.45` | `99.72 +/- 0.00` | `86.45 +/- 2.03` | `54.03 +/- 6.26` | `96.26 +/- 0.44` |
| **`Config D`: Enriched + Reflect + `fusion_3ch`** | **`97.27 +/- 0.61`** | `98.44 +/- 1.50` | **`87.50 +/- 2.23`** | **`58.44 +/- 8.29`** | **`97.60 +/- 1.27`** |

Việc bổ sung `Severstal + X-SDD` (`Config B -> C`) giúp `Test_Enriched F1` nhảy vọt **`+57.45 pp`** (`29.00% -> 86.45%`), triệt tiêu hiện tượng quá khớp vào nền ảnh `NEU-DET`. Tiếp đó, hợp nhất `fusion_3ch` (`Config D`) tiếp tục nâng `Enriched F1` lên `87.50%`, `Blur F1` lên `58.44%` (nhờ kênh `Sobel` giữ biên khuyết tật) và `Glare F1` lên `97.60%`.

### 4.2. Bảng 2: So sánh Chính thức 4 Họ Kiến trúc & 3 Mốc Nội bộ (Cùng thiết bị RTX 3050, 3 Seeds `Mean +/- Std`)

| Mô hình | Params (M) | MACs (G) | .pth (MB) | GPU ms (RTX 3050) | CPU ms | Val F1 (%) | NEU_Clean F1 (%) | Enriched F1 (%) | Blur Combined F1 (%) | Glare F1 (%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `MobileNetV2` (Baseline) | 2.232 | 0.326 | 8.74 | `9.12 +/- 0.22` | `36.49 +/- 2.33` | `97.27 +/- 0.61` | `98.44 +/- 1.50` | `87.50 +/- 2.23` | `58.44 +/- 8.29` | `97.60 +/- 1.27` |
| `CBAM-MobileNetV2` (Ref) | 2.261 | 0.327 | 8.87 | `17.71 +/- 1.14` | `43.87 +/- 3.27` | `96.00 +/- 0.17` | `98.79 +/- 0.65` | `84.57 +/- 1.38` | `62.16 +/- 10.68` | `95.58 +/- 2.71` |
| `CA-MS-MobileNetV2 v1` | 2.612 | 0.337 | 10.25 | `15.98 +/- 1.92` | `52.18 +/- 8.78` | `96.88 +/- 0.17` | `99.45 +/- 0.28` | `87.75 +/- 2.96` | `62.01 +/- 1.18` | `98.52 +/- 0.70` |
| **`CA-MS-MobileNetV2 v2 (V2-D)`** | **3.125** | **0.457** | **13.19** | **`14.01 +/- 1.23`** | `59.00 +/- 2.00` | **`98.25 +/- 0.29`** | **`99.91 +/- 0.16`** | `89.04 +/- 1.20` | `69.85 +/- 3.63` | **`98.89 +/- 0.00`** |
| `ResNet-18` | 11.180 | 1.824 | 42.72 | **`3.14 +/- 0.25`** | `38.57 +/- 0.37` | `96.97 +/- 0.16` | `99.17 +/- 0.55` | `85.63 +/- 2.70` | **`75.14 +/- 1.38`** | `97.50 +/- 1.55` |
| `EfficientNet-B0` | 4.015 | 0.414 | 15.60 | `11.16 +/- 0.28` | `47.91 +/- 1.36` | `97.47 +/- 0.45` | `99.07 +/- 0.42` | **`89.93 +/- 1.44`** | `54.10 +/- 7.51` | `97.03 +/- 1.08` |
| `MobileViT-S` | 4.929 | 1.420 | 18.99 | `11.90 +/- 0.62` | `72.80 +/- 1.60` | `96.01 +/- 0.34` | `98.70 +/- 0.34` | `80.22 +/- 2.23` | `53.97 +/- 5.56` | `94.81 +/- 0.53` |

*(Ghi chú tốc độ tham chiếu trên Kaggle Tesla T4: `ResNet-18` đạt `3.36 ms`, `EfficientNet-B0` đạt `8.30 ms`, `CA-MS-MobileNetV2 v2 (V2-D)` đạt `10.04 ms`).*

**Phân tích không gian biểu diễn & Phân tách lớp (`ROC-AUC / PR-AP / Silhouette / DBI`):**

| Mô hình | NEU_Clean OvR ROC-AUC | NEU_Clean PR-AP | NEU_Clean Silhouette (cao tốt) | NEU_Clean DBI (thấp tốt) | Test_Blur OvR ROC-AUC | Test_Blur PR-AP |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `MobileNetV2` | 0.9999 | 0.9993 | 0.7575 | 0.3917 | 0.8827 | 0.7221 |
| `CBAM-MobileNetV2` | 0.9998 | 0.9991 | 0.8326 | 0.2787 | 0.8885 | 0.6916 |
| `CA-MS-MobileNetV2 v1` | 0.9993 | 0.9969 | 0.8565 | 0.2130 | 0.8846 | 0.7240 |
| **`CA-MS-MobileNetV2 v2 (V2-D)`** | **1.0000** | **1.0000** | **0.8740** | **0.1964** | `0.9217` | `0.8137` |
| `ResNet-18` | 0.9998 | 0.9991 | 0.6187 | 0.5921 | **0.9556** | **0.8630** |
| `EfficientNet-B0` | 0.9999 | 0.9997 | 0.8050 | 0.4830 | 0.8599 | 0.6338 |
| `MobileViT-S` | 0.9999 | 0.9993 | 0.6352 | 0.5392 | 0.8971 | 0.7235 |

![Biểu đồ Pareto độ trễ, Blur F1 và MACs](unified_4models/figures/fig_u01_pareto_blur_latency_macs.png)

### 4.3. Bảng 3: Nghiên cứu Cắt bỏ (`Ablation v1`) & Sàng lọc Kiến trúc `v2` (`Seed 42`)

#### (a) Cắt bỏ thành phần và vị trí đặt lớp trên `CA-MS v1` (Seed `42`)

| Biến thể `v1` (`Seed 42`) | Params (M) | MACs (G) | Val F1 (%) | NEU_Clean F1 (%) | Enriched F1 (%) | Blur F1 (%) | Glare F1 (%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `MobileNetV2` (Baseline) | 2.232 | 0.326 | 97.95 | 99.17 | 90.05 | 58.47 | 98.34 |
| `+ MS-DW Only` (Stage 4–6) | 2.275 | 0.332 | 96.80 | 98.61 | 85.97 | 48.60 | 97.78 |
| `+ CA Only` (Stage 4–6) | 2.569 | 0.332 | 96.80 | 99.16 | 84.51 | 66.51 | 95.03 |
| `CA-MS` tại `Stage 7` (`7x7`) | 2.328 | 0.328 | 97.08 | 98.89 | 87.01 | 57.07 | 97.23 |
| `CA-MS` tại `Stage 2–7` | 2.734 | 0.351 | 97.95 | 99.44 | 89.02 | 51.25 | 97.24 |
| `CA-MS v1` tại `Stage 4–6` | 2.612 | 0.338 | 97.08 | 99.17 | 85.09 | 63.16 | 97.77 |

#### (b) Sàng lọc Kiến trúc `v2` trên Kaggle Tesla T4 (Seed `42`, cùng `80` epochs)

| Ứng viên `v2` (`Seed 42`) | Cấu hình trọng tâm | Deploy Params (M) | Deploy MACs (G) | Deploy T4 (ms) | Val F1 (%) | NEU_Clean (%) | Enriched (%) | Blur F1 (%) (`7px / 11px`) | Glare (%) | Kết luận |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `V2-A` | `w=1.0`, `RepMSDW` Stage 4–6 | 2.650 | 0.410 | 9.95 | **98.54** | 99.72 | 90.52 | 65.11 (`72.45 / 57.21`) | 98.61 | `BUDGET_OK` |
| `V2-B` | `w=1.1`, `RepMSDW` Stage 4–6 | 3.117 | 0.448 | 9.85 | 97.95 | 99.72 | **90.92** | 55.07 (`65.70 / 43.29`) | **99.44** | `BUDGET_OK` |
| `V2-C` | `w=1.1`, `CA` chỉ ở khối cuối Stage 3–6 | 2.884 | 0.444 | **7.48** | 97.96 | 99.44 | 88.37 | 50.76 (`56.40 / 44.86`) | 98.05 | `BUDGET_OK` |
| **`V2-D`** | **`w=1.1`, `RepMSDW` Stage 3–6 (`56x56`)** | **3.125** | **0.457** | **10.34** | **97.95** | **100.00** | **90.27** | **71.80** (`78.55 / 64.62`) | **98.89** | **`PASS`** |

**Phát hiện kiến trúc quan trọng:** Khi giữ nguyên `RepMSDW` ở Stage 4–6 (`V2-B`), `Blur F1` chỉ đạt `55.07%`; nhưng khi mở rộng `RepMSDW` lên **Stage 3 (`56x56`)** ở `V2-D`, `Blur F1` nhảy vọt **`+16.73 pp`** lên `71.80%` (và `69.85 +/- 3.63%` trung bình 3 seeds) với chỉ `+0.008M` tham số tăng thêm. Điều này chứng minh đặc trưng đa tỷ lệ `1x5 / 5x1 / 5x5` kết hợp `BlurPool` cần tác động sớm ở độ phân giải `56x56` để giữ cấu trúc trước khi nhòe ngang xóa mờ các cạnh vi mô.

### 4.4. Bảng 4: Suy giảm Lũy tiến Băng chuyền (`Blur 0..15px`, `Glare 0.00..0.50`) & Phân tích Lớp `Crazing`

#### (a) Đường cong suy giảm Motion Blur (Macro-F1 %, 3 Seeds)

| Mô hình | `0 px` (Clean) | `3 px` | `5 px` | `7 px` | `9 px` | `11 px` | `15 px` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `MobileNetV2` | 98.44 | 97.80 | 82.71 | 65.64 | 57.60 | 50.51 | 40.94 |
| `CBAM-MobileNetV2` | 98.79 | 98.89 | 90.61 | 71.13 | 60.38 | 52.59 | 39.12 |
| `CA-MS-MobileNetV2 v1` | 99.45 | 98.89 | 83.73 | 70.20 | 61.43 | 53.37 | 40.37 |
| **`CA-MS-MobileNetV2 v2 (V2-D)`** | **99.91** | **100.00** | `91.56` | `77.17` | `67.38` | `62.07` | `48.19` |
| `ResNet-18` | 99.17 | 99.26 | **96.19** | **80.86** | **71.52** | **68.85** | **60.43** |
| `EfficientNet-B0` | 99.07 | 98.71 | 79.20 | 63.94 | 52.05 | 42.74 | 28.73 |
| `MobileViT-S` | 98.70 | 97.97 | 74.00 | 60.51 | 54.66 | 47.19 | 36.70 |

#### (b) Đường cong suy giảm Specular Glare (Macro-F1 %, 3 Seeds)

| Mô hình | `Amp 0.00` | `Amp 0.20` | `Amp 0.35` | `Amp 0.50` |
| :--- | ---: | ---: | ---: | ---: |
| `MobileNetV2` | 98.44 | 98.07 | 97.60 | 95.84 |
| `CBAM-MobileNetV2` | 98.79 | 98.52 | 95.58 | 89.02 |
| `CA-MS-MobileNetV2 v1` | 99.45 | 98.80 | 98.52 | 96.48 |
| **`CA-MS-MobileNetV2 v2 (V2-D)`** | **99.91** | **99.72** | **98.89** | **96.68** |
| `ResNet-18` | 99.17 | 98.70 | 97.50 | 95.50 |
| `EfficientNet-B0` | 99.07 | 98.98 | 97.03 | 85.45 |
| `MobileViT-S` | 98.70 | 97.87 | 94.81 | 88.00 |

![Đường cong suy giảm lũy tiến Blur và Glare của 7 mô hình](unified_4models/figures/fig_u02_progressive_stress_4models.png)

**Giải phẫu điểm gãy theo từng lớp (lớp `crazing` trên `Test_Blur`):**
- Trong `Test_Blur`, `EfficientNet-B0` đạt `0.00%` F1 trên `crazing` ở cả `7 px` và `11 px` (toàn bộ bị nhầm sang `rolled-in_scale`), `MobileViT-S` chỉ đạt `3.24%` (`7 px`) và `1.09%` (`11 px`), `CA-MS v1` đạt `3.17%` (`7 px`) và `0.00%` (`11 px`).
- Ngược lại, **`V2-D`** nâng `crazing` ở `7 px` lên **`19.58 +/- 18.95%`** (cao gấp `6.2x` bản `v1`) và vẫn duy trì F1 `> 62%` trên cả `5` lớp còn lại ở `11 px`, trong khi `ResNet-18` đạt `33.53%` ở `7 px` nhờ stem `7x7` nhưng cũng về `0.00%` ở `11 px`.

![Phân rã F1 từng lớp trên Test_Blur](unified_4models/figures/fig_u03_per_class_blur_comparison.png)

![So sánh bản đồ nhiệt Grad-CAM trên 4 mô hình chính thức](unified_4models/figures/fig_u05_gradcam_4team_models.png)

---

## CHƯƠNG 5. HỆ THỐNG NOTEBOOK NỘP BÀI VÀ KIỂM THỬ TÁI LẬP

Bộ sản phẩm nộp Google Drive được đóng gói gọn và tự chứa hoàn toàn:
1. **`01_Train_4Models_Pipeline.ipynb`:** Trình bày rõ ràng `4` phân mục huấn luyện theo từng thành viên (`Nguyễn Trung Kiên` — `CA-MS-MobileNetV2 v2`, `Phan Thị Như Ngọc` — `ResNet-18`, `Nguyễn Thanh Huyền` — `EfficientNet-B0`, `Lê Nguyễn Châu Anh` — `MobileViT-S`) kèm đường dẫn mã nguồn độc lập, đã chạy lưu sẵn đầy đủ đầu ra trong cell.
2. **`02_Demo_4Models_Inspect.ipynb`:** Tự động nạp `4` checkpoint đại diện (`seed = 42`) từ `./checkpoints_demo/` (có cơ chế dự phòng tải tự động từ GitHub Release), kiểm thử đồng thời trên ảnh sạch, ảnh làm nhòe `Motion Blur 7px/11px` và lóa sáng `Glare 0.35`, xuất bảng xác suất `Top-3`, độ trễ suy luận (`ms/ảnh`, `FPS`) và lưới `Grad-CAM` đặt cạnh nhau cho cả `4` họ kiến trúc.

---

## CHƯƠNG 6. KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN

### 6.1. Kết luận
Nghiên cứu đã hoàn thành trọn vẹn mục tiêu xây dựng chuẩn đánh giá đa nguồn không rò rỉ và đối chứng công bằng `4` họ kiến trúc học sâu cho bài toán phân loại khuyết tật bề mặt thép:
1. **`CA-MS-MobileNetV2 v2 (V2-D)`** là lựa chọn cân bằng tốt nhất cho triển khai thiết bị biên: gọn nhẹ nhất (`3.125M` tham số, `0.457G` MACs), chính xác nhất trên ảnh chuẩn và lóa sáng (`NEU_Clean = 99.91%`, `Glare = 98.89%`, `Val = 98.25%`), cải thiện `+7.84 pp` trên `Motion Blur` so với `v1` và vượt gần `+16 pp` so với `EfficientNet-B0` và `MobileViT-S`.
2. **`ResNet-18`** khẳng định ưu thế chịu nhòe cực nặng (`75.14%`) khi không bị ràng buộc bộ nhớ (`42.72 MB`), **`EfficientNet-B0`** đạt đỉnh sát nút trên dữ liệu đa nguồn sạch (`89.93%`) nhưng dễ sụp trước `Motion Blur`, còn **`MobileViT-S`** cho thấy giới hạn thiếu thiên kiến quy nạp của Transformer lai khi train từ đầu trên tập công nghiệp vừa.

### 6.2. Hạn chế & Hướng Phát triển
- Ở mức nhòe cực nặng (`11 px`, `15 px`), các mạng siêu nhẹ đều suy giảm lớp `crazing` về `0%`; hướng khắc phục tiếp theo là áp dụng chưng cất tri thức (`Knowledge Distillation`) từ `ResNet-18` sang `CA-MS-MobileNetV2 v2` hoặc lượng tử hóa `INT8 / TensorRT` để tối ưu hơn nữa tốc độ trên phần cứng nhúng thực tế.

---

## TÀI LIỆU THAM KHẢO (IEEE)

[1] K. Song and Y. Yan, "A noise robust method based on completed local binary patterns for hot-rolled steel strip surface defects," *Applied Surface Science*, vol. 285, pp. 858–864, 2013.  
[2] K. He, X. Zhang, S. Ren, and J. Sun, "Deep residual learning for image recognition," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2016, pp. 770–778.  
[3] M. Sandler, A. Howard, M. Zhu, A. Zhmoginov, and L.-C. Chen, "MobileNetV2: Inverted residuals and linear bottlenecks," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2018, pp. 4510–4520.  
[4] M. Tan and Q. V. Le, "EfficientNet: Rethinking model scaling for convolutional neural networks," in *Proc. Int. Conf. Mach. Learn. (ICML)*, 2019, pp. 6105–6114.  
[5] S. Mehta and M. Rastegari, "MobileViT: Light-weight, general-purpose, and mobile-friendly vision transformer," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2022.  
[6] Q. Hou, D. Zhou, and J. Feng, "Coordinate attention for efficient mobile network design," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2021, pp. 13713–13722.  
[7] R. Zhang, "Making convolutional networks shift-invariant again," in *Proc. Int. Conf. Mach. Learn. (ICML)*, 2019, pp. 7324–7334.  
[8] X. Ding et al., "RepVGG: Making VGG-style ConvNets great again," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2021, pp. 13733–13742.  
[9] S. Woo, J. Park, J.-Y. Lee, and I. S. Kweon, "CBAM: Convolutional block attention module," in *Proc. Eur. Conf. Comput. Vis. (ECCV)*, 2018, pp. 3–19.  
[10] X. Feng, X. Gao, and L. Luo, "X-SDD: A new benchmark for hot rolled steel strip surface defects detection," *Symmetry*, vol. 13, no. 4, p. 706, 2021.  
[11] R. R. Selvaraju et al., "Grad-CAM: Visual explanations from deep networks via gradient-based localization," in *Proc. IEEE Int. Conf. Comput. Vis. (ICCV)*, 2017, pp. 618–626.
