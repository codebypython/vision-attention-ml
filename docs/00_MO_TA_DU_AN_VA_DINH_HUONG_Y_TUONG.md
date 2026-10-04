# Bản Mô tả Dự án, Hệ thống Ý tưởng & Mục tiêu Cần Đạt (Tài liệu Định hướng Nhóm)

[INFO] **Dành cho cả 4 thành viên đọc đầu tiên trước khi bắt đầu code.** Tài liệu này giải thích toàn bộ bức tranh bài toán, cách nhóm chuyển hóa yêu cầu môn học thành hướng đi khoa học mạch lạc, bản chất từng ý tưởng cải tiến dữ liệu/mô hình và những cột mốc cụ thể nhóm bắt buộc phải đạt được sau 14 ngày.

---

## 1. Bức tranh Tổng thể & Bối cảnh Bài toán Thực tiễn

### 1.1. Nhóm đang giải quyết bài toán gì?
Nhóm xây dựng hệ thống **Phân loại tự động 6 loại khuyết tật vi mô trên bề mặt thép cán nóng (`Hot-Rolled Steel Surface Micro-Defect Classification`)** phục vụ kiểm tra chất lượng (QC) trực tiếp trên dây chuyền sản xuất công nghiệp.

Thay vì dùng mắt thường công nhân hoặc các mạng nơ-ron cồng kềnh chạy chậm trên máy chủ lớn, bài toán đặt nhóm vào **3 áp lực kỹ thuật thực tế của dây chuyền nhà máy**:
1. **Ràng buộc tốc độ thời gian thực (Latency tính bằng mili-giây):** Băng chuyền thép di chuyển liên tục (`10 - 20 m/s`), mỗi khung hình camera công nghiệp chỉ có vài chục mili-giây để xử lý -> mô hình bắt buộc phải thuộc họ CNN **siêu nhẹ**, ít tham số và ít phép tính (`FLOPs` thấp), đúng sở trường của họ `MobileNet`.
2. **Độ lệch cực lớn về tỷ lệ hình thái khuyết tật (Multi-Scale Geometric Variance):** Có khuyết tật chỉ là chấm rỗ vi mô vài pixel (`pitted_surface`), nhưng có khuyết tật là đường xước sắc kéo dài xuyên suốt chiều dọc/ngang tấm thép (`scratches`) hoặc mạng nứt chằng chịt (`crazing`) hoặc mảng bám loang rộng (`patches`).
3. **Nhiễu khắc nghiệt của môi trường nhà xưởng:** Bề mặt kim loại có độ phản quang cao khiến ảnh dễ bị **lóa sáng cục bộ (Specular Glare)**, rung động băng chuyền gây **nhòe chuyển động (Motion Blur)**, còn kết cấu hạt thép cán tạo **nhiễu nền (Background Texture Noise)** dễ đánh lừa các bộ trích xuất đặc trưng đơn giản.

### 1.2. Đối tượng Nhận diện: 6 Lớp Khuyết tật Chuẩn (`NEU-DET` Taxonomy)

Toàn bộ dữ liệu và mô hình của nhóm làm việc thống nhất trên đúng 6 nhãn chuẩn sau:

| ID | Tên Nhãn Chuẩn | Tên Tiếng Việt | Hình thái Vật lý & Thách thức Thị giác | Cặp Lớp Dễ Nhầm lẫn Nhất |
| :---: | :--- | :--- | :--- | :--- |
| `0` | `crazing` | Nứt mạng nhện | Mạng đường nứt mảnh, đan xen dày, độ tương phản thấp khi thép bị tối | Dễ nhầm với `rolled-in_scale` khi vết nứt bị mờ |
| `1` | `inclusion` | Tạp chất lẫn xỉ | Đốm/vệt tạp chất tối màu hoặc kéo dài bất định nằm lẫn trong thớ thép | Dễ nhầm với `scratches` ngắn hoặc `pitted_surface` lớn |
| `2` | `patches` | Mảng bám bề mặt | Vùng loang màu rộng, ranh giới không đều, phụ thuộc nhiều vào sắc độ nền | Dễ mất biên độ tương phản nếu lạm dụng cân bằng sáng quá gắt |
| `3` | `pitted_surface` | Rỗ bề mặt | Hàng loạt hố rỗ li ti phân tán cục bộ trên diện tích nhỏ | Cực kỳ nhạy với nhiễu hạt do CLAHE phóng đại |
| `4` | `rolled-in_scale` | Vảy cán ép | Mảng vảy oxit bị ép dẹt theo phương cán, bề mặt gồ ghề dạng dải | Dễ nhầm với `crazing` hoặc `patches` |
| `5` | `scratches` | Vết xước dài | Vệt hằn tuyến tính mảnh nhưng rất dài theo một hướng nhất định (ngang/dọc/chéo) | Các mạng dùng gộp toàn cục (GAP) hay mất dấu vết xước mảnh |

---

## 2. Bản đồ Ánh xạ Yêu cầu Môn học sang Hướng đi của Nhóm

Giảng viên quy định rõ logic khoa học của đồ án: *Chọn bài toán phù hợp họ CNN -> Có Mô hình gốc -> Có Mô hình cải tiến tham khảo -> Làm giàu & chuẩn hóa dữ liệu từ bộ gốc -> Tự nghiên cứu thêm/bớt/điều chỉnh vị trí lớp để tạo Mô hình đề xuất tốt hơn -> Kiểm chứng bằng biểu đồ, số liệu thực nghiệm và Demo tải về/upload lại*.

Bảng dưới đây cho thấy dự án của nhóm khớp **1-1** với từng tiêu chí chấm điểm của môn học (tương tự ví dụ `ResNet18 -> ResNet20 -> ResNet24`):

| Yêu cầu Cốt lõi của Môn học | Hướng Triển khai Cụ thể của Nhóm | Giá trị Khoa học & Điểm nhấn Chấm điểm |
| :--- | :--- | :--- |
| **1. Bài toán có tính mới / thực tiễn** | Phân loại khuyết tật vi mô bề mặt thép trên băng chuyền tốc độ cao, kèm kịch bản chịu nhiễu rung mờ (`Motion Blur`) và chói sáng (`Glare`). | Không chỉ phân loại ảnh tĩnh thông thường mà gắn chặt với bài toán QC công nghiệp cần độ trễ `ms` và độ bền môi trường. |
| **2. Chọn Mô hình Gốc (`Model 1`)** | **`MobileNetV2`** (`224 x 224`, 17 khối Inverted Residual, `DWConv 3 x 3`). | Đại diện kinh điển của CNN siêu nhẹ (`~2.23M` params), vận dụng trực tiếp kiến thức Depthwise Separable Conv & Linear Bottleneck. |
| **3. Tìm Mô hình Cải tiến Tham khảo (`Model 2`)** | **`CBAM-MobileNetV2`** (chèn khối Channel + Spatial Attention `7 x 7` tại cuối các khối Stage 3-7). | Đúng chuẩn các bài báo QC bề mặt kim loại hiện hành; là đối thủ trực tiếp để nhóm phân tích điểm yếu và vượt qua. |
| **4. Đóng góp về Dữ liệu (`Data Enrichment`)** | Kế thừa **NEU-DET** (1,800 ảnh) + thu thập bổ sung **Severstal Steel** (4 lớp) và **X-SDD** (2 lớp) lên `~2,700 - 3,000` ảnh gốc -> Hợp nhất **3 kênh đặc trưng miền** `[Gray | CLAHE | Bilateral+Sobel]` -> Xoay góc `x` dùng đệm phản chiếu gương (`BORDER_REFLECT_101`). | Khắc phục hoàn toàn lỗi ghép thiếu lớp của Severstal, lỗi CLAHE gây nhiễu hạt ở ảnh rỗ, lỗi viền đen khi xoay ảnh và cam kết 0% rò rỉ dữ liệu (`Zero Data Leakage`). |
| **5. Đóng góp Tinh chỉnh Mô hình (`Model 3`)** | **`CA-MS-MobileNetV2`**: Thay `DWConv 3 x 3` đơn tỷ lệ bằng **Channel-Split Multi-Scale DW (`3 x 3 + 5 x 5`)** + thay `CBAM` bằng **Coordinate Attention (`CA`)** và **tinh chỉnh vị trí đặt lớp tại Stage 4-6** (`28 x 28` & `14 x 14`). | Có chứng minh bằng **Ablation Study 6 cấu hình** (tách từng thành phần + so sánh đặt tại `Stage 7` vs `Stage 2-7` vs `Stage 4-6`), giữ kích thước siêu nhẹ dưới 10% tăng thêm. |
| **6. Đầu ra Nộp & Hình thức Kiểm tra** | Tập trung 100% vào chiều sâu học máy: Báo cáo khoa học 6 chương (4 bảng + 8 biểu đồ 300 DPI), bộ checkpoint `.pth`, và **2 file `.ipynb` tự chứa** (`01_Train_Pipeline.ipynb`, `02_Demo_Upload_Inspect.ipynb`). | Tải về máy rồi upload lại lên phiên Kaggle/Colab trắng bấm `Run All` chạy mượt, xuất dự đoán Top-3, ảnh nhiệt `Grad-CAM` và tốc độ suy luận `ms/image`. |

---

## 3. Giải phẫu 5 Ý tưởng Cốt lõi của Nhóm (Tại sao làm như vậy?)

Cả 4 thành viên (dù phụ trách code gói nào) đều cần nắm chắc lý do đằng sau 5 quyết định thiết kế dưới đây để viết báo cáo đồng nhất và trả lời tự tin trước hội đồng:

### Ý tưởng 1: Làm giàu Dữ liệu Đa nguồn Đúng Bản chất Luyện kim (`NEU-DET + Severstal + X-SDD`)
- **Vấn đề:** Bộ `NEU-DET` gốc chỉ có 1,800 ảnh (300 ảnh/lớp), kích thước `200 x 200`, dễ làm mô hình bị học vẹt bối cảnh nếu không tăng cường dữ liệu. Tuy nhiên, nếu lấy thẳng bộ `Severstal Steel` (Kaggle) ghép vào thì bị gãy nhãn vì Severstal **chỉ có 4 loại khuyết tật** (`Class 1 -> pitted_surface`, `Class 2 -> crazing`, `Class 3 -> scratches`, `Class 4 -> patches`) và hoàn toàn thiếu `inclusion` và `rolled-in_scale`.
- **Giải pháp của nhóm:**
  1. Từ `Severstal`: giải mã chuỗi RLE (`EncodedPixels`), **chỉ lấy ảnh đơn nhãn** để không dính nhãn nhiễu, lọc các vùng lỗi (`connected component`) có diện tích `>= 256 px`, cắt cửa sổ ROI tối thiểu `224 x 224` lấy tâm theo bounding box (pad phản chiếu nếu sát mép) cho 4 lớp khớp.
  2. Lấy bù 2 lớp còn thiếu (`Slag Inclusion -> inclusion` và `Plate System Oxide Scale -> rolled-in_scale`) từ bộ **`X-SDD`** (cũng do Đại học Đông Bắc — nhóm tác giả của NEU-DET — công bố trên thép cán nóng, nên đồng nhất hoàn toàn về vật liệu và ánh sáng công nghiệp).
  3. **Kết quả hợp nhất:** Nâng tổng lượng ảnh gốc chuẩn `224 x 224` lên khoảng **`2,700 - 3,000` ảnh** (`450 - 500` ảnh/lớp, tăng **`+50% đến +66%`** quy mô gốc trước augment).

### Ý tưởng 2: Hợp nhất 3 Kênh Đặc trưng Miền (`3-Channel Domain Feature Fusion`)
- **Vấn đề:** Ảnh kim loại là ảnh thang xám. Nếu chỉ đưa `[Gray, Gray, Gray]` vào CNN thì các vết nứt mạng nhện (`crazing`) mờ rất khó nhìn trong vùng tối. Ngược lại, nếu áp dụng cân bằng sáng cục bộ `CLAHE` lên cả 3 kênh `[CLAHE, CLAHE, CLAHE]` thì `CLAHE` vô tình khuếch đại nhiễu hạt vi mô trên nền thép nhám thành các đốm giả giống `pitted_surface`, đồng thời phá vỡ sắc độ tối đặc trưng giúp nhận ra `patches`.
- **Giải pháp của nhóm:** Tận dụng chính 3 kênh đầu vào `(3, 224, 224)` của CNN để nạp 3 góc nhìn bổ trợ của cùng một bề mặt thép:

```text
Anh xam chuan 224 x 224 (uint8)
  |-- Kenh 0 (C0 - Sac do Nen):         Grayscale goc -> giu thong tin vung toi/sang cua patches & scale
  |-- Kenh 1 (C1 - Tuong phan Cuc bo):  CLAHE (clipLimit=2.0, tile=8x8) -> keo noi vet nut mo crazing & scratches
  +-- Kenh 2 (C2 - Cau truc Bien):      Bilateral Filter (lam min hat nhieu nham) -> Sobel Magnitude (bat canh loi sac net)
```

Mạng CNN ở lớp Stem đầu tiên sẽ tự học trọng số dung hòa cả 3 kênh này thay vì bị thiên lệch bởi một phép biến đổi duy nhất.

### Ý tưởng 3: Xoay Góc `x` bằng Đệm Phản chiếu Gương & Quy tắc Chống Rò rỉ Dữ liệu
- **Vấn đề 1 (Viền đen giả):** Khi xoay ảnh ở các góc nghiêng `x = +/-15, +/-30` độ bằng OpenCV/PyTorch mặc định, 4 góc bị trống sẽ được điền số `0` (màu đen), tạo thành 4 cạnh tam giác thẳng tắp cực sắc nét. Mạng CNN có thể học nhầm các cạnh biên giả đó thành đặc trưng khuyết tật. -> **Cách xử lý:** Bắt buộc dùng đệm phản chiếu gương `cv2.BORDER_REFLECT_101` để vân thép ở mép tự phản chiếu nối tiếp nhau tự nhiên.
- **Vấn đề 2 (Gian lận dữ liệu — Data Leakage):** Tuyệt đối **cấm** xoay/lật tăng cường ảnh trước rồi mới chia `Train / Val / Test`. Nếu làm ngược, hai phiên bản xoay 0 độ và 15 độ của cùng một vết xước sẽ rơi vào cả `Train` và `Test`, khiến điểm test cao ảo. -> **Cách xử lý:** Khóa cứng tập `Test_NEU_Clean` (360 ảnh gốc), `Test_Enriched` (~200 ảnh gốc) và `Val` trước bằng `seed=42`; sau đó **chỉ xoay góc `x` (`-30, -15, +15, +30, 90, 180, 270`) và lật ngang/dọc trên riêng tập `Train_Raw`** để đạt ~`6,000 - 8,000` ảnh huấn luyện.

### Ý tưởng 4: Chuỗi Kiến trúc `MobileNetV2 -> CBAM -> CA-MS` & Nghệ thuật Đặt Vị trí Lớp (`Stage 4-6`)
Đây là đóng góp lý thuyết và thiết kế trọng tâm nhất của đồ án:
- **Tại sao `MobileNetV2` (Model 1) chưa đủ?** Mỗi khối Inverted Residual chỉ dùng đúng một bộ lọc `Depthwise Conv 3 x 3` nên trường nhìn (receptive field) bị bó hẹp ở kích thước cục bộ, đồng thời không có cơ chế Attention để lọc nhiễu nền kim loại.
- **Tại sao `CBAM-MobileNetV2` (Model 2) vẫn có điểm mù?** `CBAM` dùng phép gộp trung bình toàn cục (`GAP`) và cực đại toàn cục (`GMP`) ép toàn bộ bản đồ đặc trưng `H x W` xuống `1 x 1` để tính trọng số kênh. Phép ép này xóa sạch **vị trí và phương hướng không gian** của vết lỗi — đặc biệt bất lợi cho vết xước `scratches` kéo dài dọc khung ảnh hoặc mạng nứt `crazing`. Ngoài ra `CBAM-MobileNetV2` vẫn dùng `DWConv 3 x 3` đơn tỷ lệ.
- **Tại sao `CA-MS-MobileNetV2` (Model 3) vượt trội nhưng vẫn siêu nhẹ?** Nhóm kết hợp 3 cải tiến gắn kết chặt chẽ trong khối `CA_MS_InvertedResidual`:
  1. **Tích chập sâu đa tỷ lệ chia kênh (`Channel-Split Multi-Scale DWConv`):** Thay vì chạy đúp hai lớp `3 x 3` và `5 x 5` trên toàn bộ kênh làm tăng vọt chi phí tính toán, nhóm **chia đôi số kênh mở rộng (`C_exp / 2`)** ngay tại bước Depthwise: một nửa qua `DWConv 3 x 3` bắt đốm rỗ nhỏ, một nửa qua `DWConv 5 x 5` bắt vết xước dài/mảng bám rộng, rồi `Concat` để lớp `1 x 1 Linear Projection` phía sau tự động trộn chéo thông tin đa tỷ lệ. Nhờ chia đôi kênh, `FLOPs` chỉ tăng khoảng `5% - 8%`, giữ nguyên bản chất siêu nhẹ.
  2. **Chú ý Tọa độ (`Coordinate Attention - CA`):** Thay vì gộp 2D thành `1 x 1` như SE/CBAM, `CA` tách thành **2 phép gộp 1D trực giao**: `X-Pool (H, 1)` giữ tọa độ dọc theo trục Y và `Y-Pool (1, W)` giữ tọa độ ngang theo trục X. Nhờ cặp bản đồ trọng số `(a_h, a_w)`, mô hình "nhìn" và khóa bám dọc theo toàn bộ thân vết xước dài thay vì chỉ chấm một điểm rời rạc.
  3. **Tinh chỉnh Vị trí Đặt Lớp tại `Stage 4–6` (`28 x 28` và `14 x 14`):** Nhóm không gắn bừa khối `CA-MS` vào toàn bộ mạng hay chỉ ở lớp cuối `Stage 7`:
     - Đặt ở **Stage 1–3 (`112 x 112`, `56 x 56`)**: Bản đồ quá rộng -> tốn nhiều `FLOPs`, đặc trưng còn quá nông nên `CA` dễ tập trung nhầm vào vân thép nhiễu.
     - Đặt ở **Stage 7 (`7 x 7`)**: Không gian đã bị nén quá nhỏ (`7 x 7`), mất độ phân giải tọa độ nên `CA` mất tác dụng định hướng vết xước mảnh.
     - Đặt ở **Stage 4–6 (`28 x 28` và `14 x 14`, tổng 10 khối)**: Điểm cân bằng tối ưu — đặc trưng đã đủ chiều sâu ngữ nghĩa nhưng không gian vẫn đủ mịn để `CA` định vị chính xác trục `(X, Y)`.

### Ý tưởng 5: Phá Bẫy Bão hòa 99% bằng `Train from Scratch`, 3 Seeds & `Stress Test`
- **Vấn đề:** Thực nghiệm tham khảo cho thấy `NEU-DET` khá sạch; nếu nạp trọng số `Pretrained ImageNet`, ngay cả `MobileNetV2` gốc đã dễ dàng đạt `98.5% - 99.2%`. Khi mọi mô hình đều chạm ~99%, sự cải tiến của `CA-MS-MobileNetV2` chỉ còn chênh `0.2% - 0.4%` (tương đương 1 ảnh test) — rất dễ bị giảng viên bác bỏ vì không có ý nghĩa thống kê.
- **Giải pháp thực nghiệm công bằng tuyệt đối:**
  1. **Huấn luyện từ đầu (`Train from Scratch`):** Khởi tạo `Kaiming He` đồng nhất cho cả 3 mô hình (`weights=None`), chạy cùng bộ `AdamW + 5-epoch Warmup + CosineAnnealingLR + Label Smoothing 0.05`. Theo tham chiếu trên NEU, `MobileNetV2` train từ đầu đạt mức nền khoảng **`85% - 88%`**, tạo dư địa rõ ràng để chứng minh năng lực kiến trúc mới qua chuỗi tăng dần `Model 1 -> Model 2 -> Model 3` (đồng thời phù hợp với đầu vào 3 kênh đặc trưng luyện kim khác ảnh RGB tự nhiên).
  2. **Lặp lại 3 hạt giống ngẫu nhiên (`Seeds = [42, 123, 2026]`):** Mọi con số báo cáo đều ghi dưới dạng `Mean +/- Std` để chứng minh cải tiến không phải do may mắn ngẫu nhiên.
  3. **Kiểm thử Kép trên `Test_Conveyor_Stress`:** Ngoài tập test sạch `Test_NEU_Clean`, cả 3 mô hình đều phải thi đấu trên bản sao bị làm nhòe chuyển động (`Motion Blur 7px/11px`) và chói đèn (`Specular Glare`) mô phỏng điều kiện băng chuyền khắc nghiệt.

---

## 4. Hệ thống Kiến thức Học máy được Vận dụng trong Dự án

Dự án đóng gói trọn vẹn các trụ cột kiến thức cốt lõi của môn Học máy & Ứng dụng (họ CNN) thành một mạch lập luận thống nhất:

| Nhóm Kiến thức Môn học | Cách Hiện thực Cụ thể trong Đồ án | Thành viên Trình bày Chính |
| :--- | :--- | :--- |
| **Tiền xử lý & Kỷ luật Dữ liệu** | Thu thập đa nguồn, giải mã RLE, chuẩn hóa `224 x 224`, hợp nhất kênh `Gray/CLAHE/Sobel`, tăng cường xoay góc `x` phản chiếu gương, chống Data Leakage. | Gói 01 (Cả nhóm nắm) |
| **Kiến trúc CNN Chuyên sâu** | Tích chập tiêu chuẩn vs `Depthwise Separable Conv`, cấu trúc `Inverted Residual`, lý do dùng `Linear Bottleneck` (tránh ReLU làm mất thông tin khi nén kênh thấp), `Residual Skip Connection`. | Gói 02 & Gói 03 |
| **Cơ chế Chú ý (Attention)** | Tiến hóa từ Channel Attention (`SE`) -> Channel + Spatial (`CBAM`) -> `Coordinate Attention` (`X-Pool/Y-Pool` + `h-swish`) & Multi-Scale Receptive Field (`3 x 3` + `5 x 5`). | Gói 02 & Gói 03 |
| **Tối ưu hóa & Chống Overfitting** | Khởi tạo `Kaiming He`, `Label Smoothing (0.05)`, `Dropout (0.2)`, Weight Decay `AdamW`, lịch học `Warmup + CosineAnnealingLR`, Gradient Clipping, `Early Stopping` theo `Val Macro-F1`. | Gói 02 |
| **Thẩm định Thực nghiệm & Giải thích (XAI)** | Thực nghiệm đối chứng công bằng (`3 seeds Mean +/- Std`), `Ablation Study` tách thành phần & vị trí lớp, `Confusion Matrix`, `Macro-F1`, đo `Params/FLOPs/Latency (ms)`, trực quan `t-SNE` và bản đồ nhiệt `Grad-CAM`. | Gói 03 & Gói 04 |

---

## 5. Những Gì Nhóm Bắt Buộc Cần Đạt Được Cuối Kỳ (Mục tiêu & Tiêu chuẩn Hoàn thành)

### 5.1. Bốn Mục tiêu Khoa học Cần Chứng minh Bằng Số liệu Thực tế

[WARN] **Nguyên tắc Trung thực Khoa học Tuyệt đối:** Mọi kết quả dưới đây là **mục tiêu giả thuyết** cần được kiểm chứng bằng quá trình chạy code thật trên GPU Kaggle. Nếu một biến thể thử nghiệm ra kết quả thấp hơn dự kiến, nhóm phân tích trung thực nguyên nhân kỹ thuật chứ tuyệt đối không chỉnh sửa số liệu hay bỏ bớt hạt giống test.

1. **Mục tiêu 1 — Chứng minh Đóng góp Dữ liệu (Bảng 1 trên `Model 1`):**
   - Hiệu năng (`Accuracy`, `Macro-F1`) tăng tiến rõ ràng theo 4 bậc: `A (NEU gốc)` < `B (+Xoay góc x Reflect)` < `C (+Severstal & X-SDD)` < `D (+3 kênh Gray/CLAHE/Sobel)`.
2. **Mục tiêu 2 — Chứng minh Chuỗi Tiến hóa Mô hình (Bảng 2 qua 3 seeds `Mean +/- Std`):**
   - Xác lập thứ bậc nhất quán trên tập `Test_NEU_Clean` và `Test_Enriched`: `CA-MS-MobileNetV2 (Model 3) > CBAM-MobileNetV2 (Model 2) > MobileNetV2 (Model 1)`.
   - Phân tích ma trận nhầm lẫn cho thấy tỷ lệ nhầm giữa các cặp dễ lẫn (`crazing` vs `rolled-in_scale`, `scratches` vs `inclusion`) giảm rõ rệt từ Model 1 sang Model 3.
3. **Mục tiêu 3 — Chứng minh Tính Đúng đắn của Tinh chỉnh Thành phần & Vị trí Lớp (Bảng 3 Ablation):**
   - Tách riêng `+MS-DW` và `+CA` đều cải thiện so với `MobileNetV2` gốc, và kết hợp cả hai đạt điểm cao nhất.
   - Đặt `CA-MS` tại **`Stage 4-6`** đạt hiệu năng tốt hơn (hoặc cân bằng hiệu năng/chi phí vượt trội hơn) so với đặt dồn ở **`Stage 7`** và đặt tràn lan ở **`Stage 2-7`**.
4. **Mục tiêu 4 — Bảo toàn Tính Siêu nhẹ & Độ bền Băng chuyền (Bảng 2 & Bảng 4):**
   - `CA-MS-MobileNetV2` giữ quy mô gọn nhẹ (`Params < 2.6M`, `FLOPs < 0.36 GFLOPs`, kích thước file `.pth < 12 MB`, suy luận nhanh tính bằng mili-giây).
   - Trên tập nhiễu `Test_Conveyor_Stress` (`Motion Blur` & `Specular Glare`), mức sụt giảm độ chính xác của `Model 3` thấp hơn `Model 2` và `Model 1`; bản đồ `Grad-CAM` cho thấy `Model 3` bám sát toàn bộ đường lỗi thay vì trượt ra vùng lóa sáng.

### 5.2. Checklist 5 Sản phẩm Bàn giao Cuối kỳ (Definition of Done)

- [ ] **Sản phẩm 1 — Bộ Dữ liệu & Manifest Khóa Cứng:** Thư mục `manifests/` (`train.csv`, `val.csv`, `test_neu_clean.csv`, `test_enriched.csv`) + `stress_test/` với bằng chứng xác minh `0%` trùng ID ảnh gốc giữa `Train` và `Val/Test`.
- [ ] **Sản phẩm 2 — Kho Trọng số Chính thức (`.pth`):** Tối thiểu **9 checkpoint** tốt nhất theo `Val Macro-F1` (3 mô hình x 3 seeds `42, 123, 2026`), lưu kèm đầy đủ metadata tự mô tả (`model_kwargs`, `norm_mean`, `norm_std`, `class_names`) để nạp lại ở mọi môi trường.
- [ ] **Sản phẩm 3 — Cặp Notebook Tự chứa 100% Cho Demo & Kiểm tra Tái lập:**
  - `01_Train_Pipeline.ipynb`: Tái lập lại quá trình xử lý dữ liệu và huấn luyện -> xuất `.pth`.
  - `02_Demo_Upload_Inspect.ipynb`: Cho phép tải về máy và upload lại lên một phiên Kaggle/Colab trắng hoàn toàn, nạp bất kỳ file `.pth` và ảnh test nào để xuất ra: **(1) Bảng xác suất Top-3 nhãn**, **(2) Ảnh nhiệt `Grad-CAM` đối chiếu vùng nhìn**, **(3) Độ trễ suy luận (`ms/image`, `FPS`)**, và **(4) Tùy chọn chấm điểm lại cả thư mục test**.
  - Phải vượt qua bài kiểm tra chéo tải về -> upload lại -> `Run All` đạt `exit code: 0` bởi thành viên không phải tác giả chính.
- [ ] **Sản phẩm 4 — Bộ Số liệu & Đồ họa Báo cáo (4 Bảng + 8 Hình 300 DPI):** Đầy đủ Bảng 1–4 và Hình 1–8 đồng nhất tuyệt đối về màu sắc, font chữ, kích thước và số liệu chính xác tới 2 chữ số thập phân.
- [ ] **Sản phẩm 5 — Bản Báo cáo Khoa học 6 Chương (PDF) & Năng lực Vấn đáp Cả Nhóm:** Báo cáo trình bày theo chuẩn nghiên cứu (không viết như nhật ký code), trích dẫn tối thiểu 8–10 tài liệu gốc (MobileNetV2, CBAM, Coordinate Attention, NEU-DET, X-SDD...); toàn bộ 4 thành viên giải thích mạch lạc được quy trình dữ liệu, kiến trúc `CA-MS-MobileNetV2`, lý do chọn Stage 4-6 và kết quả thực nghiệm (theo cơ chế 70/30).

---

## 6. Lộ trình Đọc Tài liệu Tiếp theo cho Từng Thành viên

Để bắt tay ngay vào công việc trong **Ngày 1**, mỗi thành viên đọc tuần tự 4 tài liệu sau:

1. **Bước 1 (Vừa hoàn thành):** Tài liệu này — nắm trọn bài toán, 5 ý tưởng cốt lõi và mục tiêu cuối kỳ của nhóm.
2. **Bước 2 — Chọn Gói Sở trường:** Mở [00_TONG_QUAN_CHON_GOI_TASK.md](packages/00_TONG_QUAN_CHON_GOI_TASK.md) để đối chiếu 4 gói công việc (`Gói 01` Data, `Gói 02` Baseline/CBAM/Trainer, `Gói 03` `CA-MS` & Ablation, `Gói 04` XAI/Biểu đồ/Demo) và điền tên đăng ký.
3. **Bước 3 — Hiểu Luồng "Ai đợi Ai" & Cơ chế Chữ T (70/30):** Mở [00B_LUONG_PHOI_HOP_VA_HIEU_CHEO_DU_AN.md](packages/00B_LUONG_PHOI_HOP_VA_HIEU_CHEO_DU_AN.md) để biết 5 điểm nghẽn phụ thuộc từ Ngày 1–14, vòng review chéo PR và lịch họp Gate 1–4.
4. **Bước 4 — Hợp đồng Code & Thực thi Gói riêng:** Đọc kỹ [01_TECHNICAL_DESIGN_AND_CONTRACT.md](01_TECHNICAL_DESIGN_AND_CONTRACT.md) (đặc biệt phần chữ ký hàm & schema `.pth`), [02_WBS_14DAYS_AND_EVALUATION_RUBRIC.md](02_WBS_14DAYS_AND_EVALUATION_RUBRIC.md) và mở file sổ tay `GOI_0X_*.md` của mình để bắt đầu code.
