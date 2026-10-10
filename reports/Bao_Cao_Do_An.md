# PHÂN LOẠI KHUYẾT TẬT VI MÔ BỀ MẶT THÉP CÁN NÓNG TRÊN BĂNG CHUYỀN BẰNG MẠNG NƠ-RON TÍCH CHẬP SIÊU NHẸ CA-MS-MOBILENETV2

**Tên đề tài tiếng Anh:** *Hot-Rolled Steel Surface Micro-Defect Classification on High-Speed Conveyor Belts using Lightweight CA-MS-MobileNetV2*

**Học phần:** Đồ án Môn học Học máy và Ứng dụng  
**Đối tượng dữ liệu:** 6 lớp khuyết tật chuẩn công nghiệp (`NEU-DET`, `Severstal Steel`, `X-SDD`)  
**Môi trường thực nghiệm chính thức:** Python 3.11.9 | PyTorch 2.6.0+cu124 | NVIDIA GeForce RTX 3050 Laptop GPU  
**Thời điểm hoàn thiện:** Tháng 11/2026

---

## LỜI CẢM ƠN

Nhóm thực hiện xin gửi lời cảm ơn chân thành đến giảng viên hướng dẫn bộ môn Học máy và Ứng dụng đã định hướng phương pháp luận nghiên cứu khoa học chặt chẽ, từ khâu đặt bài toán công nghiệp thực tiễn, xây dựng quy trình dữ liệu chống rò rỉ, đến việc thiết kế thực nghiệm đối chứng công bằng nhiều hạt giống ngẫu nhiên và kiểm thử độ bền trong điều kiện khắc nghiệt. Nhóm cũng trân trọng sự đóng góp của cộng đồng nghiên cứu mã nguồn mở với các bộ dữ liệu chuẩn `NEU-DET`, `Severstal Steel Defect Detection` và `X-SDD` phục vụ quá trình đánh giá chéo và kiểm chứng tái lập.

---

## TÓM TẮT ĐỀ TÀI (ABSTRACT)

Kiểm tra chất lượng (Quality Control - QC) tự động bề mặt thép cán nóng trên dây chuyền sản xuất tốc độ cao đặt ra đồng thời ba thách thức kỹ thuật: (i) yêu cầu độ trễ suy luận tính bằng mili-giây với mô hình siêu nhẹ; (ii) sự chênh lệch lớn về tỷ lệ hình thái giữa các khuyết tật vi mô (`pitted_surface`, `crazing`) và vết xước dài hoặc mảng bám rộng (`scratches`, `patches`); và (iii) suy giảm chất lượng ảnh do rung lắc băng chuyền (`Motion Blur`) cùng phản quang ánh sáng nhà xưởng (`Specular Glare`). Mặt khác, thực nghiệm chỉ ra rằng bộ dữ liệu `NEU-DET` truyền thống (`1,800` ảnh sạch) dễ dẫn tới hiện tượng bão hòa hiệu năng gần `99%`, làm mờ nhạt sự khác biệt thực chất giữa các cải tiến kiến trúc CNN.

Đồ án này giải quyết bài toán trên theo hai trục đóng góp song hành:

1. **Đóng góp về Dữ liệu và Tiền xử lý Miền (`Data Enrichment & 3-Channel Feature Fusion`):** Nhóm mở rộng từ `1,800` ảnh `NEU-DET` bằng cách trích xuất chọn lọc các vùng quan tâm (`ROI 224 x 224`) đơn nhãn từ `Severstal Steel` (`700` ảnh thuộc 4 lớp trùng bản chất luyện kim) và `X-SDD` (`350` ảnh thuộc 2 lớp bổ khuyết `inclusion` và `rolled-in_scale`), nâng quy mô gốc lên `2,850` ảnh (`475` ảnh/lớp, `+58.3%`). Quy trình chia tập phân tầng khóa cứng tập kiểm thử và kiểm định trước khi thực hiện xoay/lật tăng cường bằng đệm phản chiếu gương `cv2.BORDER_REFLECT_101` (`6,600` ảnh huấn luyện), cam kết `0` rò rỉ dữ liệu (`0` trùng `origin_id`). Đồng thời, đầu vào được hợp nhất thành 3 kênh đặc trưng miền `[Grayscale | CLAHE | Bilateral+Sobel]` nhằm tăng cường vết nứt mảnh mà không làm nhiễu hạt nền của bề mặt rỗ.
2. **Đóng góp về Kiến trúc Mô hình (`CA-MS-MobileNetV2`):** Từ xương sống `MobileNetV2` huấn luyện từ đầu (khởi tạo Kaiming He), nhóm đề xuất khối `CA_MS_InvertedResidual` thay thế tích chập sâu `3 x 3` đơn tỷ lệ bằng nhánh chia đôi kênh đa tỷ lệ (`Channel-Split Multi-Scale DWConv 3 x 3 + 5 x 5`) kết hợp cơ chế `Coordinate Attention (CA)` phân rã gộp 1D theo hai trục tọa độ `(H, 1)` và `(1, W)` đặt có chọn lọc tại **Stage 4–6 (`28 x 28` và `14 x 14`)**.

Kết quả thực nghiệm trung bình qua 3 hạt giống ngẫu nhiên (`seeds = 42, 123, 2026`, tổng cộng `16` checkpoint kiểm chứng) cho thấy:
- **Đóng góp dữ liệu (Bảng 1):** Bổ sung đa nguồn nâng `Macro-F1` trên tập ngoài miền `Test_Enriched` từ `26.64%` lên `87.06%`, và hợp nhất 3 kênh đạt `Val Macro-F1` cao nhất `96.80%`.
- **Hiệu năng sạch và phương sai (Bảng 2):** Trên `Test_NEU_Clean`, cả ba mô hình đều chạm vùng bão hòa (`98.71% - 99.16%`), trong đó `CA-MS-MobileNetV2` đạt `98.98 +/- 0.58%` (ổn định hơn `CBAM-MobileNetV2` `98.71 +/- 1.31%`) với `2.612M` tham số, `0.338G` MACs, dung lượng `.pth` `10.25 MB` và tốc độ suy luận `18.19 ms/ảnh` (`55.0 FPS`) trên `NVIDIA GeForce RTX 3050 Laptop GPU`.
- **Độ bền băng chuyền (Bảng 4):** Trong điều kiện khắc nghiệt, `CA-MS-MobileNetV2` dẫn đầu tuyệt đối: `Blur Combined Macro-F1` đạt `63.72 +/- 4.48%` (vượt `CBAM-MobileNetV2` `60.26 +/- 5.01%` và `MobileNetV2` `54.22 +/- 3.47%`), `Blur 7px F1` đạt `71.45 +/- 4.69%`, và trên nhiễu chói sáng `Specular Glare` đạt `98.06 +/- 0.48%` với mức suy giảm tương đối chỉ `-0.93%` (`-0.92 pp`) so với `-2.54%` của `CBAM` và `-2.90%` của `MobileNetV2`.
- **Nghiên cứu cắt bỏ (Bảng 3, seed 42):** Thiết kế `CA-MS` tại `Stage 4-6` đạt `Blur F1 = 68.83%`, vượt xa Baseline (`50.23%`), `+MS-DW Only` (`62.07%`), `+CA Only` (`58.07%`), `Stage 7` (`63.16%`) và `Stage 2-7` (`54.20%` kèm độ trễ cao `25.36 ms` GPU / `73.13 ms` CPU). Toàn bộ quy trình được đóng gói thành hai Jupyter Notebook tự chứa 100%, vượt qua kiểm thử tải về và chạy lại độc lập không phụ thuộc mã nguồn ngoài.

**Từ khóa:** Phân loại khuyết tật bề mặt thép, `CA-MS-MobileNetV2`, `Coordinate Attention`, tích chập đa tỷ lệ chia kênh, làm giàu dữ liệu đa nguồn, `Grad-CAM`, độ bền băng chuyền.

---

## MỤC LỤC

- **Chương 1. Giới thiệu Đề tài**
- **Chương 2. Cơ sở Lý thuyết & Nghiên cứu Liên quan**
- **Chương 3. Phương pháp Đề xuất**
- **Chương 4. Thực nghiệm & Phân tích Kết quả**
- **Chương 5. Hệ thống Demo Độc lập & Kiểm thử Tái lập**
- **Chương 6. Kết luận & Hướng Phát triển**
- **Tài liệu Tham khảo (IEEE)**

### Danh mục Hình ảnh
- **Hình 1:** Phân bố số lượng mẫu 6 lớp theo nguồn dữ liệu (`NEU-DET`, `Severstal + X-SDD`, `Train Augmented Reflect-101`).
- **Hình 2:** Minh họa trực quan pipeline tiền xử lý 3 kênh `[Gray, CLAHE, Bilateral+Sobel]` và xoay góc `+30 độ` dùng `BORDER_REFLECT_101` đối chiếu với `Zero-Padding`.
- **Hình 3:** Sơ đồ kiến trúc chi tiết khối `CA_MS_InvertedResidual` và chiến lược đặt lớp tại Stage 4-6.
- **Hình 4:** Đường cong hội tụ huấn luyện (`Loss` và `Validation Macro-F1`) trung bình qua 3 hạt giống (`Mean +/- Std`).
- **Hình 5:** Ma trận nhầm lẫn chuẩn hóa tổng hợp trên 4 tập kiểm thử (`N = 4,950` lượt dự đoán): `MobileNetV2` đối chiếu `CA-MS-MobileNetV2`.
- **Hình 6:** Bản đồ nhiệt giải thích `Grad-CAM` đối chiếu 3 mô hình trên 4 lớp khuyết tật tiêu biểu (bao gồm ảnh sạch và ảnh nhòe chuyển động `7 px`).
- **Hình 7:** Biểu đồ giảm chiều `t-SNE` cho vector đặc trưng `1280-D` trên tập kiểm thử kết hợp (`N = 1,650`).
- **Hình 8:** Đường biên Pareto giữa độ bền nhòe chuyển động và chi phí tính toán (`FLOPs`) cùng mức suy giảm `Macro-F1` trên `Conveyor Stress Test`.

### Danh mục Bảng biểu
- **Bảng 1:** Đánh giá đóng góp dữ liệu làm giàu đa nguồn và hợp nhất 3 kênh đặc trưng (`MobileNetV2`, `Seed 42`).
- **Bảng 2:** So sánh chính thức chuỗi 3 mô hình qua 3 hạt giống (`Mean +/- Std`, `Seeds 42, 123, 2026`).
- **Bảng 3:** Nghiên cứu cắt bỏ thành phần và vị trí đặt lớp (`Ablation Study`, `Seed 42`, `fusion_3ch`).
- **Bảng 4:** Kiểm thử độ bền băng chuyền dưới tác động nhòe chuyển động (`7 px`, `11 px`) và lóa sáng phản quang (`Mean +/- Std`).

---

## CHƯƠNG 1. GIỚI THIỆU ĐỀ TÀI

### 1.1. Bối cảnh Kiểm tra Chất lượng Công nghiệp

Trong dây chuyền cán thép nóng hiện đại, tấm thép di chuyển liên tục qua các giá cán với tốc độ cao (`10 - 20 m/s`) dưới điều kiện nhiệt độ, hơi nước, bụi oxit và cường độ chiếu sáng thay đổi liên tục. Các khuyết tật vi mô xuất hiện ngay trên bề mặt phôi thép nếu không được phát hiện và phân loại kịp thời sẽ dẫn đến nứt gãy kết cấu ở các công đoạn dập nguội tiếp theo, gây phế phẩm hàng loạt và tổn thất kinh tế lớn. Phương pháp kiểm tra thủ công bằng mắt thường của công nhân không thể đáp ứng tốc độ băng chuyền liên tục, dễ sai sót do mệt mỏi thị giác và thiếu tính nhất quán.

Sự phát triển của thị giác máy tính công nghiệp (Industrial Computer Vision) cho phép gắn camera tuyến tính tốc độ cao phía trên băng chuyền để chụp và phân loại tự động từng khung ảnh bề mặt thép. Tuy nhiên, việc đưa các mạng nơ-ron tích chập (CNN) từ phòng thí nghiệm ra môi trường sản xuất thực tế đòi hỏi phải giải quyết đồng thời bài toán đánh đổi giữa **độ chính xác nhận diện hình thái đa tỷ lệ**, **độ bền trước nhiễu môi trường** và **ngân sách tính toán siêu nhẹ** để vận hành trong thời gian thực (mili-giây).

### 1.2. Đặc thù 6 Lớp Khuyết tật Chuẩn và Thách thức Thị giác

Hệ thống giải quyết bài toán phân loại 6 dạng khuyết tật bề mặt thép cán nóng kinh điển theo phân loại chuẩn `NEU-DET`:

| Mã lớp | Tên nhãn chuẩn | Tên tiếng Việt | Đặc điểm vật lý & Hình thái thị giác | Nhầm lẫn phổ biến |
| :---: | :--- | :--- | :--- | :--- |
| `0` | `crazing` | Nứt mạng nhện | Mạng đường nứt mảnh đan xen chằng chịt, độ tương phản thấp trong vùng thép tối | Dễ nhầm với `rolled-in_scale` khi đường nứt bị mờ nhòe |
| `1` | `inclusion` | Tạp chất lẫn xỉ | Đốm hoặc vệt tạp chất tối/sáng bất định nằm lẫn theo thớ cán | Dễ nhầm với `scratches` ngắn hoặc `pitted_surface` lớn |
| `2` | `patches` | Mảng bám bề mặt | Vùng loang màu diện tích rộng, ranh giới không đều, phụ thuộc sắc độ nền | Dễ mất tương phản biên nếu lạm dụng cân bằng sáng |
| `3` | `pitted_surface` | Rỗ bề mặt | Cụm nhiều lỗ rỗ vi mô kích thước vài pixel phân tán cục bộ | Nhạy cảm cao với nhiễu hạt do CLAHE khuếch đại |
| `4` | `rolled-in_scale` | Vảy cán ép | Mảng vảy oxit bị ép dẹt thành dải gồ ghề theo phương cán | Dễ nhầm với `crazing` hoặc `patches` |
| `5` | `scratches` | Vết xước dài | Vệt hằn tuyến tính sắc nét nhưng mảnh và kéo dài xuyên khung ảnh | Các mạng dùng gộp toàn cục dễ mất thông tin định hướng dài |

Từ bảng phân loại trên, ba thách thức kỹ thuật cốt lõi được xác lập:
1. **Ràng buộc độ trễ thời gian thực:** Camera công nghiệp cần tốc độ xử lý hàng chục khung hình mỗi giây (`>= 30 FPS` trên GPU nhúng/laptop), giới hạn dung lượng mô hình ở mức vài triệu tham số (`< 3M` params, `< 0.4 G` MACs).
2. **Độ lệch cực lớn về thang đo hình thái (Multi-Scale Variance):** Một bộ lọc `3 x 3` đơn lẻ phù hợp với lỗ rỗ `pitted_surface` nhưng có trường nhìn (receptive field) quá hẹp để bao quát một vết xước dài `scratches` hay mảng `patches` rộng.
3. **Nhiễu khắc nghiệt trên băng chuyền:** Rung động cơ khí gây nhòe chuyển động theo phương ngang (`Motion Blur`), trong khi đèn chiếu kết hợp bề mặt kim loại bóng gây vùng lóa sáng cục bộ (`Specular Glare`).

### 1.3. Các Rủi ro Phương pháp luận cần Hóa giải

Qua khảo sát các đồ án và nghiên cứu hiện hành trên dữ liệu bề mặt thép, nhóm nhận diện 4 điểm nghẽn kỹ thuật phổ biến làm sai lệch kết luận khoa học:
1. **Bẫy bão hòa 99% (Ceiling Effect):** Tập `NEU-DET` gốc chỉ gồm `1,800` ảnh sạch. Khi tận dụng trọng số `Pretrained ImageNet`, ngay cả `MobileNetV2` gốc đã dễ dàng đạt xấp xỉ `99%`, khiến độ chênh của mô hình đề xuất chỉ còn `0.1% - 0.3%` (tương đương 1-2 ảnh kiểm thử) và không đủ ý nghĩa thống kê.
2. **Bẫy lệch nhãn khi ghép `Severstal Steel`:** Tập `Severstal` trên Kaggle chỉ có 4 lớp lỗi (`Class 1..4`) và hoàn toàn thiếu `inclusion` và `rolled-in_scale`. Ghép trực tiếp thiếu chọn lọc sẽ làm sai lệch ánh xạ ngữ nghĩa luyện kim.
3. **Bẫy tiền xử lý CLAHE và viền đen khi xoay ảnh:** Áp `CLAHE` lên cả 3 kênh khiến nhiễu hạt của `pitted_surface` bị khuếch đại thành đốm rỗ giả và làm mất sắc độ tối nền của `patches`. Bên cạnh đó, xoay góc nghiêng bằng đệm `0` (`Zero-Padding`) sinh ra bốn tam giác đen sắc nét ở góc ảnh khiến CNN học nhầm làm cạnh vết nứt.
4. **Hạn chế của `SE` và `CBAM` với khuyết tật định hướng dài:** Phép gộp toàn cục `GAP/GMP` ép bản đồ đặc trưng `H x W` thành `1 x 1` làm mất tọa độ vị trí dài theo trục `(X, Y)`.

### 1.4. Mục tiêu và Đóng góp Chính của Đồ án

Để giải quyết triệt để các thách thức trên, đồ án đóng góp hai trụ cột hoàn chỉnh:
- **Trụ cột 1 — Làm giàu dữ liệu đa nguồn chuẩn luyện kim và biểu diễn 3 kênh miền:** Hợp nhất `NEU-DET` (`1,800`), `Severstal Steel` (`700` ROI đơn nhãn sạch) và `X-SDD` (`350` ảnh cùng miền thép cán nóng) lên `2,850` ảnh gốc cân bằng `475`/lớp; khóa cứng quy trình chia tập chống rò rỉ dữ liệu (`Zero Data Leakage`) trước khi tăng cường xoay/lật với `BORDER_REFLECT_101`; thiết kế biểu diễn 3 kênh bổ trợ `[Grayscale | CLAHE | Bilateral+Sobel]` và bộ kiểm thử độ bền `Test_Conveyor_Stress`.
- **Trụ cột 2 — Kiến trúc `CA-MS-MobileNetV2` siêu nhẹ và đánh giá khoa học nghiêm ngặt:** Tích hợp **Channel-Split Multi-Scale Depthwise Conv (`3 x 3 + 5 x 5`)** và **Coordinate Attention (`CA`)** tại **Stage 4–6** (`28 x 28` và `14 x 14`). Thực hiện huấn luyện từ đầu (`Train from Scratch`, khởi tạo Kaiming He) qua 3 hạt giống ngẫu nhiên (`42, 123, 2026`), chứng minh định lượng bằng 4 bảng thực nghiệm (`Tables 1-4`), 8 biểu đồ chuẩn `300 DPI` (gồm `Grad-CAM` và `t-SNE`), và đóng gói thành cặp Notebook tự chứa `100%` kiểm chứng trên môi trường sạch.

---

## CHƯƠNG 2. CƠ SỞ LÝ THUYẾT & NGHIÊN CỨU LIÊN QUAN

### 2.1. Mạng Nơ-ron Tích chập và Tích chập Sâu Tách biệt

Mạng nơ-ron tích chập (CNN) trích xuất đặc trưng phân cấp từ cạnh/góc đơn giản ở tầng nông đến ngữ nghĩa khuyết tật phức tạp ở tầng sâu thông qua phép tích chập 2D. Với một lớp tích chập tiêu chuẩn nhận đầu vào kích thước `D_F x D_F x M` và xuất ra đầu ra `D_F x D_F x N` bằng bộ lọc nhân `D_K x D_K`, chi phí tính toán (số phép nhân-cộng MACs) là:

```text
Cost_StdConv = D_K * D_K * M * N * D_F * D_F
```

Nhằm cắt giảm mạnh chi phí trên thiết bị biên, kiến trúc họ MobileNet thay thế tích chập tiêu chuẩn bằng **Tích chập Sâu Tách biệt (`Depthwise Separable Convolution`)**, phân rã phép tính thành hai bước liên tiếp:
1. **Depthwise Convolution (`DWConv`):** Áp dụng đúng 1 bộ lọc không gian `D_K x D_K` cho từng kênh độc lập (`groups = M`), không trộn thông tin giữa các kênh.
2. **Pointwise Convolution (`PWConv 1 x 1`):** Dùng bộ lọc `1 x 1` để kết hợp tuyến tính đầu ra qua `N` kênh mới.

Tổng chi phí tính toán khi đó giảm xuống còn:

```text
Cost_DW_Sep = (D_K * D_K * M * D_F * D_F) + (M * N * D_F * D_F)
Ty le tiet kiem = Cost_DW_Sep / Cost_StdConv = (1 / N) + (1 / (D_K * D_K))
```

Với nhân `3 x 3` (`D_K = 3`) và `N >= 64`, chi phí tính toán giảm xấp xỉ **8 đến 9 lần** so với tích chập tiêu chuẩn.

### 2.2. Kiến trúc `MobileNetV2`: Inverted Residual và Linear Bottleneck

`MobileNetV2` (Sandler et al., CVPR 2018) khắc phục hai nhược điểm của `MobileNetV1` bằng hai cơ chế cốt lõi trong khối **Inverted Residual Block**:

1. **Cấu trúc Nén - Mở rộng - Nén (`Inverted Residual`):** Khác với khối Residual truyền thống (rộng -> nén -> rộng), `MobileNetV2` nhận đầu vào số kênh nhỏ `C_in` (bottleneck), dùng `Conv 1 x 1` mở rộng số kênh lên `C_exp = t * C_in` (hệ số mở rộng `t = 6`), thực hiện trích xuất không gian bằng `DWConv 3 x 3 + BN + ReLU6` trên không gian giàu kênh, sau đó chiếu nén trở lại `C_out` kênh. Kết nối tắt (`Residual Skip Connection`) nối trực tiếp giữa hai lớp cổ chai khi `stride == 1` và `C_in == C_out`.
2. **Cổ chai Tuyến tính (`Linear Bottleneck`):** Khi biểu diễn dữ liệu nằm trên đa tạp chiều thấp (low-dimensional manifold), hàm kích hoạt phi tuyến `ReLU6` cắt bỏ toàn bộ giá trị âm sẽ gây mất mát thông tin nghiêm trọng. Do đó, lớp `Conv 1 x 1` chiếu nén cuối khối bắt buộc **không dùng `ReLU6`** (chỉ giữ `Conv 1 x 1 + BatchNorm2d`), giúp bảo toàn toàn vẹn biểu diễn đặc trưng.

Cấu trúc chuẩn `MobileNetV2` (`width_mult = 1.0`, đầu vào `224 x 224 x 3`) gồm 1 lớp Stem (`Conv 3 x 3`, `s=2`), 7 Stage với tổng cộng `17` khối `InvertedResidual`, và đầu phân loại (`Conv 1 x 1` mở rộng lên `1280` kênh -> `Global Average Pooling` -> `Dropout(0.2)` -> `Linear(1280, 6)`).

### 2.3. Cơ chế Chú ý: Từ `SE`, `CBAM` đến `Coordinate Attention`

Các cơ chế chú ý (`Attention`) giúp mạng CNN tự động nhấn mạnh vùng khuyết tật và triệt tiêu nhiễu hạt nền thép:

1. **Squeeze-and-Excitation (`SE`, Hu et al., CVPR 2018):** Dùng `Global Average Pooling (GAP)` nén bản đồ đặc trưng `(B, C, H, W)` thành vector `(B, C, 1, 1)` để học trọng số kênh thông qua hai lớp `FC` cổ chai. Hạn chế cố hữu của `SE` là hoàn toàn bỏ qua vị trí không gian `(x, y)` của đối tượng.
2. **Convolutional Block Attention Module (`CBAM`, Woo et al., ECCV 2018):** Mở rộng `SE` bằng hai mô-đun nối tiếp:
   - *Channel Attention:* Chạy song song `GAP` và `Global Max Pooling (GMP)` qua một MLP `1 x 1` dùng chung rồi cộng lại và qua `Sigmoid`.
   - *Spatial Attention:* Tính trung bình và cực đại theo chiều kênh tạo bản đồ `(B, 2, H, W)`, rồi đưa qua `Conv 7 x 7` để sinh mặt nạ không gian.
   Tuy nhiên, do bước `Channel Attention` vẫn nén toàn bộ không gian `H x W -> 1 x 1` và bước `Spatial Attention` dùng nhân `7 x 7` cục bộ với chỉ 2 kênh tóm tắt, `CBAM` khó duy trì mối quan hệ định hướng tầm xa dọc theo các vết xước mảnh hoặc rạn nứt kéo dài, đồng thời nhạy cảm với nhiễu biên ảnh.
3. **Coordinate Attention (`CA`, Hou et al., CVPR 2021):** Giải quyết điểm yếu của `SE` và `CBAM` bằng cách phân rã phép gộp toàn cục 2D thành **hai phép gộp 1D độc lập theo hai trục tọa độ** `(H, 1)` và `(1, W)`:
   - Nhánh ngang (`X-Pool`): Mã hóa từng hàng theo chiều cao `h` với hạt nhân `(1, W)`, giữ nguyên tọa độ dọc `Y`.
   - Nhánh dọc (`Y-Pool`): Mã hóa từng cột theo chiều rộng `w` với hạt nhân `(H, 1)`, giữ nguyên tọa độ ngang `X`.
   Nhờ hai vector trọng số cặp `(a_h, a_w)`, khối `CA` có khả năng định vị chính xác tọa độ hàng và cột giao nhau tại thân vết xước dài hoặc vùng rỗ cục bộ với chi phí tính toán rất nhỏ.

### 2.4. Tổng quan Nghiên cứu Liên quan

Bài toán phân loại khuyết tật bề mặt thép cán nóng đã được nghiên cứu rộng rãi trên các tập chuẩn công nghiệp:
- Song và Yan [1] xây dựng bộ dữ liệu `NEU-DET` gồm `1,800` ảnh xám (`200 x 200`, 6 lớp x 300 ảnh) cùng phương pháp trích chọn đặc trưng kết cấu cục bộ.
- Feng et al. [2] công bố bộ `X-SDD` mở rộng các dạng khuyết tật đặc thù trên dải thép cán nóng (trong đó có `Slag inclusion` và `Oxide scale`), đồng nhất về điều kiện vật liệu và quang học công nghiệp với nhóm tác giả NEU.
- Cuộc thi `Severstal: Steel Defect Detection` [3] cung cấp ảnh độ phân giải cao `256 x 1600` kèm mặt nạ phân đoạn `RLE` cho 4 dạng khuyết tật phổ biến nhưng thiếu vắng `inclusion` và `rolled-in_scale`.
- Nhiều công trình gần đây kết hợp các kiến trúc siêu nhẹ `MobileNetV2` [4], cơ chế chú ý `SE` [5] và `CBAM` [6] nhằm tăng độ chính xác nhận diện thép. Tuy vậy, phần lớn các nghiên cứu trước đây dựa trên trọng số `Pretrained ImageNet` trên tập đơn nguồn `NEU-DET` (nơi độ chính xác dễ bão hòa ở mức ~`99%`) và thiếu kiểm chứng định lượng khi băng chuyền chịu nhòe chuyển động mạnh (`Motion Blur`) hoặc lóa sáng (`Specular Glare`). Công trình `Coordinate Attention` [7] mở ra hướng định vị theo trục tọa độ cho mạng di động, là cơ sở trực tiếp để đồ án thiết kế kiến trúc `CA-MS-MobileNetV2` kết hợp `Grad-CAM` [8] và kiểm thử đa kịch bản thực tế.

---

## CHƯƠNG 3. PHƯƠNG PHÁP ĐỀ XUẤT

### 3.1. Thu thập và Làm giàu Dữ liệu Đa nguồn Đúng Bản chất Luyện kim

Để khắc phục quy mô nhỏ của `NEU-DET` (`1,800` ảnh) và tránh lỗi ghép thiếu nhãn từ `Severstal`, nhóm hợp nhất ba bộ dữ liệu công nghiệp cùng miền thép cán nóng thành tập chuẩn `224 x 224` qua mã nguồn tự động `src/datasets/roi_extractor.py`:

| Nguồn dữ liệu | Kho lưu trữ | Số mẫu gốc | Ánh xạ sang 6 lớp chuẩn | Quy tắc trích xuất ROI `224 x 224` |
| :--- | :--- | :---: | :--- | :--- |
| **NEU-DET** | `newguyme/neu_cls` | `1,800` (`300`/lớp) | Đầy đủ 6 lớp (`0..5`) | Ảnh xám `200 x 200` resize song tuyến (`cv2.INTER_LINEAR`) lên `224 x 224` |
| **Severstal Steel** | `Voxel51/severstal_steel_defects` | `700` (`175`/lớp x 4 lớp) | `Class 1 -> pitted_surface`<br>`Class 2 -> crazing`<br>`Class 3 -> scratches`<br>`Class 4 -> patches` | Giải mã mặt nạ `zlib+base64` (`256 x 1600`); chỉ lọc ảnh **đơn nhãn**; giữ connected component có `area >= 256 px` và `max(w, h) <= 384 px`; cắt khung vuông `>= 224 x 224` lấy tâm bbox (pad `BORDER_REFLECT_101` nếu sát biên) và resize `224 x 224` |
| **X-SDD** | `Zhaosxian/SteelDefectX` | `350` (`175`/lớp x 2 lớp) | `Slag inclusion -> inclusion`<br>`Oxide scale (plate + temp) -> rolled-in_scale` | Kiểm tra tránh trùng tiền tố tên tệp NEU; pad vuông bằng `BORDER_REFLECT_101` giữ nguyên tỷ lệ hình học rồi resize `224 x 224` |
| **Tổng hợp nhất** | **3 nguồn đồng bộ** | **`2,850` (`475`/lớp)** | **Cân bằng tuyệt đối 6 lớp** | **Tăng quy mô dữ liệu gốc thêm `+58.3%` so với NEU-DET thuần** |

![Hình 1: Phân bố số lượng mẫu 6 lớp theo nguồn dữ liệu trước và sau làm giàu và tăng cường.](figures/fig1_class_distribution.png)

Như thể hiện tại **Hình 1**, mỗi lớp đều có đúng `300` ảnh `NEU-DET` và `175` ảnh bổ sung (`Severstal` hoặc `X-SDD`), tổng cộng `475` ảnh gốc/lớp trước khi chia tập và tăng cường dữ liệu.

### 3.2. Quy trình Chia tập Chống Rò rỉ Dữ liệu và Tăng cường `BORDER_REFLECT_101`

Quy tắc bất di bất dịch được áp dụng là **tuyệt đối không tăng cường xoay/lật trước khi chia tập**. Toàn bộ `2,850` ảnh gốc có mã định danh `origin_id` duy nhất được chia phân tầng theo `(label, source)` với `seed = 42` và khóa băm SHA256 trong `data/processed/manifests/MANIFEST_LOCK.json`:

| Tên tập dữ liệu | Số lượng ảnh | Số `origin_id` | Phân bố theo nguồn | Mục đích sử dụng |
| :--- | :---: | :---: | :--- | :--- |
| `test_neu_clean` | `360` (`60`/lớp) | `360` | `360` NEU-DET (`20%` NEU) | Tập kiểm thử chuẩn đối chiếu bài báo |
| `test_enriched` | `210` (`35`/lớp) | `210` | `140` Severstal + `70` X-SDD (`20%` nguồn bổ sung) | Kiểm thử tổng quát hóa ngoài miền NEU |
| `val` | `342` (`57`/lớp) | `342` | `216` NEU + `84` Severstal + `42` X-SDD (`15%` còn lại) | Chọn checkpoint tốt nhất theo `Val Macro-F1` |
| `train_raw` | `1,938` (`323`/lớp) | `1,938` | `1,224` NEU + `476` Severstal + `238` X-SDD (`85%` còn lại) | Nguồn gốc sinh tập huấn luyện làm giàu |
| `train_neu_raw` | `1,224` (`204`/lớp) | `1,224` | `1,224` NEU-DET (rút từ `train_raw`) | Huấn luyện đối chứng Config A (Bảng 1) |
| `train_neu_aug` | `4,500` (`750`/lớp) | `1,224` | `4,500` NEU-DET (xoay/lật từ `train_neu_raw`) | Huấn luyện đối chứng Config B (Bảng 1) |
| `train_aug` | `6,600` (`1,100`/lớp) | `1,938` | `4,168` NEU + `1,622` Severstal + `810` X-SDD | Huấn luyện chính thức Config C, D, Bảng 2, Bảng 3 |

Chỉ riêng `train_raw` và `train_neu_raw` được mở rộng bằng bộ 12 phép biến đổi hình học (`rot_m30`, `rot_p30`, `rot_m15`, `rot_p15`, `rot_90`, `rot_180`, `rot_270`, `flip_h`, `flip_v`, `rot_p15_fliph`, `rot_m15_flipv`, `rot_90_fliph`) sử dụng nội suy `INTER_LINEAR` kết hợp **`cv2.BORDER_REFLECT_101`** để vân thép ở mép ảnh phản chiếu liên tục, triệt tiêu hoàn toàn viền đen tam giác giả ở 4 góc. Tổng số ảnh `224 x 224` hợp lệ trên đĩa đạt `11,239` ảnh với **`0` giao cắt `origin_id`** giữa bất kỳ cặp `Train` và `Val/Test` nào.

### 3.3. Biểu diễn 3 Kênh Đặc trưng Miền (`3-Channel Domain Feature Fusion`)

Thay vì nhân bản ảnh xám `[Gray, Gray, Gray]` (`gray_3ch`) hoặc nhân bản CLAHE (`clahe_3ch`) gây khuếch đại nhiễu hạt, mỗi ảnh xám `224 x 224` (`uint8`) được biến đổi thành tensor 3 kênh bổ trợ (`fusion_3ch` trong `src/datasets/transforms.py`):

```text
Input Gray (224 x 224, uint8)
  |-- Channel 0 (C0 - Intensity):       gray (bao toan sac do nen cho patches & rolled-in_scale)
  |-- Channel 1 (C1 - Local Contrast):  CLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
  +-- Channel 2 (C2 - Edge Structure):
        denoised = cv2.bilateralFilter(gray, d=5, sigmaColor=35, sigmaSpace=35)
        gx = cv2.Sobel(denoised, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(denoised, cv2.CV_32F, 0, 1, ksize=3)
        C2 = np.clip(cv2.magnitude(gx, gy), 0, 255).astype(np.uint8)
```

Sau khi chia `255.0` đưa về `[0, 1]`, bộ thống kê chuẩn hóa `(mean, std)` được tính **chỉ trên tập huấn luyện** (không dùng thông số ImageNet) và lưu thẳng vào metadata của từng file checkpoint `.pth`. Với tập `train_aug` (`6,600` ảnh, `fusion_3ch`), giá trị chuẩn hóa thực đo là:
- `norm_mean = [0.4670, 0.4912, 0.0927]`
- `norm_std  = [0.2002, 0.1891, 0.1134]`

![Hình 2: Minh họa trực quan 3 kênh đặc trưng miền và phép xoay góc +30 độ dùng BORDER_REFLECT_101 so với Zero-Padding.](figures/fig2_preprocessing_grid.png)

**Hình 2** minh họa rõ ưu thế của thiết kế này trên 3 lớp `Scratches`, `Crazing` và `Pitted Surface`: kênh C1 làm nổi bật mạng nứt `crazing` tối mờ, kênh C2 lọc mịn hạt nền bằng Bilateral Filter trước khi trích xuất biên Sobel sắc nét cho vết xước `scratches`, trong khi cột thứ 5 (`Reflect-101`) giữ nguyên cấu trúc nền thép liền mạch ở 4 góc so với 4 mảng đen góc nhọn ở cột thứ 6 (`Zero-Pad`).

### 3.4. Tập Kiểm thử Độ bền Băng chuyền (`Test_Conveyor_Stress`) và Quy chuẩn Huấn luyện

Từ `360` ảnh sạch `test_neu_clean`, bộ sinh nhiễu tất định `src/engine/stress_generator.py` (`seed = 42`) tạo ra 4 tập đánh giá công nghiệp cố định:
1. **`test_blur_7px` (`360` ảnh) và `test_blur_11px` (`360` ảnh):** Tích chập hạt nhân nhòe chuyển động nằm ngang có độ dài `L = 7 px` (rung vừa) và `L = 11 px` (rung mạnh), chuẩn hóa tổng `1.0`, dùng `BORDER_REFLECT_101` để không sinh viền đen giả. Hai tập này hợp nhất thành **`test_blur` (`720` ảnh)**.
2. **`test_glare` (`360` ảnh):** Cộng mặt nạ phản quang Gaussian 2D ngẫu nhiên có định seed với tâm `(cx, cy)` nằm trong `[0.15W, 0.85W] x [0.15H, 0.85H]`, biên độ `amplitude = 0.35`, độ lệch chuẩn `sigma = 45.0 px`, cắt ngưỡng `[0, 1]` mô phỏng ánh đèn nhà xưởng lóa sáng trên thép bóng.

Toàn bộ `16` thí nghiệm chính thức tuân thủ nghiêm ngặt cùng bộ siêu tham số trong `configs/default.yaml`:
- **Khởi tạo:** Huấn luyện hoàn toàn từ đầu (`Train from Scratch`, `weights=None`) bằng khởi tạo Kaiming He (`init_kaiming_weights`) đồng nhất cho cả 3 kiến trúc [9].
- **Tối ưu hóa & Điều chỉnh:** `epochs = 80`, `batch_size = 32`, `optimizer = AdamW` (`lr = 0.001`, `weight_decay = 0.0001`) [10], lịch học `5-epoch Linear Warmup` nối tiếp `CosineAnnealingLR` (`eta_min = 0.00001`), `CrossEntropyLoss` với `label_smoothing = 0.05`, cắt gradient `grad_clip_norm = 2.0`, và `Early Stopping patience = 15` theo `Val Macro-F1`.
- **Kiểm soát ngẫu nhiên:** Toàn bộ 3 mô hình chính thức đều huấn luyện qua `3 random seeds = [42, 123, 2026]` với `cudnn.deterministic = True` và lưu checkpoint tốt nhất theo chuẩn Contract 4.3.

### 3.5. Kiến trúc Đề xuất `CA-MS-MobileNetV2`

Nhằm khắc phục điểm mù mất tọa độ định hướng của `CBAM` và trường nhìn cục bộ hẹp `3 x 3` của `MobileNetV2`, nhóm thiết kế khối **`CA_MS_InvertedResidual`** (`src/models/ca_ms_mobilenet_v2.py`) với ba cải tiến tích hợp chặt chẽ:

#### 3.5.1. Tích chập Sâu Đa tỷ lệ Chia kênh (`Channel-Split Multi-Scale DWConv`)
Trong khối Inverted Residual mở rộng (`t = 6`), số kênh trung gian `C_exp = 6 * C_in` khá dồi dào (`192` đến `576` kênh tại Stage 4-6). Nếu chạy song song cả `DWConv 3 x 3` và `DWConv 5 x 5` trên toàn bộ `C_exp` kênh thì tổng hệ số chi phí không gian là `3^2 + 5^2 = 34` (tăng `3.78` lần chi phí DW so với `3^2 = 9`). Thay vào đó, nhóm chia đôi `feat` theo chiều kênh:

```text
x1, x2 = torch.split(feat, [C1, C2], dim=1)   # C1 = C_exp // 2, C2 = C_exp - C1
out1   = DWConv_3x3(x1, stride=s, pad=1) + BN + ReLU6   # Nhay voi ro vi mo, nut manh
out2   = DWConv_5x5(x2, stride=s, pad=2) + BN + ReLU6   # Truong nhin rong cho xuoc dai, mang bam
out_ms = torch.cat([out1, out2], dim=1)                 # Tron cheo da ty le o lop 1x1 Project phia sau
```

Nhờ chia đôi kênh, mật độ phép tính DWConv trung bình mỗi kênh chỉ là `0.5 * 9 + 0.5 * 25 = 17` (giảm một nửa so với chạy song song toàn kênh); và do phần lớn MACs của `InvertedResidual` nằm ở hai lớp `1 x 1` Expand và Linear Projection, tổng MACs toàn mạng khi kết hợp thêm Coordinate Attention chỉ tăng **`+3.4%`** (`0.3263G -> 0.3375G`).

#### 3.5.2. Cơ chế Chú ý Tọa độ (`Coordinate Attention - CA`)
Đặt ngay sau bước ghép đa tỷ lệ `out_ms` có kích thước `(B, C_exp, H', W')`, mô-đun `CoordinateAttention` (`src/models/coordinate_attention.py`, `reduction = 32`) thực hiện hai phép gộp 1D trực giao để giữ tọa độ không gian theo trục đứng `H'` và trục ngang `W'`:

```text
1. Gop 1D truc giao:
   z_h(c, h) = (1 / W') * sum_{0 <= i < W'} out_ms(c, h, i)    -> shape (B, C_exp, H', 1)
   z_w(c, w) = (1 / H') * sum_{0 <= j < H'} out_ms(c, j, w)    -> shape (B, C_exp, 1, W')

2. Ma hoa khong gian chung:
   y = torch.cat([z_h, z_w.permute(0, 1, 3, 2)], dim=2)        -> shape (B, C_exp, H' + W', 1)
   f = h_swish(BN(Conv_1x1(y)))                                -> C_exp -> mip = max(8, C_exp // 32)

3. Tach truc & Tao trong so chu y:
   f_h, f_w = torch.split(f, [H', W'], dim=2)
   a_h = sigmoid(Conv_h_1x1(f_h))                              -> shape (B, C_exp, H', 1)
   a_w = sigmoid(Conv_w_1x1(f_w.permute(0, 1, 3, 2)))          -> shape (B, C_exp, 1, W')

4. Tai hieu chuan dac trung:
   out_ca = out_ms * a_h * a_w
```

Tại mỗi điểm `(h, w)`, giá trị `a_h(h) * a_w(w)` mã hóa sự hiện diện đồng thời của khuyết tật theo cả hàng `h` và cột `w`, giúp mô hình bám dọc toàn bộ thân vết xước dài thay vì chỉ chấm một điểm rời rạc.

#### 3.5.3. Chiến lược Vị trí Đặt Lớp tại Stage 4–6 (`28 x 28` và `14 x 14`)

![Hình 3: Sơ đồ luồng tensor khối CA_MS_InvertedResidual và vị trí nâng cấp Stage 4-6 trong xương sống MobileNetV2.](figures/fig3_ca_ms_architecture.png)

Như minh họa ở **Hình 3(b)**, trong 7 Stage (`17` khối) của `MobileNetV2`, nhóm chỉ nâng cấp **10 khối thuộc Stage 4, Stage 5 và Stage 6**:
- **Giữ nguyên Stage 1–3 (`112 x 112`, `56 x 56`):** Bản đồ đặc trưng quá lớn khiến phép gộp 1D và nhân `5 x 5` tiêu tốn nhiều độ trễ suy luận, trong khi đặc trưng tầng nông còn nhiều nhiễu hạt bề mặt thép.
- **Tập trung tại Stage 4–6 (`28 x 28 -> 14 x 14 -> 7 x 7`):** Ở độ phân giải `28 x 28` (4 khối Stage 4) và `14 x 14` (3 khối Stage 5 + 3 khối Stage 6), đặc trưng đã mang đủ ngữ nghĩa khuyết tật nhưng lưới tọa độ `28` và `14` vẫn đủ mịn để `CA` định vị hướng vết xước và mảng bám.
- **Giữ nguyên Stage 7 (`7 x 7`):** Lưới `7 x 7` đã bị nén thô, làm suy giảm lợi thế định vị tọa độ chính xác của `CA`. Giả thuyết thiết kế này được kiểm chứng định lượng trực tiếp ở Bảng 3.

| Thành phần kiến trúc | Kích thước đầu vào | `MobileNetV2` (Model 1) | `CBAM-MobileNetV2` (Model 2) | `CA-MS-MobileNetV2` (Model 3) |
| :--- | :---: | :--- | :--- | :--- |
| Stem | `224 x 224 x 3` | `Conv 3x3 (s=2)` -> `32` | Giữ nguyên | Giữ nguyên |
| Stage 1 (`t=1, n=1, s=1`) | `112 x 112 x 32` | `InvRes` -> `16` | Giữ nguyên | Giữ nguyên |
| Stage 2 (`t=6, n=2, s=2`) | `112 x 112 x 16` | `InvRes` -> `24` | Giữ nguyên | Giữ nguyên |
| Stage 3 (`t=6, n=3, s=2`) | `56 x 56 x 24` | `InvRes` -> `32` | `InvRes + CBAM` (`3` khối) | Giữ nguyên |
| **Stage 4 (`t=6, n=4, s=2`)** | **`28 x 28 x 32`** | `InvRes` -> `64` | `InvRes + CBAM` (`4` khối) | **`CA_MS_InvRes` (`4` khối)** |
| **Stage 5 (`t=6, n=3, s=1`)** | **`14 x 14 x 64`** | `InvRes` -> `96` | `InvRes + CBAM` (`3` khối) | **`CA_MS_InvRes` (`3` khối)** |
| **Stage 6 (`t=6, n=3, s=2`)** | **`14 x 14 x 96`** | `InvRes` -> `160` | `InvRes + CBAM` (`3` khối) | **`CA_MS_InvRes` (`3` khối)** |
| Stage 7 (`t=6, n=1, s=1`) | `7 x 7 x 160` | `InvRes` -> `320` | `InvRes + CBAM` (`1` khối) | Giữ nguyên |
| Classifier Head | `7 x 7 x 320` | `Conv 1x1 (1280) -> GAP -> Dropout(0.2) -> Linear(6)` | Giữ nguyên | Giữ nguyên |
| **Thực đo `thop` & `.pth`** | **`(1, 3, 224, 224)`** | **`2.232M` / `0.326G` / `8.74 MB`** | **`2.261M` / `0.327G` / `8.87 MB`** | **`2.612M` / `0.338G` / `10.25 MB`** |

---

## CHƯƠNG 4. THỰC NGHIỆM & PHÂN TÍCH KẾT QUẢ

### 4.1. Môi trường Thực nghiệm và Giao thức Đánh giá Công bằng

Toàn bộ `16` checkpoint (gồm `3` cấu hình bổ sung Bảng 1, `9` lần chạy chính thức `3 models x 3 seeds` cho Bảng 2 & Bảng 4, và `4` biến thể kiến trúc Bảng 3) được huấn luyện và đánh giá thống nhất trên cùng hệ thống phần cứng:
- **GPU:** `NVIDIA GeForce RTX 3050 Laptop GPU` (CUDA 12.4, PyTorch `2.6.0+cu124`)
- **CPU:** `Intel64 Family 6 Model 154 Stepping 3` (Windows 10/11, Python `3.11.9`)
- **Độ phức tạp & Độ trễ:** Đo số tham số (`Params`, triệu) và số phép tính (`MACs/FLOPs`, tỷ) bằng thư viện `thop` trên đầu vào `(1, 3, 224, 224)`. Độ trễ `batch=1` đo sau `100` vòng làm nóng (`300` vòng tính giờ) trên GPU có đồng bộ `torch.cuda.synchronize()`, và `10` vòng làm nóng (`50` vòng tính giờ) trên CPU.
- **Đảm bảo công bằng tiền xử lý (`Fair Evaluation`):** Script `scripts/generate_all_results.py` đọc trực tiếp `input_mode` (`gray_3ch` cho Config A, B, C của Bảng 1; `fusion_3ch` cho Config D và toàn bộ Bảng 2, 3, 4) cùng `norm_mean`/`norm_std` lưu bên trong từng file `.pth` để đánh giá ở độ chính xác `FP32` thống nhất trên cả `7` tập (`val`, `test_neu_clean`, `test_enriched`, `test_blur_7px`, `test_blur_11px`, `test_blur`, `test_glare`).

### 4.2. Phân tích Đóng góp Dữ liệu & Biểu diễn 3 Kênh (Bảng 1)

**Bảng 1: Đánh giá đóng góp làm giàu dữ liệu đa nguồn và hợp nhất 3 kênh đặc trưng (`MobileNetV2`, `Seed 42`, đánh giá `FP32` theo đúng `input_mode` của từng checkpoint).**

| Cấu hình thử nghiệm | Input Mode | Số mẫu Train | Val F1 (%) | NEU_Clean Acc (%) | NEU_Clean F1 (%) | Enriched Acc (%) | Enriched F1 (%) | Blur F1 (%) | Glare F1 (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Config A:** NEU Raw | `gray_3ch` | `1,224` | `78.39` | `96.39` | `96.39` | `40.48` | `35.11` | `52.92` | `95.31` |
| **Config B:** NEU + Reflect-101 Aug | `gray_3ch` | `4,500` | `73.55` | `99.17` | `99.17` | `30.48` | `26.64` | `60.10` | `98.61` |
| **Config C:** NEU + Severstal + X-SDD + Aug | `gray_3ch` | `6,600` | `96.49` | `100.00` | `100.00` | `87.14` | `87.06` | `48.61` | `98.88` |
| **Config D:** Config C + 3-Ch Fusion | `fusion_3ch` | `6,600` | **`96.80`** | `99.17` | `99.17` | `84.29` | `84.18` | `50.23` | `97.20` |

Từ số liệu thực nghiệm trung thực ở **Bảng 1**, ba nhận định quan trọng được rút ra:
1. **Chứng minh giá trị của làm giàu dữ liệu đa nguồn (`Config B -> Config C`):** Khi chỉ dùng dữ liệu `NEU-DET` gốc (`Config A`) hoặc thậm chí tăng cường xoay/lật lên `4,500` ảnh (`Config B`), mô hình chỉ học tốt trên phân bố sạch `NEU_Clean` (`96.39% -> 99.17%`) nhưng **sụp đổ hoàn toàn trên tập đa miền `Test_Enriched` (`210` mẫu `Severstal + X-SDD`)**, với `Enriched F1` giảm từ `35.11%` xuống còn `26.64%` do quá khớp vào kết cấu nền riêng của `NEU`. Chỉ khi ghép đúng chuẩn luyện kim `Severstal + X-SDD` ở `Config C`, `Enriched F1` nhảy vọt từ **`26.64%` lên `87.06%`** (`+60.42 pp`), đồng thời `Val F1` tăng từ `73.55%` lên `96.49%` (vì tập `Val` gồm cả `NEU`, `Severstal` và `X-SDD`).
2. **Đóng góp của `3-Channel Feature Fusion` (`Config C -> Config D`):** Khi bổ sung `CLAHE` (C1) và `Bilateral+Sobel` (C2), **`Val Macro-F1` đạt mức cao nhất `96.80%`** (và hội tụ nhanh hơn ở epoch `26` thay vì epoch `39` của `Config C`), đồng thời `Blur F1` trên baseline cải thiện từ `48.61%` lên `50.23%` (`Blur 7px F1` tăng từ `54.94%` lên `59.26%`) nhờ kênh biên `Sobel` giữ lại cấu trúc cạnh lỗi tốt hơn ảnh xám thuần khi bị rung nhẹ.
3. **Đánh đổi trung thực trên `Enriched` và `Glare` ở riêng Baseline:** Trên `MobileNetV2` (không có Attention điều tiết kênh), kênh C1 (`CLAHE`) và C2 (`Sobel`) làm `Enriched F1` giảm nhẹ từ `87.06%` xuống `84.18%` và `Glare F1` từ `98.88%` xuống `97.20%` vì mô hình cơ sở chưa có cơ chế chọn lọc kênh không gian theo ngữ cảnh khi độ sáng thay đổi giữa các nhà máy. Đây chính là cơ sở động lực dẫn sang Mô hình 2 và Mô hình 3 sử dụng `Attention`.

*(Ghi chú kỹ thuật: Giá trị `Val F1` lưu trong file checkpoint của Config D khi huấn luyện với AMP fp16 là `97.09%`, còn `96.80%` trong Bảng 1 là giá trị đánh giá chính thức thống nhất ở độ chính xác `FP32`).*

### 4.3. Đối chiếu Chính thức Chuỗi 3 Mô hình qua 3 Seeds (Bảng 2, Hình 4 & Hình 5)

**Bảng 2: So sánh chính thức 3 kiến trúc qua 3 hạt giống ngẫu nhiên (`Mean +/- Std`, `Seeds = 42, 123, 2026`, `fusion_3ch`).**

| Mô hình | Params (M) | MACs (G) | .pth (MB) | GPU (ms) | CPU (ms) | NEU_Clean Acc (%) | NEU_Clean F1 (%) | Enriched Acc (%) | Enriched F1 (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `MobileNetV2` (Baseline) | `2.232` | `0.326` | `8.74` | `8.27` | `30.23` | `99.17 +/- 0.28` | `99.16 +/- 0.28` | `86.51 +/- 2.40` | `86.33 +/- 2.42` |
| `CBAM-MobileNetV2` (Tham chiếu) | `2.261` | `0.327` | `8.87` | `17.99` | `40.13` | `98.70 +/- 1.31` | `98.71 +/- 1.31` | `83.65 +/- 4.05` | `83.45 +/- 4.14` |
| **`CA-MS-MobileNetV2` (Đề xuất)** | **`2.612`** | **`0.338`** | **`10.25`** | **`18.19`** | **`46.31`** | **`98.98 +/- 0.58`** | **`98.98 +/- 0.58`** | **`83.33 +/- 1.65`** | **`83.00 +/- 1.75`** |

**Bảng 2b: Chi tiết Macro-F1 từng lớp (`% Mean +/- Std`) trên `Test_NEU_Clean` và `Test_Enriched`.**

| Mô hình | Tập Test | Crazing | Inclusion | Patches | Pitted Surface | Rolled-in Scale | Scratches |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `MobileNetV2` | `NEU_Clean` | `100.00 +/- 0.00` | `97.77 +/- 1.00` | `100.00 +/- 0.00` | `99.44 +/- 0.48` | `99.18 +/- 0.82` | `98.60 +/- 0.49` |
| `CBAM-MobileNetV2` | `NEU_Clean` | `99.44 +/- 0.49` | `98.31 +/- 1.48` | `98.63 +/- 1.71` | `98.08 +/- 2.63` | `99.72 +/- 0.48` | `98.04 +/- 1.30` |
| `CA-MS-MobileNetV2` | `NEU_Clean` | `100.00 +/- 0.00` | `97.76 +/- 0.50` | `100.00 +/- 0.00` | `98.03 +/- 1.76` | `99.45 +/- 0.95` | `98.63 +/- 1.25` |
| `MobileNetV2` | `Enriched` | `89.89 +/- 1.83` | `94.03 +/- 3.25` | `85.84 +/- 1.27` | `75.01 +/- 5.52` | `97.17 +/- 1.41` | `76.02 +/- 7.37` |
| `CBAM-MobileNetV2` | `Enriched` | `90.33 +/- 6.07` | `96.65 +/- 0.86` | `76.54 +/- 4.02` | `74.60 +/- 6.56` | `96.31 +/- 2.10` | `66.25 +/- 6.91` |
| `CA-MS-MobileNetV2` | `Enriched` | `89.35 +/- 5.87` | `92.79 +/- 3.92` | `80.53 +/- 2.58` | `71.48 +/- 3.73` | `93.93 +/- 1.71` | `69.90 +/- 1.44` |

**Phân tích trung thực các phát hiện từ Bảng 2 và Bảng 2b:**
1. **Hiện tượng bão hòa sạch trên `NEU_Clean`:** Khi quy mô tập huấn luyện đạt `6,600` ảnh (gấp `5.4` lần tập `NEU` thô), ngay cả kiến trúc khởi tạo từ đầu (`Train from Scratch`) của cả 3 mô hình đều đạt hiệu năng rất cao (`98.71% - 99.16%`) trên `NEU_Clean`. Tuy nhiên, **`CA-MS-MobileNetV2` đạt độ ổn định phương sai tốt hơn rõ rệt so với `CBAM-MobileNetV2`**: trên `NEU_Clean`, độ lệch chuẩn của `CA-MS` chỉ là `+/- 0.58%` (thấp hơn một nửa so với `+/- 1.31%` của `CBAM`, vốn bị tụt xuống `97.23%` ở seed 123), còn trên tập `Val` (`342` mẫu đa nguồn) `CA-MS` đạt `96.59 +/- 0.16%` — độ lệch chuẩn nhỏ nhất trong cả 3 mô hình (so với `+/- 0.61%` của Baseline và `+/- 0.77%` của CBAM).
2. **Phân tích trung thực phương sai miền chéo trên `Test_Enriched` (`210` mẫu):** Trên tập ngoài miền `Severstal + X-SDD`, `MobileNetV2` đạt trung bình `86.33 +/- 2.42%`, cao hơn `CBAM` (`83.45 +/- 4.14%`) và `CA-MS` (`83.00 +/- 1.75%`), trong đó điểm mạnh của `CA-MS` là **độ lệch chuẩn thấp nhất (`+/- 1.75%`)** so với độ dao động lớn của `CBAM` (`+/- 4.14%`, dao động từ `79.21%` đến `87.48%`). Nguyên nhân kỹ thuật khiến cả 2 mô hình có Attention đạt điểm trung bình thấp hơn Baseline trên `test_enriched` nằm ở sự chênh lệch nguồn dữ liệu huấn luyện (`4,168` ảnh `NEU` so với `1,622` ảnh `Severstal` và `810` ảnh `X-SDD`) và khác biệt khẩu độ cắt ROI từ ảnh `256 x 1600` của `Severstal`: đặc biệt hai lớp `scratches` (`69.90%` vs `76.02%`) và `pitted_surface` (`71.48%` vs `75.01%`) trên `Severstal` có tỷ lệ nền thép tối khác hẳn `NEU`, nên các khối Attention có xu hướng chuyên biệt hóa mạnh hơn cho đặc trưng miền chủ đạo. Kết quả này cũng khẳng định nhận định cốt lõi trong Thiết kế Kỹ thuật: trên ảnh tĩnh sạch, các kiến trúc nhẹ gần như bão hòa hoặc chỉ khác biệt nhẹ ở thiên kiến quy nạp (`inductive bias`), và **giá trị thực sự của cơ chế chú ý tọa độ đa tỷ lệ chỉ bộc lộ rõ nét nhất khi hệ thống đối mặt với nhiễu công nghiệp trên băng chuyền (Bảng 4)**.
3. **Ngân sách tài nguyên thực đo:** `CA-MS-MobileNetV2` tiêu thụ `2.612M` tham số (`+17.0%` so với Baseline), chỉ `0.338G` MACs (`+3.4%`), kích thước checkpoint `.pth` là `10.25 MB` (`< 12 MB`), đạt tốc độ thực tế `18.19 ms/ảnh` (`55.0 FPS`) trên GPU RTX 3050 và `46.31 ms/ảnh` (`21.6 FPS`) trên CPU — tương đương hoàn toàn về GPU latency với `CBAM-MobileNetV2` (`17.99 ms`, `55.7 FPS`) nhưng nhẹ gánh biến động hơn nhiều.

![Hình 4: Đường cong hội tụ huấn luyện Loss và Validation Macro-F1 trung bình qua 3 hạt giống (Mean +/- Std).](figures/fig4_learning_curves.png)

Quan sát **Hình 4**, ở 15 epoch đầu tiên, `CBAM-MobileNetV2` có `Train/Val Loss` khởi điểm cao hơn (~`1.5 - 1.6`) và độ rộng dải phương sai `+/- Std` của `Val Macro-F1` lớn nhất (`35% -> 88%` với biên dao động rộng), phản ánh quá trình tối ưu hóa khó khăn khi kết hợp tuần tự `Channel + Spatial 7 x 7` từ đầu. Ngược lại, `CA-MS-MobileNetV2` hội tụ rất mượt ngay từ epoch đầu, bắt kịp đường cong của Baseline ngay tại epoch `7` (`> 92%` Val F1), đạt best checkpoint sớm và ổn định (các epoch `22, 43, 17` qua 3 seeds) với dải sai số hẹp nhất.

![Hình 5: Ma trận nhầm lẫn chuẩn hóa tổng hợp trên 4 tập kiểm thử (Clean, Enriched, Blur, Glare; 3-seed pooled, N = 4,950).](figures/fig5_confusion_matrices.png)

Trên **Hình 5** (tổng hợp toàn bộ `N = 4,950` lượt dự đoán trên 4 tập kiểm thử `test_neu_clean`, `test_enriched`, `test_blur`, `test_glare` qua cả 3 seeds), sự cải thiện về phân tách hình thái của `CA-MS-MobileNetV2` thể hiện rõ:
- Tỷ lệ nhận diện đúng (`Recall`) của lớp **`Patches`** nhảy vọt từ **`0.65`** (ở Baseline, vốn nhầm tới `0.17` sang `Inclusion` và `0.13` sang `Pitted Surface`) lên **`0.86`** (`+21 điểm %`).
- **`Inclusion`** nâng Recall từ **`0.96`** lên **`0.98`**, giảm nhầm sang `Rolled In Scale` (`0.03 -> 0.01`); **`Crazing`** tăng nhẹ từ `0.54` lên `0.57` và giảm nhầm sang `Pitted Surface` (`0.17 -> 0.05`).
- Nhìn nhận trung thực điểm nghẽn chung dưới điều kiện nhòe ngang nặng: cả hai mô hình vẫn còn tỷ lệ nhầm lớn từ `Crazing` sang `Rolled In Scale` (`0.28` ở Baseline và `0.37` ở `CA-MS`) khi gặp nhòe chuyển động mạnh, nguyên nhân được phân tích chi tiết ở Mục 4.5.

### 4.4. Nghiên cứu Cắt bỏ Thành phần và Vị trí Đặt Lớp (Bảng 3)

Để chứng minh khoa học đóng góp của từng mô-đun (`+MS-DW`, `+CA`) và tính tối ưu của vị trí đặt lớp (`Stage 4-6` so với `Stage 7` và `Stage 2-7`), nhóm thực nghiệm đầy đủ `6` biến thể trên cùng `Seed 42` và `fusion_3ch`:

**Bảng 3: Nghiên cứu cắt bỏ thành phần và vị trí đặt lớp (`Ablation Study`, `Seed 42`, `fusion_3ch`).**

| Biến thể kiến trúc | Stages nâng cấp | MS-DW | CA | Params (M) | MACs (G) | GPU (ms) | CPU (ms) | NEU_Clean F1 (%) | Enriched F1 (%) | Blur 7px F1 (%) | Blur 11px F1 (%) | Blur Combined F1 (%) | Glare F1 (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `MobileNetV2` (Baseline) | `-` | `False` | `False` | `2.232` | `0.326` | `8.12` | `30.00` | `99.17` | `84.18` | `59.26` | `40.16` | `50.23` | `97.20` |
| `+ MS-DW Only` | `[4, 5, 6]` | `True` | `False` | `2.275` | `0.332` | `10.55` | `36.37` | `98.89` | `86.37` | `70.15` | `53.11` | `62.07` | `98.05` |
| `+ Coordinate Attention Only` | `[4, 5, 6]` | `False` | `True` | `2.569` | `0.332` | `16.09` | `40.26` | `99.44` | `85.47` | `66.38` | `48.82` | `58.07` | `98.33` |
| `CA-MS-MobileNetV2 (Stage 7)` | `[7]` | `True` | `True` | `2.328` | `0.328` | `8.84` | `40.81` | `97.78` | `84.97` | `70.47` | `55.60` | `63.16` | `97.23` |
| `CA-MS-MobileNetV2 (Stage 2-7)` | `[2..7]` | `True` | `True` | `2.734` | `0.351` | `25.36` | `73.13` | `99.72` | `88.47` | `62.15` | `45.64` | `54.20` | `98.60` |
| **`CA-MS-MobileNetV2 (Stage 4-6)`** | **`[4, 5, 6]`** | **`True`** | **`True`** | **`2.612`** | **`0.338`** | **`17.50`** | **`45.44`** | **`98.33`** | **`80.98`** | **`74.47`** | **`63.18`** | **`68.83`** | **`97.78`** |

**Phân tích thực nghiệm Bảng 3 chứng minh trọn vẹn hai luận điểm cốt lõi:**
1. **Đóng góp riêng rẽ và cộng hưởng của `MS-DW` và `CA`:** Trên phép đo độ bền băng chuyền `Blur Combined F1` (nơi ảnh sạch đã bão hòa `97.8% - 99.7%`):
   - Thêm riêng **`+CA Only`** tại Stage 4-6 nâng `Blur F1` từ `50.23%` lên `58.07%` (`+7.84 pp`), đồng thời đạt `99.44%` trên `NEU_Clean` và `98.33%` trên `Glare`.
   - Thêm riêng **`+MS-DW Only`** tại Stage 4-6 nâng `Blur F1` từ `50.23%` lên `62.07%` (`+11.84 pp`), chỉ tăng `+0.043M` Params (`2.275M`) và `+0.006G` MACs (`0.332G`), chứng minh trường nhìn đa tỷ lệ `3 x 3 + 5 x 5` cực kỳ hữu hiệu khi vết lỗi bị nhòe rộng do chuyển động.
   - Khi **kết hợp đồng thời `CA + MS-DW` tại Stage 4-6**, hiệu năng cộng hưởng đẩy `Blur Combined F1` lên đỉnh **`68.83%`** (`+18.60 pp` so với Baseline, vượt `+6.76 pp` so với `+MS-DW Only` và `+10.76 pp` so với `+CA Only`), đặc biệt ở mức nhòe nặng `Blur 11px F1` đạt **`63.18%`** (so với chỉ `40.16%` của Baseline).
2. **Chứng minh tính tối ưu của vị trí đặt lớp `Stage 4-6`:**
   - **So với `Stage 7` (`7 x 7`):** Chỉ đặt ở khối cuối cùng giúp nhẹ hơn (`2.328M`, `8.84 ms` GPU) nhưng lưới `7 x 7` quá thô nên `Blur Combined F1` chỉ đạt `63.16%` (thấp hơn `-5.67 pp` so với `Stage 4-6`), và `NEU_Clean F1` tụt xuống thấp nhất (`97.78%`).
   - **So với `Stage 2-7` (toàn mạng):** Dù đặt tràn lan ở cả tầng nông giúp đạt điểm cao trên ảnh sạch/enriched (`99.72%` / `88.47%`), nhưng khi gặp nhòe chuyển động thực tế trên băng chuyền, các lớp `CA` tại lưới lớn `56 x 56` (Stage 2-3) bị nhiễu hạt nền đánh lừa, kéo **`Blur Combined F1` tụt mạnh xuống còn `54.20%`** (thua `-14.63 pp` so với `Stage 4-6`), đồng thời **đội độ trễ lên `25.36 ms` GPU và `73.13 ms` CPU** (chậm hơn `1.45x` trên GPU và `1.61x` trên CPU so với `17.50 ms` / `45.44 ms` của `Stage 4-6`). Do đó, **`Stage 4-6` (`28 x 28` và `14 x 14`)** là điểm cân bằng tối ưu cho độ bền công nghiệp.

### 4.5. Kiểm thử Độ bền Băng chuyền (`Conveyor Stress Test` — Bảng 4 & Hình 8)

**Bảng 4: Kiểm thử độ bền băng chuyền qua 3 hạt giống ngẫu nhiên (`Macro-F1 % Mean +/- Std`, `Seeds = 42, 123, 2026`).**

| Mô hình | NEU_Clean F1 (%) | Blur 7px F1 (%) | Blur 11px F1 (%) | Blur Combined F1 (%) | Glare F1 (%) | Delta_Blur (pp / rel%) | Delta_Glare (pp / rel%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `MobileNetV2` (Baseline) | `99.16 +/- 0.28` | `61.78 +/- 2.76` | `45.89 +/- 5.14` | `54.22 +/- 3.47` | `96.30 +/- 2.87` | `-44.95 pp (-45.33%)` | `-2.87 pp (-2.90%)` |
| `CBAM-MobileNetV2` (Tham chiếu) | `98.71 +/- 1.31` | `68.17 +/- 3.92` | `51.72 +/- 6.57` | `60.26 +/- 5.01` | `96.20 +/- 1.68` | `-38.45 pp (-38.91%)` | `-2.51 pp (-2.54%)` |
| **`CA-MS-MobileNetV2` (Đề xuất)** | **`98.98 +/- 0.58`** | **`71.45 +/- 4.69`** | **`55.16 +/- 9.61`** | **`63.72 +/- 4.48`** | **`98.06 +/- 0.48`** | **`-35.26 pp (-35.61%)`** | **`-0.92 pp (-0.93%)`** |

*(Ghi chú: Giá trị `Delta_Blur` và `Delta_Glare` trong Bảng 4 là trung bình của hiệu số/tỷ lệ suy giảm tính trên từng seed so với `NEU_Clean F1` của chính seed đó.)*

**Bảng 4b: Chi tiết Macro-F1 từng lớp (`% Mean +/- Std`) trên `Test_Blur` (`720` ảnh) và `Test_Glare` (`360` ảnh).**

| Mô hình | Tập Stress | Crazing | Inclusion | Patches | Pitted Surface | Rolled-in Scale | Scratches |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `MobileNetV2` | `Test_Blur` | `0.00 +/- 0.00` | `66.62 +/- 8.74` | `43.56 +/- 18.73` | `53.11 +/- 6.96` | `66.97 +/- 13.53` | `95.03 +/- 2.27` |
| `CBAM-MobileNetV2` | `Test_Blur` | `4.30 +/- 3.72` | `67.30 +/- 5.49` | `69.82 +/- 14.45` | `62.90 +/- 5.55` | `67.73 +/- 3.15` | `89.50 +/- 2.27` |
| `CA-MS-MobileNetV2` | `Test_Blur` | `3.67 +/- 6.36` | `70.57 +/- 9.49` | **`85.78 +/- 11.08`** | **`66.15 +/- 12.60`** | `62.55 +/- 2.57` | `93.58 +/- 3.97` |
| `MobileNetV2` | `Test_Glare` | `93.84 +/- 5.70` | `97.80 +/- 1.26` | `94.59 +/- 2.09` | `94.10 +/- 6.02` | `98.58 +/- 2.47` | `98.88 +/- 1.29` |
| `CBAM-MobileNetV2` | `Test_Glare` | `97.16 +/- 2.19` | `95.60 +/- 3.64` | `94.87 +/- 1.61` | `94.39 +/- 1.28` | `99.15 +/- 0.85` | `96.02 +/- 1.54` |
| `CA-MS-MobileNetV2` | `Test_Glare` | **`98.62 +/- 0.95`** | `97.50 +/- 0.86` | **`98.02 +/- 0.50`** | **`96.70 +/- 2.47`** | `98.32 +/- 0.03` | **`99.19 +/- 1.41`** |

![Hình 8: Đường biên Pareto giữa độ bền nhòe chuyển động và MACs (trái) cùng mức suy giảm hiệu năng trên Conveyor Stress Test (phải).](figures/fig8_efficiency_and_stress.png)

**Kết luận định lượng từ Bảng 4, Bảng 4b và Hình 8:**
1. **Áp đảo trên cả 2 mức độ nhòe chuyển động:** `CA-MS-MobileNetV2` đạt `71.45 +/- 4.69%` ở `Blur 7px` (`+9.67 pp` so với Baseline, `+3.28 pp` so với CBAM), `55.16 +/- 9.61%` ở `Blur 11px` (`+9.27 pp` so với Baseline, `+3.44 pp` so với CBAM), và `63.72 +/- 4.48%` trên `Blur Combined` (`+9.50 pp` so với Baseline, `+3.46 pp` so với CBAM). Đặc biệt, theo Bảng 4b, lớp **`Patches` dưới tác động rung nhòe tăng gần gấp đôi từ `43.56%` (Baseline) lên `85.78%` (`CA-MS`)**, và `Pitted Surface` tăng từ `53.11%` lên `66.15%` nhờ trường nhìn rộng `5 x 5` không bị đứt gãy biên khi ảnh mờ ngang.
2. **Kháng lóa sáng phản quang vượt trội (`Specular Glare`):** Trong khi `MobileNetV2` và `CBAM-MobileNetV2` mất `-2.90%` và `-2.54%` tương đối, **`CA-MS-MobileNetV2` duy trì `98.06 +/- 0.48%` (chỉ sụt `-0.93%` / `-0.92 pp`, độ lệch chuẩn cực nhỏ `+/- 0.48%`)**, xuất sắc trên các lớp nhạy sáng như `crazing` (`98.62%`), `patches` (`98.02%`) và `scratches` (`99.19%`). Nhờ hai vector trọng số trực giao `a_h` và `a_w`, một điểm sáng Gaussian cục bộ không thể chiếm quyền toàn bộ bản đồ không gian như cơ chế Max/Avg `7 x 7` của `CBAM`.
3. **Điểm nghẽn trung thực của `Crazing` dưới `Blur 11px`:** Khi băng chuyền rung lắc ngang quá lớn (`11 px`), các đường nứt mạng nhện mảnh `crazing` bị bôi ngang thành các dải sọc mờ giống `rolled-in_scale`, khiến `crazing` F1 trên `test_blur` tụt về `0.00%` (M1), `4.30%` (M2) và `3.67%` (M3). Điều này lý giải độ lệch chuẩn lớn (`+/- 9.61%`) của `Blur 11px` và mở ra hướng bổ sung dữ liệu huấn luyện có khử nhòe nhẹ ở Chương 6.

### 4.6. Giải thích Trực quan XAI: `Grad-CAM` (Hình 6) và `t-SNE` (Hình 7)

![Hình 6: Bản đồ nhiệt Grad-CAM đối chiếu 3 mô hình trên 4 lớp tiêu biểu (gồm mẫu Scratches và Patches chịu Motion Blur 7px).](figures/fig6_gradcam_comparison.png)

Phân tích **Hình 6** (trích xuất từ tầng `conv_head` trên các checkpoint `Seed 42` qua `src/evaluation/gradcam.py`) làm sáng tỏ cơ chế bên trong giải thích trực tiếp cho kết quả Bảng 4:
- **Hàng 1 (`Scratches` — mẫu `Blur 7px`):** `MobileNetV2` chỉ tập trung ở phần đầu phía trên của vết xước (`Conf: 94.1%`). Đáng chú ý, `CBAM-MobileNetV2` tuy báo độ tin cậy `95.0%` nhưng bản đồ nhiệt lại **trượt hoàn toàn xuống 3 điểm giả ở mép dưới ảnh** (hiện tượng *attention edge-drift* do bước nén `Spatial 7 x 7` bị nhiễu biên). Trái lại, **`CA-MS-MobileNetV2` khóa bám dọc theo toàn bộ thân vết xước thẳng đứng (`Conf: 96.3%`)**.
- **Hàng 2 (`Crazing` — mẫu sạch):** `CA-MS-MobileNetV2` (`Conf: 96.6%`) kích hoạt đều trên đường nứt chính và nhánh ngang, trong khi `CBAM` (`Conf: 95.9%`) dồn cục bộ xuống vùng rìa dưới.
- **Hàng 3 (`Pitted Surface` — mẫu sạch):** `MobileNetV2` chỉ đặt vùng chú ý hẹp lệch trái trên với độ tự tin khiêm tốn (`Conf: 63.3%`), `CBAM` tiếp tục bám vào dải viền đáy (`Conf: 95.3%`), còn **`CA-MS-MobileNetV2` khoanh trọn cụm lỗ rỗ trung tâm (`Conf: 95.9%`)**.
- **Hàng 4 (`Patches` — mẫu `Blur 7px`):** Đây là minh chứng thuyết phục nhất cho sự cộng hưởng `MS-DW + CA`: dưới tác động nhòe ngang `7 px`, `MobileNetV2` chỉ đạt `Conf: 35.1%` và nhìn nhầm lên góc trên, `CBAM` đạt `Conf: 45.3%` nhìn nhầm xuống hai góc đáy, còn **`CA-MS-MobileNetV2` định vị chính xác ranh giới mảng bám tối trung tâm với độ tự tin `Conf: 96.1%`**, lý giải trực tiếp vì sao F1 của lớp `Patches` trên `Test_Blur` tăng từ `43.56%` lên `85.78%`.

![Hình 7: Biểu đồ t-SNE không gian đặc trưng 1280-D trên tập kiểm thử kết hợp Clean và Stress (N = 1,650, Seed 42).](figures/fig7_tsne_embeddings.png)

**Hình 7** chiếu các vector đặc trưng `1280-D` trước lớp `Linear` trên `1,650` ảnh kiểm thử kết hợp (`test_neu_clean` 360 + `test_enriched` 210 + `test_blur` 720 + `test_glare` 360):
- Với `MobileNetV2` (trái), cụm `Patches` (xanh lá) bị tách thành hai mảnh rời rạc (gồm một cụm ảnh mờ bị đẩy sát về `Crazing` và `Pitted Surface`), trong khi cụm `Inclusion` (cam) và `Pitted Surface` (tím) có vùng giao thoa dày.
- Với `CA-MS-MobileNetV2` (phải), cụm `Patches` (xanh lá) và `Scratches` (đỏ) gom thành hai khối đơn nhất, tách biệt rõ ràng với khoảng cách liên cụm rộng; `Inclusion` (cam) và `Pitted Surface` (tím) tách ranh giới sắc nét hơn hẳn. Phần chồng lấn còn lại giữa `Crazing` (xanh dương) và `Rolled In Scale` (hồng) ở góc dưới bên phải phản ánh trung thực các mẫu bị nhòe ngang nặng `11 px`.

### 4.7. Tổng hợp Luận điểm Trả lời Phản biện Khoa học

Năm luận điểm phòng thủ kỹ thuật cốt lõi được kiểm chứng trực tiếp bằng số liệu của đồ án:
1. **Tại sao huấn luyện từ đầu (`Train from Scratch`) thay vì dùng `Pretrained ImageNet`?** Dữ liệu đầu vào là biểu diễn 3 kênh đặc trưng luyện kim `[Gray, CLAHE, Sobel]` có phân bố thống kê (`mean = [0.467, 0.491, 0.093]`) khác biệt hoàn toàn với ảnh RGB tự nhiên ImageNet. Hơn nữa, khởi tạo `Kaiming He` đồng nhất loại bỏ thiên vị trọng số có sẵn, kết hợp `Test_Conveyor_Stress` giúp bóc tách chính xác năng lực của từng cải tiến kiến trúc (`54.22% -> 60.26% -> 63.72%` trên `Test_Blur`) thay vì bị bão hòa ở `99%`.
2. **Nhánh `5 x 5` có phá vỡ tính siêu nhẹ của `MobileNetV2` không?** Không. Nhờ chia đôi kênh `C_exp / 2` cho `DWConv 3 x 3` và `C_exp / 2` cho `DWConv 5 x 5`, tổng MACs thực đo bằng `thop` chỉ tăng **`+3.4%`** (`0.3263G -> 0.3375G`), giữ vững ngưỡng `55.0 FPS` trên GPU RTX 3050 và `21.6 FPS` trên CPU.
3. **Tại sao chọn `Stage 4-6` mà không đặt ở `Stage 7` hoặc `Stage 2-7`?** Số liệu Bảng 3 chứng minh `Stage 7` (`7 x 7`) mất phân giải không gian (`Blur F1 = 63.16%`), còn `Stage 2-7` (`56 x 56`) vừa bị nhiễu hạt ở tầng nông khi rung mờ (`Blur F1` tụt còn `54.20%`) vừa đội độ trễ lên `25.36 ms` GPU / `73.13 ms` CPU; `Stage 4-6` (`28 x 28` và `14 x 14`) đạt `68.83%` cao nhất.
4. **Làm sao đảm bảo `0%` rò rỉ dữ liệu khi ghép đa nguồn và xoay ảnh?** Tập `Test_NEU_Clean`, `Test_Enriched` và `Val` được tách phân tầng và khóa SHA256 trong `MANIFEST_LOCK.json` trước khi chạy bất kỳ phép xoay/lật nào; kiểm thử tự động xác nhận `0` trùng `origin_id` giữa `Train` và `Val/Test`.
5. **Làm sao ngăn `CLAHE` khuếch đại nhiễu hạt nền trên lớp rỗ `pitted_surface`?** Giữ nguyên `Grayscale` ở kênh 0, đặt `CLAHE` ở kênh 1 và lọc nhiễu bằng `Bilateral Filter` trước khi trích cạnh `Sobel` ở kênh 2, giúp `Val Macro-F1` tăng từ `96.49%` lên `96.80%` và hỗ trợ `CA-MS` đạt `98.98%` trên `NEU_Clean` cùng `96.70%` cho `pitted_surface` khi lóa sáng.

---

## CHƯƠNG 5. HỆ THỐNG DEMO ĐỘC LẬP & KIỂM THỬ TÁI LẬP

### 5.1. Kiến trúc Đóng gói Hai Notebook Tự chứa 100%

Để đáp ứng yêu cầu kiểm thử chéo (tải về máy và tải lại lên phiên Google Colab/Kaggle trắng hoàn toàn mà vẫn chạy thông suốt bằng `Run All`), toàn bộ luồng huấn luyện và suy luận được đóng gói độc lập trong `notebooks/`, **loại bỏ 100% mọi lệnh `import src` hoặc phụ thuộc mã nguồn bên ngoài**:

1. **`notebooks/01_Train_Pipeline.ipynb` (5 cells, `64,184 B`):**
   - Nhúng đầy đủ định nghĩa chuẩn `CLASS_NAMES`, hàm tiền xử lý `fusion_3ch` / `apply_input_mode`, hàm tăng cường `rotate_and_flip_reflect` (`BORDER_REFLECT_101`), cả 3 kiến trúc `MobileNetV2Base`, `CBAMMobileNetV2`, `CAMSMobileNetV2` (`CoordinateAttention` + `CA_MS_InvertedResidual`), và bộ huấn luyện `AdamW + 5-epoch Warmup Cosine LR + Label Smoothing 0.05`.
   - Tự động phát hiện thư mục `data/processed/manifests` khi chạy trong dự án (mặc định `80` epochs), hoặc tự động kích hoạt bộ dữ liệu mẫu an toàn (`24` ảnh train / `12` ảnh val, mặc định `NB_EPOCHS = 2`) khi chạy độc lập ở chế độ smoke test, xuất ra file `.pth` đúng chuẩn Contract 4.3 và vẽ biểu đồ hội tụ.
2. **`notebooks/02_Demo_Upload_Inspect.ipynb` (8 cells, `66,718 B`):**
   - Nhúng đầy đủ định nghĩa 3 kiến trúc theo Contract 4.3, bộ `GradCAM` hook trên `conv_head` và hàm đo độ trễ phần cứng chuẩn có làm nóng (`warmup`).
   - **Bước 1–2 (Khám phá / Upload tự động):** Tự quét file `.pth` và ảnh mẫu tại `./`, `./checkpoints/`, `./sample_images/`, `./test_batch/`, đồng thời hỗ trợ hộp chọn file tương tác (`ipywidgets` không chặn luồng nếu có sẵn) hoặc hộp tải file trực tiếp của Google Colab (`google.colab.files.upload`), giải nén `.zip` tự động nếu có.
   - **Bước 3 (Kiểm tra đơn ảnh đa mô hình):** Xuất đồng thời bảng xác suất **Top-3 lớp**, nhãn dự đoán, ảnh lưới **`Grad-CAM` đặt cạnh nhau** của các mô hình nạp được và **độ trễ thực tế (`ms/ảnh`, `FPS`)**.
   - **Bước 4 (Đánh giá hàng loạt tự động):** Khi phát hiện thư mục cấu trúc `<class_name>/*.png` hoặc manifest CSV, tự động tính `Accuracy`, `Macro-F1`, F1 từng lớp và vẽ `Confusion Matrix` đối chiếu trực tiếp.

### 5.2. Hợp đồng Checkpoint Tự mô tả (Contract 4.3) và Tương đương Trọng số

Mỗi file `.pth` đóng vai trò một gói suy luận tự mô tả hoàn chỉnh:

```text
checkpoint = {
    "model_name": "ca_ms_mobilenetv2",
    "model_kwargs": {
        "num_classes": 6, "width_mult": 1.0, "dropout": 0.2,
        "ca_stages": [4, 5, 6], "use_multiscale": True, "use_ca": True
    },
    "input_mode": "fusion_3ch",
    "norm_mean": [0.4670, 0.4912, 0.0927],
    "norm_std":  [0.2002, 0.1891, 0.1134],
    "class_names": ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"],
    "seed": 42, "best_epoch": 22, "val_macro_f1": 0.9650,
    "model_state_dict": ...
}
```

Kiểm thử chéo trên cả 3 file trọng số Seed 42 (`mobilenetv2_seed42_best.pth`, `cbam_mobilenetv2_seed42_best.pth`, `ca_ms_mobilenetv2_seed42_best.pth`) xác nhận: mã kiến trúc tự chứa trong hai Notebook nạp lại trọng số bằng `load_state_dict(..., strict=True)` với sai lệch logit tuyệt đối so với module `src/models/` bằng **`0.00e+00`**.

### 5.3. Kết quả Thẩm định Môi trường Sạch và Đo đạc Phần cứng Thực tế

Bài kiểm thử cô lập (**Clean-Room Verification**, thư mục tạm tách biệt ngoài kho Git, không tồn tại `src/`, xóa biến `PYTHONPATH`) được thực thi tự động bằng `nbclient` trên phần cứng thực tế `NVIDIA GeForce RTX 3050 Laptop GPU`:

| Hạng mục đo đạc | `MobileNetV2` | `CBAM-MobileNetV2` | `CA-MS-MobileNetV2` | Ghi chú kiểm chứng |
| :--- | :---: | :---: | :---: | :--- |
| **Kích thước file `.pth` (MB)** | `8.74` | `8.87` | `10.25` | Đạt chuẩn siêu nhẹ `< 12 MB` |
| **Độ trễ GPU RTX 3050 (`batch=1`, 3-seed Mean)** | `8.27 +/- 0.32 ms` | `17.99 +/- 1.05 ms` | `18.19 +/- 0.69 ms` | `evaluate_checkpoint` (300 runs) |
| **Thông lượng GPU RTX 3050 (`FPS`)** | `121.1 FPS` | `55.7 FPS` | `55.0 FPS` | Vượt xa ngưỡng băng chuyền `30 FPS` |
| **Độ trễ CPU Intel64 (`batch=1`, 3-seed Mean)** | `30.23 +/- 0.20 ms` | `40.13 +/- 0.67 ms` | `46.31 +/- 1.66 ms` | `evaluate_checkpoint` (50 runs) |
| **Thông lượng CPU (`FPS`)** | `33.1 FPS` | `24.9 FPS` | `21.6 FPS` | Đáp ứng suy luận không cần GPU |
| **Độ trễ CUDA trong Notebook Demo (`Clean-Room`)** | `7.007 ms` (`142.7 FPS`) | `17.093 ms` (`58.5 FPS`) | `17.368 ms` (`57.6 FPS`) | Thực thi trực tiếp `02_Demo_Upload_Inspect.ipynb` |
| **Batch 12 ảnh đại diện (`Clean-Room`, `Acc / F1`)** | `100.00% / 100.00%` | `100.00% / 100.00%` | `91.67% / 91.11%` | 2 ảnh/lớp từ `test_neu_clean` (Seed 42) |

Toàn bộ `01_Train_Pipeline.ipynb` (`NB_EPOCHS = 2`, lưu và nạp lại checkpoint `strict=True`, xuất 2 biểu đồ PNG) và `02_Demo_Upload_Inspect.ipynb` (xuất bảng Top-3, lưới Grad-CAM 4x4, độ trễ và Confusion Matrix 3 mô hình) đều kết thúc với **`exit code: 0`**, không phát sinh `ModuleNotFoundError` hay `FileNotFoundError`.

### 5.4. Quy trình Kiểm thử Tái lập Dành cho Hội đồng / Người dùng Cuối

1. Tải về gói nộp gồm hai tệp `01_Train_Pipeline.ipynb`, `02_Demo_Upload_Inspect.ipynb` và ba tệp trọng số `checkpoints/*_seed42_best.pth`.
2. Mở một phiên Google Colab hoặc Kaggle Notebook hoàn toàn mới (chỉ kích hoạt GPU T4/P100 nếu có, không cần clone kho Git).
3. Tải lên `02_Demo_Upload_Inspect.ipynb`, đưa các file `.pth` cùng ảnh bề mặt thép bất kỳ (có thể kèm thư mục `<class_name>/*.png`) vào thư mục làm việc hoặc qua hộp tải file ở Bước 2, sau đó chọn **`Runtime -> Run All`** để quan sát ngay bảng Top-3, bản đồ nhiệt Grad-CAM và độ trễ mili-giây.

---

## CHƯƠNG 6. KẾT LUẬN & HƯỚNG PHÁT TRIỂN

### 6.1. Tổng kết Đóng góp

Đồ án đã hoàn thành toàn diện mục tiêu xây dựng hệ thống phân loại 6 loại khuyết tật vi mô bề mặt thép cán nóng phục vụ kiểm tra chất lượng trên băng chuyền tốc độ cao:
1. **Xây dựng bộ dữ liệu đa nguồn sạch và biểu diễn miền chuyên biệt:** Mở rộng hợp lý từ `1,800` ảnh `NEU-DET` lên `2,850` ảnh gốc (`+58.3%`, bổ sung `700` ROI `Severstal` và `350` ảnh `X-SDD`) và `6,600` ảnh huấn luyện bằng `BORDER_REFLECT_101` với `0%` rò rỉ dữ liệu, nâng `Macro-F1` ngoài miền từ `26.64%` lên `87.06%`, còn `3-Channel Feature Fusion` nâng `Val F1` lên `96.80%`.
2. **Đề xuất thành công kiến trúc `CA-MS-MobileNetV2` (Stage 4-6):** Giữ nguyên tính siêu nhẹ (`2.612M` tham số, `0.338G` MACs, `.pth` `10.25 MB`, `55.0 FPS` trên RTX 3050) nhưng dẫn đầu vượt trội về độ bền công nghiệp: **`Blur Combined F1 = 63.72 +/- 4.48%`** (vượt `+9.50 pp` so với `MobileNetV2` và `+3.46 pp` so với `CBAM-MobileNetV2`) và **`Glare F1 = 98.06 +/- 0.48%`** (chỉ suy giảm `-0.93%`).
3. **Thẩm định trung thực và đóng gói tái lập 100%:** Toàn bộ `16` checkpoint, `4` bảng số liệu, `8` biểu đồ `300 DPI` và `2` Notebook tự chứa đã vượt qua kiểm thử tự động và kiểm chứng thị giác độc lập.

### 6.2. Các Giới hạn Tồn tại Trung thực

Trên tinh thần khoa học khách quan, nhóm nhìn nhận thẳng thắn 4 giới hạn còn tồn tại của hệ thống hiện nay:
1. **Suy giảm của lớp `Crazing` dưới nhòe chuyển động mạnh (`11 px`):** Khi băng chuyền rung ngang mạnh (`11 px`), các vết nứt mạng nhện mảnh bị nhòe ngang hòa lẫn vào kết cấu vảy cán `rolled-in_scale`, làm F1 riêng lớp `crazing` trên `test_blur` tụt xuống `3.67%` (`CA-MS`) và kéo độ lệch chuẩn ở mức `Blur 11px` lên `+/- 9.61%`.
2. **Khoảng cách miền chéo trên `Test_Enriched` (`83.00%` vs `98.98%`):** Dù `CA-MS-MobileNetV2` đạt độ ổn định giữa các seed cao nhất (`+/- 1.75%`), điểm trung bình trên `210` ảnh `Severstal + X-SDD` vẫn thấp hơn `MobileNetV2` gốc (`86.33 +/- 2.42%`), chủ yếu do tỷ lệ mẫu `NEU : Severstal : X-SDD` trong tập train chưa cân bằng tuyệt đối (`4,168 : 1,622 : 810`) và đặc thù ảnh `Severstal` bị cắt ROI từ dải rộng `256 x 1600`.
3. **Độ trễ thực thi trên CPU biên thuần:** Mặc dù `MACs` chỉ tăng `+3.4%`, các thao tác chia tách kênh (`split/cat`) và gộp 1D nhiều nhánh của `CA-MS` làm độ trễ thực tế tăng từ `8.27 ms -> 18.19 ms` trên GPU và `30.23 ms -> 46.31 ms` trên CPU (`21.6 FPS`), chưa đạt mức `>= 30 FPS` nếu không có GPU hỗ trợ.
4. **Giới hạn phân loại đơn nhãn (`Single-Label`):** Quy trình trích xuất `Severstal` loại bỏ các ảnh có nhiều loại khuyết tật xuất hiện chồng lấn trong cùng một khung cắt `224 x 224`, do đó mô hình hiện tại chưa xuất được đồng thời nhiều nhãn trên cùng một vùng ảnh phức hợp.

### 6.3. Hướng Phát triển Tiếp theo

1. **Tăng cường thích ứng nhòe & Khử nhòe nhẹ (`Motion-Aware Training`):** Bổ sung tỷ lệ nhỏ ảnh `Motion Blur` có kiểm soát hoặc tầng tiền xử lý tăng cường sắc nét tần số cao có điều kiện để giải cứu nhận diện `crazing` khi băng chuyền rung mạnh.
2. **Tối ưu hóa triển khai biên (`TensorRT / ONNX / INT8 Quantization`):** Chuyển đổi mô hình sang `ONNX` và lượng tử hóa `INT8` (Post-Training Quantization hoặc Quantization-Aware Training) kết hợp gộp nhân tử (`Operator Fusion`) để đưa tốc độ CPU/thiết bị nhúng (`NVIDIA Jetson Orin Nano`, `Raspberry Pi 5`) vượt ngưỡng `35 - 50 FPS`.
3. **Cân bằng nguồn dữ liệu & Mở rộng đa nhãn (`Multi-Label / Detection`):** Áp dụng lấy mẫu cân bằng theo nguồn (`Source-Balanced Sampling`) hoặc `Domain Adversarial Training` để thu hẹp khoảng cách miền trên `Severstal`, đồng thời phát triển đầu ra đa nhãn (`BCEWithLogitsLoss`) hoặc định vị khuyết tật cho ảnh tấm thép khổ lớn.

---

## TÀI LIỆU THAM KHẢO (IEEE)

[1] K. Song and Y. Yan, "A noise robust method based on completed local binary patterns for hot-rolled steel strip surface defects," *Applied Surface Science*, vol. 285, pp. 858–864, Nov. 2013.

[2] X. Feng, X. Gao, and L. Luo, "X-SDD: A new benchmark for hot rolled steel strip surface defects detection," *Symmetry*, vol. 13, no. 4, p. 706, Apr. 2021.

[3] Severstal, "Severstal: Steel Defect Detection," Kaggle Competition Dataset & Voxel51 Annotated Release, 2019.

[4] M. Sandler, A. Howard, M. Zhu, A. Zhmoginov, and L.-C. Chen, "MobileNetV2: Inverted residuals and linear bottlenecks," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, Salt Lake City, UT, USA, Jun. 2018, pp. 4510–4520.

[5] J. Hu, L. Shen, and G. Sun, "Squeeze-and-excitation networks," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, Salt Lake City, UT, USA, Jun. 2018, pp. 7132–7141.

[6] S. Woo, J. Park, J.-Y. Lee, and I. S. Kweon, "CBAM: Convolutional block attention module," in *Proc. Eur. Conf. Comput. Vis. (ECCV)*, Munich, Germany, Sep. 2018, pp. 3–19.

[7] Q. Hou, D. Zhou, and J. Feng, "Coordinate attention for efficient mobile network design," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, Virtual, Jun. 2021, pp. 13713–13722.

[8] R. R. Selvaraju, M. Cogswell, A. Das, R. Vedantam, D. Parikh, and D. Batra, "Grad-CAM: Visual explanations from deep networks via gradient-based localization," in *Proc. IEEE Int. Conf. Comput. Vis. (ICCV)*, Venice, Italy, Oct. 2017, pp. 618–626.

[9] K. He, X. Zhang, S. Ren, and J. Sun, "Delving deep into rectifiers: Surpassing human-level performance on ImageNet classification," in *Proc. IEEE Int. Conf. Comput. Vis. (ICCV)*, Santiago, Chile, Dec. 2015, pp. 1026–1034.

[10] I. Loshchilov and F. Hutter, "Decoupled weight decay regularization," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, New Orleans, LA, USA, May 2019.
