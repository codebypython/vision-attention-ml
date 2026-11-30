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

Đồ án này giải quyết bài toán trên theo hai trục đóng góp song hành và một hệ thống tối ưu kỹ thuật nghiêm ngặt:

1. **Đóng góp về Dữ liệu và Tiền xử lý Miền (`Data Enrichment & 3-Channel Feature Fusion`):** Nhóm mở rộng từ `1,800` ảnh `NEU-DET` bằng cách trích xuất chọn lọc các vùng quan tâm (`ROI 224 x 224`) đơn nhãn từ `Severstal Steel` (`700` ảnh thuộc 4 lớp trùng bản chất luyện kim) và `X-SDD` (`350` ảnh thuộc 2 lớp bổ khuyết `inclusion` và `rolled-in_scale`), nâng quy mô gốc lên `2,850` ảnh (`475` ảnh/lớp, `+58.3%`). Quy trình chia tập phân tầng khóa cứng tập kiểm thử và kiểm định trước khi thực hiện xoay/lật tăng cường bằng đệm phản chiếu gương `cv2.BORDER_REFLECT_101` (`6,600` ảnh huấn luyện), cam kết `0` rò rỉ dữ liệu (`0` trùng `origin_id`). Đồng thời, đầu vào được hợp nhất thành 3 kênh đặc trưng miền `[Grayscale | CLAHE | Bilateral+Sobel]` nhằm tăng cường vết nứt mảnh mà không làm nhiễu hạt nền của bề mặt rỗ.
2. **Đóng góp về Kiến trúc Mô hình (`CA-MS-MobileNetV2`):** Từ xương sống `MobileNetV2` huấn luyện từ đầu (khởi tạo Kaiming He), nhóm đề xuất khối `CA_MS_InvertedResidual` thay thế tích chập sâu `3 x 3` đơn tỷ lệ bằng nhánh chia đôi kênh đa tỷ lệ (`Channel-Split Multi-Scale DWConv 3 x 3 + 5 x 5`) kết hợp cơ chế `Coordinate Attention (CA)` phân rã gộp 1D theo hai trục tọa độ `(H, 1)` và `(1, W)` đặt có chọn lọc tại **Stage 4–6 (`28 x 28` và `14 x 14`)**.
3. **Chuẩn hóa Kỹ thuật Huấn luyện & Đánh giá (`22` Checkpoint Chính thức):** Toàn bộ `22` checkpoint thuộc `5` bảng chuẩn hóa đều được huấn luyện trọn vẹn **80 epoch không dừng sớm (`early_stopping_patience = 0`)**, tăng điều chuẩn **`weight_decay = 5e-4`** (`0.0005`), chọn checkpoint theo tiêu chí **phân giải hòa bằng `val_loss` (`val_loss` tie-break)** và tối ưu hóa nạp dữ liệu **`NCHW` liên tục trong bộ nhớ (`__getitems__` + đĩa đệm nguyên tử `C:`)** đạt tốc độ tăng ~10 lần khi đánh giá/huấn luyện.

Kết quả thực nghiệm trung bình qua 3 hạt giống ngẫu nhiên (`seeds = 42, 123, 2026`, tổng cộng `22` checkpoint 80-epoch chuẩn `FP32`) cho thấy:
- **Đóng góp dữ liệu (Bảng 1):** Làm giàu đa nguồn (`Config B -> Config C`) nâng `Macro-F1` ngoài miền trên `Test_Enriched` từ `29.00 +/- 2.17%` (và `26.42 +/- 1.39%` ở `Config A`) lên `86.45 +/- 2.03%`, đồng thời `Val Macro-F1` tăng từ `74.06 +/- 0.28%` lên `97.57 +/- 0.45%`. Khi bổ sung hợp nhất 3 kênh (`Config D`, `fusion_3ch`), `Enriched F1` đạt đỉnh `87.50 +/- 2.23%` và `Blur Combined F1` trên `MobileNetV2` tăng từ `54.03%` lên `58.44%` (trong đó `Blur 11px F1` tăng `+7.53 pp` từ `42.98%` lên `50.51%`).
- **Hiệu năng chính thức, tổng quát hóa và độ trễ (Bảng 2 & Hình 6, 7):** `CA-MS-MobileNetV2` (`2.612M` tham số, `0.338G` FLOPs/MACs, file `.pth` `10.25 MB`) dẫn đầu tuyệt đối trên cả `Test_NEU_Clean` (**`99.45 +/- 0.28%`** vs `98.44%` Baseline và `98.79%` CBAM), `Test_Enriched` (**`87.75 +/- 2.96%`**), `Test_Glare` (**`98.52 +/- 0.70%`**), `OvR ROC-AUC` (**`0.9534`** vs `0.9475` Baseline và `0.9464` CBAM) và `OvR PR-AP` (**`0.8767`** vs `0.8668` và `0.8370`). Trên GPU RTX 3050, `CA-MS-MobileNetV2` đạt **`21.86 ms/ảnh` (`46.0 FPS`)**, nhanh hơn rõ rệt so với `CBAM-MobileNetV2` (`26.48 ms/ảnh`, `37.8 FPS`), đồng thời giữ độ trễ CPU ở mức `52.81 ms/ảnh` (`19.1 FPS`).
- **Độ bền băng chuyền và suy giảm lũy tiến (Bảng 4 & Hình 9):** Trên `Test_Blur` tổng hợp (`7 px + 11 px`), `CA-MS-MobileNetV2` đạt `Blur Accuracy` cao nhất (**`67.18 +/- 0.32%`**) và `Blur Combined F1` đạt **`62.01 +/- 1.18%`** — tương đương mức trung bình `62.16 +/- 10.68%` của `CBAM` nhưng **giảm độ lệch chuẩn xuống gấp 9 lần** (`1.18%` so với `10.68%`), đồng thời vượt trội ở mức nhòe nặng `11 px` (`53.37 +/- 1.97%` so với `52.59 +/- 12.60%` của CBAM và `50.51 +/- 9.92%` của Baseline). Trên đường cong suy giảm lóa sáng lũy tiến `Amplitude 0.00 -> 0.50`, `CA-MS-MobileNetV2` giữ vững **`96.48 +/- 2.53%`** tại `Amplitude 0.50` trong khi `CBAM` sụt giảm mạnh xuống `89.02 +/- 5.47%` (`+7.46 pp`).
- **Nghiên cứu cắt bỏ, phân rã từng lớp và XAI (Bảng 3, Bảng 5 & Hình 8, 10, 11, 12):** Thử nghiệm cắt bỏ (`Seed 42`) chỉ rõ: nếu chỉ dùng `+MS-DW Only` thiếu định hướng, `Blur F1` giảm còn `48.60%`; nếu chỉ dùng `+CA Only`, `Blur F1` đạt `66.51%` nhưng `Glare F1` sụt xuống thấp nhất `95.03%`; kết hợp `CA-MS` tại **`Stage 4-6`** cân bằng tối ưu (`NEU_Clean F1 = 99.17%`, `Blur F1 = 63.16%`, `Glare F1 = 97.77%`), vượt trội `Stage 7` (`Blur F1 = 57.07%`) và `Stage 2-7` (`Blur F1 = 51.25%` kèm độ trễ cao `28.56 ms` GPU / `72.15 ms` CPU). Toàn bộ quy trình được đóng gói thành cặp Jupyter Notebook tự chứa `100%` vượt qua kiểm thử môi trường sạch.

**Từ khóa:** Phân loại khuyết tật bề mặt thép, `CA-MS-MobileNetV2`, `Coordinate Attention`, tích chập đa tỷ lệ chia kênh, làm giàu dữ liệu đa nguồn, `Grad-CAM`, hồ sơ định hướng CA, độ bền băng chuyền.

---

## MỤC LỤC

- **Chương 1. Giới thiệu Đề tài**
- **Chương 2. Cơ sở Lý thuyết & Nghiên cứu Liên quan**
- **Chương 3. Phương pháp Đề xuất**
- **Chương 4. Thực nghiệm & Phân tích Kết quả**
- **Chương 5. Hệ thống Demo Độc lập & Kiểm thử Tái lập**
- **Chương 6. Kết luận & Hướng Phát triển**
- **Tài liệu Tham khảo (IEEE)**

### Danh mục Hình ảnh (12 Biểu đồ Chuẩn IEEE 600 DPI)
- **Hình 1:** Phân bố số lượng mẫu 6 lớp theo nguồn dữ liệu và kích thước các tập chia tách chống rò rỉ (`fig03_dataset_distribution_enrichment.png`).
- **Hình 2:** Minh họa trực quan lưới 3 kênh đặc trưng miền `[C0: Grayscale | C1: CLAHE | C2: Bilateral+Sobel]` và xoay góc `+30 độ` dùng `BORDER_REFLECT_101` đối chiếu `Zero-Padding` (`fig02_preprocessing_fusion_grid.png`).
- **Hình 3:** Sơ đồ kiến trúc chi tiết khối `CA_MS_InvertedResidual` và chiến lược đặt lớp tại Stage 4-6 (`fig01_architecture_overview.png`).
- **Hình 4:** Tiến trình đóng góp dữ liệu làm giàu đa nguồn và hợp nhất 3 kênh (`Configs A-D`, `MobileNetV2`, 3 seeds, `fig05_data_ablation_progression.png`).
- **Hình 5:** Đường cong hội tụ huấn luyện đủ 80 epoch (`Loss` và `Validation Macro-F1`) trung bình qua 3 hạt giống (`Mean +/- Std`, `fig04_training_dynamics_80ep.png`).
- **Hình 6:** Ma trận nhầm lẫn chuẩn hóa đối chiếu cả 3 mô hình trên 4 tập kiểm thử tổng hợp qua 3 hạt giống (`N = 4,950` mỗi mô hình, `fig06_confusion_matrices_comparison.png`).
- **Hình 7:** Đường cong `Macro-Averaged OvR ROC` và `Precision-Recall` tổng hợp qua 3 hạt giống (`fig07_roc_pr_curves.png`).
- **Hình 8:** Đường biên Pareto hiệu năng `Motion-Blur Macro-F1` theo độ trễ GPU & tham số (`Seed 42`) cùng mức suy giảm `Delta pp` qua 3 seeds (`fig12_pareto_accuracy_latency_params.png`).
- **Hình 9:** Đường cong suy giảm lũy tiến theo cường độ `Motion Blur` (`0..15 px`) và `Specular Glare` (`0.00..0.50`) qua 3 hạt giống (`fig09_progressive_stress_degradation.png`).
- **Hình 10:** Phân rã `F1-Score` 6 lớp theo mô hình: biểu đồ Radar trên `Test_Blur` và biểu đồ cột nhóm trên `Test_Enriched` (`fig08_per_class_f1_radar_bar.png`).
- **Hình 11:** Bản đồ nhiệt giải thích `Grad-CAM` đối chiếu 3 mô hình kết hợp hồ sơ trọng số định hướng Stage-5 Coordinate Attention thực tế `a_w(x)` và `a_h(y)` (`fig10_gradcam_ca_directional_profiles.png`).
- **Hình 12:** Biểu đồ giảm chiều `t-SNE` cho vector đặc trưng `1280-D` của 3 mô hình trên tập kiểm thử kết hợp (`N = 1,650`, `Seed 42`) kèm chỉ số `Silhouette` và `DBI` (`fig11_tsne_feature_space.png`).

### Danh mục Bảng biểu (5 Bảng Thống kê Chính thức 3-Seed Mean +/- Std)
- **Bảng 1:** Đánh giá đóng góp dữ liệu làm giàu đa nguồn và hợp nhất 3 kênh đặc trưng (`MobileNetV2`, `Seeds 42, 123, 2026`).
- **Bảng 2 & 2b:** So sánh chính thức chuỗi 3 mô hình qua 3 hạt giống (`Mean +/- Std`) trên cả 5 tập đánh giá (`Val`, `NEU_Clean`, `Enriched`, `Blur`, `Glare`).
- **Bảng 3:** Nghiên cứu cắt bỏ thành phần và vị trí đặt lớp (`Ablation Study`, `Seed 42`, `fusion_3ch`).
- **Bảng 4, 4b & 4c:** Kiểm thử độ bền băng chuyền cố định (`7 px`, `11 px`, `Glare 0.35`) và suy giảm lũy tiến (`Blur 0..15 px`, `Glare 0.00..0.50`, `Mean +/- Std`).
- **Bảng 5a, 5b & 5c:** Thống kê chi tiết `Precision`, `Recall`, `F1-Score` và `Support` từng lớp qua 3 hạt giống trên `Test_NEU_Clean`, `Test_Enriched` và `Test_Blur`.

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
- **Trụ cột 1 — Làm giàu dữ liệu đa nguồn chuẩn luyện kim và biểu diễn 3 kênh miền:** Hợp nhất `NEU-DET` (`1,800`), `Severstal Steel` (`700` ROI đơn nhãn sạch) và `X-SDD` (`350` ảnh cùng miền thép cán nóng) lên `2,850` ảnh gốc cân bằng `475`/lớp; khóa cứng quy trình chia tập chống rò rỉ dữ liệu (`Zero Data Leakage`) trước khi tăng cường xoay/lật với `BORDER_REFLECT_101`; thiết kế biểu diễn 3 kênh bổ trợ `[Grayscale | CLAHE | Bilateral+Sobel]` và bộ kiểm thử độ bền `Test_Conveyor_Stress` (cả cố định và lũy tiến `Blur 0..15 px`, `Glare 0.00..0.50`).
- **Trụ cột 2 — Kiến trúc `CA-MS-MobileNetV2` siêu nhẹ và đánh giá khoa học nghiêm ngặt:** Tích hợp **Channel-Split Multi-Scale Depthwise Conv (`3 x 3 + 5 x 5`)** và **Coordinate Attention (`CA`)** tại **Stage 4–6** (`28 x 28` và `14 x 14`). Thực hiện huấn luyện đủ `80` epoch từ đầu (`Train from Scratch`, `early_stopping_patience = 0`, `weight_decay = 5e-4`, `val_loss` tie-breaker) qua 3 hạt giống ngẫu nhiên (`42, 123, 2026`) cho toàn bộ **`22` checkpoint chính thức**, chứng minh định lượng bằng **5 bảng thực nghiệm chuẩn hóa (`Tables 1-5`)**, **12 biểu đồ chuẩn IEEE `600 DPI` (gồm `ROC/PR`, `Progressive Stress`, `Grad-CAM` kèm hồ sơ Stage-5 `a_h(y)/a_w(x)` thực tế, `t-SNE` 3 mô hình kèm `Silhouette/DBI`, và `Pareto`)**, cùng cặp Jupyter Notebook tự chứa `100%` kiểm chứng trên môi trường sạch.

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
   Tuy nhiên, do bước `Channel Attention` vẫn nén toàn bộ không gian `H x W -> 1 x 1` và bước `Spatial Attention` dùng nhân `7 x 7` cục bộ với chỉ 2 kênh tóm tắt, `CBAM` khó duy trì mối quan hệ định hướng tầm xa dọc theo các vết xước mảnh hoặc rạn nứt kéo dài, đồng thời nhạy cảm với nhiễu biên ảnh và lóa sáng mạnh.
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

![Hình 1: Phân bố số lượng mẫu 6 lớp theo nguồn dữ liệu và kích thước các tập chia tách chống rò rỉ (600 DPI).](figures/fig03_dataset_distribution_enrichment.png)

Như thể hiện tại **Hình 1(a)**, mỗi lớp đều có đúng `300` ảnh `NEU-DET` và `175` ảnh bổ sung (`Severstal` hoặc `X-SDD`), tổng cộng `475` ảnh gốc/lớp trước khi chia tập, còn **Hình 1(b)** cho thấy phân bố nguồn qua từng tập `Train`, `Val`, `Test` và `Conveyor Stress`.

### 3.2. Quy trình Chia tập Chống Rò rỉ Dữ liệu và Tăng cường `BORDER_REFLECT_101`

Quy tắc bất di bất dịch được áp dụng là **tuyệt đối không tăng cường xoay/lật trước khi chia tập**. Toàn bộ `2,850` ảnh gốc có mã định danh `origin_id` duy nhất được chia phân tầng theo `(label, source)` với `seed = 42` và khóa băm SHA256 trong `data/processed/manifests/MANIFEST_LOCK.json`:

| Tên tập dữ liệu | Số lượng ảnh | Số `origin_id` | Phân bố theo nguồn | Mục đích sử dụng |
| :--- | :---: | :---: | :--- | :--- |
| `test_neu_clean` | `360` (`60`/lớp) | `360` | `360` NEU-DET (`20%` NEU) | Tập kiểm thử chuẩn đối chiếu bài báo |
| `test_enriched` | `210` (`35`/lớp) | `210` | `140` Severstal + `70` X-SDD (`20%` nguồn bổ sung) | Kiểm thử tổng quát hóa ngoài miền NEU |
| `val` | `342` (`57`/lớp) | `342` | `216` NEU + `84` Severstal + `42` X-SDD (`15%` còn lại) | Chọn checkpoint tốt nhất theo `Val Macro-F1` + `val_loss` tie-break |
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

![Hình 2: Minh họa trực quan 3 kênh đặc trưng miền và phép xoay góc +30 độ dùng BORDER_REFLECT_101 so với Zero-Padding (600 DPI).](figures/fig02_preprocessing_fusion_grid.png)

**Hình 2** minh họa rõ ưu thế của thiết kế này trên 3 lớp `Scratches`, `Crazing` và `Pitted Surface`: kênh C1 làm nổi bật mạng nứt `crazing` tối mờ, kênh C2 lọc mịn hạt nền bằng Bilateral Filter trước khi trích xuất biên Sobel sắc nét cho vết xước `scratches`, trong khi cột thứ 5 (`Reflect-101`) giữ nguyên cấu trúc nền thép liền mạch ở 4 góc so với 4 mảng đen góc nhọn ở cột thứ 6 (`Zero-Pad`).

### 3.4. Tập Kiểm thử Độ bền Băng chuyền (`Test_Conveyor_Stress`) và Quy chuẩn Huấn luyện

Từ `360` ảnh sạch `test_neu_clean`, bộ sinh nhiễu tất định `src/engine/stress_generator.py` (`seed = 42`) tạo ra 4 tập đánh giá công nghiệp cố định và bộ quét suy giảm lũy tiến:
1. **`test_blur_7px` (`360` ảnh) và `test_blur_11px` (`360` ảnh):** Tích chập hạt nhân nhòe chuyển động nằm ngang có độ dài `L = 7 px` (rung vừa) và `L = 11 px` (rung mạnh), chuẩn hóa tổng `1.0`, dùng `BORDER_REFLECT_101` để không sinh viền đen giả. Hai tập này hợp nhất thành **`test_blur` (`720` ảnh)**. Ngoài ra, bộ kiểm thử lũy tiến `make_progressive_blur_arrays` đánh giá thêm 7 mức độ liên tục `L in {0, 3, 5, 7, 9, 11, 15} px`.
2. **`test_glare` (`360` ảnh):** Cộng mặt nạ phản quang Gaussian 2D ngẫu nhiên có định seed với tâm `(cx, cy)` nằm trong `[0.15W, 0.85W] x [0.15H, 0.85H]`, biên độ `amplitude = 0.35`, độ lệch chuẩn `sigma = 45.0 px`, cắt ngưỡng `[0, 1]` mô phỏng ánh đèn nhà xưởng lóa sáng trên thép bóng. Bộ kiểm thử lũy tiến `make_progressive_glare_arrays` đánh giá thêm 4 mức biên độ `{0.00, 0.20, 0.35, 0.50}`.

Toàn bộ **`22` lần chạy chính thức** tuân thủ nghiêm ngặt cùng bộ siêu tham số trong `configs/default.yaml` và cơ chế tối ưu engine `Wave 1–2`:
- **Khởi tạo:** Huấn luyện hoàn toàn từ đầu (`Train from Scratch`, `weights=None`) bằng khởi tạo Kaiming He (`init_kaiming_weights`) đồng nhất cho cả 3 kiến trúc [9].
- **Tối ưu hóa trọn vẹn 80 epoch & Điều chuẩn mạnh hơn:** `epochs = 80`, `early_stopping_patience = 0` (tất cả `22` runs đi hết 80 epoch lịch cosine để không dừng non), `batch_size = 32`, `optimizer = AdamW` (`lr = 0.001`, **`weight_decay = 0.0005` (`5e-4`)**) [10], lịch học `5-epoch Linear Warmup` nối tiếp `CosineAnnealingLR` (`eta_min = 0.00001`), `CrossEntropyLoss` với `label_smoothing = 0.05`, cắt gradient `grad_clip_norm = 2.0`, và `GradScaler(init_scale=1024.0)`.
- **Phân giải hòa bằng `val_loss` (`val_loss` tie-break):** Tại mỗi epoch, `src/engine/trainer.py` cập nhật checkpoint `best.pth` khi `val_f1 > best_val_f1 + 1e-5` hoặc khi hiệu số `|val_f1 - best_val_f1| <= 1e-5` nhưng `val_loss < best_val_loss`, giúp giữ trọng số có độ hiệu chuẩn xác suất tốt hơn.
- **Tối ưu DataLoader `NCHW` liên tục & Disk Cache nguyên tử:** `src/datasets/steel_dataset.py` lưu bộ nhớ đệm đĩa nguyên tử (`.tmp.npy` -> `os.replace`) trên ổ `C:` (`STEEL_CACHE_DIR`) cho mảng `(N, 224, 224, 3)` `uint8`, giúp nạp lại toàn bộ tập dữ liệu trong `< 0.5 s` (thực đo `0.125 s` trên `342` ảnh `val.csv`), kết hợp hàm lấy lô vector hóa `__getitems__` và `_batch_collate` xuất trực tiếp tensor `NCHW` liên tục (`torch.contiguous_format`), tăng tốc nạp lô xấp xỉ `10x`.
- **Kiểm soát ngẫu nhiên:** Toàn bộ 4 cấu hình Bảng 1 (`12` runs = `9` `t1_cfgA/B/C` + `3` `mobilenetv2`) và 3 mô hình chính thức Bảng 2 (`9` runs) đều chạy đủ `3 random seeds = [42, 123, 2026]` với `cudnn.deterministic = True` và lưu checkpoint chuẩn Contract 4.3.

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

Nhờ chia đôi kênh, mật độ phép tính DWConv trung bình mỗi kênh chỉ là `0.5 * 9 + 0.5 * 25 = 17` (giảm một nửa so với chạy song song toàn kênh); và do phần lớn MACs của `InvertedResidual` nằm ở hai lớp `1 x 1` Expand và Linear Projection, tổng FLOPs/MACs toàn mạng khi kết hợp thêm Coordinate Attention chỉ tăng **`+3.4%`** (`0.3263G -> 0.3375G`).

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

Tại mỗi điểm `(h, w)`, giá trị `a_h(h) * a_w(w)` mã hóa sự hiện diện đồng thời của khuyết tật theo cả hàng `h` và cột `w`, giúp mô hình bám dọc toàn bộ thân vết xước dài hoặc khoanh vùng mảng bám thay vì bị kéo lệch về mép ảnh.

#### 3.5.3. Chiến lược Vị trí Đặt Lớp tại Stage 4–6 (`28 x 28` và `14 x 14`)

![Hình 3: Sơ đồ luồng tensor khối CA_MS_InvertedResidual và vị trí nâng cấp Stage 4-6 trong xương sống MobileNetV2 (600 DPI).](figures/fig01_architecture_overview.png)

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

Toàn bộ **`22` checkpoint 80-epoch** (gồm `9` checkpoint `t1_cfgA/B/C` x 3 seeds cho Bảng 1, `9` checkpoint chính thức `3 models x 3 seeds` cho Bảng 2, Bảng 4 & Bảng 5 — trong đó `mobilenetv2` đồng thời là `Config D` của Bảng 1, và `4` biến thể kiến trúc `Seed 42` bổ sung cho Bảng 3) được huấn luyện và đánh giá thống nhất trên cùng hệ thống phần cứng:
- **GPU:** `NVIDIA GeForce RTX 3050 Laptop GPU` (CUDA 12.4, PyTorch `2.6.0+cu124`)
- **CPU:** `Intel64 Family 6 Model 154 Stepping 3` (Windows 10/11, Python `3.11.9`)
- **Độ phức tạp & Độ trễ:** Đo số tham số (`Params`, triệu) và số phép tính (`FLOPs/MACs`, tỷ) bằng thư viện `thop` trên đầu vào `(1, 3, 224, 224)`. Độ trễ `batch=1` đo sau `100` vòng làm nóng (`300` vòng tính giờ) trên GPU có đồng bộ `torch.cuda.synchronize()`, và `10` vòng làm nóng (`50` vòng tính giờ) trên CPU.
- **Đảm bảo công bằng tiền xử lý (`Fair Evaluation`):** Script `scripts/generate_all_results.py` đọc trực tiếp `input_mode` (`gray_3ch` cho Config A, B, C của Bảng 1; `fusion_3ch` cho Config D và toàn bộ Bảng 2, 3, 4, 5) cùng `norm_mean`/`norm_std` lưu bên trong từng file `.pth` để đánh giá ở độ chính xác `FP32` thống nhất qua `_batch_collate` trên cả `7` tập (`val`, `test_neu_clean`, `test_enriched`, `test_blur_7px`, `test_blur_11px`, `test_blur`, `test_glare`) và bộ suy giảm lũy tiến (`Blur 0..15 px`, `Glare 0.00..0.50`).

### 4.2. Phân tích Đóng góp Dữ liệu & Biểu diễn 3 Kênh qua 3 Seeds (Bảng 1 & Hình 4)

**Bảng 1: Đánh giá đóng góp làm giàu dữ liệu đa nguồn và hợp nhất 3 kênh đặc trưng (`MobileNetV2`, `Mean +/- Std` qua `Seeds 42, 123, 2026`, đánh giá `FP32` theo đúng `input_mode` của từng checkpoint).**

| Cấu hình thử nghiệm | Input Mode | Số mẫu Train | Val F1 (%) | NEU_Clean Acc (%) | NEU_Clean F1 (%) | Enriched Acc (%) | Enriched F1 (%) | Blur F1 (%) | Glare F1 (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Config A:** NEU Raw (Gray 3ch) | `gray_3ch` | `1,224` | `75.87 +/- 0.68` | `98.98 +/- 0.70` | `98.98 +/- 0.70` | `30.79 +/- 0.73` | `26.42 +/- 1.39` | `61.42 +/- 2.13` | `97.88 +/- 1.65` |
| **Config B:** NEU + Reflect-101 Aug (Gray 3ch) | `gray_3ch` | `4,500` | `74.06 +/- 0.28` | `99.72 +/- 0.28` | `99.72 +/- 0.28` | `33.33 +/- 2.47` | `29.00 +/- 2.17` | `51.32 +/- 7.23` | `99.16 +/- 0.56` |
| **Config C:** NEU + Severstal + X-SDD + Aug (Gray 3ch) | `gray_3ch` | `6,600` | `97.57 +/- 0.45` | `99.72 +/- 0.28` | `99.72 +/- 0.28` | `86.67 +/- 1.90` | `86.45 +/- 2.03` | `54.03 +/- 6.80` | `98.52 +/- 0.64` |
| **Config D:** Config C + 3-Ch Fusion (Gray+CLAHE+Sobel) | `fusion_3ch` | `6,600` | `97.27 +/- 0.61` | `98.43 +/- 1.53` | `98.44 +/- 1.50` | **`87.62 +/- 2.08`** | **`87.50 +/- 2.23`** | `58.44 +/- 8.29` | `97.60 +/- 1.27` |

![Hình 4: Tiến trình đóng góp dữ liệu làm giàu đa nguồn và hợp nhất 3 kênh qua 3 seeds trên các tập sạch, ngoài miền và Stress Test (600 DPI).](figures/fig05_data_ablation_progression.png)

Từ số liệu thực nghiệm 3 hạt giống ở **Bảng 1** và **Hình 4**, ba nhận định quan trọng được rút ra:
1. **Chứng minh giá trị của làm giàu dữ liệu đa nguồn (`Config B -> Config C`):** Khi chỉ dùng dữ liệu `NEU-DET` gốc (`Config A`) hoặc tăng cường xoay/lật lên `4,500` ảnh (`Config B`), mô hình chỉ học tốt trên phân bố sạch `NEU_Clean` (`98.98%` và `99.72%`) nhưng **sụp đổ hoàn toàn trên tập đa miền `Test_Enriched` (`210` mẫu `Severstal + X-SDD`)**, với `Enriched F1` chỉ đạt `26.42 +/- 1.39%` (`Config A`) và `29.00 +/- 2.17%` (`Config B`) do quá khớp vào kết cấu nền riêng của `NEU`. Chỉ khi ghép đúng chuẩn luyện kim `Severstal + X-SDD` ở `Config C`, `Enriched F1` nhảy vọt từ **`29.00%` lên `86.45 +/- 2.03%`** (`+57.45 pp`), đồng thời `Val F1` tăng từ `74.06 +/- 0.28%` lên `97.57 +/- 0.45%` (do tập `Val` chứa mẫu từ cả 3 nhà máy).
2. **Đóng góp của `3-Channel Feature Fusion` (`Config C -> Config D`):** Khi chuyển từ `gray_3ch` sang biểu diễn 3 kênh bổ trợ `[Gray | CLAHE | Bilateral+Sobel]`, mô hình cơ sở nâng tiếp khả năng tổng quát hóa ngoài miền **`Enriched F1` lên `87.50 +/- 2.23%`** (`+1.05 pp`) và cải thiện rõ độ bền nhòe chuyển động **`Blur Combined F1` từ `54.03 +/- 6.80%` lên `58.44 +/- 8.29%`** (`+4.41 pp`), đặc biệt ở mức nhòe nặng `Blur 11px F1` tăng từ `42.98 +/- 9.01%` lên `50.51 +/- 9.92%` (`+7.53 pp`, theo `table1_data_ablation.csv`) nhờ kênh biên `Sobel` bảo toàn cạnh khuyết tật dưới tác động làm mờ ngang.
3. **Đánh đổi trung thực trên `NEU_Clean` và `Glare` ở riêng Baseline:** Trên `MobileNetV2` thuần (chưa có khối Attention điều tiết theo kênh/tọa độ), việc đưa thêm kênh `CLAHE` (C1) và `Sobel` (C2) làm `NEU_Clean F1` giảm nhẹ `-1.28 pp` (`99.72% -> 98.44%`) và `Glare F1` giảm `-0.92 pp` (`98.52% -> 97.60%`) do thiếu bộ chọn lọc không gian khi có đốm sáng gắt hoặc hạt nền. Đây chính là động lực trực tiếp dẫn sang kiến trúc có cơ chế chú ý (`CBAM` và `CA-MS`).

### 4.3. Đối chiếu Chính thức Chuỗi 3 Mô hình qua 3 Seeds (Bảng 2, 2b & Hình 5, 6, 7)

**Bảng 2: So sánh chính thức 3 kiến trúc qua 3 hạt giống ngẫu nhiên (`Mean +/- Std`, `Seeds = 42, 123, 2026`, `fusion_3ch`).**

| Mô hình | Params (M) | FLOPs (G) | .pth (MB) | GPU ms (FPS) | CPU ms (FPS) | Val F1 (%) | NEU_Clean F1 (%) | Enriched F1 (%) | Blur F1 (%) | Glare F1 (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `MobileNetV2` (Baseline) | `2.232` | `0.326` | `8.74` | `12.40 (81.1)` | `39.65 (25.3)` | `97.27 +/- 0.61` | `98.44 +/- 1.50` | `87.50 +/- 2.23` | `58.44 +/- 8.29` | `97.60 +/- 1.27` |
| `CBAM-MobileNetV2` (Tham chiếu) | `2.261` | `0.327` | `8.87` | `26.48 (37.8)` | `49.68 (20.2)` | `96.00 +/- 0.17` | `98.79 +/- 0.65` | `84.57 +/- 1.38` | `62.16 +/- 10.68` | `95.58 +/- 2.71` |
| **`CA-MS-MobileNetV2` (Đề xuất)** | **`2.612`** | **`0.338`** | **`10.25`** | **`21.86 (46.0)`** | **`52.81 (19.1)`** | **`96.88 +/- 0.17`** | **`99.45 +/- 0.28`** | **`87.75 +/- 2.96`** | **`62.01 +/- 1.18`** | **`98.52 +/- 0.70`** |

**Bảng 2b: Độ chính xác (`Accuracy`) và `Macro-F1` trên cả 5 tập đánh giá chính thức (`% Mean +/- Std`, `Seeds 42, 123, 2026`).**

| Mô hình | Val Acc | Val F1 | NEU_Clean Acc | NEU_Clean F1 | Enriched Acc | Enriched F1 | Blur Acc | Blur F1 | Glare Acc | Glare F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `MobileNetV2` (Baseline) | `97.27 +/- 0.61` | `97.27 +/- 0.61` | `98.43 +/- 1.53` | `98.44 +/- 1.50` | `87.62 +/- 2.08` | `87.50 +/- 2.23` | `63.70 +/- 7.37` | `58.44 +/- 8.29` | `97.59 +/- 1.28` | `97.60 +/- 1.27` |
| `CBAM-MobileNetV2` (Tham chiếu) | `96.00 +/- 0.17` | `96.00 +/- 0.17` | `98.80 +/- 0.64` | `98.79 +/- 0.65` | `84.60 +/- 1.53` | `84.57 +/- 1.38` | `67.08 +/- 9.77` | `62.16 +/- 10.68` | `95.56 +/- 2.74` | `95.58 +/- 2.71` |
| **`CA-MS-MobileNetV2` (Đề xuất)** | **`96.88 +/- 0.17`** | **`96.88 +/- 0.17`** | **`99.44 +/- 0.28`** | **`99.45 +/- 0.28`** | **`87.78 +/- 2.91`** | **`87.75 +/- 2.96`** | **`67.18 +/- 0.32`** | **`62.01 +/- 1.18`** | **`98.52 +/- 0.70`** | **`98.52 +/- 0.70`** |

**Phân tích trung thực các phát hiện từ Bảng 2 và Bảng 2b:**
1. **`CA-MS-MobileNetV2` dẫn đầu đồng thời trên ảnh sạch, tập đa miền và nhiễu lóa sáng:** Sau khi nâng cấp huấn luyện đủ 80 epoch với `weight_decay = 5e-4` và `val_loss` tie-break, mô hình đề xuất vượt lên đứng **số 1** trên `Test_NEU_Clean` (**`99.45 +/- 0.28%`**, vượt `+1.01 pp` so với Baseline `98.44%` và `+0.66 pp` so với CBAM `98.79%`, với độ lệch chuẩn thấp nhất `+/- 0.28%`), đứng **số 1** trên tập ngoài miền `Test_Enriched` (**`87.75 +/- 2.96%`** vs `87.50%` Baseline và `84.57%` CBAM — thậm chí seed 2026 đạt `90.94%`), và đứng **số 1** trên `Test_Glare` (**`98.52 +/- 0.70%`** vs `97.60%` Baseline và `95.58%` CBAM).
2. **Ổn định phương sai vượt trội trên `Test_Blur` và tốc độ GPU nhanh hơn `CBAM`:** Trên `Test_Blur`, `CA-MS-MobileNetV2` đạt **`Blur Accuracy = 67.18 +/- 0.32%`** cao nhất và `Blur F1 = 62.01 +/- 1.18%`. Nhìn nhận trung thực, điểm trung bình `Blur F1` của `CBAM` (`62.16%`) nhỉnh hơn `0.15 pp` nhờ riêng seed 123 đạt `71.43%`, nhưng seed 2026 của `CBAM` lại sụp xuống `50.48%` khiến độ lệch chuẩn của `CBAM` phình to lên **`+/- 10.68%`** (và Baseline `+/- 8.29%`), trong khi `CA-MS-MobileNetV2` duy trì ổn định qua cả 3 seeds (`63.16% / 62.06% / 60.80%`, độ lệch chuẩn chỉ **`+/- 1.18%`** — ổn định hơn `9x`). Về độ trễ, `CA-MS` đạt **`21.86 ms/ảnh` (`46.0 FPS`)** trên GPU RTX 3050, **nhanh hơn `CBAM` (`26.48 ms`, `37.8 FPS`)** dù `CBAM` đặt tràn lan 14 khối ở Stage 3–7; đánh đổi là độ trễ CPU đạt `52.81 ms/ảnh` (`19.1 FPS`) so với `39.65 ms` (`25.3 FPS`) của Baseline.

![Hình 5: Đường cong hội tụ huấn luyện đủ 80 epoch (Loss và Validation Macro-F1) trung bình qua 3 hạt giống (Mean +/- Std, 600 DPI).](figures/fig04_training_dynamics_80ep.png)

Quan sát **Hình 5**, trong 15 epoch đầu tiên, `CBAM-MobileNetV2` có `Train/Val Loss` khởi điểm cao nhất (~`1.48 - 1.60`) và `Val Macro-F1` xuất phát thấp (~`32%`) với biên dao động rộng, phản ánh sự khó khăn khi tối ưu đồng thời `Channel + Spatial 7 x 7` trên cả 14 khối Stage 3–7. Ngược lại, `CA-MS-MobileNetV2` hội tụ rất mượt ngay từ epoch đầu, bắt kịp Baseline tại epoch `7` (`> 92%` Val F1), đạt checkpoint tốt nhất tại các epoch `50, 49, 73` (`Val F1 = 96.88 +/- 0.17%`, biên độ lệch chuẩn hẹp nhất `+/- 0.17%`) và tiếp tục đi hết quỹ đạo 80 epoch không bị dừng sớm.

![Hình 6: Ma trận nhầm lẫn chuẩn hóa đối chiếu 3 mô hình trên 4 tập kiểm thử tổng hợp qua 3 seeds (N = 4,950 mỗi mô hình, 600 DPI).](figures/fig06_confusion_matrices_comparison.png)

Trên **Hình 6** (tổng hợp toàn bộ `N = 4,950` lượt dự đoán trên 4 tập `test_neu_clean`, `test_enriched`, `test_blur`, `test_glare` qua cả 3 seeds cho mỗi mô hình):
- `CA-MS-MobileNetV2` đạt tỷ lệ nhận diện đúng (`Recall` gộp) cao nhất ở **`Inclusion` (`0.99`)**, **`Pitted Surface` (`0.84` vs `0.77` Baseline và `0.80` CBAM)** và **`Scratches` (`0.93` vs `0.92` và `0.91`)**, đồng thời giảm tỷ lệ nhầm `Pitted Surface -> Inclusion` từ `0.20` (Baseline) và `0.16` (CBAM) xuống `0.13`.
- Lớp `Patches` nâng Recall từ `0.75` (Baseline) lên `0.78` (`CA-MS`, giảm nhầm `Patches -> Inclusion` từ `0.15` xuống `0.12`).
- Điểm nghẽn chung khi gặp nhòe chuyển động mạnh vẫn là nhầm lẫn từ `Crazing` sang `Rolled In Scale` (`0.29` ở M1/M2 và `0.31` ở M3) do đường nứt mạng nhện mảnh bị kéo ngang thành dải sọc xám giống vảy cán.

![Hình 7: Đường cong Macro-Averaged OvR ROC và Precision-Recall tổng hợp qua 3 hạt giống (N = 4,950 mỗi mô hình, 600 DPI).](figures/fig07_roc_pr_curves.png)

Kết quả **Hình 7** khẳng định chất lượng xếp hạng xác suất tổng thể vượt trội của **`CA-MS-MobileNetV2`** trên toàn bộ không gian 6 lớp (`One-vs-Rest`, tổng hợp 3 seeds):
- **`Macro-Averaged OvR ROC-AUC`:** `CA-MS-MobileNetV2` đạt đỉnh **`0.9534`**, vượt qua `MobileNetV2` (`0.9475`) và `CBAM-MobileNetV2` (`0.9464`).
- **`Macro-Averaged OvR PR-AP`:** `CA-MS-MobileNetV2` tiếp tục dẫn đầu với **`0.8767`**, vượt `+0.0099` so với `MobileNetV2` (`0.8668`) và **`+0.0397` so với `CBAM-MobileNetV2` (`0.8370`)**, chứng minh khả năng giữ Precision cao ở mọi ngưỡng Recall khi kết hợp với tiêu chí lọc checkpoint theo `val_loss` tie-break.

### 4.4. Nghiên cứu Cắt bỏ Thành phần và Vị trí Đặt Lớp (Bảng 3 & Hình 8)

Để bóc tách đóng góp của từng thành phần (`+MS-DW`, `+CA`) và kiểm chứng vị trí đặt lớp (`Stage 4-6` so với `Stage 7` và `Stage 2-7`), nhóm thực nghiệm đầy đủ `6` biến thể trên cùng `Seed 42`, `80` epoch, `weight_decay = 5e-4` và `fusion_3ch`:

**Bảng 3: Nghiên cứu cắt bỏ thành phần và vị trí đặt lớp (`Ablation Study`, `Seed 42`, `fusion_3ch`, 80 epochs).**

| Biến thể kiến trúc | Stages (MS/CA) | Params (M) | FLOPs (G) | GPU (ms) | CPU (ms) | Val F1 (%) | NEU_Clean F1 (%) | Enriched F1 (%) | Blur 7px F1 (%) | Blur 11px F1 (%) | Blur F1 (%) | Glare F1 (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `MobileNetV2` (Baseline) | `-` (`F/F`) | `2.232` | `0.326` | `13.64` | `42.32` | `97.95` | `99.17` | `90.05` | `67.37` | `48.88` | `58.47` | `98.34` |
| `+ MS-DW Only (Stage 4-6)` | `[4,5,6]` (`T/F`) | `2.275` | `0.332` | `11.78` | `37.79` | `96.80` | `98.61` | `85.97` | `59.00` | `36.51` | `48.60` | `97.78` |
| `+ Coordinate Attention Only (Stage 4-6)` | `[4,5,6]` (`F/T`) | `2.569` | `0.332` | `19.00` | `43.40` | `96.80` | `99.16` | `84.51` | `72.97` | `60.24` | `66.51` | `95.03` |
| `CA-MS-MobileNetV2 (Stage 7)` | `[7]` (`T/T`) | `2.328` | `0.328` | `10.73` | `33.81` | `97.08` | `98.89` | `87.01` | `66.69` | `46.41` | `57.07` | `97.23` |
| `CA-MS-MobileNetV2 (Stage 2-7)` | `[2..7]` (`T/T`) | `2.734` | `0.351` | `28.56` | `72.15` | `97.95` | `99.44` | `89.02` | `63.18` | `38.12` | `51.25` | `97.24` |
| **`CA-MS-MobileNetV2 (Stage 4-6, Đề xuất)`** | **`[4,5,6]` (`T/T`)** | **`2.612`** | **`0.338`** | **`24.43`** | **`59.77`** | **`97.08`** | **`99.17`** | **`85.09`** | **`72.18`** | **`53.63`** | **`63.16`** | **`97.77`** |

*(Ghi chú: Giá trị `NEU_Clean Acc` trong Bảng 3 trùng khớp với `NEU_Clean F1` cho hầu hết cấu hình: `99.17%`, `98.61%`, `99.17%` ở `+CA Only`, `98.89%`, `99.44%`, `99.17%` ở `Stage 4-6`.)*

![Hình 8: Đường biên Pareto giữa Motion-Blur Macro-F1 và độ trễ GPU (Seed 42, trái) cùng hiệu năng đa điều kiện và mức suy giảm qua 3 seeds (phải, 600 DPI).](figures/fig12_pareto_accuracy_latency_params.png)

**Phân tích trung thực Bảng 3 và Hình 8(a) rút ra hai bài học kiến trúc quan trọng:**
1. **Vai trò bổ trợ cân bằng giữa `MS-DW` và `Coordinate Attention`:**
   - Khi chỉ bổ sung **`+MS-DW Only`** tại Stage 4-6 mà **không có `CA`** điều tiết kênh/tọa độ, việc trộn nhánh `5 x 5` rộng hơn khiến đặc trưng bị loãng dưới nhòe chuyển động, làm `Blur F1` tụt từ `58.47%` (Baseline) xuống **`48.60%`** (`Blur 11px` chỉ còn `36.51%`).
   - Ngược lại, dùng riêng **`+CA Only`** tại Stage 4-6 giúp `Blur F1` trên Seed 42 đạt đỉnh `66.51%` (`Blur 11px = 60.24%`), **nhưng đánh đổi nặng trên nhiễu lóa sáng (`Glare F1` tụt xuống `95.03%`, thấp nhất Bảng 3, giảm `-3.31 pp` so với Baseline) và trên `Enriched F1` (`84.51%`)**.
   - Khi **kết hợp đồng thời `CA + MS-DW` tại Stage 4-6**, hai cơ chế bù trừ cho nhau: `Glare F1` phục hồi lên **`97.77%`** (`+2.74 pp` so với `+CA Only`), `Enriched F1` tăng lên `85.09%`, đồng thời vẫn giữ `Blur F1 = 63.16%` (`Blur 7px = 72.18%`, `Blur 11px = 53.63%`, `Blur Acc = 67.36%`, vượt `+4.69 pp` Blur F1 so với Baseline).
2. **Chứng minh tính tối ưu của vị trí `Stage 4-6` so với `Stage 7` và `Stage 2-7`:**
   - **So với `Stage 7` (`7 x 7`):** Chỉ gắn tại 1 khối cuối cùng giúp nhẹ (`2.328M`, `10.73 ms` GPU) nhưng lưới không gian `7 x 7` quá thô nên `Blur F1` chỉ đạt `57.07%` (thấp hơn `-6.09 pp` so với `Stage 4-6`), `NEU_Clean F1` đạt `98.89%` và `Glare F1 = 97.23%`.
   - **So với `Stage 2-7` (toàn mạng):** Gắn tràn lan ở cả tầng nông `56 x 56` (Stage 2-3) giúp nâng điểm trên tập tĩnh (`99.44%` NEU_Clean / `89.02%` Enriched), nhưng dưới nhòe chuyển động, tầng nông khuếch đại nhiễu bề mặt khiến **`Blur F1` tụt sâu còn `51.25%`** (`Blur 11px` chỉ `38.12%`, thua `-11.91 pp` so với `Stage 4-6`), đồng thời **đẩy độ trễ lên cao nhất `28.56 ms` GPU (`35.0 FPS`) và `72.15 ms` CPU (`13.9 FPS`)**. Vì vậy, **`Stage 4-6`** là lựa chọn Pareto cân bằng bền vững nhất cho môi trường băng chuyền.

### 4.5. Kiểm thử Độ bền Băng chuyền Cố định và Suy giảm Lũy tiến (Bảng 4, 4b, 4c & Hình 8b, 9)

**Bảng 4: Kiểm thử độ bền băng chuyền cố định qua 3 hạt giống ngẫu nhiên (`Macro-F1 % Mean +/- Std`, `Seeds = 42, 123, 2026`).**

| Mô hình | NEU_Clean F1 (%) | Blur 7px F1 (%) | Blur 11px F1 (%) | Blur Combined F1 (%) | Glare F1 (%) | Delta_Blur (pp / rel%) | Delta_Glare (pp / rel%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `MobileNetV2` (Baseline) | `98.44 +/- 1.50` | `65.64 +/- 7.50` | `50.51 +/- 9.92` | `58.44 +/- 8.29` | `97.60 +/- 1.27` | `-40.01 pp (-40.71%)` | `-0.84 pp (-0.86%)` |
| `CBAM-MobileNetV2` (Tham chiếu) | `98.79 +/- 0.65` | `71.13 +/- 9.38` | `52.59 +/- 12.60` | `62.16 +/- 10.68` | `95.58 +/- 2.71` | `-36.63 pp (-37.07%)` | `-3.21 pp (-3.24%)` |
| **`CA-MS-MobileNetV2` (Đề xuất)** | **`99.45 +/- 0.28`** | **`70.20 +/- 3.58`** | **`53.37 +/- 1.97`** | **`62.01 +/- 1.18`** | **`98.52 +/- 0.70`** | **`-37.44 pp (-37.65%)`** | **`-0.93 pp (-0.93%)`** |

*(Ghi chú: Giá trị `Delta_Blur` và `Delta_Glare` trong Bảng 4 là trung bình hiệu số/tỷ lệ suy giảm tính trên từng seed so với `NEU_Clean F1` của chính seed đó.)*

**Bảng 4b: Đường cong suy giảm lũy tiến theo chiều dài nhòe chuyển động `Motion Blur 0..15 px` (`Macro-F1 % Mean +/- Std`, 3 seeds).**

| Mô hình | Length 0px | Length 3px | Length 5px | Length 7px | Length 9px | Length 11px | Length 15px |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `MobileNetV2` (Baseline) | `98.44 +/- 1.50` | `97.80 +/- 2.64` | `82.71 +/- 13.91` | `65.64 +/- 7.50` | `57.60 +/- 8.20` | `50.51 +/- 9.92` | `40.94 +/- 11.82` |
| `CBAM-MobileNetV2` (Tham chiếu) | `98.79 +/- 0.65` | `98.89 +/- 0.28` | `90.71 +/- 2.95` | `71.13 +/- 9.38` | `60.38 +/- 11.66` | `52.59 +/- 12.60` | `39.12 +/- 12.86` |
| **`CA-MS-MobileNetV2` (Đề xuất)** | **`99.45 +/- 0.28`** | **`98.89 +/- 0.48`** | **`83.73 +/- 10.20`** | **`70.20 +/- 3.58`** | **`61.43 +/- 1.70`** | **`53.38 +/- 1.97`** | **`40.37 +/- 8.98`** |

**Bảng 4c: Đường cong suy giảm lũy tiến theo biên độ lóa sáng phản quang `Specular Glare 0.00..0.50` (`Macro-F1 % Mean +/- Std`, 3 seeds).**

| Mô hình | Amplitude 0.00 | Amplitude 0.20 | Amplitude 0.35 | Amplitude 0.50 |
| :--- | :---: | :---: | :---: | :---: |
| `MobileNetV2` (Baseline) | `98.44 +/- 1.50` | `98.07 +/- 1.19` | `97.60 +/- 1.27` | `95.84 +/- 2.00` |
| `CBAM-MobileNetV2` (Tham chiếu) | `98.79 +/- 0.65` | `98.52 +/- 0.89` | `95.58 +/- 2.71` | `89.02 +/- 5.47` |
| **`CA-MS-MobileNetV2` (Đề xuất)** | **`99.45 +/- 0.28`** | **`98.80 +/- 0.16`** | **`98.43 +/- 0.70`** | **`96.48 +/- 2.53`** |

![Hình 9: Đường cong suy giảm lũy tiến theo độ dài nhòe chuyển động 0..15 px (trái) và biên độ lóa sáng 0.00..0.50 (phải) qua 3 seeds (600 DPI).](figures/fig09_progressive_stress_degradation.png)

**Kết luận định lượng từ Bảng 4, 4b, 4c và Hình 8(b), Hình 9:**
1. **Độ bền vượt trội trước lóa sáng cực đại (`Specular Glare 0.00 -> 0.50`):** Ở mọi ngưỡng lóa sáng, **`CA-MS-MobileNetV2` luôn đứng vị trí số 1** (`99.45% -> 98.80% -> 98.43% -> 96.48%`). Đặc biệt khi biên độ lóa đạt mức khắc nghiệt `0.50`, `CBAM-MobileNetV2` sụt sâu xuống **`89.02 +/- 5.47%`** vì phép gộp `MaxPool` theo chiều kênh trong Spatial Attention khuếch đại trực tiếp đốm sáng chói thành mặt nạ giả. Ngược lại, cơ chế gộp trung bình 1D trực giao `a_h` và `a_w` của `CA-MS` phân tán ảnh hưởng điểm sáng cục bộ dọc theo cả hàng và cột, giữ vững **`96.48 +/- 2.53%`** (hơn `CBAM` tới **`+7.46 pp`**). Theo chi tiết `Test_Glare` (`table2_main_comparison.json`), `CA-MS` đạt `99.72%` trên `Rolled In Scale`, `99.44%` trên `Scratches`, `98.90%` trên `Crazing`, `98.09%` trên `Inclusion`, `98.01%` trên `Patches` và `96.95%` trên `Pitted Surface`.
2. **Độ ổn định cao nhất ở vùng nhòe chuyển động từ trung bình đến nặng (`7..15 px`):** Trên dải nhòe mạnh `9 px` và `11 px`, **`CA-MS-MobileNetV2` dẫn đầu cả về điểm trung bình lẫn độ ổn định**: `61.43 +/- 1.70%` ở `9 px` và `53.38 +/- 1.97%` ở `11 px` (so với dải dao động rất rộng của `CBAM` `+/- 11.66%` và `+/- 12.60%`). Tại mức cực đoan `15 px`, cả 3 mô hình tiệm cận ngưỡng vật lý (`40.94%`, `39.12%`, `40.37%`), trong đó `CA-MS` vẫn giữ độ lệch chuẩn thấp nhất (`+/- 8.98%`). (Sai khác `0.01 pp` giữa `53.37%` ở tập PNG lưu đĩa `test_blur_11px` và `53.38%` ở luồng tạo mảng trực tiếp `prog_blur_11px` xuất phát từ làm tròn/nén ảnh PNG `uint8`).

### 4.6. Phân tích Hiệu năng Từng Lớp (Bảng 5a, 5b, 5c & Hình 10)

**Bảng 5a: Chi tiết Precision, Recall, F1-Score và Support từng lớp trên `Test_NEU_Clean` (`Support = 60/lớp`, `Mean +/- Std` qua 3 seeds).**

| Mô hình | Lớp khuyết tật | Support | Precision (%) | Recall (%) | F1-Score (%) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `MobileNetV2` (Baseline) | Crazing | `60` | `100.00 +/- 0.00` | `100.00 +/- 0.00` | `100.00 +/- 0.00` |
| `MobileNetV2` (Baseline) | Inclusion | `60` | `93.35 +/- 8.83` | `98.33 +/- 1.67` | `95.58 +/- 4.06` |
| `MobileNetV2` (Baseline) | Patches | `60` | `100.00 +/- 0.00` | `100.00 +/- 0.00` | `100.00 +/- 0.00` |
| `MobileNetV2` (Baseline) | Pitted Surface | `60` | `98.91 +/- 0.95` | `95.56 +/- 7.70` | `97.07 +/- 3.65` |
| `MobileNetV2` (Baseline) | Rolled In Scale | `60` | `100.00 +/- 0.00` | `100.00 +/- 0.00` | `100.00 +/- 0.00` |
| `MobileNetV2` (Baseline) | Scratches | `60` | `99.45 +/- 0.95` | `96.67 +/- 3.33` | `98.01 +/- 1.34` |
| `CBAM-MobileNetV2` (Tham chiếu) | Crazing | `60` | `100.00 +/- 0.00` | `100.00 +/- 0.00` | `100.00 +/- 0.00` |
| `CBAM-MobileNetV2` (Tham chiếu) | Inclusion | `60` | `97.77 +/- 0.91` | `96.67 +/- 2.89` | `97.19 +/- 1.33` |
| `CBAM-MobileNetV2` (Tham chiếu) | Patches | `60` | `99.45 +/- 0.95` | `100.00 +/- 0.00` | `99.72 +/- 0.48` |
| `CBAM-MobileNetV2` (Tham chiếu) | Pitted Surface | `60` | `98.32 +/- 1.67` | `96.67 +/- 0.00` | `97.48 +/- 0.82` |
| `CBAM-MobileNetV2` (Tham chiếu) | Rolled In Scale | `60` | `98.41 +/- 2.75` | `100.00 +/- 0.00` | `99.19 +/- 1.41` |
| `CBAM-MobileNetV2` (Tham chiếu) | Scratches | `60` | `98.90 +/- 0.95` | `99.44 +/- 0.96` | `99.17 +/- 0.83` |
| **`CA-MS-MobileNetV2` (Đề xuất)** | Crazing | `60` | `100.00 +/- 0.00` | `100.00 +/- 0.00` | `100.00 +/- 0.00` |
| **`CA-MS-MobileNetV2` (Đề xuất)** | Inclusion | `60` | `97.86 +/- 2.42` | `99.44 +/- 0.96` | **`98.63 +/- 1.25`** |
| **`CA-MS-MobileNetV2` (Đề xuất)** | Patches | `60` | `100.00 +/- 0.00` | `100.00 +/- 0.00` | `100.00 +/- 0.00` |
| **`CA-MS-MobileNetV2` (Đề xuất)** | Pitted Surface | `60` | `98.91 +/- 0.95` | `98.89 +/- 1.92` | **`98.88 +/- 0.50`** |
| **`CA-MS-MobileNetV2` (Đề xuất)** | Rolled In Scale | `60` | `100.00 +/- 0.00` | `100.00 +/- 0.00` | `100.00 +/- 0.00` |
| **`CA-MS-MobileNetV2` (Đề xuất)** | Scratches | `60` | `100.00 +/- 0.00` | `98.33 +/- 0.00` | `99.16 +/- 0.00` |

**Bảng 5b: Chi tiết Precision, Recall, F1-Score và Support từng lớp trên `Test_Enriched` (`Support = 35/lớp`, `Mean +/- Std` qua 3 seeds).**

| Mô hình | Lớp khuyết tật | Support | Precision (%) | Recall (%) | F1-Score (%) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `MobileNetV2` (Baseline) | Crazing | `35` | `87.85 +/- 4.41` | `94.29 +/- 2.86` | `90.86 +/- 1.20` |
| `MobileNetV2` (Baseline) | Inclusion | `35` | `96.29 +/- 1.47` | `98.10 +/- 1.65` | `97.17 +/- 0.05` |
| `MobileNetV2` (Baseline) | Patches | `35` | `86.87 +/- 6.97` | `80.95 +/- 7.19` | **`83.73 +/- 6.45`** |
| `MobileNetV2` (Baseline) | Pitted Surface | `35` | `83.52 +/- 0.78` | `77.14 +/- 5.71` | `80.13 +/- 2.99` |
| `MobileNetV2` (Baseline) | Rolled In Scale | `35` | `94.49 +/- 2.63` | `97.14 +/- 0.00` | `95.79 +/- 1.35` |
| `MobileNetV2` (Baseline) | Scratches | `35` | `76.62 +/- 1.69` | `78.10 +/- 4.36` | **`77.32 +/- 2.82`** |
| `CBAM-MobileNetV2` (Tham chiếu) | Crazing | `35` | `89.21 +/- 4.47` | `91.43 +/- 7.56` | `90.07 +/- 2.74` |
| `CBAM-MobileNetV2` (Tham chiếu) | Inclusion | `35` | `97.14 +/- 2.86` | `93.33 +/- 4.36` | `95.12 +/- 1.76` |
| `CBAM-MobileNetV2` (Tham chiếu) | Patches | `35` | `84.90 +/- 2.27` | `80.00 +/- 5.71` | `82.29 +/- 3.07` |
| `CBAM-MobileNetV2` (Tham chiếu) | Pitted Surface | `35` | `72.67 +/- 8.44` | `76.19 +/- 8.25` | `73.80 +/- 1.73` |
| `CBAM-MobileNetV2` (Tham chiếu) | Rolled In Scale | `35` | `95.49 +/- 2.93` | `99.05 +/- 1.65` | **`97.21 +/- 1.35`** |
| `CBAM-MobileNetV2` (Tham chiếu) | Scratches | `35` | `70.39 +/- 3.47` | `67.62 +/- 4.36` | `68.91 +/- 3.11` |
| **`CA-MS-MobileNetV2` (Đề xuất)** | Crazing | `35` | `92.76 +/- 5.32` | `95.24 +/- 1.65` | **`93.95 +/- 3.38`** |
| **`CA-MS-MobileNetV2` (Đề xuất)** | Inclusion | `35` | `100.00 +/- 0.00` | `95.24 +/- 1.65` | **`97.56 +/- 0.86`** |
| **`CA-MS-MobileNetV2` (Đề xuất)** | Patches | `35` | `85.86 +/- 4.37` | `80.95 +/- 8.25` | `83.22 +/- 5.76` |
| **`CA-MS-MobileNetV2` (Đề xuất)** | Pitted Surface | `35` | `82.01 +/- 4.46` | `80.95 +/- 7.19` | **`81.27 +/- 3.22`** |
| **`CA-MS-MobileNetV2` (Đề xuất)** | Rolled In Scale | `35` | `93.76 +/- 1.44` | `100.00 +/- 0.00` | `96.78 +/- 0.77` |
| **`CA-MS-MobileNetV2` (Đề xuất)** | Scratches | `35` | `73.36 +/- 9.99` | `74.29 +/- 5.71` | `73.73 +/- 7.51` |

**Bảng 5c: Chi tiết Precision, Recall, F1-Score và Support từng lớp trên `Test_Blur` (`Support = 120/lớp`, `Mean +/- Std` qua 3 seeds).**

| Mô hình | Lớp khuyết tật | Support | Precision (%) | Recall (%) | F1-Score (%) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `MobileNetV2` (Baseline) | Crazing | `120` | `33.33 +/- 57.74` | `0.28 +/- 0.48` | `0.55 +/- 0.95` |
| `MobileNetV2` (Baseline) | Inclusion | `120` | `56.10 +/- 20.13` | `98.33 +/- 1.67` | `69.96 +/- 15.08` |
| `MobileNetV2` (Baseline) | Patches | `120` | `97.92 +/- 3.61` | `49.72 +/- 12.51` | `65.47 +/- 11.68` |
| `MobileNetV2` (Baseline) | Pitted Surface | `120` | `57.12 +/- 13.06` | `58.89 +/- 34.06` | `51.94 +/- 16.75` |
| `MobileNetV2` (Baseline) | Rolled In Scale | `120` | `58.42 +/- 17.85` | `83.89 +/- 7.74` | **`67.67 +/- 11.13`** |
| `MobileNetV2` (Baseline) | Scratches | `120` | `99.43 +/- 0.99` | `91.11 +/- 4.59` | `95.03 +/- 2.10` |
| `CBAM-MobileNetV2` (Tham chiếu) | Crazing | `120` | `66.67 +/- 57.74` | `5.28 +/- 7.74` | **`9.37 +/- 13.48`** |
| `CBAM-MobileNetV2` (Tham chiếu) | Inclusion | `120` | `58.61 +/- 8.09` | `98.89 +/- 0.48` | **`73.37 +/- 6.49`** |
| `CBAM-MobileNetV2` (Tham chiếu) | Patches | `120` | `99.15 +/- 1.48` | `63.06 +/- 34.38` | **`72.97 +/- 27.84`** |
| `CBAM-MobileNetV2` (Tham chiếu) | Pitted Surface | `120` | `59.56 +/- 20.07` | `63.06 +/- 7.09` | `60.51 +/- 14.11` |
| `CBAM-MobileNetV2` (Tham chiếu) | Rolled In Scale | `120` | `55.32 +/- 1.10` | `82.22 +/- 18.19` | `65.61 +/- 6.35` |
| `CBAM-MobileNetV2` (Tham chiếu) | Scratches | `120` | `92.52 +/- 4.74` | `90.00 +/- 3.00` | `91.16 +/- 2.15` |
| **`CA-MS-MobileNetV2` (Đề xuất)** | Crazing | `120` | `33.33 +/- 57.74` | `0.83 +/- 1.44` | `1.63 +/- 2.82` |
| **`CA-MS-MobileNetV2` (Đề xuất)** | Inclusion | `120` | `57.31 +/- 6.92` | `100.00 +/- 0.00` | `72.70 +/- 5.47` |
| **`CA-MS-MobileNetV2` (Đề xuất)** | Patches | `120` | `100.00 +/- 0.00` | `56.11 +/- 18.75` | `70.57 +/- 16.48` |
| **`CA-MS-MobileNetV2` (Đề xuất)** | Pitted Surface | `120` | `64.49 +/- 17.68` | `70.83 +/- 9.61` | **`65.68 +/- 7.50`** |
| **`CA-MS-MobileNetV2` (Đề xuất)** | Rolled In Scale | `120` | `54.54 +/- 12.51` | `83.06 +/- 8.83` | `65.67 +/- 11.67` |
| **`CA-MS-MobileNetV2` (Đề xuất)** | Scratches | `120` | `99.71 +/- 0.50` | `92.22 +/- 2.55` | **`95.80 +/- 1.15`** |

![Hình 10: Phân rã F1-Score từng lớp qua 3 seeds: biểu đồ Radar trên Test_Blur (trái) và biểu đồ cột nhóm trên Test_Enriched (phải, 600 DPI).](figures/fig08_per_class_f1_radar_bar.png)

Từ **Bảng 5a–5c** và **Hình 10**, các điểm nổi bật theo từng lớp gồm:
- **Trên `Test_NEU_Clean`:** `CA-MS-MobileNetV2` đạt `100.00%` tuyệt đối trên `3` lớp (`Crazing`, `Patches`, `Rolled In Scale`) và cải thiện rõ hai lớp dễ nhiễu hạt/lẫn xỉ là `Inclusion` (`98.63%` vs `95.58%` Baseline) và `Pitted Surface` (`98.88 +/- 0.50%` vs `97.07%` Baseline).
- **Trên `Test_Enriched`:** `CA-MS-MobileNetV2` dẫn đầu ở `Crazing` (`93.95%`), `Inclusion` (`97.56%`, `Precision = 100.00%`), và `Pitted Surface` (`81.27%`, cao hơn `+7.47 pp` so với `CBAM` `73.80%`), đạt `Recall = 100.00%` trên `Rolled In Scale` (`96.78%` F1). Nhìn nhận trung thực, `Scratches` ngoài miền của `CA-MS` (`73.73 +/- 7.51%`) còn thấp hơn Baseline (`77.32 +/- 2.82%`), nhưng vượt hẳn `CBAM` (`68.91%`).
- **Trên `Test_Blur`:** `CA-MS-MobileNetV2` dẫn đầu tuyệt đối trên **`Pitted Surface` (`65.68 +/- 7.50%` vs `51.94%` Baseline và `60.51%` CBAM)** và **`Scratches` (`95.80 +/- 1.15%` vs `95.03%` và `91.16%`)**, đạt **`Precision = 100.00%`** trên `Patches` (`70.57 +/- 16.48%`, giảm mạnh độ bất ổn so với `+/- 27.84%` của `CBAM`) và **`Recall = 100.00%`** trên `Inclusion` (`72.70 +/- 5.47%`). Lớp `Crazing` khi bị bôi ngang mạnh (`7 px` + `11 px`) giảm về `1.63%` (`CA-MS`), `0.55%` (Baseline) và `9.37%` (`CBAM`), là giới hạn vật lý chung cần xử lý ở hướng phát triển.

### 4.7. Giải thích Trực quan XAI: `Grad-CAM`, Hồ sơ Stage-5 CA `a_h(y)/a_w(x)` (Hình 11) và `t-SNE` (Hình 12)

![Hình 11: Bản đồ nhiệt Grad-CAM đối chiếu 3 mô hình trên 4 lớp tiêu biểu kết hợp hồ sơ định hướng Stage-5 Coordinate Attention thực tế a_w(x) và a_h(y) (Seed 42, 600 DPI).](figures/fig10_gradcam_ca_directional_profiles.png)

Phân tích **Hình 11** (trích xuất từ tầng `conv_head` và nhánh `conv_h`/`conv_w` của khối `CoordinateAttention` cuối cùng tại **Stage 5** qua `extract_ca_directional_profiles` trên checkpoint `Seed 42`) làm sáng tỏ cơ chế bên trong đằng sau các bảng số liệu:
- **Hiện tượng lệch biên của `CBAM` (*attention edge-drift*) trên cả 4 mẫu:** Dù `CBAM-MobileNetV2` báo độ tự tin cao (`95.8% - 96.0%`), bản đồ nhiệt `Grad-CAM` trên cả `Scratches (Blur 7px)`, `Crazing (Clean)`, `Pitted Surface (Clean)` và `Patches (Blur 7px)` đều **bị kéo tụt xuống góc đáy/biên ảnh** do phép gộp không gian `7 x 7` kết hợp nhánh MaxPool nhạy cảm với giá trị cực đại ở rìa ảnh.
- **Định vị trung thực và hồ sơ 1D `a_w(x) / a_h(y)` thực tế của `CA-MS-MobileNetV2`:**
  - **Hàng 1 (`Scratches — Blur 7px`):** `MobileNetV2` chỉ chấm vùng trên (`94.8%`), trong khi `CA-MS-MobileNetV2` (`96.2%`) khóa bám tập trung dọc theo trục trung tâm của vết xước thẳng đứng. Đường cong hồ sơ Stage-5 thực đo cho thấy `a_w(x)` (`0.476..0.497`) tạo rãnh tương phản sắc nét tại tọa độ ngang `x` của vết xước trắng, còn `a_h(y)` (`0.480..0.503`) điều biến dọc theo chiều cao khung ảnh.
  - **Hàng 2 (`Crazing — Clean`):** `CA-MS-MobileNetV2` (`94.8%`) kích hoạt theo các cụm nhánh nứt góc trái trên và dưới, với hồ sơ `a_w(x)` (`0.501..0.553`) và `a_h(y)` (`0.499..0.550`) phản ánh trực tiếp mật độ mạng nứt theo từng cột và hàng.
  - **Hàng 3 (`Pitted Surface — Clean`):** `CA-MS-MobileNetV2` (`95.1%`) phủ trọng tâm phân tán đều trên bề mặt rỗ hạt, với `a_w(x)` (`0.481..0.490`) và `a_h(y)` (`0.439..0.515`).
  - **Hàng 4 (`Patches — Blur 7px`):** Dưới tác động nhòe ngang `7 px`, `MobileNetV2` giảm tự tin xuống `75.2%` và dạt sang mép trên/trái; trái lại, **`CA-MS-MobileNetV2` (`86.8%`) khóa chuẩn xác vào lõi mảng bám tối giữa ảnh**, thể hiện trực quan qua **đỉnh nhọn của `a_w(x)` đạt `0.502` (so với nền `0.480`) ngay đúng tọa độ ngang của mảng bám**, cùng vùng biến thiên `a_h(y)` (`0.476..0.493`) khớp biên dọc mảng tối.

![Hình 12: Biểu đồ t-SNE không gian đặc trưng 1280-D của 3 mô hình trên tập kiểm thử kết hợp (N = 1,650, Seed 42) kèm Silhouette và Davies-Bouldin Index (600 DPI).](figures/fig11_tsne_feature_space.png)

**Hình 12** chiếu các vector đặc trưng `1280-D` trước lớp `Linear` trên `1,650` ảnh kiểm thử kết hợp (`test_neu_clean` 360 + `test_enriched` 210 + `test_blur` 720 + `test_glare` 360, `Seed 42`) kèm hai thước đo chất lượng phân cụm tính trực tiếp trong không gian `1280-D`:
- **Chỉ số phân cụm `1280-D` thực đo (`Silhouette` càng cao càng tốt, `DBI` càng thấp càng tốt):**
  - `MobileNetV2`: `Silhouette = 0.4665`, `DBI = 1.0362`
  - `CBAM-MobileNetV2`: `Silhouette = 0.4815`, `DBI = 1.0665`
  - `CA-MS-MobileNetV2`: `Silhouette = 0.4643`, `DBI = 1.0612`
- **Phân tích trung thực cấu trúc cụm:** Xét thuần theo khoảng cách Euclid toàn cục `1280-D`, `CBAM-MobileNetV2` đạt `Silhouette` cao hơn nhẹ (`0.4815`) và `MobileNetV2` đạt `DBI` thấp nhất (`1.0362`), trong khi `CA-MS-MobileNetV2` đạt `Silhouette = 0.4643` và `DBI = 1.0612` (thấp/tốt hơn `CBAM` về `DBI`). Tuy nhiên, quan sát không gian chiếu `t-SNE` cho thấy **`CA-MS-MobileNetV2` giữ 3 cụm `Crazing` (xanh dương), `Scratches` (đỏ) và `Patches` (xanh lá) tách biệt rất gọn và đồng nhất** (khác với `MobileNetV2` bị kéo cụm `Crazing` lẫn dọc vào dải `Rolled In Scale` ở góc dưới phải, và `CBAM` đẩy cụm `Inclusion` chồng vào `Pitted Surface` ở phía trên giữa). Phần tiếp giáp còn lại ở `CA-MS` nằm giữa biên `Pitted Surface` và `Inclusion`, cùng phần đuôi `Crazing` bị nhòe ngang `11 px` trộn vào `Rolled In Scale`, phản ánh trung thực ranh giới hình thái khó của dữ liệu băng chuyền.

### 4.8. Tổng hợp Luận điểm Trả lời Phản biện Khoa học

Năm luận điểm phòng thủ kỹ thuật cốt lõi được kiểm chứng trực tiếp bằng số liệu `22` checkpoint của đồ án:
1. **Tại sao huấn luyện từ đầu (`Train from Scratch`, 80 epoch) thay vì dùng `Pretrained ImageNet`?** Dữ liệu đầu vào là biểu diễn 3 kênh đặc trưng luyện kim `[Gray, CLAHE, Sobel]` có phân bố thống kê (`mean = [0.467, 0.491, 0.093]`) khác biệt hoàn toàn với ảnh RGB tự nhiên ImageNet. Khởi tạo `Kaiming He` đồng nhất loại bỏ thiên vị trọng số có sẵn, đồng thời chạy trọn 80 epoch (`patience = 0`, `wd = 5e-4`, `val_loss` tie-break) kết hợp `Test_Conveyor_Stress` giúp bóc tách trung thực năng lực từng mô hình (`99.45%` NEU_Clean, `87.75%` Enriched, `98.52%` Glare, `0.9534` OvR ROC-AUC).
2. **Nhánh `5 x 5` có phá vỡ tính siêu nhẹ của `MobileNetV2` không?** Không. Nhờ chia đôi kênh `C_exp / 2` cho `DWConv 3 x 3` và `C_exp / 2` cho `DWConv 5 x 5`, tổng FLOPs/MACs thực đo bằng `thop` chỉ tăng **`+3.4%`** (`0.3263G -> 0.3375G`), giữ tốc độ GPU RTX 3050 ở mức `21.86 ms/ảnh` (`46.0 FPS` — nhanh hơn `CBAM` `26.48 ms / 37.8 FPS` và vượt ngưỡng thời gian thực `30 FPS`).
3. **Tại sao chọn `Stage 4-6` mà không đặt ở `Stage 7` hoặc `Stage 2-7`?** Số liệu Bảng 3 chứng minh `Stage 7` (`7 x 7`) mất phân giải không gian (`Blur F1 = 57.07%`), còn `Stage 2-7` (`56 x 56`) vừa bị nhiễu hạt tầng nông khi rung mờ (`Blur F1` tụt còn `51.25%`) vừa đội độ trễ lên `28.56 ms` GPU / `72.15 ms` CPU; còn chỉ dùng `+MS-DW Only` thiếu `CA` bị loãng thành `48.60%` và chỉ dùng `+CA Only` sụt `Glare F1` xuống `95.03%`. Kết hợp **`CA-MS` tại `Stage 4-6`** đạt cân bằng tối ưu (`NEU_Clean 99.17%`, `Blur 63.16%`, `Glare 97.77%`).
4. **Làm sao đảm bảo `0%` rò rỉ dữ liệu khi ghép đa nguồn và xoay ảnh?** Tập `Test_NEU_Clean`, `Test_Enriched` và `Val` được tách phân tầng và khóa SHA256 trong `MANIFEST_LOCK.json` trước khi chạy bất kỳ phép xoay/lật `BORDER_REFLECT_101` nào; kiểm thử tự động xác nhận `0` trùng `origin_id` giữa `Train` và `Val/Test`.
5. **Làm sao ngăn `CLAHE` khuếch đại nhiễu hạt nền trên lớp rỗ `pitted_surface`?** Giữ nguyên `Grayscale` ở kênh 0, đặt `CLAHE` ở kênh 1 và lọc nhiễu bằng `Bilateral Filter` trước khi trích cạnh `Sobel` ở kênh 2, giúp `Enriched F1` tăng lên `87.50%` (Bảng 1), hỗ trợ `CA-MS` đạt `99.45%` trên `NEU_Clean`, `98.88%` F1 cho `pitted_surface` sạch và `65.68%` F1 cho `pitted_surface` dưới `Motion Blur` (`+13.74 pp` so với Baseline `51.94%`).

---

## CHƯƠNG 5. HỆ THỐNG DEMO ĐỘC LẬP & KIỂM THỬ TÁI LẬP

### 5.1. Kiến trúc Đóng gói Hai Notebook Tự chứa 100%

Để đáp ứng yêu cầu kiểm thử chéo (tải về máy và tải lại lên phiên Google Colab/Kaggle trắng hoàn toàn mà vẫn chạy thông suốt bằng `Run All`), toàn bộ luồng huấn luyện và suy luận được đóng gói độc lập trong `notebooks/`, **loại bỏ 100% mọi lệnh `import src` hoặc phụ thuộc mã nguồn bên ngoài**:

1. **`notebooks/01_Train_Pipeline.ipynb` (7 cells, `75,261 B`):**
   - Nhúng đầy đủ định nghĩa chuẩn `CLASS_NAMES`, hàm tiền xử lý `fusion_3ch` / `apply_input_mode`, hàm tăng cường `rotate_and_flip_reflect` (`BORDER_REFLECT_101`), vectorized `SteelDefectDataset` (`__getitems__` + `_batch_collate`), cả 3 kiến trúc `MobileNetV2Base`, `CBAMMobileNetV2`, `CAMSMobileNetV2` (`CoordinateAttention` + `CA_MS_InvertedResidual`), và bộ huấn luyện `AdamW (wd=5e-4) + 5-epoch Warmup Cosine LR + Label Smoothing 0.05 + early_stopping_patience=0 + val_loss tie-break`.
   - Tự động phát hiện thư mục `data/processed/manifests` khi chạy trong dự án (mặc định `80` epochs), hoặc tự động kích hoạt bộ dữ liệu mẫu an toàn (`NB_EPOCHS = 2` khi chạy ở chế độ smoke test cô lập), lưu và nạp kiểm chứng lại checkpoint `strict=True` theo Contract 4.3, vẽ đường cong hội tụ, và chạy **Bước 5 (Post-Training Explainability)** trích xuất `Grad-CAM` cùng hồ sơ định hướng Stage-5 CA (`leaked_hooks=0`).
2. **`notebooks/02_Demo_Upload_Inspect.ipynb` (10 cells, `81,014 B`):**
   - Nhúng đầy đủ định nghĩa 3 kiến trúc theo Contract 4.3, bộ sinh nhiễu `Conveyor Stress` tất định (`Motion Blur 7px/11px`, `Specular Glare 0.35`), bộ `GradCAM` hook trên `conv_head`, trình trích xuất hồ sơ định hướng Stage-5 CA `a_h(y)` và `a_w(x)`, và hàm đo độ trễ phần cứng chuẩn có làm nóng (`warmup`).
   - **Bước 2 (Khám phá / Upload tự động):** Tự quét file `.pth` và ảnh mẫu tại `./`, `./checkpoints/`, `./sample_images/`, `./test_batch/`, `./uploaded_demo_files/`, đồng thời hỗ trợ hộp chọn file tương tác (`ipywidgets`) hoặc hộp tải file trực tiếp của Google Colab (`google.colab.files.upload`), giải nén `.zip` tự động nếu có.
   - **Bước 3 (Kiểm tra ảnh sạch đa mô hình):** Xuất đồng thời bảng xác suất **Top-3 lớp**, nhãn dự đoán, ảnh lưới 3 kênh `fusion_3ch`, lưới **`Grad-CAM` đặt cạnh nhau** của các mô hình nạp được và **độ trễ thực tế (`ms/ảnh`, `FPS`)**.
   - **Bước 4 (Conveyor Stress Showcase & Stage-5 CA Directional Profiles):** Tổng hợp trực tiếp mẫu ảnh dưới tác động `Motion Blur (7px)`, `Motion Blur (11px)` và `Specular Glare (0.35)` kèm biểu đồ đường `a_h(y)` và `a_w(x)` của Stage-5 `CoordinateAttention`.
   - **Bước 5 (Đánh giá hàng loạt tự động cả Clean & Stress):** Khi phát hiện thư mục cấu trúc `<class_name>/*.png`, tự động tính `Accuracy (%)`, `Macro-F1 (%)`, vẽ `Confusion Matrix` và xuất `Batch Conveyor Stress Robustness Summary`.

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
    "seed": 42, "best_epoch": 50, "val_macro_f1": 0.9708,
    "model_state_dict": ...
}
```

Kiểm thử chéo trên các file trọng số chính thức xác nhận: mã kiến trúc tự chứa trong hai Notebook nạp lại trọng số bằng `load_state_dict(..., strict=True)` với `weights_only=True`, đạt tương đương toán học tuyệt đối với module `src/models/` (`max_abs_diff < 1e-6`).

### 5.3. Kết quả Thẩm định Môi trường Sạch và Đo đạc Phần cứng Thực tế

Bài kiểm thử cô lập (**Clean-Room Verification** trong `tests/test_wave4_eval_and_notebooks.py`, thực thi trong thư mục tạm tách biệt ngoài kho Git, không tồn tại `src/`, xóa biến `PYTHONPATH`) được chạy tự động bằng `nbclient` trên phần cứng `NVIDIA GeForce RTX 3050 Laptop GPU` và `Intel64 CPU`:

| Hạng mục đo đạc (3-Seed Mean +/- Std, Bảng 2) | `MobileNetV2` | `CBAM-MobileNetV2` | `CA-MS-MobileNetV2` | Ghi chú kiểm chứng |
| :--- | :---: | :---: | :---: | :--- |
| **Kích thước file `.pth` (MB)** | `8.74` | `8.87` | `10.25` | Đạt chuẩn siêu nhẹ `< 12 MB` |
| **Tham số / FLOPs (`thop`)** | `2.232M` / `0.326G` | `2.261M` / `0.327G` | `2.612M` / `0.338G` | Chỉ tăng `+3.4%` FLOPs |
| **Độ trễ GPU RTX 3050 (`batch=1`, 300 runs)** | `12.40 +/- 1.11 ms` | `26.48 +/- 0.64 ms` | `21.86 +/- 2.23 ms` | `CA-MS` nhanh hơn `CBAM` trên GPU |
| **Thông lượng GPU RTX 3050 (`FPS`)** | `81.1 +/- 7.0 FPS` | `37.8 +/- 0.9 FPS` | `46.0 +/- 4.4 FPS` | Vượt ngưỡng băng chuyền `30 FPS` |
| **Độ trễ CPU Intel64 (`batch=1`, 50 runs)** | `39.65 +/- 2.93 ms` | `49.68 +/- 2.45 ms` | `52.81 +/- 6.22 ms` | Đáp ứng suy luận không cần GPU |
| **Thông lượng CPU (`FPS`)** | `25.3 +/- 1.9 FPS` | `20.2 +/- 1.0 FPS` | `19.1 +/- 2.1 FPS` | Giới hạn cần tối ưu INT8/ONNX |
| **Kiểm thử Clean-Room `nbclient` (`01` & `02`)** | `PASS` | `PASS` | `PASS` | `0` import `src/`, `leaked_hooks=0`, `exit 0` |

Toàn bộ `01_Train_Pipeline.ipynb` (`NB_EPOCHS = 2`, nạp lại checkpoint Contract 4.3 `strict=True`, xuất `>= 3` biểu đồ PNG gồm Grad-CAM và Stage-5 CA profiles) và `02_Demo_Upload_Inspect.ipynb` (xuất `>= 6` biểu đồ PNG gồm bảng Top-3, lưới Grad-CAM, Conveyor Stress Showcase `Blur 7px/11px` + `Glare 0.35`, Stage-5 CA directional profiles và `Batch Conveyor Stress Robustness Summary`) đều kết thúc với **`exit code: 0`**, không phát sinh `ModuleNotFoundError` hay `FileNotFoundError`.

### 5.4. Quy trình Kiểm thử Tái lập Dành cho Hội đồng / Người dùng Cuối

1. Tải về gói nộp gồm hai tệp `01_Train_Pipeline.ipynb`, `02_Demo_Upload_Inspect.ipynb` và ba tệp trọng số `checkpoints/*_seed42_best.pth`.
2. Mở một phiên Google Colab hoặc Kaggle Notebook hoàn toàn mới (kích hoạt GPU T4/P100 nếu có, không cần clone kho Git).
3. Tải lên `02_Demo_Upload_Inspect.ipynb`, đưa các file `.pth` cùng ảnh bề mặt thép bất kỳ (có thể kèm thư mục `<class_name>/*.png`) vào thư mục làm việc hoặc qua hộp tải file ở Bước 2, sau đó chọn **`Runtime -> Run All`** để quan sát ngay bảng Top-3, bản đồ nhiệt Grad-CAM, hồ sơ định hướng Stage-5 CA `a_h(y)/a_w(x)`, mô phỏng `Conveyor Stress` và độ trễ mili-giây.

---

## CHƯƠNG 6. KẾT LUẬN & HƯỚNG PHÁT TRIỂN

### 6.1. Tổng kết Đóng góp

Đồ án đã hoàn thành toàn diện mục tiêu xây dựng hệ thống phân loại 6 loại khuyết tật vi mô bề mặt thép cán nóng phục vụ kiểm tra chất lượng trên băng chuyền tốc độ cao:
1. **Xây dựng bộ dữ liệu đa nguồn sạch và biểu diễn miền chuyên biệt:** Mở rộng hợp lý từ `1,800` ảnh `NEU-DET` lên `2,850` ảnh gốc (`+58.3%`, bổ sung `700` ROI `Severstal` và `350` ảnh `X-SDD`) và `6,600` ảnh huấn luyện bằng `BORDER_REFLECT_101` với `0%` rò rỉ dữ liệu, nâng `Macro-F1` ngoài miền từ `26.42%` / `29.00%` lên `86.45%` (`Config C`) và **`87.50%`** (`Config D` với `3-Channel Feature Fusion`), đồng thời nâng `Blur Combined F1` trên Baseline lên `58.44%`.
2. **Đề xuất thành công kiến trúc `CA-MS-MobileNetV2` (Stage 4-6) và chuẩn hóa huấn luyện 80-epoch:** Giữ nguyên tính siêu nhẹ (`2.612M` tham số, `0.338G` FLOPs/MACs, `.pth` `10.25 MB`, `21.86 ms / 46.0 FPS` trên RTX 3050 — nhanh hơn `CBAM` `26.48 ms / 37.8 FPS`), đồng thời **dẫn đầu tuyệt đối** trên `Test_NEU_Clean` (**`99.45 +/- 0.28%`**), `Test_Enriched` (**`87.75 +/- 2.96%`**), `Test_Glare` (**`98.52 +/- 0.70%`**, tại `Amp 0.50` giữ `96.48%` so với `89.02%` của `CBAM`), `Blur Accuracy` (**`67.18 +/- 0.32%`**), `OvR ROC-AUC` (**`0.9534`**) và `OvR PR-AP` (**`0.8767`**), với độ lệch chuẩn trên `Test_Blur` thấp gấp 9 lần `CBAM` (`+/- 1.18%` vs `+/- 10.68%`).
3. **Thẩm định trung thực và đóng gói tái lập 100%:** Toàn bộ **`22` checkpoint 80-epoch**, **`5` bảng số liệu (`Tables 1-5`)**, **`12` biểu đồ IEEE `600 DPI` (PNG + vector PDF)** và **`2` Notebook tự chứa** đã vượt qua kiểm thử tự động, Clean-Room Execution và kiểm chứng thị giác độc lập.

### 6.2. Các Giới hạn Tồn tại Trung thực

Trên tinh thần khoa học khách quan, nhóm nhìn nhận thẳng thắn 4 giới hạn còn tồn tại của hệ thống hiện nay:
1. **Suy giảm của lớp `Crazing` dưới nhòe chuyển động mạnh (`7–15 px`):** Khi băng chuyền rung ngang mạnh (`11 px`, `15 px`), các vết nứt mạng nhện mảnh bị nhòe ngang hòa lẫn vào kết cấu vảy cán `rolled-in_scale`, làm F1 riêng lớp `crazing` trên `test_blur` tụt xuống `1.63%` (`CA-MS`), `0.55%` (Baseline) và `9.37%` (`CBAM`), đồng thời kéo độ lệch chuẩn ở mức cực đoan `Blur 15px` lên `+/- 8.98%`.
2. **Khoảng cách miền chéo trên `Test_Enriched` và đánh đổi của lớp `Scratches`:** Mặc dù `CA-MS-MobileNetV2` đứng đầu bảng trên `Test_Enriched` (`87.75 +/- 2.96%`), điểm ngoài miền vẫn còn khoảng cách `~11.7 pp` so với `Test_NEU_Clean` (`99.45%`), và riêng lớp `Scratches` ngoài miền của `CA-MS` (`73.73 +/- 7.51%`) thấp hơn Baseline (`77.32 +/- 2.82%`) do tỷ lệ nguồn `NEU : Severstal : X-SDD` trong tập train chưa cân bằng tuyệt đối (`4,168 : 1,622 : 810`).
3. **Độ trễ thực thi trên CPU biên thuần:** Dù FLOPs chỉ tăng `+3.4%`, các thao tác chia tách kênh (`split/cat`) và gộp 1D nhiều nhánh của `CA-MS` làm độ trễ thực tế tăng từ `12.40 ms -> 21.86 ms` trên GPU và `39.65 ms -> 52.81 ms` trên CPU (`19.1 FPS`), chưa đạt ngưỡng `>= 30 FPS` nếu vận hành hoàn toàn trên CPU không có GPU/bộ tăng tốc.
4. **Giới hạn phân loại đơn nhãn (`Single-Label`):** Quy trình trích xuất `Severstal` loại bỏ các ảnh có nhiều loại khuyết tật xuất hiện chồng lấn trong cùng một khung cắt `224 x 224`, do đó mô hình hiện tại chưa xuất được đồng thời nhiều nhãn trên cùng một vùng ảnh phức hợp.

### 6.3. Hướng Phát triển Tiếp theo

1. **Huấn luyện thích ứng nhòe & Khử nhòe nhẹ (`Motion-Aware Training`):** Bổ sung tỷ lệ nhỏ ảnh `Motion Blur` có kiểm soát hoặc tầng tiền xử lý tăng cường sắc nét tần số cao có điều kiện để giải cứu nhận diện `crazing` khi băng chuyền rung mạnh.
2. **Tối ưu hóa triển khai biên (`TensorRT / ONNX / INT8 Quantization`):** Chuyển đổi mô hình sang `ONNX` và lượng tử hóa `INT8` (Post-Training Quantization hoặc Quantization-Aware Training) kết hợp gộp nhân tử (`Operator Fusion`) để đưa tốc độ CPU/thiết bị nhúng (`NVIDIA Jetson Orin Nano`, `Raspberry Pi 5`) vượt ngưỡng `35 - 50 FPS`.
3. **Cân bằng nguồn dữ liệu & Mở rộng đa nhãn (`Multi-Label / Detection`):** Áp dụng lấy mẫu cân bằng theo nguồn (`Source-Balanced Sampling`) hoặc `Domain Adversarial Training` để thu hẹp khoảng cách miền trên `Severstal` (đặc biệt lớp `scratches`), đồng thời phát triển đầu ra đa nhãn (`BCEWithLogitsLoss`) hoặc định vị khuyết tật cho ảnh tấm thép khổ lớn.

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
