# Phân tích chuyên môn: ResNet-18 (Train from Scratch) trên bài toán phân loại khuyết tật bề mặt thép

## 1. Tổng quan cấu hình và kết quả đa miền (3 seeds: 42, 123, 2026)
ResNet-18 được huấn luyện từ đầu (`weights=None`) trên cùng pipeline chuẩn hóa của nhóm (`fusion_3ch`, 80 epochs, `AdamW` với `lr=0.001`, `weight_decay=0.0005`, `LambdaLR` 5-epoch warmup + cosine `eta_min=1e-5`, `label_smoothing=0.05`, `dropout=0.2`). Trên tập dữ liệu chuẩn hóa:
- **Val:** Macro-F1 = **96.97 ± 0.16%**
- **NEU_Clean:** Macro-F1 = **99.17 ± 0.55%**
- **Test_Glare:** Macro-F1 = **97.50 ± 1.55%**
- **Test_Enriched:** Macro-F1 = **85.63 ± 2.70%**
- **Motion Blur Combined:** Macro-F1 = **75.14 ± 1.38%** (trong đó **7px:** **80.86 ± 2.07%**, **11px:** **68.85 ± 3.16%**)

## 2. Cơ chế giúp ResNet-18 dẫn đầu dưới nhiễu Motion Blur
ResNet-18 đạt khả năng chống chịu Motion Blur tốt nhất nhóm (`75.14%` tổng hợp; `80.86%` ở 7px và `68.85%` ở 11px) nhờ 3 đặc điểm kiến trúc:
1. **Stem `7×7` (stride 2) + `3×3` MaxPool:** Trường tiếp nhận (receptive field) ngay ở tầng đầu đã lớn hơn đáng kể so với `conv 3×3` của các kiến trúc gọn nhẹ (MobileNetV2/EfficientNet-B0). Khi ảnh bị nhòe chuyển động theo phương ngang/chéo, bộ lọc `7×7` vẫn gom được ngữ cảnh lân cận đủ rộng để giữ lại cấu trúc biên thô và độ tương phản cục bộ của khuyết tật (`patches`, `scratches`, `inclusion` vẫn giữ F1 ~85–97% ngay cả ở 11px).
2. **Kết nối tắt (Residual Skip Connections):** Đường truyền đồng nhất `x + F(x)` cho phép đặc trưng tầng nông (cạnh, vết xước) đi thẳng qua các khối mà không bị suy hao hay khuếch đại nhiễu qua các tầng nén/mở kênh phức tạp.
3. **Dung lượng tham số lớn (`11.18M` params):** Không gian biểu diễn `512-D` rộng giúp mạng học được nhiều mẫu biên dự phòng khi tín hiệu cao tần bị suy giảm do blur.

## 3. Phân tích lỗi sụp `crazing = 0.0%` ở 11px và suy giảm ở `Test_Enriched`
- **Điểm gãy `crazing` ở Motion Blur 11px:** Ở mức 7px, `crazing` đã giảm mạnh recall (chỉ còn 6.67%–31.67% tùy seed, F1 12.50%–48.10%), và đến **11px thì sụp hoàn toàn về 0.0% ở cả 3 seeds**. Ma trận nhầm lẫn cho thấy hầu hết mẫu `crazing` bị dự đoán nhầm sang `rolled-in_scale` (ví dụ seed 42: 59/60 mẫu `crazing` ở 11px bị phân loại thành `rolled-in_scale`, 1 mẫu sang `pitted_surface`). Nguyên nhân bản chất là `crazing` đặc trưng bởi mạng lưới vết nứt mảnh, tần số không gian cao; dưới kernel motion blur 11px, các vết nứt mảnh bị hòa tan thành các dải vân mờ loang lổ có phân bố cường độ rất giống `rolled-in_scale`.
- **Hạn chế tổng quát hóa ở `Test_Enriched` (`85.63 ± 2.70%`):** So với EfficientNet-B0 (`89.93%`), ResNet-18 kém hơn khi sang miền `Test_Enriched`, đặc biệt ở hai lớp `scratches` (F1 65.85%–73.85% qua 3 seeds) và `pitted_surface` (70.18%–81.16%). Do không có cơ chế điều tiết kênh/không gian động (như SE hoặc Coordinate Attention) hay Stochastic Depth để chống overfitting trên 6,600 ảnh train từ đầu, dung lượng `11.18M` tham số dễ bám vào phân bố nền/độ sáng của NEU hơn là đặc trưng bất biến miền.

## 4. Đánh đổi tài nguyên triển khai
Điểm yếu lớn nhất của ResNet-18 là chi phí tính toán và lưu trữ: **11.18M tham số**, **1.824G MACs**, dung lượng checkpoint **42.72 MB** (trên CPU tốn **31.58 ms/ảnh**, trên GPU Tesla T4 đạt **3.36 ms/ảnh**). So với các mô hình nhẹ hướng biên (edge deployment), ResNet-18 nặng gấp nhiều lần về kích thước mô hình và MACs, phù hợp làm baseline đối chứng độ bền nhiễu hơn là triển khai trực tiếp trên thiết bị nhúng hạn chế bộ nhớ.
