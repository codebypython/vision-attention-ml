# Đối chiếu EfficientNet-B0 và tích hợp ResNet-18

Đối chiếu ngày 12/12/2026 với file tải về `01_Train_EfficientNetB0_Kaggle_BaoCao.ipynb`, bao gồm `efficientnet_steel.py` trong ZIP base64 ở cell 5. Nội dung notebook được đọc như tài liệu tham khảo; không chạy code nhúng của bạn cùng nhóm.

## Kết quả đối chiếu

| Nội dung | Notebook EfficientNet-B0 thực tế | Repo Kiên trước thay đổi | ResNet-18 mới |
|---|---|---|---|
| Trainer | Pipeline độc lập nhúng trong notebook; không import trainer repo | `src/engine/trainer.py` | Dùng trainer repo |
| Scheduler | `set_epoch_lr()` đặt LR trực tiếp đầu epoch; `scaler.get_scale()` chỉ đếm optimizer update; không có update thì báo lỗi | LambdaLR warmup/cosine, chỉ `scheduler.step()` khi `_step_count` tăng | Giữ LambdaLR và công thức, đổi phát hiện update sang `get_scale()` |
| Rủi ro scheduler | Không phụ thuộc API nội bộ | Nếu AdamW không có `_step_count`, `getattr(..., 0)` luôn bằng 0: scheduler không tiến, LR mắc ở warmup ban đầu | Có test CPU LR 0.0005 → 0.001 và giả lập AMP overflow/growth |
| LR | 0.001, warmup 5, eta_min 0.00001; epoch 80 tiến gần eta_min, chưa chạm đúng eta_min | Cùng công thức dự kiến; YAML ghi CosineAnnealingLR nhưng code thực tế là LambdaLR | Cùng công thức dự kiến; nếu cả epoch bị AMP skip thì scheduler không tiến |
| Epoch/seed | 80 × [42, 123, 2026]; cell cấu hình giới hạn phiên 8 giờ nên có thể dừng sớm | YAML: 80 × [42, 123, 2026], early stopping=0 | Đọc YAML trực tiếp, 80 × 3, early stopping=0 |
| Optimizer | AdamW, weight_decay=0.0005 | YAML giống B0; fallback nếu không truyền config là 0.0001 | Dùng 0.0005 từ YAML |
| Input/loss | fusion_3ch, batch 32, smoothing 0.05, clip 2.0, AMP scale 1024 | Giống khi dùng đầy đủ YAML | Giống |
| Kiến trúc | torchvision EfficientNet-B0, weights=None, dropout 0.2, stochastic depth 0.2 | Ba MobileNetV2 | torchvision ResNet-18, weights=None, dropout 0.2 trước FC; không stochastic depth; embedding 512-D |
| Best checkpoint | Val Macro-F1; tolerance 1e-5, hòa chọn val loss thấp hơn | Giống | Giống |
| Stress cố định | Dựng trong bộ nhớ: blur 7/11 px, gộp 720 mẫu, glare amplitude 0.35/sigma 45/seed 42 | `generate_stress_sets()` ghi PNG/CSV; loader mặc định đọc blur gộp và glare | Dựng PNG/CSV nếu thiếu; đánh giá cả blur 7, 11, gộp và glare |
| Stress tăng dần | Blur [0,3,5,7,9,11,15], glare [0,.20,.35,.50] | Có helper, không tự chạy trong trainer | Notebook mới chạy stress cố định; chưa xuất đường suy giảm tăng dần |
| Kiểm tra dữ liệu | Audit canonical records/pixel hash; dựng augment theo manifest; không gọi CLI `--verify` | CLI kiểm SHA-256 byte, origin leakage, số ảnh, shape, stress, hình báo cáo | Giữ nguyên byte CSV, dựng augment/stress và gọi CLI `--verify` thật |
| Lưu lịch sử | CSV/JSON/Markdown từng epoch, best + last có optimizer/scaler/RNG để resume | Best checkpoint + history JSON cuối vòng train | Giữ best/history chuẩn repo; thêm metrics/summary/CM/Grad-CAM/t-SNE/HTML |
| HTML | **Không có bộ xuất HTML hoặc file `Bao_cao_EfficientNetB0.html` trong notebook được cung cấp** | Trainer không xuất HTML | Xuất `Bao_cao_ResNet18.html` tự chứa hình và form CSV đối chiếu B0 |

Fallback khác đáng chú ý: `trainer.run_experiment()` mặc định early stopping=15 nếu không truyền key, trong khi YAML đặt 0. Notebook mới luôn truyền toàn bộ YAML nên không mắc khác biệt này.

## Form báo cáo

Cell 18 của notebook B0 trình bày bằng IPython Markdown/DataFrame/Image, gồm sáu mục:

1. Cấu hình huấn luyện.
2. Mốc học và checkpoint theo validation.
3. Ma trận nhầm lẫn theo seed.
4. Chỉ số đánh giá.
5. Trực quan hóa.
6. Nhận xét và giới hạn.

HTML ResNet dùng cùng sáu mục, ảnh nhúng base64 để mở offline. `doi_chieu_EfficientNetB0.csv` để trống cột B0 cho kết quả thật; không suy đoán số liệu. Chưa thể khẳng định giao diện giống hệt một file HTML B0 chưa được cung cấp.

## Chạy Kaggle

Import `notebooks/01_Train_ResNet18_Kaggle_BaoCao.ipynb`, bật GPU và Run All. Thêm ZIP vào Input để tránh tải lại. Nếu có nhiều dataset, điền `DATA_PATH`. Notebook nhúng snapshot mã nguồn hiện tại nên không cần push nhánh hoặc clone repo. Internet cần khi tải release hoặc cài thư viện phụ trợ còn thiếu.

Kết quả nằm ở `/kaggle/working/resnet18_results/` và ZIP cùng tên. Best checkpoint tái tạo được qua `load_model_from_checkpoint()` của repo. Lịch sử train dùng [0,1]; metrics/summary dùng %. t-SNE lưu cả embedding gốc 512-D và tọa độ 2-D. Grad-CAM dùng nhãn thật làm mục tiêu, ghi dự đoán trên hình.

Notebook mới chưa hỗ trợ resume giữa epoch như pipeline riêng của B0. Cần phiên đủ dài cho toàn bộ quá trình; dùng Save Version để giữ output. Không coi smoke test là kết quả huấn luyện 80 epoch hoặc độ chính xác 100%.

Sau khi sửa mã nguồn nhúng, chạy `python scripts/build_resnet18_notebook.py` để cập nhật notebook. Smoke test kiểm tra từng file nhúng khớp với repo.

## Kết quả kiểm tra thực tế

- `tests/test_resnet18_smoke.py`: **8 passed**, 27.51 giây ở lượt cuối. Kiểm tra weights=None, logits 6 lớp, embedding 512-D, backward, cleanup hook Grad-CAM, AMP skip/growth, lịch LR CPU, checkpoint round-trip, metrics, ảnh/HTML và snapshot notebook.
- Hai test hồi quy factory trong `test_wave1_contracts.py`: **2 passed, 7 subtests passed**; ba model MobileNet cũ vẫn đạt kiểm tra shape/budget.
- Môi trường: Python 3.12, torch 2.15.0+cpu, torchvision 0.29.2+cpu. Bốn cảnh báo chỉ là deprecation `distutils` từ THOP.
- `nbformat.validate`: hợp lệ. `git diff --check`: không lỗi.
- Đã dùng ZIP thật trong Downloads, dựng lại 7.309 ảnh augment còn thiếu và stress test, chạy CLI `--verify`: **PASS**, 1.800 ảnh NEU gốc, **11.239 ảnh duy nhất**, **11 CSV khóa SHA-256**, **0 origin_id overlap**. Train augmented 6.600; val 342; clean 360; enriched 210; blur gộp 720; glare 360.
- ZIP khóa cả CSV stress nhưng không chứa chúng. Bộ chuẩn bị dựng chúng bằng đường dẫn tương đối và chọn LF/CRLF chỉ khi khớp hash gốc; không sửa lock để cho qua xác minh. Điều này cần thiết khi chạy Kaggle/Linux với release tạo trên Windows.
- Chưa chạy train GPU đủ 3 × 80 epoch. HTML trong kiểm thử dùng dữ liệu test tổng hợp; báo cáo khoa học và số liệu chính thức chỉ được xuất sau khi notebook chạy trên dữ liệu thật.
