# GÓI 04: Hệ thống Đánh giá, Giải thích Mô hình (XAI) & Đóng gói 2 Notebook Demo

[INFO] Đây là bản kế hoạch tự chứa dành riêng cho thành viên chọn **Gói 04**. Bạn là chủ sở hữu hệ thống kiểm định khoa học (`metrics.py`, `gradcam.py`, `plots.py`), chịu trách nhiệm đóng gói **2 file `.ipynb` tự chạy độc lập 100%** để nộp và demo trực tiếp, xuất **5 biểu đồ cốt lõi**, tổng hợp **Bảng 2 & Bảng 4**, viết **Chương 4, 5, 6** và biên tập bản báo cáo PDF hoàn chỉnh.

---

## 1. Hồ sơ Gói & Chân dung Phù hợp

- **Ai nên chọn gói này:** Thành viên mạnh về phân tích dữ liệu, trực quan hóa khoa học (`Matplotlib`, `Seaborn`, `scikit-learn`), thích làm việc với các công cụ giải thích mô hình (`Grad-CAM`, `t-SNE`), có kỹ năng đóng gói phần mềm sạch và tư duy tổng hợp viết báo cáo mạch lạc.
- **Mức sử dụng GPU Kaggle:** Thấp (~2 - 4 giờ cho chạy đánh giá tổng hợp và xuất `Grad-CAM`/`t-SNE`). **Cam kết cân bằng tải:** Do dư nhiều giờ GPU Kaggle (30 giờ/tuần), bạn sẵn sàng hỗ trợ chạy phụ 1-2 seeds hoặc biến thể Ablation cho Gói 02/03 nếu hai bạn ấy chạm giới hạn quota.
- **Nhịp độ công việc:** Tuần 1 khá nhẹ (dựng sẵn khung code đánh giá, script vẽ biểu đồ và sườn báo cáo trên file giả); **cao điểm dồn vào Ngày 10 - Ngày 14** khi gom checkpoint từ cả nhóm về tổng kết, đóng gói 2 Notebook và biên tập PDF.
- **Đầu ra cốt lõi:** **Bảng 2**, **Bảng 4** + **Hình 4, 5, 6, 7, 8** (300 DPI) + **2 file `.ipynb` tự chạy độc lập** (`01_Train_Pipeline.ipynb`, `02_Demo_Upload_Inspect.ipynb`) + **Chương 4, 5, 6 & Báo cáo PDF cuối kỳ**.

---

## 2. Phạm vi Sở hữu Mã nguồn & Nhánh Git

- **Nhánh Git làm việc:** `feat/eval-demo` (không sửa logic tiền xử lý hay kiến trúc mạng của Gói 01/02/03).
- **Danh sách tệp bạn sở hữu:**
  - `src/evaluation/metrics.py`: Hàm `evaluate_checkpoint(...)` đánh giá thống nhất trên cả 4 tập test (`test_neu_clean`, `test_enriched`, `test_blur`, `test_glare`), đo `Params`, `FLOPs` (`thop`), `Kích thước file (MB)` và `Latency (ms/image)` trên cả GPU & CPU.
  - `src/evaluation/gradcam.py`: Tạo bản đồ nhiệt **Grad-CAM** tại lớp tích chập cuối (`conv_last` trước GAP) để đối chiếu trực quan vùng chú ý của 3 mô hình trên cùng một ảnh khuyết tật.
  - `src/evaluation/plots.py`: Sinh tự động 5 biểu đồ kết quả chuẩn bài báo (300 DPI) và xuất vào `reports/`.
  - `notebooks/01_Train_Pipeline.ipynb`: Toàn bộ quy trình chuẩn bị dữ liệu, huấn luyện 3 mô hình và lưu `.pth` trong 1 file tự chứa.
  - `notebooks/02_Demo_Upload_Inspect.ipynb`: Notebook chuyên để **tải về và up lên lại** nhằm demo & kiểm tra chất lượng tức thì.

---

## 3. Đặc tả Kỹ thuật & Hợp đồng Input/Output Riêng của Gói 04

### 3.1. Chữ ký Hàm Đánh giá Chuẩn (`src/evaluation/metrics.py`)

```python
def evaluate_checkpoint(
    checkpoint_path: str,
    loaders: dict[str, DataLoader],
    device: str = "cuda",
) -> dict:
    """
    1. Tải dict checkpoint từ .pth theo schema thống nhất của Gói 02.
    2. Gọi build_model(ckpt["model_name"], **ckpt["model_kwargs"]) để dựng lại kiến trúc.
    3. Chạy suy luận trên mọi tập test trong loaders -> Accuracy, Macro-F1, Precision, Recall,
       Confusion Matrix, feature embeddings (1280-D trước Linear) cho t-SNE.
    4. Đo Params, FLOPs (thop.profile trên input (1, 3, 224, 224)) và Latency trung bình
       (warmup 20 lần + đo 200 lần với torch.cuda.synchronize() trên GPU và đo riêng trên CPU).
    """
```

### 3.2. Quy chuẩn Đóng gói 2 Notebook Độc lập 100% (Chống Lỗi Khi Demo)

Quy định môn học yêu cầu: *"kết quả đầu ra là bản báo cáo hoàn chỉnh + file huấn luyện mô hình hoàn chỉnh, sau đó sẽ tải về và up lên lại để có thể dễ dàng sử dụng demo, kiểm tra chất lượng"*. Để không bao giờ gặp lỗi `ModuleNotFoundError` hay thiếu file phụ khi giảng viên/nhóm upload lại lên Colab/Kaggle mới, 2 file `.ipynb` **BẮT BUỘC phải tự chứa hoàn toàn (Self-Contained)**:

1. **`notebooks/01_Train_Pipeline.ipynb` (File Huấn luyện Hoàn chỉnh):**
   - Cell 1: Cài đặt thư viện cần thiết (`thop`, `albumentations`/`opencv-python-headless` nếu thiếu) và cấu hình đường dẫn dữ liệu.
   - Cell 2-4: Nhúng trực tiếp mã nguồn sạch của Pipeline dữ liệu (Gói 01), 3 kiến trúc mô hình (Gói 02 + Gói 03) và Engine huấn luyện.
   - Cell 5-6: Chạy huấn luyện chọn lọc (hoặc cả 3 mô hình), vẽ đường cong hội tụ ngay trong notebook và lưu ra file `.pth` đúng schema chuẩn để tải về máy.

2. **`notebooks/02_Demo_Upload_Inspect.ipynb` (File Demo & Kiểm tra Chất lượng):**
   - Cell 1: Cài thư viện tối thiểu + định nghĩa đầy đủ 3 lớp kiến trúc mô hình + hàm tiền xử lý `fusion_3ch` (`[Gray | CLAHE | Bilateral+Sobel]`). **Tuyệt đối không `import` từ file `.py` bên ngoài.**
   - Cell 2: Widget / đường dẫn cho phép **Upload file `.pth`** (1 hoặc cả 3 file của Model 1, 2, 3) và **Upload ảnh khuyết tật bất kỳ** (hỗ trợ cả `ipywidgets` / `google.colab.files.upload()` lẫn chỉ định đường dẫn file trên Kaggle/Colab).
   - Cell 3 — **Đầu ra Bắt buộc trong 1 lần bấm chạy:**
     1. Dự đoán nhãn + **Bảng xác suất Top-3 lớp** trên ảnh vừa đưa vào.
     2. Hiển thị ảnh **Grad-CAM** đối chiếu cạnh nhau (nếu nạp đủ 3 file `.pth`, đặt 4 hình: `Ảnh gốc | MobileNetV2 | CBAM-MobileNetV2 | CA-MS-MobileNetV2`).
     3. Hiển thị **Thời gian suy luận thực tế (`ms/image` & `FPS` ước lượng)** của ảnh đó.
   - Cell 4 (Tùy chọn kiểm định hàng loạt): Nếu đưa vào thư mục/tập Test nén `.zip`, tự động tính lại `Accuracy`, `Macro-F1` và vẽ `Confusion Matrix` ngay trên màn hình để kiểm chứng chất lượng trọng số `.pth`.

---

## 4. Thực nghiệm, Bảng Số liệu & 5 Biểu đồ Phải Nộp

### 4.1. Hai Bảng Tổng hợp Số liệu Chính thức
- **Bảng 2 — So sánh Chính thức Chuỗi 3 Mô hình (tổng hợp 9 checkpoints từ Gói 02 & Gói 03):**
  - Tính `Mean +/- Std` qua 3 random seeds (`42, 123, 2026`) cho: `Accuracy (%)`, `Macro-F1 (%)`, `Precision (%)`, `Recall (%)` trên `test_neu_clean` và `test_enriched`; kèm các cột hiệu năng phần cứng: `Params (M)`, `FLOPs (G)`, `Dung lượng (.pth MB)`, `Latency GPU (ms)`, `Latency CPU (ms)`.
- **Bảng 4 — Kiểm thử Độ bền Băng chuyền (`Conveyor Stress Test`):**
  - Chạy đánh giá cả 3 mô hình (trung bình 3 seeds) trên `test_neu_clean`, `test_blur` (Motion Blur mức vừa/nặng) và `test_glare` (lóa sáng phản quang), tính **Độ sụt giảm Hiệu năng (`Delta F1`)** để chứng minh `CA-MS-MobileNetV2` bền vững nhất trong môi trường nhà máy.

### 4.2. Năm Biểu đồ Cốt lõi (300 DPI lưu tại `reports/`)
1. **Hình 4 — Đường cong Hội tụ Huấn luyện (`Training & Validation Loss/Macro-F1`):** Vẽ từ 9 file JSON log trên cùng hệ trục tọa độ (đường trung bình + dải bóng mờ `+/- Std`), so sánh tốc độ hội tụ và khoảng cách train-val của 3 mô hình.
2. **Hình 5 — Ma trận Nhầm lẫn Chuẩn hóa (`Normalized Confusion Matrix`):** Đặt cạnh nhau giữa **Model 1 (`MobileNetV2`)** và **Model 3 (`CA-MS-MobileNetV2`)**, làm nổi bật các cặp lỗi hay nhầm (`crazing` vs `rolled-in_scale`, `scratches` vs `inclusion`) đã giảm sai sót.
3. **Hình 6 — So sánh Trực quan `Grad-CAM` (`Visual Attention Comparison`):** Chọn 4 ảnh đại diện khó nhất (`scratches`, `crazing`, `pitted_surface`, `patches`), vẽ lưới 4 hàng x 4 cột `[Ảnh gốc | MobileNetV2 | CBAM-MobileNetV2 | CA-MS-MobileNetV2]` chứng minh `CA-MS` bám dọc toàn bộ thân vết xước dài thay vì chú ý lệch ra nền.
4. **Hình 7 — Biểu đồ Phân tách Cụm Đặc trưng `t-SNE` (Tầng 1280-D trước Classifier):** Đặt 2 hình cạnh nhau (Model 1 vs Model 3 trên cùng tập Test) thể hiện rõ biên phân tách 6 cụm màu trở nên gọn và tách biệt hơn.
5. **Hình 8 — Biểu đồ Đánh đổi Hiệu năng-Chi phí (`Accuracy vs FLOPs/Latency`) & Sụt giảm Stress Test:** Biểu đồ 2 panel khẳng định `CA-MS-MobileNetV2` nằm ở góc tối ưu ("Chính xác cao nhất - Chi phí tính toán nhẹ tương đương").

---

## 5. Đề cương Chi tiết Phần Báo cáo Phụ trách & Vai trò Tổng Biên tập

Bạn viết trọn vẹn **Chương 4 (Mục 4.1, 4.2, 4.4)**, **Chương 5**, **Chương 6** và chịu trách nhiệm ghép toàn bộ bài viết của TV1/TV2/TV3 thành bản PDF cuối cùng thống nhất văn phong và trích dẫn:
- **Chương 4 (Thực nghiệm & Phân tích Kết quả):**
  - *Mục 4.1:* Môi trường thực nghiệm (Kaggle T4 GPU, PyTorch version), định nghĩa công thức các chỉ số `Accuracy`, `Macro-F1`, `FLOPs`, `Latency` và đưa kết quả **Bảng 1** (do Gói 01 phân tích).
  - *Mục 4.2:* Kết quả đối chiếu 3 mô hình (**Bảng 2**), phân tích đường cong hội tụ (**Hình 4**), ma trận nhầm lẫn (**Hình 5**) và phân tích từng lớp lỗi nào cải thiện mạnh nhất.
  - *Mục 4.3:* (Nhận bài viết Ablation & **Bảng 3** từ Gói 03 ghép vào).
  - *Mục 4.4:* Khả năng giải thích của mô hình qua **Grad-CAM** (**Hình 6**), phân tách không gian đặc trưng **t-SNE** (**Hình 7**) và phân tích độ bền môi trường băng chuyền **Stress Test** (**Bảng 4**, **Hình 8**).
- **Chương 5 (Hệ thống Demo & Kiểm thử Chất lượng Tái lập):** Trình bày kiến trúc đóng gói 2 file `.ipynb` độc lập, quy trình tải về/up lại lên Colab/Kaggle trắng và ảnh chụp màn hình kết quả chạy Demo thực tế (Top-3 dự đoán, Grad-CAM, tốc độ `ms/ảnh`).
- **Chương 6 (Kết luận & Hướng Phát triển):** Tóm tắt giá trị đạt được so với mục tiêu ban đầu; nhìn nhận trung thực các hạn chế hiện tại (ví dụ: giới hạn với ảnh chứa nhiều khuyết tật đè lên nhau cần nâng cấp sang Object Detection/Segmentation, chưa lượng tử hóa INT8 trên mạch biên thực tế).

---

## 6. Lịch trình Cá nhân Ngày 1 -> Ngày 14 & Phối hợp Liên gói

| Mốc thời gian | Việc bạn cần làm | Phối hợp với Gói khác |
| :--- | :--- | :--- |
| **Ngày 1** | Tạo nhánh `feat/eval-demo`, chốt schema `.pth` với Gói 02 & Gói 03; tạo sẵn sườn báo cáo LaTeX hoặc Word chuẩn (kèm bảng Tài liệu Tham khảo IEEE). | Nhận link Kaggle Dataset từ Gói 01. |
| **Ngày 2 - Ngày 4** | Viết xong khung `metrics.py`, `gradcam.py`, `plots.py` và chạy thử bằng trọng số ngẫu nhiên từ `build_model()` của Gói 03 để bảo đảm không lỗi API. | Chạy kiểm tra đọc/ghi schema `.pth` với Gói 02 ở Gate 1. |
| **Ngày 5 - Ngày 9** | Dựng sẵn khung `01_Train_Pipeline.ipynb` và `02_Demo_Upload_Inspect.ipynb`; hỗ trợ Gói 02/03 chạy phụ 1-2 seeds nếu hai bạn đó thiếu quota GPU Kaggle. | Thu thập nháp Chương 1, 2, 3 từ Gói 01, 02, 03 ngay khi các bạn hoàn thành. |
| **Ngày 10 (Gate 3)** | Thu toàn bộ 9 file `.pth` + log JSON chính thức từ Gói 02/03; chạy `metrics.py` và `plots.py` xuất **Bảng 2, Bảng 4** và **Hình 4, 5, 6, 7, 8** (300 DPI). | Gửi lại bảng số liệu chuẩn cho Gói 01, 02, 03 kiểm tra chéo trước khi viết nhận xét. |
| **Ngày 11 - Ngày 12** | Nhúng code sạch hoàn chỉnh vào `01_Train_Pipeline.ipynb` và `02_Demo_Upload_Inspect.ipynb`; **nhờ Gói 02 & Gói 03 test chéo** bằng cách tải 2 file `.ipynb` + `.pth` lên tài khoản Colab/Kaggle trắng bấm `Run All`. | Hoàn tất viết Chương 4, 5, 6 và ghép toàn bộ bản thảo báo cáo. |
| **Ngày 13 - Ngày 14 (Gate 4)** | Chỉnh sửa đồng bộ số liệu, cỡ chữ hình vẽ, mục lục, xuất `Bao_Cao_Do_An.pdf` và gói sản phẩm nộp. | Chủ trì điều phối buổi diễn tập Demo & hỏi đáp chéo Ngày 13. |

---

## 7. Checklist Nghiệm thu Cá nhân (`Default-FAIL`) & Câu hỏi Vấn đáp Riêng

### Checklist tự kiểm tra trước khi nộp bài
- `[ ] TASK-11 (Gate 3)`: Hoàn tất **Bảng 2** (Mean +/- Std 3 seeds), **Bảng 4** (Stress Test) và xuất đủ 5 file ảnh **Hình 4, 5, 6, 7, 8** đạt độ phân giải 300 DPI, chữ trên trục đọc rõ ràng.
- `[ ] TASK-12 (Gate 4)`: Cả `01_Train_Pipeline.ipynb` và `02_Demo_Upload_Inspect.ipynb` đã được ít nhất 2 thành viên khác tải về và upload lại trên phiên Kaggle/Colab trắng chạy thông suốt từ đầu đến cuối (`exit code: 0`), xuất đủ dự đoán, Grad-CAM và `ms/image` trong 1 lượt chạy.
- `[ ]` File `Bao_Cao_Do_An.pdf` đồng bộ 100% số liệu giữa phần chữ, bảng số liệu và biểu đồ.

### Câu hỏi Giảng viên Thường Hỏi Phần của Gói 04 (Chuẩn bị trước)
1. *"Làm sao đo được tốc độ suy luận `ms/image` và FLOPs một cách chính xác?"* -> Trình bày quy trình Warmup 20 lượt trước khi đo trung bình 200 lượt, dùng `torch.cuda.synchronize()` trên GPU để tránh sai số bất đồng bộ của CUDA kernel, và đo riêng trên CPU để phản ánh kịch bản thiết bị biên không có GPU.
2. *"Nhìn vào bản đồ nhiệt Grad-CAM (Hình 6), làm sao biết mô hình đề xuất thực sự học đúng đặc trưng lỗi chứ không học nhiễu nền?"* -> Chỉ ra sự khác biệt trên lớp `scratches` và `crazing`: `MobileNetV2` và `CBAM` thường tỏa vùng nhiệt rộng ra vùng kim loại sạch xung quanh hoặc chỉ chấm vào 1 điểm cục bộ, trong khi `CA-MS-MobileNetV2` tạo dải nhiệt hẹp bám sát dọc theo đường vết xước.
3. *"File `.pth` tải về và up lên môi trường mới có cần chỉnh sửa gì trong code để chạy được không?"* -> Không, vì toàn bộ cấu trúc tham số `model_kwargs`, `norm_mean`, `norm_std`, `input_mode` và `class_names` đã được đóng gói bên trong file `.pth` và code của các lớp mô hình đã tự chứa 100% trong `02_Demo_Upload_Inspect.ipynb`.
