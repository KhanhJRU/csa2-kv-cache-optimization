# Hướng dẫn Chạy Huấn luyện & Đánh giá trên Giao diện Web Kaggle (`GPU T4 × 2`)

> **Cam kết an toàn tài khoản 100%:** Toàn bộ quy trình dưới đây thao tác **trực tiếp bằng chuột trên trình duyệt Web chính thống của Kaggle** (`https://www.kaggle.com`), **tuyệt đối không dùng API hay CLI tự động**, đảm bảo an toàn tuyệt đối cho tài khoản Kaggle mới của bạn.

---

## Bước 1 — Bật xác minh số điện thoại để mở khóa GPU miễn phí 30 giờ/tuần *(Chỉ làm 1 lần duy nhất)*

1. Mở trình duyệt vào `https://www.kaggle.com`, bấm vào ảnh đại diện góc trên bên phải $\to$ chọn **Settings**.
2. Kéo xuống mục **Phone Verification**:
   * Nếu đã hiện chữ **Phone Verified** màu xanh $\to$ chuyển thẳng sang **Bước 2**.
   * Nếu chưa xác minh $\to$ nhập số điện thoại của bạn (bỏ số `0` ở đầu nếu đã có mã vùng `+84`) và nhập mã OTP gửi về điện thoại.
   * Ngay sau khi xác minh, Kaggle sẽ mở khóa **30 giờ GPU miễn phí mỗi tuần** và quyền bật **Internet** trong Notebook.

---

## Bước 2 — Tải gói mã nguồn `csa2_kaggle_src.zip` lên làm Dataset riêng tư *(Chỉ làm 1 lần duy nhất)*

1. Ở thanh bên trái trang chủ Kaggle, bấm nút **+ Create** $\to$ chọn **New Dataset**.
2. Kéo thả tệp nén mã nguồn tại máy bạn vào khung tải lên:
   * Đường dẫn tệp trên máy bạn: `D:\University_DUT\Semester7\Xu_ly_du_lieu\Project\kaggle_qwen3_csa2_v41\csa2_kaggle_src.zip` *(rất nhẹ, chỉ ~35 KB)*.
3. Đặt tên Dataset tùy ý, ví dụ: **`csa2-v41-src`** *(Notebook đã được lập trình tự động quét tìm `train.py` nên bạn đặt tên gì cũng chạy được, không lo sai đường dẫn)*.
4. Giữ chế độ mặc định **Private** (Riêng tư) $\to$ bấm nút **Create** ở góc dưới bên phải và đợi ~5 giây để Kaggle xử lý xong.

---

## Bước 3 — Nhập Notebook điều phối và Thiết lập `GPU T4 × 2`

1. Ở thanh bên trái Kaggle, bấm **+ Create** $\to$ chọn **New Notebook**.
2. Trên thanh menu trên cùng của Notebook vừa mở, bấm **File $\to$ Import Notebook**, sau đó chọn tệp:
   * `D:\University_DUT\Semester7\Xu_ly_du_lieu\Project\kaggle_qwen3_csa2_v41\Kaggle_CSA2_Runner.ipynb`
   * Bấm **Import**.
3. Mở bảng **Notebook options / Settings** ở cột bên phải màn hình và kiểm tra đủ **4 mục bắt buộc sau**:
   * **Input (Dữ liệu đầu vào):** Bấm **+ Add Input** $\to$ chọn thẻ **Your Work** $\to$ bấm dấu **+** cạnh Dataset `csa2-v41-src` bạn vừa tạo ở Bước 2.
   * **Accelerator (Bộ tăng tốc GPU):** Chọn đúng **`GPU T4 x2`** *(cấp phát 2 card NVIDIA T4 chạy song song = 30 GB VRAM)*.
   * **Internet:** Gạt công tắc sang **`On`** *(màu xanh, để tải trọng số `Qwen/Qwen3-0.6B-Base` và các tập dữ liệu chuẩn `FineWeb-Edu`, `WikiText-103`, `PG-19` từ Hugging Face)*.
   * **Persistence:** Để mặc định (`No persistence` đều được vì mọi tệp kết quả đã được đóng gói vào `.zip` cuối phiên).

---

## Bước 4 — Bấm chạy ngầm **Ca chạy 1 (`SESSION = 1`)** *(Tắt máy tính đi ngủ/đi học thoải mái!)*

1. Nhìn vào **Ô code đầu tiên** của Notebook, kiểm tra hai dòng:
   ```python
   SESSION = 1
   SMOKE_TEST = False
   ```
   *(Trong Ca 1, hai GPU T4 sẽ chạy song song 4 cấu hình: `D_v41_hybrid` & `D_v41_no_lora` trên `cuda:0` song song với `A_fair_lora` & `B_all_m1` trên `cuda:1`).*
2. **Quan trọng nhất — Cách chạy không sợ rớt mạng:**
   * **ĐỪNG** chỉ bấm nút `Run All` rồi để mở tab trình duyệt.
   * Hãy bấm nút **`Save Version`** ở góc trên bên phải màn hình $\to$ chọn **`Save & Run All (Commit)`** $\to$ bấm **Save**.
   * Khi đó Kaggle sẽ khởi chạy một máy chủ chạy ngầm độc lập trên đám mây (tối đa 12 giờ). **Bạn có thể đóng trình duyệt hoặc tắt hẳn laptop**, tiến trình trên Kaggle vẫn tiếp tục chạy cho tới khi xong!
3. **Khi Ca 1 báo hoàn tất** *(dự kiến sau ~5.5 – 6.5 giờ, bạn vào lại mục **Your Work $\to$ Notebooks** thấy Version 1 hiện dấu tích xanh **Succeeded**)*:
   * Bấm vào Version 1 $\to$ chọn thẻ **Data / Output** ở bên phải.
   * Bấm biểu tượng tải xuống cạnh tệp **`kaggle_csa2_session1_results.zip`** và lưu vào thư mục:
     `D:\University_DUT\Semester7\Xu_ly_du_lieu\Project\kaggle_qwen3_csa2_v41\`

---

## Bước 5 — Bấm chạy ngầm **Ca chạy 2 (`SESSION = 2`)**

1. Mở lại Notebook trên Kaggle (bấm nút **Edit**).
2. Tại **Ô code đầu tiên**, chỉ cần đổi **đúng 1 con số**:
   ```python
   SESSION = 2
   SMOKE_TEST = False
   ```
   *(Trong Ca 2, `cuda:0` chạy cấu hình nén 3 chiều `E_v41_3dim_fp8` (96.9×) song song với `cuda:1` chạy cấu hình chuẩn bài báo `F_v41_3dim_fp4` (162.9×) kèm bài đối chứng `--no-hierarchy`).*
3. Bấm **`Save Version` $\to$ `Save & Run All (Commit)` $\to$ `Save`** y hệt Bước 4.
4. **Khi Ca 2 hoàn tất** *(dự kiến ~4 – 4.5 giờ)*:
   * Vào thẻ **Output** của Version 2, tải tệp **`kaggle_csa2_session2_results.zip`** về đặt cùng thư mục:
     `D:\University_DUT\Semester7\Xu_ly_du_lieu\Project\kaggle_qwen3_csa2_v41\`

> **Tổng tiêu thụ hạn mức GPU dự kiến:** Ca 1 (~6 giờ) + Ca 2 (~4.3 giờ) $\approx$ **10 – 11 giờ / 30 giờ GPU miễn phí mỗi tuần** (vẫn còn dư gần 20 giờ hạn mức dự phòng!).

---

## Bước 6 — Nhắn lại cho mình sau khi tải xong 2 tệp `.zip`

Ngay khi bạn tải xong `kaggle_csa2_session1_results.zip` và `kaggle_csa2_session2_results.zip` bỏ vào thư mục `kaggle_qwen3_csa2_v41/`, chỉ cần nhắn mình **1 câu: *"Đã tải xong kết quả Kaggle"***. Mình sẽ lập tức thực thi **Sprint 4**:
1. Giải nén tự động vào `kaggle_qwen3_csa2_v41/runs/`, chạy `report.py` gộp chung cả `C_all_m2` cũ của bạn cùng nhóm và toàn bộ 6 cấu hình mới để sinh trọn bộ CSV + 9 biểu đồ PNG sắc nét.
2. Viết tệp trung tâm **`TONG_HOP_DE_HIEU.md`** (giải nghĩa bình dân mọi chỉ số, phân tích thắng/thua với bài báo `2609.19969v1.pdf`).
3. Chạy **Agent Hậu kiểm Cổng 3** đối khớp 100% số liệu tự động và chạy thử sinh văn bản trực tiếp (`Local_Demo_CSA2_V41.ipynb`) trên Laptop RTX 3050 của bạn!

