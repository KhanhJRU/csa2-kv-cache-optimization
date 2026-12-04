# Kế hoạch Triển khai Nâng cấp CSA2 (Chuẩn DeepSeek-V4.1-Flash)

> **Đề tài:** Tối ưu KV Cache cho LLMs  
> **Bài báo tham chiếu duy nhất:** *DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression* (`arXiv:2609.19969v1`) & mã tham chiếu `deepseek-ai/DeepSeek-V4.1-Flash/inference/model.py`  
> **Nền tảng mã nguồn:** Phát triển nối tiếp trực tiếp trên `Project/colab_qwen3_csa2/` (`Qwen/Qwen3-0.6B-Base`)  
> **Hạ tầng thực thi:** Huấn luyện song song trên **Kaggle Web UI (`GPU T4 × 2` = 30 GB VRAM)** · Kiểm thử & Demo trực tiếp trên **Laptop RTX 3050 (4 GB VRAM)**

---

## 1. Mục tiêu & Nguyên tắc Bất khả xâm phạm

1. **Kế thừa & Tương thích ngược 100%:** Toàn bộ nâng cấp được bổ sung dưới dạng tham số tùy chọn mới trong `colab_qwen3_csa2/csa2/`. Giữ nguyên kết quả `runs/C_all_m2` đã chạy; nạp lại `runs/C_all_m2/best.pt` phải khớp logits đến $10^{-6}$; toàn bộ 3 bộ unit test hiện có (`smoke_test.py`, `test_model_review.py`, `test_new_features.py`) phải tiếp tục `PASS 100%`.
2. **Tuân thủ nguyên lý bài báo `2609.19969v1.pdf` (0% công thức tự chế):** Mọi thay đổi thuật toán đều trích dẫn trực tiếp mục/trang từ bài báo gốc hoặc `inference/model.py` chính thức. Những phần đóng vai trò cầu nối thích nghi cho kiến trúc GQA có sẵn của Qwen3 (như phân rã hạng thấp SVD `[W_K; W_V]` và chưng cất KL + LoRA Q/O) được giữ minh bạch và tách rõ trong báo cáo.
3. **Công bằng học thuật tuyệt đối:** Mọi cấu hình dùng chung đúng 1 checkpoint gốc (`Qwen/Qwen3-0.6B-Base`), cùng tệp dữ liệu huấn luyện `data.pt` (khớp mã băm `SHA-256`), cùng `seed = 42`, cùng số bước cập nhật (`300 steps`), cùng kiểu số thực trên GPU T4 (`float16`), có mẫu đối chứng kiểm soát `Native + LoRA` (không nén KV).

---

## 2. Chi tiết 5 Hạng mục Nâng cấp Kỹ thuật

| # | Hạng mục nâng cấp | Tệp can thiệp | Tham chiếu `2609.19969v1.pdf` | Chi tiết kỹ thuật & Lợi ích |
|---|---|---|---|---|
| **1** | **Bố cục tầng bất đối xứng đa hệ số $m_\ell$ (`v41_hybrid`)** | `csa2/model.py`, `csa2/attention.py`, `csa2/kv_budget.py`, `report.py` | **§4.2.1 (tr. 22), Hình 3 (tr. 7), Hình 5 (tr. 11)** | Thêm `layer_m: tuple[int, ...] \| None = None`. Preset `v41_hybrid`: 2 tầng `swa` + 12 tầng đầu `m=2` (`2 × [Full + 5 Reuse]`) + 14 tầng sau `m=1` (`[Full + 3 Reuse] + [Reindex + 3 Reuse] + 2 × [Reindex + 2 Reuse]`). Toàn mạng chỉ có $2 \times 0.5 + 1 \times 1.0 = \mathbf{2.0}$ tầng tương đương sở hữu Global KV (**8,320 B/tok** ở FP16 — nhỏ hơn cả 10,400 B/tok của `C_all_m2`), đồng thời giữ nguyên độ phân giải `m=1` ở cả 14 tầng cuối để bảo toàn truy xuất chi tiết (Passkey/NIAH). |
| **2** | **Chuẩn hóa `RMSNorm` trong `Compressor`** | `csa2/attention.py`, `csa2/model.py` | **§2.4.4 (tr. 14)** & `Compressor` trong `inference/model.py` | Thêm cờ `compressor_norm: bool = False` (bật `True` cho các cấu hình nén 3 chiều có `Compressor` `latent_dim=512`). Đặt `nn.RMSNorm(width)` chuẩn (khởi tạo đơn vị $\mathbf{1}$, 0% công thức tự chế) ngay sau bước gộp cổng softmax để chặn chuẩn $L_2 \le \sqrt{512}$ trước khi lượng tử hóa khối `FP8`/`FP4` đúng y nguyên §2.4.4. |
| **3** | **Định dạng `FP4 Main KV Cache` (`E2M1` + scale `E4M3` / 16 kênh)** | `csa2/attention.py`, `csa2/kv_budget.py`, `train.py` | **§2.4.4 (tr. 14)** | Thêm `kv_quant: str = "none" \| "fp8" \| "fp4"` (tương thích ngược với `kv_fp8`). Với `"fp4"`: ánh xạ về tập 16 giá trị chuẩn E2M1 (`{0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6}`), đóng gói **2 số 4-bit vào 1 byte `uint8`** + **1 byte scale `float8_e4m3fn` mỗi 16 kênh** (= đúng **288 bytes** cho 1 mục 512 kênh), giải lượng tử trước attention; lúc train dùng Straight-Through Estimator (QAT). Giữ nguyên độ chính xác cao cho cửa sổ cục bộ SWA. |
| **4** | **Hạng tử `Attention Sink` học được $s_h$** | `csa2/attention.py`, `csa2/model.py` | `Attention` trong `inference/model.py` | Thêm cờ `learnable_sink: bool = False` (bật `True` cho cấu hình V4.1). Bổ sung tham số `attn_sink` $\in \mathbb{R}^{H_q}$ ở mẫu số Softmax: $\exp(s_h) + \sum_{a \in \mathcal{A}_t} \exp(e_a)$ (khởi tạo `-30.0` để bảo toàn tuyệt đối biểu diễn Token-0 dưới chuẩn QKNorm của Qwen3 và hấp thụ các sink head ngoài cửa sổ cục bộ). |
| **5** | **Tỷ lệ `Candidate Pool` chuẩn & Mẫu đối chứng `Native + LoRA`** | `csa2/model.py`, `train.py`, `evaluate.py` | **§4.2.1 (tr. 22)** & Đối chứng khoa học | Cho phép cấu hình `top_blocks = 64, block_size = 8` (512 vị trí ứng viên $\approx 12.5\%\text{–}25\%$ ngữ cảnh 2K–4K, khớp tỷ lệ `16,384 / 64K = 25%` của §4.2.1 khi $m=1$). Thêm chế độ `native_lora` (giữ nguyên Full Attention không nén KV, chỉ gắn LoRA Q/O bậc 8 train cùng 300 bước trên cùng `data.pt`). |

**Công thức dung lượng giải tích cập nhật trong `kv_budget.py`:**
$$M_{\text{global}}(N) = \sum_{\ell \in \mathcal{F}} \left\lfloor \frac{N}{m_\ell} \right\rfloor \left(b_{\text{main}}(\ell) + b_{\text{index}}(\ell)\right)$$
Với `F_v41_3dim_fp4` (`v41_hybrid`, `latent_dim=512`, `kv_quant="fp4"`, `index_dim=32` FP16): tốc độ tăng tiệm cận chỉ còn **$2.0 \times (288 + 64) = 704\text{ bytes/token}$** (**nén 162.9×** so với 114,688 B/tok của Qwen3 gốc).

---

## 3. Lưới Thí nghiệm Chuẩn hóa trên Kaggle (`GPU T4 × 2`)

Tất cả các cấu hình chạy trên cùng dữ liệu `FineWeb-Edu` (`300 steps × 8 sequences × 2048 tokens ≈ 4.9M tokens`, `warmup_steps = 30`, `seed = 42`), đánh giá trên `WikiText-103 test`, `PG-19 test` ở cả 3 mốc độ dài `1024, 2048, 4096` cùng `Passkey` & `Multi-key NIAH`:

| Mã Run | Cấu hình | Chiều nén bật | KV Bytes/tok (tiệm cận) | Hệ số nén | Mục đích khoa học |
|---|---|---|---:|---:|---|
| **`Native`** | Qwen3-0.6B-Base gốc | 0 chiều | 114,688 B | 1.0× | Mốc chuẩn ban đầu |
| **`A_fair_lora`** | Native + LoRA Q/O (300 bước) | 0 chiều (Control) | 114,688 B | 1.0× | **Đối chứng công bằng dữ liệu huấn luyện** |
| **`B_all_m1`** | Preset `all`, $m=1$, Sink | 1 chiều (Tầng) | 20,800 B | 5.5× | Đo tác động riêng của chia sẻ KV xuyên tầng |
| **`C_all_m2`** | *(Đã có sẵn của bạn cùng nhóm)* | 2 chiều (Đều $m=2$) | 10,400 B | 11.0× | Mốc trước nâng cấp (so sánh với `D_v41_hybrid`) |
| **`D_v41_hybrid`** | `v41_hybrid` ($m=2 \to m=1$) + Sink (`lora=8`) | 2 chiều (Chuẩn Hình 3) | **8,320 B** | **13.8×** | **Chứng minh bố cục Hình 3 V4.1 vừa nén sâu hơn vừa cứu Passkey** |
| **`D_v41_no_lora`** | `v41_hybrid` + Sink (**`lora=0` đóng băng 100% Qwen**) | 2 chiều (Không LoRA) | **8,320 B** | **13.8×** | **Phương án A: Đối chứng đóng băng cứng 100% trọng số Qwen3** |
| **`E_v41_3dim_fp8`** | `D_v41_hybrid` + `Latent 512` + `Compressor RMSNorm` + `FP8` | **Đủ 3 chiều (FP8)** | **1,184 B** | **96.9×** | Đo hiệu quả thêm chiều nén mục mức 8-bit |
| **`F_v41_3dim_fp4`** | `D_v41_hybrid` + `Latent 512` + `Compressor RMSNorm` + **`FP4 E2M1`** | **Đủ 3 chiều (Chuẩn §2.4.4)** | **704 B** | **162.9×** | **Cấu hình hoàn chỉnh nhất theo bài báo V4.1** |
| **`Ablations`** | Đánh giá `initial.pt` (trước train) & `--no-hierarchy` | Đối chứng thành phần | — | — | Tách biệt vai trò của huấn luyện & lọc khối phân cấp (§2.3.2) |

---

## 4. Phân chia 4 Sprint & Quy trình Agent Hậu kiểm 3 Cổng

### Sprint 1: Nâng cấp Lõi `csa2/` & Unit Tests (~2 giờ)
* **Công việc:**
  1. Cập nhật `csa2/attention.py`: bộ lượng tử `FP4 E2M1 + E4M3/16ch` (`_fp4_pack`, `_fp4_unpack`, `_fake_fp4`), `compressor_norm`, `learnable_sink`.
  2. Cập nhật `csa2/model.py`: hỗ trợ `layer_m`, preset `v41_hybrid`, chế độ `native_lora`, cờ CLI tương ứng trong `train.py`.
  3. Cập nhật `csa2/kv_budget.py` & `report.py`: tính giải tích chính xác cho đa giá trị $m_\ell$ và `FP4`.
  4. Viết bộ kiểm thử mới `test_v41_upgrades.py`.
* **🛡️ Cổng Hậu kiểm 1 (Agent Hậu kiểm độc lập thực thi trên máy cục bộ):**
  * [ ] `smoke_test.py`, `test_model_review.py`, `test_new_features.py` cũ **PASS 100%**.
  * [ ] Nạp lại `runs/C_all_m2/best.pt` của bạn cùng nhóm $\rightarrow$ sai số tối đa của logits = `0.0`.
  * [ ] Kiểm tra **Nhân quả nghiêm ngặt (Causality)**: thay đổi token tương lai không làm thay đổi logits quá khứ ($< 10^{-6}$) ở mọi cấu hình mới (`v41_hybrid`, `fp4`, `learnable_sink`).
  * [ ] Kiểm tra **Khớp Cache**: chạy cả chuỗi vs prefill + decode từng token lẻ khớp nhau.
  * [ ] Kiểm tra **Khớp Dung lượng Byte thật**: `cache_bytes(cache)` đo trên bộ nhớ thật khớp công thức giải tích của `kv_budget.py` (mỗi mục FP4 rộng 512 kênh tốn đúng 288 bytes).

### Sprint 2: Đóng gói Gói Chạy Kaggle Web UI & Hướng dẫn Thao tác (~1 giờ)
* **Công việc:**
  1. Cập nhật `evaluate.py` hỗ trợ cờ `--no-hierarchy` lúc đánh giá và đo `quality` ở đủ các mốc `1024, 2048, 4096`.
  2. Tạo Notebook điều phối **`Kaggle_CSA2_Runner.ipynb`** dành riêng cho `GPU T4 × 2` (Bước 0 tải sẵn cache & `shared_data.pt` tuần tự chống xung đột file; Bước 1 chia tải song song `cuda:0` & `cuda:1` có lưu checkpoint mỗi 25 bước; Bước 2 tự chạy `evaluate.py` và nén file kết quả `.zip`).
  3. Đóng gói `csa2_kaggle_src.zip` (~100 KB) và viết `HUONG_DAN_CHAY_KAGGLE_WEB.md` chi tiết từng bước.
* **🛡️ Cổng Hậu kiểm 2 (Agent Hậu kiểm giả lập chạy thử trên Local GPU RTX 3050):**
  * [ ] Giải nén `csa2_kaggle_src.zip` ra thư mục tạm, chạy thử luồng lệnh của Notebook Kaggle với `--steps 2 --seq-len 256` cho tất cả cấu hình mới + `evaluate.py` + `report.py` để đảm bảo **0 lỗi cú pháp/đường dẫn/kiểu dữ liệu** trước khi upload lên Web Kaggle.

### Sprint 3: Huấn luyện & Đo đạc trên Giao diện Web Kaggle (~2 ca chạy ngầm × 3.5–4 giờ)
* **Công việc (An toàn 100% trên Web Kaggle, không dùng CLI tự động):**
  * **Ca chạy 1 (~3.5 – 4 giờ quota):** `cuda:0` chạy `A_fair_lora` + `B_all_m1` | `cuda:1` chạy `D_v41_hybrid`.
  * **Ca chạy 2 (~3.5 – 4 giờ quota):** `cuda:0` chạy `E_v41_3dim_fp8` | `cuda:1` chạy `F_v41_3dim_fp4` + đối chứng `--no-hierarchy`.
  * Tổng tiêu thụ dự kiến: **~8 – 9 giờ / 30 giờ hạn mức GPU miễn phí mỗi tuần** của Kaggle.

### Sprint 4: Tổng hợp Báo cáo, Biểu đồ & Từ điển Thông số Dễ hiểu (~1.5 giờ)
* **Công việc:**
  1. Giải nén kết quả Kaggle vào `colab_qwen3_csa2/runs/`, chạy `report.py` tổng hợp chung với `C_all_m2` sinh trọn bộ CSV và biểu đồ PNG.
  2. Viết tệp trung tâm **`colab_qwen3_csa2/TONG_HOP_DE_HIEU.md`** giải nghĩa trực quan từng thông số, giải mã từng cấu hình và chốt bảng xếp hạng tối ưu kèm các giới hạn trung thực.
  3. Cập nhật `Local_CSA2.ipynb` để chạy demo sinh văn bản trực tiếp (`infer.py`) ngay trên Laptop RTX 3050 (4 GB VRAM).
* **🛡️ Cổng Hậu kiểm 3 (Agent Kiểm toán Số liệu Cuối cùng):**
  * [ ] Đối chiếu tự động 100% con số trong CSV và `TONG_HOP_DE_HIEU.md` khớp hoàn toàn với tệp `eval_best.json` gốc (0% số gõ tay).
  * [ ] Kiểm tra mã băm `tokens_sha256` đồng nhất giữa tất cả cấu hình và chạy thử `infer.py` live trên Laptop 4GB.

