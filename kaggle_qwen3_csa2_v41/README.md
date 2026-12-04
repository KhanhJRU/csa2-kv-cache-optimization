# CSA2 (Chuẩn DeepSeek-V4.1-Flash) trên Qwen3-0.6B-Base — Gói Nâng cấp Kaggle & Local Demo

Thư mục này phát triển nối tiếp trực tiếp từ nền tảng `../colab_qwen3_csa2/` (`Qwen/Qwen3-0.6B-Base`), bổ sung đầy đủ **ba chiều nén nhân tính** và các thành phần kiến trúc cốt lõi của bài báo **DeepSeek-V4.1-Flash** (`arXiv:2609.19969v1`, §2.3, §2.4.4, §4.2.1, Hình 3–5) cùng mã tham chiếu chính thức `deepseek-ai/DeepSeek-V4.1-Flash/inference/model.py`, đồng thời giữ **tương thích ngược 100%** với kết quả `C_all_m2` trước đó.

> **Bảo toàn mã gốc:** Thư mục `../colab_qwen3_csa2/` được giữ nguyên vẹn 100% để tránh xung đột Git. Mọi nâng cấp, gói chạy Kaggle Web UI (`GPU T4 × 2`) và báo cáo tổng hợp mới đều nằm độc lập tại `kaggle_qwen3_csa2_v41/`.

---

## 1. Cấu trúc Tệp trong `kaggle_qwen3_csa2_v41/`

| Tệp | Vai trò |
|---|---|
| [csa2/attention.py](csa2/attention.py) | Lõi `CSA2Attention`: 5 chế độ (`swa`, `full`, `reindex`, `reuse`, `native`), đa tỷ lệ nén $m_\ell$, `Compressor RMSNorm` (§2.4.4), đóng gói/giải lượng tử **FP4 E2M1 + scale E4M3/16 kênh** (288 B/mục 512 kênh, QAT STE), `Attention Sink` học được $s_h$, chọn khối phân cấp |
| [csa2/model.py](csa2/model.py) | Tích hợp `Qwen3ForCausalLM` (tương thích cả `transformers 4.51+` và `5.x`), preset `v41_hybrid` & `native_lora`, đối chứng đóng băng `lora_rank=0`, ghi đè `--no-hierarchy` khi đánh giá |
| [csa2/kv_budget.py](csa2/kv_budget.py) | Công thức giải tích dung lượng KV theo 3 chiều nén cho đa hệ số $m_\ell$, `FP8` và `FP4` (§2.4.4) |
| [csa2/data.py](csa2/data.py) | Đọc trực tiếp Parquet xác định (`SHA-256`) từ `FineWeb-Edu` (train/val), `WikiText-103` (test) và `PG-19` (test sách dài) |
| [csa2/needle.py](csa2/needle.py) | Sinh bài kiểm tra truy xuất ngữ cảnh dài `Passkey` và `Multi-key NIAH` (kiểu RULER) chính xác tới từng token |
| [train.py](train.py) | Huấn luyện 2 pha (Warm-up Indexer KL $\to$ Joint CE + $0.1\times$KL), hỗ trợ `--shared-data` chống xung đột đa GPU và chuẩn hóa cờ `--resume` |
| [evaluate.py](evaluate.py) | 5 bộ đo đồng nhất trên cùng 1 model nạp: `kv`, `quality` (`1024, 2048, 4096`), `needle`, `speed`, `routing`, hỗ trợ đối chứng `--no-hierarchy` |
| [report.py](report.py) | Tổng hợp tự động các tệp `eval_*.json` (kể cả `../colab_qwen3_csa2/runs/C_all_m2/eval_best.json`) thành bảng CSV và 9 biểu đồ PNG |
| [probe_memory.py](probe_memory.py), [infer.py](infer.py) | Đo VRAM đỉnh huấn luyện và chạy sinh văn bản trực tiếp (Greedy Decode) đo byte KV thực tế |
| [test_v41_upgrades.py](test_v41_upgrades.py) *(+ 3 bộ test gốc)* | 25 bài kiểm thử đơn vị kiểm chứng FP4 288-byte, tính nhân quả nghiêm ngặt, khớp cache lẻ, gradient QAT, `--resume` và tương thích ngược `C_all_m2` |
| [Kaggle_CSA2_Runner.ipynb](Kaggle_CSA2_Runner.ipynb) | Notebook điều phối huấn luyện & đánh giá song song trên **Kaggle Web UI (`GPU T4 × 2`)** |
| [HUONG_DAN_CHAY_KAGGLE_WEB.md](HUONG_DAN_CHAY_KAGGLE_WEB.md) | Hướng dẫn thao tác từng bước trên giao diện Web Kaggle (an toàn 100%, không dùng CLI tự động) |
| [Local_Demo_CSA2_V41.ipynb](Local_Demo_CSA2_V41.ipynb) | Notebook đọc kết quả, xuất biểu đồ và chạy demo sinh văn bản trực tiếp trên Laptop RTX 3050 (4 GB VRAM) |
| [KE_HOACH_NANG_CAP_V41.md](KE_HOACH_NANG_CAP_V41.md) | Tài liệu kế hoạch kỹ thuật, phân chia 4 Sprint và quy trình Agent Hậu kiểm 3 cổng |

---

## 2. Đối chiếu Kiến trúc với Bài báo `DeepSeek-V4.1-Flash` (`2609.19969v1.pdf`)

| Thành phần trong `2609.19969v1.pdf` | Cài đặt trong `kaggle_qwen3_csa2_v41` |
|---|---|
| **Bố cục bất đối xứng Encoder ($m=2$) – Decoder ($m=1$)** (§4.2.1 tr. 22, Hình 3 & 5) | `--layer-modes v41_hybrid`: 2 tầng đầu `swa` ($m=1$) + 12 tầng giữa `2 × [Full + 5 Reuse]` ($m=2$, không `Reindex`) + 14 tầng cuối `[Full + 3 Reuse] + [Reindex + 3 Reuse] + 2 × [Reindex + 2 Reuse]` ($m=1$). Chỉ duy nhất tầng `L14` (`Full` đầu Decoder) tạo **Shared Candidate Pool** cho 3 tầng `Reindex` (`L18, L22, L25`). |
| **Định dạng `FP4 Main KV Cache`** (§2.4.4 tr. 14) | `--kv-quant fp4`: Lượng tử hóa về 16 mức chuẩn **OCP E2M1** (`{0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6}`), đóng gói 2 số 4-bit vào 1 byte `uint8` kèm **1 byte scale `float8_e4m3fn` mỗi 16 kênh** (= **đúng 288 bytes** cho 1 mục 512 kênh); giải lượng tử trước phép nhân attention; QAT với Straight-Through Estimator khi train. Cửa sổ cục bộ SWA giữ nguyên FP16. |
| **Chuẩn hóa `RMSNorm` trong `Compressor`** (§2.4.4 tr. 14 & `inference/model.py`) | `--compressor-norm`: Đặt `nn.RMSNorm(width)` chuẩn đơn vị ngay sau phép gộp cổng softmax của `Compressor` để chặn chuẩn $L_2 \le \sqrt{512} \approx 22.6$ trước khi lượng tử hóa khối và chiếu `index_k`. |
| **`Attention Sink` học được $s_h$** (`inference/model.py`) | `--learnable-sink`: Vector tham số $s_h \in \mathbb{R}^{H_q}$ ở mẫu số Softmax $\exp(s_h) + \sum_{a \in \mathcal{A}_t} \exp(e_a)$. |
| **3 cầu nối thích nghi cho backbone GQA `Qwen3-0.6B-Base` có sẵn** | (1) Khởi tạo không gian tiềm ẩn `latent_dim=512` bằng phân rã SVD chung của $[W_K; W_V]$; (2) Warm-up Indexer bằng `KL(teacher ‖ indexer)` theo công thức DeepSeek-V3.2 (§2.2); (3) Kiểm tra minh bạch cả hai chế độ **Phương án A**: có LoRA Q/O kèm mẫu đối chứng `A_fair_lora` (`native_lora`) VÀ đóng băng cứng 100% trọng số Qwen3 với `D_v41_no_lora` (`--lora-rank 0`). |

---

## 3. Bảng Dung lượng KV Giải tích (`Qwen3-0.6B-Base`, FP16)

| Mã Cấu hình | Cờ cấu hình chính | Tầng sở hữu Global KV tương đương | Byte/token tiệm cận | Hệ số nén KV | KV @4K | KV @32K | Token tối đa trong 4 GiB |
|---|---|---:|---:|---:|---:|---:|---:|
| **`Qwen3 gốc` / `A_fair_lora`** | `--layer-modes native_lora` | 28 tầng dense | 114,688 B | 1.0× | 448.0 MiB | 3,584.0 MiB | 37,449 |
| **`B_all_m1`** | `--layer-modes all --m 1` | $5 \times 1.0 = 5.0$ | 20,800 B | 5.5× | 95.3 MiB | 652.5 MiB | 205,826 |
| **`C_all_m2`** *(mốc cũ)* | `--layer-modes all --m 2` | $5 \times 0.5 = 2.5$ | 10,400 B | 11.0× | 54.7 MiB | 339.1 MiB | 411,555 |
| **`D_v41_hybrid` / `D_v41_no_lora`** | `--layer-modes v41_hybrid` | $2 \times 0.5 + 1 \times 1.0 = \mathbf{2.0}$ | **8,320 B** | **13.8×** | **46.6 MiB** | **274.1 MiB** | **514,462** |
| **`E_v41_3dim_fp8`** | `v41_hybrid --latent-dim 512 --kv-quant fp8` | $\mathbf{2.0}$ (Latent 512 FP8) | **1,184 B** | **96.9×** | **18.7 MiB** | **51.1 MiB** | **3,614,938** |
| **`F_v41_3dim_fp4`** | `v41_hybrid --latent-dim 512 --kv-quant fp4` | $\mathbf{2.0}$ (**Latent 512 FP4**) | **704 B** | **162.9×** | **16.8 MiB** | **36.1 MiB** | **6,079,669** |

---

## 4. Lệnh Chạy Nhanh trên Dòng lệnh

```powershell
# 1. Chạy toàn bộ 4 bộ kiểm thử đơn vị trên CPU
..\.venv\Scripts\python.exe smoke_test.py
..\.venv\Scripts\python.exe test_model_review.py
..\.venv\Scripts\python.exe test_new_features.py
..\.venv\Scripts\python.exe test_v41_upgrades.py

# 2. Tổng hợp toàn bộ báo cáo (gộp chung cả C_all_m2 cũ và các run mới từ Kaggle)
..\.venv\Scripts\python.exe report.py `
  --reports ..\colab_qwen3_csa2\runs\C_all_m2\eval_best.json runs\*\eval_best.json `
  --logs ..\colab_qwen3_csa2\runs\C_all_m2\train_log.jsonl runs\*\train_log.jsonl `
  --out results

# 3. Sinh văn bản thử nghiệm trực tiếp trên Laptop RTX 3050 (4 GB VRAM)
..\.venv\Scripts\python.exe infer.py --device cuda --dtype fp16 `
  --checkpoint runs\F_v41_3dim_fp4\best.pt `
  --prompt "The history of computer architecture demonstrates that memory bandwidth" `
  --max-new-tokens 48
```

