# Kế hoạch triển khai: Demo CSA2-lite trên Qwen3-0.6B

> **Đề tài:** Tối ưu KV Cache cho LLMs  
> **Bài báo gốc:** DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression (arXiv:2609.19969)  
> **Học phần:** Xử lý dữ liệu — TS. Đặng Thiên Bình  
> **Ngày duyệt:** 2026-11-26  

---

## 0. Dung lượng ổ đĩa

| Ổ | Trống | Dùng cho |
|---|---|---|
| **D:** | **4.06 GB** | Source code, notebooks, results, configs (~0.2 GB) |
| **C:** | **36.37 GB** | venv + PyTorch CUDA (~5.5 GB), model (~1.6 GB), HF cache (~0.5 GB) |

**D: chỉ còn 4 GB — KHÔNG ĐỦ chứa venv + model (cần ~7.7 GB).**

**Giải pháp:** Đặt venv và model trên **C:** (còn 36 GB), chỉ để code + results trên D:.

### Phân bổ cụ thể

```
D:\University_DUT\Semester7\Xu_ly_du_lieu\Project\   (~0.2 GB trên D:)
├── src/                    # Code Python
├── notebooks/              # Jupyter notebooks
├── configs/                # YAML config
├── tests/                  # pytest
├── results/                # CSV, PNG, JSON
└── kehoach.md              # File này

C:\Users\Admin\csa2-qwen3\                            (~7.6 GB trên C:)
├── .venv\                  # Python venv + PyTorch CUDA (~5.5 GB)
└── models\Qwen3-0.6B\     # Trọng số model (~1.6 GB)
```

**Symlink để tiện dùng:**
```powershell
# Tạo symlink từ Project → C: (chạy PowerShell Admin)
New-Item -ItemType Junction -Path "D:\University_DUT\Semester7\Xu_ly_du_lieu\Project\.venv" -Target "C:\Users\Admin\csa2-qwen3\.venv"
New-Item -ItemType Junction -Path "D:\University_DUT\Semester7\Xu_ly_du_lieu\Project\models" -Target "C:\Users\Admin\csa2-qwen3\models"
```

**Xóa sạch khi xong:**
```powershell
Remove-Item -Recurse -Force "C:\Users\Admin\csa2-qwen3"
Remove-Item -Force "D:\...\Project\.venv"    # Chỉ xóa symlink
Remove-Item -Force "D:\...\Project\models"
```

---

## 1. Mục tiêu

Mô phỏng pipeline **CSA2** (Compressed Sparse Attention 2) từ bài báo DeepSeek-V4.1-Flash lên model **Qwen3-0.6B** ở bước **inference, không huấn luyện lại**. Đo trade-off:

1. **Bộ nhớ KV cache** (bytes/token, tỉ lệ nén)
2. **Thời gian** (prefill latency, decode ms/token)
3. **Chất lượng** (Perplexity, BPB, Passkey Retrieval)
4. **Trung thực** so với Qwen gốc (Top-1 Agreement, KL Divergence)

### Giới hạn (ghi rõ trong báo cáo)

| # | Giới hạn | Lý do |
|---|---|---|
| 1 | Qwen3 dùng GQA, DeepSeek dùng MLA | Kiến trúc attention khác — demo mô phỏng **kỹ thuật CSA2**, không tái tạo kiến trúc |
| 2 | Qwen3 decoder-only, DeepSeek có CED | CED cần encoder-decoder riêng |
| 3 | Qwen3 không train với CSA2 | Chất lượng giảm là DỰ KIẾN |
| 4 | Nén bằng mean, không có trọng số học | Bài gốc có learned compression weights |
| 5 | Dùng K, V riêng; bài gốc dùng latent chung | Khác cơ chế MLA |
| 6 | Không có FP4, Engram, DSpark, Bounded Replay | Kiến trúc/triển khai riêng DeepSeek |

---

## 2. Kỹ thuật CSA2 được mô phỏng (từ bài báo §2.3)

| # | Thành phần | Mục paper | Mô tả |
|---|---|---|---|
| 1 | **Nén chuỗi** | §2.3 | Mỗi m token liên tiếp → 1 mục KV (mean) |
| 2 | **Sparse Indexer** | §2.3 | Scorer relu_sum: I_j = (1/H_q) * Σ_h ReLU(q_h · C_K / √d) |
| 3 | **Top-K Selection** | §2.3 | Chọn K mục quan trọng nhất cho mỗi query |
| 4 | **SWA** | §2.3 | Giữ n_win=128 token gần nhất (thô, chưa nén) |
| 5 | **Cross-Layer Reuse** | §2.3.1 | 3 mode: Full / Reindex / Reuse |

---

## 3. Thông số đo (kiểm chứng từ papers)

| # | Thông số | Nguồn | Paper sử dụng |
|---|---|---|---|
| 1 | KV bytes/token | DeepSeek Abstract, Fig 1b | DeepSeek-V4.1 |
| 2 | Tỉ lệ nén | DeepSeek Abstract | DeepSeek-V4.1 |
| 3 | Peak VRAM | Chuẩn PyTorch | Mọi paper |
| 4 | Perplexity (PPL) | DeepSeek §4.3.2 | H2O, SnapKV, StreamingLLM, PyramidKV |
| 5 | BPB (Bits-per-byte) | DeepSeek §4.3.2, Fig 6 | DeepSeek-V4.1 |
| 6 | Passkey Accuracy | Chuẩn long-context | StreamingLLM, SnapKV, H2O |
| 7 | Top-1 Agreement | Chuẩn fidelity | PyramidKV, H2O |
| 8 | KL Divergence | Chuẩn thống kê | H2O, PyramidKV, RocketKV |
| 9 | Prefill latency | DeepSeek §3.2 | Mọi serving paper |
| 10 | Decode ms/token | DeepSeek §3.2 | Mọi serving paper |

---

## 4. Dataset

| Dataset | Nguồn | Cách tải | Mục đích |
|---|---|---|---|
| WikiText-103 (test) | HuggingFace | `datasets.load_dataset(...)` tự tải | PPL, BPB, Fidelity |
| Passkey | Tự sinh bằng code | Không tải | Passkey accuracy |

---

## 5. Cấu trúc folder

```
D:\University_DUT\Semester7\Xu_ly_du_lieu\Project\
├── kehoach.md                          # File này
├── README.md                           # Tổng quan dự án
├── requirements.txt                    # pip freeze
├── .venv -> C:\...\csa2-qwen3\.venv   # Symlink
├── models -> C:\...\csa2-qwen3\models # Symlink
├── configs/
│   ├── default.yaml                    # Tham số mặc định (m, K, n_win, seed)
│   └── layer_modes.yaml               # 28 layers: Full/Reindex/Reuse
├── src/
│   ├── __init__.py
│   ├── model_info.py                   # Đọc config, assert, bytes/token
│   ├── kv_memory.py                    # Công thức bộ nhớ lý thuyết
│   ├── csa2_lite.py                    # Nén chuỗi, scorer, Top-K, attention
│   ├── cross_layer_reuse.py            # 3 mode: Full/Reindex/Reuse
│   ├── attention_hook.py               # Monkeypatch Qwen3Attention
│   ├── data.py                         # WikiText-103, passkey
│   ├── eval_ppl.py                     # PPL + BPB
│   ├── eval_passkey.py                 # Passkey accuracy
│   ├── eval_fidelity.py                # Top-1 Agreement, KL
│   ├── bench_speed.py                  # Latency
│   └── run_experiments.py              # Chạy lưới thí nghiệm
├── notebooks/
│   ├── 01_Setup_Baseline.ipynb
│   ├── 02_CSA2_Implementation.ipynb
│   ├── 03_Experiments.ipynb
│   └── 04_Results_Analysis.ipynb
├── tests/
│   ├── test_compress.py
│   ├── test_causal.py
│   ├── test_coverage.py
│   ├── test_baseline_match.py
│   └── test_topk.py
└── results/
    ├── env.json
    ├── baseline.csv
    ├── experiments.csv
    └── plots/
```

---

## 6. Sprint chi tiết

### Sprint 0: Setup & Verify (~1-2 giờ)

| Task | Việc | Output | Xong? |
|---|---|---|---|
| 0.1 | Tạo folder Project, venv trên C:, symlink | `.venv/` hoạt động | ☐ |
| 0.2 | Cài PyTorch CUDA + thư viện, `pip freeze > requirements.txt` | `requirements.txt` | ☐ |
| 0.3 | Tải Qwen3-0.6B vào C:, symlink models | `models/Qwen3-0.6B/` | ☐ |
| 0.4 | `src/model_info.py`: đọc config, assert, bytes/token | File + test | ☐ |
| 0.5 | Sinh text thử với Qwen3 gốc | Log output | ☐ |
| 0.6 | Đọc `modeling_qwen3.py`, xác định cách hook | Ghi chú | ☐ |

**Hậu kiểm Sprint 0:**
- ☐ `torch.cuda.is_available()` = True
- ☐ GPU name = RTX 3050 Laptop
- ☐ Bytes/token = 114688 (112 KiB)
- ☐ Model sinh text hợp lệ
- ☐ transformers >= 4.51.0
- ☐ Mọi thứ trong venv

---

### Sprint 1: Baseline (~2-3 giờ)

| Task | Việc | Output | Xong? |
|---|---|---|---|
| 1.1 | `src/data.py`: tải WikiText-103, cắt đoạn | File + test | ☐ |
| 1.2 | `src/eval_ppl.py`: PPL + BPB, N ∈ {1024, 2048, 4096} | `results/baseline.csv` | ☐ |
| 1.3 | `src/data.py`: sinh passkey data | File + test | ☐ |
| 1.4 | `src/eval_passkey.py`: passkey accuracy | CSV | ☐ |
| 1.5 | `src/bench_speed.py`: prefill + decode latency | CSV | ☐ |
| 1.6 | Peak VRAM + `results/env.json` | JSON | ☐ |

**Hậu kiểm Sprint 1:**
- ☐ PPL hợp lý (Qwen3-0.6B: ~10-25 trên WikiText-103)
- ☐ Passkey accuracy baseline ghi nhận
- ☐ Latency có mean ± std
- ☐ `results/baseline.csv` không có NaN
- ☐ `results/env.json` đầy đủ

---

### Sprint 2: CSA2-lite Core (~4-6 giờ)

| Task | Việc | Output | Xong? |
|---|---|---|---|
| 2.1 | `src/csa2_lite.py`: nén chuỗi (m tokens → 1) | File | ☐ |
| 2.2 | `src/csa2_lite.py`: scorer relu_sum + random + recency | File | ☐ |
| 2.3 | `src/csa2_lite.py`: Top-K selection | File | ☐ |
| 2.4 | `src/csa2_lite.py`: attention trên selected + SWA | File | ☐ |
| 2.5 | `src/attention_hook.py`: monkeypatch Qwen3Attention | File | ☐ |
| 2.6 | Tests pytest: 6 test bắt buộc | `tests/` xanh | ☐ |

**Hậu kiểm Sprint 2 (NGHIÊM NGẶT):**
- ☐ Test nén: đúng kích thước, đúng mean; m=1 → C_K == K
- ☐ Test nhân quả: không index > t
- ☐ Test phủ kín: nén ∪ thô = [0, t]
- ☐ Test baseline match: full_custom ≈ full (sai lệch < 1e-4)
- ☐ Test Top-K: K >= n_groups → chọn hết
- ☐ Test tái lập: cùng seed → cùng output

---

### Sprint 3: Cross-Layer Reuse + Thí nghiệm (~4-6 giờ)

| Task | Việc | Output | Xong? |
|---|---|---|---|
| 3.1 | `src/cross_layer_reuse.py`: Full/Reindex/Reuse logic | File | ☐ |
| 3.2 | `configs/layer_modes.yaml`: phân bổ 28 layers | YAML | ☐ |
| 3.3 | `src/eval_fidelity.py`: Top-1 Agreement + KL | File | ☐ |
| 3.4 | `src/kv_memory.py`: công thức bộ nhớ lý thuyết | File | ☐ |
| 3.5 | Chạy ~15 cấu hình x 3 giá trị N | `results/experiments.csv` | ☐ |
| 3.6 | Đo fidelity cho cấu hình chính | CSV | ☐ |

**15 cấu hình thí nghiệm:**

| ID | m | K | n_win | scorer | cross-layer |
|---|---|---|---|---|---|
| full | — | — | — | — | — |
| full_custom | 1 | ∞ | ∞ | — | — |
| window_only | 1 | 0 | 128 | — | — |
| csa2_m2_K64 | 2 | 64 | 128 | relu_sum | — |
| csa2_m2_K128 | 2 | 128 | 128 | relu_sum | — |
| csa2_m2_K256 | 2 | 256 | 128 | relu_sum | — |
| csa2_m2_K128_rand | 2 | 128 | 128 | random | — |
| csa2_m2_K128_recency | 2 | 128 | 128 | recency | — |
| csa2_m4_K128 | 4 | 128 | 128 | relu_sum | — |
| xlayer_4full | 2 | 128 | 128 | relu_sum | 4F + 24Re |
| xlayer_7full | 2 | 128 | 128 | relu_sum | 7F + 21Re |
| xlayer_reindex | 2 | 128 | 128 | relu_sum | 4F + 4Ri + 20Re |

Mỗi cấu hình x N ∈ {1024, 2048, 4096}

**Hậu kiểm Sprint 3:**
- ☐ Reuse layer dùng đúng KV từ Full layer gần nhất
- ☐ Test Sprint 2 vẫn pass
- ☐ CSV không NaN, đủ cột
- ☐ relu_sum ≠ random (nếu giống → vẫn báo cáo)
- ☐ KV memory cross-layer < không cross-layer

---

### Sprint 4: Notebooks & Báo cáo (~3-4 giờ)

| Task | Việc | Output | Xong? |
|---|---|---|---|
| 4.1 | `01_Setup_Baseline.ipynb` | Notebook | ☐ |
| 4.2 | `02_CSA2_Implementation.ipynb` | Notebook | ☐ |
| 4.3 | `03_Experiments.ipynb` | Notebook | ☐ |
| 4.4 | `04_Results_Analysis.ipynb` — 7 biểu đồ | Notebook | ☐ |
| 4.5 | `results/SUMMARY.md` | Báo cáo | ☐ |

**7 biểu đồ bắt buộc:**
1. PPL vs KV Memory (scatter + line)
2. Decode latency vs N (line)
3. Passkey heatmap (baseline vs CSA2)
4. Scorer comparison (bar chart)
5. Cross-layer ablation (line)
6. Memory breakdown (pie chart)
7. Bảng tổng hợp toàn bộ metrics

**Hậu kiểm Sprint 4:**
- ☐ Mỗi notebook: Restart & Run All thành công
- ☐ Biểu đồ có title, label, legend, đơn vị
- ☐ Không số bịa — mọi số từ CSV
- ☐ SUMMARY.md có: kết quả, kết quả âm, giới hạn, env info

---

## 7. Quy trình hậu kiểm (Agent)

Sau mỗi Sprint:

```
1. Chạy pytest tests/ → phải xanh hết
2. Kiểm tra checklist từng mục
3. Nếu FAIL → fix → chạy lại
4. Nếu PASS → báo cáo → sang Sprint tiếp
```

**Nguyên tắc tuyệt đối:**
1. KHÔNG bịa số liệu — CSV từ lần chạy thật
2. KHÔNG so 890 bytes/token DeepSeek với kết quả demo
3. Cùng data, seed, GPU, dtype cho baseline và CSA2
4. Warmup 3 lần trước khi đo
5. Log nvidia-smi vào env.json
6. Kết quả xấu cũng phải báo cáo

---

## 8. Timeline

| Sprint | Ước tính | Tổng tích lũy |
|---|---|---|
| 0 — Setup | 1-2h | 2h |
| 1 — Baseline | 2-3h | 5h |
| 2 — CSA2 Core | 4-6h | 11h |
| 3 — Cross-Layer + Experiments | 4-6h | 17h |
| 4 — Notebooks + Report | 3-4h | 21h |
| **Tổng** | **~14-21 giờ** | |

