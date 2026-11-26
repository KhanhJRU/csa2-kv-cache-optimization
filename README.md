# CSA2-lite Demo: Tối ưu KV Cache cho LLMs

> **Đề tài:** Tối ưu KV Cache cho Large Language Models  
> **Bài báo gốc:** DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression (arXiv:2609.19969)  
> **Học phần:** Xử lý dữ liệu — TS. Đặng Thiên Bình  
> **Sinh viên:** Hồ Nguyễn Bảo Khanh — 23T_KHDL2  

## Tổng quan

Demo mô phỏng **CSA2** (Compressed Sparse Attention 2) pipeline từ bài báo DeepSeek-V4.1-Flash lên model **Qwen3-0.6B** ở bước inference (không huấn luyện lại). Đo trade-off giữa:

- **Bộ nhớ KV cache** — giảm qua nén chuỗi + cross-layer reuse
- **Thời gian** — prefill latency, decode ms/token
- **Chất lượng** — Perplexity, BPB, Passkey Retrieval
- **Trung thực** — Top-1 Agreement, KL Divergence so với baseline

## Kỹ thuật CSA2 được mô phỏng

| # | Thành phần | Mục paper | Mô tả |
|---|---|---|---|
| 1 | Nén chuỗi | §2.3 | m tokens → 1 mục KV (mean pooling) |
| 2 | Sparse Indexer | §2.3.2 | relu_sum scorer: I_j = (1/H_q) Σ ReLU(q·C_K/√d) |
| 3 | Top-K Selection | §2.3 | Chọn K mục quan trọng nhất |
| 4 | SWA | §2.3 | Giữ n_win=128 token gần nhất (thô) |
| 5 | Cross-Layer Reuse | §2.3.1 | Full / Reindex / Reuse modes |

## Cấu trúc

```
Project/
├── src/                    # Source code Python
│   ├── csa2_lite.py        # CSA2 core: compress, scorer, top-k, attention
│   ├── cross_layer_reuse.py # Cross-layer KV sharing logic
│   ├── attention_hook.py   # Monkeypatch Qwen3Attention
│   ├── data.py             # WikiText-103 + passkey data
│   ├── eval_ppl.py         # PPL + BPB
│   ├── eval_passkey.py     # Passkey accuracy
│   ├── eval_fidelity.py    # Top-1 Agreement, KL Divergence
│   ├── bench_speed.py      # Latency benchmarks
│   ├── kv_memory.py        # Theoretical KV memory formulas
│   └── model_info.py       # Model config analysis
├── notebooks/              # Jupyter notebooks
│   ├── 01_Setup_Baseline.ipynb
│   ├── 02_CSA2_Implementation.ipynb
│   ├── 03_Experiments.ipynb
│   └── 04_Results_Analysis.ipynb
├── configs/                # YAML configurations
│   ├── default.yaml
│   └── layer_modes.yaml
├── tests/                  # pytest
├── results/                # CSV, plots, env.json
└── kehoach.md              # Kế hoạch triển khai
```

## Thông số đo

| # | Metric | Nguồn tham chiếu |
|---|---|---|
| 1 | KV bytes/token | DeepSeek-V4.1 Fig 1b |
| 2 | Compression ratio | DeepSeek Abstract |
| 3 | Peak VRAM | PyTorch profiling |
| 4 | Perplexity (PPL) | H2O, SnapKV, StreamingLLM |
| 5 | BPB | DeepSeek Fig 6 |
| 6 | Passkey Accuracy | StreamingLLM, SnapKV |
| 7 | Top-1 Agreement | PyramidKV, H2O |
| 8 | KL Divergence | H2O, PyramidKV |
| 9 | Prefill latency | Standard |
| 10 | Decode ms/token | Standard |

## Giới hạn

1. Qwen3 dùng GQA, DeepSeek dùng MLA — kiến trúc khác
2. Qwen3 decoder-only, DeepSeek có CED
3. Qwen3 không train với CSA2 — chất lượng giảm là DỰ KIẾN
4. Nén bằng mean, bài gốc có learned compression weights
5. Không có FP4, Engram, DSpark, Bounded Replay

## Môi trường

- **GPU:** NVIDIA GeForce RTX 3050 Laptop (4GB VRAM)
- **Model:** Qwen3-0.6B (BF16)
- **Python:** 3.10.11
- **PyTorch:** 2.6.0+cu124

## Setup

```bash
# Tạo venv (đã có sẵn trên C:)
python -m venv C:\Users\Admin\csa2-qwen3\.venv
pip install -r requirements.txt

# Tải model
python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-0.6B', local_dir='models/Qwen3-0.6B')"

# Chạy tests
python -m pytest tests/ -v

# Chạy baseline
python src/run_baseline.py

# Chạy experiments
python src/run_experiments.py
```

