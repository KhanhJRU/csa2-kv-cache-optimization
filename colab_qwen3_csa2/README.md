# CSA2 trên Qwen3-0.6B-Base

Tải cả thư mục này lên **MyDrive**, mở [Colab_CSA2.ipynb](Colab_CSA2.ipynb), chọn GPU T4 rồi chạy lần lượt. Notebook kiểm tra tính đúng trên CPU, tính KV giải tích, dò VRAM, huấn luyện (có resume giữa các phiên), đánh giá theo các nhóm thước đo của DeepSeek-V4.1 và vẽ bảng, biểu đồ. Nếu đặt thư mục ở vị trí khác, sửa biến `PROJECT` ở ô đầu.

## Mã nguồn

| Tệp | Nội dung |
| --- | --- |
| [csa2/attention.py](csa2/attention.py) | Compressor, indexer, chọn khối ứng viên, bốn mode (SWA, Full, Reindex, Reuse), KV cache tăng dần, lưu global KV dạng FP8 |
| [csa2/model.py](csa2/model.py) | Tích hợp Qwen3, preset bố cục tầng, attention của teacher, LoRA Q/O, gradient checkpointing, checkpoint chỉ chứa adapter |
| [csa2/kv_budget.py](csa2/kv_budget.py) | Công thức dung lượng KV theo ba chiều nén, byte/token, số token tối đa trong một ngân sách bộ nhớ |
| [csa2/data.py](csa2/data.py) | Khối token từ FineWeb-Edu (train), WikiText-103 và PG-19 (eval), đọc trực tiếp file parquet |
| [csa2/needle.py](csa2/needle.py) | Prompt passkey và multi-key NIAH (kiểu RULER) dựng ở mức token |
| [train.py](train.py) | Warm-up indexer, sau đó học CE + KL; micro-batch, tích lũy gradient, LR cosine, log JSONL |
| [probe_memory.py](probe_memory.py) | Đo VRAM đỉnh cho từng cặp (micro_batch, seq_len) và đề xuất cặp lớn nhất vừa GPU |
| [evaluate.py](evaluate.py) | Năm nhóm đánh giá: kv, quality, needle, speed, routing |
| [report.py](report.py) | Gộp các JSON đánh giá thành CSV và biểu đồ PNG |
| [infer.py](infer.py) | Sinh tiếp văn bản với Qwen3 gốc hoặc Qwen3–CSA2 |
| [smoke_test.py](smoke_test.py), [test_model_review.py](test_model_review.py), [test_new_features.py](test_new_features.py) | Kiểm tra trên Qwen3 thu nhỏ bằng CPU |

## Đối chiếu với DeepSeek

| Mã DeepSeek-V4.1-Flash | Cách áp dụng vào Qwen3 |
| --- | --- |
| Hai tầng đầu chỉ SWA | Mode `swa`: chỉ cửa sổ 128 token, không sở hữu global KV. Preset `all` đặt tầng 0–1 ở mode này. |
| Compressor | Nhóm m token liên tiếp, softmax qua m token riêng cho từng kênh và gộp trước RoPE. Nhận đủ m token mới ghi mục. Vị trí đại diện là token đầu nhóm. |
| Indexer | Full chiếu biểu diễn đã gộp trước RoPE thành indexer K, chuẩn hóa và áp RoPE. Full và Reindex có query bottleneck và trọng số head riêng. Mỗi điểm là tổng có trọng số của tích Q–K đã qua ReLU. |
| select_candidate_blocks | Full lấy điểm lớn nhất trong từng khối, chọn các khối điểm cao và giữ khối chứa mục khả kiến mới nhất. Reindex gather indexer K trong các khối trước khi tính tích Q–K và chọn Top-K. |
| Attention và SharedAttentionRuntime | Full sở hữu cache global. Reindex đọc cùng KV nhưng chọn lại chỉ số. Reuse đọc KV và danh sách chỉ số mới nhất của query hiện tại. Mỗi tầng tạo Q và KV cục bộ riêng. |
| Main KV FP4 + scale theo khối, QAT | `--kv-fp8`: FP8 e4m3 + một scale FP32 cho mỗi 128 kênh; khi train dùng quantize–dequantize với straight-through gradient. PyTorch trên T4 không có kiểu FP4. |

[Mã inference DeepSeek-V4.1-Flash, commit 4dd75a8](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/4dd75a8b448d95ae8e284d5c5a1e4b8808bd583b/inference/model.py) · [Báo cáo V4.1, §2.2–2.3](https://arxiv.org/pdf/2609.19969#page=7) · [Indexer của DeepInfer](https://github.com/deepseek-ai/DeepInfer/blob/main/deepinfer/model_executor/models/v4_modules/index_attn.py)

Trong mã, **index_k** và **index_k_norm** tạo key chung từ biểu diễn trước RoPE. **index_q_down**, **index_q_norm**, **index_q** tạo query theo head từ hidden state của tầng chấm điểm. **index_weight** cho mỗi head một trọng số có dấu. Với query \(t\), mục \(j\), \(H_I\) head và chiều \(d_I\), hàm **_score** tính \(I_{tj}=\sum_h w_{th}\,\mathrm{ReLU}(q_{th}\cdot k_j)/\sqrt{H_I d_I}\). Hàm **_candidates** dùng \(\max_{j\in B_b} I^{\rm Full}_{tj}\) để xếp hạng khối \(B_b\). Hàm **_best** lấy Top-K trong miền tương ứng. Attention GQA sau đó tính logits riêng từ main Q và các KV đã đọc.

**Điều chỉnh cho Qwen.** Nhánh local giữ GQA, Q/K RMSNorm, RoPE và hai projection K/V của Qwen. Nhánh global chỉ cho chọn nhóm đã đi hẳn ra ngoài cửa sổ local; cửa sổ giữ thêm tối đa m − 1 token cho nhóm đang cắt qua biên. Với latent, Full phân rã SVD chung hai ma trận K/V trước KNorm lúc khởi tạo. Cache chỉ lưu latent (hoặc K/V đã xoay) và indexer K; RoPE của mục \(j\) được tính lại từ vị trí \(jm\) khi đọc, nên không tốn bảng cos/sin. Mỗi tầng dựng K/V cho các mục đã chọn, chuẩn hóa và xoay key theo Qwen. Bản này dùng toán tử PyTorch, giữ MLP dense của Qwen. CED, bounded replay và kernel hợp nhất thuộc hệ thống DeepSeek và không được mô phỏng.

## Ba chiều nén và dung lượng KV

Dung lượng cache của một yêu cầu \(N\) token là tầng dense còn lại + cửa sổ cục bộ + \(\sum_{\ell\in\text{Full}}\lfloor N/m\rfloor(b_{\rm main}+b_{\rm index})\). Bảng dưới tính bằng [csa2/kv_budget.py](csa2/kv_budget.py) cho FP16; `evaluate.py` đo lại bằng tổng byte tensor của cache và kiểm tra khớp công thức.

| Cấu hình | Byte/token | ×nén | KV @4K | KV @32K | Token tối đa trong 4 GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3 gốc | 114.688 | 1,0 | 448 MiB | 3.584 MiB | 37.449 |
| `last4` (thiết kế cũ) | 102.464 | 1,1 | 402 MiB | 3.204 MiB | 41.896 |
| `deep`, m=1 | 28.992 | 4,0 | 126 MiB | 919 MiB | 147.673 |
| `all`, m=2 | 10.400 | 11,0 | 55 MiB | 339 MiB | 411.555 |
| `all`, m=2, latent 512 | 2.720 | 42,2 | 25 MiB | 99 MiB | 1.573.592 |
| `all`, m=2, latent 512, FP8 | 1.480 | 77,5 | 20 MiB | 60 MiB | 2.892.008 |

Thiết kế cũ chỉ thay bốn tầng cuối, nên 24 tầng còn lại vẫn giữ cache dense và mức tiết kiệm bị chặn ở ~10%. Preset `deep` đưa 26 tầng vào CSA2 (5 Full, 8 Reindex, 13 Reuse); preset `all` thêm hai tầng đầu ở mode SWA như DeepSeek. Đây là các con số giải tích; chất lượng tương ứng phải đo bằng `evaluate.py`.

## Huấn luyện

Dùng Qwen3 gốc đóng băng làm teacher. Trung bình attention dense của teacher qua các head, cộng khối lượng theo nhóm m token và chuẩn hóa lại trên miền chấm điểm. 30 bước đầu tối ưu KL(teacher ‖ indexer). Giai đoạn sau tối ưu CE dự đoán token kế tiếp + 0,1 × KL. Chỉ cập nhật tham số mới: indexer, LoRA Q/O của mọi tầng đã đổi, pooling, latent. Recipe này thích nghi cách warm-up của V3.2 với routing của V4.1. [DeepSeek-V3.2, §2.2, phương trình 3–4](https://arxiv.org/pdf/2512.02556#page=4)

**Bộ nhớ.** Mỗi tầng đã đổi và mỗi chunk attention được tính lại khi backward (gradient checkpointing), nên bộ nhớ không còn tăng theo số tầng. Nhờ vậy có thể tăng `micro_batch × seq_len`; `probe_memory.py` đo VRAM thật và chọn cặp lớn nhất dưới 85% GPU. Một bước cập nhật = `micro_batch × grad_accum` chuỗi. LR tăng tuyến tính rồi giảm cosine.

**Dữ liệu.** Mặc định huấn luyện trên [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) (shard đầu của sample-10BT, ~0,7 tỉ token), validation là các khối đầu được giữ riêng. Với 300 bước × 8 chuỗi × 2048 token, mô hình thấy ~4,9M token không lặp. `--dataset wikitext` dùng lại WikiText-103. Token đã mã hóa được lưu ở `data.pt` cạnh checkpoint để phiên sau không phải tải lại. Đặt `CSA2_DATA_DIR` nếu đã có sẵn bản sao parquet (cùng đường dẫn tương đối với repo Hugging Face).

- **initial.pt**: adapter lúc khởi tạo, để đo chất lượng trước huấn luyện.
- **latest.pt**: adapter, bước, optimizer, scaler, RNG, cấu hình và dấu vân tay dữ liệu. Dùng `--resume` để đi tiếp; `--steps` là tổng số bước.
- **best.pt**: adapter có CE validation thấp nhất.
- **train_log.jsonl**: CE, KL, LR, grad norm, token/s, VRAM đỉnh theo từng bước.

## Đánh giá

`evaluate.py` nạp một model: CSA2 bọc đúng trọng số Qwen3 gốc, nên hàng `native` và `csa2` dùng cùng checkpoint, dtype, token và GPU.

| Suite | Thước đo | Liên hệ với DeepSeek-V4.1 |
| --- | --- | --- |
| `kv` | Byte cache đo được và giải tích theo độ dài, byte/token, ×nén, VRAM đỉnh khi prefill | "890 byte/token", Hình 4 |
| `quality` | PPL, BPB, accuracy, KL(gốc‖CSA2), top-1 khớp, loss theo vị trí; WikiText-103 test và PG-19; tách vùng trong/ngoài cửa sổ cục bộ | BPB trên tập giữ lại, Hình 6 |
| `needle` | Passkey và multi-key NIAH theo độ dài × độ sâu | đánh giá ngữ cảnh dài |
| `speed` | Prefill ms, decode ms/token (median) theo độ dài | chi phí suy luận |
| `routing` | recall@K của lọc khối so với quét toàn miền, tỉ lệ tích Q–K phải tính, khối lượng attention teacher trong khối ứng viên và trong Top-K | §2.3.2, Hình 5 |

LongBench-V2 không được dùng: ngữ cảnh vượt 32K token của Qwen3-0.6B và một mô hình 0,6B Base cho kết quả gần ngẫu nhiên với câu hỏi trắc nghiệm, nên không phân biệt được các cấu hình. Bản cài đặt PyTorch thuần không có kernel hợp nhất; latency vì vậy có thể cao hơn Qwen gốc dù KV nhỏ hơn nhiều.

## Chạy bằng dòng lệnh

~~~bash
python -m pip install -r requirements.txt
python smoke_test.py && python test_model_review.py && python test_new_features.py
python probe_memory.py --layer-modes all --m 2 --latent-dim 512 --kv-fp8
python train.py --device cuda --out runs/C_all_m2 --layer-modes all --m 2 \
  --seq-len 2048 --micro-batch 2 --grad-accum 4 --steps 300 --max-minutes 170
python train.py --device cuda --out runs/C_all_m2 --resume --steps 300 --max-minutes 170
python evaluate.py --device cuda --checkpoint runs/C_all_m2/best.pt --output runs/C_all_m2/eval_best.json
python evaluate.py --device cuda --checkpoint runs/C_all_m2/initial.pt --label "C (trước train)" \
  --output runs/C_all_m2/eval_initial.json
python report.py --reports runs/*/eval_best.json --logs runs/*/train_log.jsonl --out results
python infer.py --device cuda --checkpoint runs/C_all_m2/best.pt \
  --prompt "The history of astronomy begins with" --max-new-tokens 32
~~~

| Thí nghiệm | Cờ thêm vào train.py |
| --- | --- |
| Thiết kế cũ, bốn tầng cuối | `--layer-modes last4` |
| Chỉ nén theo tầng | `--layer-modes deep` |
| Nén theo tầng (gồm SWA) và chuỗi | `--layer-modes all --m 2` |
| Cả ba chiều nén | `--layer-modes all --m 2 --latent-dim 512 --kv-fp8` |
| Bỏ lọc khối phân cấp | thêm `--no-hierarchy` |
| Pooling trung bình thay cho gate | thêm `--pooling mean` (cần m > 1) |

Giữ nguyên seed, số bước, độ dài và mẫu đánh giá khi so sánh các cấu hình; mỗi cấu hình dùng một thư mục `--out` riêng.
