# Cơ chế CSA2 và thiết kế thí nghiệm trên Qwen3

**Đề tài có thể bảo vệ trong một tuần** là đo ảnh hưởng của việc chia sẻ KV và tái sử dụng chỉ số giữa các tầng của Qwen3-0.6B-Base. Một nhóm bốn tầng đủ để trình diễn cả Full, Reindex, Reuse và bộ lập chỉ mục phân cấp. Nén chuỗi và nén mỗi mục KV là hai thí nghiệm mở rộng, có đối chứng riêng. Mọi con số cho Qwen dưới đây là thông số checkpoint, phép tính dung lượng hoặc ngân sách đề xuất. Kết quả trên GPU sẽ đến từ lần chạy mới.

## Ba thừa số của dung lượng KV

Xét một yêu cầu, đã xử lý $N$ token. Gọi $\mathcal F$ là tập tầng sở hữu KV toàn cục, $m_\ell$ là số token trên một mục, $b_\ell$ là số byte của một mục gồm main KV, indexer K và các scale thực sự lưu. Với các nhóm không chồng lấp, dung lượng dữ liệu toàn cục đã điền là

$$
M_{\rm global}(N)=\sum_{\ell\in\mathcal F}\left\lfloor N/m_\ell\right\rfloor b_\ell .
$$

Đây là phép đếm suy ra từ cấu trúc cache. Nén **theo mục** làm giảm $b_\ell$, nén **theo chuỗi** làm giảm số mục mỗi tầng, nén **theo tầng** làm giảm số tầng sở hữu. Để ra dung lượng thực thi còn phải cộng cache cửa sổ cục bộ của từng tầng, trạng thái nhóm chưa hoàn chỉnh, metadata và phần bộ nhớ cấp phát dư. Top-K quyết định số mục mà *một query* đọc. Các query sau có thể chọn mục khác, nên cache của tầng nguồn vẫn giữ các mục ngoài Top-K hiện tại. [DeepSeek-V4.1-Flash, §2.3 và Hình 4][v41]

### Từ hidden state đến một mục nén

Dùng vector hàng và chỉ số token bắt đầu từ 0. Trong MLA của DeepSeek-V2, từ hidden state $x_i\in\mathbb R^D$ ta có latent $c_i=x_iW_{\rm down}\in\mathbb R^r$. Các thành phần nội dung của K và V theo head có dạng $c_i W^K_{{\rm up},h}$ và $c_i W^V_{{\rm up},h}$. Một latent phục vụ nhiều head. MLA còn có thành phần key mang vị trí theo cơ chế decoupled RoPE. Đây là nguồn gốc của ý tưởng thu nhỏ mỗi mục. [DeepSeek-V2, §2.1.2][v2]

Với thành phần nội dung của MLA, tích vô hướng có thể chuyển phép chiếu key sang query. Phép chiếu value cũng có thể chuyển ra sau tổng có trọng số. Với query nội dung $q^C_h$ và trọng số attention $\beta_{hi}$, hai đẳng thức là

$$
q^C_h(c_iW^K_{{\rm up},h})^\top
  =\bigl(q^C_h(W^K_{{\rm up},h})^\top\bigr)c_i^\top,\qquad
\sum_i\beta_{hi}\,(c_iW^V_{{\rm up},h})
  =\left(\sum_i\beta_{hi}c_i\right)W^V_{{\rm up},h}.
$$

Chúng giải thích cách một kernel có thể đọc $c_i$ mà vẫn tính đóng góp riêng theo head. Nhánh vị trí được tính theo công thức RoPE tách riêng. [DeepSeek-V2, §2.1.2][v2]

Trong V4.1, ký hiệu $C$ ở phương trình (1) chỉ các mục KV chiếu từ trạng thái nguồn và $Z$ là trọng số dùng cho nén. Với decoder dùng CED, nguồn của KV toàn cục là đầu ra encoder. Để tránh lẫn một token với một nhóm đã gộp, dưới đây dùng $v_i$ cho phép chiếu của token và $c_j$ cho kết quả của nhóm. Mã `Compressor` cho phép viết lại phép tính với $G_j=\{jm,\ldots,jm+m-1\}$ như sau. [DeepSeek-V4.1, §2.2][ced] · [Compressor trong mã tham chiếu][model]

$$
v_i=x_iW_{KV},\quad g_i=x_iW_g,\qquad
\alpha_{i,a}=\frac{\exp g_{i,a}}{\sum_{u\in G_j}\exp g_{u,a}},\qquad
c_j=\operatorname{RMSNorm}\!\left(\sum_{i\in G_j}\alpha_i\odot v_i\right).
$$

$W_{KV},W_g\in\mathbb R^{D\times d_c}$. Softmax chạy **qua các token của cùng nhóm, riêng cho từng kênh** $a$. Với $m=1$, mã dùng trực tiếp RMSNorm của phép chiếu. Với $m>1$, nhóm cuối còn thiếu token được giữ để ghép ở bước sau. Ví dụ $v_0=(1,4),v_1=(3,0)$ và $g_0=(\ln 3,0),g_1=(0,\ln 3)$ cho kết quả trước RMSNorm là $(1.5,1)$. Compressor CSA đời trước có phần chồng lấp và embedding vị trí riêng cho các phần tử trong nhóm. [CSA trong báo cáo V4][v4] · [Compressor của V4][codev4] · [Compressor của V4.1][model]

### Từ main KV đến điểm của indexer

Đặt $x_t$ là đầu vào attention của **tầng đang chọn chỉ số**, $u_t=\operatorname{RMSNorm}(x_tW_{Qa})$ là bottleneck query. Gọi $R_p$ là phép xoay RoPE ở vị trí $p$ lên phần đuôi vector, $Q_I$ là phép giả lượng tử FP4 của indexer trong mã tham chiếu. Với $H_I$ head và độ rộng $d_I$ mỗi head, phép tính của `Indexer.forward` là

$$
k^I_j=Q_I\!\left(R_{jm}\operatorname{RMSNorm}(c_jW_{IK})\right),\qquad
q^I_{t,h}=Q_I\!\left(R_t(u_tW_{IQ})_h\right),
$$

$$
w_{t,h}=(x_tW_H)_h,\qquad
I_{t,j}=\frac{1}{\sqrt{d_I H_I}}\sum_{h=1}^{H_I}
w_{t,h}\,\operatorname{ReLU}\!\left(\langle q^I_{t,h},k^I_j\rangle\right).
$$

$W_{IK}$ ánh xạ $d_c\to d_I$, $W_{IQ}$ ánh xạ bottleneck query tới $H_I d_I$ chiều, $W_H$ ánh xạ $D\to H_I$. Với checkpoint phát hành, $D=5120$, $d_c=512$, bottleneck query rộng 1280, $H_I=32$, $d_I=128$, phần RoPE rộng 64. **Indexer K được tạo từ latent trước RoPE của nhánh main** rồi tự áp RoPE ở vị trí đầu nhóm $jm$. Trọng số các head phụ thuộc token và có thể mang dấu. Hàm `relu_sum` dùng Q/K attention của Qwen và lấy trung bình đều trong repo cũ vì thế là một scorer khác. [Indexer và Attention][model] · [Cấu hình phát hành][cfg] · [Lightning Indexer tiền nhiệm][v32]

### Full, Reindex và Reuse

| Tầng | Main KV và indexer K toàn cục | Quyết định chọn mục tại token $t$ |
|---|---|---|
| **Full** | Tạo cache nguồn, nối mục khi đủ nhóm | Dùng indexer Q của tầng để tính điểm và lấy Top-K mới |
| **Reindex** | Đọc cache của Full gần nhất | Dùng indexer Q và trọng số head riêng, chấm lại các key nguồn để lấy Top-K mới |
| **Reuse** | Đọc cùng cache nguồn | Dùng danh sách chỉ số của Full hoặc Reindex gần nhất đang trỏ vào cache đó |

Ở **cả ba** chế độ, tầng tự tạo main Q và KV cửa sổ cục bộ. Hai tầng Reuse đọc cùng KV và cùng chỉ số vẫn có thể cho đầu ra khác nhau vì có query và cửa sổ riêng. Các chỉ số thuộc **từng query**, nên cần gắn chúng với vị trí token, yêu cầu và nguồn KV khi triển khai. Cấu hình 40 tầng thực tế có hai tầng đầu chỉ dùng SWA. Đánh số từ 0, Full nằm ở 2, 8, 14 ($m=2$) và 20 ($m=1$). Reindex nằm ở 24, 28, 32, 36. Các tầng CSA2 còn lại là Reuse. [Hình 4][v41] · [Cấu hình các tầng][cfg]

Với query $t$, tập mục toàn cục khả kiến là $E_t=\{j:(j+1)m\le t+1\}$. Decoder Full đầu tiên tính $I^F$ trên $E_t$ và lấy Top-K riêng. Đồng thời, chia $E_t$ thành các khối $B_b$ và lập tập ứng viên

$$
a_{t,b}=\max_{j\in B_b\cap E_t}I^F_{t,j},\qquad
P_t=\bigcup_{b\in\operatorname{TopB}(a_t)}(B_b\cap E_t).
$$

Khối rỗng bị loại. Hàm `select_candidate_blocks` trong mã tham chiếu còn ưu tiên giữ khối chứa vị trí khả kiến mới nhất. Sau đó $S^R_t=\operatorname{TopK}_{j\in P_t}I^R_{t,j}$. Bản phát hành chọn tối đa 2.048 khối × 8 vị trí, rồi chọn tối đa 512 mục cho attention. Chi phí **chấm điểm** trên mỗi query của Full tỉ lệ với $|E_t|H_Id_I$, còn Reindex có thể giới hạn ở $|P_t|H_Id_I$. Reuse bỏ lượt chấm điểm. Còn chi phí chọn khối, Top-K, gather và main attention. [DeepSeek-V4.1, §2.3.2 và Hình 5][hier] · [Mã chọn khối][model]

**Ví dụ tính tay.** Xét decoder $m=1$, $t=5$, một head indexer 2 chiều, $w=1$, $K=1$, ba khối hai mục và ngân sách hai khối. Sáu indexer K sau biến đổi lần lượt là $(1,0), (0.6,0.8), (0,1), (-1,0), (0.8,0.6), (0,-1)$.

1. Full có $q_F=(1,0)$. Bỏ hệ số chung $1/\sqrt2$ khi xếp hạng, sáu điểm là $(1,0.6,0,0,0.8,0)$. Full đọc mục **0**. Max mỗi khối là $(1,0,0.8)$, nên $P_t=\{0,1,4,5\}$.
2. Reindex có $q_R=(0,1)$. Trên đúng bốn ứng viên này, điểm là $(0,0.8,0.6,0)$. Tầng đọc mục **1** dù cache toàn cục vẫn là cache của Full.
3. Reuse thừa kế mục **1**. Nếu Reindex được quét cả sáu mục, nó sẽ chọn **2** với điểm 1. Do đó recall@1 của việc giới hạn tập ứng viên bằng **0 ở query này**. Ví dụ đồng thời giải thích việc giảm số phép tính và khả năng bỏ lỡ mục quan trọng.

### Phép attention sau khi chọn mục

Gọi $\mathcal A_t$ là danh sách nối các mục SWA khả kiến với các mục global được chọn. Trong DeepSeek, cửa sổ dài 128 token và hai nhánh có thể đại diện cho các vị trí thời gian trùng nhau. Main KV toàn cục là latent đã áp RoPE và lượng tử ở nhánh main. Với main query $q_{t,h}$, vector cache $v_a$ dùng làm cả key lẫn value trong kernel, $d_c=512$ và attention sink học được $s_h$, đầu ra trước chiếu là

$$
e_a=\langle q_{t,h},v_a\rangle/\sqrt{d_c},\qquad
o_{t,h}=\frac{\sum_{a\in\mathcal A_t}\exp(e_a)v_a}
{\exp(s_h)+\sum_{a\in\mathcal A_t}\exp(e_a)} .
$$

Mã áp RoPE ngược lên phần đuôi của $o_{t,h}$ rồi chiếu đầu ra theo nhóm. Như vậy $I_{t,j}$ quyết định **đọc mục nào**, còn $e_a$ quyết định **mục đã đọc đóng góp bao nhiêu**. Bản tham chiếu thực hiện tích Q–K của indexer trên toàn miền rồi mask các vị trí ngoài $P_t$. Trong DeepInfer, đường chạy sparse truyền các khối ứng viên đến kernel. Hai cách có thể chọn cùng mục nhưng tốn thời gian khác nhau. [Attention][model] · [Kernel sparse attention][kernel] · [Indexer trong DeepInfer][deepinfer]

### Kiểm tra con số 890 byte

Một mục main rộng 512, đóng gói FP4 và thêm một scale 1 byte trên mỗi 16 kênh, dùng $256+32=288$ byte. Một indexer K rộng 128 dùng $64+4=68$ byte với scale theo nhóm 32 kênh. Bốn tầng nguồn cho mức tăng trung bình $(3/2+1)(288+68)=890$ **byte trên một token đầu vào** của cache global. Phép tính này giải thích số công bố ở cấp lưu trữ đóng gói. SWA, buffer và tác dụng của giả lượng tử trên tensor rộng hơn cần hạch toán riêng khi đo một chương trình. [Định dạng cache trong DeepInfer][layout] · [Cấu hình][cfg] · [Kết quả DeepSeek][abstract]

## Huấn luyện và các cơ chế hỗ trợ

| Câu hỏi | Bằng chứng từ DeepSeek và hệ quả cho thí nghiệm |
|---|---|
| Mạng học cách dùng KV chung khi nào? | V4.1 huấn luyện sparse attention từ đầu ở 64K, mở đến 1M tại mốc 34T trong tổng 45T token. Các tầng có cơ hội đồng thích nghi với biểu diễn chung. Với Qwen đã huấn luyện sẵn, khả năng query của tầng nhận đọc được KV của tầng nguồn là giả thuyết phải đo. [V4.1, §4.2.2][training] |
| Indexer học từ tín hiệu nào? | V3.2 mô tả warm-up với backbone đóng băng, cộng attention của teacher trên các head, chuẩn hóa qua vị trí rồi tối thiểu hóa KL từ phân phối này tới softmax điểm indexer. Giai đoạn sparse dùng mục tiêu căn chỉnh trên tập được chọn và tách gradient đầu vào indexer, backbone học bằng loss ngôn ngữ. V4.1 công bố lịch huấn luyện sparse riêng. Loss, hệ số và lịch chi tiết cho từng indexer V4.1 chưa được nêu đầy đủ để tái dựng recipe. [V3.2, phương trình 3–4][dsa-train] · [Mã inference V3.2][codev32] |
| Làm sao Reindex thích nghi với tập ứng viên? | V4.1 đưa giới hạn ứng viên vào post-training và áp cùng giới hạn lúc inference. Đích toán học cho Qwen là đo tổn thất do Full lọc mất mục mà Reindex cần, ngoài việc đo chất lượng của scorer. [V4.1, §2.3.2][hier] |
| Những tối ưu nào tác động đến dung lượng hoặc tốc độ? | FP4 cho main KV đi cùng quantization-aware training ở post-training, lượng tử sau RoPE. SWA giữ thông tin gần với FP8. CED lấy global KV decoder từ encoder, giúp giảm việc phải chạy decoder khi prefill. Bounded replay tái tạo trạng thái SWA gần nhất khi phục vụ ngữ cảnh đã cache. DeepSeek mô phỏng replay ở decoder trong post-training để mô hình thích nghi. Fused kernels và thực thi sparse giảm chi phí khi triển khai. [FP4][fp4] · [CED][ced] · [Triển khai][serving] · [Bounded replay][replay] |
| Thành phần nào nên chuyển vào bài tập? | Ưu tiên SWA cục bộ, ba mode, indexer có trọng số học được, cùng miền ứng viên ở train/inference và gather trước khi chấm lại. FP4, CED, DSpark (speculative decoding), Engram và single-pass mHC là các thay đổi riêng với yêu cầu phần cứng hoặc huấn luyện khác. SFT, RL và on-policy distillation trong §5 mô tả hậu huấn luyện của cả mô hình. Cho thí nghiệm một GPU, distillation có mục tiêu cụ thể là cách kiểm tra khả thi hơn. [Tổng quan kiến trúc][abstract] · [V4.1, §5.1][post] |

Khi trình bày bằng chứng về chất lượng, có thể dẫn **LongBench-V2 EM one-shot** của ba bản Base: V4-Flash 44,7, V4-Pro 51,5 và V4.1-Flash 45,2. Hình 6 so BPB trên tập giữ lại nội bộ. Đây là kết quả của những checkpoint khác nhau về dữ liệu và kiến trúc. Chúng hỗ trợ lựa chọn thước đo, còn tác động riêng của Reindex hoặc nén chuỗi trên Qwen cần các đối chứng cùng checkpoint. [Bảng 1 và Hình 6][evalpaper]

**CLA** nghiên cứu dùng chung KV giữa các tầng liền kề. **IndexCache** giữ chỉ số tìm kiếm từ tầng trước và có biến thể học từ phân phối attention của nhiều tầng nhận. **YOIO** dùng một indexer chia sẻ routing qua các tầng, còn **HySparse** lấy cả KV và lựa chọn token từ tầng full attention. **HISA** chấm đại diện khối trước rồi xét vị trí trong khối. Trong Hình 5 của CSA2, Full đã có điểm từng vị trí và dùng max để lập miền tìm kiếm cho các tầng sau. **YOCO** là tiền lệ cho việc dùng lại cache để tiết kiệm prefill. [CLA][cla] · [IndexCache và mã tác giả][indexcache] · [YOIO][yoio] · [HySparse][hysparse] · [HISA][hisa] · [Mã HISA][hisacode] · [Mã YOCO][yoco]

§3.1.2 cũng mô tả cách DeepSeek truyền KV và chỉ số giữa các pipeline stage khi huấn luyện phân tán, đồng bộ tham số và gộp gradient cho indexer dùng chung. Trong bản tham chiếu Hugging Face, vòng lặp `Transformer.forward` duyệt các block theo thứ tự thông thường. Số liệu tốc độ CED và bounded replay thuộc hệ thống triển khai nêu trong báo cáo. [Huấn luyện phân tán][infra] · [Mã tham chiếu][model] · [Hệ thống triển khai][serving]

## Chọn checkpoint và mức can thiệp vào Qwen

### Qwen3-0.6B-Base là mô hình chính

Ba checkpoint đều dùng GQA. Với batch 1 và K, V lưu FP16, cache đầy đủ cần $2L H_{KV}d_h\times 2$ byte trên một token. Bảng dùng kích thước checkpoint gần đúng và tính từ cấu hình mô hình.

| Checkpoint | Tầng / Q head / KV head / chiều mỗi head | Trọng số 16-bit xấp xỉ | KV tại 4.096 token |
|---|---|---:|---:|
| [Qwen2.5-0.5B][q25] | 24 / 14 / 2 / 64 | 0,92 GiB | 48 MiB |
| [Qwen3-0.6B-Base][q06] | 28 / 16 / 8 / 128 | 1,11 GiB | 448 MiB |
| [Qwen3-1.7B-Base][q17] | 28 / 16 / 8 / 128 | 3,20 GiB | 448 MiB |

Qwen3-0.6B-Base cho cùng quy mô KV với 1.7B ở cùng số token và để lại nhiều VRAM hơn cho activation, logits và huấn luyện. Cache gốc của nó là **112 KiB/token** ở batch 1. Checkpoint Base phù hợp với đánh giá tiếp nối văn bản bằng PPL. Qwen3 có RMSNorm riêng cho Q và K trước RoPE, nên việc chuyển nhánh global sang latent cần xử lý cả chuẩn hóa lẫn vị trí. [Cấu hình Qwen3-0.6B-Base][q06] · [Qwen3Attention trong Transformers][qattn]

### Thứ tự triển khai ba chiều

| Phạm vi | Can thiệp và điều kiện nghiệm thu |
|---|---|
| **Nén theo tầng** | Thử trên bốn tầng cuối theo thứ tự **Full → Reuse → Reindex → Reuse**, $m=1$. Giữ projection GQA của Qwen cho mỗi cửa sổ cục bộ. Full lưu global K/V và indexer K. Reindex giữ query indexer riêng và đọc key đã gather từ các khối ứng viên. Các lớp nhận giữ một tham chiếu tới cache nguồn, còn mỗi lớp tự sinh main query. Mở rộng số nhóm sau khi đã đo chất lượng và cache thật ở một nhóm. |
| **Nén theo chuỗi** | Nối vào đúng cache nguồn của mỗi nhóm. Thử $m=2$ với pooling học theo kênh trên các biểu diễn trước RoPE và lấy $m=1$ làm đối chứng. Ghi mục khi nhóm hoàn chỉnh, áp vị trí đại diện sau phép gộp, rồi so gated pooling với mean pooling trong cùng điều kiện. |
| **Nén theo mục** | Thử latent chung rộng $r=512$ rồi giảm xuống 256 nếu chất lượng cho phép. Khởi tạo $W_{\rm down}$ và hai phép chiếu $W^K_{\rm up},W^V_{\rm up}$ bằng phân rã hạng thấp chung của projection K/V hoặc dùng bước hiệu chỉnh theo activation. Chỉ lưu latent và indexer K ở tầng nguồn, chỉ dựng K/V cho các mục đã được chọn. Đo cả chi phí dựng lại K/V. [MHA2MLA][mha2mla] · [MLAfication cho QKNorm][mlafication] · [Mã chuyển đổi][mlacode] |

Nhánh latent dùng các tensor của Qwen. Nếu $[W_K\;W_V]\simeq W_{\rm down}[W^K_{\rm up}\;W^V_{\rm up}]$, mỗi token của tầng nguồn cho $c_i=x_iW_{\rm down}$. Sau khi gộp token và chọn mục, Qwen dựng key bằng $R_{jm}(\mathrm{KNorm}(c_j W^K_{\rm up}))$ và value bằng $c_jW^V_{\rm up}$, với phép tách KV heads của Qwen. Trình tự này cho phép kiểm tra nén theo mục trong giao diện GQA sẵn có. Việc bỏ KNorm, thay cách dùng RoPE hoặc hấp thụ các phép chiếu vào Q/O cần một thí nghiệm riêng. Phương án hạng thấp ở đây giữ hai phép dựng K/V và khác kiến trúc latent dùng chung trực tiếp trong kernel của DeepSeek. [Qwen3Attention][qattn] · [MHA2MLA][mha2mla] · [DeepSeek Attention][model]

Để kiểm tra đối chứng gần đúng Qwen gốc, thiết kế Qwen ban đầu phân miền KV thành cửa sổ cục bộ và lịch sử phía trước. Một nhóm global $m>1$ đi vào miền tìm kiếm khi **cả nhóm** đã rời cửa sổ, với tối đa $m-1$ token thô giữ thêm ở biên cho đến lúc đó. Khi $m=1$, mỗi tầng sở hữu KV của mình, không nén theo mục và chọn hết lịch sử, attention trên hai miền ghép lại phải khớp attention nhân quả gốc trong sai số số học. Điều kiện này kiểm tra cache mới ở cả prefill và decode. Chế độ SWA và global được phép chồng lấp của DeepSeek có thể được kiểm tra ở một cấu hình riêng. [DeepSeek Attention][model] · [Qwen3Attention][qattn]

**Kích cỡ thí nghiệm ban đầu.** Dùng $W=128$, $K=64$, bốn indexer head rộng 32, khối 8 mục và giữ tối đa 16 khối. Các tham số này là đề xuất cho Qwen. Phép thử phân cấp cần có nhiều hơn 128 mục hợp lệ ở Reindex, nếu ít hơn thì miền ứng viên bao phủ toàn bộ lịch sử. Ví dụ ở $N=4096$, $m=1$, thay một nhóm bốn tầng cuối chỉ có thể chạm tới phần KV của bốn tầng đó. Với FP16 và một indexer K rộng 32, dung lượng dữ liệu đã điền xấp xỉ **402 MiB** gồm 384 MiB của 24 tầng gốc, 2 MiB của bốn cửa sổ và khoảng 15,7 MiB của global cache. So với 448 MiB là khoảng 10% ở toàn mô hình, trước metadata, phân trang và cấp phát dư. Ước tính này là mốc để kiểm tra số đo.

### Huấn luyện nhẹ trong giới hạn 15 GB

Qwen gốc làm teacher. Bước đầu giữ backbone đóng băng, học indexer bằng mục tiêu attention và khởi tạo nhánh main từ Qwen. Với query $t$ của tầng $\ell$, cộng attention của teacher theo head và theo token thuộc mục $j$, rồi chuẩn hóa trên miền hợp lệ $\mathcal D_t$ của student.

$$
a^{T}_{\ell,t,j}=\sum_h\sum_{i\in G_j}A^{T}_{\ell,t,h,i},
\qquad
p^{T}_{\ell,t,j}=\frac{a^{T}_{\ell,t,j}}{\sum_{u\in\mathcal D_t}a^{T}_{\ell,t,u}},
\qquad
\mathcal L_I=D_{\rm KL}\!\left(p^T_{\ell,t}\,\middle\|\,\operatorname{softmax}_{j\in\mathcal D_t}(I_{\ell,t,j})\right).
$$

Với Full, $\mathcal D_t$ là lịch sử hợp lệ. Khi huấn luyện Reindex với lọc phân cấp, $\mathcal D_t=P_t$. Chỉ tính loss ở các query có mục hợp lệ và có khối lượng teacher dương. Ghi riêng phần khối lượng teacher nằm ngoài $P_t$ để thấy lỗi mà Reindex không thể sửa trong miền này. Loss trực tiếp trên điểm giúp học indexer vì Top-K rời rạc chỉ chuyển chỉ số xuống attention. Nếu dùng chung chỉ số làm giảm chất lượng nhiều, có thể thử trung bình các phân phối teacher của nhóm tầng dùng chung, theo hướng của IndexCache. Đây là thiết kế thích nghi cho Qwen dựa trên tài liệu V3.2 và IndexCache. [V3.2, phương trình 3–4][dsa-train] · [IndexCache][indexcache]

Nếu chất lượng còn giảm, mở gradient cho compressor, phép chiếu latent và adapter Q/O của các tầng đã đổi, dùng next-token cross-entropy trên cùng văn bản để phục hồi hành vi attention. LoRA hạng 8 trên Q/O của bốn tầng Qwen3-0.6B thêm $4\times2\times8\times(1024+2048)=196\,608$ tham số, ngoài các module mới. Một mốc ước lượng bộ nhớ là 1,11 GiB trọng số Base FP16, cộng khoảng 153 MiB trên mỗi 10 triệu tham số học nếu tham số, gradient và hai moment Adam đều ở FP32. Cộng riêng activation, logits, vùng làm việc attention và vùng nhớ cấp phát dư. Vocab 151.936 token khiến tensor logits FP16 ở 1.024 vị trí chiếm khoảng 297 MiB. Có thể lấy mẫu các vị trí teacher và tạo nhãn theo từng đợt. Nếu cần distill logits, lưu top-64 và khối lượng xác suất còn lại cho mỗi token để tính KL trên 65 nhóm. [Cấu hình Qwen3][q06] · [LoRA][lora]

Nếu Colab cấp T4, chọn FP16 với tích lũy loss và softmax ở FP32, và AMP có gradient scaling khi cần. Chạy 20–50 bước kiểm tra ở batch 1, 512 token. Ghi peak VRAM, số token huấn luyện mỗi giây và thời gian ghi checkpoint. Chỉ tăng lên 1.024 token sau khi đã thấy đủ RAM GPU và còn thời gian. Ngân sách dữ liệu xấp xỉ tốc độ đo được nhân với số giây thực dành cho huấn luyện. Nếu thời gian cho phép vài phiên, lưu checkpoint của adapter/module, optimizer, bước, seed và vị trí dữ liệu vào lưu trữ bền vững để có thể tiếp tục. [Thông số NVIDIA T4][t4] · [PyTorch AMP][amp] · [Giới hạn tài nguyên Colab][colab]

## Đối chứng và phép đo

| Cấu hình | Câu hỏi cần trả lời |
|---|---|
| Qwen3 gốc | Mốc chung của checkpoint, tokenizer và dtype. |
| Tất cả tầng thử nghiệm là Full, $m=1$ | Chi phí thêm của SWA, sparse selection và indexer khi mỗi tầng có KV riêng. |
| Chia sẻ KV, các tầng nhận tự Reindex trên toàn miền | Tác động riêng của chia sẻ KV lên byte lưu và chất lượng với cùng $K$. |
| Thêm Reuse, giữ Reindex quét toàn miền | Thay đổi khi bớt lượt indexer và dùng lại chỉ số. |
| Thêm lọc phân cấp cho Reindex | Tác động của giới hạn tập ứng viên lên số vị trí chấm điểm, recall và latency. |
| Thêm $m=2$ rồi thêm latent hạng thấp | Tác động của mỗi chiều nén thêm trong cùng sơ đồ tầng. Chạy từng phép khi có đủ GPU. |

Với một cấu hình đã huấn luyện nhẹ, lưu số liệu **trước và sau huấn luyện**. Nếu muốn quy phần hồi phục cho module CSA2, đối chứng bổ sung là Qwen gốc tinh chỉnh với cùng dữ liệu và một ngân sách tương đương. Có thể chạy gọn các cấu hình chính qua $N=1024,2048,4096$, rồi thêm $8192$ khi số đo VRAM và thời gian cho phép. Ưu tiên kết quả đủ của nhóm bốn tầng trước khi cộng thêm nhóm.

- **Dung lượng.** Tính số entry hợp lệ theo công thức. Đo thêm dung lượng GPU của các storage thuộc cache qua nhiều bước decode, gộp vùng dùng chung theo thiết bị và địa chỉ vùng nhớ. Tính SWA, indexer K và buffer nhóm dư. Báo riêng byte đang cấp phát cho cache và peak allocated/reserved của mỗi giai đoạn. Một tensor view cửa sổ có thể giữ cả storage gốc, nên buffer vòng cần cấp phát đúng độ dài.
- **Chất lượng.** Đo negative log-likelihood trên chính xác cùng token đích và cùng cửa sổ ngữ cảnh. Chọn các đoạn WikiText-103 giữ lại, cố định seed cho các prompt và loại overlap lặp khỏi mẫu số. Gọi $S$ là tập vị trí được chấm, $\mathrm{PPL}=\exp(-\sum_{t\in S}\log p(x_t\mid x_{<t})/|S|)$. Có thể ghi BPB bằng tổng NLL chia cho $\ln 2$ nhân với số byte của văn bản đích. Bổ sung một tác vụ needle/passkey hoặc subset RULER với cùng prompt, cùng giới hạn sinh và nhiều độ sâu. [Hướng dẫn đánh giá PPL][ppl] · [RULER][ruler]
- **Indexer.** Dùng cùng Reindex Q, K và trọng số, tính $S_{\rm full}$ khi quét toàn miền và $S_{\rm pool}$ khi gather ứng viên trước phép chấm điểm. Báo $\lvert S_{\rm full}\cap S_{\rm pool}\rvert/\lvert S_{\rm full}\rvert$ cùng tỉ lệ khối lượng attention teacher chọn được. Với điểm bằng nhau, cố định cách phá hòa và áp giống nhau ở hai đường. Kiểm tra mã gather trả cùng Top-K với đối chứng tính điểm rồi mask. [DeepSeek-V4.1, §2.3.2][hier] · [Triển khai DeepInfer][deepinfer]
- **Tốc độ.** Dùng cùng GPU, dtype, batch, độ dài prompt và số bước sinh. Warm-up rồi đo **prefill riêng** và **decode ms/token** chỉ sau khi đã xây cache, với đồng bộ CUDA hoặc CUDA events. Báo median và độ phân tán giữa các lượt. Ghi backend và thời gian của scoring, chọn khối, gather/decompress và attention. So với đường native của Qwen để biết ảnh hưởng end-to-end và so thêm với đường cùng backend để truy nguyên chi phí.
- **Tính đúng.** Kiểm tra prefill và decode từng token chọn cùng mục cho cùng prefix. Thay token tương lai rồi so logits ở vị trí trước đó. Thử sang biên cửa sổ, nhóm chưa đầy và query có ít hơn $K$ vị trí hợp lệ. Kiểm tra Reuse lấy đúng nguồn ở cùng bước, cả khi bắt đầu yêu cầu mới. Kiểm tra cache còn lại giữa các bước cũng là một tiêu chí nghiệm thu.

### Phân bổ một tuần

Dùng khoảng **4 giờ mỗi phiên** và **12 giờ chờ** theo trải nghiệm của bạn để bố trí công việc, rồi giữ dư 30–45 phút mỗi phiên để xác minh và lưu trạng thái. Colab miễn phí phân bổ runtime và GPU theo tải. Vì vậy mỗi phiên nên kết thúc với một kết quả lưu được và có thể dùng độc lập. [FAQ Colab][colab]

| Thời điểm | Kết quả cần có |
|---|---|
| Ngày 1–2, phiên GPU đầu | Chạy baseline Qwen3 và một nhóm bốn tầng ở $m=1$. Lưu cấu hình, CSV, kết quả kiểm tra causal và bằng chứng cache nguồn được dùng chung thực sự. |
| Ngày 3–4, phiên GPU tiếp | So Full, Reindex, Reuse và phân cấp. Dùng pilot để quyết định huấn luyện indexer nhẹ. Chạy một vòng trước/sau trên đúng dữ liệu và ghi checkpoint có thể khởi động lại. |
| Ngày 5–6, khi còn phiên GPU | Thử thêm $m=2$, sau đó latent hạng thấp. Mỗi chiều có một phép so riêng. Nếu thời gian hẹp, dùng phiên này để lặp lại benchmark theo tầng và lấy thêm điểm đo ngữ cảnh dài. |
| Ngày cuối | Đối chiếu log, tính lại số liệu từ CSV, ghi giải thích cho mọi thay đổi về PPL và latency, hoàn thiện bảng và biểu đồ. |

[abstract]: https://arxiv.org/abs/2609.19969
[v41]: https://arxiv.org/pdf/2609.19969#page=10
[ced]: https://arxiv.org/pdf/2609.19969#page=9
[hier]: https://arxiv.org/pdf/2609.19969#page=11
[fp4]: https://arxiv.org/pdf/2609.19969#page=14
[infra]: https://arxiv.org/pdf/2609.19969#page=17
[serving]: https://arxiv.org/pdf/2609.19969#page=18
[replay]: https://arxiv.org/pdf/2609.19969#page=20
[training]: https://arxiv.org/pdf/2609.19969#page=22
[evalpaper]: https://arxiv.org/pdf/2609.19969#page=24
[post]: https://arxiv.org/pdf/2609.19969#page=25
[model]: https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/4dd75a8b448d95ae8e284d5c5a1e4b8808bd583b/inference/model.py
[kernel]: https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/inference/kernel.py
[cfg]: https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/inference/config.json
[deepinfer]: https://raw.githubusercontent.com/deepseek-ai/DeepInfer/main/deepinfer/model_executor/models/v4_modules/index_attn.py
[layout]: https://raw.githubusercontent.com/deepseek-ai/DeepInfer/main/deepinfer/model_executor/layers/tilelang_ops/cache_common.py
[v2]: https://arxiv.org/pdf/2405.04434#page=7
[v32]: https://arxiv.org/pdf/2512.02556#page=3
[dsa-train]: https://arxiv.org/pdf/2512.02556#page=4
[codev32]: https://huggingface.co/deepseek-ai/DeepSeek-V3.2/blob/main/inference/model.py
[v4]: https://arxiv.org/pdf/2606.19348#page=10
[codev4]: https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/main/inference/model.py
[cla]: https://arxiv.org/abs/2405.12981
[indexcache]: https://github.com/THUDM/IndexCache
[yoio]: https://arxiv.org/abs/2606.06467
[hysparse]: https://arxiv.org/abs/2602.03560
[hisa]: https://arxiv.org/abs/2603.28458
[hisacode]: https://github.com/MuLabPKU/TransArch/tree/main/HISA_COLM_2026
[yoco]: https://github.com/microsoft/unilm/tree/master/YOCO
[q25]: https://huggingface.co/Qwen/Qwen2.5-0.5B/blob/main/config.json
[q06]: https://huggingface.co/Qwen/Qwen3-0.6B-Base/blob/main/config.json
[q17]: https://huggingface.co/Qwen/Qwen3-1.7B-Base/blob/main/config.json
[qattn]: https://github.com/huggingface/transformers/blob/v4.51.3/src/transformers/models/qwen3/modeling_qwen3.py#L160-L232
[mha2mla]: https://aclanthology.org/2025.acl-long.1597/
[mlafication]: https://arxiv.org/abs/2610.17202
[mlacode]: https://raw.githubusercontent.com/JT-Ushio/MLAfication/main/MLAfication/qknorm/gen/convert.py
[lora]: https://huggingface.co/docs/peft/main/package_reference/lora
[t4]: https://www.nvidia.com/en-us/data-center/tesla-t4/
[amp]: https://docs.pytorch.org/docs/stable/amp.html
[colab]: https://research.google.com/colaboratory/faq.html#resource-limits
[ppl]: https://huggingface.co/docs/transformers/en/perplexity
[ruler]: https://github.com/NVIDIA/RULER
