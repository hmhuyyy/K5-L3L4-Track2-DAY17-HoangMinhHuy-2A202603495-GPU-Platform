# VMEC-05 — Thiết kế hạ tầng scale 100× cho AI Agent Giải Thích Kết Quả Xét Nghiệm

> **Phạm vi bài tập:** Thiết kế kiến trúc hạ tầng phục vụ tải tăng 100×, không triển khai lâm sàng và **không sử dụng dữ liệu bệnh nhân thật**. Mọi con số dưới đây phân biệt rõ **số đo thực nghiệm (S1/S2)**, **giá cloud công khai tham khảo**, và **giả định thiết kế**; toàn bộ công thức khớp hoàn toàn với [design.yaml](design.yaml).

---

## 1. Ứng dụng và Tải (Application & Load)

- **Ứng dụng:** **VMEC-05 — AI Agent giải thích kết quả xét nghiệm bằng ngôn ngữ dễ hiểu cho bệnh nhân.**
- **Người dùng:** Bệnh nhân nhận phiếu xét nghiệm (sinh hóa máu, huyết học, mỡ máu, đường huyết...) và các phòng khám tích hợp API trả kết quả kèm tóm tắt dễ hiểu.
- **Đường đi của một request:**
  1. Người dùng tải ảnh chụp phiếu xét nghiệm (70% lưu lượng) hoặc file PDF số hóa (30% lưu lượng) lên **API Gateway**.
  2. **API Gateway** xác thực định dạng, cắt/che thông tin định danh cá nhân (PII: họ tên, số điện thoại, mã CCCD), lưu tạm tệp mã hóa ngắn hạn vào Object Storage (TTL 24 giờ) và đẩy job vào hàng đợi (**Redis Streams / SQS**).
  3. Nếu là ảnh chụp (70%), **Vision/OCR Classifier (GPU)** phát hiện bố cục bảng, phân loại loại phiếu và trích xuất văn bản + tọa độ từng chỉ số kèm điểm tin cậy (`confidence`).
  4. **Lab Parser Worker (CPU)** chuẩn hóa đơn vị đo (`mg/dL ↔ mmol/L`), so khớp khoảng tham chiếu theo tuổi/giới tính, kiểm tra tính hợp lý sinh lý (phát hiện lỗi dấu thập phân) để tạo JSON cấu trúc sạch.
  5. **LLM Explainer (GPU — vLLM)** nhận JSON chỉ số đã chuẩn hóa (không chứa PII) và sinh bản giải thích tiếng Việt dễ hiểu (nhóm chỉ số bình thường / cần lưu ý / câu hỏi gợi ý cho bác sĩ + disclaimer y khoa), qua lớp kiểm tra khớp số tự động (*numeric fidelity check*) trước khi trả về cho bệnh nhân.
- **Giả định tải 100× (phân biệt rõ với số đo):**
  - *Mức 1× ban đầu (một phòng khám thử nghiệm):* `0.2` peak RPS (~3,456 phiếu/ngày).
  - *Mức 100× mục tiêu (mạng lưới 100 phòng khám / bệnh viện tư):*
    - **$\lambda_{\text{peak}} = 20.0$ req/s** (`1,200` phiếu/phút) vào giờ cao điểm trả kết quả xét nghiệm (`09:00–11:00` sáng và `14:00–16:00` chiều).
    - **Hệ số đỉnh / trung bình (`peak_to_avg`) = `5.0`** → trung bình ngày $\lambda_{\text{avg}} = 4.0$ req/s $\approx 345{,}600$ phiếu/ngày.
    - **SLO p95 end-to-end = `6,000 ms` (6.0 s):** Người bệnh chấp nhận chờ 4–6 giây để nhận bản giải thích đầy đủ có cấu trúc (khác với API tìm kiếm <200 ms); khi có streaming/polling, phần bảng chỉ số bất thường hiển thị trước trong `< 1 s`.
  - *Kịch bản nhạy cảm (khi giả định sai):* Nếu lưu lượng đỉnh thực tế tăng gấp 3× giả định ($\lambda = 60$ req/s) do một chuỗi bệnh viện trả kết quả đồng loạt vào đúng 09:00, tầng vỡ đầu tiên sẽ là `llm-explainer` do `T_cold = 35 s` và giới hạn KV cache — giải pháp giảm tải đã thiết kế tại Mục 7 (Failure Mode #2).

---

## 2. Nút thắt nằm ở đâu, và bằng chứng từ S1 & S2

Không dùng GPU LLM cho mọi công đoạn; tách rõ 3 nhóm nút thắt dựa trên thực nghiệm đã đo:

| Tầng | Bản chất nút thắt | Bằng chứng từ S1 & S2 | Quyết định kỹ thuật rút ra |
|---|---|---|---|
| `api-gateway` | **IO-bound** (upload file, đẩy queue, chờ storage/network) | **S2 ([matrix.json](../../results/s2/matrix.json)):** Với W3 (IO 60 ms, `n=8`), `async` đạt **`8.41×`** và `threads` đạt **`8.21×`**, vượt xa `processes` (`5.62×`). Đồng thời **S2 (`autoscale_cpu_sim.json`)** cho thấy worker IO-bound bão hòa chỉ dùng `15%` CPU nên HPA theo CPU hoàn toàn bất lực (`p95 = 97.0 s`). | Dùng FastAPI `asyncio` gọn nhẹ, scale theo `concurrency`/RPS, **không** dùng CPU làm tín hiệu chính. |
| `lab-parser-worker` | **CPU-bound (Python thuần + thư viện C giải mã ảnh/PDF)** | **S2 ([scale_w1_processes.json](../../results/s2/scale_w1_processes.json)):** Code Python thuần (W1) giữ GIL (`threads = 1.10×`), cần multiprocessing; nhưng fit Amdahl cho phần tuần tự **`s = 0.3626`** (hiệu suất rơi từ `49%` ở `n=4` xuống `27%` ở `n=8`, trần $S_{\max} = 2.76\times$). Ngược lại thư viện C nhả GIL (W2) đạt `5.62×` với `threads`. | Chạy pool cố định **4 worker process dài hạn/pod** (tránh trả chi phí `spawn` mỗi request) và mở rộng ngang bằng nhiều pod nhỏ theo `queue_depth`. |
| `vision-ocr-classifier` | **GPU-bound + Data/Preproc + Cold start** | **S1 ([s1.json](../../results/s1.json)):** Trên `NVIDIA L4`, chuyển tiền xử lý lên GPU + FP16 + `channels_last` + `torch.compile` tăng tốc ResNet-18 từ `1,910` lên **`49,946 img/s` (`26.15×`)**, `p95 = 2.81 ms`, nhưng **`T_cold_s = 16.91 s`**. | Tiền xử lý ảnh trên GPU, FP16 Tensor Core, dynamic batching; bắt buộc scale theo `queue_depth` (như **S2 `policy_queue`** giảm p95 từ `97.0 s → 3.0 s` ở đúng `T_cold = 16.91 s`). |
| `llm-explainer` | **GPU Memory-Bandwidth & KV-Cache bound + Cold start dài** | Kế thừa nguyên lý từ **S1** (`T_cold` tăng mạnh khi compile/load) và **S2** (`policy_queue` thắng `policy_cpu` 17.7× chi phí khi có cold start dài `16.91–40 s`). | Dùng vLLM continuous batching + FP8 quantization trên L4 24 GB, scale theo `vllm_num_requests_waiting` / `queue_depth`, giữ tối thiểu 2 replica nóng. |

---

## 3. Sizing (Công thức, Little's Law, Cold-Start Headroom & VRAM)

Áp dụng thống nhất công thức cho cả 4 tầng (đối chiếu 100% với [design.yaml](design.yaml)):
- $\text{replicas}_{\text{peak}} = \lceil \lambda \cdot \text{share} / (X \cdot \rho) \rceil$ với target utilisation $\rho = 0.70$.
- Định luật Little: $L = (\lambda \cdot \text{share}) \cdot W$ (số yêu cầu đang xử lý đồng thời ở đỉnh).
- Cold-start headroom: $H_{\text{cold}} = (\lambda \cdot \text{share}) \cdot T_{\text{cold}}$ (lượng yêu cầu tối đa có thể đến trong lúc 1 pod mới đang khởi động).

| Tầng | $\lambda \cdot \text{share}$ (req/s) | $X$ (req/s/pod) | $\rho$ | $\text{replicas}_{\text{peak}}$ | $\text{replicas}_{\text{min}}$ | $W$ (s) | $L = \lambda W$ | $T_{\text{cold}}$ (s) | Headroom $\lambda \cdot T_{\text{cold}}$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `api-gateway` | 20.0 | 25.0 | 0.70 | $\lceil 20 / 17.5 \rceil = \mathbf{2}$ | 2 | 0.12 | **2.4** | 4.0 | 80 req |
| `lab-parser-worker` | 20.0 | 8.0 | 0.70 | $\lceil 20 / 5.6 \rceil = \mathbf{4}$ | 2 | 0.35 | **7.0** | 6.0 | 120 req |
| `vision-ocr-classifier` | 14.0 (`0.7×20`) | 12.0 | 0.70 | $\lceil 14 / 8.4 \rceil = \mathbf{2}$ | 1 | 0.35 | **4.9** | **16.91** *(đo S1)* | **236.7 req** |
| `llm-explainer` | 20.0 | 3.5 | 0.70 | $\lceil 20 / 2.45 \rceil = \mathbf{9}$ | 2 | 3.20 | **64.0** | 35.0 | **700.0 req** |

- **Giải thích nguồn của $X$:**
  - `vision-ocr-classifier` ($X = 12$ phiếu/s trên 1 NVIDIA L4): suy ra thận trọng từ số đo S1 (`49,946 img/s` cho ResNet-18 64×64 trên L4) có chiết giảm ~4,000× do ảnh phiếu xét nghiệm thực tế ~640×640 (100× diện tích pixel), gồm cả bước layout detection + OCR nhiều dòng text và batch nhỏ (4–8 ảnh) để giữ `W = 0.35 s`.
  - `llm-explainer` ($X = 3.5$ req/s trên 1 NVIDIA L4): giả định thiết kế từ băng thông bộ nhớ ~300 GB/s của L4 với mô hình 7B FP8 (~7.6 GB weights), decode continuous batch đạt ~1,400 output tok/s ÷ 400 output tokens/phiếu ≈ `3.5` req/s/replica (`W = 3.2 s`: ~0.3 s prefill TTFT + ~2.9 s decode).
- **Tổng thời gian end-to-end dự kiến ở đỉnh (nhánh ảnh — chậm nhất):**
  $0.12 + 0.35 + 0.35 + 3.20 = 4.02\text{ s}$ (cộng hàng đợi mục tiêu `< 1.5 s` $\Rightarrow \text{p95} \approx 5.5\text{ s} < \text{SLO } 6.0\text{ s}$).

### Kiểm chứng ngân sách VRAM cho tầng `llm-explainer` (`NVIDIA L4`, 23.03 GiB VRAM thực từ `env.json`)
Mô hình chọn: **Qwen2.5-7B-Instruct (FP8)** (28 layers, GQA `num_kv_heads = 4`, `head_dim = 128`), trung bình `800` input tokens + `400` output tokens = `1,200` tokens/request:
1. **Model weights (FP8, 1 byte/param):** $7.6 \times 10^9 \times 1\text{ B} \approx \mathbf{7.60\text{ GB}}$.
2. **KV cache mỗi token (FP16 = 2 bytes, K và V = ×2):**
   $$2 \times 28 \times 4 \times 128 \times 2\text{ B} = 57{,}344\text{ B} \approx 56\text{ KB/token}$$
   - Mỗi request (1,200 tokens): $1{,}200 \times 56\text{ KB} \approx 67.2\text{ MB}$.
   - Ở peak, $L = 64$ requests đồng thời chia cho 9 replica $\approx 7.1$ requests/replica (dự phòng gấp 4× cho burst = `32` requests/replica):
     $$32 \times 67.2\text{ MB} \approx \mathbf{2.15\text{ GB}}\text{ KV cache}$$
3. **CUDA context, activations & PyTorch/vLLM runtime overhead:** $\approx \mathbf{2.50\text{ GB}}$.
4. **Tổng VRAM sử dụng ở burst 32 req/pod:** $7.60 + 2.15 + 2.50 = \mathbf{12.25\text{ GB}} \ll \mathbf{23.03\text{ GiB}}$ của NVIDIA L4 (cấu hình `gpu_memory_utilization = 0.90` cấp tới ~`11 GB` cho PagedAttention KV cache, chịu được tối đa ~`160` request đồng thời/pod mà không OOM!).

---

## 4. Kiến trúc hệ thống (Architecture)

```mermaid
flowchart LR
  U["Bệnh nhân / Phòng khám<br/>(Ảnh 70% · PDF 30%)"] --> GW["API Gateway<br/>Deployment (FastAPI async)<br/>2..4 pods · scale: concurrency"]
  GW -->|Che PII + lưu tạm 24h| S3["Object Storage<br/>(Mã hóa KMS · TTL 24h)"]
  GW --> Q1["Redis Streams / SQS<br/>ocr-queue (70%)"]
  GW --> Q2["Redis Streams / SQS<br/>parse-queue (30% PDF)"]

  Q1 --> OCR["vision-ocr-classifier<br/>InferenceService · NVIDIA L4<br/>1..2 pods · scale: queue_depth"]
  OCR --> Q2

  Q2 --> PARSE["lab-parser-worker<br/>Deployment (4 proc/pod)<br/>2..4 pods · scale: queue_depth"]
  PARSE --> Q3["Redis Streams / SQS<br/>llm-queue (100%)"]

  Q3 --> LLM["llm-explainer (vLLM)<br/>InferenceService · NVIDIA L4<br/>2..9 pods · scale: queue_depth"]
  LLM --> GUARD["Numeric Fidelity &<br/>Medical Safety Post-Check"]
  GUARD --> RES["Result Cache (Redis)<br/>+ Prometheus / Grafana"]
  RES --> GW
```

- **Vì sao dùng hàng đợi + KEDA `queue_depth` thay vì HPA theo CPU?**
  - Như thực nghiệm S2 đã chứng minh trên `seed 1210` với `T_cold = 16.91 s`: tác vụ chờ IO/GPU chỉ tạo ra ~`15%` tải CPU ngay cả khi hệ thống nghẽn hoàn toàn. HPA theo CPU giữ nguyên 1 pod và đẩy `p95 wait = 97.0 s`, trong khi scale theo hàng đợi (`policy_queue`) giảm `p95 wait` xuống **`3.0 s`** và giảm tổng chi phí **17.7×**.
  - Các tầng GPU có `T_cold` lớn (`16.91 s` và `35.0 s`) nên cấu hình KEDA kết hợp: ngưỡng trigger thấp (`queue_depth` nhỏ để khởi động sớm trước khi bão ập tới) + `stabilizationWindowSeconds: 180` khi scale-down (học từ `down_window` của `policy_queue` để không cắt pod rồi trả cold start lại ngay).

---

## 5. Chiến lược GPU & Quota (GPU Strategy)

- **Loại và số lượng GPU:** **NVIDIA L4 (24 GB VRAM, Ada Lovelace `sm_89`)** — thống nhất phần cứng với thực nghiệm S1 (`2` GPU ở peak cho `vision-ocr-classifier` + `9` GPU ở peak cho `llm-explainer` = **tối đa `11` GPU L4**, tối thiểu **`3` GPU L4** luôn nóng).
- **Lý do chọn `dedicated` (1 GPU nguyên / replica) thay vì Time-slicing / MPS / MIG:**
  - **Không dùng MIG:** Phần cứng NVIDIA L4 (`sm_89`) **không hỗ trợ MIG** (MIG chỉ có trên A30/A100/H100).
  - **Không dùng Time-slicing cho `llm-explainer`:** vLLM với PagedAttention chiếm `90%` VRAM (~`20.7 GB`) để tối đa hóa KV cache cho continuous batching; chia sẻ time-slicing gây cạnh tranh VRAM/OOM và đẩy p95 latency tăng khó dự đoán.
  - **Vì sao không dùng MPS ở tầng production chính:** Cả `vision-ocr-classifier` (ở tải peak `14` req/s) và `llm-explainer` (tải `20` req/s) đều đã tận dụng cao L4 (`ρ = 0.70`) và yêu cầu cô lập lỗi nghiêm ngặt cho dịch vụ y tế. Chỉ cân nhắc **time-slicing / MPS** ở môi trường staging/dev hoặc nếu gộp dịch vụ phân loại nhẹ tải thấp (<10% utilization).
- **Đa nhóm & Quota (Kueue / ResourceQuota):**
  - Cụm GPU dùng chung giữa 2 nhóm: `prod-vmec05` (serving trực tuyến, ưu tiên cao) và `rd-finetune` (batch evaluation/training nền).
  - Dùng **Kubernetes `ResourceQuota`** (kèm mô hình **Kueue `ClusterQueue` / `LocalQueue`**): cấp quota cứng `12` NVIDIA L4 cho `prod-vmec05` (đủ `11` GPU peak + 1 dự phòng rollout) và cho phép `rd-finetune` mượn (`borrowing`) tối đa `6` GPU nhàn rỗi ngoài giờ cao điểm với chính sách **preemption** (thu hồi ngay trong 30 s khi `prod-vmec05` scale-up).

---

## 6. Kubernetes Manifests

Đặt trong [submission/s3/manifests/](manifests/) gồm **3 file YAML** hợp lệ (tất cả đều dùng số nguyên `nvidia.com/gpu: 1` và `readinessProbe` chỉ báo Ready sau khi nạp xong model + warmup):

1. [01-llm-explainer-deployment.yaml](manifests/01-llm-explainer-deployment.yaml): `Deployment`, `Service`, và `PodDisruptionBudget` (`minAvailable: 2`) cho tầng `llm-explainer` (vLLM Qwen2.5-7B FP8, 1× `nvidia.com/gpu`, `startupProbe` tối đa 120 s + `readinessProbe` kiểm `/ready` sau khi nạp weights & CUDA graph warmup).
2. [02-vision-ocr-deployment.yaml](manifests/02-vision-ocr-deployment.yaml): `Deployment` và `Service` cho tầng `vision-ocr-classifier` (1× `nvidia.com/gpu`, `startupProbe` + `readinessProbe` kiểm `/health/ready` sau khi `torch.compile` warmup xong).
3. [03-keda-queue-autoscaling.yaml](manifests/03-keda-queue-autoscaling.yaml): KEDA `ScaledObject` scale theo độ sâu hàng đợi (`queue_depth` / `vllm_num_requests_waiting`) với `stabilizationWindowSeconds: 180` chống dao động, kèm `ResourceQuota` quản trị hạn mức 12 GPU cho namespace `prod-vmec05`.

---

## 7. Khi hệ thống hỏng (4 Failure Modes đặc thù của VMEC-05)

| # | Tình huống lỗi đặc thù ứng dụng | Metric phát hiện (`detect`) | Phản ứng & Khôi phục (`respond` & `recovery`) |
|---|---|---|---|
| **1** | **Lỗi OCR đọc nhầm dấu thập phân / đơn vị** trên ảnh chụp mờ, lóa đèn (vd: Glucose `5.8` thành `58` mmol/L), có nguy cơ sinh cảnh báo nguy cấp giả gây hoang mang cho bệnh nhân. | `ocr_token_confidence_p10 < 0.85`, `physiological_range_violation_rate > 1%`, hoặc `unit_parse_failure_rate > 2%`. | Ngắt tự động luồng gọi LLM; trả giao diện yêu cầu bệnh nhân chụp lại ảnh rõ nét hoặc xác nhận lại đúng dòng bị mờ; gắn cờ ảnh đã ẩn danh vào hàng đợi tinh chỉnh mô hình OCR. |
| **2** | **Bão tải trả kết quả 09:00 vượt 3× peak kèm `T_cold = 35 s`** khiến KV cache vLLM đầy (>90%) và hàng đợi phình to vượt SLO 6 s. | `vllm_gpu_cache_usage_perc > 0.90`, `vllm_num_requests_waiting > 50`, `queue_wait_p95_s > 4.0 s` trong 15 s. | KEDA scale-up sớm theo hàng đợi (`policy_queue`); tự động bật *graceful degradation*: rút `max_tokens` `512 → 256`, trả bảng phân loại chỉ số bất thường (từ CPU parser) ngay trong `< 1 s`, đẩy phần diễn giải chi tiết sang async notification khi GPU mới sẵn sàng. |
| **3** | **LLM ảo giác y khoa** (chẩn đoán bệnh/kê thuốc) hoặc **lệch số liệu** giữa văn bản giải thích và JSON chỉ số đầu vào. | `numeric_fidelity_mismatch_rate > 0%` (bộ kiểm tra số tự động sau LLM) hoặc `medical_policy_guardrail_block_rate > 0.5%`. | Chặn ngay đầu ra vi phạm, tự động fallback về mẫu giải thích an toàn theo quy tắc y khoa đã duyệt (rule-based safe template) kèm khuyến cáo gặp bác sĩ; kích hoạt cảnh báo PagerDuty và rollback prompt/model version nếu tỷ lệ chặn vượt ngưỡng. |
| **4** | **Cold-start storm / pod nhận traffic trước khi load xong model** hoặc OOM GPU do phiếu xét nghiệm quá dài (nhiều trang, >4,096 token). | `inference_5xx_during_rollout > 0`, `pod_startup_duration_p95_s > 60 s`, `container_oom_events > 0`. | Gating chặt bằng `startupProbe` + `readinessProbe` (`/ready` chỉ HTTP 200 sau khi load weights + chạy 1 warmup batch), giữ `PodDisruptionBudget` (`minAvailable: 2`), chia nhỏ phiếu nhiều trang theo từng nhóm xét nghiệm (chunking ≤ 2,048 input tokens) và cache trọng số trên NVMe cục bộ của node. |

---

## 8. Chi phí & Phương án rẻ hơn (Cost & Trade-off)

### Phân biệt nguồn số liệu chi phí
- **Giá công khai tham khảo (không phải hóa đơn thực tế):** Cloud GPU 1× NVIDIA L4 on-demand (`g2-standard-4` / `g6.xlarge`) ≈ **`$0.80 / GPU-giờ`** (giá Spot/Preemptible ≈ `$0.32 / GPU-giờ`, rẻ hơn ~60%).
- **Lưu lượng giả định (Mục 1):** `345,600` requests/ngày (`peak = 20 RPS`, `peak_to_avg = 5`).

### Phương án A — Thiết kế tiêu chuẩn (100% On-Demand L4, Full LLM)
- **Mức tối thiểu (`replicas_min` = 1 OCR + 2 LLM = 3 GPU):**
  $$3 \times 24 = \mathbf{72.0\text{ GPU-giờ/ngày}}\quad (\approx \$57.60/\text{ngày})$$
- **Mức đỉnh duy trì 24/24 (`replicas_peak` = 2 OCR + 9 LLM = 11 GPU):**
  $$11 \times 24 = \mathbf{264.0\text{ GPU-giờ/ngày}}\quad (\approx \$211.20/\text{ngày})$$
- **Ước tính vận hành thực tế theo biểu đồ ngày có KEDA autoscale** (4 h cao điểm dùng 11 GPU + 10 h trung bình dùng 5 GPU + 10 h đêm dùng 3 GPU):
  - Tổng GPU-giờ/ngày thực tế: $4\times 11 + 10\times 5 + 10\times 3 = \mathbf{124\text{ GPU-giờ/ngày}}$ → chi phí GPU = $124 \times \$0.80 = \mathbf{\$99.20/\text{ngày}}$.
  - Cộng chi phí hạ tầng CPU (`api-gateway`, `lab-parser-worker`), Redis/SQS và Object Storage tạm ước tính `~$12.00/ngày` → tổng **`$111.20/ngày`** (~`$3,336/tháng`).
  - **Chi phí trên mỗi 1,000 requests:**
    $$\frac{\$111.20}{345.6} \approx \mathbf{\$0.32 / 1{,}000\text{ requests}}\quad (\text{riêng GPU: } \$99.20 / 345.6 = \$0.287 / 1{,}000\text{ req})$$

### Phương án B — Phương án rẻ hơn (Hybrid On-Demand + Spot L4 + Rule-Template Bypass) & Điểm hòa vốn
1. **Giữ 3 GPU L4 On-Demand làm nền (HA)**, còn **toàn bộ GPU scale-up (tối đa 8 GPU burst)** chạy trên **Spot/Preemptible L4 (`$0.32/GPU-giờ`)**.
2. **Rule-template cache cho ~40% phiếu có toàn bộ chỉ số trong ngưỡng bình thường:** Khi `lab-parser-worker` xác nhận 100% chỉ số nằm gọn trong khoảng tham chiếu bình thường, trả ngay bản giải thích chuẩn đã được bác sĩ phê duyệt mà **không gọi LLM** → tải tầng `llm-explainer` giảm từ `20` xuống `12` req/s, `replicas_peak` giảm từ `9` xuống $\lceil 12 / (3.5 \times 0.7) \rceil = \mathbf{5}$ GPU L4!
3. **Chi phí ước tính Phương án B:**
   - Tổng GPU-giờ/ngày giảm từ `124` xuống ~`92` GPU-giờ/ngày (`72` h On-Demand nền = `$57.60`? Thực tế nếu chỉ giữ `2` GPU On-Demand nền = `48` h × `$0.80` = `$38.40`, cộng `44` h Spot × `$0.32` = `$14.08` → GPU còn **`$52.48/ngày`**; tổng cả CPU/storage ~`$64.50/ngày` ≈ **`$0.19 / 1,000 requests`**, giảm **~42%** so với Phương án A; và nếu dùng model nhỏ hơn Qwen2.5-3B-INT4 cho các phiếu đơn giản có thể hạ về **`~$0.14 / 1,000 requests`**).
4. **Cái giá phải trả (Trade-off) & Điểm hòa vốn:**
   - **Rủi ro Spot preemption (cảnh báo trước 30 s):** Khi node Spot bị thu hồi giữa giờ cao điểm, có thể xảy ra trễ cục bộ trong lúc `35 s` cold start khởi động pod thay thế; bắt buộc giữ tầng On-Demand nền.
   - **Trải nghiệm ít cá nhân hóa hơn:** 40% phiếu bình thường nhận văn phong chuẩn hóa thay vì câu trả lời sinh tự do theo ngữ cảnh câu hỏi riêng của bệnh nhân.
   - **Điểm hòa vốn (Break-even):** Ở tải thấp `< 50,000` phiếu/ngày (chỉ cần 2–3 GPU nền trực 24/24), Phương án B gần như không tiết kiệm thêm vì chi phí cố định của `replicas_min` chiếm ưu thế; **từ ngưỡng `> 100,000` phiếu/ngày trở lên** (khi phải bật thêm GPU burst đáng kể), Phương án B tiết kiệm >`$1,400/tháng` và vượt xa chi phí kỹ thuật duy trì Spot + bộ template y khoa.
