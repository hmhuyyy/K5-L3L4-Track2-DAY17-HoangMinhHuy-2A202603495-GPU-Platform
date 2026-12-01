# Báo cáo cá nhân · Lab 17 — Từ một GPU đến một cụm

## 1. Thông tin học viên

- **Họ và tên:** Hoàng Minh Huy
- **MSSV:** `2A202603495` (khai báo nhất quán tại [submission/student.txt](../../submission/student.txt) trên cả môi trường GPU và laptop)
- **Lớp:** K5 · L3/L4 · Track 2 · Day17 (bài cá nhân)
- **Email:** `minhhuy108205@gmail.com`
- **Link repo bài nộp:** https://github.com/hmhuyyy/K5-L3L4-Track2-DAY17-HoangMinhHuy-2A202603495-GPU-Platform
- **Ngày học Day17 theo lịch lớp:** 01/12/2026 (theo lịch học lớp K5 Track 2 Day17)
- **Môi trường S1 (GPU):** Google Colab Pro — **NVIDIA L4** (`23,034 MiB` VRAM, Compute Capability `[8, 9]` / `sm_89`, Driver `580.82.07`, CUDA `13.0`, PyTorch `2.14.1+cu130`, Torchvision `0.29.1+cu130`, cuDNN `92800`, Linux `6.6.159+`, Python `3.13.16`, 12 vCPUs) — bằng chứng tại [results/env.json](../../results/env.json).
- **Môi trường S2 & S3 (Laptop CPU):** Windows 11, Intel Core i7-1255U (12 luồng logic), Intel Iris Xe Graphics (không có GPU NVIDIA rời), Python `3.12.9` trong `.venv` (`numpy 2.5.5`, `PyYAML 6.0.4`) — bằng chứng tại [results/local.json](../../results/local.json).
- **Nguồn S1:** **100% số đo GPU thật trên NVIDIA L4** (`valid: true` trên toàn bộ baseline, 9 lượt tối ưu và `results/s1.json`). **Không sử dụng fixture dự phòng.**

---

## 2. Tóm tắt cách làm

Bài thực hành được triển khai tuần tự đúng 5 checkpoint (CP1–CP5), giữ nguyên vẹn toàn bộ 15/15 file `FROZEN.sha256` và tái lập lịch sử commit theo từng mốc:

1. **CP1 (Môi trường):** Khảo sát repo, kiểm tra `FROZEN.sha256`, tạo `submission/student.txt` (`2A202603495`), cấu hình `.venv` và chạy `check local` đạt (`spawn_ok`, `io_ok`, `suggested_n_workers = 8`); kết nối Google Colab NVIDIA L4 chạy `check env` và chuẩn bị tập 10k ảnh `data/cifar10k.npz` (`33.98 MB`).
2. **CP2 (Section 1 — 1 GPU):** Chạy `profile` + `bench` baseline trước khi sửa code (phát hiện CPU chiếm `1.114 s` vs CUDA `206.86 ms`, `data_wait = 6.36 ms/bước`). Thực hiện **9 lượt tối ưu đơn yếu tố** liên tiếp trong [lab/s1/pipeline.py](../../lab/s1/pipeline.py) (`workers4` → `batch` → `gpu_preproc` → `amp_fp16` → `channels_last` → `workers8` → `workers0` → `no_sync` → `compile`), ghi nhận thực nghiệm lượt `workers8` làm giảm tốc độ inference `-25%`, sau đó export tag `compile` (`49,946 img/s`, `26.15×`, `p95 = 2.81 ms`, `T_cold = 16.91 s`) vào `results/s1.json`.
3. **CP3 (Section 2 — Song song & Amdahl):** Tự điền và commit dự đoán gốc [submission/s2/predictions.yaml](../../submission/s2/predictions.yaml) (`n_workers = 8`, commit `2565242`) **trước** khi đo. Sửa lỗi `spawn` trong [lab/s2/demo_spawn.py](../../lab/s2/demo_spawn.py) và hoàn thiện `run_processes` (picklable dưới `spawn`) + `run_async` (`asyncio.Semaphore`) trong [lab/s2/executors.py](../../lab/s2/executors.py). Đo đạt **12/12 ô** matrix và chạy đường cong scaling W1 (`n = 1, 2, 4, 8`) cho hệ số Amdahl **`s = 0.3626`**.
4. **CP4 (Section 2 — Sharding & Autoscaler):** Sửa [lab/s2/shard.py](../../lab/s2/shard.py) bằng khóa `parcel_id` đầy đủ + `hashlib.blake2b` xác định (`6,000/6,000` đúng 1 lần, imbalance `1.03×`). Cài đặt `policy_queue(obs, mem)` trong [lab/s2/policy.py](../../lab/s2/policy.py) theo bảo toàn hàng đợi + dự phóng cold start và chạy so sánh với `policy_cpu` dùng **`T_cold_s = 16.91 s` thật từ `results/s1.json`** (`p95 wait` giảm từ `97.0 s → 3.0 s`, chi phí giảm `17.7×`), kèm chạy `--live` 60 s và export `results/s2.json`.
5. **CP5 (Section 3 — Scale 100×):** Thiết kế hạ tầng 4 tầng (`api-gateway`, `lab-parser-worker`, `vision-ocr-classifier`, `llm-explainer`) cho ứng dụng **VMEC-05 — AI Agent giải thích kết quả xét nghiệm bằng ngôn ngữ dễ hiểu cho bệnh nhân** ở quy mô `20` peak RPS (~345,600 phiếu/ngày), kèm kiểm chứng VRAM L4, 3 Kubernetes manifest hợp lệ, 4 failure mode đặc thù và phân tích chi phí/đánh đổi.

- **Giới hạn bằng chứng:** Các số liệu tải ở Section 3 (`peak_rps = 20`, `peak_to_avg = 5`, giá L4 `$0.80/GPU-giờ`, thông lượng LLM `3.5 req/s`) là **giả định thiết kế** có nguồn/giải thích rõ ràng (không dùng dữ liệu bệnh nhân thật và không triển khai cụm Kubernetes thực tế). Ngưỡng điểm S1 trong `grader/thresholds.py` hiện đang đánh dấu `GPU_THRESHOLDS_CALIBRATED = False`.

---

## 3. Kết quả và bằng chứng

### S1 — Một GPU (NVIDIA L4)
- Phân tích stack phần cứng–phần mềm: [submission/s1/STACK.md](../../submission/s1/STACK.md)
- Nhật ký tối ưu & giải thích từng tag (gồm lượt `workers8` không giúp ích): [submission/s1/OPTIMISE.md](../../submission/s1/OPTIMISE.md)
- File xuất đầu ra cho S2/S3: [results/s1.json](../../results/s1.json) (`source: bench_compile.json`, `X_gpu_img_s = 49,946.35`, `p95_ms = 2.81`, `T_cold_s = 16.91`, `valid = true`)
- Bằng chứng môi trường & profiler: [results/env.json](../../results/env.json), [results/s1/profile_baseline_summary.json](../../results/s1/profile_baseline_summary.json)
- Raw benchmark của tất cả 10 tag (mỗi tag có commit tương ứng khớp `pipeline_sha`):
  - Baseline: [bench_baseline.json](../../results/s1/bench_baseline.json) (`240c45a`)
  - Các tag tối ưu: [workers4](../../results/s1/bench_workers4.json) (`e144bcf`), [batch](../../results/s1/bench_batch.json) (`6543e65`), [gpu_preproc](../../results/s1/bench_gpu_preproc.json) (`a0e5ffa`), [amp_fp16](../../results/s1/bench_amp_fp16.json) (`3e70e6d`), [channels_last](../../results/s1/bench_channels_last.json) (`f5a6a9e`), [workers8](../../results/s1/bench_workers8.json) (`7ea6af2` — giảm hiệu năng `-25%`), [workers0](../../results/s1/bench_workers0.json) (`3c23359`), [no_sync](../../results/s1/bench_no_sync.json) (`553ecf7`), [compile](../../results/s1/bench_compile.json) (`2e28531` — **tag được export**).

### S2 — Cụm worker trên laptop
- Dự đoán ban đầu (lưu và commit tại `2565242` **trước** matrix): [submission/s2/predictions.yaml](../../submission/s2/predictions.yaml)
- Phân tích đầy đủ (dự đoán vs đo, Amdahl `s = 0.3626`, sharding, so sánh `policy_cpu` vs `policy_queue`): [submission/s2/FINDINGS.md](../../submission/s2/FINDINGS.md)
- File tổng hợp xuất ra cho S3: [results/s2.json](../../results/s2.json)
- Code đã sửa: [demo_spawn.py](../../lab/s2/demo_spawn.py), [executors.py](../../lab/s2/executors.py), [shard.py](../../lab/s2/shard.py), [policy.py](../../lab/s2/policy.py)
- Raw JSON bằng chứng: [matrix.json](../../results/s2/matrix.json) (`12/12` ô), [scale_w1_processes.json](../../results/s2/scale_w1_processes.json), [shard.json](../../results/s2/shard.json) (`imbalance = 1.03×`, `0` mất/trùng), [autoscale_cpu_sim.json](../../results/s2/autoscale_cpu_sim.json) (`p95 = 97.0 s`, `cost = 12,962.4`), [autoscale_queue_sim.json](../../results/s2/autoscale_queue_sim.json) (`p95 = 3.0 s`, `cost = 732.6`), [autoscale_queue_live.json](../../results/s2/autoscale_queue_live.json) (`927/927` served, `0` unserved).

### S3 — Thiết kế scale 100× (VMEC-05)
- Ứng dụng được chọn: **VMEC-05 — AI Agent Giải Thích Kết Quả Xét Nghiệm Cho Bệnh Nhân** (hạ tầng 4 tầng: `api-gateway`, `lab-parser-worker`, `vision-ocr-classifier`, `llm-explainer`).
- Thông số định lượng máy chấm đọc: [submission/s3/design.yaml](../../submission/s3/design.yaml)
- Tài liệu thiết kế trả lời đủ 8 câu hỏi (Mục 1–8): [submission/s3/DESIGN.md](../../submission/s3/DESIGN.md)
- 3 file Kubernetes manifest hợp lệ:
  - [01-llm-explainer-deployment.yaml](../../submission/s3/manifests/01-llm-explainer-deployment.yaml)
  - [02-vision-ocr-deployment.yaml](../../submission/s3/manifests/02-vision-ocr-deployment.yaml)
  - [03-keda-queue-autoscaling.yaml](../../submission/s3/manifests/03-keda-queue-autoscaling.yaml)

---

## 4. Quyết định kỹ thuật nổi bật & chuẩn bị vấn đáp 2 phút

1. **Dời tiền xử lý ảnh lên GPU (`a0e5ffa`) rồi tắt `NUM_WORKERS` (`3c23359`):**
   - Ban đầu ở baseline, CPU PIL resize chiếm `6.36 ms/bước` nên `workers4` giúp tăng infer `1.44×`. Tuy nhiên sau khi chuyển resize/normalize lên GPU và truyền tensor `uint8` 32×32 (nhỏ hơn `16×`), `workers8` lại làm infer tụt `-25%` (`12,545 → 9,394 img/s`), và đặt `NUM_WORKERS = 0` giúp infer nhảy vọt **`4×` lên `48,885 img/s`** nhờ loại bỏ ~`120 ms` overhead khởi tạo worker process trên tập in-memory 34 MB.
2. **Chọn export `compile` (`2e28531`) thay vì `workers0`:**
   - `compile` đạt đỉnh steady-state (`49,946 img/s = 26.15×`, `p95 = 2.81 ms`, train `3,737 img/s = 4.10×`, `agreement = 0.9975`) đồng thời bộc lộ rõ đánh đổi `T_cold_s = 16.91 s` (gấp `89×` so với `0.19 s` của `workers0`), tạo đầu vào thực tế cho autoscaler S2 và cold-start headroom S3.
3. **Con số sẵn sàng bảo vệ trong vấn đáp 2 phút:**
   - **Con số:** `cost = 732.6` (với `p95_wait_s = 3.0 s`, `worker_seconds = 710.0`, `late_task_seconds = 113.0`) của `policy_queue` so với `cost = 12,962.4` (`p95_wait_s = 97.0 s`) của `policy_cpu`.
   - **Nguồn & đơn vị:** Đo từ `python run.py s2 autoscale --policy queue` ([autoscale_queue_sim.json](../../results/s2/autoscale_queue_sim.json)) trên trace `seed = 1210` (sinh từ MSSV `2A202603495`), với `T_cold_s = 16.91 s` lấy trực tiếp từ [results/s1.json](../../results/s1.json). Đơn vị của `cost` là **worker-giây quy đổi** (`worker_seconds + 0.2 × late_task_seconds`).
   - **Tác động khi đổi điều kiện đầu vào:** Nếu `T_cold_s` tăng từ `16.91 s` lên `40 s` (giống kịch bản public seed `11/40`, `12/40`), `policy_queue` tự động giảm target utilisation $\rho$ và mở rộng cửa sổ dự phóng `lookahead` + `down_window`, giữ chi phí ở mức `0.40×–0.51×` so với policy tham chiếu của đề bài; nếu `T_cold_s` giảm xuống `0.19 s` (như tag `workers0`), worker mới sẵn sàng gần như tức thì nên `p95_wait_s` tiệm cận `0–1 s` và không còn cần giữ nhiều pod chờ trước.

---

## 5. Khó khăn thực tế và cách xử lý

1. **Laptop local không có GPU NVIDIA rời (chỉ có Intel Iris Xe Graphics):**
   - *Xử lý:* Thực hiện toàn bộ CP1 phần GPU và CP2 trên Google Colab Pro (**NVIDIA L4**), sau đó tải gói JSON nguyên bản (`s1_evidence.zip`, đối chiếu SHA-256 khớp byte-for-byte) về repo local và ngắt runtime L4 ngay sau khi đo (chỉ tiêu tốn `1.4 / 200` compute units).
2. **Colab T4 miễn phí tạm hết tài nguyên (`AssignFailure [4]`):**
   - *Dấu hiệu:* `CreateAssignment` trả về HTTP 400 `Precondition check failed` khi thử T4.
   - *Xử lý:* Chuyển sang **NVIDIA L4** từ gói Colab Pro sẵn có (không dùng fixture, không dùng CPU giả lập).
3. **Lỗi Windows `spawn` và `lambda` không pickle được ở CP3:**
   - *Dấu hiệu:* `demo_spawn.py` tạo vòng lặp sinh process con đệ quy khi import dưới `spawn`; `run_processes` dùng `lambda` bị `PicklingError`.
   - *Xử lý:* Bọc khởi tạo pool trong `if __name__ == "__main__":` và dùng hàm top-level `_call_star` cùng `mp.get_context("spawn")`, kiểm tra lại bằng `run.py s2 spawn` và `run.py s2 matrix` đạt `12/12`.
4. **Cảnh báo `core.autocrlf = true` trên Windows với `FROZEN.sha256`:**
   - *Xử lý:* Tuyệt đối không mở/lưu lại các file `FROZEN`; luôn chạy xác minh lại toàn bộ 15 mã băm SHA-256 trước khi commit và push.

---

## 6. Tự đánh giá & khai báo sử dụng công cụ AI

### Đối chiếu CP1–CP5 và kết quả tự kiểm
- `python run.py status`: **`14/14`** (đủ toàn bộ hạng mục `pre`, `s1`, `s2`, `s3`).
- `python run.py s3 check`: **`26/26 checks pass`**.
- `python run.py grade`: **`67/67 scripted`** (`25/25` S1 + `30/30` S2 + `12/12` S3).
  - *Lưu ý:* Điểm `67/67` chỉ là **ước tính phần script công khai** (`GPU_THRESHOLDS_CALIBRATED = False` theo [RUBRIC.md](../../RUBRIC.md)); còn **33 điểm TA chấm nội dung + vấn đáp 2 phút** cùng lượt chấm chính thức trên seed ẩn và máy sạch chưa tính.
- Kiểm thử hồi quy: `unittest` **11/11 OK**, `pytest` **11/11 passed**.
- Toàn vẹn khóa: `FROZEN.sha256` **15/15 OK**.

### Khai báo sử dụng công cụ AI (theo [RULES.md](../../RULES.md))
- **Công cụ sử dụng:** Trợ lý AI lập trình (Antigravity / Gemini) hỗ trợ trong quá trình thực hành.
- **Mục đích sử dụng:** Giải thích khái niệm GPU stack, profiler, GIL/`spawn`, queueing theory cho `policy_queue`; hỗ trợ gợi ý/triển khai các thay đổi mã nguồn trong phạm vi 5 file được phép; tự động hóa thao tác chạy lệnh đo thật trên Google Colab NVIDIA L4 và laptop; hỗ trợ biên tập/kiểm tra nhất quán công thức toán học và cấu trúc YAML cho các tài liệu phân tích/thiết kế dựa trên **100% số đo thật** từ môi trường của học viên.
- **Phần tự kiểm chứng:** Học viên tự chọn và điền 9 dự đoán gốc + lý do trong `submission/s2/predictions.yaml` trước khi đo matrix, tự xác nhận lựa chọn GPU Colab L4, trực tiếp kiểm chứng toàn bộ số đo thực tế (`env.json`, `bench_*.json`, `matrix.json`, `shard.json`, `autoscale_*.json`), rà soát lại các tài liệu `STACK.md`, `OPTIMISE.md`, `FINDINGS.md`, `DESIGN.md`, `manifests/` và chịu trách nhiệm giải thích mọi con số trong vấn đáp 2 phút.

---

## 7. Tài liệu tham khảo

- Tài liệu chính thức trong repo đề bài: [README.md](../../README.md), [RULES.md](../../RULES.md), [CHECKPOINTS.md](../../CHECKPOINTS.md), [RUBRIC.md](../../RUBRIC.md), [SUBMISSION.md](../../SUBMISSION.md), [docs/setup.md](../../docs/setup.md), [docs/s1-gpu.md](../../docs/s1-gpu.md), [docs/s2-cluster.md](../../docs/s2-cluster.md), [docs/s3-design.md](../../docs/s3-design.md).
- PyTorch Documentation — Automatic Mixed Precision (`torch.amp`), Memory Format (`channels_last`), `torch.compile`: https://pytorch.org/docs/stable/
- Python Standard Library Documentation — `multiprocessing` (`spawn`), `concurrent.futures`, `asyncio.Semaphore`, `hashlib.blake2b`: https://docs.python.org/3/library/
- Kubernetes Documentation (Probes, GPU Scheduling, PodDisruptionBudget, ResourceQuota) & KEDA ScaledObject: https://kubernetes.io/docs/ và https://keda.sh/docs/
- vLLM Documentation (PagedAttention, FP8 quantization, Prometheus metrics `vllm:num_requests_waiting`, `vllm:gpu_cache_usage_perc`): https://docs.vllm.ai/
