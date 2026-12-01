# Section 1 · GPU Profiling & Optimization Log

- **Phần cứng đo thực tế:** `NVIDIA L4` (23,034 MiB VRAM, `sm_89`, Driver `580.82.07`, CUDA `13.0`, PyTorch `2.14.1+cu130`, 12 vCPUs) trên Google Colab Pro.
- **File code tối ưu duy nhất:** [lab/s1/pipeline.py](../../lab/s1/pipeline.py) (toàn bộ 15/15 file trong `FROZEN.sha256` giữ nguyên vẹn).
- **Bằng chứng gốc:** [results/env.json](../../results/env.json), [results/s1/profile_baseline_summary.json](../../results/s1/profile_baseline_summary.json), 10 file `results/s1/bench_*.json`, và file xuất [results/s1.json](../../results/s1.json).

---

## 1. Đo và phân tích Baseline trước khi sửa code

Lệnh đã chạy: `python run.py s1 profile --tag baseline` và `python run.py s1 bench --tag baseline` (commit `240c45a`, `pipeline_sha = 39106c29a962b173`).

### Bằng chứng từ Profiler (`results/s1/profile_baseline_summary.json`)
- **Tổng thời gian 35 bước active:** `Self CPU time total = 1.114 s` so với `Self CUDA time total = 206.860 ms`.
- **Trung vị mỗi bước training:**
  - Chờ dữ liệu (`data_wait_ms`): **`6.36 ms`** (~26% thời gian mỗi bước)
  - Chuyển dữ liệu + tính toán (`compute_ms`): **`18.23 ms`** (~74% thời gian mỗi bước)
  - Tuy nhiên thời gian CUDA kernel thực sự trung bình mỗi bước chỉ `206.86 ms / 35 ≈ 5.91 ms` (trong đó forward `aten::conv2d` chỉ `0.81 ms/bước`!).
- **Chẩn đoán nút thắt trước khi sửa:**
  1. **GPU bị bỏ đói nặng (>80% thời gian rảnh):** `Self CPU` gấp **5.4×** `Self CUDA`.
  2. **Nút thắt dữ liệu trên CPU (`NUM_WORKERS = 0` + PIL từng ảnh):** Luồng chính CPU vừa chạy `Image.fromarray(...).resize((64, 64), BILINEAR)` vừa `ToTensor` + `Normalize` tuần tự từng ảnh, tạo ra `6.36 ms/bước` chờ dữ liệu.
  3. **Batch quá nhỏ (`BATCH_SIZE = 16`, `INFER_BATCH = 16`) + đồng bộ `.item()` từng bước:** 1 epoch phải chạy 625 bước (infer 125 bước) trên GPU L4 24 GB — chi phí dispatch kernel Python/CPU và đồng bộ CPU↔GPU chiếm phần lớn `18.23 ms` trong khi GPU chỉ tính ~`5.9 ms`.
  4. **Chưa tận dụng FP16 Tensor Core & tối ưu bố cục bộ nhớ của Ada Lovelace (`sm_89`)** và chưa kiểm nghiệm biên dịch đồ thị (`torch.compile`).

### Số đo Baseline (`results/s1/bench_baseline.json`)
- **Train:** `911.4 img/s` (`10.97 s/epoch`, `625` steps, `loss_tail_mean = 1.8364`)
- **Infer:** `1,909.9 img/s` (`batch = 16`, `p50 = 2.87 ms`, `p95 = 3.11 ms`, `cold_start = 0.20 s`, `agreement = 1.0000`)
- **Ngưỡng bảo toàn (guards):** `agreement >= 0.98`, `loss_tail_mean <= 1.15 × 1.8364 = 2.1119`.

---

## 2. Bảng tổng hợp toàn bộ 10 lượt đo thực tế (mỗi lượt đổi đúng 1 yếu tố)

| Tag | Commit | `pipeline_sha` | Thay đổi duy nhất | Train (img/s) | Speed-up Train | Loss tail | Infer (img/s) | Speed-up Infer | p50 (ms) | p95 (ms) | Cold (s) | Agree |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline` | `240c45a` | `39106c29a962b173` | Code gốc | 911 | 1.00× | 1.8364 | 1,910 | 1.00× | 2.87 | 3.11 | 0.20 | 1.0000 |
| `workers4` | `e144bcf` | `f37946bd55b1c085` | `NUM_WORKERS: 0 → 4` | 1,130 | 1.24× | 1.8800 | 2,747 | 1.44× | 2.98 | 5.27 | 0.27 | 1.0000 |
| `batch` | `6543e65` | `308ebb87900f81d3` | `BATCH_SIZE: 16→64`, `INFER_BATCH: 16→256` | 3,251 | 3.57× | 1.6796 | 5,506 | 2.88× | 8.74 | 9.21 | 0.38 | 1.0000 |
| `gpu_preproc` | `a0e5ffa` | `b4c780e12df56308` | Chuyển resize/normalize từ CPU PIL lên GPU (`uint8`) | 3,280 | 3.60× | 1.6161 | 10,861 | 5.69× | 8.37 | 8.93 | 0.27 | 0.9960 |
| `amp_fp16` | `3e70e6d` | `d0c4b62ef8ea8341` | Mixed precision FP16 (`autocast` + `GradScaler`) | 2,958 | 3.25× | 1.6232 | 13,302 | 6.96× | 4.19 | 7.40 | 0.32 | 0.9980 |
| `channels_last` | `f5a6a9e` | `f5e46127c491fa38` | Chuyển model & tensor sang `torch.channels_last` | 3,284 | 3.60× | 1.6232 | 12,545 | 6.57× | 4.69 | 6.90 | 0.28 | 0.9980 |
| **`workers8`** | `7ea6af2` | `7429e829c72f7fcc` | `NUM_WORKERS: 4 → 8` *(không giúp ích — giảm tốc!)* | 3,296 | 3.62× | 1.6232 | **9,394** | **4.92×** | 3.66 | 6.66 | 0.33 | 0.9980 |
| `workers0` | `3c23359` | `8e61fac1ad452e92` | `NUM_WORKERS: 4 → 0` (trên nền `channels_last`) | 3,633 | 3.99× | 1.6232 | 48,885 | 25.60× | 3.32 | 3.42 | 0.19 | 0.9980 |
| `no_sync` | `553ecf7` | `cf7bc24f2d52b6d0` | Bỏ `loss.item()` sync từng bước, gom cuối epoch | 3,609 | 3.96× | 1.6232 | 47,337 | 24.78× | 3.46 | 3.54 | 0.19 | 0.9980 |
| **`compile`** *(exported)* | `2e28531` | `23685c2f7cb92150` | Thêm `torch.compile(model)` ở `prepare_for_inference` | **3,737** | **4.10×** | **1.6232** | **49,946** | **26.15×** | **2.51** | **2.81** | **16.91** | **0.9975** |

Tất cả 9 lượt tối ưu đều đạt `valid: true`, `agreement >= 0.996 >= 0.98` và `loss_tail_mean <= 1.8800 <= 2.1119`.

---

## 3. Nhật ký từng lượt tối ưu (Nút thắt → Đổi gì → Trước/Sau → Vì sao)

### Lượt 1 · `workers4` (`results/s1/bench_workers4.json`)
- **Nút thắt thấy ở profile:** `data_wait_ms = 6.36 ms/bước` (26% tổng thời gian) do luồng CPU chính tự chạy PIL resize và `ToTensor`/`Normalize` tuần tự với `NUM_WORKERS = 0`.
- **Đổi gì:** Chỉ đổi `NUM_WORKERS = 0` → `4` (trên máy 12 vCPUs).
- **Trước → Sau:** Train `911 → 1,130 img/s` (`+24%`, epoch `10.97s → 8.85s`), Infer `1,910 → 2,747 img/s` (`+44%`), p95 `3.11 → 5.27 ms`, cold `0.20 → 0.27 s`, agreement `1.000`.
- **Vì sao:** 4 tiến trình con thực hiện tiền xử lý PIL song song và nạp sẵn batch vào hàng đợi trong lúc GPU đang tính bước trước, che đi phần lớn `6.36 ms` chờ dữ liệu. Tuy nhiên vẫn bị giới hạn bởi batch 16 quá nhỏ.

### Lượt 2 · `batch` (`results/s1/bench_batch.json`)
- **Nút thắt:** `Self CPU = 1.114s` vs `Self CUDA = 0.207s`; batch 16 tạo 625 bước/epoch (125 bước infer), khiến chi phí phóng kernel trên CPU lấn át thời gian tính của L4.
- **Đổi gì:** Trên nền `workers4`, chỉ đổi `BATCH_SIZE: 16 → 64` và `INFER_BATCH: 16 → 256` (giữ `BATCH_SIZE = 64` để vẫn có 157 bước cập nhật SGD/epoch, tránh hỏng hội tụ loss).
- **Trước → Sau:** Train `1,130 → 3,251 img/s` (**`3.57×`** baseline, loss giảm đẹp `1.8800 → 1.6796`); Infer `2,747 → 5,506 img/s` (**`2.88×`** baseline), p95 `5.27 → 9.21 ms`, cold `0.27 → 0.38 s`, agreement `1.000`.
- **Vì sao:** Tăng kích thước batch giảm số lần phóng kernel 4× (train) và 16× (infer), giúp phân bổ công việc lên nhiều SM của L4 hơn. Đây là bước minh họa rõ **đánh đổi throughput vs latency**: thông lượng infer tăng gấp đôi (`2,747 → 5,506 img/s`) nhưng độ trễ mỗi batch p95 tăng từ `5.27 ms` lên `9.21 ms` (vẫn rất nhỏ so với SLO 200 ms).

### Lượt 3 · `gpu_preproc` (`results/s1/bench_gpu_preproc.json`)
- **Nút thắt:** Ở `batch`, infer đạt `5,506 img/s` (`2,000 / 5,506 = 363 ms`), trong khi 8 batch GPU thực tế chỉ tốn ~`8 × 8.74 ms = 70 ms` — nghĩa là **~290 ms vẫn bị kẹt ở CPU PIL resize 32×32 → 64×64 và truyền `float32` (64×64×3×4 B = 49 KB/ảnh) qua PCIe**.
- **Đổi gì:** Trên nền `batch`, chuyển toàn bộ `resize` (`F.interpolate` bilinear) và chuẩn hóa (`(x/255 - mean)/std`) từ `ParcelImages.__getitem__` lên GPU; truyền tensor `uint8` 32×32×3 (3 KB/ảnh — **nhỏ hơn 16×** qua PCIe!).
- **Trước → Sau:** Train `3,251 → 3,280 img/s` (`3.60×`, loss `1.6161`); Infer **`5,506 → 10,861 img/s` (nhảy gần 2×, đạt `5.69×` baseline!)**, p95 `9.21 → 8.93 ms`, cold `0.38 → 0.27 s`, agreement `0.9960` (`>= 0.98`).
- **Vì sao:** Gỡ bỏ nút thắt PIL đơn luồng trên CPU và giảm 16× băng thông Host→Device giúp inference tăng vọt. Riêng training chỉ nhích nhẹ vì với `BATCH_SIZE = 64`, 4 worker CPU trước đó đã gần che kịp tiền xử lý trong lúc GPU chạy backward FP32.

### Lượt 4 · `amp_fp16` (`results/s1/bench_amp_fp16.json`)
- **Nút thắt:** Sau khi gỡ PIL, mỗi batch infer 256 ảnh vẫn tốn `p50 = 8.37 ms` vì toàn bộ conv2d chạy FP32, chưa kích hoạt Tensor Core FP16 của L4 (`sm_89`).
- **Đổi gì:** Trên nền `gpu_preproc`, chỉ thêm `torch.amp.autocast("cuda", dtype=torch.float16)` + `torch.amp.GradScaler("cuda")` khi train và `autocast(float16)` khi infer.
- **Trước → Sau:** Infer `10,861 → 13,302 img/s` (`6.96×` baseline), **`p50` giảm đúng một nửa `8.37 → 4.19 ms`**!, p95 `8.93 → 7.40 ms`, agreement `0.9980`. Ngược lại, **train giảm nhẹ `3,280 → 2,958 img/s`** (`loss = 1.6232`).
- **Vì sao:** Ở inference (`batch=256`), Tensor Core FP16 giảm mạnh thời gian compute/memory bandwidth (`p50` giảm 50%). Ở training (`batch=64` ảnh nhỏ 64×64), kernel đã rất ngắn nên chi phí quản lý `GradScaler` (scale/unscale/kiểm tra `inf/nan` đồng bộ) tạm thời lớn hơn phần tiết kiệm tính toán ở FP16.

### Lượt 5 · `channels_last` (`results/s1/bench_channels_last.json`)
- **Nút thắt:** Kernel Tensor Core FP16 trong cuDNN hoạt động tối ưu nhất với bố cục bộ nhớ NHWC (`channels_last`); dùng mặc định NCHW buộc cuDNN phải hoán vị layout nội bộ.
- **Đổi gì:** Trên nền `amp_fp16`, chỉ chuyển model và input sang `memory_format=torch.channels_last`.
- **Trước → Sau:** Train phục hồi mạnh `2,958 → 3,284 img/s` (`+11%`, `3.60×` baseline); Infer `13,302 → 12,545 img/s` nhưng **p95 giảm `7.40 → 6.90 ms`**, cold `0.32 → 0.28 s`, agreement `0.9980`.
- **Vì sao:** Bố cục `channels_last` tăng tốc rõ các lớp conv backward/forward khi train (+11%) và giảm đuôi p95 inference (`7.40 → 6.90 ms`). Tổng `img/s` inference lúc này gần như không tăng thêm vì phần thời gian ngoài GPU compute (`~125 ms` trên tổng `159 ms`) lại bị chi phối bởi overhead `DataLoader(num_workers=4)`.

### Lượt 6 · `workers8` — Thay đổi KHÔNG giúp ích / giảm hiệu năng thực tế (`results/s1/bench_workers8.json`)
- **Giả thuyết kiểm chứng:** Liệu tăng `NUM_WORKERS` từ `4` lên `8` (máy có 12 vCPUs) có giúp nạp batch nhanh hơn không?
- **Đổi gì:** Trên nền `channels_last`, chỉ đổi `NUM_WORKERS: 4 → 8`.
- **Trước → Sau:** Train gần như đi ngang `3,284 → 3,296 img/s` (`+0.4%`); **Infer tụt mạnh từ `12,545 → 9,394 img/s` (`-25.1%`, từ `6.57×` rơi xuống `4.92×`!)**, cold tăng `0.28 → 0.33 s`.
- **Vì sao thay đổi này không giúp ích mà còn làm chậm đi:** Sau bước `gpu_preproc`, `Dataset` chỉ còn cắt mảng NumPy 34 MB đã nằm sẵn trong RAM (gần như 0 ms CPU). Với inference chỉ có đúng **8 batch** (2,000 ảnh / 256), việc khởi động 8 tiến trình worker DataLoader, thiết lập hàng đợi IPC và sao chép tensor qua shared memory tốn thêm ~`55 ms` overhead — lớn hơn toàn bộ thời gian GPU tính (`~30 ms`)! Đây là minh chứng thực nghiệm rằng **một tối ưu hữu ích ở giai đoạn trước (`workers4` khi còn PIL trên CPU) có thể trở thành nút thắt mới khi nút thắt gốc đã được dời lên GPU**.

### Lượt 7 · `workers0` (`results/s1/bench_workers0.json`)
- **Nút thắt lộ diện từ `workers8`:** Ở `channels_last`, `8 batches × 4.69 ms ≈ 37.5 ms` GPU compute nhưng tổng vòng lặp infer mất `2,000 / 12,545 = 159 ms` → hơn **120 ms** là chi phí spawn/IPC của `NUM_WORKERS = 4`!
- **Đổi gì:** Quay lại nền `channels_last` (bỏ `workers8`), chỉ đổi `NUM_WORKERS: 4 → 0` để đọc trực tiếp mảng `uint8` trong RAM mà không sinh worker process.
- **Trước → Sau:** Train nhảy từ `3,284 → 3,633 img/s` (**`3.99×`** baseline, `2.75 s/epoch`); **Infer bùng nổ gần 4× từ `12,545 → 48,885 img/s` (`25.60×` baseline!!)**, p50 `4.69 → 3.32 ms`, p95 `6.90 → 3.42 ms`, cold `0.28 → 0.19 s`, agreement `0.9980`.
- **Vì sao:** Loại bỏ hoàn toàn chi phí khởi tạo process và truyền IPC cho tập dữ liệu nhỏ đã nằm sẵn trong RAM, giúp thời gian vòng lặp inference giảm từ `159 ms` xuống còn **`40.9 ms`** (sát sát thời gian GPU compute thuần `8 × 3.32 ms ≈ 26.6 ms` + truyền PCIe `uint8`).

### Lượt 8 · `no_sync` (`results/s1/bench_no_sync.json`)
- **Nút thắt kiểm chứng:** `train_one_epoch` vẫn gọi `loss.item()` đồng bộ CPU↔GPU 157 lần mỗi epoch.
- **Đổi gì:** Trên nền `workers0`, gom `loss.detach()` vào list trên GPU, dùng `opt.zero_grad(set_to_none=True)` và chỉ gọi `.cpu().tolist()` đúng 1 lần cuối epoch.
- **Trước → Sau:** Train `3,633 → 3,609 img/s` (`-0.7%`, nằm trong sai số đo), Infer `48,885 → 47,337 img/s` (`24.78×`), p95 `3.54 ms`, cold `0.19 s`.
- **Vì sao:** Với `BATCH_SIZE = 64` (chỉ 157 bước) và `GradScaler.step(opt)` vốn đã phải đồng bộ `found_inf` giữa GPU và CPU ở mỗi bước để quyết định có bỏ qua bước cập nhật hay không, việc bỏ riêng `loss.item()` không giảm thêm số điểm đồng bộ thực tế trong AMP training.

### Lượt 9 · `compile` (`results/s1/bench_compile.json` — **Tag được export**)
- **Nút thắt:** Ở `no_sync`, mỗi batch inference 256 ảnh vẫn phóng hàng chục kernel ResNet-18 rời rạc (`p50 = 3.46 ms`, `p95 = 3.54 ms`).
- **Đổi gì:** Trên nền `no_sync`, chỉ thêm `torch.compile(model)` trong `prepare_for_inference`.
- **Trước → Sau:**
  - Train: **`3,737 img/s` (`4.10×` baseline)**, `epoch = 2.68 s`, `loss_tail_mean = 1.6232`
  - Infer: **`49,946 img/s` (`26.15×` baseline)**, **`p50` giảm từ `3.46 → 2.51 ms` (-27%)**, **`p95` giảm từ `3.54 → 2.81 ms` (-21%, thấp nhất mọi tag — thậm chí thấp hơn cả baseline batch 16 `3.11 ms`!)**, agreement `0.9975`.
  - **Đánh đổi lớn nhất — Cold start:** `cold_start_s` tăng từ **`0.19 s` → `16.91 s` (gấp 89×!)** do TorchInductor biên dịch đồ thị + sinh kernel Triton trong lần chạy đầu tiên (pass 1).

---

## 4. Lựa chọn tag export (`results/s1.json`) và tự kiểm

Đã chạy `python run.py s1 export --tag compile`:
- **Lý do chọn `compile`:** Đạt hiệu năng trạng thái ổn định (steady-state) tốt nhất trên toàn bộ tiêu chí: thông lượng inference cao nhất (`49,946 img/s`, `26.15×`), độ trễ đuôi thấp nhất (`p95 = 2.81 ms`), tốc độ train cao nhất (`3,737 img/s`, `4.10×`), `loss_tail_mean = 1.6232` tốt hơn baseline (`1.8364`) và `agreement = 0.9975 >= 0.98`. Đồng thời `T_cold_s = 16.91 s` phản ánh chân thực chi phí khởi động/compile của một pod GPU tối ưu hóa ngoài thực tế, trở thành đầu vào có ý nghĩa trực tiếp cho bài toán autoscaling (Section 2) và cold-start headroom $\lambda \cdot T_{\text{cold}}$ (Section 3).
- **Ghi nhận phương án thay thế (`workers0`):** Nếu dịch vụ chạy theo mô hình serverless hoặc bật/tắt pod rất ngắn mà không thể chịu 16.9 s cold start, `workers0` (`48,885 img/s`, `p95 = 3.42 ms`, `cold = 0.19 s`) đánh đổi chỉ ~2% thông lượng để giảm 89× thời gian khởi động.

### Trả lời 3 câu hỏi tự kiểm
1. **Nếu chỉ được sửa một thứ duy nhất:** Chọn kết hợp bỏ nút thắt dữ liệu + tăng batch (`batch` tăng train `3.57×`, infer `2.88×`; hoặc sau khi đã có GPU preproc thì gỡ `NUM_WORKERS` giúp infer nhảy `4×` từ `12,545 → 48,885 img/s`), dựa trên bằng chứng profile ban đầu (`Self CPU = 1.114 s` vs `Self CUDA = 0.207 s`, `data_wait = 6.36 ms`).
2. **Throughput tăng thì p95 latency tăng hay giảm? Chọn batch nào cho SLO 200 ms?** Khi tăng batch thuần túy (`batch`: 16 → 256), throughput tăng (`2,747 → 5,506 img/s`) nhưng p95 **tăng** (`5.27 → 9.21 ms`) do mỗi batch lớn hơn phải tính nhiều ảnh hơn. Khi kết hợp GPU preproc + FP16 + `channels_last` + `torch.compile`, p95 giảm ngược về `2.81 ms` ở `batch = 256` — với SLO `200 ms` ở Section 3, hoàn toàn có thể chọn batch lớn (64–256 đối với model nhẹ như ResNet-18, hoặc dynamic batching 4–8 đối với ảnh phiếu độ phân giải cao) miễn tổng `queue_wait + inference_p95 < 200 ms`.
3. **Cold start của hệ thống là bao nhiêu giây và gồm những phần nào?** `16.91 s` (`bench_compile.json`), gồm: nạp trọng số từ đĩa (`load_state_dict`), chuyển model lên VRAM (`to(device, channels_last)`), biên dịch đồ thị TorchInductor/Triton (`torch.compile`), và chạy batch warmup đầu tiên (`bench.py` pass 1).
