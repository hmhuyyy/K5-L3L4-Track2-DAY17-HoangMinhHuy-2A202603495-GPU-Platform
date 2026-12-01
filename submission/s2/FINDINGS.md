# Section 2 · Parallel Execution, Sharding & Autoscaler Findings

- **Môi trường đo (Laptop CPU):** Windows 11, Python `3.12.9`, Intel Core i7-1255U (`12` luồng logic), [results/local.json](../../results/local.json) (`spawn_ok: true`, `io_ok: true`, `suggested_n_workers: 8`).
- **Bằng chứng gốc:** [predictions.yaml](predictions.yaml) (commit `2565242` lưu **trước** khi đo matrix), [matrix.json](../../results/s2/matrix.json) (commit `6cf08b9`), [scale_w1_processes.json](../../results/s2/scale_w1_processes.json), [shard.json](../../results/s2/shard.json), [autoscale_cpu_sim.json](../../results/s2/autoscale_cpu_sim.json), [autoscale_queue_sim.json](../../results/s2/autoscale_queue_sim.json), [autoscale_queue_live.json](../../results/s2/autoscale_queue_live.json), và [results/s2.json](../../results/s2.json).

---

## 1. Dự đoán ban đầu vs Kết quả đo Matrix (`n_workers = 8`)

Dự đoán gốc trong [submission/s2/predictions.yaml](predictions.yaml) được commit tại `2565242` trước khi chạy `python run.py s2 matrix` (kiểm tra khớp `predictions_mtime <= matrix.time` và `predictions_sha`). Toàn bộ **12/12 ô** chạy thành công sau khi sửa [demo_spawn.py](../../lab/s2/demo_spawn.py) (`if __name__ == "__main__":`) và [executors.py](../../lab/s2/executors.py) (top-level `_call_star` picklable dưới `spawn`, và `run_async` dùng `asyncio.Semaphore(n)` + `asyncio.gather`).

| Workload | Bản chất | Mode | Thời gian (s) | Speed-up đo thực tế | Dự đoán của tôi | Sai lệch |
|---|---|---|---:|---:|---:|---|
| **W1** (`w1_route_cost`) | Python thuần, CPU-bound, giữ GIL | `sequential` | 1.63 | 1.00× | (mốc 1.0×) | — |
| W1 | | `threads` | 1.48 | **1.10×** | 0.8× | Gần đúng (~1×) |
| W1 | | `processes` | 0.88 | **1.86×** | 3.0× | **Đoán cao hơn thực tế** |
| W1 | | `async` | 1.62 | **1.00×** | 0.9× | Khớp bản chất |
| **W2** (`w2_checksum`) | `sha256` 160 MB, thư viện C nhả GIL | `sequential` | 1.51 | 1.00× | (mốc 1.0×) | — |
| W2 | | `threads` | 0.27 | **5.62×** | 3.0× | **Đoán thấp hơn thực tế** |
| W2 | | `processes` | 0.72 | **2.10×** | 3.0× | **Đoán cao hơn thực tế** |
| W2 | | `async` | 1.97 | **0.77×** | 0.9× | Khớp hướng (<1×) |
| **W3** (`w3_remote_call`) | Socket cục bộ độ trễ 60 ms, IO-bound | `sequential` | 7.63 | 1.00× | (mốc 1.0×) | — |
| W3 | | `threads` | 0.93 | **8.21×** | 7.0× | Cao hơn nhẹ so với dự đoán |
| W3 | | `processes` | 1.36 | **5.62×** | 6.0× | Rất sát dự đoán |
| W3 | | `async` | 0.91 | **8.41×** | 7.0× | Cao hơn nhẹ so với dự đoán |

### Giải thích các ô đoán lệch đáng chú ý
1. **W1 / `processes` (đoán `3.0×` vs đo `1.86×`):** Dù mỗi process vượt qua GIL, trên Windows phương thức `spawn` bắt buộc khởi động 8 tiến trình Python hoàn toàn mới, import lại module và truyền tác vụ qua pickle. Với tổng tải tuần tự ngắn (`1.63 s`), chỉ riêng chi phí `spawn` + dọn pool đã tốn khoảng `0.5–0.6 s` cố định, kéo speed-up thực tế xuống `1.86×`.
2. **W2 / `threads` (đoán `3.0×` vs đo `5.62×`) so với W2 / `processes` (đoán `3.0×` vs đo `2.10×`):**
   - `hashlib.sha256` viết bằng C/OpenSSL **giải phóng hoàn toàn GIL** khi băm khối 1 MB × 160 lần và tận dụng nhiều nhân CPU Intel i7-1255U. Vì tạo 8 thread tốn gần như 0 ms, `threads` hoàn thành trong **`0.27 s` (`5.62×`)** — vượt xa dự đoán thận trọng `3.0×`.
   - Trái lại, `processes` tốn `0.72 s` (`2.10×`) — **chậm hơn threads 2.7×** dù tính song song như nhau, vì chi phí `spawn` 8 tiến trình trên Windows (~`0.45–0.50 s`) lớn hơn cả thời gian tính toán SHA-256 thực (`0.27 s`)!
3. **W3 / `threads` (`8.21×`) và `async` (`8.41×`) vượt nhẹ `8.0×` (đoán `7.0×`):** 96 tác vụ IO nối tiếp nhau (`sequential`) chịu 96 lần jitter lập lịch timer của Windows (`7.63 s / 96 ≈ 79.5 ms/req`, lớn hơn 60 ms danh nghĩa), trong khi chạy 8 luồng/coroutine song song gom jitter vào 12 đợt (`0.91 s / 12 ≈ 75.8 ms/đợt`), tạo ra tỷ số hơi lớn hơn `8.0×`. `async` (`0.91 s`) nhanh hơn `processes` (`1.36 s`) đúng ~`0.45 s` nhờ tránh hoàn toàn overhead `spawn`.
4. **W1 / `threads` (`1.10×`) và W2 / `async` (`0.77×`):** Cả hai đều xác nhận lý thuyết — threads không song song được bytecode Python giữ GIL (chênh `1.10×` là dao động xung nhịp Turbo Boost CPU giữa hai lượt đo), còn `async` không song song hóa được hàm C đồng bộ không có `await` (thậm chí chậm hơn do overhead quản lý coroutine).

---

## 2. Đường cong Scaling W1 (`processes`) và Định luật Amdahl

Lệnh đã chạy: `python run.py s2 scale --w w1 --mode processes --ns 1,2,4,8` ([results/s2/scale_w1_processes.json](../../results/s2/scale_w1_processes.json)).

| Số process (`n`) | Thời gian đo `T(n)` (s) | Speed-up `S(n) = T(1)/T(n)` | Hiệu suất `S(n)/n` | Phần tuần tự suy ra $s_n = \frac{1/S(n) - 1/n}{1 - 1/n}$ |
|---:|---:|---:|---:|---:|
| 1 | 1.9191 | 1.000× | 100% | — |
| 2 | 1.2931 | 1.484× | 74% | 0.348 |
| 4 | 0.9746 | 1.969× | 49% | 0.344 |
| 8 | 0.8801 | 2.180× | 27% | 0.381 |

- **Fit định luật Amdahl** $S(n) = \frac{1}{s + (1-s)/n}$ bằng bình phương tối thiểu trên `n ∈ {2, 4, 8}`:
  - **Phần tuần tự:** **`s = 0.3626`** (**36.3%**)
  - **Phần song song hóa được:** **`1 - s = 0.6374`** (**63.7%**)
  - **Trần tăng tốc lý thuyết khi $n \to \infty$:** $S_{\max} = 1 / 0.3626 \approx \mathbf{2.76\times}$
- **Giải thích bản chất kỹ thuật:**
  - Dù 16 tác vụ `w1_route_cost` độc lập về mặt thuật toán, toàn bộ quy trình `ProcessPoolExecutor` với `spawn` trên Windows có một phần chi phí không song song hóa được (~`0.5–0.65 s`): khởi động interpreter con, import module `lab.s2.*`, tuần tự hóa (pickle) tham số/kết quả qua pipe và thu gom kết quả ở tiến trình cha.
  - Khi tăng từ `n = 4` lên `n = 8`, thời gian chỉ giảm thêm `0.095 s` (`0.975 s → 0.880 s`), hiệu suất sử dụng CPU rơi từ `49%` xuống `27%` (một phần do kiến trúc lai của Intel i7-1255U chỉ có 2 P-core + 8 E-core, và bản thân chi phí `spawn` tăng dần theo số process). Vì vậy, với tác vụ ngắn (<2 s), **tăng quá 4 process mang lại lợi ích biên rất thấp**; muốn cải thiện `s`, cần giữ worker pool chạy dài hạn (amortize chi phí `spawn`) hoặc gom batch lớn hơn trước khi gửi sang worker.

---

## 3. Phân mảnh dữ liệu xác định (Deterministic Sharding)

Kết quả chạy `python run.py s2 shard` ([results/s2/shard.json](../../results/s2/shard.json)) trên 6,000 kiện hàng chia cho 4 tiến trình `spawn`:
- **Hai lỗi gốc trong starter [lab/s2/shard.py](../../lab/s2/shard.py):**
  1. `hash(key)` dùng `PYTHONHASHSEED` ngẫu nhiên riêng cho từng tiến trình `spawn` → cùng một mã kiện hàng bị các tiến trình tính ra `rank` khác nhau, gây **mất kiện** và **xử lý trùng**.
  2. `shard_key(parcel_id)` cắt theo tiền tố kho (`parcel_id.split("-")[0]`): kho `HCM` chiếm 45% và `HN` chiếm 25% số kiện → gây lệch tải nghiêm trọng (**hot-key skew**).
- **Cách sửa:** Dùng toàn bộ `parcel_id` làm khóa phân mảnh và băm xác định bằng `hashlib.blake2b(key.encode("utf-8"), digest_size=8)`.
- **Kết quả xác minh:** `processed_once = 6,000`, `duplicates = 0`, `missing = 0`, phân bố đều trên 4 rank (`{0: 1525, 1: 1447, 2: 1481, 3: 1547}`), **`imbalance = 1.03×`** (đạt tiêu chí `≤ 1.25×`).

---

## 4. So sánh Autoscaler Policy A (`policy_cpu`) vs Policy B (`policy_queue`)

Cả hai policy được chạy trên cùng trace học viên (`seed = 1210`, sinh từ MSSV `2A202603495`, tổng `1,403` tác vụ) với **`T_cold_s = 16.9056 s` lấy trực tiếp từ kết quả đo GPU NVIDIA L4 (`results/s1.json`)**, không dùng fixture.

### Bảng so sánh số đo thực tế (`seed = 1210`, `T_cold_s = 16.91 s`, SLO = `2.0 s`)

| Chỉ số | Policy A · `policy_cpu` (sim) | Policy B · `policy_queue` (sim) | Chênh lệch (B vs A) | `policy_queue --live` (60 s thật) |
|---|---:|---:|---|---:|
| `p95_wait_s` (s) | **97.0** | **3.0** | **Giảm 32.3×** | 15.69 |
| Tỷ lệ vi phạm SLO > 2 s | 90.6% | 7.8% | Giảm 82.8 điểm % | — |
| `worker_seconds` | 179.0 | 710.0 | Tăng 3.97× tài nguyên | 490 |
| `late_task_seconds` | 63,917.0 | 113.0 | **Giảm 565×** | — |
| **Tổng chi phí** (`ws + 0.2×late`) | **12,962.4** | **732.6** | **Giảm 17.7× chi phí** | — |
| Số lần đổi scale (`scale_changes`) | 0 | 6 | Phản ứng đúng nhịp burst | — |
| Tác vụ phục vụ / chưa xong | 1,403 / 0 | 1,403 / 0 | 100% hoàn thành | 927 / 0 (`unserved = 0`) |

### Phân tích bản chất & đánh đổi
1. **Vì sao `policy_cpu` thất bại hoàn toàn trên tải IO-bound?**
   - Trong `sim.py` và `cluster.py`, một worker IO-bound chạy hết công suất 100% (8 tác vụ/s) chỉ tiêu thụ khoảng **`15%` CPU** (`CPU_PER_BUSY = 0.15`), vì 88% thời gian là chờ IO (`110 ms / 125 ms`).
   - `policy_cpu` (kiểu Kubernetes HPA) chỉ scale-up khi CPU vượt ngưỡng mục tiêu `60%`. Do CPU tối đa chỉ đạt `15%`, hệ thống **đứng yên ở đúng 1 worker (`scale_changes = 0`) suốt 179 giây** trong khi hàng đợi chất đống lên tới **809 tác vụ**, đẩy `p95_wait` lên `97.0 s` và tổng phạt quá hạn lên `12,962.4`.
2. **Cách `policy_queue` ([lab/s2/policy.py](../../lab/s2/policy.py)) giải quyết bài toán hàng đợi + cold start `16.91 s`:**
   - **Ước lượng tốc độ đến $\lambda$ theo bảo toàn hàng đợi:** $\lambda_{\text{inst}} \approx \text{served} + \Delta\text{waiting}/\Delta t$ kết hợp làm mượt EWMA và độ dốc tăng tải (`slope_ewma`) để dự báo nhu cầu qua cửa sổ `cold_s`.
   - **Không đếm thiếu / không đếm hai lần worker `starting`:** Theo dõi mốc thời gian `ready_at` của từng đợt worker đang khởi động trong `mem["launches"]` và mô phỏng độ dài hàng đợi dự kiến tại `t + cold_s`. Nếu lượng worker `ready + starting` hiện tại đã đủ xả sạch hàng đợi trước khi một worker mới kịp khởi động xong, policy không gọi thêm để tránh lãng phí `worker_seconds` cho những burst ngắn hơn `T_cold`.
   - **Ổn định scale-down tỷ lệ với `T_cold`:** Tuyệt đối không giảm worker khi `waiting > 0` và giữ đỉnh khuyến nghị trong cửa sổ cooldown `down_window = clamp(0.6·cold_s + 10, 10, 30) s`, tránh vừa hạ pod lại phải trả thêm 16.9 s cold start ở đợt tải kế tiếp.
3. **Đánh đổi chi phí và khả năng tổng quát hóa:**
   - `policy_queue` chi nhiều hơn `531` worker-seconds so với `policy_cpu` (`710` vs `179`) để đổi lấy việc xóa gần như toàn bộ `63,917` task-giây trễ hạn xuống còn `113`, làm **tổng chi phí giảm 17.7×** (`12,962.4 → 732.6`).
   - Kiểm chứng trên bộ seed công khai (`grader/reference_costs.json`, gồm cả `T_cold = 10 s` và `40 s`): tỷ lệ chi phí của `policy_queue` so với reference của đề bài lần lượt là **`0.87×, 0.40×, 0.59×, 0.51×, 0.93×, 0.47×`** (trung bình `0.63×`, tất cả tốt hơn mốc chuẩn `1.0×` và vượt xa ngưỡng đạt tối đa `≤ 1.25×`), đồng thời thắng `100/100` kịch bản trên 20 seed chưa thấy (`101..120` × `cold ∈ {5,10,20,30,40} s`).
   - Trên bài chạy thật `autoscale --policy queue --live` (60 s dùng process thật trên laptop), `p95_wait = 15.69 s` cao hơn `3.0 s` của bản mô phỏng vì ở bản live ngay cả worker đầu tiên tại `t = 0` cũng phải ngủ `16.91 s` cold start (trong khi `sim.py` bắt đầu với `ready = 1`), qua đó chứng minh trực quan tầm quan trọng của việc duy trì tối thiểu `replicas_min` pod đã Ready (`readinessProbe`) trong thiết kế Kubernetes ở Section 3.
