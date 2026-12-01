# Section 1 · GPU Software & Hardware Stack

Nguồn dữ liệu môi trường đo thực tế: [results/env.json](../../results/env.json) (thu từ `python run.py check env` trên Google Colab Pro runtime NVIDIA L4, `student.txt = 2A202603495`).

## 1. Chuỗi ngăn xếp từ phần cứng đến ứng dụng (máy đo thực tế)

```text
┌─────────────────────────────────────────────────────────────────────────┐
│ Tầng 6 · Ứng dụng (Application)                                        │
│   lab/s1/pipeline.py — ResNet-18 trên 10,000 ảnh train + 2,000 test    │
├─────────────────────────────────────────────────────────────────────────┤
│ Tầng 5 · Framework & Compiler                                          │
│   PyTorch 2.14.1+cu130 · Torchvision 0.29.1+cu130 · TorchInductor      │
│   Python 3.13.16 (x86_64)                                              │
├─────────────────────────────────────────────────────────────────────────┤
│ Tầng 4 · Thư viện tăng tốc GPU (DL Libraries)                          │
│   cuDNN 92800 (9.28.0) · cuBLAS · NCCL (đóng gói theo CUDA 13.0)       │
├─────────────────────────────────────────────────────────────────────────┤
│ Tầng 3 · CUDA Runtime (User-space API)                                 │
│   CUDA Runtime 13.0 (torch_cuda: "13.0", libcudart)                    │
├─────────────────────────────────────────────────────────────────────────┤
│ Tầng 2 · Hệ điều hành & NVIDIA Driver (Kernel-space + Driver API)      │
│   Linux 6.6.159+ (12 vCPUs, 52.96 GB RAM)                              │
│   NVIDIA Driver 580.82.07 (libcuda.so / nvidia.ko · hỗ trợ CUDA ≤ 13.0)│
├─────────────────────────────────────────────────────────────────────────┤
│ Tầng 1 · Phần cứng GPU (Hardware)                                      │
│   NVIDIA L4 (kiến trúc Ada Lovelace · Compute Capability [8, 9] = sm_89│
│   VRAM: 23,034 MiB ≈ 22.03 GiB GDDR6 · TDP 72 W · FP16/BF16 TensorCore)│
└─────────────────────────────────────────────────────────────────────────┘
```

### Tóm tắt thông số kiểm chứng từ `results/env.json`

| Tầng | Trường trong `env.json` | Giá trị thực tế |
|---|---|---|
| Hardware GPU | `gpu` / `nvidia_smi.name` | `NVIDIA L4` |
| VRAM | `nvidia_smi.memory` | `23034 MiB` (~22.03 GiB) |
| Compute Capability | `capability` | `[8, 9]` (`sm_89` — Ada Lovelace) |
| NVIDIA Driver | `nvidia_smi.driver` | `580.82.07` |
| CUDA Runtime | `torch_cuda` | `13.0` |
| cuDNN | `cudnn` | `92800` |
| PyTorch / Torchvision | `torch` / output `check` | `2.14.1+cu130` / `0.29.1+cu130` |
| OS / Python / CPU | `os` / `python` / `cpu_count` | `Linux 6.6.159+` / `3.13.16` / `12` vCPUs |

---

## 2. Trả lời hai câu hỏi về tương thích tầng

### Câu 1: Một wheel PyTorch build cho CUDA mới hơn mức NVIDIA Driver hỗ trợ sẽ báo lỗi gì, và lỗi đó nằm ở tầng nào?

- **Lỗi quan sát được:** Khi PyTorch khởi tạo ngữ cảnh CUDA (ví dụ gọi `torch.cuda.is_available()` hoặc `.to("cuda")`), ứng dụng sẽ gặp lỗi mức driver `cudaErrorInsufficientDriver` (mã lỗi `35`), được PyTorch báo dưới dạng:
  `RuntimeError: The NVIDIA driver on your system is too old (found version XXXXX). Please update your GPU driver by downloading and installing a new version...`
  (hoặc `torch.cuda.is_available()` trả về `False` kèm cảnh báo driver không đủ phiên bản tối thiểu).
- **Tầng phát sinh lỗi:** Lỗi nằm ở **ranh giới giữa Tầng 3 (CUDA Runtime `libcudart` đi kèm wheel PyTorch) và Tầng 2 (NVIDIA GPU Driver / CUDA Driver API `libcuda.so` + kernel module `nvidia.ko`)**.
- **Bản chất:** CUDA chỉ bảo đảm *tương thích ngược* (driver mới hỗ trợ runtime cũ hơn) theo nguyên tắc `Driver CUDA Version >= PyTorch CUDA Runtime Version`. Khi wheel PyTorch yêu cầu ABI/tính năng CUDA Driver API mới hơn mức driver hiện tại trên host cung cấp, lời gọi khởi tạo driver thất bại ngay trước khi bất kỳ kernel nào được gửi xuống GPU (trừ trường hợp môi trường datacenter cài riêng gói *CUDA Forward Compatibility* có điều kiện).

### Câu 2: Một image chỉ build cho `sm_90` chạy trên GPU của bạn (`NVIDIA L4`, `sm_89`) sẽ ra sao?

- **Kết quả khi chạy:** Chương trình vẫn nhìn thấy thiết bị `NVIDIA L4` ở tầng driver, nhưng **lỗi ngay khi phóng CUDA kernel đầu tiên** với ngoại lệ:
  `RuntimeError: CUDA error: no kernel image is available for execution on the device` (`cudaErrorNoKernelImageForDevice`), kèm cảnh báo của PyTorch về không tương thích kiến trúc (`NVIDIA L4 with CUDA capability sm_89 is not compatible with the current PyTorch installation... supports sm_90`).
- **Bản chất:** `sm_90` là mã máy nhị phân **SASS (`cubin`)** biên dịch riêng cho kiến trúc Hopper (H100), trong khi `NVIDIA L4` thuộc kiến trúc Ada Lovelace **`sm_89`** (Compute Capability `8.9`). Mã máy SASS không tương thích ngược xuống kiến trúc cũ hơn (`sm_90` không chạy được trên `sm_89`). Nếu image chỉ đóng gói SASS cho `sm_90` mà **không** biên dịch kèm mã máy cho `sm_89` hoặc mã trung gian **PTX** cho kiến trúc `<= compute_89` để driver biên dịch JIT lúc chạy, GPU sẽ không có ảnh kernel hợp lệ để thực thi.
