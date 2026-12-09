import gc
import time
import matplotlib
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def benchmark_matmul(size, device, dtype, runs=5):
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    try:
        a = torch.randn((size, size), device=device, dtype=dtype)
        b = torch.randn((size, size), device=device, dtype=dtype)

        for _ in range(2):
            _ = torch.matmul(a, b)
        if device.type == "cuda":
            torch.cuda.synchronize()

        start_time = time.perf_counter()
        for _ in range(runs):
            c = torch.matmul(a, b)

        if device.type == "cuda":
            torch.cuda.synchronize()
        end_time = time.perf_counter()

        avg_time_ms = ((end_time - start_time) / runs) * 1000
        peak_vram_mb = 0.0
        if device.type == "cuda":
            peak_vram_mb = torch.cuda.max_memory_allocated() / (1024**2)

        del a, b, c
        return avg_time_ms, peak_vram_mb

    except torch.cuda.OutOfMemoryError:
        print(f"[PERINGATAN] VRAM penuh di ukuran {size}x{size}")
        return None, None


def main():
    if not torch.cuda.is_available():
        print("CUDA nggak kedeteksi. Cek driver NVIDIA dan PyTorch CUDA.")
        return

    gpu_name = torch.cuda.get_device_name(0)
    total_vram = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f"\n=== Hardware Profiler: {gpu_name} ({total_vram:.2f} GB VRAM) ===\n")

    sizes = [1024, 2048, 4096, 8192]
    cpu_times = []
    gpu_fp32_times = []
    gpu_fp16_times = []

    cpu_dev = torch.device("cpu")
    gpu_dev = torch.device("cuda:0")

    header = f"{'Matriks':<10} | {'CPU FP32 (ms)':<15} | {'GPU FP32 (ms)':<15} | {'GPU FP16 (ms)':<15} | {'Peak VRAM (MB)':<15}"
    print(header)
    print("-" * len(header))

    for s in sizes:
        runs = 3 if s >= 4096 else 10

        t_cpu, _ = benchmark_matmul(s, cpu_dev, torch.float32, runs=runs)
        t_gpu32, vram32 = benchmark_matmul(s, gpu_dev, torch.float32, runs=runs)
        t_gpu16, _ = benchmark_matmul(s, gpu_dev, torch.float16, runs=runs)

        cpu_times.append(t_cpu if t_cpu is not None else 0)
        gpu_fp32_times.append(t_gpu32 if t_gpu32 is not None else 0)
        gpu_fp16_times.append(t_gpu16 if t_gpu16 is not None else 0)

        cpu_str = f"{t_cpu:.2f}" if t_cpu is not None else "OOM"
        gpu32_str = f"{t_gpu32:.2f}" if t_gpu32 is not None else "OOM"
        gpu16_str = f"{t_gpu16:.2f}" if t_gpu16 is not None else "OOM"
        vram_str = f"{vram32:.2f}" if vram32 is not None else "OOM"

        print(f"{f'{s}x{s}':<10} | {cpu_str:<15} | {gpu32_str:<15} | {gpu16_str:<15} | {vram_str:<15}")

    plt.figure(figsize=(10, 5))
    labels = [f"{s}x{s}" for s in sizes]
    x = range(len(labels))

    plt.plot(x, cpu_times, marker="o", label="CPU FP32", linewidth=2, color="#e74c3c")
    plt.plot(x, gpu_fp32_times, marker="s", label="GPU CUDA FP32", linewidth=2, color="#2ecc71")
    plt.plot(x, gpu_fp16_times, marker="^", label="GPU CUDA FP16", linewidth=2, color="#3498db")

    plt.xticks(x, labels)
    plt.yscale("log")
    plt.xlabel("Dimensi Matriks")
    plt.ylabel("Waktu Rata-rata dalam Milidetik")
    plt.title(f"Perbandingan Komputasi Matriks: CPU vs {gpu_name}")
    plt.legend()
    plt.grid(True, which="both", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig("benchmark_result.png", dpi=150)

    print("\nSelesai! Grafik otomatis kesimpen jadi 'benchmark_result.png'.")


if __name__ == "__main__":
    main()