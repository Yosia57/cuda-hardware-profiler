# cuda-hardware-profiler
PyTorch CUDA vs. CPU hardware profiler benchmarking matrix latency, FP32/FP16 precision, and peak VRAM usage on NVIDIA GPUs.

# CUDA vs CPU Hardware Profiler & Benchmark

## Overview
This project profiles the computational performance and memory footprint of discrete GPU acceleration compared to CPU execution. Using PyTorch and CUDA synchronization primitives, the script isolates true kernel execution time across scaling matrix dimensions while tracking peak VRAM allocation and precision throughput differences on entry-level NVIDIA hardware.

## Test Environment
* **GPU:** NVIDIA GeForce GTX 1650 Ti (4.00 GB GDDR6 VRAM)
* **Framework:** PyTorch with CUDA Acceleration

## Benchmark Results

| Matrix Size | CPU FP32 (ms) | GPU CUDA FP32 (ms) | GPU CUDA FP16 (ms) | Peak VRAM (MB) |
| :--- | :---: | :---: | :---: | :---: |
| **1024x1024** | 11.34 | 1.42 | 7.13 | 24.12 |
| **2048x2048** | 98.18 | 6.31 | 42.80 | 72.12 |
| **4096x4096** | 730.26 | 80.73 | 325.44 | 264.12 |
| **8192x8192** | 4668.04 | 788.39 | 2614.22 | 1032.12 |

![Benchmark Visualization](benchmark_result.png)

## Key Architectural Findings
1. **Parallel Speedup:** GPU FP32 execution achieves up to **15.5x speedup** over CPU at 2048x2048 and cuts 8192x8192 matrix computation time from 4.67 seconds down to 0.79 seconds.
2. **FP16 Hardware Limitation:** On the Turing-based GTX 1650 Ti, FP16 execution runs significantly slower than FP32 due to the absence of dedicated Tensor Cores and hardware-throttled half-precision throughput.
3. **Quadratic Memory Scaling:** Doubling matrix dimensions quadruples peak VRAM consumption, reaching ~1.03 GB at 8192x8192 and demonstrating why explicit cache management and batch sizing are critical on 4 GB GPUs.
