# Day 04: Global Memory Coalescing Benchmark

- **Goal:** Measure how strided global memory reads affect effective memory bandwidth and kernel runtime compared to coalesced (`stride = 1`) access.
- **File:** `coalesced_vs_strided.cu` (reuses `CUDA_CHECK` from `../day03_2d_grids_blur/cuda_utils.cuh`)
- **Build & Run:** `make day4 && ./build/coalesced_vs_strided`

## Benchmark Design

### Kernel (`stridded_read_kernel`)
- Each thread reads one strided float from global memory and writes sequentially to `output`:
  - `int tid = blockIdx.x * blockDim.x + threadIdx.x;`
  - `if (tid < n) { float value = input[tid * stride]; output[tid] = value; }`
- Keeping `output[tid]` sequential isolates the cost of strided global loads across strides `1` through `32` (`MAX_STRIDE`).

### Configuration & Memory Sizing
- `N = 1ULL << 22` (`4,194,304` elements, `16.00 MB` of useful float data per run).
- `THREADS_PER_BLOCK = 256`, `blocks = (N - 1 + THREADS_PER_BLOCK) / THREADS_PER_BLOCK` (`16,384` blocks).
- `d_input` is sized for the largest stride: `(N - 1) * MAX_STRIDE + 1` floats (~`512 MB`), initialized via `cudaMemset(d_input, 1, input_bytes)`.
- `d_output` is sized for `N` floats (`16 MB`), zero-initialized via `cudaMemset(d_output, 0, output_bytes)`.

### Timing & Metrics (`benchmark_stride`)
- Runs `WARMUP_RUNS = 5` iterations followed by `cudaDeviceSynchronize()`, then times `BENCHMARK_RUNS = 30` kernel launches between `cudaEventRecord(start)` and `cudaEventRecord(stop)` + `cudaEventSynchronize(stop)`.
- Computes average kernel time (`total_ms / BENCHMARK_RUNS`), effective read bandwidth (`N * sizeof(float) / (time_seconds * 1e9)` GB/s), and slowdown relative to `stride == 1`.

## Observed Results (RTX 3050 Laptop GPU, `sm_86`)
- **Stride 1 (coalesced):** `0.2060 ms` — `81.462 GB/s` (`1.00x`)
- **Stride 2:** `0.3014 ms` — `55.658 GB/s` (`1.46x` slowdown)
- **Stride 3:** `0.3981 ms` — `42.147 GB/s` (`1.93x` slowdown)
- **Stride 4:** `0.5088 ms` — `32.975 GB/s` (`2.47x` slowdown)
- **Stride 5:** `0.6336 ms` — `26.478 GB/s` (`3.08x` slowdown)
- **Strides 6–12 (transient dip):** `1.2117–1.7488 ms` — `9.594–13.846 GB/s` (`5.88x–8.49x` slowdown, peaking at strides `8–11`)
- **Strides 13–32 (steady-state plateau):** `0.8944–0.9045 ms` — `18.549–18.758 GB/s` (`4.34x–4.39x` slowdown)

## Key Takeaways
- **Warp coalescing & 32-byte sectors:** At `stride = 1`, 32 threads in a warp read 128 contiguous bytes (four 32-byte L2 memory sectors), achieving peak effective bandwidth (`81.462 GB/s` read + `81.462 GB/s` write ≈ `163 GB/s` combined DRAM traffic).
- **Why steady-state slowdown plateaus at `~4.35x` (not `8x`):** Because `stridded_read_kernel` performs a strided read *and* a coalesced write, total DRAM traffic at `stride = 1` is `16 MB` read + `16 MB` write = `32 MB`. Once `stride >= 8` (8 floats = 32 bytes), each thread in a warp lands in its own 32-byte sector, amplifying reads by `8x` (`128 MB`) while writes stay `16 MB`—totaling `144 MB` (`144 / 32 = 4.5x` total DRAM traffic, closely matching the `4.34x–4.39x` slowdown for strides `13–32`).
- **Why strides 6–12 dip to `~1.75 ms` (`~8.5x`):** Across repeated runs on the RTX 3050 Laptop GPU, this ~2x temporary drop shifts around strides `6–12` (or disappears once warmed up), reflecting laptop GPU clock/power-state (P-state) scaling and cache/prefetcher transitions rather than a larger steady-state sector penalty than `stride >= 13`.
- **Implementation notes:** Pass device pointers directly to `cudaMemset(d_input, ...)` (not `&d_input`), and synchronize timed regions with `cudaEventSynchronize(stop)` rather than `cudaDeviceSynchronize()`.
