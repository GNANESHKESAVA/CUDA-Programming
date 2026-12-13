# Day 00: Simple GPU Ping

- **Goal:** Verify the GPU is reachable and a single thread (`<<<1, 1>>>`) runs on the device without array allocation or index math.
- **File:** `ping_gpu.cu`
- **Build & Run:** `make day0 && ./build/day0_smoke`

## What It Does
- Queries device 0 metadata on the host via `cudaGetDeviceProperties(&prop, 0)` and prints `prop.name`.
- Launches `ping_gpu<<<1, 1>>>()`, which calls device-side `printf("Hello from GPU")`.
- Calls `cudaDeviceSynchronize()` to block until the kernel completes and flush the device `printf` buffer.
- Checks `cudaGetLastError()`, prints `cudaGetErrorString(err)` (`no error` on success), and exits `0` on `cudaSuccess` or `1` otherwise.

## Key Takeaways
- CUDA kernel launches are asynchronous on the host; without `cudaDeviceSynchronize()`, the process can exit before device `printf` output is flushed.
- Checking `cudaGetLastError()` after synchronization surfaces both launch configuration errors and runtime execution errors.
