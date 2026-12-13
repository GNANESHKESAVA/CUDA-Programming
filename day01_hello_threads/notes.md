# Day 01: Hello CUDA Threads

- **Goal:** Launch multiple threads in a 1D block and inspect built-in CUDA thread/block index variables.
- **File:** `hello_threads.cu`
- **Build & Run:** `make day1 && ./build/day01_hello_threads`

## What It Does
- Launches `helloThreads<<<blocks, threads>>>()` with `blocks = 1` and `threads = 8`.
- Inside `helloThreads()`, each thread prints its `threadIdx.x` (`0` through `7`) and `blockIdx.x` (`0`).
- Calls `cudaDeviceSynchronize()` so the host waits for all 8 threads to finish and flushes device `printf` output before returning.

## Key Takeaways
- Execution configuration `<<<blocks, threads>>>` controls the grid size (number of blocks) and block size (threads per block).
- `threadIdx.x` identifies a thread within its block, while `blockIdx.x` identifies the block within the grid.
- Threads run concurrently on the GPU, so `printf` output order across threads is not guaranteed to be sequential.
