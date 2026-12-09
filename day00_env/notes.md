# Day 00: Simple GPU Ping

- **Goal:** Verify the GPU is reachable and a single thread (`<<<1, 1>>>`) runs on the device without array allocation or index math.
- **What it does:** Prints device 0's name from the host, launches `ping_gpu<<<1, 1>>>()`, waits with `cudaDeviceSynchronize()`, and prints the status (`no error`).
