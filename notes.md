# Day 0: Vector Addition Smoke Test

- **Kernel:** `vec_add` (`c[i] = a[i] + b[i]` for `n = 1 << 22` = `4,194,304` floats, ~48 MB total R/W across three ~16 MiB arrays).
- **Grid / Block Formula:** `threads = 256`, `blocks = (n + threads - 1) / threads` (`16,384` blocks) with bounds check `if (i < n)`.
- **Experiments:**
  - `blocks = 1, threads = 256`: runs on 1 SM only and computes only `i = 0..255`, leaving `4,194,048` elements untouched while still printing `no error` in this unverified smoke test.
  - `blocks = 1, threads = 4096`: rejected at launch (`cudaErrorInvalidConfiguration`) because `4096` exceeds the `1024` max threads per block limit.