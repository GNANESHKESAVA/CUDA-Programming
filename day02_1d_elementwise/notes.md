# Day 02: 1D Elementwise Operations

- **Goal:** Practice the standard CUDA host-device memory lifecycle and 1D global thread indexing across elementwise vector, activation, and flattened matrix kernels.
- **Files:** `vec_add.cu`, `relu.cu`, `matrix_add.cu` (plus `relu.jpg` visual reference)
- **Build & Run:**
  - `make day2`
  - `./build/vec_add`
  - `./build/relu`
  - `./build/matrix_add`

## Core Pattern
All three programs share the same 1D data-parallel structure:
1. **1D Global Index:** `int i = blockIdx.x * blockDim.x + threadIdx.x;`
2. **Bounds Guard:** `if (i < n)` prevents out-of-bounds reads/writes when `blocks * threads > n`.
3. **Ceiling-Division Grid Sizing:** `threads = 256` and `blocks = (n + threads - 1) / threads` (written `(n - 1 + threads) / threads` in `relu.cu`).
4. **Memory Lifecycle:** `cudaMalloc` -> `cudaMemcpy(..., cudaMemcpyHostToDevice)` -> kernel launch -> `cudaMemcpy(..., cudaMemcpyDeviceToHost)` -> `cudaFree`.

## Programs

### 1. Vector Addition (`vec_add.cu`)
- **Kernel:** `vec_add(float *A, float *B, float *C, int n)` computes `C[i] = A[i] + B[i]`.
- **Setup:** `n = 8` floats (`h_A = {1..8}`, `h_B = {10..80}`), explicit `cudaDeviceSynchronize()` before copying `d_C` back to `h_C`.
- **Note:** `bytes` is typed as `const float` in `main()`; `size_t` is preferable for larger buffers.

### 2. ReLU Activation (`relu.cu`)
- **Kernel:** `relu(float *A, float *B, int n)` computes `B[i] = (A[i] > 0.0f) ? A[i] : 0.0f;`.
- **Setup:** `n = 8` floats (`h_A = {-4, -3, -2, -1, 0, 1, 2, 3}`), mapping negative values to `0.0` and preserving non-negative values.
- **Note:** Relies on `cudaMemcpy(..., cudaMemcpyDeviceToHost)` implicitly synchronizing with the preceding kernel on the default stream (no explicit `cudaDeviceSynchronize()`).

### 3. Matrix Addition (`matrix_add.cu`)
- **Kernel:** `matrixAdd(const float *A, const float *B, float *C, int n)` computes `C[i] = A[i] + B[i]` over a `3 x 3` row-major matrix (`rows = 3`, `cols = 3`, `n = 9`).
- **Setup:** Uses `const float *` for read-only inputs and formats host output into `3 x 3` rows using `(i + 1) % cols == 0`.
- **Key Takeaway:** Elementwise operations on contiguous 2D row-major matrices can be launched with a 1D grid by flattening `rows * cols` elements.
