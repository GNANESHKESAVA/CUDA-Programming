# Day 03: 2D Grids and Image Processing

- **Goal:** Map 2D CUDA grids (`dim3`) onto image coordinates, centralize error checking, and verify GPU kernels against CPU reference implementations on non-tile-aligned dimensions.
- **Files:** `cuda_utils.cuh`, `rgb2gray.cu`, `box_blur.cu`
- **Build & Run:**
  - `make day3`
  - `./build/rgb2gray`
  - `./build/box_blur`

## Shared Utilities & 2D Grid Setup

### Error Checking (`cuda_utils.cuh`)
- Defines the `CUDA_CHECK(call)` macro to wrap CUDA runtime calls, print `__FILE__`, `__LINE__`, and `cudaGetErrorString(err)` to `stderr`, and exit with `EXIT_FAILURE` on error.
- Both programs check `CUDA_CHECK(cudaGetLastError())` immediately after the kernel launch and `CUDA_CHECK(cudaDeviceSynchronize())` to catch asynchronous execution failures.

### 2D Thread Indexing & Boundary Guards
- Both kernels test a `641 x 479` image (`pixels = 307,039`), intentionally not divisible by `16`, to exercise partial edge blocks.
- Launch configuration:
  - `dim3 block(16, 16)` (256 threads per block)
  - `dim3 grid((width + block.x - 1) / block.x, (height + block.y - 1) / block.y)` (`41 x 30` blocks)
- Coordinate mapping inside each kernel:
  - `int x = blockIdx.x * blockDim.x + threadIdx.x;`
  - `int y = blockIdx.y * blockDim.y + threadIdx.y;`
  - `if (x >= width || y >= height) return;`
- Image buffers use interleaved `unsigned char` RGB layout (`3` bytes per pixel at `(y * width + x) * 3`).

## Programs

### 1. RGB to Grayscale (`rgb2gray.cu`)
- **Kernel:** `rgb2gray(const unsigned char* rgb, unsigned char* gray, int width, int height)`
- **Math:** Converts each pixel using BT.601 luminance weights:
  `0.299f * r + 0.587f * g + 0.114f * b`, rounded with `roundf(value)` and cast to `unsigned char`.
- **Verification:** Compares GPU output `h_gray` against `cpu_rgb2gray` (`h_ref`) across all `width * height` pixels and prints `PASS`/`FAIL` with the mismatch count.
- **Code Note:** The host input initialization loop (`for (int i = 0; i < pixels; i++)`) only initializes the first `pixels` bytes of the `pixels * 3` input buffer.

### 2. 3x3 Box Blur (`box_blur.cu`)
- **Kernel:** `box_blur(const unsigned char *input, unsigned char *output, int width, int height)`
- **Neighborhood & Borders:** Iterates `dy` and `dx` in `[-1, 1]`, skips out-of-bounds neighbors (`nx < 0 || ny < 0 || nx >= width || ny >= height`), and averages over the valid neighbor `count` (4 at corners, 6 on edges, 9 in the interior).
- **Integer Rounding:** Computes `(sum + count / 2) / count` per channel (`R`, `G`, `B`) so GPU and `cpu_box_blur` agree without floating-point rounding differences.
- **Verification:** Compares `h_output` against `cpu_box_blur` (`h_ref`) across all `pixels * 3` channel values.
- **Code Note:** In `main()`, `int errors;` is declared without initialization before `errors++` (should be `int errors = 0;`).
