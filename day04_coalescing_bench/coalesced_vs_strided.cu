#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include "cuda_utils.cuh"
#include <cuda_runtime.h>

constexpr int MAX_STRIDE = 32;
constexpr int WARMUP_RUNS = 5;
constexpr int BENCHMARK_RUNS = 30;
constexpr int THREADS_PER_BLOCK = 256;

constexpr size_t N = 1ULL <<22;

__global__ void stridded_read_kernel(
    const float* input,
    float* output, 
    size_t n, 
    int stride
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) {
        float value = input[tid * stride];
        output[tid] = value;
    }
}

float benchmark_stride(
    const float* d_input, 
    float* d_output,
    size_t n, 
    int stride, 
    int blocks, 
    cudaEvent_t start, 
    cudaEvent_t stop
) {

    for (int i = 0; i < WARMUP_RUNS; i++)
    {
        stridded_read_kernel<<< blocks, 256 >>> (d_input, d_output, n, stride);
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    
    CUDA_CHECK(cudaEventRecord(start));

    for (int i = 0; i < BENCHMARK_RUNS; i++)
    {
        stridded_read_kernel<<< blocks, 256 >>> (d_input, d_output, n, stride);
    }

    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaGetLastError());
    float total_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime( &total_ms, start, stop));

    return total_ms / BENCHMARK_RUNS;

}

int main() {
    printf("\n========================================\n");
    printf(" CUDA Global Memory Coalescing Benchmark\n");
    printf("========================================\n");

    printf("Elements per run : %zu\n", N);
    printf("Input size       : %.2f MB useful data\n", N * sizeof(float) / (1024.0 * 1024.0));
    printf("Threads per block: %d\n", THREADS_PER_BLOCK);

    size_t input_elements = (N - 1) * MAX_STRIDE + 1;
    size_t input_bytes = input_elements * sizeof(float);
    size_t output_bytes = N * sizeof(float);

    float *d_input = nullptr;
    float *d_output = nullptr;
    CUDA_CHECK(cudaMalloc(&d_input, input_bytes));
    CUDA_CHECK(cudaMalloc(&d_output, output_bytes));

    CUDA_CHECK(cudaMemset(d_input, 1, input_bytes));
    CUDA_CHECK(cudaMemset(d_output, 0, output_bytes));

    cudaEvent_t start, stop;

    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    int blocks = (N - 1 + THREADS_PER_BLOCK) / THREADS_PER_BLOCK;
    
    float stride1_time = 0.0f;
    printf("\n");
    printf("%-8s %-16s %-20s %-15s\n",
           "Stride",
           "Time (ms)",
           "Effective GB/s",
           "Slowdown");
    printf("--------------------------------------------------------\n");
    for (int stride = 1; stride <= MAX_STRIDE; stride++) {
        float time_ms = benchmark_stride(
            d_input,
            d_output,
            N,
            stride,
            blocks,
            start,
            stop
        );

        double useful_bytes = N * sizeof(float);
        double time_seconds = time_ms / 1000.0;
        double bandwidth_gbps = useful_bytes / (time_seconds * 1e9);
        if (stride == 1) {
            stride1_time = time_ms;
        }
        double slowdown = time_ms / stride1_time;
        printf("%-8d %-16.4f %-20.3f %-15.2fx\n",
            stride,
            time_ms,
            bandwidth_gbps,
            slowdown
        );
    }
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_output));
    
    printf("\nBenchmark completed.\n");

    return 0;
}