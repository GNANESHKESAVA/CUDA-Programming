
#include <stdio.h>
#include <cuda_runtime.h>

__global__ void matrixAdd(
    const float *A,
    const float *B,
    float *C,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < n) {
        C[i] = A[i] + B[i];
    }
}

int main() {
    const int rows = 3;
    const int cols = 3;
    const int n = rows * cols;
    const int bytes = n * sizeof(float);

    float h_A[9] = {
        1, 2, 3,
        4, 5, 6,
        7, 8, 9
    };

    float h_B[9] = {
        10, 20, 30,
        40, 50, 60,
        70, 80, 90
    };

    float h_C[9];

    float *d_A, *d_B, *d_C;

    cudaMalloc(&d_A, bytes);
    cudaMalloc(&d_B, bytes);
    cudaMalloc(&d_C, bytes);

    cudaMemcpy(d_A, h_A, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, bytes, cudaMemcpyHostToDevice);

    int threads = 256;
    int blocks = (n + threads - 1) / threads;

    matrixAdd<<<blocks, threads>>>(d_A, d_B, d_C, n);

    cudaDeviceSynchronize();

    cudaMemcpy(h_C, d_C, bytes, cudaMemcpyDeviceToHost);

    printf("Matrix Addition:\n");

    for (int i = 0; i < n; i++) {
        printf("%.1f ", h_C[i]);

        if ((i + 1) % cols == 0) {
            printf("\n");
        }
    }

    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);

    return 0;
}
