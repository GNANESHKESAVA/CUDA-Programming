#include <cstdio>
#include <cuda_runtime.h>

__global__ void vec_add( float *A, float *B, float *C, int n) {
    int i =blockIdx.x* blockDim.x + threadIdx.x;
    if (i < n){
        C[i] = A[i] + B[i];
    }
}

int main() {
    const int n = 8;
    const float bytes = n * sizeof(float);
    float h_A[n] = {1, 2, 3, 4, 5, 6, 7, 8};
    float h_B[n] = {10, 20, 30, 40, 50, 60, 70, 80};
    float h_C[n];

    float *d_A, *d_B, *d_C;   
    cudaMalloc(&d_A, bytes);
    cudaMalloc(&d_B, bytes);
    cudaMalloc(&d_C, bytes);

    cudaMemcpy(d_A, h_A, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, bytes, cudaMemcpyHostToDevice);
    int threads = 256;
    int blocks = (n + threads -1) / threads;
    
    vec_add <<< blocks, threads >>> (d_A, d_B, d_C, n);
    
    cudaDeviceSynchronize();

    cudaMemcpy(h_C, d_C, bytes, cudaMemcpyDeviceToHost);

    printf("Vector Addition: ");
    for (int i=0; i<n; i++) {
        printf("%.1f ", h_C[i]);
    }
    printf("\n");
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);

    return 0;
}