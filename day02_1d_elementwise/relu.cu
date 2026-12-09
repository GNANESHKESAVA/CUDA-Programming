#include <cstdio>
#include <cuda_runtime.h>

__global__ void relu (float *A, float *B, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if ( i < n ) {
        B[i] = ( A[i] > 0.0f) ? A[i] : 0.0f;
    }
}

int main () {
    int n = 8;
    int bytes = n * sizeof(float);
    float h_A[n] = {-4, -3, -2, -1, 0 , 1, 2, 3};
    float h_B[n];
    
    float *d_A, *d_B;
    
    cudaMalloc(&d_A, bytes);
    cudaMalloc(&d_B, bytes);
    
    cudaMemcpy(d_A, h_A, bytes, cudaMemcpyHostToDevice);
    
    int threads = 256;
    int blocks = (n - 1 + threads) / threads;
    
    relu <<< blocks, threads>>> (d_A, d_B, n);
    
    cudaMemcpy(h_B, d_B, bytes, cudaMemcpyDeviceToHost);
    
    printf("Relu: ");
    for (int i = 0; i < n; i++) {
        printf("%.1f ", h_B[i]);
    }
    printf("\n");

    cudaFree(d_A);
    cudaFree(d_B);

    return 0;
}