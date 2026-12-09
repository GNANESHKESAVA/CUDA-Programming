#include <stdio.h>

__global__ void helloThreads() {
    printf("Hello from GPU! threadIdx.x = %d, blockIdx.x = %d\n", threadIdx.x, blockIdx.x);
}

int main() {
    int threads = 8;
    int blocks = 1;
    helloThreads <<< blocks, threads >>> ();
    cudaDeviceSynchronize();
}