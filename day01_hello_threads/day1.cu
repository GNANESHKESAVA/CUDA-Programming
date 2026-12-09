#include <stdio.h>

__global__ void helloGPU() {
    printf("Hello from GPU!");
}

int main() {
    int threads = 1;
    int blocks = 1;
    helloGPU<< blocks, threads >>();
    cudaDeviceSynchronize();
}