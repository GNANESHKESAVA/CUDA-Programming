#include <cstdio.h>
#include <cuda_runtime.h>

__global__ void ping_gpu() {
    printf("Hello from GPU thread");
}

int main() {
    int threads = 1;
    int blocks = 1;

    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    printf("Device 0: %s\n", prop.name)

    ping_gpu << blocks, threads >> ();
    cudaDeviceSynchronize();
    cudaError_t err = cudaGetLastError();
    printf("Status: %s\n", cudaGetErrorString(err));
    return (err == cudaSuccess) ? 0 : 1;
}