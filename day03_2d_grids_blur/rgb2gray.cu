#include <cstdio>
#include <cmath>
#include <cuda_runtime.h>
#include "cuda_utils.cuh"

__global__ void rgb2gray( const unsigned char* rgb, unsigned char* gray, int width, int height ) {
    
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height)
        return;

    int pixel_idx = y * width + x;
    int rgb_idx = pixel_idx * 3;
    unsigned char r = rgb[rgb_idx];
    unsigned char g = rgb[rgb_idx + 1];
    unsigned char b = rgb[rgb_idx + 2];
    float value = 0.299f * r + 0.587f * g + 0.114f * b;
    gray[pixel_idx] = (unsigned char)roundf(value);
}

void cpu_rgb2gray( const unsigned char* rgb, unsigned char* gray, int width, int height ) {
    for (int y = 0; y < height; y++ ) {
        for (int x = 0; x < width; x++) {
                int pixel = y * width + x;
                int rgb_idx = pixel * 3;
                unsigned char r = rgb[rgb_idx];
                unsigned char g = rgb[rgb_idx + 1];
                unsigned char b = rgb[rgb_idx + 2];
                float value = 0.299f * r + 0.587f * g + 0.114f * b;
                gray[pixel] = (unsigned char)roundf(value);
        }
    }
}

int main() {
    const int width = 641;
    const int height = 479;
    const int pixels = width * height;
    unsigned char *h_rgb, *h_gray, *h_ref;
    unsigned char *d_rgb, *d_gray;
    h_rgb = new unsigned char [pixels *3];
    h_gray = new unsigned char [pixels];
    h_ref = new unsigned char [pixels];

    for (int i = 0; i < pixels; i++) {
        h_rgb[i] = (i * 37 + 13) % 256;
    }
    
    CUDA_CHECK(cudaMalloc(&d_rgb, pixels * 3));
    CUDA_CHECK(cudaMalloc(&d_gray, pixels));
    
    CUDA_CHECK(cudaMemcpy(d_rgb, h_rgb, pixels*3, cudaMemcpyHostToDevice));

    dim3 block(16, 16);
    dim3 grid(
        (width + block.x - 1) / block.x,
        (height + block.y - 1) / block.y
    );
    rgb2gray <<< grid, block >>> (d_rgb, d_gray, width, height);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(h_gray, d_gray, pixels, cudaMemcpyDeviceToHost));
    
    cpu_rgb2gray(h_rgb, h_ref, width, height);
    int errors = 0;
    for (int i = 0; i < pixels; i++) {
        if (h_gray[i] != h_ref[i]) {
            errors++;
        }
    }
    printf("RGB to Grayscale: %s\n", errors == 0 ? "PASS" : "FAIL");
    printf("Mismatch pixels: %d\n", errors);
    CUDA_CHECK(cudaFree(d_rgb));
    CUDA_CHECK(cudaFree(d_gray));

    delete[] h_rgb;
    delete[] h_gray;
    delete[] h_ref;
    return errors ? 1:0;

}