#include <cmath>
#include <cstdio>
#include <cuda_runtime.h>
#include "cuda_utils.cuh"

__global__ void box_blur (const unsigned char *input, unsigned char *output,int width, int height) {
    
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >=width || y>= height)
        return;
    int pixels = y * width + x;
    int current_pixel_idx = pixels *3;

    int sum_r = 0;
    int sum_g = 0;
    int sum_b = 0;
    int count = 0;

    for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {
            int nx = x + dx;
            int ny = y + dy;
            
            if (nx < 0 || ny < 0 || nx >= width || ny >= height)
                continue;
            int neighbhor_pixel_idx = (ny * width + nx) * 3; 
            unsigned char r = input[neighbhor_pixel_idx];
            unsigned char g = input[neighbhor_pixel_idx + 1];
            unsigned char b = input[neighbhor_pixel_idx + 2];
            sum_r += r;
            sum_g += g;
            sum_b += b;
            count++;
            
        }
    }
    output[current_pixel_idx] = (sum_r + count / 2) / count;
    output[current_pixel_idx + 1] = (sum_g + count / 2) / count;
    output[current_pixel_idx +2] = (sum_b + count / 2) / count;
}

void cpu_box_blur (const unsigned char *input, unsigned char *output, int width, int height) {
    
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {

            int pixels = y * width + x;
            int current_pixel_idx = pixels * 3;
            int sum_r = 0;
            int sum_g = 0;
            int sum_b = 0;
            int count = 0;
            for (int dy = -1; dy <= 1; dy++) {
                for (int dx = -1; dx <= 1; dx++) {
                    int nx = x + dx;
                    int ny = y + dy;
                    
                    if (nx < 0 || ny < 0 || nx >= width || ny >= height) 
                        continue;
                    int neighbhor_pixel = ny * width + nx;
                    int neighbhor_pixel_idx = neighbhor_pixel * 3;

                    unsigned char r = input[neighbhor_pixel_idx];
                    unsigned char g = input[neighbhor_pixel_idx + 1];
                    unsigned char b = input[neighbhor_pixel_idx + 2];
                    sum_r += r;
                    sum_g += g;
                    sum_b += b;
                    count++;

                }
            }
            output[current_pixel_idx] = (sum_r + count / 2) / count;
            output[current_pixel_idx + 1] = (sum_g + count / 2) / count;
            output[current_pixel_idx + 2] = (sum_b + count / 2) / count;

        }

    }
}

int main () {
    const int width = 641;
    const int height = 479;
    int pixels = height * width;
    int pixels_idx = pixels * 3;
    unsigned char *h_input, *h_output, *h_ref;
    h_input = new unsigned char [pixels_idx];
    h_output = new unsigned char [pixels_idx];
    h_ref = new unsigned char [pixels_idx];

    unsigned char *d_input, *d_output;

    for (int i = 0; i < pixels_idx; i++) {
        h_input[i] = (i * 37 + 13) % 256;
    }
    CUDA_CHECK(cudaMalloc(&d_input, pixels_idx));
    CUDA_CHECK(cudaMalloc(&d_output, pixels_idx));
    CUDA_CHECK(cudaMemcpy(d_input, h_input, pixels_idx,cudaMemcpyHostToDevice));

    dim3 block(16,16);
    dim3 grid((width + block.x - 1) / block.x, (height + block.y -1) / block.y );

    box_blur <<< grid, block >>> (d_input, d_output, width, height);
    
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(h_output, d_output, pixels_idx, cudaMemcpyDeviceToHost));

    cpu_box_blur (h_input, h_ref, width, height );
    
    int errors;
    for (int i = 0; i < pixels_idx; i++) {
        if (h_ref[i] != h_output[i]) {
            errors++;
            printf("Mismatch at index %d: GPU = %u , CPU = %u \n ", i, h_output[i], h_ref[i]);

        }
    }
    printf("\nImage dimensions: %d x %d\n", width, height);
    printf("Box Blur: %s\n", errors == 0 ? "PASS" :"FAIL");
    printf("Mismatch values: %d\n", errors);
    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_output));
    delete[] h_input;
    delete[] h_output;
    delete[] h_ref;
}