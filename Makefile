
NVCC ?= nvcc
ARCH ?= -arch=sm_86
CXXFLAGS ?= -O3 -std=c++17

BUILD_DIR := build

.PHONY: all day0 day1 day2 day3 day4 clean

# Build everything
all: day0 day1 day2 day3 day4

# Create build directory
$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

# Day 00 - Environment setup
day0: $(BUILD_DIR)/day0_smoke

$(BUILD_DIR)/day0_smoke: day00_env/ping_gpu.cu | $(BUILD_DIR)
	$(NVCC) $(ARCH) $(CXXFLAGS) $< -o $@

# Day 01 - Hello CUDA Threads
day1: $(BUILD_DIR)/day01_hello_threads

$(BUILD_DIR)/day01_hello_threads: day01_hello_threads/hello_threads.cu | $(BUILD_DIR)
	$(NVCC) $(ARCH) $(CXXFLAGS) $< -o $@

# Day 02 - 1D Elementwise Operations
day2: $(BUILD_DIR)/vec_add \
      $(BUILD_DIR)/relu \
      $(BUILD_DIR)/matrix_add

$(BUILD_DIR)/vec_add: day02_1d_elementwise/vec_add.cu | $(BUILD_DIR)
	$(NVCC) $(ARCH) $(CXXFLAGS) $< -o $@

$(BUILD_DIR)/relu: day02_1d_elementwise/relu.cu | $(BUILD_DIR)
	$(NVCC) $(ARCH) $(CXXFLAGS) $< -o $@

$(BUILD_DIR)/matrix_add: day02_1d_elementwise/matrix_add.cu | $(BUILD_DIR)
	$(NVCC) $(ARCH) $(CXXFLAGS) $< -o $@

# Day 03 - 2D Grids and Image Processing
day3: $(BUILD_DIR)/rgb2gray \
      $(BUILD_DIR)/box_blur

$(BUILD_DIR)/rgb2gray: day03_2d_grids_blur/rgb2gray.cu \
                       day03_2d_grids_blur/cuda_utils.cuh | $(BUILD_DIR)
	$(NVCC) $(ARCH) $(CXXFLAGS) $< -o $@

$(BUILD_DIR)/box_blur: day03_2d_grids_blur/box_blur.cu \
                       day03_2d_grids_blur/cuda_utils.cuh | $(BUILD_DIR)
	$(NVCC) $(ARCH) $(CXXFLAGS) $< -o $@

# Day 04 - Global Memory Coalescing Benchmark
day4: $(BUILD_DIR)/coalesced_vs_strided

$(BUILD_DIR)/coalesced_vs_strided: day04_coalescing_bench/coalesced_vs_strided.cu \
                                     day03_2d_grids_blur/cuda_utils.cuh | $(BUILD_DIR)
	$(NVCC) $(ARCH) $(CXXFLAGS) -Iday03_2d_grids_blur $< -o $@

# Clean build files
clean:
	rm -rf $(BUILD_DIR)
