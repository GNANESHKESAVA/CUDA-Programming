
NVCC ?= nvcc
ARCH ?= -arch=sm_86
CXXFLAGS ?= -O3 -std=c++17

BUILD_DIR := build

.PHONY: all day0 day1 clean

all: day0 day1

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

# Day 00: CUDA environment smoke test
day0: $(BUILD_DIR)/day0_smoke

$(BUILD_DIR)/day0_smoke: day00_env/day0_smoke.cu | $(BUILD_DIR)
	$(NVCC) $(ARCH) $(CXXFLAGS) $< -o $@

# Day 01: Hello GPU threads
day1: $(BUILD_DIR)/day01_hello_threads

$(BUILD_DIR)/day01_hello_threads: day01_hello_threads/day01_hello_threads.cu | $(BUILD_DIR)
	$(NVCC) $(ARCH) $(CXXFLAGS) $< -o $@

# Day 02: Hello GPU threads
day2: $(BUILD_DIR)/day02_1d_elementwise

$(BUILD_DIR)/day02_1d_elementwise: day02_1d_elementwise/vec_add.cu | $(BUILD_DIR)
	$(NVCC) $(ARCH) $(CXXFLAGS) $< -o $@

# Remove generated binaries
clean:
	rm -rf $(BUILD_DIR)
