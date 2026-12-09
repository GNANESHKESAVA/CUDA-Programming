
NVCC ?= nvcc
ARCH ?= -arch=sm_86
CXXFLAGS ?= -O3 -std=c++17

BUILD_DIR := build

.PHONY: all day0 day1 day2 clean

all: day0 day1 day2

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

day0: $(BUILD_DIR)/day0_smoke
day1: $(BUILD_DIR)/day01_hello_threads

day2: $(BUILD_DIR)/vec_add $(BUILD_DIR)/relu $(BUILD_DIR)/matrix_add

$(BUILD_DIR)/day0_smoke: day00_env/day0_smoke.cu | $(BUILD_DIR)
	$(NVCC) $(ARCH) $(CXXFLAGS) $< -o $@

$(BUILD_DIR)/day01_hello_threads: day01_hello_threads/day01_hello_threads.cu | $(BUILD_DIR)
	$(NVCC) $(ARCH) $(CXXFLAGS) $< -o $@

$(BUILD_DIR)/vec_add: day02_1d_elementwise/vec_add.cu | $(BUILD_DIR)
	$(NVCC) $(ARCH) $(CXXFLAGS) $< -o $@

$(BUILD_DIR)/relu: day02_1d_elementwise/relu.cu | $(BUILD_DIR)
	$(NVCC) $(ARCH) $(CXXFLAGS) $< -o $@

$(BUILD_DIR)/matrix_add: day02_1d_elementwise/matrix_add.cu | $(BUILD_DIR)
	$(NVCC) $(ARCH) $(CXXFLAGS) $< -o $@

clean:
	rm -rf $(BUILD_DIR)
