NVCC ?= nvcc
ARCH ?= -arch=sm_86
CXXFLAGS ?= -O3 -std=c++17

.PHONY: all clean

all: day0_smoke

day0_smoke: day00_env/day0_smoke.cu
	$(NVCC) $(ARCH) $(CXXFLAGS) $< -o $@

clean:
	rm -f day0_smoke *.o
