CXX ?= g++
NVCC ?= nvcc

all: cpu cuda
cpu: build/libsplat_cpu.so
cuda: build/libsplat_cuda.so

build/libsplat_cpu.so: src/splat_cpu.cpp src/splat.h
	@mkdir -p build
	$(CXX) -O3 -std=c++17 -Wall -Wextra -fopenmp -fPIC -shared $< -o $@

build/libsplat_cuda.so: src/splat.cu src/splat.h
	@mkdir -p build
	$(NVCC) -O3 -std=c++17 $(NVCCFLAGS) -Xcompiler -fPIC -shared $< -o $@

test: cpu
	python -m pytest -q

clean:
	rm -rf build

.PHONY: all cpu cuda test clean
