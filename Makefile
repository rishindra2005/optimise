NVCC ?= $(shell which nvcc 2>/dev/null || echo .venv/lib/python3.12/site-packages/nvidia/cu13/bin/nvcc)
CUDA_ARCH ?= sm_89
NVCC_FLAGS ?= -O3 -arch=$(CUDA_ARCH) -m64 -I.

BENCHMARK_SRCS := $(wildcard benchmarks/*.cu)
BENCHMARK_BINS := $(patsubst %.cu,%,$(BENCHMARK_SRCS))

TOOL_SRCS := $(filter-out tools/profile_engine_breakdown.cu tools/profile_mtp_breakdown.cu, $(wildcard tools/*.cu))
TOOL_BINS := $(patsubst %.cu,%,$(TOOL_SRCS))

ENGINE_LIB := src/libqwen35_sm89.so

.PHONY: all engine benchmarks tools clean

all: engine benchmarks tools

engine: $(ENGINE_LIB)

$(ENGINE_LIB): src/qwen35_sm89_engine.cu src/qwen35_sm89_engine.h
	$(NVCC) $(NVCC_FLAGS) -shared -Xcompiler -fPIC $< -o $@

benchmarks: $(BENCHMARK_BINS)

benchmarks/%: benchmarks/%.cu
	$(NVCC) $(NVCC_FLAGS) $< -o $@

tools: $(TOOL_BINS)

tools/%: tools/%.cu $(ENGINE_LIB)
	$(NVCC) $(NVCC_FLAGS) $< -Lsrc -lqwen35_sm89 -Xlinker -rpath,\$$ORIGIN/../src -o $@

clean:
	rm -f $(ENGINE_LIB) $(BENCHMARK_BINS) $(TOOL_BINS)
