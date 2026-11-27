CU_FILES = $(sort $(wildcard *.cu))
H_FILES = $(sort $(wildcard *.h))

OBJ_FILES = $(CU_FILES:%.cu=%)

NVCC ?= nvcc
NVCC_FLAGS = -O3 -lineinfo \
             -gencode arch=compute_80,code=sm_80 \
             -gencode arch=compute_89,code=sm_89 \
             -gencode arch=compute_90,code=sm_90
LDFLAGS = -lcublas -lcurand

.PHONY: all clean

all: $(OBJ_FILES)

%: %.cu $(H_FILES)
	$(NVCC) $(NVCC_FLAGS) -I . $< -o $@ $(LDFLAGS)

clean:
	-rm -f $(OBJ_FILES)
