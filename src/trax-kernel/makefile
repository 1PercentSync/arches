RISCV_CXX ?= riscv64-unknown-elf-g++
RISCV_OBJDUMP ?= riscv64-unknown-elf-objdump
# Generated kernels live outside the source repository. Override for a local
# output location, e.g. RISCV_OUTPUT_DIR=/mnt/e/Arches/output/kernels.
RISCV_OUTPUT_DIR ?= ../../../arches-runtime/kernels/trax
RISCV_FLAGS ?= -march=rv64imaf_zicsr -mabi=lp64f -mno-relax -nostdlib -emain -Wstack-usage=512 -Ofast
PICOLIBC_INCLUDE := $(wildcard /usr/lib/picolibc/riscv64-unknown-elf/include)
ifneq ($(PICOLIBC_INCLUDE),)
RISCV_FLAGS += -isystem $(PICOLIBC_INCLUDE)
endif
HEADERS := $(wildcard *.hpp) $(wildcard ../../include/*.hpp) $(wildcard ../../include/rtm/*.hpp)
KERNELS := kernel thrdid-test barrier-test denoiser serial parallel rr-e-core
.PHONY: all riscv riscv-dissasm clean $(addprefix riscv/,$(KERNELS))
all: riscv
riscv: $(RISCV_OUTPUT_DIR)/kernel
riscv-dissasm: $(RISCV_OUTPUT_DIR)/kernel.dump
# Preserve the familiar target names while keeping generated files outside.
$(foreach name,$(KERNELS),$(eval riscv/$(name): $(RISCV_OUTPUT_DIR)/$(name)))
$(RISCV_OUTPUT_DIR):
	@mkdir -p "$@"
$(RISCV_OUTPUT_DIR)/kernel $(RISCV_OUTPUT_DIR)/denoiser $(RISCV_OUTPUT_DIR)/serial $(RISCV_OUTPUT_DIR)/parallel: main.cpp $(HEADERS) | $(RISCV_OUTPUT_DIR)
	$(RISCV_CXX) $(RISCV_FLAGS) -I ../../include main.cpp -o "$@"
$(RISCV_OUTPUT_DIR)/thrdid-test: main.cpp $(HEADERS) | $(RISCV_OUTPUT_DIR)
	$(RISCV_CXX) $(RISCV_FLAGS) -DTRAX_KERNEL_TEST_THRDID=1 -I ../../include main.cpp -o "$@"
$(RISCV_OUTPUT_DIR)/barrier-test: main.cpp $(HEADERS) | $(RISCV_OUTPUT_DIR)
	$(RISCV_CXX) $(RISCV_FLAGS) -DTRAX_KERNEL_TEST_BARRIER=1 -I ../../include main.cpp -o "$@"
$(RISCV_OUTPUT_DIR)/rr-e-core: main.cpp $(HEADERS) | $(RISCV_OUTPUT_DIR)
	$(RISCV_CXX) $(RISCV_FLAGS) -DTRAX_ENABLE_RR_E=1 -fno-fast-math -ffp-contract=off -I ../../include main.cpp -o "$@"
$(RISCV_OUTPUT_DIR)/kernel.dump: $(RISCV_OUTPUT_DIR)/kernel
	$(RISCV_OBJDUMP) -d -x "$<" > "$@"
clean:
	$(RM) $(addprefix $(RISCV_OUTPUT_DIR)/,$(KERNELS)) $(RISCV_OUTPUT_DIR)/kernel.dump
