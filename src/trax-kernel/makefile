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
KERNELS := kernel nss serial-nss parallel-nss nss-scratch serial-nss-scratch parallel-nss-scratch
DUMPS := kernel.dump
.PHONY: all riscv riscv-dissasm clean $(addprefix riscv/,$(KERNELS) $(DUMPS))
all: riscv
riscv: $(RISCV_OUTPUT_DIR)/kernel
riscv-dissasm: $(addprefix $(RISCV_OUTPUT_DIR)/,$(DUMPS))
# Preserve the familiar target names while keeping generated files outside.
$(foreach name,$(KERNELS) $(DUMPS),$(eval riscv/$(name): $(RISCV_OUTPUT_DIR)/$(name)))
$(RISCV_OUTPUT_DIR):
	@mkdir -p "$@"
$(RISCV_OUTPUT_DIR)/kernel: main.cpp $(HEADERS) | $(RISCV_OUTPUT_DIR)
	$(RISCV_CXX) $(RISCV_FLAGS) -I ../../include main.cpp -o "$@"
$(RISCV_OUTPUT_DIR)/nss: main.cpp $(HEADERS) | $(RISCV_OUTPUT_DIR)
	$(RISCV_CXX) $(RISCV_FLAGS) -DTRAX_KERNEL_NSS=1 -I ../../include main.cpp -o "$@"
$(RISCV_OUTPUT_DIR)/serial-nss: main.cpp $(HEADERS) | $(RISCV_OUTPUT_DIR)
	$(RISCV_CXX) $(RISCV_FLAGS) -DTRAX_KERNEL_SERIAL_NSS=1 -I ../../include main.cpp -o "$@"
$(RISCV_OUTPUT_DIR)/parallel-nss: main.cpp $(HEADERS) | $(RISCV_OUTPUT_DIR)
	$(RISCV_CXX) $(RISCV_FLAGS) -DTRAX_KERNEL_PARALLEL_NSS=1 -I ../../include main.cpp -o "$@"
$(RISCV_OUTPUT_DIR)/nss-scratch: main.cpp $(HEADERS) | $(RISCV_OUTPUT_DIR)
	$(RISCV_CXX) $(RISCV_FLAGS) -DTRAX_KERNEL_NSS=1 -DTRAX_NSS_SCRATCH=1 -I ../../include main.cpp -o "$@"
$(RISCV_OUTPUT_DIR)/serial-nss-scratch: main.cpp $(HEADERS) | $(RISCV_OUTPUT_DIR)
	$(RISCV_CXX) $(RISCV_FLAGS) -DTRAX_KERNEL_SERIAL_NSS=1 -DTRAX_NSS_SCRATCH=1 -I ../../include main.cpp -o "$@"
$(RISCV_OUTPUT_DIR)/parallel-nss-scratch: main.cpp $(HEADERS) | $(RISCV_OUTPUT_DIR)
	$(RISCV_CXX) $(RISCV_FLAGS) -DTRAX_KERNEL_PARALLEL_NSS=1 -DTRAX_NSS_SCRATCH=1 -I ../../include main.cpp -o "$@"
$(RISCV_OUTPUT_DIR)/%.dump: $(RISCV_OUTPUT_DIR)/%
	$(RISCV_OBJDUMP) -d -x "$<" > "$@"
clean:
	$(RM) $(addprefix $(RISCV_OUTPUT_DIR)/,$(KERNELS) $(DUMPS))
