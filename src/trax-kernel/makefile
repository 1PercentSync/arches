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
KERNELS := kernel thrdid-test barrier-test denoiser den-args-test stack-test serial parallel-role-test parallel-work-test parallel mma-test mma-data-test mma-order-test mma-dep-test mma-sync-test mma-fence-test scratch-test tm-barrier-test mma-scratch-test named-barrier-test denoiser-mma serial-mma parallel-mma nss serial-nss parallel-nss nss-scratch serial-nss-scratch parallel-nss-scratch
DUMPS := kernel.dump denoiser.dump
STACK_TEST_BYTES ?= 49152
.PHONY: all riscv riscv-dissasm clean $(addprefix riscv/,$(KERNELS) $(DUMPS))
all: riscv
riscv: $(addprefix $(RISCV_OUTPUT_DIR)/,kernel denoiser)
riscv-dissasm: $(addprefix $(RISCV_OUTPUT_DIR)/,$(DUMPS))
# Preserve the familiar target names while keeping generated files outside.
$(foreach name,$(KERNELS) $(DUMPS),$(eval riscv/$(name): $(RISCV_OUTPUT_DIR)/$(name)))
$(RISCV_OUTPUT_DIR):
	@mkdir -p "$@"
$(RISCV_OUTPUT_DIR)/kernel: main.cpp $(HEADERS) | $(RISCV_OUTPUT_DIR)
	$(RISCV_CXX) $(RISCV_FLAGS) -I ../../include main.cpp -o "$@"
$(RISCV_OUTPUT_DIR)/thrdid-test: main.cpp $(HEADERS) | $(RISCV_OUTPUT_DIR)
	$(RISCV_CXX) $(RISCV_FLAGS) -DTRAX_KERNEL_TEST_THRDID=1 -I ../../include main.cpp -o "$@"
$(RISCV_OUTPUT_DIR)/parallel-role-test: main.cpp $(HEADERS) | $(RISCV_OUTPUT_DIR)
	$(RISCV_CXX) $(RISCV_FLAGS) -DTRAX_KERNEL_TEST_PARALLEL_ROLES=1 -I ../../include main.cpp -o "$@"
$(RISCV_OUTPUT_DIR)/parallel-work-test: main.cpp $(HEADERS) | $(RISCV_OUTPUT_DIR)
	$(RISCV_CXX) $(RISCV_FLAGS) -DTRAX_KERNEL_TEST_PARALLEL_WORK=1 -I ../../include main.cpp -o "$@"
$(RISCV_OUTPUT_DIR)/barrier-test: main.cpp $(HEADERS) | $(RISCV_OUTPUT_DIR)
	$(RISCV_CXX) $(RISCV_FLAGS) -DTRAX_KERNEL_TEST_BARRIER=1 -I ../../include main.cpp -o "$@"
$(RISCV_OUTPUT_DIR)/denoiser: main.cpp $(HEADERS) | $(RISCV_OUTPUT_DIR)
	$(RISCV_CXX) $(RISCV_FLAGS) -DTRAX_KERNEL_DENOISER=1 -I ../../include main.cpp -o "$@"
$(RISCV_OUTPUT_DIR)/serial: main.cpp $(HEADERS) | $(RISCV_OUTPUT_DIR)
	$(RISCV_CXX) $(RISCV_FLAGS) -DTRAX_KERNEL_SERIAL=1 -I ../../include main.cpp -o "$@"
$(RISCV_OUTPUT_DIR)/parallel: main.cpp $(HEADERS) | $(RISCV_OUTPUT_DIR)
	$(RISCV_CXX) $(RISCV_FLAGS) -DTRAX_KERNEL_PARALLEL=1 -I ../../include main.cpp -o "$@"
# M2.6c: the same denoiser kernels with both projections on the matrix unit; run them with --den-mma=1.
$(RISCV_OUTPUT_DIR)/denoiser-mma: main.cpp $(HEADERS) | $(RISCV_OUTPUT_DIR)
	$(RISCV_CXX) $(RISCV_FLAGS) -DTRAX_KERNEL_DENOISER=1 -DTRAX_DEN_MMA=1 -I ../../include main.cpp -o "$@"
$(RISCV_OUTPUT_DIR)/serial-mma: main.cpp $(HEADERS) | $(RISCV_OUTPUT_DIR)
	$(RISCV_CXX) $(RISCV_FLAGS) -DTRAX_KERNEL_SERIAL=1 -DTRAX_DEN_MMA=1 -I ../../include main.cpp -o "$@"
$(RISCV_OUTPUT_DIR)/parallel-mma: main.cpp $(HEADERS) | $(RISCV_OUTPUT_DIR)
	$(RISCV_CXX) $(RISCV_FLAGS) -DTRAX_KERNEL_PARALLEL=1 -DTRAX_DEN_MMA=1 -I ../../include main.cpp -o "$@"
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
$(RISCV_OUTPUT_DIR)/den-args-test: main.cpp $(HEADERS) | $(RISCV_OUTPUT_DIR)
	$(RISCV_CXX) $(RISCV_FLAGS) -DTRAX_KERNEL_TEST_DEN_ARGS=1 -I ../../include main.cpp -o "$@"
$(RISCV_OUTPUT_DIR)/stack-test: main.cpp $(HEADERS) | $(RISCV_OUTPUT_DIR)
	$(RISCV_CXX) $(RISCV_FLAGS) -DTRAX_KERNEL_TEST_STACK=$(STACK_TEST_BYTES) -I ../../include main.cpp -o "$@"
$(RISCV_OUTPUT_DIR)/mma-test: main.cpp $(HEADERS) | $(RISCV_OUTPUT_DIR)
	$(RISCV_CXX) $(RISCV_FLAGS) -DTRAX_KERNEL_TEST_MMA=1 -I ../../include main.cpp -o "$@"
$(RISCV_OUTPUT_DIR)/mma-data-test: main.cpp $(HEADERS) | $(RISCV_OUTPUT_DIR)
	$(RISCV_CXX) $(RISCV_FLAGS) -DTRAX_KERNEL_TEST_MMA_DATA=1 -I ../../include main.cpp -o "$@"
$(RISCV_OUTPUT_DIR)/mma-order-test: main.cpp $(HEADERS) | $(RISCV_OUTPUT_DIR)
	$(RISCV_CXX) $(RISCV_FLAGS) -DTRAX_KERNEL_TEST_MMA_ORDER=1 -I ../../include main.cpp -o "$@"
$(RISCV_OUTPUT_DIR)/mma-dep-test: main.cpp $(HEADERS) | $(RISCV_OUTPUT_DIR)
	$(RISCV_CXX) $(RISCV_FLAGS) -DTRAX_KERNEL_TEST_MMA_DEP=1 -I ../../include main.cpp -o "$@"
$(RISCV_OUTPUT_DIR)/mma-sync-test: main.cpp $(HEADERS) | $(RISCV_OUTPUT_DIR)
	$(RISCV_CXX) $(RISCV_FLAGS) -DTRAX_KERNEL_TEST_MMA_SYNC=1 -I ../../include main.cpp -o "$@"

$(RISCV_OUTPUT_DIR)/mma-fence-test: main.cpp $(HEADERS) | $(RISCV_OUTPUT_DIR)
	$(RISCV_CXX) $(RISCV_FLAGS) -DTRAX_KERNEL_TEST_MMA_FENCE=1 -I ../../include main.cpp -o "$@"

$(RISCV_OUTPUT_DIR)/scratch-test: main.cpp $(HEADERS) | $(RISCV_OUTPUT_DIR)
	$(RISCV_CXX) $(RISCV_FLAGS) -DTRAX_KERNEL_TEST_SCRATCH=1 -I ../../include main.cpp -o "$@"

$(RISCV_OUTPUT_DIR)/tm-barrier-test: main.cpp $(HEADERS) | $(RISCV_OUTPUT_DIR)
	$(RISCV_CXX) $(RISCV_FLAGS) -DTRAX_KERNEL_TEST_TM_BARRIER=1 -I ../../include main.cpp -o "$@"

$(RISCV_OUTPUT_DIR)/mma-scratch-test: main.cpp $(HEADERS) | $(RISCV_OUTPUT_DIR)
	$(RISCV_CXX) $(RISCV_FLAGS) -DTRAX_KERNEL_TEST_MMA_SCRATCH=1 -I ../../include main.cpp -o "$@"

$(RISCV_OUTPUT_DIR)/named-barrier-test: main.cpp $(HEADERS) | $(RISCV_OUTPUT_DIR)
	$(RISCV_CXX) $(RISCV_FLAGS) -DTRAX_KERNEL_TEST_NAMED_BARRIER=1 -I ../../include main.cpp -o "$@"

$(RISCV_OUTPUT_DIR)/%.dump: $(RISCV_OUTPUT_DIR)/%
	$(RISCV_OBJDUMP) -d -x "$<" > "$@"
clean:
	$(RM) $(addprefix $(RISCV_OUTPUT_DIR)/,$(KERNELS) $(DUMPS))
