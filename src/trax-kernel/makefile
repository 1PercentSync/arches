RISCV_CXX ?= riscv64-unknown-elf-g++
RISCV_OBJDUMP ?= riscv64-unknown-elf-objdump

# The simulator decodes rv64imaf only (no compressed instructions), and the kernel links no library.
RISCV_FLAGS ?= -march=rv64imaf_zicsr -mabi=lp64f -mno-relax -nostdlib -emain -Wstack-usage=512 -Ofast

# Debian's gcc-riscv64-unknown-elf keeps the C headers in picolibc's directory.
PICOLIBC_INCLUDE := $(wildcard /usr/lib/picolibc/riscv64-unknown-elf/include)
ifneq ($(PICOLIBC_INCLUDE),)
RISCV_FLAGS += -isystem $(PICOLIBC_INCLUDE)
endif

HEADERS := $(wildcard *.hpp) $(wildcard ../../include/rtm/*.hpp)

.PHONY: all riscv riscv-dissasm clean

all: riscv riscv-dissasm

# "riscv" is also the output directory, so the real targets are the files inside it.
riscv: riscv/kernel riscv/denoiser

riscv-dissasm: riscv/kernel.dump riscv/denoiser.dump

riscv/kernel: main.cpp $(HEADERS)
	$(RISCV_CXX) $(RISCV_FLAGS) -I ../../include ./main.cpp -o $@

# The synthetic denoiser on its own.
riscv/denoiser: main.cpp $(HEADERS)
	$(RISCV_CXX) $(RISCV_FLAGS) -DTRAX_KERNEL_DENOISER=1 -I ../../include ./main.cpp -o $@

riscv/%.dump: riscv/%
	$(RISCV_OBJDUMP) -d -x $< > $@

# Test kernel for the thrdid instruction (not part of `all`, not checked in).
riscv/thrdid-test: main.cpp $(HEADERS)
	$(RISCV_CXX) $(RISCV_FLAGS) -DTRAX_KERNEL_TEST_THRDID=1 -I ../../include ./main.cpp -o $@

# Test kernel for the barrier instruction (not part of `all`, not checked in).
riscv/barrier-test: main.cpp $(HEADERS)
	$(RISCV_CXX) $(RISCV_FLAGS) -DTRAX_KERNEL_TEST_BARRIER=1 -I ../../include ./main.cpp -o $@

# Test kernel for the denoiser arguments (not part of `all`, not checked in).
riscv/den-args-test: main.cpp $(HEADERS)
	$(RISCV_CXX) $(RISCV_FLAGS) -DTRAX_KERNEL_TEST_DEN_ARGS=1 -I ../../include ./main.cpp -o $@

# Test kernel for the thread stack, using STACK_TEST_BYTES of it (not part of `all`, not checked in).
STACK_TEST_BYTES ?= 49152
riscv/stack-test: main.cpp $(HEADERS)
	$(RISCV_CXX) $(RISCV_FLAGS) -DTRAX_KERNEL_TEST_STACK=$(STACK_TEST_BYTES) -I ../../include ./main.cpp -o $@

clean:
	rm -f riscv/*
