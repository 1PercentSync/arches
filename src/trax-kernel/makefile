RISCV_CXX ?= riscv64-unknown-elf-g++
RISCV_OBJDUMP ?= riscv64-unknown-elf-objdump

# The simulator decodes rv64imaf only (no compressed instructions), and the kernel links no library.
RISCV_FLAGS ?= -march=rv64imaf_zicsr -mabi=lp64f -mno-relax -nostdlib -emain -Wstack-usage=512 -Ofast

# Debian's gcc-riscv64-unknown-elf keeps the C headers in picolibc's directory.
PICOLIBC_INCLUDE := $(wildcard /usr/lib/picolibc/riscv64-unknown-elf/include)
ifneq ($(PICOLIBC_INCLUDE),)
RISCV_FLAGS += -isystem $(PICOLIBC_INCLUDE)
endif

HEADERS := ../../include/parallel-layout.hpp  $(wildcard *.hpp) $(wildcard ../../include/rtm/*.hpp) $(wildcard ../../include/synthetic-denoiser*.hpp)

.PHONY: all riscv riscv-dissasm clean

all: riscv

# "riscv" is also the output directory, so the real targets are the files inside it.
riscv: riscv/kernel

riscv-dissasm: riscv/kernel.dump

riscv/kernel: main.cpp $(HEADERS)
	$(RISCV_CXX) $(RISCV_FLAGS) -I ../../include ./main.cpp -o $@

riscv/kernel.dump: riscv/kernel
	$(RISCV_OBJDUMP) -d -x $< > $@

# Test kernel for the thrdid instruction (not part of `all`, not checked in).
riscv/thrdid-test: main.cpp $(HEADERS)
	$(RISCV_CXX) $(RISCV_FLAGS) -DTRAX_KERNEL_TEST_THRDID=1 -I ../../include ./main.cpp -o $@

# Test kernel for the barrier instruction (not part of `all`, not checked in).
riscv/barrier-test: main.cpp $(HEADERS)
	$(RISCV_CXX) $(RISCV_FLAGS) -DTRAX_KERNEL_TEST_BARRIER=1 -I ../../include ./main.cpp -o $@

riscv/serial: main.cpp $(HEADERS)
	$(RISCV_CXX) $(RISCV_FLAGS) -I ../../include ./main.cpp -o $@

clean:
	rm -f riscv/*

# Standalone synthetic denoiser; keeps the checked-in PT kernel untouched.
riscv/denoiser: main.cpp $(HEADERS) ../../include/synthetic-denoiser.hpp ../../include/synthetic-denoiser-host.hpp
	$(RISCV_CXX) $(RISCV_FLAGS) -I ../../include ./main.cpp -o $@

riscv/parallel: main.cpp $(HEADERS) ../../include/parallel-layout.hpp
	$(RISCV_CXX) $(RISCV_FLAGS) -I ../../include ./main.cpp -o $@

# Generated output directories are intentionally absent from the source package.
riscv/kernel riscv/kernel.dump riscv/thrdid-test riscv/barrier-test riscv/serial riscv/denoiser riscv/parallel: | riscv-dir

.PHONY: riscv-dir
riscv-dir:
	@mkdir -p riscv
