#pragma once

#include "stdafx.hpp"

#include "registers.hpp"

namespace Arches { namespace ISA { namespace RISCV {

	struct ExecutionItem
	{
		vaddr_t                    pc;
		IntegerRegisterFile*       int_regs{nullptr};
		FloatingPointRegisterFile* float_regs{nullptr};

		//Hardware thread executing the instruction, for instructions that expose it to the kernel.
		uint32_t tm_index{0};
		uint32_t tp_index{0};
		uint32_t thread_index{0};
	};
}}}
