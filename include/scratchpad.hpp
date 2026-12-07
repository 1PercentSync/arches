#pragma once
#include <cstdint>

//M2.7 TM scratchpad: the software-visible contract (docs/m2-scratchpad.md). Every TM has its own scratchpad,
//reached through the same address window in every TM: TPs use plain loads and stores, and mma() operands
//(A, Bt, C, D) may point into it. Threads of one TM synchronise with tm_barrier() (src/trax-kernel/custom-instr.hpp).
//Kernels address it only as scratch_base() + offset, so the same code runs natively and on the simulator.
namespace Scratchpad {

constexpr uint64_t BASE = 0x100000000ull;  //RISC-V address of this TM's scratchpad, the same in every TM (just above 4 GiB)
constexpr uint32_t BYTES = 65536;          //guaranteed size per TM; the simulator's scratch-bytes may be larger, never smaller
constexpr uint32_t ALIGN = 128;            //recommended alignment of tiles (no tile shares a 32-byte sector with another)
constexpr uint32_t TM_BARRIER_SLOT = 6;    //tm_barrier: custom-0, funct3 0, U-type sub-table slot 6 (.insn u 0x0b, rd, 48)

//[addr, addr + size) lies inside a scratchpad window of `bytes` bytes
constexpr bool contains(uint64_t addr, uint64_t size, uint64_t bytes = BYTES)
{
	return addr >= BASE && size <= bytes && addr - BASE <= bytes - size;
}

}
