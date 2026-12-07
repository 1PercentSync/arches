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

//M2.7e named TM barriers, after PTX bar.sync id, count: tm_named_barrier(id, count) releases once `count` threads of
//this TM have arrived at barrier `id`, whatever the TM's other threads do. Custom-0, funct3 2, I-type, imm 0, with
//rs1 = named_barrier_operand(id, count) (.insn i 0x0b, 2, rd, rs1, 0).
constexpr uint32_t NAMED_BARRIERS = 16;        //ids 0 .. 15, independent of each other and of the other barriers
constexpr uint32_t NAMED_BARRIER_FUNCT3 = 2;
constexpr uint32_t named_barrier_operand(uint32_t id, uint32_t count) { return (count << 4) | (id & 15u); }

//[addr, addr + size) lies inside a scratchpad window of `bytes` bytes
constexpr bool contains(uint64_t addr, uint64_t size, uint64_t bytes = BYTES)
{
	return addr >= BASE && size <= bytes && addr - BASE <= bytes - size;
}

}
