#pragma once
#include "stdafx.hpp"

#ifndef __riscv
static std::atomic_uint _next_thread;
#endif

// uint32_t inline fchthrd()
// {
// #ifdef __riscv
// 	uint32_t value = 0;
// 	asm volatile("fchthrd %0\n\t" : "=r" (value));
// 	return value;
// #else
// 	return _next_thread++;
// #endif
// }

uint32_t inline fchthrd()
{
#ifdef __riscv
	uint32_t value = 0;
	asm volatile(".insn i 0x000b, 0, %0, x0, 0\n\t" : "=r" (value));
	return value;
#else
	return _next_thread++;
#endif
}

#ifndef __riscv
void reset_fchthrd()
{
 	_next_thread = 0;
}
#endif

//Identity of the hardware thread running this code, packed as [31:16] TM index, [15:8] TP index
//within the TM, [7:0] thread index within the TP. Constant for the lifetime of the thread.
//Natively each std::thread gets a unique TP number so work can still be partitioned by id.
uint32_t inline thrdid()
{
#ifdef __riscv
	uint32_t value = 0;
	asm volatile(".insn u 0x0b, %0, 24\n\t" : "=r" (value)); //custom-0, funct3 0, sub-table slot 3
	return value;
#else
	static std::atomic_uint _next_native_id;
	static thread_local uint32_t id = ~0u;
	if(id == ~0u)
	{
		uint32_t n = _next_native_id++;
		id = ((n / 64) << 16) | ((n % 64) << 8);
	}
	return id;
#endif
}

inline uint32_t tm_index(uint32_t id)     { return id >> 16; }
inline uint32_t tp_index(uint32_t id)     { return (id >> 8) & 0xff; }
inline uint32_t thread_index(uint32_t id) { return id & 0xff; }

inline void ebreak()
{
	#ifdef __riscv
	asm volatile
	(
		"ebreak\n\t"
	);
	#endif
}

rtm::vec4 inline sample2d(Texture2D* texture, rtm::vec2 uv)
{
#ifdef __riscv
	uint32_t addr = (uint64_t)texture;
	register float src0 asm("f0") = *(float*)&addr;
	register float src1 asm("f1") = uv.x;
	register float src2 asm("f2") = uv.y;

	register float dst0 asm("f28");
	register float dst1 asm("f29");
	register float dst2 asm("f30");
	register float dst3 asm("f31");

	asm volatile(".insn i 0xb, 0x6, %0, %4, 0\n\t" : "=f" (dst0), "=f" (dst1), "=f" (dst2), "=f" (dst3) : "f" (src0), "f" (src1), "f" (src2));
	return rtm::vec4(dst0, dst1, dst2, dst3);
#else
	return texture->sample(uv);
#endif
}
