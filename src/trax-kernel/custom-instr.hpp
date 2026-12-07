#pragma once
#include "stdafx.hpp"
#include "mma-desc.hpp"
#ifndef __riscv
#include "mma-ref.hpp" //native runs compute mma() with the host reference
#endif

#ifndef __riscv
#include <mutex>
#include <condition_variable>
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

#ifndef __riscv
static std::mutex _native_barrier_mutex;
static std::condition_variable _native_barrier_cv;
static uint32_t _native_barrier_threads = 1, _native_barrier_arrived = 0, _native_barrier_generation = 0;

//Number of std::threads that will take part in barrier(); set before launching them.
inline void set_native_barrier_threads(uint32_t n) { _native_barrier_threads = n; }
#endif

//Global barrier: returns once every hardware thread has called it. The work index handed out by
//fchthrd() restarts from 0 afterwards, and every store issued before the barrier has reached DRAM.
//Every thread must reach each barrier: a thread that exits early leaves the others waiting forever.
//Returns the number of barriers completed so far.
uint32_t inline barrier()
{
#ifdef __riscv
	uint32_t value = 0;
	//Tell the compiler that shared memory may change across this synchronization point.
	asm volatile(".insn u 0x0b, %0, 32\n\t" : "=r" (value) : : "memory"); //custom-0, funct3 0, sub-table slot 4
	return value;
#else
	std::unique_lock<std::mutex> lock(_native_barrier_mutex);
	uint32_t generation = _native_barrier_generation;
	if(++_native_barrier_arrived == _native_barrier_threads)
	{
		_native_barrier_arrived = 0;
		_next_thread = 0;
		++_native_barrier_generation;
		_native_barrier_cv.notify_all();
	}
	else
	{
		_native_barrier_cv.wait(lock, [&] { return _native_barrier_generation != generation; });
	}
	return _native_barrier_generation;
#endif
}

//Group barrier (ByTM): synchronizes only the TMs belonging to this thread's TM group and waits for
//this group's in-flight stores to reach DRAM. Does not reset fchthrd() or stall the other TM group.
uint32_t inline barrier_group()
{
#ifdef __riscv
	uint32_t value = 0;
	asm volatile(".insn u 0x0b, %0, 40\n\t" : "=r" (value) : : "memory"); //custom-0, funct3 0, sub-table slot 5
	return value;
#else
	return barrier();
#endif
}

//Matrix multiply-accumulate D = A x B + C on the TM's matrix unit (M2). Formats: include/mma-desc.hpp;
//numeric contract: include/mma-ref.hpp. A and Bt hold FP16 bit patterns, C and D are FP32, all in global
//memory (not on the thread stack). Asynchronous: the call returns once the instruction has issued and the
//returned status is still pending; pass it to mma_wait() before reading D.
//A value that does not fit its 16-bit descriptor field returns FieldOverflow without issuing.
inline uint32_t mma(const uint16_t* a, const uint16_t* bt, const float* c, float* d,
	uint32_t m, uint32_t n, uint32_t k, uint32_t lda, uint32_t ldb, uint32_t ldc, uint32_t ldd)
{
	const MMADesc::Fields f{uint64_t(uintptr_t(a)), uint64_t(uintptr_t(bt)), uint64_t(uintptr_t(c)), uint64_t(uintptr_t(d)), lda, ldb, ldc, ldd, m, n, k};
	if(!MMADesc::fits_registers(f)) return uint32_t(MMADesc::Status::FieldOverflow);
#ifdef __riscv
	uint64_t r[MMADesc::REGISTERS];
	MMADesc::to_registers(f, r);
	//The descriptor must sit in six consecutive registers starting at rs1; a0..a5 are x10..x15.
	register uint64_t r0 asm("a0") = r[0];
	register uint64_t r1 asm("a1") = r[1];
	register uint64_t r2 asm("a2") = r[2];
	register uint64_t r3 asm("a3") = r[3];
	register uint64_t r4 asm("a4") = r[4];
	register uint64_t r5 asm("a5") = r[5];
	uint32_t status;
	//custom-0, funct3 1, I-type, imm 0. "memory": stores to A, Bt, C stay before it, loads of D stay after mma_wait.
	//"=&r": the status never lands in a0..a5, so setting up the next mma's descriptor does not have to move a
	//pending status out of the way (that move would wait for the answer and serialise mmas issued together).
	asm volatile(".insn i 0x0b, 1, %0, %1, 0\n\t" : "=&r" (status) : "r" (r0), "r" (r1), "r" (r2), "r" (r3), "r" (r4), "r" (r5) : "memory");
	return status;
#else
	const MMARef::Shape s{m, n, k, lda, ldb, ldc, ldd};
	return uint32_t(MMARef::mma(s, a, bt, c, d));
#endif
}

//Waits for an earlier mma and returns its status (MMADesc::Status). The move reads the status register,
//so the TP holds this thread until the matrix unit has answered; in-order issue then keeps every later
//load of D behind it.
inline uint32_t mma_wait(uint32_t status)
{
#ifdef __riscv
	uint32_t result;
	asm volatile("mv %0, %1\n\t" : "=r" (result) : "r" (status) : "memory");
	return result;
#else
	return status;
#endif
}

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
