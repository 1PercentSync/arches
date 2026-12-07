#pragma once
#include "stdafx.hpp"
#include "mma-desc.hpp"
#include "scratchpad.hpp"
#ifndef __riscv
#include "mma-ref.hpp" //native runs compute mma() with the host reference
#endif

#ifndef __riscv
#include <mutex>
#include <condition_variable>
#include <cstring>
#include <map>
#include <new>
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

//M2.7 TM scratchpad (docs/m2-scratchpad.md, include/scratchpad.hpp): this TM's scratchpad, Scratchpad::BYTES
//(64 KB) shared by every thread of the TM and private to it. Plain loads and stores, naturally aligned and
//inside the window; zero at the start, kept across barriers and frames. Use only scratch_base() + offset.
//On the simulator it is the fixed window Scratchpad::BASE, the same address in every TM; natively each native
//TM (tm_index of thrdid()) gets its own zeroed, 128-byte aligned host buffer on first use.
inline uint8_t* scratch_base()
{
#ifdef __riscv
	return reinterpret_cast<uint8_t*>(uintptr_t(Scratchpad::BASE));
#else
	static thread_local uint8_t* mine = nullptr;
	if(!mine)
	{
		static std::mutex buffers_mutex;
		static std::map<uint32_t, uint8_t*> buffers; //never freed: they live as long as the native run
		const uint32_t tm = tm_index(thrdid());
		std::lock_guard<std::mutex> lock(buffers_mutex);
		uint8_t*& buffer = buffers[tm];
		if(!buffer)
		{
			buffer = static_cast<uint8_t*>(::operator new(Scratchpad::BYTES, std::align_val_t(Scratchpad::ALIGN)));
			std::memset(buffer, 0, Scratchpad::BYTES);
		}
		mine = buffer;
	}
	return mine;
#endif
}

#ifndef __riscv
static std::condition_variable _native_tm_barrier_cv;
#endif

//TM barrier (M2.7): returns once every thread of this TM has called it; other TMs are not involved, fchthrd()
//is not reset and global stores are not waited for. Scratchpad stores and mma results that a thread made
//visible to itself before the call (its mma_wait done) are visible to every thread of the TM after it;
//barrier() and barrier_group() order the scratchpad the same way. Every thread of the TM must call it the
//same number of times (as with barrier()), so it does not fit the thread split, where PT threads share the
//TM (use tm_named_barrier() for a team inside the TM). Returns the number of tm_barriers this TM has completed. Natively the TM is the group of native threads
//with the same tm_index (thrdid() puts 64 native threads in each).
uint32_t inline tm_barrier()
{
#ifdef __riscv
	uint32_t value = 0;
	asm volatile(".insn u 0x0b, %0, 48\n\t" : "=r" (value) : : "memory"); //custom-0, funct3 0, sub-table slot 6
	return value;
#else
	struct TmBarrier { uint32_t arrived = 0, generation = 0; };
	static std::map<uint32_t, TmBarrier> tms;
	const uint32_t tm = tm_index(thrdid());
	const uint32_t first = 64 * tm;
	const uint32_t participants = _native_barrier_threads - first < 64 ? _native_barrier_threads - first : 64;
	std::unique_lock<std::mutex> lock(_native_barrier_mutex);
	TmBarrier& t = tms[tm];
	const uint32_t generation = t.generation;
	if(++t.arrived == participants)
	{
		t.arrived = 0;
		++t.generation;
		_native_tm_barrier_cv.notify_all();
	}
	else
	{
		_native_tm_barrier_cv.wait(lock, [&] { return t.generation != generation; });
	}
	return t.generation;
#endif
}

//Named TM barrier (M2.7e, after PTX bar.sync id, count): returns once `count` threads of this TM have called it with
//the same id; the TM's other threads are not involved, so it is the barrier of a team inside a TM (a CTA), for
//example the denoiser threads of a TM that also runs PT threads. Visibility as tm_barrier(): scratchpad stores and
//mma results a thread made visible to itself before the call are visible to the rest of the team after it. id is
//0 .. Scratchpad::NAMED_BARRIERS - 1; ids are independent of each other and of the other barriers. Every arrival of
//one round must pass the same count, at most the TM's thread count, and exactly `count` threads must arrive.
//Returns how many times this id has completed in this TM. Natively the TM is the group of native threads with the
//same tm_index.
uint32_t inline tm_named_barrier(uint32_t id, uint32_t count)
{
#ifdef __riscv
	uint32_t value = 0;
	const uint32_t operand = Scratchpad::named_barrier_operand(id, count);
	asm volatile(".insn i 0x0b, 2, %0, %1, 0\n\t" : "=r" (value) : "r" (operand) : "memory"); //custom-0, funct3 2
	return value;
#else
	struct Named { uint32_t arrived = 0, generation = 0, count = 0; };
	static std::map<uint64_t, Named> barriers;
	const uint64_t key = (uint64_t(tm_index(thrdid())) << 8) | (id & 15u);
	std::unique_lock<std::mutex> lock(_native_barrier_mutex);
	Named& b = barriers[key];
	if(b.arrived == 0) b.count = count;
	else if(b.count != count)
	{
		printf("tm_named_barrier %u: count %u, but this round started with %u\n", id, count, b.count);
		std::abort();
	}
	const uint32_t generation = b.generation;
	if(++b.arrived == count)
	{
		b.arrived = 0;
		++b.generation;
		_native_tm_barrier_cv.notify_all();
	}
	else
	{
		_native_tm_barrier_cv.wait(lock, [&] { return b.generation != generation; });
	}
	return b.generation;
#endif
}

//Matrix multiply-accumulate D = A x B + C on the TM's matrix unit (M2). Formats: include/mma-desc.hpp;
//numeric contract: include/mma-ref.hpp. A and Bt hold FP16 bit patterns, C and D are FP32. Each operand lies
//wholly in this TM's scratchpad (scratch_base(), M2.7) or in global memory, never on the thread stack; the
//four may mix. c may be nullptr for C = 0 (ldc then unused). Asynchronous: the call returns once the
//instruction has issued and the returned status is still pending; pass it to mma_wait() before reading D.
//A value that does not fit its 16-bit descriptor field returns FieldOverflow without issuing.
//Scratchpad operands and a null C work on the simulator since M2.7d (the unit reaches the scratchpad through its own port).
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
