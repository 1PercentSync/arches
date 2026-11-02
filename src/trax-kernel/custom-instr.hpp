#pragma once
#include "stdafx.hpp"

#ifndef __riscv
#include <mutex>
#include <condition_variable>
static std::atomic_uint _next_thread;
static uint32_t _native_tps=64, _native_slots=1;
inline void set_native_topology(uint32_t tps, uint32_t slots) { _native_tps=tps; _native_slots=slots; }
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
		id = ((n / (_native_tps * _native_slots)) << 16) | (((n / _native_slots) % _native_tps) << 8) | (n % _native_slots);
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

//Denoiser-only barrier: never resets the global PT work counter.
#ifndef __riscv
static std::mutex _den_mutex;
static std::condition_variable _den_cv;
static uint32_t _den_expected=1, _den_arrived=0, _den_generation=0;
inline void set_native_denoiser_threads(uint32_t n) { _den_expected=n; }
#endif
inline uint32_t denoiser_barrier()
{
#ifdef __riscv
    uint32_t value;
    asm volatile(".insn u 0x0b, %0, 40\n\t" : "=r"(value) : : "memory");
    return value;
#else
    std::unique_lock<std::mutex> lock(_den_mutex);
    const uint32_t generation=_den_generation;
    if(++_den_arrived==_den_expected)
    { _den_arrived=0; ++_den_generation; _den_cv.notify_all(); }
    else _den_cv.wait(lock,[&]{ return _den_generation!=generation; });
    return _den_generation;
#endif
}
