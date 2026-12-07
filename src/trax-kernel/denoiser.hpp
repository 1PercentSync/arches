#pragma once
#include "stdafx.hpp"

#include "include.hpp"
#include "custom-instr.hpp"
#ifdef _MSC_VER
#include <malloc.h>
#endif

//Token index of key k of the window at (x0, y0): its 64 tokens row by row, then the 8 above, below, left and right of it.
//A border token outside the grid is replaced by its mirror image about the edge token.
inline static uint32_t den_key_token(uint32_t k, int32_t x0, int32_t y0, int32_t width, int32_t height)
{
	const int32_t i = k;
	int32_t x, y;
	if(i < 64)      x = x0 + i % 8,  y = y0 + i / 8;
	else if(i < 72) x = x0 + i - 64, y = y0 - 1;
	else if(i < 80) x = x0 + i - 72, y = y0 + 8;
	else if(i < 88) x = x0 - 1,      y = y0 + i - 80;
	else            x = x0 + 8,      y = y0 + i - 88;
	if(x < 0) x = 1; else if(x >= width) x = width - 2;
	if(y < 0) y = 1; else if(y >= height) y = height - 2;
	return y * width + x;
}

//Copies n floats, a multiple of 8, from memory to the stack with 8 loads in flight at a time
inline static void den_load(float* dst, const float* src, uint32_t n)
{
	for(uint32_t i = 0; i < n; i += 8)
	{
		const float a = src[i], b = src[i + 1], c = src[i + 2], d = src[i + 3], e = src[i + 4], f = src[i + 5], g = src[i + 6], h = src[i + 7];
		dst[i] = a, dst[i + 1] = b, dst[i + 2] = c, dst[i + 3] = d, dst[i + 4] = e, dst[i + 5] = f, dst[i + 6] = g, dst[i + 7] = h;
	}
}

//out[m][n] = dot product of row m of a and row n of b, rows of K floats, K a multiple of 8.
//Walks pointers 8 products at a time: indexing with 32-bit counters costs 12 instructions a product, this about 3.
inline static void den_dots(float* out, const float* a, uint32_t M, const float* b, uint32_t N, uint32_t K)
{
	for(const float* a_end = a + M * K; a < a_end; a += K)
		for(const float* row = b, * b_end = b + N * K; row < b_end; row += K)
		{
			float acc = 0.0f;
			for(const float* p = a, * q = row, * p_end = a + K; p < p_end; p += 8, q += 8)
				acc += p[0] * q[0] + p[1] * q[1] + p[2] * q[2] + p[3] * q[3] + p[4] * q[4] + p[5] * q[5] + p[6] * q[6] + p[7] * q[7];
			*out++ = acc;
		}
}

struct DenoiserPassBuffers
{
	const float* input;
	const float* weights;
	float* output;
};

//The block on one window, reading the pass's input region and weight set.
//Weight set, in reading order: the key norm's gain [C], the query/key and the value projections [32][C] each
inline static void den_window(const TRaXKernelArgs& args, const DenoiserPassBuffers& buffers, uint32_t window)
{
	const uint32_t C = args.den_channels, width = args.den_width, height = args.den_height;
	const float* weights = buffers.weights;
	const int32_t x0 = 8 * (window % (width / 8)), y0 = 8 * (window / (width / 8));

#ifdef _MSC_VER
	auto* keys = static_cast<float*>(_alloca(96 * C * sizeof(float)));
#else
	float keys[96 * C];
#endif
	for(uint32_t k = 0; k < 96; ++k)
		den_load(keys + k * C, buffers.input + den_key_token(k, x0, y0, width, height) * C, C);

	//RMS norm of every key, times a gain per channel
#ifdef _MSC_VER
	auto* gain = static_cast<float*>(_alloca(C * sizeof(float)));
#else
	float gain[C];
#endif
	den_load(gain, weights, C); weights += C;
	for(uint32_t k = 0; k < 96; ++k)
	{
		float* key = keys + k * C;
		float sum = 0x1p-13f;
		for(uint32_t c = 0; c < C; ++c) sum += key[c] * key[c];
#ifdef _MSC_VER
		const float scale = 1.0f / std::sqrt(sum);
#else
		const float scale = 1.0f / __builtin_sqrtf(sum);
#endif
		for(uint32_t c = 0; c < C; ++c) key[c] *= scale * gain[c];
	}

	//Query/key and value projections of every key: C channels to 32
#ifdef _MSC_VER
	auto* projection = static_cast<float*>(_alloca(32 * C * sizeof(float)));
#else
	float projection[32 * C];
#endif
	float qk[96 * 32], v[96 * 32];
	den_load(projection, weights, 32 * C); weights += 32 * C;
	den_dots(qk, keys, 96, projection, 32, C);
	den_load(projection, weights, 32 * C); weights += 32 * C;
	den_dots(v, keys, 96, projection, 32, C);

	//The window's 64 tokens go to the pass's output region
	for(uint32_t t = 0; t < 64; ++t)
	{
		float* token = buffers.output + ((y0 + t / 8) * width + x0 + t % 8) * C;
		for(uint32_t c = 0; c < C; ++c) token[c] = keys[t * C + c] + qk[t * 32 + c % 32] - v[t * 32 + c % 32]; //the projections stand in for the rest of the block
	}
}

#if TRAX_DEN_MMA
//M2.7f: the -mma denoiser runs every window as a TM team (a CTA), with its operands in the TM scratchpad
//(den_scratch_*: A = the normalised keys FP16, Bt = the pass's projections FP16, qk and v FP32). The team is the
//denoiser workers of the TM (ParallelLayout::denoiser_team); team i of n takes windows i, i + n, ... and works on one
//at a time:
//  once per pass: the projections from the host's FP16 copy of the weights into the scratchpad, split over the team
//  1. keys: rank r takes keys r, r + T, ...: loads, RMS norm with the gain, FP16 into A; keeps keys < 64 in FP32
//  2. named barrier: A and Bt complete
//  3. mma: per K chunk of up to 64 the four products (qk and v, rows 0..63 and 64..95), product p by rank p % T, so
//     a TM with several engines works on them at once; the first chunk has a null C, later ones accumulate in place
//  4. named barrier: qk and v complete
//  5. output: token t (< 64) by the rank that normalised key t, reading qk and v from the scratchpad
//The next window's mma waits at its step 2 for every rank's step 5, so two barriers per window suffice. The
//arithmetic is that of the M2.6c version, so the output is bit for bit the same.
constexpr uint32_t DEN_TEAM_BARRIER = 1; //tm_named_barrier id of the denoiser team

inline static ParallelTeam den_team(const TRaXKernelArgs& args, const ParallelWorker& worker)
{
	ParallelTeam team = args.parallel_layout.denoiser_team(worker);
#ifndef __riscv
	//Native TMs are groups of 64 threads; the last one may hold fewer.
	const uint32_t first = 64u * team.index;
	if(_native_barrier_threads - first < team.size) team.size = _native_barrier_threads - first;
#endif
	return team;
}

inline static ParallelTeam den_team(const TRaXKernelArgs& args)
{
	const uint32_t id = thrdid();
	return den_team(args, args.parallel_layout.worker(tm_index(id), tp_index(id), thread_index(id)));
}

//8 aligned bytes from src to dst, as one load and one store
inline static void den_copy8(void* dst, const void* src)
{
#ifdef _MSC_VER
	memcpy(dst, src, 8);
#else
	uint64_t x;
	__builtin_memcpy(&x, __builtin_assume_aligned(src, 8), 8);
	__builtin_memcpy(__builtin_assume_aligned(dst, 8), &x, 8);
#endif
}

inline static void den_team_pass(const TRaXKernelArgs& args, const DenoiserPassBuffers& buffers, const ParallelTeam& team)
{
	const uint32_t windows = uint32_t(denoiser_window_count(args));
	if(team.index >= windows) return; //the whole team: its members agree
	const uint32_t C = args.den_channels, width = args.den_width, height = args.den_height;
	const uint32_t T = team.size, r = team.rank;
	uint8_t* sp = scratch_base();
	uint16_t* a = reinterpret_cast<uint16_t*>(sp);
	uint16_t* bt = reinterpret_cast<uint16_t*>(sp + den_scratch_a_bytes(C));
	float* qk = reinterpret_cast<float*>(sp + den_scratch_a_bytes(C) + den_scratch_bt_bytes(C));
	float* v = qk + 96 * 32;

	//Weight set: the key norm's gain [C], then the query/key and the value projections [32][C] each
	const uint16_t* bt_global = args.den_weights_h + (buffers.weights + C - args.den_weights);
	for(uint32_t w = r; w < 16 * C; w += T) den_copy8(bt + 4 * w, bt_global + 4 * w);

	const uint32_t kept = r < 64 ? (64 - r + T - 1) / T : 0; //keys < 64 of this rank, kept in FP32 for the output
#ifdef _MSC_VER
	auto* gain = static_cast<float*>(_alloca(C * sizeof(float)));
	auto* mine = static_cast<float*>(_alloca((kept + 1) * C * sizeof(float)));
#else
	float gain[C];
	float mine[(kept + 1) * C]; //the last C floats hold a key >= 64 while it is converted
#endif
	if(r < 96) den_load(gain, buffers.weights, C);

	for(uint32_t window = team.index; window < windows; window += team.count)
	{
		const int32_t x0 = 8 * (window % (width / 8)), y0 = 8 * (window / (width / 8));

		//1. keys
		for(uint32_t k = r, i = 0; k < 96; k += T, ++i)
		{
			float* key = k < 64 ? mine + i * C : mine + kept * C;
			den_load(key, buffers.input + den_key_token(k, x0, y0, width, height) * C, C);
			float sum = 0x1p-13f;
			for(uint32_t c = 0; c < C; ++c) sum += key[c] * key[c];
#ifdef _MSC_VER
			const float scale = 1.0f / std::sqrt(sum);
#else
			const float scale = 1.0f / __builtin_sqrtf(sum);
#endif
			for(uint32_t c = 0; c < C; ++c) key[c] *= scale * gain[c];
			//Four FP16 keys per 8-byte store (C is a multiple of 8)
			for(uint32_t e = 0; e < C; e += 4)
			{
				const uint64_t packed = uint64_t(fp32_to_fp16(key[e])) | uint64_t(fp32_to_fp16(key[e + 1])) << 16 |
					uint64_t(fp32_to_fp16(key[e + 2])) << 32 | uint64_t(fp32_to_fp16(key[e + 3])) << 48;
				den_copy8(a + k * C + e, &packed);
			}
		}

		//2.
		tm_named_barrier(DEN_TEAM_BARRIER, T);

		//3. mma
		for(uint32_t k0 = 0; k0 < C; k0 += 64)
		{
			const uint32_t k = C - k0 < 64 ? C - k0 : 64;
			uint32_t status[4], issued = 0;
			for(uint32_t p = r; p < 4; p += T)
			{
				const uint32_t row0 = (p & 1) ? 64 : 0, rows = (p & 1) ? 32 : 64;
				const uint16_t* projection = p < 2 ? bt : bt + 32 * C;
				float* d = (p < 2 ? qk : v) + row0 * 32;
				status[issued++] = mma(a + row0 * C + k0, projection + k0, k0 ? d : nullptr, d, rows, 32, k, C, C, 32, 32);
			}
			for(uint32_t i = 0; i < issued; ++i) mma_wait(status[i]);
		}

		//4.
		tm_named_barrier(DEN_TEAM_BARRIER, T);

		//5. the window's 64 tokens go to the pass's output region
		for(uint32_t t = r, i = 0; t < 64; t += T, ++i)
		{
			const float* key = mine + i * C;
			float* token = buffers.output + ((y0 + t / 8) * width + x0 + t % 8) * C;
			for(uint32_t c = 0; c < C; ++c) token[c] = key[c] + qk[t * 32 + c % 32] - v[t * 32 + c % 32]; //the projections stand in for the rest of the block
		}
	}
}
#endif

//Process one pass, with synchronization and output validation handled by the caller.
inline static void denoiser_pass(const TRaXKernelArgs& args, const DenoiserPassBuffers& buffers)
{
#if TRAX_DEN_MMA
	den_team_pass(args, buffers, den_team(args)); //M2.7f: every TM's team takes its windows
#else
	const uint32_t num_windows = (args.den_width / 8) * (args.den_height / 8);
	//fchthrd hands a TM 32 indices at a time, so one window per 32 indices spreads the windows over the TMs
	for(uint32_t index = fchthrd(); index < num_windows * 32; index = fchthrd())
	{
		if(index % 32) continue;
		den_window(args, buffers, index / 32);
	}
#endif
}

//Standalone denoiser with a barrier after each pass and framebuffer output for validation.
inline static void denoiser(const TRaXKernelArgs& args)
{
	const size_t num_floats = size_t(args.den_width) * args.den_height * args.den_channels;
	const size_t weights_per_pass = den_weight_count(args.den_channels, args.den_heads);
	for(uint32_t pass = 0; pass < args.den_passes; ++pass)
	{
		denoiser_pass(args, {
			args.den_tokens + (pass % args.den_regions) * num_floats,
			args.den_weights + pass * weights_per_pass,
			args.den_tokens + ((pass + 1) % args.den_regions) * num_floats
		});
		barrier();
	}

	//For checking: the last pass's output goes to the framebuffer, one float per pixel, as far as it fits
	const uint32_t* result = (const uint32_t*)(args.den_tokens + (args.den_passes % args.den_regions) * num_floats);
	for(uint32_t index = fchthrd(); index < args.framebuffer_size; index = fchthrd())
		if(index < num_floats) args.framebuffer[index] = result[index];
}
