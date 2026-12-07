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

#if TRAX_DEN_MMA
//M2.6c: the query/key and value projections of a window on the matrix unit (D = A x Bt, contract v1).
//A: the normalised keys, converted to FP16 into the window's workspace, 96 x C. Bt: each projection [32][C] from
//the host's FP16 copy of the weights. M = 96 runs as 64 + 32 rows; K = C in chunks of up to 64, where later
//chunks accumulate in place (D == C). The four products of a chunk are issued together and then waited for, so
//a TM with several engines works on them at once. The TP's store fence (M2.6b) makes the FP16 keys visible to
//the unit; statuses are counted by the simulator and must all be ok. Returns qk; v follows it.
inline static const float* den_mma_projections(const TRaXKernelArgs& args, const float* keys, const float* weights, uint32_t window)
{
	const uint32_t C = args.den_channels;
	uint8_t* workspace = args.den_workspace + size_t(window) * args.den_workspace_stride;
	const uint16_t* a = reinterpret_cast<const uint16_t*>(workspace);
	float* qk = reinterpret_cast<float*>(workspace + den_mma_a_bytes(C));
	float* v = qk + 96 * 32;
	//Four FP16 keys per 8-byte store (C is a multiple of 8): a quarter of the stores, and of the fence's acknowledgements.
	for(uint32_t e = 0; e < 96 * C; e += 4)
	{
		const uint64_t packed = uint64_t(fp32_to_fp16(keys[e])) | uint64_t(fp32_to_fp16(keys[e + 1])) << 16 |
			uint64_t(fp32_to_fp16(keys[e + 2])) << 32 | uint64_t(fp32_to_fp16(keys[e + 3])) << 48;
#ifdef _MSC_VER
		memcpy(workspace + 2 * e, &packed, 8);
#else
		//memcpy keeps the store well defined (A is read as uint16_t); the alignment lets GCC emit one sd
		__builtin_memcpy(static_cast<uint8_t*>(__builtin_assume_aligned(workspace, 8)) + 2 * e, &packed, 8);
#endif
	}

	const uint16_t* bt_qk = args.den_weights_h + (weights - args.den_weights);
	const uint16_t* bt_v = bt_qk + 32 * C;
	for(uint32_t k0 = 0; k0 < C; k0 += 64)
	{
		const uint32_t k = C - k0 < 64 ? C - k0 : 64;
		const uint32_t s0 = mma(a + k0, bt_qk + k0, k0 ? qk : args.den_zero, qk, 64, 32, k, C, C, 32, 32);
		const uint32_t s1 = mma(a + 64 * C + k0, bt_qk + k0, k0 ? qk + 64 * 32 : args.den_zero, qk + 64 * 32, 32, 32, k, C, C, 32, 32);
		const uint32_t s2 = mma(a + k0, bt_v + k0, k0 ? v : args.den_zero, v, 64, 32, k, C, C, 32, 32);
		const uint32_t s3 = mma(a + 64 * C + k0, bt_v + k0, k0 ? v + 64 * 32 : args.den_zero, v + 64 * 32, 32, 32, k, C, C, 32, 32);
		mma_wait(s0); mma_wait(s1); mma_wait(s2); mma_wait(s3);
	}
	return qk;
}
#endif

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
#if TRAX_DEN_MMA
	const float* qk = den_mma_projections(args, keys, weights, window);
	const float* v = qk + 96 * 32;
#else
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
#endif

	//The window's 64 tokens go to the pass's output region
	for(uint32_t t = 0; t < 64; ++t)
	{
		float* token = buffers.output + ((y0 + t / 8) * width + x0 + t % 8) * C;
		for(uint32_t c = 0; c < C; ++c) token[c] = keys[t * C + c] + qk[t * 32 + c % 32] - v[t * 32 + c % 32]; //the projections stand in for the rest of the block
	}
}

//Process one pass, with synchronization and output validation handled by the caller.
inline static void denoiser_pass(const TRaXKernelArgs& args, const DenoiserPassBuffers& buffers)
{
	const uint32_t num_windows = (args.den_width / 8) * (args.den_height / 8);
	//fchthrd hands a TM 32 indices at a time, so one window per 32 indices spreads the windows over the TMs
	for(uint32_t index = fchthrd(); index < num_windows * 32; index = fchthrd())
	{
		if(index % 32) continue;
		den_window(args, buffers, index / 32);
	}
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
