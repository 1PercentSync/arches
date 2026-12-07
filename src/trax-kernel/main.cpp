#include "stdafx.hpp"

#include "include.hpp"
#include "intersect.hpp"
#include "custom-instr.hpp"
#include "denoiser.hpp"
#include "nss.hpp"

#ifndef __riscv
#include "sim-config.hpp"
#include "nss-v1-host.hpp"
#endif

inline static uint32_t encode_pixel(rtm::vec3 in)
{
	in = rtm::clamp(in, 0.0f, 1.0f);
	uint32_t out = 0u;
	out |= static_cast<uint32_t>(in.r * 255.0f + 0.5f) << 0;
	out |= static_cast<uint32_t>(in.g * 255.0f + 0.5f) << 8;
	out |= static_cast<uint32_t>(in.b * 255.0f + 0.5f) << 16;
	out |= 0xff << 24;
	return out;
}

inline rtm::vec3 palette(float t)
{
	t = rtm::clamp(t, 0.0, 1.0f);

	const rtm::vec3 k[] = {
		rtm::vec3( 000.13572138f, 000.09140261f, 000.10667330f),
		rtm::vec3( 004.61539260f, 002.19418839f, 012.64194608f),
		rtm::vec3(-042.66032258f, 004.84296658f,-060.58204836f),
		rtm::vec3( 132.13108234f,-014.18503333f, 110.36276771f),
		rtm::vec3(-152.94239396f, 004.27729857f,-089.90310912f),
		rtm::vec3( 059.28637943f, 002.82956604f, 027.34824973f)
	};
	
	float t_pow = t;
	rtm::vec3 color(k[1] * t + k[0]);
	for(uint i = 2; i < 6; ++i)
	{
		t_pow *= t;
		color += k[i] * t_pow;
	}

	return rtm::clamp(color);
}

#ifndef  __riscv
static std::atomic_uint node_steps = 0;
static std::atomic_uint prim_steps = 0;
#endif

inline static void trace_pixel(const TRaXKernelArgs& args, uint32_t* framebuffer, uint32_t index)
{
	constexpr uint TILE_X = 4;
	constexpr uint TILE_Y = 8;
	constexpr uint TILE_SIZE = TILE_X * TILE_Y;

	const uint32_t tiles_x = (args.framebuffer_width + TILE_X - 1u) / TILE_X;
	uint tile_id = index / TILE_SIZE;
	//tile_id = rtm::RNG::fast_hash(tile_id) % (args.framebuffer_size / TILE_SIZE);
	uint32_t tile_x = tile_id % tiles_x;
	uint32_t tile_y = tile_id / tiles_x;
	uint thread_id = index % TILE_SIZE;
	uint32_t x = tile_x * TILE_X + thread_id % TILE_X;
	uint32_t y = tile_y * TILE_Y + thread_id / TILE_X;
	if(x >= args.framebuffer_width || y >= args.framebuffer_height) return;
	uint fb_index = y * args.framebuffer_width + x;

	rtm::RNG rng(fb_index);
	IntersectStats stats;

	//Path loop. Segment 0 is the camera ray; every later segment leaves the previous hit in a
	//cosine-weighted direction around the geometric normal. The sky is black and a path that is
	//still alive after its last segment contributes its accumulated throughput, so --bounces=0
	//reproduces the original "albedo of the first hit" image and larger counts add the
	//incoherent secondary rays that make path tracing hard on the caches.
	rtm::Ray ray = args.pregen_rays ? args.rays[fb_index] : args.camera.generate_ray_through_pixel(x, y);
	rtm::vec3 throughput(1.0f);
	rtm::vec3 color(0.0f);
	for(uint bounce = 0; bounce <= args.max_bounces; ++bounce)
	{
		rtm::Hit hit(ray.t_max, rtm::vec2(0.0f), ~0u);
	#if defined(__riscv) && (TRAX_USE_RT_CORE)
		_traceray<0x0u>(index, ray, hit);
	#else
		intersect(args.nodes, args.ft_blocks, ray, hit, stats);
	#endif
		if(hit.t >= ray.t_max) break; //escaped into the black sky

		uint32_t mat_id = args.material_indices[hit.id];
		rtm::Material& mat = args.materials[mat_id];
		rtm::vec3 albedo;
		if(mat.use_am)
		{
			rtm::uvec3 tci = args.tex_coord_indices[hit.id];
			rtm::vec2 tc = args.tex_coords[tci[0]] * hit.bc[0] + args.tex_coords[tci[1]] * hit.bc[1] + args.tex_coords[tci[2]] * (1.0f - hit.bc[0] - hit.bc[1]);
			rtm::vec4 a = sample2d(&mat.albedo_texture, tc);
			albedo = rtm::vec3(a.x, a.y, a.z);
		}
		else
		{
			albedo = mat.albedo;
		}
		throughput *= albedo;

		if(bounce == args.max_bounces)
		{
			color = throughput;
			break;
		}

		//Geometric normal of the hit triangle, flipped to face the incoming ray
		rtm::uvec3 vi = args.vertex_indices[hit.id];
		rtm::vec3 v0 = args.vertices[vi[0]];
		rtm::vec3 v1 = args.vertices[vi[1]];
		rtm::vec3 v2 = args.vertices[vi[2]];
		rtm::vec3 n = rtm::normalize(rtm::cross(v1 - v0, v2 - v0));
		if(rtm::dot(n, ray.d) > 0.0f) n = -n;

		rtm::vec3 p = ray.o + ray.d * hit.t;
		ray.o = p + n * 0.001f;
		ray.d = cosine_sample_hemisphere(n, rng);
		ray.t_min = 0.0f;
		ray.t_max = T_MAX;
	}

	framebuffer[fb_index] = encode_pixel(color);
#ifndef __riscv
	node_steps += stats.node_steps;
	prim_steps += stats.prim_steps;
#endif
}

inline static uint32_t pt_work_count(const TRaXKernelArgs& args)
{
	return ((args.framebuffer_width + 3u) / 4u) * ((args.framebuffer_height + 7u) / 8u) * 32u;
}

inline static void pt_pass(const TRaXKernelArgs& args, uint32_t* framebuffer)
{
	const uint32_t total = pt_work_count(args);
    for(uint index = fchthrd(); index < total; index = fchthrd())
        trace_pixel(args, framebuffer, index);
}

inline static void kernel(const TRaXKernelArgs& args)
{
    pt_pass(args, args.framebuffer);
}

inline static void mandelbrot(const TRaXKernelArgs& args)
{
	constexpr uint MAX_ITERS = 100;
	for(uint index = fchthrd(); index < args.framebuffer_size; index = fchthrd())
	{
		rtm::Ray ray = args.rays[index];

		// convert 1-d loop in to 2-d loop indices
		const int i = index / args.framebuffer_width;
		const int j = index % args.framebuffer_width;

		float zreal = 0.0f;
		float zimag = 0.0f;
		float creal = (j - args.framebuffer_width / 1.4f) / (args.framebuffer_width / 2.0f);
		float cimag = (i - args.framebuffer_height / 2.0f) / (args.framebuffer_height / 2.0f);

		float lengthsq;
		uint k = 0;
		do
		{
			float temp = (zreal * zreal) - (zimag * zimag) + creal;
			zimag = (2.0f * zreal * zimag) + cimag;
			zreal = temp;
			lengthsq = (zreal * zreal) + (zimag * zimag);
			++k;
		}
		while(lengthsq < 4.f && k < MAX_ITERS);

		if(k == MAX_ITERS)
			k = 0;

		args.framebuffer[index] = encode_pixel(k / (float)MAX_ITERS);
	}
}

#if TRAX_KERNEL_TEST_THRDID
//Built by `make riscv/thrdid-test`: every work item records the hardware thread that processed it,
//scripts/m1/check-thrdid.py then verifies the ids decode to valid (TM, TP, thread) triples and that
//every triple in the configured machine shows up.
inline static void thrdid_test(const TRaXKernelArgs& args)
{
	uint32_t id = thrdid();
	for(uint index = fchthrd(); index < args.framebuffer_size; index = fchthrd())
		args.framebuffer[index] = id;
}
#endif

#if TRAX_KERNEL_TEST_PARALLEL_ROLES || TRAX_KERNEL_TEST_PARALLEL_WORK
inline static void parallel_test(const TRaXKernelArgs& args)
{
	const auto& layout = args.parallel_layout;
	const uint32_t id = thrdid();
	const uint32_t tm = tm_index(id), tp = tp_index(id), slot = thread_index(id);
	if(tm >= layout.num_tms || tp >= layout.tps_per_tm || slot >= layout.threads_per_tp) return;
	const auto worker = layout.worker(tm, tp, slot);
#if TRAX_KERNEL_TEST_PARALLEL_ROLES
	const uint32_t index = layout.thread_index(tm, tp, slot);
	//Zero means missing output. The result stores the group rank and the PT bit.
	args.framebuffer[index] = 1u + 2u * worker.rank + uint32_t(worker.is_pt);
#else
	const auto work = layout.work(worker);
	const uint32_t items = worker.is_pt ? args.framebuffer_size : uint32_t(denoiser_window_count(args));
	//The work test places window owners directly after the pixel owners.
	uint32_t* owners = args.framebuffer + (worker.is_pt ? 0u : args.framebuffer_size);
	for(uint32_t index = work.first; index < items; index += work.stride)
		owners[index] = worker.rank + 1u;
#endif
}
#endif

#if TRAX_KERNEL_TEST_BARRIER
//Built by `make riscv/barrier-test`: three work loops separated by two barriers. Each loop reads
//what another thread wrote in the previous loop, so the result is only right if the barrier waited
//for every thread and every store, and if the work index restarted from 0 after each barrier.
//Expected framebuffer afterwards: lower half 2, upper half 4. scripts/m1/check-barrier.py checks it.
inline static void barrier_test(const TRaXKernelArgs& args)
{
	const uint n = args.framebuffer_size, half = n / 2;
	for(uint i = fchthrd(); i < n; i = fchthrd())
		args.framebuffer[i] = 1;
	barrier();
	for(uint i = fchthrd(); i < half; i = fchthrd())
		args.framebuffer[i] = (args.framebuffer[i + half] == 1) ? 2 : 0x00bad001;
	barrier();
	for(uint i = fchthrd(); i < half; i = fchthrd())
		args.framebuffer[i + half] = (args.framebuffer[i] == 2) ? 4 : 0x00bad002;
}
#endif

#if TRAX_KERNEL_TEST_DEN_ARGS
//Built by `make riscv/den-args-test`: one pixel per value, the denoiser configuration, then its tokens, then its weights
inline static void den_args_test(const TRaXKernelArgs& args)
{
	const uint32_t config[6] = {args.den_width, args.den_height, args.den_channels, args.den_heads, args.den_passes, args.den_regions};
	const uint32_t num_tokens = args.den_regions * args.den_height * args.den_width * args.den_channels;
	const uint32_t num_weights = args.den_passes * den_weight_count(args.den_channels, args.den_heads);
	for(uint index = fchthrd(); index < args.framebuffer_size; index = fchthrd())
	{
		uint32_t i = index, value = 0;
		if(i < 6) value = config[i];
		else if((i -= 6) < num_tokens) value = ((const uint32_t*)args.den_tokens)[i];
		else if((i -= num_tokens) < num_weights) value = ((const uint32_t*)args.den_weights)[i];
		args.framebuffer[index] = value;
	}
}
#endif

#if TRAX_KERNEL_TEST_STACK
//Built by `make riscv/stack-test`: fills TRAX_KERNEL_TEST_STACK bytes of stack and stores how many words read back intact
inline static void stack_test(const TRaXKernelArgs& args)
{
	constexpr uint32_t WORDS = TRAX_KERNEL_TEST_STACK / 4;
	volatile uint32_t words[WORDS];
	for(uint index = fchthrd(); index < args.framebuffer_size; index = fchthrd())
	{
		for(uint32_t i = 0; i < WORDS; ++i) words[i] = index * 0x9e3779b1u + i;
		uint32_t intact = 0;
		for(uint32_t i = 0; i < WORDS; ++i) intact += words[i] == index * 0x9e3779b1u + i;
		args.framebuffer[index] = intact;
	}
}
#endif

#if TRAX_KERNEL_TEST_MMA
#ifndef __riscv
#error "mma-test runs on the simulator only: its error cases pass addresses the host must not touch"
#endif
//Built by `make riscv/mma-test` (M2.3c). Every work item issues the descriptor cases below on its TM's matrix
//unit, waits for each status and stores it. The placeholder unit only checks descriptors; the matrices are
//never read. Framebuffer: pixels [0, 64) hold the matrices the descriptors point to, then MMA_TEST_CASES
//statuses per work item. scripts/m2/check-mma-test.py checks them.
constexpr uint32_t MMA_TEST_CASES = 11;
inline static void mma_test(const TRaXKernelArgs& args)
{
	uint8_t* base = reinterpret_cast<uint8_t*>(args.framebuffer);
	const uint16_t* a = reinterpret_cast<const uint16_t*>(base);        //A  2x3 FP16, bytes [0, 12)
	const uint16_t* bt = reinterpret_cast<const uint16_t*>(base + 64);  //Bt 2x3 FP16, bytes [64, 76)
	float* c = reinterpret_cast<float*>(base + 128);                    //C  2x2 FP32, bytes [128, 144)
	float* d = reinterpret_cast<float*>(base + 192);                    //D  2x2 FP32, bytes [192, 208)
	const uint16_t* far_bt = reinterpret_cast<const uint16_t*>(uintptr_t(bt) + 0x100000000ull);
	const uint32_t items = (args.framebuffer_size - 64) / MMA_TEST_CASES;
	for(uint32_t i = fchthrd(); i < items; i = fchthrd())
	{
		//k comes from a fresh load, so a descriptor register is still waiting for it when mma issues:
		//this exercises the TP's six-register dependency check.
		const uint32_t k = 3 * (*(volatile const uint32_t*)&args.framebuffer_width != 0);
		uint16_t on_stack[8] = {};
		uint32_t* s = args.framebuffer + 64 + i * MMA_TEST_CASES;
		s[0]  = mma_wait(mma(a, bt, c, d, 2, 2, k, 3, 3, 2, 2));                                //0 valid
		s[1]  = mma_wait(mma(a, bt, c, d, 2, 2, 0, 3, 3, 2, 2));                                //1 k = 0
		s[2]  = mma_wait(mma(a, bt, c, d, 2, 2, k, 2, 3, 2, 2));                                //2 lda < k
		s[3]  = mma_wait(mma(a, bt, c, reinterpret_cast<float*>(base), 2, 2, k, 3, 3, 2, 2));   //3 D overlaps A
		s[4]  = mma_wait(mma(a, bt, c, d, 65, 2, k, 3, 3, 2, 2));                               //4 m above the 64 maximum
		s[5]  = mma_wait(mma(a, far_bt, c, d, 2, 2, k, 3, 3, 2, 2));                            //5 Bt above 4 GB
		s[6]  = mma_wait(mma(on_stack, bt, c, d, 2, 2, k, 3, 3, 2, 2));                         //5 A on the thread stack
		s[7]  = mma_wait(mma(a, bt, c, c, 2, 2, k, 3, 3, 2, 2));                                //0 D == C in place
		s[8]  = mma_wait(mma(a, bt, c, d, 2, 2, k, 70000, 3, 2, 2));                            //6 lda does not fit 16 bits, not issued
		s[9]  = mma_wait(mma(a, bt, c, c + 4, 2, 2, k, 3, 3, 2, 2));                            //0 D right after C
		s[10] = mma_wait(mma(a, bt, c, c, 2, 2, k, 3, 3, 2, 3));                                //3 D == C with a different ld
	}
}
#endif

#if TRAX_KERNEL_TEST_MMA_DATA || TRAX_KERNEL_TEST_MMA_DEP
//Built by `make riscv/mma-data-test` (M2.4b) and `make riscv/mma-dep-test` (M2.5a, see the second loop). Each work item fills its own A, Bt and C from a fixed integer
//hash and puts a sentinel in the padding of C and D. After a barrier, so every input store has reached memory,
//it multiplies them on the matrix unit and stores the status in pixel `item`. Every third item works in place
//(D == C). Inputs are only ever stored by TPs, so no cache holds an old copy when the unit loads them (the
//M2.4b completion semantics need that). scripts/m2/check-mma-data.py regenerates the inputs, computes D by
//contract v1 and compares bit for bit with the memory the simulator leaves behind.
struct MmaDataShape { uint32_t m, n, k, pad; };
constexpr MmaDataShape MMA_DATA_SHAPES[8] = {{1, 1, 1, 0}, {2, 3, 5, 1}, {4, 4, 4, 0}, {8, 8, 8, 3},
	{5, 7, 13, 2}, {16, 16, 16, 0}, {3, 16, 33, 1}, {16, 2, 64, 4}};
constexpr uint32_t MMA_DATA_FIRST = 256, MMA_DATA_REGION = 8192;         //bytes; statuses live in pixels [0, 64)
constexpr uint32_t MMA_DATA_BT = 2560, MMA_DATA_C = 5120, MMA_DATA_D = 6656; //offsets inside an item's region
constexpr uint32_t MMA_DATA_SENTINEL = 0x7fc0dead;
constexpr uint32_t MMA_DATA_DESC = 8128;  //6 x 64-bit descriptor registers per item (unused bytes of every shape)

#endif

#if TRAX_KERNEL_TEST_MMA_DATA || TRAX_KERNEL_TEST_MMA_ORDER || TRAX_KERNEL_TEST_MMA_DEP || TRAX_KERNEL_TEST_MMA_SYNC || TRAX_KERNEL_TEST_MMA_FENCE || TRAX_KERNEL_TEST_MMA_SCRATCH
inline static uint32_t mma_data_hash(uint32_t x)
{
	x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
	return x;
}

//FP16 with exponent field 13..16 (magnitudes in [0.25, 4)), so rounding order matters for the sums.
inline static uint16_t mma_data_half(uint32_t h) { return uint16_t(((h & 1) << 15) | ((13 + ((h >> 1) & 3)) << 10) | ((h >> 3) & 1023)); }
inline static float mma_data_c(uint32_t h) { return float(int(h % 2001) - 1000) / 64.0f; }
#endif

#if TRAX_KERNEL_TEST_MMA_DATA || TRAX_KERNEL_TEST_MMA_DEP

inline static void mma_data_test(const TRaXKernelArgs& args)
{
	uint8_t* fb = reinterpret_cast<uint8_t*>(args.framebuffer);
	uint32_t items = (args.framebuffer_size * 4 - MMA_DATA_FIRST) / MMA_DATA_REGION;
	if(items > 64) items = 64;
	for(uint32_t i = fchthrd(); i < items; i = fchthrd())
	{
		const MmaDataShape s = MMA_DATA_SHAPES[i % 8];
		const uint32_t lda = s.k + s.pad, ldc = s.n + s.pad;
		uint8_t* base = fb + MMA_DATA_FIRST + i * MMA_DATA_REGION;
		uint16_t* a = reinterpret_cast<uint16_t*>(base);
		uint16_t* bt = reinterpret_cast<uint16_t*>(base + MMA_DATA_BT);
		float* c = reinterpret_cast<float*>(base + MMA_DATA_C);
		uint32_t* d = reinterpret_cast<uint32_t*>(base + MMA_DATA_D);
		for(uint32_t r = 0; r < s.m; ++r)
			for(uint32_t q = 0; q < s.k; ++q) a[r * lda + q] = mma_data_half(mma_data_hash((i << 20) | (r << 9) | q));
		for(uint32_t r = 0; r < s.n; ++r)
			for(uint32_t q = 0; q < s.k; ++q) bt[r * lda + q] = mma_data_half(mma_data_hash((i << 20) | (1u << 18) | (r << 9) | q));
		for(uint32_t r = 0; r < s.m; ++r)
			for(uint32_t q = 0; q < ldc; ++q)
			{
				if(q < s.n) c[r * ldc + q] = mma_data_c(mma_data_hash((i << 20) | (2u << 18) | (r << 9) | q));
				else reinterpret_cast<uint32_t*>(c)[r * ldc + q] = MMA_DATA_SENTINEL;
				if(i % 3) d[r * ldc + q] = MMA_DATA_SENTINEL;
			}
#if TRAX_KERNEL_TEST_MMA_DEP
		//The descriptor registers of this item's mma, for the dependency test to load straight from memory.
		//They hold addresses, which differ between the simulator and a native run.
		const MMADesc::Fields f{uint64_t(uintptr_t(a)), uint64_t(uintptr_t(bt)), uint64_t(uintptr_t(c)),
			uint64_t(uintptr_t(i % 3 ? reinterpret_cast<float*>(d) : c)), lda, lda, ldc, ldc, s.m, s.n, s.k};
		MMADesc::to_registers(f, reinterpret_cast<uint64_t*>(base + MMA_DATA_DESC));
#endif
	}
	barrier();
	for(uint32_t i = fchthrd(); i < items; i = fchthrd())
	{
		const MmaDataShape s = MMA_DATA_SHAPES[i % 8];
		const uint32_t lda = s.k + s.pad, ldc = s.n + s.pad;
		uint8_t* base = fb + MMA_DATA_FIRST + i * MMA_DATA_REGION;
		const uint16_t* a = reinterpret_cast<const uint16_t*>(base);
		const uint16_t* bt = reinterpret_cast<const uint16_t*>(base + MMA_DATA_BT);
		float* c = reinterpret_cast<float*>(base + MMA_DATA_C);
		float* d = i % 3 ? reinterpret_cast<float*>(base + MMA_DATA_D) : c;
#if TRAX_KERNEL_TEST_MMA_DEP && defined(__riscv)
		//M2.5a: clear a1..a5, load all six descriptor registers from global memory and issue mma at once, so
		//a1..a5 are still waiting for their loads. Only the TP's six-register check holds the mma back; without
		//it the unit sees zeros and answers bad shape. (Loads from the thread stack would not do: they complete
		//at issue.)
		(void)a; (void)bt; (void)d;
		const uint64_t* desc = reinterpret_cast<const uint64_t*>(base + MMA_DATA_DESC);
		uint32_t status;
		asm volatile("li a1, 0\n\tli a2, 0\n\tli a3, 0\n\tli a4, 0\n\tli a5, 0\n\t"
			"ld a0, 0(%1)\n\tld a1, 8(%1)\n\tld a2, 16(%1)\n\tld a3, 24(%1)\n\tld a4, 32(%1)\n\tld a5, 40(%1)\n\t"
			".insn i 0x0b, 1, %0, a0, 0\n\t"
			: "=r" (status) : "r" (desc) : "a0", "a1", "a2", "a3", "a4", "a5", "memory");
		args.framebuffer[i] = mma_wait(status);
#else
		args.framebuffer[i] = mma_wait(mma(a, bt, c, d, s.m, s.n, s.k, lda, lda, ldc, ldc));
#endif
	}
}
#endif

#if TRAX_KERNEL_TEST_MMA_ORDER
//Built by `make riscv/mma-order-test` (M2.4c). Checks that an answered mma's D is what any later load from the
//same TM sees, even when caches hold old copies. Per work item, after inputs are written and a barrier:
//  the TP first loads W and C, so this TM's L1 holds their old contents;
//  C += A x B in four in-place chunks of K = 16 (each chunk reads the D the previous one wrote);
//  W = A1 x B1 + C1, then the TP copies W to out1; W = A2 x B2 + C2, then the TP copies W to out2.
//scripts/m2/check-mma-order.py checks C against one K = 64 product and out1, out2, W against contract v1.
//With --mma-write-ack=0 (M2.4b semantics) these reads hit the old copies and the check must fail.
constexpr uint32_t MMA_ORDER_FIRST = 256, MMA_ORDER_REGION = 8192;
constexpr uint32_t MMA_ORDER_BT = 2048, MMA_ORDER_C = 4096, MMA_ORDER_W = 5120, MMA_ORDER_C1 = 5376,
	MMA_ORDER_C2 = 5632, MMA_ORDER_OUT1 = 5888, MMA_ORDER_OUT2 = 6144;

inline static void mma_order_test(const TRaXKernelArgs& args)
{
	uint8_t* fb = reinterpret_cast<uint8_t*>(args.framebuffer);
	uint32_t items = (args.framebuffer_size * 4 - MMA_ORDER_FIRST) / MMA_ORDER_REGION;
	if(items > 16) items = 16;
	for(uint32_t i = fchthrd(); i < items; i = fchthrd())
	{
		uint8_t* base = fb + MMA_ORDER_FIRST + i * MMA_ORDER_REGION;
		uint16_t* a = reinterpret_cast<uint16_t*>(base);
		uint16_t* bt = reinterpret_cast<uint16_t*>(base + MMA_ORDER_BT);
		for(uint32_t r = 0; r < 16; ++r)
			for(uint32_t q = 0; q < 64; ++q)
			{
				a[r * 64 + q] = mma_data_half(mma_data_hash((i << 20) | (3u << 17) | (r << 8) | q));
				bt[r * 64 + q] = mma_data_half(mma_data_hash((i << 20) | (4u << 17) | (r << 8) | q));
			}
		float* c = reinterpret_cast<float*>(base + MMA_ORDER_C);
		for(uint32_t e = 0; e < 256; ++e) c[e] = mma_data_c(mma_data_hash((i << 20) | (5u << 17) | e));
		float* c1 = reinterpret_cast<float*>(base + MMA_ORDER_C1);
		float* c2 = reinterpret_cast<float*>(base + MMA_ORDER_C2);
		uint32_t* w = reinterpret_cast<uint32_t*>(base + MMA_ORDER_W);
		for(uint32_t e = 0; e < 64; ++e)
		{
			c1[e] = mma_data_c(mma_data_hash((i << 20) | (6u << 17) | e));
			c2[e] = mma_data_c(mma_data_hash((i << 20) | (7u << 17) | e));
			w[e] = 0x7fc0dead;
		}
	}
	barrier();
	for(uint32_t i = fchthrd(); i < items; i = fchthrd())
	{
		uint8_t* base = fb + MMA_ORDER_FIRST + i * MMA_ORDER_REGION;
		const uint16_t* a = reinterpret_cast<const uint16_t*>(base);
		const uint16_t* bt = reinterpret_cast<const uint16_t*>(base + MMA_ORDER_BT);
		float* c = reinterpret_cast<float*>(base + MMA_ORDER_C);
		float* w = reinterpret_cast<float*>(base + MMA_ORDER_W);
		const float* c1 = reinterpret_cast<const float*>(base + MMA_ORDER_C1);
		const float* c2 = reinterpret_cast<const float*>(base + MMA_ORDER_C2);
		uint32_t* out1 = reinterpret_cast<uint32_t*>(base + MMA_ORDER_OUT1);
		uint32_t* out2 = reinterpret_cast<uint32_t*>(base + MMA_ORDER_OUT2);
		uint32_t* s = args.framebuffer + 4 * i;

		//Bring W and C into this TM's L1 so that old copies exist.
		uint32_t touch = 0;
		for(uint32_t e = 0; e < 64; ++e) touch ^= reinterpret_cast<volatile const uint32_t*>(w)[e];
		for(uint32_t e = 0; e < 256; ++e) touch ^= reinterpret_cast<volatile const uint32_t*>(c)[e];
		s[3] = touch;

		uint32_t status = 0;
		for(uint32_t chunk = 0; chunk < 4; ++chunk)
			status |= mma_wait(mma(a + 16 * chunk, bt + 16 * chunk, c, c, 16, 16, 16, 64, 64, 16, 16));
		s[0] = status;

		s[1] = mma_wait(mma(a, bt, c1, w, 8, 8, 8, 64, 64, 8, 8));
		for(uint32_t e = 0; e < 64; ++e) out1[e] = reinterpret_cast<volatile const uint32_t*>(w)[e];
		s[2] = mma_wait(mma(a + 8 * 64, bt + 8 * 64, c2, w, 8, 8, 8, 64, 64, 8, 8));
		for(uint32_t e = 0; e < 64; ++e) out2[e] = reinterpret_cast<volatile const uint32_t*>(w)[e];
	}
}
#endif

#if TRAX_KERNEL_TEST_MMA_SYNC
//Built by `make riscv/mma-sync-test` (M2.5b). Synchronisation across threads and TMs, in three phases:
//  1. every item's A, Bt, C are written and D is filled with a sentinel; barrier
//  2. a producer issues the item's mma and does NOT wait for it; it reads D once at once (an unsynchronised
//     read, which on the simulator still sees the sentinel) and records its TM; barrier. The barrier cannot
//     issue while the mma's status register is pending, and its drain waits for D's stores.
//  3. a consumer, usually another thread and often on another TM, copies D to `out` and records its TM.
//scripts/m2/check-mma-sync.py checks out and D against contract v1 and counts cross-TM items.
constexpr uint32_t MMA_SYNC_REGION = 4096;
constexpr uint32_t MMA_SYNC_BT = 256, MMA_SYNC_C = 512, MMA_SYNC_D = 1024, MMA_SYNC_OUT = 1536, MMA_SYNC_META = 2048;

inline static void mma_sync_test(const TRaXKernelArgs& args)
{
	uint8_t* fb = reinterpret_cast<uint8_t*>(args.framebuffer);
	uint32_t items = args.framebuffer_size * 4 / MMA_SYNC_REGION;
	if(items > 256) items = 256;
	for(uint32_t i = fchthrd(); i < items; i = fchthrd())
	{
		uint8_t* base = fb + i * MMA_SYNC_REGION;
		uint16_t* a = reinterpret_cast<uint16_t*>(base);
		uint16_t* bt = reinterpret_cast<uint16_t*>(base + MMA_SYNC_BT);
		float* c = reinterpret_cast<float*>(base + MMA_SYNC_C);
		uint32_t* d = reinterpret_cast<uint32_t*>(base + MMA_SYNC_D);
		for(uint32_t e = 0; e < 64; ++e)
		{
			a[e] = mma_data_half(mma_data_hash((i << 20) | (8u << 16) | e));
			bt[e] = mma_data_half(mma_data_hash((i << 20) | (9u << 16) | e));
			c[e] = mma_data_c(mma_data_hash((i << 20) | (10u << 16) | e));
			d[e] = 0x7fc0dead;
		}
		reinterpret_cast<uint32_t*>(base + MMA_SYNC_META)[3] = 0xffffffffu; //status slot, see phase 2
	}
	barrier();
	//The status of the thread's last mma stays in its register until after the next barrier: nothing waits
	//for it before then, so only the barrier itself can hold the thread until the mma has finished.
	uint32_t status = 0;
	uint32_t* status_slot = nullptr;
	for(uint32_t i = fchthrd(); i < items; i = fchthrd())
	{
		uint8_t* base = fb + i * MMA_SYNC_REGION;
		uint32_t* meta = reinterpret_cast<uint32_t*>(base + MMA_SYNC_META);
		float* d = reinterpret_cast<float*>(base + MMA_SYNC_D);
		status = mma(reinterpret_cast<const uint16_t*>(base), reinterpret_cast<const uint16_t*>(base + MMA_SYNC_BT),
			reinterpret_cast<const float*>(base + MMA_SYNC_C), d, 8, 8, 8, 8, 8, 8, 8);   //no mma_wait
		meta[2] = reinterpret_cast<volatile const uint32_t*>(d)[0];                      //unsynchronised read
		meta[0] = tm_index(thrdid());
		status_slot = meta + 3;
	}
	barrier();
	if(status_slot) *status_slot = mma_wait(status); //already answered: the barrier waited for it
	for(uint32_t i = fchthrd(); i < items; i = fchthrd())
	{
		uint8_t* base = fb + i * MMA_SYNC_REGION;
		uint32_t* meta = reinterpret_cast<uint32_t*>(base + MMA_SYNC_META);
		const volatile uint32_t* d = reinterpret_cast<const volatile uint32_t*>(base + MMA_SYNC_D);
		uint32_t* out = reinterpret_cast<uint32_t*>(base + MMA_SYNC_OUT);
		for(uint32_t e = 0; e < 64; ++e) out[e] = d[e];
		meta[1] = tm_index(thrdid());
	}
}
#endif

#if TRAX_KERNEL_TEST_MMA_FENCE
//Built by `make riscv/mma-fence-test` (M2.6b). A TP writes an mma's inputs and issues the mma at once, with no
//barrier in between, as the denoiser will (it cannot use a barrier inside a window). Each work item does four
//rounds on the same A, Bt, C and D addresses with new data every round, and copies D to out[round] after the
//answer. Rounds 1 to 3 find the previous round's inputs in this TM's L1 (the unit loaded them through it).
//Run with --mma-ordered-framebuffer=1: the TP's stores then wait to be acknowledged before the mma issues and
//drop the stale copies. scripts/m2/check-mma-fence.py checks every out[round] against contract v1; with
//--mma-store-fence=0 the unit reads old or not yet written inputs and the check must fail.
constexpr uint32_t MMA_FENCE_FIRST = 1024, MMA_FENCE_REGION = 8192, MMA_FENCE_ROUNDS = 4; //statuses in pixels [0, 256)
constexpr uint32_t MMA_FENCE_BT = 512, MMA_FENCE_C = 1024, MMA_FENCE_D = 2048, MMA_FENCE_OUT = 3072;

inline static void mma_fence_test(const TRaXKernelArgs& args)
{
	uint8_t* fb = reinterpret_cast<uint8_t*>(args.framebuffer);
	uint32_t items = (args.framebuffer_size * 4 - MMA_FENCE_FIRST) / MMA_FENCE_REGION;
	if(items > 32) items = 32;
	for(uint32_t i = fchthrd(); i < items; i = fchthrd())
	{
		uint8_t* base = fb + MMA_FENCE_FIRST + i * MMA_FENCE_REGION;
		uint16_t* a = reinterpret_cast<uint16_t*>(base);
		uint16_t* bt = reinterpret_cast<uint16_t*>(base + MMA_FENCE_BT);
		float* c = reinterpret_cast<float*>(base + MMA_FENCE_C);
		float* d = reinterpret_cast<float*>(base + MMA_FENCE_D);
		for(uint32_t round = 0; round < MMA_FENCE_ROUNDS; ++round)
		{
			const uint32_t key = (i << 20) | (round << 18);
			for(uint32_t e = 0; e < 256; ++e)
			{
				a[e] = mma_data_half(mma_data_hash(key | e));
				bt[e] = mma_data_half(mma_data_hash(key | (1u << 16) | e));
				c[e] = mma_data_c(mma_data_hash(key | (2u << 16) | e));
			}
			args.framebuffer[i * MMA_FENCE_ROUNDS + round] = mma_wait(mma(a, bt, c, d, 16, 16, 16, 16, 16, 16, 16));
			const volatile uint32_t* dv = reinterpret_cast<const volatile uint32_t*>(d);
			uint32_t* out = reinterpret_cast<uint32_t*>(base + MMA_FENCE_OUT + round * 1024);
			for(uint32_t e = 0; e < 256; ++e) out[e] = dv[e];
		}
	}
}
#endif

#if TRAX_KERNEL_TEST_SCRATCH
//Built by `make riscv/scratch-test` (M2.7b). TP loads and stores to the TM scratchpad, each thread in its own
//256-byte slot (no sharing between threads: tm_barrier comes with M2.7c). Per work item the thread writes its
//slot with bytes (sb), halves (sh), floats (fsw), words (sw) and doublewords (sd), reads it back as 64 words (lw)
//and 32 doublewords (ld), and stores a checksum in pixel `item`. Run with --max-threads=4: 64 TPs x 4 threads
//x 256 bytes fill the 64 KB exactly. scripts/m2/check-scratch.py recomputes every checksum.
inline static uint32_t scratch_hash(uint32_t x)
{
	x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
	return x;
}

inline static void scratch_test(const TRaXKernelArgs& args)
{
	const uint32_t id = thrdid();
	uint8_t* slot = scratch_base() + ((tp_index(id) * 4u + thread_index(id)) % 256u) * 256u;
	volatile uint8_t* b = slot;
	volatile uint16_t* h = reinterpret_cast<volatile uint16_t*>(slot);
	volatile uint32_t* w = reinterpret_cast<volatile uint32_t*>(slot);
	volatile float* f = reinterpret_cast<volatile float*>(slot);
	volatile uint64_t* d = reinterpret_cast<volatile uint64_t*>(slot);
	for(uint32_t i = fchthrd(); i < args.framebuffer_size; i = fchthrd())
	{
		const uint32_t key = i * 1024u;
		for(uint32_t e = 0; e < 64; ++e) b[e] = uint8_t(scratch_hash(key + e));                      //bytes 0..63
		for(uint32_t e = 32; e < 64; ++e) h[e] = uint16_t(scratch_hash(key + 128 + e));              //bytes 64..127
		for(uint32_t e = 32; e < 36; ++e) f[e] = float(i) + float(e);                                //bytes 128..143
		for(uint32_t e = 36; e < 48; ++e) w[e] = scratch_hash(key + 256 + e);                        //bytes 144..191
		for(uint32_t e = 24; e < 32; ++e) d[e] = (uint64_t(scratch_hash(key + 384 + e)) << 32) | scratch_hash(key + 512 + e); //192..255
		uint32_t sum = 0;
		for(uint32_t e = 0; e < 64; ++e) sum = sum * 31u + w[e];
		for(uint32_t e = 0; e < 32; ++e) { const uint64_t v = d[e]; sum = sum * 37u + uint32_t(v ^ (v >> 32)); }
		args.framebuffer[i] = sum;
	}
}
#endif

#if TRAX_KERNEL_TEST_TM_BARRIER
//Built by `make riscv/tm-barrier-test` (M2.7c). Scratchpad data passed between threads of one TM. Every thread
//owns slot s = tp * 4 + thread of 16 bytes (run with --max-threads=4) and reads the slot of its partner, the
//same thread index on TP tp ^ 1, which is another TP of the same TM:
//  round 1: write own slot, tm_barrier, read partner, tm_barrier (nobody overwrites before every read)
//  round 2: write own slot, barrier (global), read partner, tm_barrier
//Pixels 4g..4g+3 (g = the thread's global index): thrdid, round-1 read, round-2 read, 0xA5000000 | the last
//tm_barrier count (3). scripts/m2/check-tm-barrier.py recomputes what each partner wrote.
inline static uint32_t tmb_value(uint32_t tm, uint32_t slot, uint32_t round)
{
	uint32_t x = (tm << 16) ^ (slot << 4) ^ round ^ 0x9e3779b9u;
	x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
	return x;
}

inline static void tm_barrier_test(const TRaXKernelArgs& args)
{
	const uint32_t id = thrdid();
	const uint32_t tm = tm_index(id), tp = tp_index(id), th = thread_index(id);
	const uint32_t slot = tp * 4u + th, partner = (tp ^ 1u) * 4u + th;
	volatile uint32_t* own = reinterpret_cast<volatile uint32_t*>(scratch_base() + slot * 16u);
	volatile uint32_t* other = reinterpret_cast<volatile uint32_t*>(scratch_base() + partner * 16u);
	const uint32_t g = (tm * 64u + tp) * 4u + th;
	uint32_t* out = args.framebuffer + 4u * g;
	const bool fits = 4u * g + 3u < args.framebuffer_size;

	*own = tmb_value(tm, slot, 1);
	tm_barrier();
	const uint32_t r1 = *other;
	tm_barrier();
	*own = tmb_value(tm, slot, 2);
	barrier();
	const uint32_t r2 = *other;
	const uint32_t count = tm_barrier();
	if(fits)
	{
		out[0] = id;
		out[1] = r1;
		out[2] = r2;
		out[3] = 0xA5000000u | count;
	}
}
#endif

#if TRAX_KERNEL_TEST_NAMED_BARRIER
//Built by `make riscv/named-barrier-test` (M2.7e). Two teams inside every TM synchronise with named TM barriers
//while the other team does something else. Team t = (tp + thread) & 1 (on the simulator, with --max-threads=4,
//128 threads each); every thread owns scratchpad slot s = tp * 4 + thread of 16 bytes and reads the slot of its
//partner (tp ^ 2, thread), who is in the same team:
//  team 0, barrier id 1: rounds 1, 2 (write own slot, named barrier, read partner, named barrier), then barrier()
//  team 1, barrier id 2: rounds 1 .. 5, while team 0 is already parked at the global barrier, then barrier()
//  everyone, id 0 with the whole TM as count: write round 9, named barrier, read (tp ^ 1, thread) of the other team,
//  named barrier
//Words 8g .. 8g+4 (g = (tm * 64 + tp) * 4 + thread): thrdid, round-1 read, last team-round read, round-9 read of the
//other team, 0xA5000000 | team << 20 | completed rounds of the team's id << 8 | completed rounds of id 0.
//Run with a 512x256 framebuffer. scripts/m2/check-named-barrier.py recomputes every read and count.
inline static uint32_t nb_value(uint32_t tm, uint32_t slot, uint32_t round)
{
	uint32_t x = (tm << 16) ^ (slot << 4) ^ round ^ 0x85ebca6bu;
	x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
	return x;
}

inline static void named_barrier_test(const TRaXKernelArgs& args)
{
	const uint32_t id = thrdid();
	const uint32_t tm = tm_index(id), tp = tp_index(id), th = thread_index(id);
	const uint32_t team = (tp + th) & 1u;
#ifdef __riscv
	const uint32_t tm_threads = 256, team_threads = 128;          //64 TPs x 4 threads (--max-threads=4)
#else
	const uint32_t first = 64 * tm;                                //native: 64 threads per TM, thread index 0
	const uint32_t tm_threads = _native_barrier_threads - first < 64 ? _native_barrier_threads - first : 64;
	const uint32_t team_threads = (tm_threads + 1 - team) / 2;
#endif
	const uint32_t slot = tp * 4u + th, partner = (tp ^ 2u) * 4u + th, other = (tp ^ 1u) * 4u + th;
	volatile uint32_t* own = reinterpret_cast<volatile uint32_t*>(scratch_base() + slot * 16u);
	const volatile uint32_t* mate = reinterpret_cast<const volatile uint32_t*>(scratch_base() + partner * 16u);
	const volatile uint32_t* rival = reinterpret_cast<const volatile uint32_t*>(scratch_base() + other * 16u);

	const uint32_t rounds = team ? 5u : 2u, bar = 1u + team;
	uint32_t first_read = 0, last_read = 0, team_count = 0;
	for(uint32_t round = 1; round <= rounds; ++round)
	{
		*own = nb_value(tm, slot, round);
		tm_named_barrier(bar, team_threads);
		last_read = *mate;
		if(round == 1) first_read = last_read;
		team_count = tm_named_barrier(bar, team_threads); //nobody overwrites a slot before its partner has read it
	}
	barrier();
	*own = nb_value(tm, slot, 9);
	tm_named_barrier(0, tm_threads);
	const uint32_t rival_read = *rival;
	const uint32_t all_count = tm_named_barrier(0, tm_threads);

	const uint32_t g = (tm * 64u + tp) * 4u + th;
	if(8u * g + 4u < args.framebuffer_size)
	{
		uint32_t* out = args.framebuffer + 8u * g;
		out[0] = id;
		out[1] = first_read;
		out[2] = last_read;
		out[3] = rival_read;
		out[4] = 0xA5000000u | (team << 20) | (team_count << 8) | all_count;
	}
}
#endif

#if TRAX_KERNEL_TEST_MMA_SCRATCH
//Built by `make riscv/mma-scratch-test` (M2.7d). The matrix unit reading and writing the TM scratchpad. Every
//thread owns slot s = tp * 4 + thread of 256 bytes (run with --max-threads=4: 64 TPs x 4 threads fill the 64 KB)
//and its partner is the same thread index on TP tp ^ 1, as in tm-barrier-test:
//  1. write A (4x8) and Bt (4x8) into its slot with TP stores, then at once D1 = A x B on the unit with A, Bt
//     and D1 in the scratchpad and a null C (the mma waits for the slot stores' acknowledgements);
//     copy D1 out of the scratchpad
//  2. tm_barrier, then D2 = A(partner) x B + C on the unit: A from the partner's slot, Bt from its own, C from a
//     constant table in global memory, D2 straight into the framebuffer (mixed spaces)
//  3. tm_barrier
//Each thread writes 64 words at 64g (g = (tm * 64 + tp) * 4 + thread): [0] thrdid, [1] status 1, [2] status 2,
//[3] 0xA5000000 | the last tm_barrier count (2), [4..19] D1, [32..47] D2 (written by the unit). Run with a
//1024x768 framebuffer so all 46 x 256 threads fit. scripts/m2/check-mma-scratch.py recomputes D1 and D2.
constexpr uint32_t MSC_M = 4, MSC_N = 4, MSC_K = 8, MSC_SLOT = 256, MSC_OUT = 64; //MSC_OUT: words per thread
constexpr uint32_t MSC_BT = 64, MSC_D = 128;                                     //offsets inside a slot
struct MscTable { float v[MSC_M * MSC_N]; };
constexpr MscTable msc_table()
{
	MscTable t{};
	for(uint32_t e = 0; e < MSC_M * MSC_N; ++e) t.v[e] = float(int((e * 7u) % 16u) - 8) * 0.375f;
	return t;
}
alignas(64) static constexpr MscTable MSC_C = msc_table(); //global, read-only: no TP ever stores to it

inline static void mma_scratch_test(const TRaXKernelArgs& args)
{
	const uint32_t id = thrdid();
	const uint32_t tm = tm_index(id), tp = tp_index(id), th = thread_index(id);
	const uint32_t slot = (tp * 4u + th) % 256u, partner = ((tp ^ 1u) * 4u + th) % 256u;
	uint8_t* own = scratch_base() + slot * MSC_SLOT;
	const uint16_t* other_a = reinterpret_cast<const uint16_t*>(scratch_base() + partner * MSC_SLOT);
	uint16_t* a = reinterpret_cast<uint16_t*>(own);
	uint16_t* bt = reinterpret_cast<uint16_t*>(own + MSC_BT);
	float* d1 = reinterpret_cast<float*>(own + MSC_D);
	const uint32_t g = (tm * 64u + tp) * 4u + th;
	uint32_t* out = args.framebuffer + MSC_OUT * g;
	const bool fits = MSC_OUT * g + MSC_OUT <= args.framebuffer_size;

	const uint32_t key = (tm << 20) | (slot << 8);
	for(uint32_t e = 0; e < MSC_M * MSC_K; ++e)
	{
		a[e] = mma_data_half(mma_data_hash(key | e));
		bt[e] = mma_data_half(mma_data_hash(key | 0x80u | e));
	}
	const uint32_t s1 = mma_wait(mma(a, bt, nullptr, d1, MSC_M, MSC_N, MSC_K, MSC_K, MSC_K, 0, MSC_N));
	const volatile uint32_t* d1v = reinterpret_cast<const volatile uint32_t*>(d1); //only this thread writes its slot's D1

	tm_barrier(); //every partner's A is in the scratchpad
	uint32_t s2 = ~0u;
	if(fits) s2 = mma_wait(mma(other_a, bt, MSC_C.v, reinterpret_cast<float*>(out + 32), MSC_M, MSC_N, MSC_K, MSC_K, MSC_K, MSC_N, MSC_N));
	const uint32_t count = tm_barrier();
	if(fits)
	{
		out[0] = id;
		out[1] = s1;
		out[2] = s2;
		out[3] = 0xA5000000u | count;
		for(uint32_t e = 0; e < MSC_M * MSC_N; ++e) out[4 + e] = d1v[e]; //volatile reads: no memcpy (the kernels have no libc)
	}
}
#endif

#if TRAX_KERNEL_PARALLEL || TRAX_KERNEL_PARALLEL_NSS
template<ParallelIssueRole role>
inline static void mark_parallel_issue()
{
	//Custom-0, funct3 7. The marker itself is excluded from the issue counters.
	asm volatile(".insn i 0x0b, 7, x0, x0, %0" : : "i"(static_cast<uint32_t>(role)) : "memory");
}
#endif

#if TRAX_KERNEL_PARALLEL_NSS
inline static void parallel_nss_kernel(const TRaXKernelArgs& args)
{
	const uint32_t frames = args.parallel_frames;
	if(frames == 0) return;
	const auto& layout = args.parallel_layout;
	const uint32_t id = thrdid();
	const auto worker = layout.worker(tm_index(id), tp_index(id), thread_index(id));
	const auto work = layout.work(worker);
	const uint32_t pt_items = pt_work_count(args);

	//Ping-pong: round 0 PT(0), rounds 1..frames-1 overlap PT(r) with NSS(r-1), last round NSS(frames-1).
	for(uint32_t round = 0; round <= frames; ++round)
	{
		if(worker.is_pt && round < frames && work.first < pt_items)
		{
			uint32_t* framebuffer = m1_framebuffer(args, round, 2);
			mark_parallel_issue<ParallelIssueRole::PT>();
			for(uint32_t pixel = work.first; pixel < pt_items; pixel += work.stride)
				trace_pixel(args, framebuffer, pixel);
			mark_parallel_issue<ParallelIssueRole::Inactive>();
		}
		if(!worker.is_pt && round > 0)
		{
			const uint32_t tm_rank = tm_index(id) - layout.pt_units;
			const uint32_t num_nss_tms = layout.num_tms - layout.pt_units;
			const uint32_t tm_lane = tp_index(id) * layout.threads_per_tp + thread_index(id);
			const uint32_t tm_workers = layout.tps_per_tm * layout.threads_per_tp;
			mark_parallel_issue<ParallelIssueRole::Denoiser>();
			NssV1::nss_run_frame_strided(args, round - 1u, work.first, work.stride, []() { barrier_group(); },
				tm_rank, num_nss_tms, tm_lane, tm_workers);
			mark_parallel_issue<ParallelIssueRole::Inactive>();
		}
		barrier();
	}
}
#endif

#if TRAX_KERNEL_PARALLEL

inline static void parallel_kernel(const TRaXKernelArgs& args)
{
	const uint32_t frames = args.parallel_frames;
	if(frames == 0) return;
	const auto& layout = args.parallel_layout;
	const uint32_t id = thrdid();
	const auto worker = layout.worker(tm_index(id), tp_index(id), thread_index(id));
	const auto work = layout.work(worker);
	const uint32_t windows = static_cast<uint32_t>(denoiser_window_count(args));

	//Start with PT alone, then overlap PT(r) with denoising(r-1), and finish with denoising alone.
	for(uint32_t round = 0; round <= frames; ++round)
	{
		if(worker.is_pt && round < frames && work.first < args.framebuffer_size)
		{
			uint32_t* framebuffer = m1_framebuffer(args, round, 2);
			mark_parallel_issue<ParallelIssueRole::PT>();
			for(uint32_t pixel = work.first; pixel < args.framebuffer_size; pixel += work.stride)
				trace_pixel(args, framebuffer, pixel);
			mark_parallel_issue<ParallelIssueRole::Inactive>();
		}
#if TRAX_DEN_MMA
		//M2.7f: the denoiser workers of a TM work as one team (named TM barriers keep it apart from the TM's PT threads)
		const ParallelTeam team = worker.is_pt ? ParallelTeam{} : den_team(args, worker);
		if(!worker.is_pt && round > 0 && team.index < windows)
		{
			const uint32_t frame = round - 1u;
			float* output = m1_denoiser_output(args, frame, 2);
			const DenoiserPassBuffers buffers{args.den_tokens, args.den_weights, output};
			mark_parallel_issue<ParallelIssueRole::Denoiser>();
			den_team_pass(args, buffers, team);
			mark_parallel_issue<ParallelIssueRole::Inactive>();
		}
#else
		if(!worker.is_pt && round > 0 && work.first < windows)
		{
			const uint32_t frame = round - 1u;
			float* output = m1_denoiser_output(args, frame, 2);
			const DenoiserPassBuffers buffers{args.den_tokens, args.den_weights, output};
			mark_parallel_issue<ParallelIssueRole::Denoiser>();
			for(uint32_t window = work.first; window < windows; window += work.stride)
				den_window(args, buffers, window);
			mark_parallel_issue<ParallelIssueRole::Inactive>();
		}
#endif
		//Even idle threads take part so both groups finish before the next round reuses a slot.
		barrier();
	}
}
#endif

#ifdef __riscv 
int main()
{
#if TRAX_KERNEL_TEST_THRDID
	thrdid_test(*(const TRaXKernelArgs*)TRAX_KERNEL_ARGS_ADDRESS);
#elif TRAX_KERNEL_TEST_PARALLEL_ROLES || TRAX_KERNEL_TEST_PARALLEL_WORK
	parallel_test(*(const TRaXKernelArgs*)TRAX_KERNEL_ARGS_ADDRESS);
#elif TRAX_KERNEL_TEST_BARRIER
	barrier_test(*(const TRaXKernelArgs*)TRAX_KERNEL_ARGS_ADDRESS);
#elif TRAX_KERNEL_TEST_DEN_ARGS
	den_args_test(*(const TRaXKernelArgs*)TRAX_KERNEL_ARGS_ADDRESS);
#elif TRAX_KERNEL_TEST_STACK
	stack_test(*(const TRaXKernelArgs*)TRAX_KERNEL_ARGS_ADDRESS);
#elif TRAX_KERNEL_TEST_MMA
	mma_test(*(const TRaXKernelArgs*)TRAX_KERNEL_ARGS_ADDRESS);
#elif TRAX_KERNEL_TEST_MMA_DATA || TRAX_KERNEL_TEST_MMA_DEP
	mma_data_test(*(const TRaXKernelArgs*)TRAX_KERNEL_ARGS_ADDRESS);
#elif TRAX_KERNEL_TEST_MMA_ORDER
	mma_order_test(*(const TRaXKernelArgs*)TRAX_KERNEL_ARGS_ADDRESS);
#elif TRAX_KERNEL_TEST_MMA_SYNC
	mma_sync_test(*(const TRaXKernelArgs*)TRAX_KERNEL_ARGS_ADDRESS);
#elif TRAX_KERNEL_TEST_MMA_FENCE
	mma_fence_test(*(const TRaXKernelArgs*)TRAX_KERNEL_ARGS_ADDRESS);
#elif TRAX_KERNEL_TEST_SCRATCH
	scratch_test(*(const TRaXKernelArgs*)TRAX_KERNEL_ARGS_ADDRESS);
#elif TRAX_KERNEL_TEST_TM_BARRIER
	tm_barrier_test(*(const TRaXKernelArgs*)TRAX_KERNEL_ARGS_ADDRESS);
#elif TRAX_KERNEL_TEST_MMA_SCRATCH
	mma_scratch_test(*(const TRaXKernelArgs*)TRAX_KERNEL_ARGS_ADDRESS);
#elif TRAX_KERNEL_TEST_NAMED_BARRIER
	named_barrier_test(*(const TRaXKernelArgs*)TRAX_KERNEL_ARGS_ADDRESS);
#elif TRAX_KERNEL_PARALLEL_NSS
	parallel_nss_kernel(*(const TRaXKernelArgs*)TRAX_KERNEL_ARGS_ADDRESS);
#elif TRAX_KERNEL_SERIAL_NSS
	{
		const auto& args = *(const TRaXKernelArgs*)TRAX_KERNEL_ARGS_ADDRESS;
		const uint32_t frames = args.serial_frames;
		for(uint32_t frame = 0; frame < frames; ++frame)
		{
			pt_pass(args, m1_framebuffer(args, frame, 2));
			barrier();
			NssV1::nss_run_frame_serial(args, frame & 1u);
			barrier();
		}
	}
#elif TRAX_KERNEL_NSS
	NssV1::nss_run_frame_serial(*(const TRaXKernelArgs*)TRAX_KERNEL_ARGS_ADDRESS, 0u);
#elif TRAX_KERNEL_PARALLEL
	parallel_kernel(*(const TRaXKernelArgs*)TRAX_KERNEL_ARGS_ADDRESS);
#elif TRAX_KERNEL_SERIAL
	const auto& args = *(const TRaXKernelArgs*)TRAX_KERNEL_ARGS_ADDRESS;
	const uint32_t frames = args.serial_frames;
	const bool pt_only = args.serial_pt_only != 0;
    //Inputs and weights remain immutable and shared, matching the parallel workload.
    //Only PT and denoiser outputs alternate; no new cache flush or barrier is added.
    for(uint32_t frame = 0; frame < frames; ++frame)
    {
        pt_pass(args, m1_framebuffer(args, frame, args.serial_buffers));
        barrier();
        if(!pt_only)
            denoiser_pass(args, {args.den_tokens, args.den_weights,
                                m1_denoiser_output(args, frame, args.serial_buffers)});
        barrier();
    }
#elif TRAX_KERNEL_DENOISER
	denoiser(*(const TRaXKernelArgs*)TRAX_KERNEL_ARGS_ADDRESS);
#else
	kernel(*(const TRaXKernelArgs*)TRAX_KERNEL_ARGS_ADDRESS);
#endif
	return 0;
}
#else

int main(int argc, char* argv[])
{
	//Same shared --key=value argument system and scene table as the arches
	//simulator, so a native run and a simulated run are configured identically.
	Arches::SimulationConfig sim_config;
	sim_config.parse(argc, argv);

	const auto workload = sim_config.get_string("workload");
	if(workload == "parallel-role-test" || workload == "parallel-work-test" || workload == "parallel" || workload == "parallel-nss")
	{
		fprintf(stderr, "Error: parallel workloads require the simulated hardware thread IDs\n");
		return 1;
	}

	if(workload == "nss")
	{
		try
		{
			const auto assets = NssV1Host::load_assets(sim_config.get_string("nss-assets-dir"));
			uint thread_count = max(std::thread::hardware_concurrency() - 2u, 1u);
			set_native_barrier_threads(thread_count);
			std::vector<std::vector<uint8_t>> owned;
			auto upload = [&](const void* src, size_t bytes, size_t) -> void* {
				owned.emplace_back(bytes);
				if(bytes) std::memcpy(owned.back().data(), src, bytes);
				return owned.back().data();
			};
			auto alloc_zero = [&](size_t bytes, size_t) -> void* {
				owned.emplace_back(bytes, 0);
				return owned.back().data();
			};
			TRaXKernelArgs args{};
			const bool use_scratch = sim_config.get_int("nss-scratch") != 0;
			NssV1Host::build_args(args.nss, assets, use_scratch ? 1u : (thread_count + 4u), false, upload, alloc_zero);
			printf("Running native NSS v1 Low (%ux%u -> %ux%u, NN %ux%u, mode=%s) on %u threads...\n",
				args.nss.in_w, args.nss.in_h, args.nss.out_w, args.nss.out_h,
				args.nss.pad_w, args.nss.pad_h, use_scratch ? "scratchpad" : "mem2mem", thread_count);
			auto t0 = std::chrono::high_resolution_clock::now();
			std::vector<std::thread> threads;
			for(uint i = 1; i < thread_count; ++i)
				threads.emplace_back([&]() { NssV1::nss_run_frame_serial(args, 0u, use_scratch); });
			NssV1::nss_run_frame_serial(args, 0u, use_scratch);
			for(auto& th : threads) th.join();
			auto t1 = std::chrono::high_resolution_clock::now();
			printf("Native NSS runtime: %ld ms\n",
				(long)std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count());

			const auto rgba = NssV1Host::linear_fp16_to_srgb_rgba8(
				args.nss.out_colour[0], args.nss.out_w, args.nss.out_h, args.nss.exposure);
			stbi_flip_vertically_on_write(false);
			stbi_write_png(sim_config.get_string("nss-output").c_str(),
				int(args.nss.out_w), int(args.nss.out_h), 4, rgba.data(), 0);
			printf("Wrote %s\n", sim_config.get_string("nss-output").c_str());

			const auto dump_dir = sim_config.get_string("nss-dump-dir");
			if(!dump_dir.empty())
			{
				std::filesystem::create_directories(dump_dir);
				std::filesystem::path dp(dump_dir);
				NssV1Host::dump_fp16_as_f32(dp / "input_tensor.f32", args.nss.input_tensor, size_t(args.nss.pad_h) * args.nss.pad_w * 12u);
				const auto& kL = args.nss.layers[NssV1::KPN_LAYER];
				const auto& tL = args.nss.layers[NssV1::TEMPORAL_LAYER];
				NssV1Host::dump_fp16_as_f32(dp / "kpn_params.f32", kL.out, size_t(kL.out_h) * kL.out_w * kL.cout);
				NssV1Host::dump_fp16_as_f32(dp / "temporal_params.f32", tL.out, size_t(tL.out_h) * tL.out_w * tL.cout);
				NssV1Host::dump_fp16_as_f32(dp / "out_colour_linear.f32", args.nss.out_colour[0], size_t(args.nss.out_h) * args.nss.out_w * 3u);
			}
			return 0;
		}
		catch(const std::exception& e) { fprintf(stderr, "NSS error: %s\n", e.what()); return 1; }
	}

	std::string scene_name = sim_config.get_string("scene-name");
	std::string dataset_dir = sim_config.get_string("dataset-dir");
	uint pregen_bounce = sim_config.get_int("pregen-bounce");

	TRaXKernelArgs args;
	args.framebuffer_width = sim_config.get_int("framebuffer-width");
	args.framebuffer_height = sim_config.get_int("framebuffer-height");
	args.framebuffer_size = args.framebuffer_width * args.framebuffer_height;
	std::vector<uint32_t> fb_vec(args.framebuffer_size);
	args.framebuffer = fb_vec.data();

	args.pregen_rays = sim_config.get_int("pregen-rays");
	args.max_bounces = sim_config.get_int("bounces");
	sim_config.get_denoiser_config(args);
	//SetPriorityClass(GetCurrentProcess(), REALTIME_PRIORITY_CLASS);

	args.light_dir = rtm::normalize(rtm::vec3(4.5f, 42.5f, 5.0f));
	args.camera = sim_config.camera;

	std::string mesh_path = dataset_dir + "/" + scene_name + ".obj";
	std::string bvh_cache_path = dataset_dir + "/cache/" + scene_name + ".bvh";

	rtm::Mesh mesh(mesh_path);

#if 0
	for(uint32_t i = 4; i < 5; ++i)
	{
		rtm::BVH::BuildArgs ba;
		ba.cache_path = bvh_cache_path.c_str();
		ba.width = 7;
		ba.build_method = rtm::BVH::SAH;
		ba.silent = false;

		ba.max_prims_merge = rtm::BVH::MAX_FTB;
		ba.merge_nodes = true;
		ba.merge_leafs = true;

		if(i == 0)
		{
			printf("\nGreedy Collapse-----------------------------------------------------------------\n");
			ba.leaf_cost = rtm::BVH::LINEAR;
			ba.max_prims_collapse = 3;
			ba.collapse_method = rtm::BVH::GREEDY;
		}

		if(i == 1)
		{
			printf("\nDynamic Collapse----------------------------------------------------------------\n");
			ba.leaf_cost = rtm::BVH::LINEAR;
			ba.max_prims_collapse = 3;
			ba.collapse_method = rtm::BVH::DYNAMIC;
		}

		if(i == 2)
		{
			printf("\nCompression-aware Greedy Collapse-----------------------------------------------\n");
			ba.leaf_cost = 2;
			ba.max_prims_collapse = rtm::BVH::MAX_FTB;
			ba.collapse_method = rtm::BVH::GREEDY;
		}

		if(i == 3)
		{
			printf("\nCompression-aware Dynamic Collapse----------------------------------------------\n");
			ba.leaf_cost = 2;
			ba.max_prims_collapse = rtm::BVH::MAX_FTB;
			ba.collapse_method = rtm::BVH::DYNAMIC;
		}

		if(i == 4)
		{
			printf("\nCompression-aware Dynamic Collapse----------------------------------------------\n");
			ba.leaf_cost = rtm::BVH::LINEAR;
			ba.max_prims_collapse = 1;
			ba.collapse_method = rtm::BVH::DYNAMIC;
			ba.merge_nodes = false;
			ba.merge_leafs = false;
		}


		float node_collapse_time = 0.0f, leaf_collapse_time = 0.0f, node_merge_time = 0.0f, leaf_merge_time = 0.0f;
		for(uint j = 0; j < 16; ++j)
		{
			rtm::Mesh mesh_cpy(mesh);
			rtm::BVH b(mesh_cpy, ba);
			node_collapse_time += b.node_collapse_time;
			leaf_collapse_time += b.leaf_collapse_time;
			node_merge_time += b.node_merge_time;
			leaf_merge_time += b.leaf_merge_time;
			ba.silent = true;
		}
		printf("BVHN: Leaf Collapse Time: %.1fms\n", leaf_collapse_time / 16);
		printf("BVHN: Node Collapse Time: %.1fms\n", node_collapse_time / 16);
		printf("BVHN: Node Merge Time: %.1fms\n", node_merge_time / 16);
		printf("BVHN: Leaf Merge Time: %.1fms\n", leaf_merge_time / 16);
		float total_time = leaf_collapse_time + node_collapse_time + node_merge_time + leaf_merge_time;
		printf("BVHN: Total Time: %.1fms\n", total_time / 16);
	}
	printf("\n\n");
#endif
	//6909.8 //5259.9
	rtm::CWBVH bvh(mesh, bvh_cache_path.c_str(), sim_config.get_int("bvh-preset"), sim_config.get_int("bvh-merging"));
	args.nodes = bvh.nodes.data();

#if USE_HECWBVH_V1
	args.ftbs = (rtm::FTB*)args.nodes;
#else
	args.ft_blocks = bvh.ftbs.data();
#endif

	std::vector<rtm::Ray> rays(args.framebuffer_size);
	if(args.pregen_rays)
	{
		std::string ray_file = scene_name + "-" + std::to_string(args.framebuffer_width) + "-" + std::to_string(pregen_bounce) + ".rays";
		pregen_rays(args.nodes, args.ft_blocks, mesh, args.framebuffer_width, args.framebuffer_height, args.camera, pregen_bounce, rays);
		args.rays = rays.data();
	}

	args.vertex_indices = mesh.vertex_indices.data();
	args.normal_indices = mesh.normal_indices.data();
	args.tex_coord_indices = mesh.tex_coord_indices.data();

	args.vertices = mesh.vertices.data();
	args.normals = mesh.normals.data();
	args.tex_coords = mesh.tex_coords.data();

	args.material_indices = mesh.material_indices.data();
	args.materials = mesh.materials.data();

	std::vector<float> den_tokens, den_weights;
	generate_denoiser_buffers(args, den_tokens, den_weights);
	args.den_tokens = den_tokens.data();
	args.den_weights = den_weights.data();
	//M2.6c: the FP16 weights of the -mma denoiser kernels (M2.7f: everything else they use is in the scratchpad)
	std::vector<uint16_t> den_weights_h;
	if(args.den_mma)
	{
		if(den_scratch_bytes(args.den_channels) > Scratchpad::BYTES)
		{
			printf("The -mma denoiser needs den_scratch_bytes(den-channels) <= 64 KB of scratchpad (den-channels <= 128)\n");
			return 1;
		}
		generate_denoiser_mma_weights(den_weights, den_weights_h);
		args.den_weights_h = den_weights_h.data();
	}

	printf("\nStarting Traversal\n");
	auto start = std::chrono::high_resolution_clock::now();

	std::vector<std::thread> threads;
	uint thread_count = 1;
	thread_count = max(std::thread::hardware_concurrency() - 2u, 1u);
	set_native_barrier_threads(thread_count);
	//M2.7f: native TMs are groups of 64 threads (thrdid()); the -mma denoiser's teams follow them (den_team())
	if(args.den_mma) args.parallel_layout = {(thread_count + 63u) / 64u, thread_count < 64u ? thread_count : 64u, 1u, ParallelSplit::ByTM, 0u};
#if TRAX_KERNEL_TEST_BARRIER
	auto entry = barrier_test;
#elif TRAX_KERNEL_TEST_DEN_ARGS
	auto entry = den_args_test;
#elif TRAX_KERNEL_TEST_MMA_DATA || TRAX_KERNEL_TEST_MMA_DEP
	auto entry = mma_data_test;
#elif TRAX_KERNEL_TEST_MMA_ORDER
	auto entry = mma_order_test;
#elif TRAX_KERNEL_TEST_MMA_SYNC
	auto entry = mma_sync_test;
#elif TRAX_KERNEL_TEST_MMA_FENCE
	auto entry = mma_fence_test;
#elif TRAX_KERNEL_TEST_SCRATCH
	auto entry = scratch_test;
#elif TRAX_KERNEL_TEST_TM_BARRIER
	auto entry = tm_barrier_test;
#elif TRAX_KERNEL_TEST_MMA_SCRATCH
	auto entry = mma_scratch_test;
#elif TRAX_KERNEL_TEST_NAMED_BARRIER
	auto entry = named_barrier_test;
#elif TRAX_KERNEL_DENOISER
	auto entry = denoiser;
#else
	auto entry = kernel;
#endif
	for (uint i = 1; i < thread_count; ++i) threads.emplace_back(entry, args);
	entry(args);
	for (uint i = 1; i < thread_count; ++i) threads[i - 1].join();

	auto stop = std::chrono::high_resolution_clock::now();
	auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(stop - start);
	printf("Runtime: %dms\n", (uint)duration.count());
	printf("Node steps: %5.2f\n", (float)node_steps.load() / args.framebuffer_size);
	printf("Prim steps: %5.2f\n", (float)prim_steps.load() / args.framebuffer_size);
	printf("Memory Traffic: %.1f B/ray\n", (float)(node_steps.load() + prim_steps.load()) * sizeof(rtm::CWBVH::Node) / args.framebuffer_size);

#if 0
	std::vector<uint32_t> sorted(fb_vec);
	std::sort(sorted.begin(), sorted.end());
	uint32_t lo10 = sorted[args.framebuffer_size / 10];
	uint32_t hi10 = sorted[args.framebuffer_size * 9 / 10];
	printf("Lo: %d\n", lo10);
	printf("Hi: %d\n", hi10);
	printf("Div: %d\n", hi10 - lo10);

	//138624
	for(uint32_t i = 0; i < args.framebuffer_size; ++i)
		args.framebuffer[i] = encode_pixel(palette((args.framebuffer[i] - 4464.0f) / (8664.0f - 4464.0f)));
#endif

	stbi_flip_vertically_on_write(true);
	stbi_write_png("trax_out.png", args.framebuffer_width, args.framebuffer_height, 4, args.framebuffer, 0);

	return 0;
}
#endif
