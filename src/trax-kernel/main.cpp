#include "stdafx.hpp"

#include "include.hpp"
#include "intersect.hpp"
#include "custom-instr.hpp"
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

#if TRAX_KERNEL_PARALLEL_NSS
template<ParallelIssueRole role>
inline static void mark_parallel_issue()
{
	//Custom-0, funct3 7. The marker itself is excluded from the issue counters.
	asm volatile(".insn i 0x0b, 7, x0, x0, %0" : : "i"(static_cast<uint32_t>(role)) : "memory");
}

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
			uint32_t* framebuffer = frame_framebuffer(args, round);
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
			mark_parallel_issue<ParallelIssueRole::Secondary>();
			NssV1::nss_run_frame_strided(args, round - 1u, work.first, work.stride, []() { barrier_group(); },
				tm_rank, num_nss_tms, tm_lane, tm_workers);
			mark_parallel_issue<ParallelIssueRole::Inactive>();
		}
		barrier();
	}
}
#endif

#ifdef __riscv 
int main()
{
#if TRAX_KERNEL_PARALLEL_NSS
	parallel_nss_kernel(*(const TRaXKernelArgs*)TRAX_KERNEL_ARGS_ADDRESS);
#elif TRAX_KERNEL_SERIAL_NSS
	{
		const auto& args = *(const TRaXKernelArgs*)TRAX_KERNEL_ARGS_ADDRESS;
		const uint32_t frames = args.serial_frames;
		for(uint32_t frame = 0; frame < frames; ++frame)
		{
			pt_pass(args, frame_framebuffer(args, frame));
			barrier();
			NssV1::nss_run_frame_serial(args, frame & 1u);
			barrier();
		}
	}
#elif TRAX_KERNEL_NSS
	NssV1::nss_run_frame_serial(*(const TRaXKernelArgs*)TRAX_KERNEL_ARGS_ADDRESS, 0u);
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
	if(workload == "parallel-nss")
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

	printf("\nStarting Traversal\n");
	auto start = std::chrono::high_resolution_clock::now();

	std::vector<std::thread> threads;
	uint thread_count = 1;
	thread_count = max(std::thread::hardware_concurrency() - 2u, 1u);
	set_native_barrier_threads(thread_count);
	for (uint i = 1; i < thread_count; ++i) threads.emplace_back(kernel, args);
	kernel(args);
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
