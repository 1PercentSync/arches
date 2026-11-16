#include "stdafx.hpp"

#include "include.hpp"
#include "intersect.hpp"
#include "custom-instr.hpp"
#include "denoiser.hpp"
#if !defined(__riscv) || defined(TRAX_ENABLE_RR_E)
#include "rr-e.hpp"
#endif

#ifndef __riscv
#include "sim-config.hpp"
#include "synthetic-denoiser-host.hpp"
#include "rr-e-host.hpp"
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

inline static void pt_kernel(const TRaXKernelArgs& args, uint32_t* framebuffer)
{
	constexpr uint TILE_X = 4;
	constexpr uint TILE_Y = 8;
	constexpr uint TILE_SIZE = TILE_X * TILE_Y;

	for (uint index = fchthrd(); index < args.framebuffer_size; index = fchthrd())
	{
		uint tile_id = index / TILE_SIZE;
		//tile_id = rtm::RNG::fast_hash(tile_id) % (args.framebuffer_size / TILE_SIZE);
		uint32_t tile_x = tile_id % (args.framebuffer_width / TILE_X);
		uint32_t tile_y = tile_id / (args.framebuffer_width / TILE_X);
		uint thread_id = index % TILE_SIZE;
		uint32_t x = tile_x * TILE_X + thread_id % TILE_X;
		uint32_t y = tile_y * TILE_Y + thread_id / TILE_X;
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
}

inline static void kernel(const TRaXKernelArgs& args) { pt_kernel(args,args.framebuffer); }

inline static void parallel_kernel(const TRaXKernelArgs& args)
{
    const uint32_t id=thrdid();
    const auto& l=args.parallel;
    const uint32_t tm=tm_index(id), tp=tp_index(id), slot=thread_index(id);
    const bool pt=l.is_pt(tm,slot);
    const uint32_t rank=pt ? 0 : l.den_rank(tm,tp,slot);
    if(pt) pt_kernel(args,args.framebuffer);
    barrier(); //startup: PT 0 ready, reset work index for PT 1
    for(uint32_t frame=0;frame<args.frames;++frame)
    {
        if(pt)
        {
            if(frame+1<args.frames)
                pt_kernel(args,((frame+1)&1) ? args.framebuffer_other : args.framebuffer);
        }
        else
        {
            const auto& a=(frame&1) ? args.denoiser_other : args.denoiser;
            uint32_t count=0;
            for(uint32_t task=rank;task<a.elements;task+=l.den_workers)
            { denoiser_mix_element(a,task,1.0f+frame*0.125f); ++count; }
            if(count) a.completed[2*rank]=count;
            denoiser_barrier(); //PT continues; group fence neither waits for PT nor resets its counter
            count=0;
            for(uint32_t task=rank;task<a.elements;task+=l.den_workers)
            { denoiser_project_element(a,task); ++count; }
            if(count) a.completed[2*rank+1]=count;
        }
        barrier(); //join PT(frame+1) with denoiser(frame); includes final drain round
    }
}

//One ELF and one persistent machine state. The denoiser owns the mix and frame-end barriers.
inline static void serial_kernel(const TRaXKernelArgs& args)
{
    const uint32_t id = thrdid();
    const auto& a = args.denoiser;
    const uint32_t rank = denoiser_worker_rank(a, tm_index(id), tp_index(id), thread_index(id));
    for(uint32_t frame = 0; frame < args.frames; ++frame)
    {
        const bool other=args.serial_buffers==2 && (frame&1);
        const auto& current=other ? args.denoiser_other : args.denoiser;
        pt_kernel(args,other ? args.framebuffer_other : args.framebuffer);
        barrier();
        //Changing the result at fixed addresses exposes stale intermediate cache lines.
        run_synthetic_denoiser(current, rank, current.worker_count, 1.0f + frame * 0.125f);
    }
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

#ifdef __riscv 
int main()
{
#if TRAX_KERNEL_TEST_THRDID
	thrdid_test(*(const TRaXKernelArgs*)TRAX_KERNEL_ARGS_ADDRESS);
#elif TRAX_KERNEL_TEST_BARRIER
	barrier_test(*(const TRaXKernelArgs*)TRAX_KERNEL_ARGS_ADDRESS);
#else
    const auto& args = *(const TRaXKernelArgs*)TRAX_KERNEL_ARGS_ADDRESS;
#ifdef TRAX_ENABLE_RR_E
    if(args.workload == 4) {rr_e_kernel(args);return 0;}
#endif
    if(args.workload == 1) denoiser_kernel(args);
    else if(args.workload == 2) serial_kernel(args);
    else if(args.workload == 3) parallel_kernel(args);
    else kernel(args);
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


    if(sim_config.get_string("workload")=="rr-e-core") {
        try {
            Arches::RREHost data(sim_config);
            if(!sim_config.get_string("rr-dump-dir").empty())data.dump(sim_config.get_string("rr-dump-dir")+"/before");
            data.run(sim_config.get_string("rr-dump-dir").empty()?std::string():sim_config.get_string("rr-dump-dir")+"/stages"); data.report(std::cout,data.args);
            if(!sim_config.get_string("rr-output").empty()) {
                std::ofstream out(sim_config.get_string("rr-output"));
                if(!out) throw std::runtime_error("cannot open RR report"); data.report(out,data.args);
            }
            data.dump(sim_config.get_string("rr-dump-dir"));
            return data.validate(data.args)?0:1;
        } catch(const std::exception&e) {fprintf(stderr,"RR error: %s\n",e.what());return 1;}
    }

    if(sim_config.get_string("workload") == "denoiser")
    {
        try
        {
        const uint32_t n = std::max(std::thread::hardware_concurrency(), 1u);
        //Native thrdid() packs n as (n/64, n%64, 0); this topology recovers a dense rank.
        Arches::DenoiserHost data(sim_config, n, 64, 1);
        TRaXKernelArgs args{};
        args.workload = 1;
        args.denoiser = data.args;
        set_native_barrier_threads(n);
        std::vector<std::thread> workers;
        for(uint32_t i = 1; i < n; ++i) workers.emplace_back(denoiser_kernel, std::cref(args));
        denoiser_kernel(args);
        for(auto& thread : workers) thread.join();
        return data.validate(data.args, {}, "native") ? 0 : 1;
        }
        catch(const std::exception& e)
        {
            fprintf(stderr, "Error: %s\n", e.what());
            return 1;
        }
    }

	std::string scene_name = sim_config.get_string("scene-name");
	std::string dataset_dir = sim_config.get_string("dataset-dir");
	uint pregen_bounce = sim_config.get_int("pregen-bounce");

	TRaXKernelArgs args{};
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
	thread_count = std::max(std::thread::hardware_concurrency(), 3u) - 2u;
    std::unique_ptr<Arches::DenoiserHost> serial_data, parallel_other;
    std::vector<uint32_t> other_fb;
    if(sim_config.get_string("workload") == "serial")
    {
        serial_data = std::make_unique<Arches::DenoiserHost>(sim_config, thread_count, 64, 1);
        args.workload = 2;
        args.frames = sim_config.get_int("frames");
        args.denoiser = serial_data->args;
        args.serial_buffers=sim_config.get_int("serial-buffers");
        if(args.serial_buffers==2)
        {
            parallel_other=std::make_unique<Arches::DenoiserHost>(sim_config,thread_count,64,1);
            args.denoiser_other=parallel_other->args;
            other_fb.resize(args.framebuffer_size); args.framebuffer_other=other_fb.data();
        }
    }
    if(sim_config.get_string("workload")=="parallel")
    {
        thread_count=32; //4 virtual TMs, 1 TP per TM, 8 slots; correctness only, no native timing comparison
        set_native_topology(1,8);
        args.parallel=Arches::make_parallel_layout(sim_config,4,1,8);
        args.workload=3; args.frames=sim_config.get_int("frames");
        serial_data=std::make_unique<Arches::DenoiserHost>(sim_config,args.parallel.den_workers,1,8);
        parallel_other=std::make_unique<Arches::DenoiserHost>(sim_config,args.parallel.den_workers,1,8);
        args.denoiser=serial_data->args; args.denoiser_other=parallel_other->args;
        other_fb.resize(args.framebuffer_size); args.framebuffer_other=other_fb.data();
        set_native_denoiser_threads(args.parallel.den_workers);
    }
	set_native_barrier_threads(thread_count);
#if TRAX_KERNEL_TEST_BARRIER
	auto entry = barrier_test;
#else
	auto entry = args.workload == 3 ? parallel_kernel : args.workload == 2 ? serial_kernel : kernel;
#endif
	for (uint i = 1; i < thread_count; ++i) threads.emplace_back(entry, args);
	entry(args);
	for (uint i = 1; i < thread_count; ++i) threads[i - 1].join();

    if(args.workload==3 || args.serial_buffers==2)
    {
        for(uint32_t slot=0;slot<2;++slot)
        {
            const uint32_t frame=args.frames-1-((args.frames-1-slot)&1);
            const auto& a=slot ? args.denoiser_other : args.denoiser;
            const auto& reference=slot ? *parallel_other : *serial_data;
            if(!reference.validate(a,{},"native-parallel",false,1.0f+frame*0.125f)) return 1;
        }
        const bool odd=(args.frames-1)&1;
        const auto& reference=odd ? *parallel_other : *serial_data;
        if(!reference.validate(odd ? args.denoiser_other : args.denoiser,{},"native-parallel",true,
                               1.0f+(args.frames-1)*0.125f)) return 1;
        if(odd) std::copy(other_fb.begin(),other_fb.end(),fb_vec.begin());
    }
    else if(serial_data && !serial_data->validate(args.denoiser, {}, "native-serial", true,
                                            1.0f + (args.frames - 1) * 0.125f)) return 1;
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
