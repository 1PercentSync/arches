#include "stdafx.hpp"

#include "shared-utils.hpp"
#include "units/trax/unit-tp.hpp"
#include "units/trax/unit-rt-core.hpp"
#include "trax-kernel/include.hpp"
#include "trax-kernel/intersect.hpp"
#include "units/unit-texture.hpp"
#include "units/unit-mma.hpp"
#include "rr-e-host.hpp"
#include "nss-v1-host.hpp"
#include "m1-metrics.hpp"
#include "mma-desc.hpp"
#include "units/unit-scratchpad.hpp"

#include <bit>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace Arches {

namespace ISA {
namespace RISCV {
namespace TRaX {

//see the opcode map for details
const static InstructionInfo isa_custom0_000_imm[8] =
{
	InstructionInfo(0x0, "fchthrd", InstrType::CUSTOM0, Encoding::U, RegFile::INT, MEM_REQ_DECL
	{
		MemoryRequest req;
		req.type = MemoryRequest::Type::LOAD;
		req.size = sizeof(uint32_t);
		req.dst.push(DstReg(instr.rd, RegType::UINT32).u9, 9);
		req.vaddr = 0x0ull;
		return req;
	}),
	InstructionInfo(0x1, "boxisect", InstrType::CUSTOM1, Encoding::U, RegFile::FLOAT, EXEC_DECL
	{
		Register32 * fr = unit->float_regs->registers;

		rtm::Ray ray;
		rtm::vec3 inv_d;
		ray.o.x = fr[0].f32;
		ray.o.y = fr[1].f32;
		ray.o.z = fr[2].f32;
		ray.t_min = fr[3].f32;
		inv_d.x = fr[4].f32;
		inv_d.y = fr[5].f32;
		inv_d.z = fr[6].f32;
		ray.t_max = fr[7].f32;

		rtm::AABB aabb;
		aabb.min.x = fr[8].f32;
		aabb.min.y = fr[9].f32;
		aabb.min.z = fr[10].f32;
		aabb.max.x = fr[11].f32;
		aabb.max.y = fr[12].f32;
		aabb.max.z = fr[13].f32;

		unit->float_regs->registers[instr.u.rd].f32 = rtm::intersect(aabb, ray, inv_d);
	}),
	InstructionInfo(0x2, "triisect", InstrType::CUSTOM2, Encoding::U, RegFile::FLOAT, EXEC_DECL
	{
		Register32 * fr = unit->float_regs->registers;

		rtm::Ray ray;
		ray.o.x = fr[0].f32;
		ray.o.y = fr[1].f32;
		ray.o.z = fr[2].f32;
		ray.t_min = fr[3].f32;
		ray.d.x = fr[4].f32;
		ray.d.y = fr[5].f32;
		ray.d.z = fr[6].f32;
		ray.t_max = fr[7].f32;

		rtm::Triangle tri;
		tri.vrts[0].x = fr[8].f32;
		tri.vrts[0].y = fr[9].f32;
		tri.vrts[0].z = fr[10].f32;
		tri.vrts[1].x = fr[11].f32;
		tri.vrts[1].y = fr[12].f32;
		tri.vrts[1].z = fr[13].f32;
		tri.vrts[2].x = fr[14].f32;
		tri.vrts[2].y = fr[15].f32;
		tri.vrts[2].z = fr[16].f32;

		rtm::Hit hit;
		hit.t = fr[17].f32;
		hit.bc[0] = fr[18].f32;
		hit.bc[1] = fr[19].f32;
		hit.id = fr[20].u32;

		rtm::intersect(tri, ray, hit);

		fr[17].f32 = hit.t;
		fr[18].f32 = hit.bc[0];
		fr[19].f32 = hit.bc[1];
		fr[20].u32 = hit.id;
	}),
	InstructionInfo(0x3, "thrdid", InstrType::CUSTOM4, Encoding::U, RegFile::INT, EXEC_DECL
	{
		//Packed hardware thread identity: [31:16] TM index, [15:8] TP index within the TM, [7:0] thread index within the TP.
		//Executes inline in the TP, so it costs one issue slot and no memory traffic.
		unit->int_regs->registers[instr.u.rd].u64 = (unit->tm_index << 16) | (unit->tp_index << 8) | unit->thread_index;
	}),
	InstructionInfo(0x4, "barrier", InstrType::CUSTOM5, Encoding::U, RegFile::INT, MEM_REQ_DECL
	{
		//The dedicated request type parks the entire issuing thread, even if rd is x0 or unused.
		//The scheduler returns this same type only when this barrier generation is complete.
		MemoryRequest req;
		req.type = MemoryRequest::Type::BARRIER;
		req.size = sizeof(uint32_t);
		req.dst.push(DstReg(instr.rd, RegType::UINT32).u9, 9);
		req.vaddr = Units::UnitThreadScheduler::BARRIER_ADDRESS;
		return req;
	}),
	InstructionInfo(0x5, "barrier_group", InstrType::CUSTOM5, Encoding::U, RegFile::INT, MEM_REQ_DECL
	{
		//ByTM group barrier: synchronizes only this TM's group and drains this group's in-flight stores.
		MemoryRequest req;
		req.type = MemoryRequest::Type::BARRIER;
		req.size = sizeof(uint32_t);
		req.dst.push(DstReg(instr.rd, RegType::UINT32).u9, 9);
		req.vaddr = Units::UnitThreadScheduler::GROUP_BARRIER_ADDRESS;
		return req;
	}),
};

const static InstructionInfo isa_custom0_funct3[8] =
{
	InstructionInfo(0x0, META_DECL{return isa_custom0_000_imm[instr.u.imm_31_12 >> 3]; }),
	InstructionInfo(0x1, "mma", InstrType::CUSTOM8, Encoding::I, RegFile::INT, MEM_REQ_DECL
	{
		//Matrix multiply-accumulate (M2). The descriptor is read from x[rs1] .. x[rs1+5] at issue and
		//travels in the request payload; rd receives the matrix unit's completion status (include/mma-desc.hpp).
		_assert(instr.i.rs1 + MMADesc::REGISTERS <= 32);
		uint64_t regs[MMADesc::REGISTERS];
		for(uint i = 0; i < MMADesc::REGISTERS; ++i)
			regs[i] = unit->int_regs->registers[instr.i.rs1 + i].u64;

		MemoryRequest req;
		req.type = MemoryRequest::Type::MMA;
		req.size = MMADesc::PAYLOAD_BYTES;
		req.dst.push(DstReg(instr.rd, RegType::UINT32).u9, 9);
		req.vaddr = MMADesc::to_payload(MMADesc::from_registers(regs), req.data);
		return req;
	}),
	InstructionInfo(0x2, IMPL_NONE),
	InstructionInfo(0x3, IMPL_NONE),
	InstructionInfo(0x4, IMPL_NONE),
	InstructionInfo(0x5, "traceray", InstrType::CUSTOM7, Encoding::I, RegFile::FLOAT, MEM_REQ_DECL
	{
		MemoryRequest mem_req;
		mem_req.type = MemoryRequest::Type::STORE;
		mem_req.size = sizeof(rtm::Ray);
		mem_req.dst.push(DstReg(instr.rd, RegType::FLOAT32).u9, 9);
		mem_req.vaddr = 0xdeadbeefull;

		Register32* fr = unit->float_regs->registers;
		for(uint i = 0; i < sizeof(rtm::Ray) / sizeof(float); ++i)
			((float*)mem_req.data)[i] = fr[instr.i.rs1 + i].f32;

		return mem_req;
	}),
	InstructionInfo(0x6, "sample2d", InstrType::CUSTOM3, Encoding::I, RegFile::FLOAT, MEM_REQ_DECL
	{
		Register32* fr = unit->float_regs->registers;

		MemoryRequest mem_req;
		mem_req.type = MemoryRequest::Type::STORE;
		mem_req.size = 8;
		mem_req.dst.push(DstReg(instr.rd, RegType::FLOAT32).u9, 9);
		mem_req.vaddr = fr[instr.i.rs1].u32;

		((float*)mem_req.data)[0] = fr[instr.i.rs1 + 1].f32;
		((float*)mem_req.data)[1] = fr[instr.i.rs1 + 2].f32;

		//fr[instr.i.rd + 0].f32 = fr[instr.i.rs1 + 1].f32;
		//fr[instr.i.rd + 1].f32 = fr[instr.i.rs1 + 2].f32;
		//fr[instr.i.rd + 2].f32 = 0.5f;
		//fr[instr.i.rd + 3].f32 = 1.0f;

		return mem_req;
	}),
	InstructionInfo(0x7, "markwork", InstrType::CUSTOM6, Encoding::I, RegFile::INT, EXEC_DECL
	{
		//The issuing TP reads the marker for statistics. It has no register or memory effect.
	}),
};

const static InstructionInfo custom0(CUSTOM_OPCODE0, META_DECL{return isa_custom0_funct3[instr.i.funct3]; });

}
}
}

namespace TRaX {

typedef Units::UnitDRAMRamulator UnitDRAM;
typedef Units::UnitCache UnitL2Cache;
typedef Units::UnitCache UnitL1Cache;
typedef rtm::FTB PrimBlocks;
typedef Units::TRaX::UnitRTCore<rtm::CWBVH::Node, PrimBlocks> UnitRTCore;

static ParallelLayout make_parallel_layout(const SimulationConfig& config, uint32_t tms, uint32_t tps, uint32_t threads)
{
	const auto split = config.get_string("parallel-split") == "tm" ? ParallelSplit::ByTM : ParallelSplit::ByThread;
	const uint32_t units = split == ParallelSplit::ByTM ? tms : threads;
	if(units < 2)
		throw std::invalid_argument(split == ParallelSplit::ByTM ? "TM split requires at least two TMs"
			: "Thread split requires at least two threads per TP");
	const uint32_t pt_share = config.get_int("pt-share");
	const uint32_t pt_units = parallel_pt_units(units, pt_share);
	return {tms, tps, threads, split, pt_units};
}

static void validate_parallel_roles(const ParallelLayout& layout, const uint32_t* results)
{
	std::vector<uint8_t> seen_pt(layout.pt_worker_count()), seen_denoiser(layout.denoiser_worker_count());
	for(uint32_t tm = 0; tm < layout.num_tms; ++tm)
		for(uint32_t tp = 0; tp < layout.tps_per_tm; ++tp)
			for(uint32_t slot = 0; slot < layout.threads_per_tp; ++slot)
			{
				const uint32_t index = layout.thread_index(tm, tp, slot);
				const uint32_t value = results[index];
				if(!value) throw std::runtime_error("Missing role result for worker " + std::to_string(index));
				const bool is_pt = (value - 1u) % 2u != 0;
				const uint32_t rank = (value - 1u) / 2u;
				const auto expected = layout.worker(tm, tp, slot);
				auto& seen = is_pt ? seen_pt : seen_denoiser;
				if(is_pt != expected.is_pt || rank != expected.rank || rank >= seen.size() || seen[rank])
					throw std::runtime_error("Invalid or repeated role result for worker " + std::to_string(index));
				seen[rank] = 1;
			}
	printf("Parallel roles PASS: tms=%u tps_per_tm=%u threads_per_tp=%u pt_units=%u pt_workers=%u denoiser_workers=%u\n",
		layout.num_tms, layout.tps_per_tm, layout.threads_per_tp, layout.pt_units,
		layout.pt_worker_count(), layout.denoiser_worker_count());
}

static void validate_parallel_work(const TRaXKernelArgs& args, const uint32_t* owners, uint64_t stores)
{
	const auto& layout = args.parallel_layout;
	const uint32_t pixels = args.framebuffer_size;
	const uint32_t windows = static_cast<uint32_t>(denoiser_window_count(args));
	if(stores != uint64_t(pixels) + windows)
		throw std::runtime_error("parallel-work-test did not write exactly once per work item");

	for(uint32_t pixel = 0; pixel < pixels; ++pixel)
		if(owners[pixel] != 1u + pixel % layout.pt_worker_count())
			throw std::runtime_error("Invalid owner for PT pixel " + std::to_string(pixel));

	const uint32_t* window_owners = owners + pixels;
	const uint32_t denoiser_workers = layout.denoiser_worker_count();
	for(uint32_t window = 0; window < windows; ++window)
	{
		const uint32_t owner = window_owners[window];
		if(!owner || owner > denoiser_workers || layout.work({false, owner - 1u}).first != window % denoiser_workers)
			throw std::runtime_error("Invalid owner for denoiser window " + std::to_string(window));
	}
	printf("Parallel work PASS: pixels=%u windows=%u pt_workers=%u denoiser_workers=%u stores=%llu\n",
		pixels, windows, layout.pt_worker_count(), denoiser_workers, static_cast<unsigned long long>(stores));
}

static TRaXKernelArgs initilize_buffers(Units::UnitMainMemoryBase** drams, const Units::UnitCrossbar& xbar, paddr_t& heap_address, const SimulationConfig& sim_config, uint page_size, uint num_tms, uint num_tps, uint num_threads)
{
	std::string scene_name = sim_config.get_string("scene-name");
	std::string datasets_folder = ensure_trailing_slash(sim_config.get_string("dataset-dir"));
	std::string cache_folder = datasets_folder + "cache/";

	TRaXKernelArgs args{};
    const auto workload=sim_config.get_string("workload");

    if(workload=="rr-e-core") {
        RREHost data(sim_config,num_tms*num_tps*num_threads,num_tps,num_threads);
        args.rr=data.args;
        if(heap_address+data.storage_bytes+65536 >= (256ull<<20)) throw std::invalid_argument("RR buffers exceed simulator readback address window");
        args.rr.weights=write_vector(drams,xbar,256,data.weights,heap_address);
        args.rr.features=write_vector(drams,xbar,256,data.features,heap_address);
        args.rr.arena=write_vector(drams,xbar,256,data.arena,heap_address);
        args.rr.scratch=write_vector(drams,xbar,256,data.scratch,heap_address);
        args.rr.surfaces=write_vector(drams,xbar,256,data.surfaces,heap_address);
        args.rr.completed=write_vector(drams,xbar,256,data.completed,heap_address);
        paddr_t address=TRAX_KERNEL_ARGS_ADDRESS;
        write_array(drams,xbar,256,reinterpret_cast<const uint8_t*>(&args),sizeof(args),address);
        return args;
    }

	const bool run_nss = workload == "nss";
	const bool run_serial_nss = workload == "serial-nss";
	const bool run_parallel_nss = workload == "parallel-nss";
	const bool any_nss = run_nss || run_serial_nss || run_parallel_nss;
	const uint64_t nss_readback_limit = 512ull << 20;

	auto upload_nss_to_dram = [&](bool double_output)
	{
		const auto assets = NssV1Host::load_assets(sim_config.get_string("nss-assets-dir"));
		const uint32_t ws_slots = num_tms * num_tps * num_threads;
		auto upload_bytes = [&](const void* src, size_t bytes, size_t align) -> void* {
			return write_array(drams, xbar, align, reinterpret_cast<const uint8_t*>(src), bytes, heap_address);
		};
		auto alloc_zero = [&](size_t bytes, size_t align) -> void* {
			heap_address = align_to(align, heap_address);
			void* ptr = reinterpret_cast<void*>(heap_address);
			// Zero-initialize in chunks via DRAM direct_write
			std::vector<uint8_t> zeros(std::min<size_t>(bytes, 1u << 20), 0);
			size_t rem = bytes;
			paddr_t cur = heap_address;
			while(rem > 0)
			{
				const size_t n = std::min(rem, zeros.size());
				write_array(drams, xbar, 1, zeros.data(), n, cur);
				rem -= n;
			}
			heap_address = cur;
			return ptr;
		};
		NssV1Host::build_args(args.nss, assets, ws_slots, double_output, upload_bytes, alloc_zero);
		if(heap_address > nss_readback_limit)
			throw std::invalid_argument("NSS buffers exceed the 512 MiB simulator readback window");
		printf("NSS v1 Low loaded: %ux%u -> %ux%u (NN %ux%u), heap_end=%.2f MiB\n",
			args.nss.in_w, args.nss.in_h, args.nss.out_w, args.nss.out_h,
			args.nss.pad_w, args.nss.pad_h, double(heap_address) / (1024.0 * 1024.0));
	};

	if(run_nss)
	{
		args.parallel_layout = {num_tms, num_tps, num_threads, ParallelSplit::ByTM, 0u};
		upload_nss_to_dram(false);
		paddr_t address = TRAX_KERNEL_ARGS_ADDRESS;
		write_array(drams, xbar, 256, reinterpret_cast<const uint8_t*>(&args), sizeof(args), address);
		return args;
	}

	const bool role_test = workload == "parallel-role-test";
	const bool work_test = workload == "parallel-work-test";
	const bool parallel = workload == "parallel";
	const int width = sim_config.get_int("framebuffer-width");
	const int height = sim_config.get_int("framebuffer-height");
	if((role_test || work_test || parallel || run_parallel_nss) && (width <= 0 || height <= 0 || uint64_t(width) * height > (256ull << 20) / sizeof(uint32_t)))
		throw std::invalid_argument("Invalid framebuffer dimensions for parallel workload");
	if(parallel && (width % 4 || height % 8))
		throw std::invalid_argument("Parallel PT framebuffer width must be a multiple of 4 and height a multiple of 8");
	args.framebuffer_width = width;
	args.framebuffer_height = height;
	args.framebuffer_size = args.framebuffer_width * args.framebuffer_height;
	heap_address = align_to(page_size, heap_address);
	args.framebuffer = reinterpret_cast<uint32_t*>(heap_address);
	heap_address += args.framebuffer_size * sizeof(uint32_t);
	if(role_test || work_test)
	{
		args.parallel_layout = make_parallel_layout(sim_config, num_tms, num_tps, num_threads);
		if(role_test && args.framebuffer_size < args.parallel_layout.worker_count())
			throw std::invalid_argument("parallel-role-test needs one framebuffer pixel per hardware thread");
		if(work_test)
		{
			sim_config.get_denoiser_config(args);
			heap_address += denoiser_window_count(args) * sizeof(uint32_t);
		}
		if(heap_address > (256ull << 20))
			throw std::invalid_argument("Parallel kernel test output exceeds the readback window");
		paddr_t args_address = TRAX_KERNEL_ARGS_ADDRESS;
		write_array(drams, xbar, 256, reinterpret_cast<const uint8_t*>(&args), sizeof(args), args_address);
		return args;
	}

	args.pregen_rays = sim_config.get_int("pregen-rays");
	uint pregen_bounce = sim_config.get_int("pregen-bounce");
	args.max_bounces = sim_config.get_int("bounces");
	sim_config.get_denoiser_config(args);
	args.serial_frames = static_cast<uint32_t>(sim_config.get_int("serial-frames"));
	args.serial_pt_only = static_cast<uint32_t>(sim_config.get_int("serial-pt-only"));
	args.serial_buffers = static_cast<uint32_t>(sim_config.get_int("serial-buffers"));
	if(parallel || run_parallel_nss)
	{
		args.parallel_layout = make_parallel_layout(sim_config, num_tms, num_tps, num_threads);
		args.parallel_frames = static_cast<uint32_t>(sim_config.get_int("parallel-frames"));
	}
	else if(run_serial_nss)
	{
		args.parallel_layout = {num_tms, num_tps, num_threads, ParallelSplit::ByTM, num_tms};
	}

	args.light_dir = rtm::normalize(rtm::vec3(4.5f, 42.5f, 5.0f));
	args.camera = sim_config.camera;

	rtm::Mesh mesh(datasets_folder + scene_name + ".obj");
	rtm::CWBVH bvh(mesh, (cache_folder + scene_name + ".bvh").c_str(), sim_config.get_int("bvh-preset"), sim_config.get_int("bvh-merging"));

	std::vector<rtm::Ray> rays(args.framebuffer_size);
	if(args.pregen_rays)
	{
		std::string ray_file = scene_name + "-" + std::to_string(args.framebuffer_width) + "-" + std::to_string(pregen_bounce) + ".rays";
	#if USE_HECWBVH_V1
		pregen_rays(&bvh.nodes[0], &bvh.nodes[0].ftb, mesh, args.framebuffer_width, args.framebuffer_height, args.camera, pregen_bounce, rays);
	#else
		pregen_rays(&bvh.nodes[0], &bvh.ftbs[0], mesh, args.framebuffer_width, args.framebuffer_height, args.camera, pregen_bounce, rays);
	#endif
		args.rays = write_vector(drams, xbar, 256, rays, heap_address);
	}

	args.materials = write_vector(drams, xbar, 256, mesh.materials, heap_address);

	args.nodes = write_vector(drams, xbar, 256, bvh.nodes, heap_address);

#if USE_HECWBVH_V1
	args.ftbs = (rtm::FTB*)args.nodes;
#else 
	args.ft_blocks = write_vector(drams, xbar, 256, bvh.ftbs, heap_address);
#endif

	args.vertex_indices = write_vector(drams, xbar, 256, mesh.vertex_indices, heap_address);
	args.normal_indices = write_vector(drams, xbar, 256, mesh.normal_indices, heap_address);
	args.tex_coord_indices = write_vector(drams, xbar, 256, mesh.tex_coord_indices, heap_address);

	args.vertices = write_vector(drams, xbar, 256, mesh.vertices, heap_address);
	args.normals = write_vector(drams, xbar, 256, mesh.normals, heap_address);
	args.tex_coords = write_vector(drams, xbar, 256, mesh.tex_coords, heap_address);

	args.material_indices = write_vector(drams, xbar, 256, mesh.material_indices, heap_address);

	for(uint32_t i = 0; i < mesh.materials.size(); ++i)
	{
		if(!mesh.materials[i].use_am)
			continue;
		Texture2D& tex = mesh.materials[i].albedo_texture;
		Texture2D::Texel* dev_tex = write_array(drams, xbar, 256, tex.texels, tex.width * tex.height, heap_address);
		free(tex.texels);
		tex.texels = dev_tex;
	}

	paddr_t mat_addr = (paddr_t)args.materials;
	args.materials = write_vector(drams, xbar, 256, mesh.materials, mat_addr);

	for(uint32_t i = 0; i < mesh.materials.size(); ++i)
		mesh.materials[i].albedo_texture.texels = nullptr;  // to not free device memory textures

	if(run_serial_nss || run_parallel_nss)
	{
		heap_address = align_to(page_size, heap_address);
		args.parallel_framebuffer_alt = reinterpret_cast<uint32_t*>(heap_address);
		heap_address += uint64_t(args.framebuffer_size) * sizeof(uint32_t);
		upload_nss_to_dram(true);
		size_t temp = TRAX_KERNEL_ARGS_ADDRESS;
		write_array(drams, xbar, 256, (uint8_t*)&args, sizeof(TRaXKernelArgs), temp);
		return args;
	}

	const bool double_buffered = parallel || (workload == "pt" && args.serial_buffers == 2);
	uint64_t den_values = 0;
	if(double_buffered)
	{
		constexpr uint64_t readback_bytes = 256ull << 20;
		const uint64_t den_area = uint64_t(args.den_width) * args.den_height;
		if(den_area > readback_bytes / sizeof(float) / args.den_channels)
			throw std::invalid_argument("Parallel denoiser grid exceeds the readback window");
		den_values = den_area * args.den_channels;
		const uint64_t den_bytes = (3u * den_values + den_weight_count(args.den_channels, args.den_heads)) * sizeof(float);
		const uint64_t pt_alt_bytes = uint64_t(args.framebuffer_size) * sizeof(uint32_t);
		//Allow for the two additional page alignments and the original buffer alignments.
		if(heap_address + den_bytes + pt_alt_bytes + 3u * page_size > readback_bytes)
			throw std::invalid_argument("Parallel frame buffers exceed the readback window");
	}

	//Synthetic denoiser, last so the path tracer's buffers keep their addresses
	std::vector<float> den_tokens, den_weights;
	generate_denoiser_buffers(args, den_tokens, den_weights);
	args.den_tokens = write_vector(drams, xbar, 256, den_tokens, heap_address);
	args.den_weights = write_vector(drams, xbar, 256, den_weights, heap_address);
	if(double_buffered)
	{
		heap_address = align_to(page_size, heap_address);
		args.parallel_framebuffer_alt = reinterpret_cast<uint32_t*>(heap_address);
		heap_address += uint64_t(args.framebuffer_size) * sizeof(uint32_t);
		heap_address = align_to(page_size, heap_address);
		args.parallel_den_output_alt = reinterpret_cast<float*>(heap_address);
		heap_address += den_values * sizeof(float);
	}

	//M2.6c: buffers of the -mma denoiser kernels, after everything else so that no existing buffer moves
	if(args.den_mma)
	{
		std::vector<uint16_t> den_weights_h;
		generate_denoiser_mma_weights(den_weights, den_weights_h);
		args.den_weights_h = write_vector(drams, xbar, 256, den_weights_h, heap_address);
		args.den_zero = write_vector(drams, xbar, 256, std::vector<float>(64 * 32, 0.0f), heap_address);
		heap_address = align_to(256, heap_address);
		args.den_workspace_stride = den_mma_workspace_stride(args.den_channels);
		args.den_workspace = reinterpret_cast<uint8_t*>(heap_address);
		heap_address += denoiser_window_count(args) * args.den_workspace_stride;
		if(heap_address > (256ull << 20))
			throw std::invalid_argument("Denoiser mma buffers exceed the readback window");
	}

	size_t temp = TRAX_KERNEL_ARGS_ADDRESS;
	write_array(drams, xbar, 256, (uint8_t*)&args, sizeof(TRaXKernelArgs), temp);
	return args;
}

static void run_sim_trax(SimulationConfig& sim_config)
{
#if 0 //RTX 4090 ish
	//Compute
	double core_clock = 2235.0e6;
	double dram_clock = 5250.0e6;
	uint64_t stack_size = 512;
	uint num_tms = 128;
	uint num_tps = 128;
	uint max_threads_per_tp = 12; //1536 threads per SM
	uint tm_regfile = 65536;

	//Memory
	uint64_t block_size = CACHE_BLOCK_SIZE;
	uint num_partitions = 12;
	uint partition_stride = 1 << 12;

	//DRAM
	UnitDRAM::Configuration dram_config;
	dram_config.config_path = join_path(sim_config.get_string("config-dir"), "gddr6x_21000_config.yaml");
	dram_config.size = 1ull << 30; //1GB per partition
	dram_config.clock_ratio = dram_clock / core_clock;
	dram_config.latency = 254;

	//L2$
	UnitL2Cache::Configuration l2_config;
	l2_config.level = 2;
	l2_config.block_prefetch = true;
	l2_config.miss_alloc = true;
	l2_config.size = 6 << 20;
	l2_config.associativity = 16;
	l2_config.policy = Units::UnitCacheBase::Policy::LRU;
	l2_config.num_slices = 6;
	l2_config.crossbar_width = l2_config.num_slices;
	l2_config.num_mshr = 256;
	l2_config.num_subentries = 4;
	l2_config.latency = 187;

	UnitL2Cache::PowerConfig l2_power_config;

	Units::UnitCrossbar::Configuration xbar_config;
	xbar_config.num_slices = l2_config.num_slices;
	xbar_config.slice_stride = l2_config.block_size;
	xbar_config.num_partitions = num_partitions;
	xbar_config.partition_stride = partition_stride;

	//L1d$
	UnitL1Cache::Configuration l1d_config;
	l1d_config.level = 1;
	l1d_config.miss_alloc = true;
	l1d_config.size = 128 << 10;
	l1d_config.associativity = 32;
	l1d_config.policy = Units::UnitCacheBase::Policy::LRU;
	l1d_config.num_banks = 8;
	l1d_config.crossbar_width = l1d_config.num_banks;
	l1d_config.num_mshr = 384;       //Accel-Sim: 8 per resident warp, 48 warps per SM
	l1d_config.num_subentries = 48;  //Accel-Sim: one per resident warp
	l1d_config.latency = 39;

	UnitL1Cache::PowerConfig l1d_power_config;

	Units::UnitTexture::Configuration tu_config;

	UnitRTCore::Configuration rtc_config;
	rtc_config.max_rays = 128; //TTU accepts 4 warps of rays before queueing (ttu-bench, measured on AD103 and GA102)
	rtc_config.num_cache_ports = 4;

#elif 0 //RTX 3070 ish
	//Compute
	double core_clock = 1500.0e6;
	uint64_t stack_size = 512;
	uint num_tms = 46;
	uint num_tps = 128;
	uint max_threads_per_tp = 12; //1536 threads per SM
	uint tm_regfile = 65536;

	//Memory
	double dram_clock = 3500.0e6;
	uint num_partitions = 8;
	uint partition_stride = 1 << 12;

	//DRAM
	UnitDRAM::Configuration dram_config;
	dram_config.config_path = join_path(sim_config.get_string("config-dir"), "gddr6_14000_config.yaml");
	dram_config.size = 1ull << 30; //1GB per partition
	dram_config.clock_ratio = dram_clock / core_clock;
	dram_config.latency = 254;

	//L2$
	UnitL2Cache::Configuration l2_config;
	l2_config.level = 2;
	l2_config.miss_alloc = true;
	l2_config.size = 512 << 10;
	l2_config.associativity = 16;
	l2_config.policy = Units::UnitCacheBase::Policy::LRU;
	l2_config.num_slices = 4;
	l2_config.crossbar_width = l2_config.num_slices;
	l2_config.num_mshr = 192;
	l2_config.num_subentries = 4;
	l2_config.latency = 187;

	UnitL2Cache::PowerConfig l2_power_config;

	Units::UnitCrossbar::Configuration xbar_config;
	xbar_config.num_slices = l2_config.num_slices;
	xbar_config.slice_stride = l2_config.block_size;
	xbar_config.num_partitions = num_partitions;
	xbar_config.partition_stride = partition_stride;

	//L1d$
	UnitL1Cache::Configuration l1d_config;
	l1d_config.level = 1;
	l1d_config.miss_alloc = true;
	l1d_config.size = 128 << 10;
	l1d_config.associativity = 32;
	l1d_config.policy = Units::UnitCacheBase::Policy::FIFO;
	l1d_config.num_banks = 4;
	l1d_config.crossbar_width = l1d_config.num_banks;
	l1d_config.num_mshr = 384;
	l1d_config.num_subentries = 48;
	l1d_config.latency = 39;

	UnitL1Cache::PowerConfig l1d_power_config;

	UnitRTCore::Configuration rtc_config;
	rtc_config.max_rays = 128;
	rtc_config.num_cache_ports = 4;

#elif 1 //Turing spec
#if 1 //RTX 2080
	double core_clock = 1515.0e6;
	uint max_threads_per_tp = 16; //1024 threads per SM; also the UnitTP 4-bit thread id limit
	uint tm_regfile = 65536;
	uint num_tps = 64;
	uint num_tms = 46;
	uint64_t stack_size = 1024;

	double dram_clock = 3500.0e6;
	uint num_partitions = 8;
	uint partition_stride = 1 << 12;
#else //RTX 2060
	double core_clock = 1365.0e6;
	uint max_threads_per_tp = 16;
	uint tm_regfile = 65536;
	uint num_tps = 64;
	uint num_tms = 30;
	uint64_t stack_size = 512;

	double dram_clock = 3500.0e6;
	uint num_partitions = 6;
	uint partition_stride = 1 << 12;
#endif

	//DRAM
	UnitDRAM::Configuration dram_config;
	dram_config.config_path = join_path(sim_config.get_string("config-dir"), "gddr6_14000_config.yaml");
	dram_config.size = 1ull << 30; //1GB
	dram_config.clock_ratio = dram_clock / core_clock;
	dram_config.latency = 92;

	//L2$
	UnitL2Cache::Configuration l2_config;
	l2_config.level = 2;
	l2_config.miss_alloc = true;
	l2_config.size = 512 << 10;
	l2_config.associativity = 16;
	l2_config.num_slices = 4;
	l2_config.crossbar_width = l2_config.num_slices;
	l2_config.num_mshr = 192;
	l2_config.num_subentries = 4;
	l2_config.latency = 160;

	UnitL2Cache::PowerConfig l2_power_config;

	Units::UnitCrossbar::Configuration xbar_config;
	xbar_config.num_slices = l2_config.num_slices;
	xbar_config.slice_stride = l2_config.block_size;
	xbar_config.num_partitions = num_partitions;
	xbar_config.partition_stride = partition_stride;

	//L1d$
	UnitL1Cache::Configuration l1d_config;
	l1d_config.level = 1;
	l1d_config.miss_alloc = true;
	l1d_config.size = 64 << 10;
	l1d_config.associativity = 32;
	l1d_config.num_banks = 16;
	l1d_config.crossbar_width = l1d_config.num_banks;
	l1d_config.num_mshr = 256;
	l1d_config.num_subentries = 16;
	l1d_config.latency = 20;

	UnitL1Cache::PowerConfig l1d_power_config;

	Units::UnitTexture::Configuration tu_config;

	UnitRTCore::Configuration rtc_config;
	rtc_config.max_rays = 64;
	rtc_config.num_cache_ports = 4;
#else //TRaX 1.0
	double core_clock = 1000.0e6;
	uint max_threads_per_tp = 1;
	uint tm_regfile = 32 * 128; //128x32 RF per TP
	uint num_tps = 32;
	uint num_tms = 32;
	uint num_rays = 32;
	uint64_t stack_size = 4096;

	double dram_clock = 2000.0e6;
	uint num_partitions = 4;
	uint partition_stride = 1 << 12;

	//DRAM
	UnitDRAM::Configuration dram_config;
	dram_config.config_path = join_path(sim_config.get_string("config-dir"), "gddr6_pch_config.yaml");
	dram_config.size = 1ull << 30; //1GB
	dram_config.clock_ratio = dram_clock / core_clock;
	dram_config.latency = 1;
	//dram_config.latency = 56;

	//L2$
	UnitL2Cache::Configuration l2_config;
	l2_config.level = 2;
	l2_config.miss_alloc = false;
	l2_config.size = 256 << 10;
	l2_config.associativity = 16;
	l2_config.num_slices = 1;
	l2_config.crossbar_width = l2_config.num_slices;
	l2_config.num_mshr = 1;
	l2_config.num_subentries = 1;
	l2_config.latency = 10;

	UnitL2Cache::PowerConfig l2_power_config;

	Units::UnitCrossbar::Configuration xbar_config;
	xbar_config.num_slices = l2_config.num_slices;
	xbar_config.slice_stride = l2_config.block_size;
	xbar_config.num_partitions = num_partitions;
	xbar_config.partition_stride = partition_stride;

	//L1d$
	UnitL1Cache::Configuration l1d_config;
	l1d_config.level = 1;
	l1d_config.miss_alloc = false;
	l1d_config.size = 32 << 10;
	l1d_config.associativity = 4;
	l1d_config.num_banks = 8;
	l1d_config.crossbar_width = l1d_config.num_banks;
	l1d_config.num_mshr = 256;
	l1d_config.num_subentries = 16;
	l1d_config.latency = 1;

	UnitL1Cache::PowerConfig l1d_power_config;
#endif

	const int stack_override = sim_config.get_int("stack-size");
	const int thread_limit = sim_config.get_int("max-threads");
	if(stack_override < 0 || (stack_override & (stack_override - 1)) || stack_override > (1 << 20) ||
		thread_limit < 0 || thread_limit > 16)
		throw std::invalid_argument("stack-size must be zero or a power of two up to 1048576, max-threads must be 0 through 16");
	if(stack_override) stack_size = stack_override;
	if(thread_limit) max_threads_per_tp = std::min(max_threads_per_tp, static_cast<uint>(thread_limit));

	const auto workload = sim_config.get_string("workload");
	const bool run_rr = workload == "rr-e-core";
	const bool run_nss = workload == "nss";
	const bool run_serial_nss = workload == "serial-nss";
	const bool run_parallel_nss = workload == "parallel-nss";
	const bool any_nss = run_nss || run_serial_nss || run_parallel_nss;
	const bool run_role_test = workload == "parallel-role-test";
	const bool run_work_test = workload == "parallel-work-test";
	const bool run_parallel_test = run_role_test || run_work_test;
	const bool run_parallel = workload == "parallel";
	if(run_parallel)
	{
		//den_window keeps keys, gain, a projection and both QK/V outputs on the stack.
		const uint64_t channels = sim_config.get_int("den-channels");
		const uint64_t scratch_bytes = (129u * channels + 2u * 96u * 32u) * sizeof(float) + 4096u;
		if(scratch_bytes > (1u << 20)) throw std::invalid_argument("Parallel denoiser exceeds maximum stack size");
		const uint64_t required_stack = std::max<uint64_t>(65536u, std::bit_ceil(scratch_bytes));
		if(!stack_override) stack_size = required_stack;
		else if(stack_size < required_stack)
			throw std::invalid_argument("Parallel denoiser needs --stack-size of at least " + std::to_string(required_stack));
	}
    if(run_rr){
        int tms=sim_config.get_int("rr-sim-tms"),tps=sim_config.get_int("rr-sim-tps");
        if(tms<0||tms>int(num_tms)||tps<0||tps>int(num_tps)||(tps && tps%16))throw std::invalid_argument("RR debug topology requires tms within preset and tps a multiple of 16 within preset");
        if(tms)num_tms=uint32_t(tms);if(tps)num_tps=uint32_t(tps);
    }

	ELF elf(sim_config.get_string("kernel-path"));

	ISA::RISCV::InstructionTypeNameDatabase::get_instance()[ISA::RISCV::InstrType::CUSTOM0] = "FCHTHRD";
	ISA::RISCV::InstructionTypeNameDatabase::get_instance()[ISA::RISCV::InstrType::CUSTOM1] = "BOXISECT";
	ISA::RISCV::InstructionTypeNameDatabase::get_instance()[ISA::RISCV::InstrType::CUSTOM2] = "TRIISECT";
	ISA::RISCV::InstructionTypeNameDatabase::get_instance()[ISA::RISCV::InstrType::CUSTOM3] = "SAMPLE2D";
	ISA::RISCV::InstructionTypeNameDatabase::get_instance()[ISA::RISCV::InstrType::CUSTOM4] = "THRDID";
	ISA::RISCV::InstructionTypeNameDatabase::get_instance()[ISA::RISCV::InstrType::CUSTOM5] = "BARRIER";
	ISA::RISCV::InstructionTypeNameDatabase::get_instance()[ISA::RISCV::InstrType::CUSTOM6] = "MARKWORK";
	ISA::RISCV::InstructionTypeNameDatabase::get_instance()[ISA::RISCV::InstrType::CUSTOM7] = "TRACERAY";
	ISA::RISCV::InstructionTypeNameDatabase::get_instance()[ISA::RISCV::InstrType::CUSTOM8] = "MMA";
	ISA::RISCV::isa[ISA::RISCV::CUSTOM_OPCODE0] = ISA::RISCV::TRaX::custom0;

	uint num_sfus = static_cast<uint>(ISA::RISCV::InstrType::NUM_TYPES) * num_tms;

	Simulator simulator;
	std::vector<Units::UnitTP*> tps;
	std::vector<Units::UnitSFU*> sfus;
	std::vector<Units::UnitThreadScheduler*> thread_schedulers;
	std::vector<UnitRTCore*> rtcs;
	std::vector<Units::UnitTexture*> tus;
	std::vector<Units::UnitMMA*> mmas;
	std::vector<UnitL1Cache*> l1ds;
	std::vector<std::vector<Units::UnitBase*>> unit_tables; unit_tables.reserve(num_tms);
	std::vector<std::vector<Units::UnitSFU*>> sfu_lists; sfu_lists.reserve(num_tms);
	std::vector<std::vector<Units::UnitMemoryBase*>> mem_lists; mem_lists.reserve(num_tms);

	//construct memory partitions
	std::vector<UnitDRAM*> drams;
	std::vector<UnitL2Cache*> l2s;
	dram_config.num_ports = l2_config.num_slices;
	l2_config.num_ports = l2_config.num_slices;
	for(uint i = 0; i < num_partitions; ++i)
	{
		drams.push_back(_new UnitDRAM(dram_config));
		simulator.register_unit(drams.back());

		l2_config.mem_higher_port = 0;
		l2_config.mem_highers = {drams.back()};
		l2s.push_back(_new UnitL2Cache(l2_config));
		simulator.register_unit(l2s.back());
		simulator.new_unit_group();

		xbar_config.mem_highers.push_back(l2s.back());
	}

	xbar_config.num_clients = num_tms;
	Units::UnitCrossbar xbar(xbar_config);
	simulator.register_unit(&xbar);
	simulator.new_unit_group();

	const uint64_t readback_bytes = any_nss ? (512ull << 20) : (256ull << 20);
	std::vector<uint8_t> vec_mem;
	vec_mem.resize(readback_bytes);

    const paddr_t elf_end = elf.load(vec_mem.data());
    paddr_t heap_address = elf_end;
    const paddr_t requested_heap = static_cast<paddr_t>(sim_config.get_int("heap-base"));
    if(requested_heap)
    {
        if(requested_heap < elf_end || requested_heap % partition_stride || requested_heap >= (256ull << 20))
            throw std::invalid_argument("heap-base must be partition-aligned, after the ELF, and below the readback limit");
        heap_address = requested_heap;
    }
    printf("Workload heap base: %llu; ELF end: %llu\n",
        (unsigned long long)heap_address, (unsigned long long)elf_end);

	//Registers per thread: counted from the kernel's executable sections unless --pt-regs overrides it
	uint regs_per_thread = sim_config.get_int("pt-regs");
	if(regs_per_thread == 0)
	{
		ISA::RISCV::RegisterUsage usage;
		for(const auto& section : elf.section_header->arr)
		{
			if(section.sh_type != ELF::SectionHeader::ArrayElement::SH_TYPE::SHT_PROGBITS || !(section.sh_flags.u64 & 0x4)) continue; //SHF_EXECINSTR
			ISA::RISCV::RegisterUsage s = ISA::RISCV::scan_register_usage((const uint32_t*)(vec_mem.data() + section.sh_addr.u64), section.sh_size.u64 / 4);
			usage.int_regs |= s.int_regs;
			usage.float_regs |= s.float_regs;
		}
		regs_per_thread = usage.count();
		printf("Kernel registers: %u (%u int, %u float)\n", regs_per_thread, std::popcount(usage.int_regs), std::popcount(usage.float_regs));
	}
    if(regs_per_thread == 0)
        throw std::invalid_argument("Kernel has no counted registers; use a valid executable or positive --pt-regs");
	uint num_threads = std::min(max_threads_per_tp, tm_regfile / regs_per_thread / num_tps);
	if(num_threads == 0)
	{
		printf("Error: %u registers per thread does not fit one thread per TP in a %u-register TM with %u TPs\n", regs_per_thread, tm_regfile, num_tps);
		exit(1);
	}
	printf("Occupancy: %u threads per TP, %u regs/thread, %.0f%% of the TM register file\n",
		num_threads, regs_per_thread, 100.0 * num_threads * num_tps * regs_per_thread / tm_regfile);
	for(uint addr = 0; addr < elf_end; addr += partition_stride)
		drams[xbar.get_partition(addr)]->direct_write(vec_mem.data() + addr, partition_stride, xbar.strip_partition_bits(addr));

	TRaXKernelArgs kernel_args = initilize_buffers((Units::UnitMainMemoryBase**)drams.data(), xbar, heap_address, sim_config, partition_stride, num_tms, num_tps, num_threads);
	heap_address = align_to(partition_stride, heap_address);

	for(uint64_t addr = 0; addr < readback_bytes; addr += partition_stride)
		drams[xbar.get_partition(addr)]->direct_read(vec_mem.data() + addr, partition_stride, xbar.strip_partition_bits(addr));

	//bool warm_l2 = false;
	//if(warm_l2)
	//{
	//	paddr_t start = (paddr_t)kernel_args.nodes & ~(1 - partition_stride);
	//	paddr_t end = start + l2_config.size * num_partitions;
	//	for(paddr_t block_addr = end - l2_config.block_size; block_addr >= start; block_addr -= l2_config.block_size)
	//		l2s[xbar.get_partition(block_addr)]->direct_write(xbar.strip_partition_bits(block_addr), device_mem + block_addr);
	//}

	//bool deserialize_l2 = false, serialize_l2 = !deserialize_l2;
	//if(deserialize_l2)
	//	for(uint i = 0; i < num_partitions; ++i)
	//		serialize_l2 = !l2s[i]->deserialize("l2-p" + std::to_string(i) + ".bin", *drams[i]);

	Units::UnitAtomicRegfile atomic_regs(num_tms);
	simulator.register_unit(&atomic_regs);
	simulator.new_unit_group();

	l1d_config.num_ports = num_tps;
	l1d_config.mem_highers = {&xbar};
#if TRAX_USE_RT_CORE
	l1d_config.num_ports += num_tps;
	l1d_config.crossbar_width *= 2;
	if(sim_config.get_int("max-rays") > 0) rtc_config.max_rays = sim_config.get_int("max-rays");
	printf("RT core rays: %u per TM\n", rtc_config.max_rays);
#endif

	Units::UnitMMA::Configuration mma_config;
	mma_config.num_clients = num_tps;
	if(sim_config.get_int("mma-latency") < 1) throw std::invalid_argument("mma-latency must be at least 1");
	mma_config.latency = sim_config.get_int("mma-latency");
	mma_config.max_m = sim_config.get_int("mma-max-m");
	mma_config.max_n = sim_config.get_int("mma-max-n");
	mma_config.max_k = sim_config.get_int("mma-max-k");
	if(sim_config.get_int("mma-macs-per-cycle") < 1) throw std::invalid_argument("mma-macs-per-cycle must be at least 1");
	mma_config.macs_per_cycle = sim_config.get_int("mma-macs-per-cycle");
	mma_config.write_ack = sim_config.get_int("mma-write-ack") != 0;
	if(sim_config.get_int("mma-engines") < 1 || sim_config.get_int("mma-engines") > 255) throw std::invalid_argument("mma-engines must be in [1, 255]");
	mma_config.engines = sim_config.get_int("mma-engines");
	//The matrix unit reads and writes through the last L1 port. TPs use ports [0, num_tps), the texture unit
	//num_tps + 1 and the RT core num_tps + i * (num_tps / banks); make sure it collides with none of them.
	mma_config.cache_port = l1d_config.num_ports - 1;
	if(mma_config.cache_port < num_tps || mma_config.cache_port == num_tps + 1)
		throw std::runtime_error("No free L1 port for the matrix unit");
#if TRAX_USE_RT_CORE
	for(uint i = 0; i < rtc_config.num_cache_ports; ++i)
		if(mma_config.cache_port == num_tps + i * (num_tps / l1d_config.num_banks))
			throw std::runtime_error("The matrix unit's L1 port collides with the RT core");
#endif

	//M2.7 TM scratchpad (docs/m2-scratchpad.md): one per TM, ports [0, num_tps) for its TPs and num_tps for the matrix unit.
	Units::UnitScratchpad::Configuration scratch_config;
	scratch_config.num_ports = num_tps + 1;
	if(sim_config.get_int("scratch-bytes") < int(Scratchpad::BYTES) || sim_config.get_int("scratch-bytes") % 32)
		throw std::invalid_argument("scratch-bytes must be a multiple of 32 and at least " + std::to_string(Scratchpad::BYTES));
	scratch_config.bytes = uint64_t(sim_config.get_int("scratch-bytes"));
	if(sim_config.get_int("scratch-latency") < 1 || sim_config.get_int("scratch-banks") < 1)
		throw std::invalid_argument("scratch-latency and scratch-banks must be at least 1");
	scratch_config.latency = sim_config.get_int("scratch-latency");
	scratch_config.banks = sim_config.get_int("scratch-banks");
	std::vector<Units::UnitScratchpad*> scratchpads;

	for(uint tm_index = 0; tm_index < num_tms; ++tm_index)
	{
		std::vector<Units::UnitBase*> unit_table((uint)ISA::RISCV::InstrType::NUM_TYPES, nullptr);
		std::vector<Units::UnitMemoryBase*> mem_list;
		std::vector<Units::UnitSFU*> sfu_list;

		l1d_config.mem_higher_port = tm_index;
		l1ds.push_back(new UnitL1Cache(l1d_config));
		simulator.register_unit(l1ds.back());
		mem_list.push_back(l1ds.back());
		unit_table[(uint)ISA::RISCV::InstrType::LOAD] = l1ds.back();
		unit_table[(uint)ISA::RISCV::InstrType::STORE] = l1ds.back();

		const uint pt_tms = run_parallel_nss ? kernel_args.parallel_layout.pt_units : num_tms;
		const uint8_t tm_store_group = (run_parallel_nss && tm_index >= pt_tms) ? 1u : 0u;
		const uint tm_group_tms = run_parallel_nss ? (tm_store_group ? (num_tms - pt_tms) : pt_tms) : num_tms;

		thread_schedulers.push_back(_new  Units::UnitThreadScheduler(num_tps, num_threads, num_tms, tm_index, &atomic_regs, 32, tm_group_tms, tm_store_group));
		simulator.register_unit(thread_schedulers.back());
		mem_list.push_back(thread_schedulers.back());
		unit_table[(uint)ISA::RISCV::InstrType::CUSTOM0] = thread_schedulers.back();
		unit_table[(uint)ISA::RISCV::InstrType::CUSTOM5] = thread_schedulers.back();

		//sfu_list.push_back(_new Units::UnitSFU(num_tps_per_tm, 2, 1, num_tps_per_tm));
		//simulator.register_unit(sfu_list.back());
		//unit_table[(uint)ISA::RISCV::InstrType::FADD] = sfu_list.back();
		//unit_table[(uint)ISA::RISCV::InstrType::FMUL] = sfu_list.back();
		//unit_table[(uint)ISA::RISCV::InstrType::FFMAD] = sfu_list.back();

		sfu_list.push_back(_new Units::UnitSFU(num_tps / 8, 1, 1, num_tps));
		simulator.register_unit(sfu_list.back());
		unit_table[(uint)ISA::RISCV::InstrType::IMUL] = sfu_list.back();
		unit_table[(uint)ISA::RISCV::InstrType::IDIV] = sfu_list.back();

		sfu_list.push_back(_new Units::UnitSFU(num_tps / 16, 6, 1, num_tps));
		simulator.register_unit(sfu_list.back());
		unit_table[(uint)ISA::RISCV::InstrType::FDIV] = sfu_list.back();
		unit_table[(uint)ISA::RISCV::InstrType::FSQRT] = sfu_list.back();

	#if TRAX_USE_HARDWARE_INTERSECTORS
		sfu_list.push_back(_new Units::UnitSFU(2, 3, 1, num_tps_per_tm));
		simulator.register_unit(sfu_list.back());
		unit_table[(uint)ISA::RISCV::InstrType::CUSTOM1] = sfu_list.back();

		sfu_list.push_back(_new Units::UnitSFU(1, 22, 8, num_tps_per_tm));
		simulator.register_unit(sfu_list.back());
		unit_table[(uint)ISA::RISCV::InstrType::CUSTOM2] = sfu_list.back();
	#endif

		for(auto& sfu : sfu_list)
			sfus.push_back(sfu);

		//l1s_config.mem_higher_port = tm_index * 2 + 1;
		//l1ss.push_back(new Units::UnitStreamCache(l1s_config));
		//simulator.register_unit(l1ss.back());

		tu_config.num_clients = num_tps;
		tu_config.cache = l1ds.back();
		tu_config.cache_port = num_tps + 1;
		tu_config.cheat_mem = vec_mem.data();

		tus.push_back(_new  Units::UnitTexture(tu_config));
		simulator.register_unit(tus.back());
		mem_list.push_back(tus.back());
		unit_table[(uint)ISA::RISCV::InstrType::CUSTOM3] = tus.back();

		//M2 matrix unit (memory to memory): reads A, Bt, C and writes D through its own L1 port. It issues
		//nothing while no mma is in flight, so kernels without mma should see no timing change.
		mma_config.cache = l1ds.back();
		mma_config.store_group = tm_store_group;
		mmas.push_back(_new Units::UnitMMA(mma_config));
		simulator.register_unit(mmas.back());
		mem_list.push_back(mmas.back());
		unit_table[(uint)ISA::RISCV::InstrType::CUSTOM8] = mmas.back();

		//M2.7b: the TM scratchpad. TPs reach it by address (UnitTP), not through the unit table; it is in mem_list so
		//the TPs collect its returns. It serves nothing until a kernel touches the window, so timing is unchanged otherwise.
		scratchpads.push_back(_new Units::UnitScratchpad(scratch_config));
		simulator.register_unit(scratchpads.back());
		mem_list.push_back(scratchpads.back());

	#if TRAX_USE_RT_CORE
		if(!run_rr && !run_nss && !run_parallel_test)
		{
			rtc_config.num_clients = num_tps;
			rtc_config.node_base_addr = (paddr_t)kernel_args.nodes;
			rtc_config.tri_base_addr = (paddr_t)kernel_args.ft_blocks;
			rtc_config.cache = l1ds.back();
			rtc_config.cache_port = num_tps;
			rtc_config.cache_port_stride = num_tps / l1d_config.num_banks;

			rtcs.push_back(_new  UnitRTCore(rtc_config));
			simulator.register_unit(rtcs.back());
			mem_list.push_back(rtcs.back());
			unit_table[(uint)ISA::RISCV::InstrType::CUSTOM7] = rtcs.back();
		}
	#endif

		unit_tables.emplace_back(unit_table);
		sfu_lists.emplace_back(sfu_list);
		mem_lists.emplace_back(mem_list);

		Units::UnitTP::Configuration tp_config;
		tp_config.tm_index = tm_index;
		tp_config.stack_size = run_rr ? 4096 : stack_size;
		tp_config.cheat_memory = vec_mem.data();
		tp_config.unique_mems = &mem_lists.back();
		tp_config.unique_sfus = &sfu_lists.back();
		tp_config.num_threads = num_threads;
		tp_config.mma_descriptor_check = sim_config.get_int("mma-descriptor-check") != 0;
		tp_config.mma_store_fence = sim_config.get_int("mma-store-fence") != 0;
		tp_config.store_group = tm_store_group;
		tp_config.scratchpad = scratchpads.back();
		tp_config.scratch_bytes = scratch_config.bytes;
		for(uint tp_index = 0; tp_index < num_tps; ++tp_index)
		{
			tp_config.tp_index = tp_index;
			tp_config.unit_table = &unit_tables.back();
			tps.push_back(new Units::TRaX::UnitTP(tp_config));
			simulator.register_unit(tps.back());
		}

		simulator.new_unit_group();
	}

	printf("Starting TRaX\n");
	for(auto& tp : tps)
		tp->set_entry_point(elf.elf_header->e_entry.u64);

	//master logs
	UnitDRAM::Log dram_log;
	UnitL2Cache::Log l2_log;
	UnitL1Cache::Log l1d_log;
	Units::UnitTP::Log tp_log;

	UnitRTCore::Log rtc_log;
	Units::UnitTexture::Log tu_log;

	uint delta = sim_config.get_int("logging-interval");
	float delta_s = delta / core_clock;
	float delta_ns = delta_s * 1e9;
	float delta_dram_cycles = delta_s * dram_clock;
	float peak_dram_bandwidth = dram_clock / core_clock * num_partitions * 4 * 32 / 8;
	float peak_l2_bandwidth = num_partitions * l2_config.num_slices * MemoryRequest::MAX_SIZE;
	float peak_l1d_bandwidth = num_tms * l1d_config.num_banks * MemoryRequest::MAX_SIZE;

	//peak_dram_bandwidth = 32 * core_clock * num_partitions;
	//peak_l2_bandwidth = 32 * num_tms / 2;

	//M2.6b: memory that TPs write and the matrix unit reads (UnitTP store fence). The framebuffer only for mma-fence-test.
	if(kernel_args.den_workspace) //M2.6c: TPs write each window's FP16 keys here and the matrix unit reads them
		simulator.mma_ordered_ranges.emplace_back((uint64_t)kernel_args.den_workspace,
			(uint64_t)kernel_args.den_workspace + denoiser_window_count(kernel_args) * kernel_args.den_workspace_stride);
	if(kernel_args.nss.enabled && kernel_args.nss.mma_workspace)
		simulator.mma_ordered_ranges.emplace_back((uint64_t)kernel_args.nss.mma_workspace,
			(uint64_t)kernel_args.nss.mma_workspace + uint64_t(kernel_args.nss.mma_workspace_slots) * NssV1::WS_STRIDE);
	if(run_parallel_nss)
		simulator.track_parallel_issue = true;
	if(sim_config.get_int("mma-ordered-framebuffer"))
		simulator.mma_ordered_ranges.emplace_back((uint64_t)kernel_args.framebuffer, (uint64_t)kernel_args.framebuffer + uint64_t(kernel_args.framebuffer_size) * sizeof(uint32_t));

    uint32_t rr_boundaries=0; uint64_t rr_maintenance=0;
    if(run_rr) {
        const auto&a=kernel_args.rr;
        uint64_t scalar_values=0;
        for(uint32_t i=a.first_stage;i<a.first_stage+a.stages;++i)
            scalar_values=std::max(scalar_values,uint64_t(RRE::workspace(a.stage[i].channels,a.stage[i].next_channels))*RRE::windows(a,i));
        simulator.rr_scalar_uncached_ranges.emplace_back((uint64_t)a.scratch,(uint64_t)a.scratch+4*scalar_values);
        simulator.barrier_observer=[&](uint32_t generation)->cycles_t {
            if(generation>(kernel_args.rr.numeric_probe?1u:2*kernel_args.rr.stages+(kernel_args.rr.reset_output && kernel_args.rr.first_stage+kernel_args.rr.stages==11 && !kernel_args.rr.window_limit)))throw std::runtime_error("unexpected RR stage boundary");
            ++rr_boundaries;const auto&r=kernel_args.rr;uint64_t cost=0;
            auto invalidate=[&](paddr_t begin,uint64_t bytes){
                for(auto*cache:l1ds)cache->invalidate_range(begin,bytes);
                for(paddr_t addr=begin;addr<begin+bytes;){uint64_t n=std::min<uint64_t>(begin+bytes-addr,partition_stride-addr%partition_stride);
                    l2s[xbar.get_partition(addr)]->invalidate_range(xbar.strip_partition_bits(addr),n);addr+=n;}
                cost+=(bytes+(begin%CACHE_SECTOR_SIZE)+CACHE_SECTOR_SIZE-1)/CACHE_SECTOR_SIZE;
            };
            invalidate((paddr_t)r.arena,70ull*r.padded_width*r.padded_height);
            invalidate((paddr_t)r.surfaces,58ull*r.surface_stride);
            rr_maintenance+=cost;return cost;
        };
    }

	struct CacheCounts
	{
		uint64_t hits{}, half_misses{}, misses{}, uncached{};
	};
	struct WorkloadCounters
	{
		cycles_t cycle{};
		UnitDRAM::Log dram{};
		CacheCounts l1{}, l2{};
		uint64_t rays{};
	};
	const auto read_workload_counters = [&]()
	{
		//The interval logger moves unit counters to the master logs. Both are needed for a boundary snapshot.
		const auto cumulative = [](auto total, const auto& units)
		{
			for(const auto* unit : units) total.accumulate(unit->log);
			return total;
		};
		const auto cache_counts = [](const Units::UnitCache::Log& master, const auto& units)
		{
			CacheCounts total{master.hits, master.half_misses, master.misses, master.uncached_requests};
			for(const auto* unit : units)
			{
				total.hits += unit->log.hits;
				total.half_misses += unit->log.half_misses;
				total.misses += unit->log.misses;
				total.uncached += unit->log.uncached_requests;
			}
			return total;
		};
		return WorkloadCounters{simulator.current_cycle, cumulative(dram_log, drams),
			cache_counts(l1d_log, l1ds), cache_counts(l2_log, l2s), cumulative(rtc_log, rtcs).rays};
	};
	const auto append_workload_traffic = [core_clock](std::ostringstream& row,
		const WorkloadCounters& now, const WorkloadCounters& before)
	{
		const auto read_bytes = now.dram.bytes_read - before.dram.bytes_read;
		const auto write_bytes = now.dram.bytes_written - before.dram.bytes_written;
		const auto elapsed = now.cycle - before.cycle;
		const double bytes_to_gbps = elapsed > 0 ? core_clock / (1e9 * elapsed) : 0.0;
		row << " dram_loads=" << now.dram.loads - before.dram.loads
			<< " dram_read_bytes=" << read_bytes << " dram_write_bytes=" << write_bytes
			<< " dram_read_gbps=" << read_bytes * bytes_to_gbps << " dram_write_gbps=" << write_bytes * bytes_to_gbps;
		const auto append_cache = [&](const char* prefix, const CacheCounts& current, const CacheCounts& previous)
		{
			const auto hits = current.hits - previous.hits;
			const auto half_misses = current.half_misses - previous.half_misses;
			const auto misses = current.misses - previous.misses;
			const auto total = hits + half_misses + misses;
			row << " " << prefix << "_hits=" << hits << " " << prefix << "_half_misses=" << half_misses
				<< " " << prefix << "_misses=" << misses
                << " " << prefix << "_uncached=" << current.uncached - previous.uncached
                << " " << prefix << "_hit_rate=";
			if(total) row << double(hits) / total;
			else row << "NA";
		};
		append_cache("l1", now.l1, before.l1);
		append_cache("l2", now.l2, before.l2);
	};

    const bool metrics_enabled = sim_config.get_int("m1-metrics") != 0;
    M1Metrics::Ledger metric_ledger;
    const auto metric_counts = [&](const WorkloadCounters& now) -> M1Metrics::Counts
    {
        const auto issue = simulator.parallel_issue_cycles;
        return {now.cycle, now.rays, now.dram.loads, now.dram.stores,
            now.dram.bytes_read, now.dram.bytes_written,
            now.l1.hits, now.l1.half_misses, now.l1.misses, now.l1.uncached,
            now.l2.hits, now.l2.half_misses, now.l2.misses, now.l2.uncached,
            issue.pt, issue.denoiser, issue.overlap};
    };

    //Verify which output slot actually receives stores. Counting only total DRAM
    //writes would miss a stale ELF that still writes slot A on every frame.
    struct OutputStores
    {
        uint64_t begin;
        std::vector<std::atomic_uint32_t> words;
        OutputStores(uint64_t address, size_t count) : begin(address), words(count)
        { for(auto& word : words) word.store(0, std::memory_order_relaxed); }
    };
    std::vector<OutputStores> mixed_outputs;
    std::atomic_bool invalid_output_store{false};
    const bool check_mixed_outputs = sim_config.get_int("serial-stats") || run_parallel;
    const uint32_t mutable_buffers = run_parallel ? 2u : kernel_args.serial_buffers;
    if(check_mixed_outputs)
    {
        const size_t values = size_t(kernel_args.den_width) * kernel_args.den_height * kernel_args.den_channels;
        mixed_outputs.reserve(2 * mutable_buffers);
        for(uint32_t slot = 0; slot < mutable_buffers; ++slot)
        {
            mixed_outputs.emplace_back((uint64_t)m1_framebuffer(kernel_args, slot, mutable_buffers), kernel_args.framebuffer_size);
            mixed_outputs.emplace_back((uint64_t)m1_denoiser_output(kernel_args, slot, mutable_buffers), values);
        }
        simulator.global_store_observer = [&](uint64_t address, uint32_t size)
        {
            for(auto& output : mixed_outputs)
                if(address >= output.begin && address - output.begin < output.words.size() * 4ull)
                {
                    if(size != 4 || (address - output.begin) % 4)
                        invalid_output_store.store(true, std::memory_order_relaxed);
                    else output.words[(address - output.begin) / 4].fetch_add(1, std::memory_order_relaxed);
                    return;
                }
        };
    }
    const auto verify_output_stores = [&](int pt_slot, int den_slot)
    {
        if(invalid_output_store.exchange(false))
            throw std::runtime_error("Mixed output store size/alignment mismatch");
        for(size_t range = 0; range < mixed_outputs.size(); ++range)
        {
            const int expected_slot = range % 2 == 0 ? pt_slot : den_slot;
            const uint32_t expected = int(range / 2) == expected_slot ? 1u : 0u;
            for(auto& word : mixed_outputs[range].words)
                if(word.exchange(0, std::memory_order_relaxed) != expected)
                    throw std::runtime_error("Mixed output coverage/slot mismatch");
        }
    };
    const auto snapshot_name = [](const char* kind, uint32_t frame)
    { return std::string(kind) + "-frame-" + std::to_string(frame) + ".bin"; };
    const std::filesystem::path snapshot_dir(sim_config.get_string("m1-snapshot-dir"));
    if(!snapshot_dir.empty()) std::filesystem::create_directories(snapshot_dir);
    const auto output_hash = [&](uint64_t address, size_t bytes, const std::string& filename)
    {
        std::vector<uint8_t> data(bytes);
        for(size_t at = 0; at < bytes;)
        {
            const auto addr = address + at;
            const size_t count = std::min<size_t>(bytes - at, partition_stride - addr % partition_stride);
            drams[xbar.get_partition(addr)]->direct_read(data.data() + at, count, xbar.strip_partition_bits(addr));
            at += count;
        }
        if(!snapshot_dir.empty())
        {
            std::ofstream out(snapshot_dir / filename, std::ios::binary);
            if(!out || !out.write(reinterpret_cast<const char*>(data.data()), data.size()))
                throw std::runtime_error("Cannot write M1 raw snapshot");
        }
        uint64_t hash = 1469598103934665603ull;
        for(const auto byte : data) { hash ^= byte; hash *= 1099511628211ull; }
        return hash;
    };

    if(check_mixed_outputs)
    {
        const size_t values = size_t(kernel_args.den_width) * kernel_args.den_height * kernel_args.den_channels;
        const uint64_t input_hash = output_hash((uint64_t)kernel_args.den_tokens, values * 4, "input.bin");
        const uint64_t weights_hash = output_hash((uint64_t)kernel_args.den_weights,
            size_t(kernel_args.den_passes) * den_weight_count(kernel_args.den_channels, kernel_args.den_heads) * 4, "weights.bin");
        std::ostringstream metadata;
        metadata << "{\"schema_version\":1,\"mode\":\""
                 << (run_parallel ? sim_config.get_string("parallel-split") : "serial") << "\""
                 << ",\"frames\":" << (run_parallel ? kernel_args.parallel_frames : kernel_args.serial_frames)
                 << ",\"buffer_count\":" << mutable_buffers
                 << ",\"pt_width\":" << kernel_args.framebuffer_width << ",\"pt_height\":" << kernel_args.framebuffer_height
                 << ",\"bounces\":" << kernel_args.max_bounces
                 << ",\"den_width\":" << kernel_args.den_width << ",\"den_height\":" << kernel_args.den_height
                 << ",\"den_channels\":" << kernel_args.den_channels << ",\"den_heads\":" << kernel_args.den_heads
                 << ",\"den_passes\":" << kernel_args.den_passes
                 << ",\"num_tms\":" << num_tms << ",\"tps_per_tm\":" << num_tps << ",\"threads_per_tp\":" << num_threads
                 << ",\"core_clock_hz\":" << uint64_t(core_clock) << ",\"dram_clock_hz\":" << uint64_t(dram_clock)
                 << ",\"l1_bytes_per_tm\":" << l1d_config.size << ",\"l2_bytes\":" << l2_config.size * num_partitions
                 << ",\"stack_bytes_per_thread\":" << stack_size
                 << ",\"requested_heap_base\":" << sim_config.get_int("heap-base") << ",\"elf_end\":" << elf_end
                 << ",\"heap_end\":" << heap_address
                 << ",\"framebuffer0_address\":" << (uint64_t)m1_framebuffer(kernel_args, 0, mutable_buffers)
                 << ",\"framebuffer1_address\":" << (uint64_t)m1_framebuffer(kernel_args, 1, mutable_buffers)
                 << ",\"denoiser0_address\":" << (uint64_t)m1_denoiser_output(kernel_args, 0, mutable_buffers)
                 << ",\"denoiser1_address\":" << (uint64_t)m1_denoiser_output(kernel_args, 1, mutable_buffers)
                 << ",\"input_address\":" << (uint64_t)kernel_args.den_tokens << ",\"weights_address\":" << (uint64_t)kernel_args.den_weights
                 << ",\"input_hash\":" << input_hash << ",\"weights_hash\":" << weights_hash
                 << ",\"pt_workers\":" << (run_parallel ? kernel_args.parallel_layout.pt_worker_count() : num_tms * num_tps * num_threads)
                 << ",\"denoiser_workers\":" << (run_parallel ? kernel_args.parallel_layout.denoiser_worker_count() : num_tms * num_tps * num_threads)
                 << '}';
        std::cout << "M1 workload: " << metadata.str() << '\n';
        if(!snapshot_dir.empty())
        {
            std::ofstream out(snapshot_dir / "layout.json");
            if(!out || !(out << metadata.str() << '\n')) throw std::runtime_error("Cannot write M1 layout snapshot");
        }
    }

	const bool serial_stats = sim_config.get_int("serial-stats") != 0;
	uint32_t serial_boundaries = 0;
	if(serial_stats)
	{
		simulator.barrier_observer = [&, previous = WorkloadCounters{}](uint32_t generation) mutable -> cycles_t
		{
			if(generation != serial_boundaries + 1 || generation > 2u * kernel_args.serial_frames)
				throw std::runtime_error("Unexpected barrier generation in serial run");
			const auto now = read_workload_counters();

			const bool pt_phase = generation % 2 != 0;
			const bool pt_only = kernel_args.serial_pt_only != 0;
			const bool den_phase = !pt_phase && !pt_only;
			const auto* phase = pt_phase ? "pt" : den_phase ? "denoiser" : "idle";
			const uint64_t pixels = pt_phase ? kernel_args.framebuffer_size : 0;
			const uint64_t windows = den_phase ? uint64_t(kernel_args.den_width / 8) * (kernel_args.den_height / 8) : 0;
			const uint64_t stores = now.dram.stores - previous.dram.stores;
			const uint64_t write_bytes = now.dram.bytes_written - previous.dram.bytes_written;
			const uint64_t expected_stores = pixels + windows * 64 * kernel_args.den_channels;
			if(stores != expected_stores || write_bytes != expected_stores * sizeof(float))
				throw std::runtime_error(std::string("Unexpected DRAM write count in serial ") + phase +
					" phase: expected " + std::to_string(expected_stores) + ", observed " + std::to_string(stores));

            const uint32_t frame = (generation - 1u) / 2u;
            const uint32_t slot = m1_frame_slot(frame, kernel_args.serial_buffers);
            verify_output_stores(pt_phase ? int(slot) : -1, den_phase ? int(slot) : -1);
            const uint64_t address = pt_phase
                ? (uint64_t)m1_framebuffer(kernel_args, frame, kernel_args.serial_buffers)
                : (uint64_t)m1_denoiser_output(kernel_args, frame, kernel_args.serial_buffers);
            const size_t output_bytes = pt_phase ? size_t(kernel_args.framebuffer_size) * 4
                : den_phase ? size_t(kernel_args.den_width) * kernel_args.den_height * kernel_args.den_channels * 4 : 0;

			std::ostringstream row;
			row << "Serial phase: mode=" << (pt_only ? "pt-only" : "mixed")
				<< " frame=" << (generation - 1) / 2 << " phase=" << phase
				<< " start_cycle=" << previous.cycle << " end_cycle=" << now.cycle << " cycles=" << now.cycle - previous.cycle
				<< " pixels=" << pixels << " windows=" << windows << " rt_rays=" << now.rays - previous.rays
				<< " dram_stores=" << stores
                << " buffer_count=" << kernel_args.serial_buffers << " buffer_slot=" << slot
                << " coverage_verified=1 output_address=" << address
                << " output_hash=" << (output_bytes ? output_hash(address, output_bytes, snapshot_name(pt_phase ? "pt" : "den", frame)) : 0);
			append_workload_traffic(row, now, previous);
			std::cout << row.str() << '\n';

            if(metrics_enabled) metric_ledger.record(phase, frame, metric_counts(now));
			previous = now;
			++serial_boundaries;
			return 0; //No modeled time for host-side statistics.
		};
	}

	uint32_t parallel_rounds = 0;
	if(run_parallel)
	{
		simulator.track_parallel_issue = true;
		simulator.barrier_observer = [&, previous = WorkloadCounters{},
			previous_issue = Simulator::ParallelIssueCycles{}](uint32_t generation) mutable -> cycles_t
		{
			if(generation != parallel_rounds + 1 || generation > kernel_args.parallel_frames + 1u)
				throw std::runtime_error("Unexpected barrier generation in parallel run");
			const uint32_t round = generation - 1u;
			const int pt_frame = round < kernel_args.parallel_frames ? int(round) : -1;
			const int den_frame = round > 0 ? int(round - 1u) : -1;
			const uint64_t pixels = pt_frame >= 0 ? kernel_args.framebuffer_size : 0;
			const uint64_t windows = den_frame >= 0 ? denoiser_window_count(kernel_args) : 0;
			const auto now = read_workload_counters();
			const uint64_t stores = now.dram.stores - previous.dram.stores;
			const uint64_t expected_stores = pixels + windows * 64u * kernel_args.den_channels;
			if(stores != expected_stores || now.dram.bytes_written - previous.dram.bytes_written != expected_stores * sizeof(float))
				throw std::runtime_error("Unexpected DRAM write count in parallel round " + std::to_string(round));

            const int pt_slot = pt_frame < 0 ? -1 : pt_frame % 2;
            const int den_slot = den_frame < 0 ? -1 : den_frame % 2;
            verify_output_stores(pt_slot, den_slot);
            const uint64_t pt_address = pt_frame < 0 ? 0 : (uint64_t)m1_framebuffer(kernel_args, pt_frame, 2);
            const uint64_t den_address = den_frame < 0 ? 0 : (uint64_t)m1_denoiser_output(kernel_args, den_frame, 2);
            const uint64_t pt_hash = pt_frame < 0 ? 0 : output_hash(pt_address, size_t(kernel_args.framebuffer_size) * 4, snapshot_name("pt", pt_frame));
            const uint64_t den_hash = den_frame < 0 ? 0 : output_hash(den_address,
                size_t(kernel_args.den_width) * kernel_args.den_height * kernel_args.den_channels * 4, snapshot_name("den", den_frame));

			const auto issue = simulator.parallel_issue_cycles;
			const auto pt_issue = issue.pt - previous_issue.pt;
			const auto denoiser_issue = issue.denoiser - previous_issue.denoiser;
			const auto overlap_issue = issue.overlap - previous_issue.overlap;
			if((pixels != 0) != (pt_issue != 0) || (windows != 0) != (denoiser_issue != 0))
				throw std::runtime_error("Unexpected work markers in parallel round " + std::to_string(round));

			std::ostringstream row;
			row << "Parallel round: round=" << round << " pt_frame=" << pt_frame << " den_frame=" << den_frame
				<< " pt_slot=" << (pt_frame < 0 ? -1 : pt_frame % 2) << " den_slot=" << (den_frame < 0 ? -1 : den_frame % 2)
				<< " pixels=" << pixels << " windows=" << windows << " stores=" << stores
				<< " start_cycle=" << previous.cycle << " end_cycle=" << now.cycle << " cycles=" << now.cycle - previous.cycle
				<< " pt_issue_cycles=" << pt_issue << " denoiser_issue_cycles=" << denoiser_issue
				<< " overlap_issue_cycles=" << overlap_issue << " rt_rays=" << now.rays - previous.rays
                << " buffer_count=2 coverage_verified=1 pt_output_address=" << pt_address
                << " den_output_address=" << den_address << " pt_output_hash=" << pt_hash << " den_output_hash=" << den_hash;
			append_workload_traffic(row, now, previous);
			std::cout << row.str() << '\n';

            if(metrics_enabled) metric_ledger.record("parallel", round, metric_counts(now));
			previous = now;
			previous_issue = issue;
			++parallel_rounds;
			return 0;
		};
	}

	auto start = std::chrono::high_resolution_clock::now();
	simulator.execute(delta, [&]() -> void
	{
		UnitDRAM::Log dram_delta_log = delta_log(dram_log, drams);
		UnitL2Cache::Log l2_delta_log = delta_log(l2_log, l2s);
		UnitL1Cache::Log l1d_delta_log = delta_log(l1d_log, l1ds);
		UnitRTCore::Log rtc_delta_log = delta_log(rtc_log, rtcs);
		Units::UnitTexture::Log tu_delta_log = delta_log(tu_log, tus);

		double simulation_time = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::high_resolution_clock::now() - start).count() / 1000.0;

		printf("                            \n");
		printf("Cycle: %lld                 \n", simulator.current_cycle);
		printf("Threads Launched: %d        \n", atomic_regs.iregs[0]);
		if(any_nss)
		{
			uint64_t mma_reqs = 0;
			for(const auto* m : mmas) mma_reqs += m->log.requests;
			printf("NSS Barriers: global=%u group=%u | MMA reqs: %llu\n",
				atomic_regs.iregs[2], atomic_regs.iregs[4], (unsigned long long)mma_reqs);
		}
		printf("Simulation rate: %.2f KHz\n", simulator.current_cycle / simulation_time / 1000.0);
		printf("                            \n");
		printf("DRAM Read: %8.1f GB/s  (%.2f%%)\n", (float)dram_delta_log.bytes_read / delta_ns, 100.0f * dram_delta_log.bytes_read / delta / peak_dram_bandwidth);
		printf(" L2$ Read: %8.1f B/clk (%.2f%%)\n", (float)l2_delta_log.bytes_read / delta, 100.0f * l2_delta_log.bytes_read / delta / peak_l2_bandwidth);
		printf("L1d$ Read: %8.1f B/clk (%.2f%%)\n", (float)l1d_delta_log.bytes_read / delta, 100.0 * l1d_delta_log.bytes_read / delta / peak_l1d_bandwidth);
		printf("                            \n");
		printf(" L2$ Hit/Half/Miss: %3.1f%%/%3.1f%%/%3.1f%%\n", 100.0 * l2_delta_log.hits / l2_delta_log.get_total(), 100.0 * l2_delta_log.half_misses / l2_delta_log.get_total(), 100.0 * l2_delta_log.misses / l2_delta_log.get_total());
		printf("L1d$ Hit/Half/Miss: %3.1f%%/%3.1f%%/%3.1f%%\n", 100.0 * l1d_delta_log.hits / l1d_delta_log.get_total(), 100.0 * l1d_delta_log.half_misses / l1d_delta_log.get_total(), 100.0 * l1d_delta_log.misses / l1d_delta_log.get_total());
		printf("                            \n");
		printf(" L2$ Stalls: %0.2f%%\n", 100.0 * l2_delta_log.mshr_stalls / num_partitions / l2_config.num_slices / l2_config.num_banks / delta);
		printf("L1d$ Stalls: %0.2f%%\n", 100.0 * l1d_delta_log.mshr_stalls / num_tms / l1d_config.num_banks / delta);
		printf("                            \n");
		printf("L2$  Occ: %0.2f%%\n", 100.0 * l2_delta_log.get_total() / num_partitions / l2_config.num_slices / l2_config.num_banks / delta);
		printf("L1d$ Occ: %0.2f%%\n", 100.0 * l1d_delta_log.get_total() / num_tms / l1d_config.num_banks / delta);
		printf("                            \n");
		
		tu_delta_log.print(delta, tus.size());
		
		if(!rtcs.empty())
		{
			printf("MRays/s: %.0f\n\n", rtc_delta_log.rays / delta_ns * 1000.0);
			rtc_delta_log.print(rtcs.size());
		}
	});

	auto stop = std::chrono::high_resolution_clock::now();
	if(serial_stats && serial_boundaries != 2u * kernel_args.serial_frames)
		throw std::runtime_error("Serial statistics require the riscv/serial ELF and two barriers per frame");
	if(run_parallel && parallel_rounds != kernel_args.parallel_frames + 1u)
		throw std::runtime_error("Parallel workload requires the riscv/parallel ELF and frames + 1 rounds");

	for(uint64_t addr = 0; addr < readback_bytes; addr += partition_stride)
		drams[xbar.get_partition(addr)]->direct_read(vec_mem.data() + addr, partition_stride, xbar.strip_partition_bits(addr));

	if(run_role_test)
		validate_parallel_roles(kernel_args.parallel_layout, reinterpret_cast<const uint32_t*>(
			vec_mem.data() + reinterpret_cast<uintptr_t>(kernel_args.framebuffer)));

	//if(serialize_l2)
	//	for(uint i = 0; i < num_partitions; ++i)
	//		l2s[i]->serialize("l2-p" + std::to_string(i) + ".bin");

    const auto final_m1_counts = metrics_enabled ? metric_counts(read_workload_counters()) : M1Metrics::Counts{};
	cycles_t frame_cycles = simulator.current_cycle;
	double frame_time = frame_cycles / core_clock;
	double frame_time_ns = frame_time * 1e9;
	double simulation_time = std::chrono::duration_cast<std::chrono::milliseconds>(stop - start).count() / 1000.0;

	tp_log.print_profile(vec_mem.data());

	float total_power = 0.0f;
	for(auto& dram : drams)
	{
		dram->print_stats(4, frame_cycles);
		total_power += dram->total_power();
	}
	print_header("DRAM");
	delta_log(dram_log, drams);
	if(run_work_test)
		validate_parallel_work(kernel_args, reinterpret_cast<const uint32_t*>(
			vec_mem.data() + reinterpret_cast<uintptr_t>(kernel_args.framebuffer)), dram_log.stores);
	printf("DRAM Read: %.1f GB/s (%.2f%%)\n", (float)dram_log.bytes_read / frame_time_ns, 100.0f * dram_log.bytes_read / frame_cycles / peak_dram_bandwidth);
	dram_log.print(frame_cycles);

	print_header("L2$");
	delta_log(l2_log, l2s);
	printf(" L2$ Read: %.1f B/clk (%.2f%%)\n", (float)l2_log.bytes_read / frame_cycles, 100.0f * l2_log.bytes_read / frame_cycles / peak_l2_bandwidth);
	l2_log.print(frame_cycles);
	total_power += l2_log.print_power(l2_power_config, frame_time);

	print_header("L1d$");
	delta_log(l1d_log, l1ds);
	printf("L1d$ Read: %.1f B/clk (%.2f%%)\n", (float)l1d_log.bytes_read / frame_cycles, 100.0 * l1d_log.bytes_read / frame_cycles / peak_l1d_bandwidth);
	l1d_log.print(frame_cycles);
	total_power += l1d_log.print_power(l1d_power_config, frame_time);

	print_header("Texture Unit");
	delta_log(tu_log, tus);
	tu_log.print(frame_cycles, tus.size());

	print_header("TP");
	delta_log(tp_log, tps);
	tp_log.print(tps.size());

	if(!rtcs.empty())
	{
		print_header("RT Core");
		delta_log(rtc_log, rtcs);
		rtc_log.print(rtcs.size());
	}

	{
		uint64_t barriers = 0, wait_cycles = 0;
		for(auto* scheduler : thread_schedulers)
		{
			barriers += scheduler->log.barriers;
			wait_cycles += scheduler->log.barrier_wait_cycles;
		}
		if(barriers > 0)
		{
			print_header("Thread Scheduler");
			printf("Barriers: %llu\n", (unsigned long long)(barriers / thread_schedulers.size()));
			printf("Barrier wait cycles: %.0f (per barrier, first local arrival to release, averaged over TMs)\n", (double)wait_cycles / barriers);
		}
	}

	{
		Units::UnitMMA::Log mma_log;
		for(auto* mma : mmas) mma_log.accumulate(mma->log);
		if(mma_log.requests > 0)
		{
			print_header("MMA Unit");
			printf("MMA requests: %llu\n", (unsigned long long)mma_log.requests);
			printf("MMA statuses: ok %llu, bad-shape %llu, bad-stride %llu, bad-alias %llu, too-large %llu, bad-address %llu\n",
				(unsigned long long)mma_log.statuses[0], (unsigned long long)mma_log.statuses[1], (unsigned long long)mma_log.statuses[2],
				(unsigned long long)mma_log.statuses[3], (unsigned long long)mma_log.statuses[4], (unsigned long long)mma_log.statuses[5]);
			printf("MMA traffic: sector loads %llu, stores %llu (%llu bytes), multiply-adds %llu\n",
				(unsigned long long)mma_log.sector_loads, (unsigned long long)mma_log.sector_stores, (unsigned long long)mma_log.store_bytes, (unsigned long long)mma_log.macs);
			printf("MMA engine cycles (summed over TMs): fetch %llu, compute %llu, store %llu, ack wait %llu\n",
				(unsigned long long)mma_log.fetch_cycles, (unsigned long long)mma_log.compute_cycles, (unsigned long long)mma_log.store_cycles, (unsigned long long)mma_log.ack_cycles);
			printf("MMA engines: %u per TM, busy engine-cycles %llu, at most %llu busy in one TM\n", mma_config.engines,
				(unsigned long long)mma_log.busy_engine_cycles, (unsigned long long)mma_log.max_busy_engines);
			//TP side: issue slots lost by mma waiting for descriptor registers, and by instructions waiting for an
			//mma's status register (mma_wait). Both count only cycles in which the TP picked that thread.
			printf("MMA descriptor-register stall cycles: %llu\n", (unsigned long long)tp_log.mma_descriptor_stalls);
			printf("MMA status wait stall cycles: %llu\n", (unsigned long long)tp_log._data_stall_counters[(uint)ISA::RISCV::InstrType::CUSTOM8]);
			printf("MMA ordered stores: %llu, store-fence stall cycles: %llu\n",
				(unsigned long long)tp_log.mma_ordered_stores, (unsigned long long)tp_log.mma_store_fence_stalls);
		}
	}

	{
		Units::UnitScratchpad::Log scratch_log;
		for(auto* scratchpad : scratchpads) scratch_log.accumulate(scratchpad->log);
		if(scratch_log.loads + scratch_log.stores > 0)
		{
			print_header("Scratchpad");
			printf("Scratchpad: %llu bytes per TM, latency %u, %u banks\n", (unsigned long long)scratch_config.bytes, scratch_config.latency, scratch_config.banks);
			printf("Scratchpad requests: loads %llu (%llu bytes), stores %llu (%llu bytes)\n",
				(unsigned long long)scratch_log.loads, (unsigned long long)scratch_log.bytes_read,
				(unsigned long long)scratch_log.stores, (unsigned long long)scratch_log.bytes_written);
			printf("Scratchpad bank conflicts: %llu, busy cycles (summed over TMs): %llu\n",
				(unsigned long long)scratch_log.bank_conflicts, (unsigned long long)scratch_log.busy_cycles);
			printf("Scratchpad TP accesses: loads %llu, stores %llu\n", (unsigned long long)tp_log.scratch_loads, (unsigned long long)tp_log.scratch_stores);
		}
	}

    if(metrics_enabled)
    {
        std::ostringstream json;
        const auto mode = run_parallel ? sim_config.get_string("parallel-split") : "serial";
        metric_ledger.write_json(json, mode.c_str(), run_parallel, core_clock, final_m1_counts);
        std::cout << "M1 metrics: " << json.str() << '\n';
        if(!snapshot_dir.empty())
        {
            std::ofstream out(snapshot_dir / "metrics.json");
            if(!out || !(out << json.str() << '\n')) throw std::runtime_error("Cannot write M1 metrics");
        }
    }

    bool rr_ok = true;
    if(run_rr) {
        RREHost reference(sim_config,num_tms*num_tps*num_threads,num_tps,num_threads);
        auto actual=kernel_args.rr;
        actual.arena=reinterpret_cast<uint8_t*>(vec_mem.data()+(uintptr_t)actual.arena);
        actual.surfaces=reinterpret_cast<uint16_t*>(vec_mem.data()+(uintptr_t)actual.surfaces);
        actual.completed=reinterpret_cast<uint32_t*>(vec_mem.data()+(uintptr_t)actual.completed);
        reference.run();
        bool exact=std::equal(reference.arena.begin(),reference.arena.end(),actual.arena);
        if(!exact){unsigned shown=0;for(size_t i=0;i<reference.arena.size() && shown<8;++i)if(reference.arena[i]!=actual.arena[i]){std::cout<<"RR mismatch byte "<<i<<" expected="<<unsigned(reference.arena[i])<<" actual="<<unsigned(actual.arena[i])<<"\n";++shown;}}
        rr_ok=exact && reference.validate(actual) && rr_boundaries==(actual.numeric_probe?1u:2*actual.stages+(actual.reset_output && actual.first_stage+actual.stages==11 && !actual.window_limit));
        reference.report(std::cout,actual,frame_cycles,exact?"native-match":"native-mismatch");
        std::cout<<"RR native token reference: "<<(exact?"PASS":"FAIL")<<"; boundaries="<<rr_boundaries<<"; maintenance="<<rr_maintenance<<"\n";
        if(!sim_config.get_string("rr-output").empty()){
            std::ofstream out(sim_config.get_string("rr-output"));if(!out)throw std::runtime_error("cannot write RR report");reference.report(out,actual,frame_cycles,exact?"native-match":"native-mismatch");
        }
    }

	float total_energy = total_power * frame_time;

	print_header("Performance Summary");
	printf("Cycles: %lld\n", simulator.current_cycle);
	printf("Clock rate: %.0f MHz\n", core_clock / 1'000'000.0);
	printf("Frame time: %.3g ms\n", frame_time * 1000.0);
	if(!rtcs.empty()) printf("MRays/s: %.0f\n", rtc_log.rays / frame_time / 1'000'000.0);
	else if(!run_rr && !run_parallel_test) printf("MRays/s: %.0f\n", kernel_args.framebuffer_size / frame_time / 1'000'000.0);

	print_header("Power Summary");
	printf("Energy: %.2f mJ\n", total_power * frame_time * 1000.0);
	printf("Power: %.2f W\n", total_power);
	if(!rtcs.empty()) printf("MRays/J: %.2f\n", rtc_log.rays / total_energy / 1'000'000.0);
	else if(!run_rr && !run_parallel_test) printf("MRays/J: %.2f\n", kernel_args.framebuffer_size / total_energy / 1'000'000.0);

	print_header("Simulation Summary");
	printf("Simulation rate: %.2f KHz\n", simulator.current_cycle / simulation_time / 1000.0);
	printf("Simulation time: %.0f s\n", simulation_time);
	printf("MSIPS: %.2f\n", simulator.current_cycle * tps.size() / simulation_time / 1'000'000.0);

	if(run_parallel_nss)
	{
		print_header("Parallel NSS Issue");
		printf("PT issue cycles: %lld\n", (long long)simulator.parallel_issue_cycles.pt);
		printf("NSS issue cycles: %lld\n", (long long)simulator.parallel_issue_cycles.denoiser);
		printf("Overlap issue cycles: %lld\n", (long long)simulator.parallel_issue_cycles.overlap);
	}

	if(!run_rr && !run_nss)
	{
		stbi_flip_vertically_on_write(true);
        const auto* last_pt = (run_parallel || run_parallel_nss)
            ? m1_framebuffer(kernel_args, kernel_args.parallel_frames - 1u, 2)
            : (serial_stats || run_serial_nss)
                ? m1_framebuffer(kernel_args, kernel_args.serial_frames - 1u, run_serial_nss ? 2u : kernel_args.serial_buffers)
                : kernel_args.framebuffer;
		const auto* framebuffer = vec_mem.data() + reinterpret_cast<uintptr_t>(last_pt);
		stbi_write_png("arches-out.png", (int)kernel_args.framebuffer_width, (int)kernel_args.framebuffer_height, 4, framebuffer, 0);
		if(run_work_test)
			stbi_write_png("parallel-windows-out.png", (int)(kernel_args.den_width / 8), (int)(kernel_args.den_height / 8),
				4, framebuffer + size_t(kernel_args.framebuffer_size) * sizeof(uint32_t), 0);
	}
	if(any_nss)
	{
		const uint32_t last_nss_slot = run_nss ? 0u
			: run_serial_nss ? ((kernel_args.serial_frames - 1u) & 1u)
			                 : ((kernel_args.parallel_frames - 1u) & 1u);
		const auto* out_rgb16 = reinterpret_cast<const uint16_t*>(
			vec_mem.data() + reinterpret_cast<uintptr_t>(kernel_args.nss.out_colour[last_nss_slot]));
		const auto rgba = NssV1Host::linear_fp16_to_srgb_rgba8(
			out_rgb16, kernel_args.nss.out_w, kernel_args.nss.out_h, kernel_args.nss.exposure);
		stbi_flip_vertically_on_write(false);
		const auto out_png = sim_config.get_string("nss-output");
		stbi_write_png(out_png.c_str(), int(kernel_args.nss.out_w), int(kernel_args.nss.out_h), 4, rgba.data(), 0);
		printf("Wrote NSS output: %s (%ux%u)\n", out_png.c_str(), kernel_args.nss.out_w, kernel_args.nss.out_h);
		const auto dump_dir = sim_config.get_string("nss-dump-dir");
		if(!dump_dir.empty())
		{
			std::filesystem::create_directories(dump_dir);
			std::filesystem::path dp(dump_dir);
			const auto* in_t = reinterpret_cast<const uint16_t*>(vec_mem.data() + reinterpret_cast<uintptr_t>(kernel_args.nss.input_tensor));
			const auto& kL = kernel_args.nss.layers[NssV1::KPN_LAYER];
			const auto& tL = kernel_args.nss.layers[NssV1::TEMPORAL_LAYER];
			const auto* k_ptr = reinterpret_cast<const uint16_t*>(vec_mem.data() + reinterpret_cast<uintptr_t>(kL.out));
			const auto* t_ptr = reinterpret_cast<const uint16_t*>(vec_mem.data() + reinterpret_cast<uintptr_t>(tL.out));
			NssV1Host::dump_fp16_as_f32(dp / "input_tensor.f32", in_t, size_t(kernel_args.nss.pad_h) * kernel_args.nss.pad_w * 12u);
			NssV1Host::dump_fp16_as_f32(dp / "kpn_params.f32", k_ptr, size_t(kL.out_h) * kL.out_w * kL.cout);
			NssV1Host::dump_fp16_as_f32(dp / "temporal_params.f32", t_ptr, size_t(tL.out_h) * tL.out_w * tL.cout);
			NssV1Host::dump_fp16_as_f32(dp / "out_colour_linear.f32", out_rgb16, size_t(kernel_args.nss.out_h) * kernel_args.nss.out_w * 3u);
		}
	}

	for(auto& tp : tps) delete tp;
	for(auto& sfu : sfus) delete sfu;
	for(auto& l1d : l1ds) delete l1d;
	for(auto& thread_scheduler : thread_schedulers) delete thread_scheduler;
	for(auto& rtc : rtcs) delete rtc;
	for(auto& mma : mmas) delete mma;
	for(auto& scratchpad : scratchpads) delete scratchpad;
	for(auto& l2 : l2s) delete l2;
	for(auto& dram : drams) delete dram;
	if(!rr_ok) throw std::runtime_error("workload validation failed");
}}}

int main(int argc, char* argv[])
{
	Arches::set_full_exe_name(argv[0]);
	Arches::SimulationConfig sim_config;
	sim_config.set_param("config-dir", Arches::get_default_config_dir());
	sim_config.set_param("kernel-path", Arches::get_default_kernel_path());
	sim_config.parse(argc, argv);

    try
    {
        const auto workload = sim_config.get_string("workload");
        if(workload != "pt" && sim_config.get_string("kernel-path") == Arches::get_default_kernel_path())
        {
            auto path = std::filesystem::path(ARCHES_DEFAULT_KERNEL_PATH).parent_path() / workload;
            if(!std::filesystem::exists(path))
                throw std::invalid_argument("build the requested src/trax-kernel/riscv ELF or pass --kernel-path");
            sim_config.set_param("kernel-path", path.generic_string());
        }
        Arches::TRaX::run_sim_trax(sim_config);
    }
    catch(const std::exception& e)
    {
        fprintf(stderr, "Error: %s\n", e.what());
        return 1;
    }
	return 0;
}
