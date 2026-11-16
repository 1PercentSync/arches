#include "stdafx.hpp"

#include "shared-utils.hpp"
#include "units/trax/unit-tp.hpp"
#include "units/trax/unit-rt-core.hpp"
#include "trax-kernel/include.hpp"
#include "trax-kernel/intersect.hpp"
#include "units/unit-texture.hpp"
#include "synthetic-denoiser-host.hpp"
#include "rr-e-host.hpp"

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
    InstructionInfo(0x5, "denbarrier", InstrType::CUSTOM5, Encoding::U, RegFile::INT, MEM_REQ_DECL
    {
        MemoryRequest req;
        req.type=MemoryRequest::Type::BARRIER; req.size=sizeof(uint32_t);
        req.dst.push(DstReg(instr.rd,RegType::UINT32).u9,9);
        req.vaddr=Units::UnitThreadScheduler::GROUP_ADDRESS;
        return req;
    }),
};

const static InstructionInfo isa_custom0_funct3[8] =
{
	InstructionInfo(0x0, META_DECL{return isa_custom0_000_imm[instr.u.imm_31_12 >> 3]; }),
	InstructionInfo(0x1, IMPL_NONE),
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

static TRaXKernelArgs initilize_buffers(Units::UnitMainMemoryBase** drams, const Units::UnitCrossbar& xbar, paddr_t& heap_address, const SimulationConfig& sim_config, uint page_size, uint num_tms, uint num_tps, uint num_threads)
{
	std::string scene_name = sim_config.get_string("scene-name");
	std::string datasets_folder = ensure_trailing_slash(sim_config.get_string("dataset-dir"));
	std::string cache_folder = datasets_folder + "cache/";

	TRaXKernelArgs args{};
    const auto workload=sim_config.get_string("workload");

    if(workload=="rr-e-core") {
        RREHost data(sim_config,num_tms*num_tps*num_threads,num_tps,num_threads);
        args.workload=4;args.frames=1;args.rr=data.args;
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

    if(workload != "pt")
    {
        args.workload=workload=="parallel" ? 3 : workload=="serial" ? 2 : 1;
        args.frames=sim_config.get_int("frames");
        args.serial_buffers=sim_config.get_int("serial-buffers");
        if(args.workload==3) args.parallel=make_parallel_layout(sim_config,num_tms,num_tps,num_threads);
        const uint32_t workers=args.workload==3 ? args.parallel.den_workers : num_tms*num_tps*num_threads;
        DenoiserHost data(sim_config,workers,num_tps,num_threads);
        auto upload=[&](bool share) {
            if(heap_address+data.storage_bytes+4096 >= (256ull<<20))
                throw std::invalid_argument("denoiser exceeds simulator readback address window");
            auto a=data.args;
            a.input=share ? args.denoiser.input : write_vector(drams,xbar,256,data.input,heap_address)+DenoiserHost::guard;
            a.mixing_weights=share ? args.denoiser.mixing_weights : write_vector(drams,xbar,256,data.mixing,heap_address)+DenoiserHost::guard;
            a.channel_weights=share ? args.denoiser.channel_weights : write_vector(drams,xbar,256,data.weights,heap_address)+DenoiserHost::guard;
            a.intermediate=write_vector(drams,xbar,256,data.intermediate,heap_address)+DenoiserHost::guard;
            a.output=write_vector(drams,xbar,256,data.output,heap_address)+DenoiserHost::guard;
            a.completed=write_vector(drams,xbar,256,data.completed,heap_address)+DenoiserHost::guard;
            return a;
        };
        args.denoiser=upload(false);
        if(args.workload==3 || args.serial_buffers==2) args.denoiser_other=upload(true);
        if(args.workload==1)
        {
            paddr_t address=TRAX_KERNEL_ARGS_ADDRESS;
            write_array(drams,xbar,256,reinterpret_cast<const uint8_t*>(&args),sizeof(args),address);
            return args;
        }
    }
    if(heap_address + 4ull * sim_config.get_int("framebuffer-width") * sim_config.get_int("framebuffer-height") >= (256ull << 20))
        throw std::invalid_argument("framebuffer exceeds simulator readback window");
	args.framebuffer_width = sim_config.get_int("framebuffer-width");
	args.framebuffer_height = sim_config.get_int("framebuffer-height");
	args.framebuffer_size = args.framebuffer_width * args.framebuffer_height;
	heap_address = align_to(page_size, heap_address);
	args.framebuffer = reinterpret_cast<uint32_t*>(heap_address);
	heap_address += args.framebuffer_size * sizeof(uint32_t);
    if(args.workload==3 || (args.workload==2 && args.serial_buffers==2))
    {
        heap_address=align_to(page_size,heap_address);
        args.framebuffer_other=reinterpret_cast<uint32_t*>(heap_address);
        heap_address+=args.framebuffer_size*sizeof(uint32_t);
    }

	args.pregen_rays = sim_config.get_int("pregen-rays");
	uint pregen_bounce = sim_config.get_int("pregen-bounce");
	args.max_bounces = sim_config.get_int("bounces");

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

    if(heap_address >= (256ull << 20)) throw std::invalid_argument("scene exceeds simulator readback window");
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
	uint num_threads = 12;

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
	l1d_config.num_mshr = 512;
	l1d_config.num_subentries = 16;
	l1d_config.latency = 39;

	UnitL1Cache::PowerConfig l1d_power_config;

	UnitRTCore::Configuration rtc_config;
	rtc_config.max_rays = 64;
	rtc_config.num_cache_ports = 4;

#elif 0 //RTX 3070 ish
	//Compute
	double core_clock = 1500.0e6;
	uint64_t stack_size = 512;
	uint num_tms = 46;
	uint num_tps = 128;
	uint num_threads = 12;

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
	uint num_threads = 8;
	uint num_tps = 64;
	uint num_tms = 46;
	uint64_t stack_size = 1024;

	double dram_clock = 3500.0e6;
	uint num_partitions = 8;
	uint partition_stride = 1 << 12;
#else //RTX 2060
	double core_clock = 1365.0e6;
	uint num_threads = 1;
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
	uint num_threads = 1;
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

	ELF elf(sim_config.get_string("kernel-path"));

	ISA::RISCV::InstructionTypeNameDatabase::get_instance()[ISA::RISCV::InstrType::CUSTOM0] = "FCHTHRD";
	ISA::RISCV::InstructionTypeNameDatabase::get_instance()[ISA::RISCV::InstrType::CUSTOM1] = "BOXISECT";
	ISA::RISCV::InstructionTypeNameDatabase::get_instance()[ISA::RISCV::InstrType::CUSTOM2] = "TRIISECT";
	ISA::RISCV::InstructionTypeNameDatabase::get_instance()[ISA::RISCV::InstrType::CUSTOM3] = "SAMPLE2D";
	ISA::RISCV::InstructionTypeNameDatabase::get_instance()[ISA::RISCV::InstrType::CUSTOM4] = "THRDID";
	ISA::RISCV::InstructionTypeNameDatabase::get_instance()[ISA::RISCV::InstrType::CUSTOM5] = "BARRIER";
	ISA::RISCV::InstructionTypeNameDatabase::get_instance()[ISA::RISCV::InstrType::CUSTOM7] = "TRACERAY";
	ISA::RISCV::isa[ISA::RISCV::CUSTOM_OPCODE0] = ISA::RISCV::TRaX::custom0;

	uint num_sfus = static_cast<uint>(ISA::RISCV::InstrType::NUM_TYPES) * num_tms;

	Simulator simulator;
	std::vector<Units::UnitTP*> tps;
	std::vector<Units::UnitSFU*> sfus;
	std::vector<Units::UnitThreadScheduler*> thread_schedulers;
	std::vector<UnitRTCore*> rtcs;
	std::vector<Units::UnitTexture*> tus;
	std::vector<UnitL1Cache*> l1ds;
	std::vector<std::vector<Units::UnitBase*>> unit_tables; unit_tables.reserve(num_tms);
	std::vector<std::vector<Units::UnitSFU*>> sfu_lists; sfu_lists.reserve(num_tms);
    if(sim_config.get_string("workload")=="rr-e-core"){
        int tms=sim_config.get_int("rr-sim-tms"),tps=sim_config.get_int("rr-sim-tps");
        if(tms<0||tms>int(num_tms)||tps<0||tps>int(num_tps)||(tps && tps%16))throw std::invalid_argument("RR debug topology requires tms within preset and tps a multiple of 16 within preset");
        if(tms)num_tms=uint32_t(tms);if(tps)num_tps=uint32_t(tps);
    }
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

	std::vector<uint8_t> vec_mem;
	vec_mem.resize(256 << 20);

	paddr_t heap_address = elf.load(vec_mem.data());
	for(uint addr = 0; addr < heap_address; addr += partition_stride)
		drams[xbar.get_partition(addr)]->direct_write(vec_mem.data() + addr, partition_stride, xbar.strip_partition_bits(addr));

	TRaXKernelArgs kernel_args = initilize_buffers((Units::UnitMainMemoryBase**)drams.data(), xbar, heap_address, sim_config, partition_stride, num_tms, num_tps, num_threads);
	heap_address = align_to(partition_stride, heap_address);

	for(uint addr = 0; addr < (256 << 20); addr += partition_stride)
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
#endif

    if(kernel_args.workload==2 || kernel_args.workload==3)
    {
        simulator.pt_framebuffer_address[0]=(paddr_t)kernel_args.framebuffer;
        simulator.pt_framebuffer_address[1]=(paddr_t)kernel_args.framebuffer_other;
        simulator.pt_framebuffer_pixels=kernel_args.framebuffer_size;
        simulator.pt_pixel_writes=std::make_unique<std::atomic_uint[]>(2ull*kernel_args.framebuffer_size);
        for(uint64_t i=0;i<2ull*kernel_args.framebuffer_size;++i) simulator.pt_pixel_writes[i].store(0);
    }
    std::unique_ptr<Units::UnitDenoiserBarrier> den_group;
    if(kernel_args.workload==3)
    {
        den_group=std::make_unique<Units::UnitDenoiserBarrier>(num_tms,kernel_args.parallel.den_tms());
        simulator.register_unit(den_group.get()); simulator.new_unit_group();
        simulator.parallel_enabled=true;
        auto add=[&](auto& ranges,const void* p,uint64_t bytes) { const uint64_t a=(uint64_t)p; ranges.emplace_back(a,a+bytes); };
        for(const auto* a : {&kernel_args.denoiser,&kernel_args.denoiser_other})
        {
            add(simulator.denoiser_write_ranges,a->intermediate,4ull*a->elements);
            add(simulator.denoiser_write_ranges,a->output,4ull*a->elements);
            add(simulator.denoiser_write_ranges,a->completed,8ull*a->worker_count);
            add(simulator.denoiser_read_ranges,a->input,4ull*a->elements);
            add(simulator.denoiser_read_ranges,a->mixing_weights,4ull*a->tokens*a->tokens);
            add(simulator.denoiser_read_ranges,a->channel_weights,4ull*a->channels*a->channels);
        }
        for(const auto& range:simulator.denoiser_write_ranges) simulator.denoiser_read_ranges.push_back(range);
    }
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

		thread_schedulers.push_back(_new  Units::UnitThreadScheduler(num_tps, num_threads, num_tms, tm_index, &atomic_regs, 32));
        if(den_group) thread_schedulers.back()->configure_group(den_group.get(),kernel_args.parallel.den_local_workers(tm_index));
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

	#if TRAX_USE_RT_CORE
		if(kernel_args.workload != 1 && kernel_args.workload != 4)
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
		tp_config.stack_size = kernel_args.workload==4 ? 4096 : stack_size;
		tp_config.cheat_memory = vec_mem.data();
		tp_config.unique_mems = &mem_lists.back();
		tp_config.unique_sfus = &sfu_lists.back();
		tp_config.num_threads = num_threads;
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


    uint32_t rr_boundaries=0; uint64_t rr_maintenance=0;
    if(kernel_args.workload==4) {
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
    //Observers run between joined hardware cycles, while every hardware thread is parked.
    //Host readback/reference work consumes wall time only; cache maintenance has modeled latency.
    bool serial_ok = true;
    uint32_t serial_boundaries = 0;
    uint64_t serial_maintenance = 0, previous_cycle = 0, previous_stores = 0;
    uint64_t previous_reads = 0, previous_writes = 0, previous_rays = 0;
    uint64_t previous_l1h = 0, previous_l1m = 0, previous_l1half = 0;
    uint64_t previous_l2h = 0, previous_l2m = 0, previous_l2half = 0;
    uint64_t first_pt_hash = 0;
    uint64_t previous_l1uncached=0, previous_l2uncached=0;
    std::ofstream serial_report;
    std::unique_ptr<DenoiserHost> serial_reference;
    if(kernel_args.workload == 2)
    {
        serial_reference = std::make_unique<DenoiserHost>(sim_config,
                                  num_tms * num_tps * num_threads, num_tps, num_threads);
        serial_report.open("serial-result.json");
        if(!serial_report) throw std::runtime_error("cannot write serial-result.json");
        serial_report.precision(17);
        serial_report << "{\"frames\":" << kernel_args.frames
            << ",\"cache_policy\":\"" << (sim_config.get_int("serial-cache-maintenance") ? "invalidate-U" : "disabled-negative-control")
            << "\",\"maintenance_model\":\"one 32-byte address per cycle, broadcast to all caches\",\"stages\":[\n";
        auto read_range = [&](paddr_t addr, uint64_t size) {
            while(size)
            {
                const uint64_t n = std::min<uint64_t>(size, partition_stride - addr % partition_stride);
                if(addr + n > vec_mem.size()) throw std::runtime_error("serial readback exceeds address window");
                drams[xbar.get_partition(addr)]->direct_read(vec_mem.data() + addr, n, xbar.strip_partition_bits(addr));
                addr += n; size -= n;
            }
        };
        simulator.barrier_observer = [&, read_range](uint32_t generation) -> cycles_t {
            ++serial_boundaries;
            const uint32_t frame = (generation - 1) / 3, phase = (generation - 1) % 3;
            const bool other=kernel_args.serial_buffers==2 && (frame&1);
            const auto& frame_denoiser=other ? kernel_args.denoiser_other : kernel_args.denoiser;
            bool ok = generation == serial_boundaries && frame < kernel_args.frames;
            auto stage_dram_log = dram_log; for(auto* u : drams) stage_dram_log.accumulate(u->log);
            auto stage_l1_log = l1d_log; for(auto* u : l1ds) stage_l1_log.accumulate(u->log);
            auto stage_l2_log = l2_log; for(auto* u : l2s) stage_l2_log.accumulate(u->log);
            auto stage_rtc_log = rtc_log; for(auto* u : rtcs) stage_rtc_log.accumulate(u->log);
            const uint64_t stores = stage_dram_log.stores - previous_stores;
            const uint64_t active = serial_reference->active_workers();
            const uint64_t expected = phase == 0 ? kernel_args.framebuffer_size : kernel_args.denoiser.elements + active;
            ok &= stores == expected && stage_dram_log.bytes_written - previous_writes == 4 * expected;
            uint64_t hash = 14695981039346656037ull;
            double checksum = 0;
            if(phase == 0)
            {
                const paddr_t address = (paddr_t)(other ? kernel_args.framebuffer_other : kernel_args.framebuffer);
                read_range(address, kernel_args.framebuffer_size * 4ull);
                const uint32_t* fb = reinterpret_cast<const uint32_t*>(vec_mem.data() + address);
                for(uint32_t i = 0; i < kernel_args.framebuffer_size; ++i)
                {
                    ok &= simulator.pt_pixel_writes[(other ? 1 : 0)*kernel_args.framebuffer_size+i].exchange(0)==1;
                    ok &= (fb[i] >> 24) == 255;
                    hash = (hash ^ fb[i]) * 1099511628211ull;
                }
                if(frame == 0) first_pt_hash = hash;
                else ok &= hash == first_pt_hash; //fixed camera and PT random seed across frames
            }
            if(phase == 2)
            {
                auto actual = frame_denoiser;
                auto map_float = [&](const float* p, uint64_t count) {
                    const auto addr = (paddr_t)p;
                    read_range(addr - 4 * DenoiserHost::guard, 4 * (count + 2 * DenoiserHost::guard));
                    return reinterpret_cast<float*>(vec_mem.data() + addr);
                };
                actual.input = map_float(actual.input, actual.elements);
                actual.mixing_weights = map_float(actual.mixing_weights, actual.tokens * actual.tokens);
                actual.channel_weights = map_float(actual.channel_weights, actual.channels * actual.channels);
                actual.intermediate = map_float(actual.intermediate, actual.elements);
                actual.output = map_float(actual.output, actual.elements);
                read_range((paddr_t)actual.completed - 4 * DenoiserHost::guard,
                           4ull * (2ull * actual.worker_count + 2 * DenoiserHost::guard));
                actual.completed = reinterpret_cast<uint32_t*>(vec_mem.data() + (paddr_t)actual.completed);
                ok &= serial_reference->validate(actual, {}, "serial-frame", false, 1.0f + frame * 0.125f);
                for(uint32_t i = 0; i < actual.elements; ++i) checksum += actual.output[i];
            }
            uint64_t invalidated = 0, maintenance = 0;
            if(phase == 1 && sim_config.get_int("serial-cache-maintenance"))
            {
                const auto begin = (paddr_t)frame_denoiser.intermediate;
                const uint64_t bytes = 4ull * kernel_args.denoiser.elements;
                for(auto* cache : l1ds) invalidated += cache->invalidate_range(begin, bytes);
                //L2 stores partition-local addresses. Split at crossbar partition boundaries.
                for(paddr_t addr = begin; addr < begin + bytes;)
                {
                    const uint64_t n = std::min<uint64_t>(begin + bytes - addr, partition_stride - addr % partition_stride);
                    invalidated += l2s[xbar.get_partition(addr)]->invalidate_range(xbar.strip_partition_bits(addr), n);
                    addr += n;
                }
                maintenance = ((begin % CACHE_SECTOR_SIZE) + bytes + CACHE_SECTOR_SIZE - 1) / CACHE_SECTOR_SIZE;
                serial_maintenance += maintenance;
            }
            const char* name = phase == 0 ? "pt" : phase == 1 ? "mix" : "project";
            if(generation > 1) serial_report << ",\n";
            serial_report << "{\"frame\":" << frame << ",\"phase\":\"" << name
                << "\",\"boundary_cycle\":" << simulator.current_cycle
                << ",\"cycles\":" << simulator.current_cycle - previous_cycle
                << ",\"passed\":" << (ok ? "true" : "false")
                << ",\"completed\":" << (phase == 0 ? kernel_args.framebuffer_size : kernel_args.denoiser.elements)
                << ",\"rays\":" << stage_rtc_log.rays - previous_rays
                << ",\"dram_stores\":" << stores << ",\"dram_read_bytes\":" << stage_dram_log.bytes_read - previous_reads
                << ",\"dram_write_bytes\":" << stage_dram_log.bytes_written - previous_writes
                << ",\"l1_hits\":" << stage_l1_log.hits - previous_l1h << ",\"l1_misses\":" << stage_l1_log.misses - previous_l1m
                << ",\"l1_uncached\":" << stage_l1_log.uncached_requests - previous_l1uncached
                << ",\"l2_uncached\":" << stage_l2_log.uncached_requests - previous_l2uncached
                << ",\"l1_half_misses\":" << stage_l1_log.half_misses - previous_l1half
                << ",\"l2_hits\":" << stage_l2_log.hits - previous_l2h << ",\"l2_misses\":" << stage_l2_log.misses - previous_l2m
                << ",\"l2_half_misses\":" << stage_l2_log.half_misses - previous_l2half
                << ",\"maintenance_cycles_after_boundary\":" << maintenance
                << ",\"invalidated_sectors\":" << invalidated
                << ",\"pt_hash\":\"" << (phase == 0 ? hash : 0) << "\",\"checksum\":" << checksum << "}";
            serial_ok &= ok;
            printf("Serial frame %u %s at cycle %llu: %s; stores %llu/%llu\n", frame, name,
                   (unsigned long long)simulator.current_cycle, ok ? "PASS" : "FAIL",
                   (unsigned long long)stores, (unsigned long long)expected);
            previous_cycle = simulator.current_cycle; previous_stores = stage_dram_log.stores;
            previous_reads = stage_dram_log.bytes_read; previous_writes = stage_dram_log.bytes_written; previous_rays = stage_rtc_log.rays;
            previous_l1uncached=stage_l1_log.uncached_requests; previous_l2uncached=stage_l2_log.uncached_requests;
            previous_l1h = stage_l1_log.hits; previous_l1m = stage_l1_log.misses; previous_l1half = stage_l1_log.half_misses;
            previous_l2h = stage_l2_log.hits; previous_l2m = stage_l2_log.misses; previous_l2half = stage_l2_log.half_misses;
            return maintenance;
        };
    }

    bool parallel_ok=true;
    uint32_t parallel_boundaries=0;
    uint64_t parallel_previous_cycle=0, parallel_maintenance=0, parallel_previous_stores=0;
    uint64_t parallel_prev_read=0, parallel_prev_write=0, parallel_prev_rays=0, parallel_prev_overlap=0;
    uint64_t parallel_pt_hash=0;
    UnitL1Cache::Log parallel_prev_l1;
    UnitL2Cache::Log parallel_prev_l2;
    std::ofstream parallel_report;
    std::unique_ptr<DenoiserHost> parallel_reference;
    if(kernel_args.workload==3)
    {
        const auto& l=kernel_args.parallel;
        parallel_reference=std::make_unique<DenoiserHost>(sim_config,l.den_workers,num_tps,num_threads);
        parallel_report.open("parallel-result.json");
        if(!parallel_report) throw std::runtime_error("cannot write parallel-result.json");
        parallel_report.precision(17);
        parallel_report << "{\"frames\":" << kernel_args.frames << ",\"split\":\"" << (l.split ? "thread" : "tm")
            << "\",\"requested_pt_share\":" << sim_config.get_int("pt-share")
            << ",\"pt_workers\":" << l.pt_workers << ",\"den_workers\":" << l.den_workers
            << ",\"actual_pt_share\":" << double(l.pt_workers)/(l.pt_workers+l.den_workers)
            << ",\"elements\":" << kernel_args.denoiser.elements << ",\"cache_maintenance\":" << sim_config.get_int("serial-cache-maintenance")
            << ",\"maintenance_model\":\"one 32-byte address per cycle, broadcast to all caches\",\"rounds\":[\n";
        auto read_range=[&](paddr_t addr,uint64_t size) {
            while(size)
            {
                uint64_t n=std::min<uint64_t>(size,partition_stride-addr%partition_stride);
                if(addr+n>vec_mem.size()) throw std::runtime_error("parallel readback out of bounds");
                drams[xbar.get_partition(addr)]->direct_read(vec_mem.data()+addr,n,xbar.strip_partition_bits(addr));
                addr+=n; size-=n;
            }
        };
        simulator.group_observer=[&](uint32_t generation) -> cycles_t {
            if(generation<1 || generation>kernel_args.frames) throw std::runtime_error("invalid denoiser group generation");
            if(!sim_config.get_int("serial-cache-maintenance")) return 0;
            const auto& a=((generation-1)&1) ? kernel_args.denoiser_other : kernel_args.denoiser;
            const paddr_t begin=(paddr_t)a.intermediate;
            const uint64_t bytes=4ull*a.elements;
            for(auto* cache:l1ds) cache->invalidate_range(begin,bytes);
            for(paddr_t addr=begin;addr<begin+bytes;)
            {
                const uint64_t n=std::min<uint64_t>(begin+bytes-addr,partition_stride-addr%partition_stride);
                l2s[xbar.get_partition(addr)]->invalidate_range(xbar.strip_partition_bits(addr),n);
                addr+=n;
            }
            const uint64_t cost=(begin%CACHE_SECTOR_SIZE+bytes+CACHE_SECTOR_SIZE-1)/CACHE_SECTOR_SIZE;
            parallel_maintenance+=cost;
            return cost;
        };
        simulator.barrier_observer=[&,read_range](uint32_t generation) -> cycles_t {
            ++parallel_boundaries;
            const int pt_frame=generation<=kernel_args.frames ? int(generation)-1 : -1;
            const int den_frame=generation>=2 ? int(generation)-2 : -1;
            auto dl=dram_log; for(auto* u:drams) dl.accumulate(u->log);
            auto l1=l1d_log; for(auto* u:l1ds) l1.accumulate(u->log);
            auto l2=l2_log; for(auto* u:l2s) l2.accumulate(u->log);
            auto rt=rtc_log; for(auto* u:rtcs) rt.accumulate(u->log);
            const uint64_t expected=(pt_frame>=0 ? kernel_args.framebuffer_size : 0)
                                   +(den_frame>=0 ? parallel_reference->expected_stores() : 0);
            bool ok=generation==parallel_boundaries && generation<=kernel_args.frames+1;
            ok &= dl.stores-parallel_previous_stores==expected && dl.bytes_written-parallel_prev_write==4*expected;
            double checksum=0;
            uint64_t hash=14695981039346656037ull;
            if(pt_frame>=0)
            {
                const paddr_t addr=(paddr_t)((pt_frame&1) ? kernel_args.framebuffer_other : kernel_args.framebuffer);
                read_range(addr,4ull*kernel_args.framebuffer_size);
                const uint32_t* fb=reinterpret_cast<const uint32_t*>(vec_mem.data()+addr);
                for(uint32_t i=0;i<kernel_args.framebuffer_size;++i)
                {
                    ok &= simulator.pt_pixel_writes[(pt_frame&1)*kernel_args.framebuffer_size+i].exchange(0)==1;
                    ok &= (fb[i]>>24)==255; hash=(hash^fb[i])*1099511628211ull;
                }
                if(pt_frame==0) parallel_pt_hash=hash;
                else ok &= hash==parallel_pt_hash;
            }
            if(den_frame>=0)
            {
                auto a=(den_frame&1) ? kernel_args.denoiser_other : kernel_args.denoiser;
                auto map=[&](const float* p,uint64_t count) {
                    const paddr_t addr=(paddr_t)p;
                    read_range(addr-4*DenoiserHost::guard,4*(count+2*DenoiserHost::guard));
                    return reinterpret_cast<float*>(vec_mem.data()+addr);
                };
                a.input=map(a.input,a.elements); a.mixing_weights=map(a.mixing_weights,a.tokens*a.tokens);
                a.channel_weights=map(a.channel_weights,a.channels*a.channels);
                a.intermediate=map(a.intermediate,a.elements); a.output=map(a.output,a.elements);
                read_range((paddr_t)a.completed-4*DenoiserHost::guard,4ull*(2ull*a.worker_count+2*DenoiserHost::guard));
                a.completed=reinterpret_cast<uint32_t*>(vec_mem.data()+(paddr_t)a.completed);
                ok &= parallel_reference->validate(a,{},"parallel-frame",false,1.0f+den_frame*0.125f);
                for(uint32_t i=0;i<a.elements;++i) checksum+=a.output[i];
            }
            if(generation>1) parallel_report << ",\n";
            parallel_report << "{\"round\":" << generation-1 << ",\"pt_frame\":" << pt_frame << ",\"den_frame\":" << den_frame
                << ",\"passed\":" << (ok ? "true" : "false") << ",\"boundary_cycle\":" << simulator.current_cycle
                << ",\"cycles\":" << simulator.current_cycle-parallel_previous_cycle
                << ",\"pt_pixels\":" << (pt_frame>=0 ? kernel_args.framebuffer_size : 0)
                << ",\"mix_elements\":" << (den_frame>=0 ? kernel_args.denoiser.elements : 0)
                << ",\"project_elements\":" << (den_frame>=0 ? kernel_args.denoiser.elements : 0)
                << ",\"rays\":" << rt.rays-parallel_prev_rays
                << ",\"dram_stores\":" << dl.stores-parallel_previous_stores
                << ",\"dram_read_bytes\":" << dl.bytes_read-parallel_prev_read << ",\"dram_write_bytes\":" << dl.bytes_written-parallel_prev_write
                << ",\"l1_hits\":" << l1.hits-parallel_prev_l1.hits << ",\"l1_misses\":" << l1.misses-parallel_prev_l1.misses
                << ",\"l1_uncached\":" << l1.uncached_requests-parallel_prev_l1.uncached_requests
                << ",\"l2_uncached\":" << l2.uncached_requests-parallel_prev_l2.uncached_requests
                << ",\"l1_half_misses\":" << l1.half_misses-parallel_prev_l1.half_misses
                << ",\"l2_hits\":" << l2.hits-parallel_prev_l2.hits << ",\"l2_misses\":" << l2.misses-parallel_prev_l2.misses
                << ",\"l2_half_misses\":" << l2.half_misses-parallel_prev_l2.half_misses
                << ",\"overlap_issue_cycles\":" << simulator.overlap_issue_cycles-parallel_prev_overlap
                << ",\"pt_hash\":\"" << (pt_frame>=0 ? hash : 0) << "\",\"checksum\":" << checksum << "}";
            parallel_ok &= ok;
            printf("Parallel round %u PT=%d den=%d: %s; stores %llu/%llu\n",generation-1,pt_frame,den_frame,
                   ok ? "PASS" : "FAIL",(unsigned long long)(dl.stores-parallel_previous_stores),(unsigned long long)expected);
            parallel_previous_cycle=simulator.current_cycle; parallel_previous_stores=dl.stores;
            parallel_prev_read=dl.bytes_read; parallel_prev_write=dl.bytes_written; parallel_prev_rays=rt.rays;
            parallel_prev_l1=l1; parallel_prev_l2=l2; parallel_prev_overlap=simulator.overlap_issue_cycles;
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

	for(uint addr = 0; addr < (256 << 20); addr += partition_stride)
		drams[xbar.get_partition(addr)]->direct_read(vec_mem.data() + addr, partition_stride, xbar.strip_partition_bits(addr));

	//if(serialize_l2)
	//	for(uint i = 0; i < num_partitions; ++i)
	//		l2s[i]->serialize("l2-p" + std::to_string(i) + ".bin");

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

    bool denoiser_ok = true;
    if(kernel_args.workload==4) {
        RREHost reference(sim_config,num_tms*num_tps*num_threads,num_tps,num_threads);
        auto actual=kernel_args.rr;
        actual.arena=reinterpret_cast<uint8_t*>(vec_mem.data()+(uintptr_t)actual.arena);
        actual.surfaces=reinterpret_cast<uint16_t*>(vec_mem.data()+(uintptr_t)actual.surfaces);
        actual.completed=reinterpret_cast<uint32_t*>(vec_mem.data()+(uintptr_t)actual.completed);
        reference.run();
        bool exact=std::equal(reference.arena.begin(),reference.arena.end(),actual.arena);
        if(!exact){unsigned shown=0;for(size_t i=0;i<reference.arena.size() && shown<8;++i)if(reference.arena[i]!=actual.arena[i]){std::cout<<"RR mismatch byte "<<i<<" expected="<<unsigned(reference.arena[i])<<" actual="<<unsigned(actual.arena[i])<<"\n";++shown;}}
        denoiser_ok=exact && reference.validate(actual) && rr_boundaries==(actual.numeric_probe?1u:2*actual.stages+(actual.reset_output && actual.first_stage+actual.stages==11 && !actual.window_limit));
        reference.report(std::cout,actual,frame_cycles,exact?"native-match":"native-mismatch");
        std::cout<<"RR native token reference: "<<(exact?"PASS":"FAIL")<<"; boundaries="<<rr_boundaries<<"; maintenance="<<rr_maintenance<<"\n";
        if(!sim_config.get_string("rr-output").empty()){
            std::ofstream out(sim_config.get_string("rr-output"));if(!out)throw std::runtime_error("cannot write RR report");reference.report(out,actual,frame_cycles,exact?"native-match":"native-mismatch");
        }
    }
    if(kernel_args.workload == 1)
    {
        DenoiserHost reference(sim_config, num_tms * num_tps * num_threads, num_tps, num_threads);
        auto actual = kernel_args.denoiser;
        auto map_float = [&](const float* p) { return reinterpret_cast<float*>(vec_mem.data() + reinterpret_cast<uintptr_t>(p)); };
        actual.input = map_float(actual.input);
        actual.mixing_weights = map_float(actual.mixing_weights);
        actual.channel_weights = map_float(actual.channel_weights);
        actual.intermediate = map_float(actual.intermediate);
        actual.output = map_float(actual.output);
        actual.completed = reinterpret_cast<uint32_t*>(vec_mem.data() + reinterpret_cast<uintptr_t>(actual.completed));
        DenoiserMetrics metrics;
        metrics.cycles = frame_cycles;
        metrics.dram_loads = dram_log.loads; metrics.dram_stores = dram_log.stores;
        metrics.dram_read_bytes = dram_log.bytes_read; metrics.dram_write_bytes = dram_log.bytes_written;
        metrics.l1_hits = l1d_log.hits; metrics.l1_misses = l1d_log.misses; metrics.l1_half_misses = l1d_log.half_misses;
        metrics.l2_hits = l2_log.hits; metrics.l2_misses = l2_log.misses; metrics.l2_half_misses = l2_log.half_misses;
        denoiser_ok = reference.validate(actual, metrics, "simulator");
    }

    auto write_final_metrics=[&](std::ostream& out,const DenoiserMetrics& last) {
        out << ",\"schema_version\":2,\"buffer_count\":" << (kernel_args.workload==3 ? 2 : kernel_args.serial_buffers)
            << ",\"hardware\":{\"core_clock_hz\":" << core_clock << ",\"dram_clock_hz\":" << dram_clock
            << ",\"tms\":" << num_tms << ",\"tps_per_tm\":" << num_tps << ",\"threads_per_tp\":" << num_threads
            << ",\"l1_bytes_per_tm\":" << l1d_config.size << ",\"l2_bytes\":" << uint64_t(l2_config.size)*num_partitions << "}"
            << ",\"work\":{\"pt_pixels\":" << uint64_t(kernel_args.frames)*kernel_args.framebuffer_size
            << ",\"rays\":" << rtc_log.rays
            << ",\"mix_elements\":" << uint64_t(kernel_args.frames)*kernel_args.denoiser.elements
            << ",\"project_elements\":" << uint64_t(kernel_args.frames)*kernel_args.denoiser.elements
            << ",\"macs\":" << uint64_t(kernel_args.frames)*kernel_args.denoiser.elements*(kernel_args.denoiser.tokens+kernel_args.denoiser.channels)
            << ",\"tensor_store_bytes\":" << uint64_t(kernel_args.frames)*8*kernel_args.denoiser.elements
            << ",\"completion_store_bytes\":" << uint64_t(kernel_args.frames)*8*std::min(kernel_args.denoiser.elements,kernel_args.denoiser.worker_count) << "}"
            << ",\"totals\":{\"l1_hits\":" << l1d_log.hits << ",\"l1_half_misses\":" << l1d_log.half_misses << ",\"l1_misses\":" << l1d_log.misses
            << ",\"l2_hits\":" << l2_log.hits << ",\"l2_half_misses\":" << l2_log.half_misses << ",\"l2_misses\":" << l2_log.misses
            << ",\"l1_uncached\":" << l1d_log.uncached_requests << ",\"l2_uncached\":" << l2_log.uncached_requests
            << ",\"dram_loads\":" << dram_log.loads << ",\"dram_stores\":" << dram_log.stores
            << ",\"dram_read_bytes\":" << dram_log.bytes_read << ",\"dram_write_bytes\":" << dram_log.bytes_written << "}"
            << ",\"tail_metrics\":{\"l1_hits\":" << l1d_log.hits-last.l1_hits << ",\"l1_half_misses\":" << l1d_log.half_misses-last.l1_half_misses
            << ",\"l1_misses\":" << l1d_log.misses-last.l1_misses << ",\"l2_hits\":" << l2_log.hits-last.l2_hits
            << ",\"l2_half_misses\":" << l2_log.half_misses-last.l2_half_misses << ",\"l2_misses\":" << l2_log.misses-last.l2_misses
            << ",\"l1_uncached\":" << l1d_log.uncached_requests-last.l1_uncached << ",\"l2_uncached\":" << l2_log.uncached_requests-last.l2_uncached
            << ",\"dram_read_bytes\":" << dram_log.bytes_read-last.dram_read_bytes << ",\"dram_write_bytes\":" << dram_log.bytes_written-last.dram_write_bytes << "}";
    };
    if(kernel_args.workload == 2)
    {
        serial_ok &= serial_boundaries == 3 * kernel_args.frames;
        serial_report << "\n],\n\"passed\":" << (serial_ok ? "true" : "false")
            << ",\"total_cycles\":" << frame_cycles
            << ",\"tail_cycles\":" << frame_cycles - previous_cycle
            << ",\"maintenance_cycles\":" << serial_maintenance
            << ",\"dram_read_bytes\":" << dram_log.bytes_read
            << ",\"dram_write_bytes\":" << dram_log.bytes_written;
        DenoiserMetrics last;
        last.l1_hits=previous_l1h; last.l1_misses=previous_l1m; last.l1_half_misses=previous_l1half;
        last.l2_hits=previous_l2h; last.l2_misses=previous_l2m; last.l2_half_misses=previous_l2half;
        last.l1_uncached=previous_l1uncached; last.l2_uncached=previous_l2uncached;
        last.dram_read_bytes=previous_reads; last.dram_write_bytes=previous_writes;
        write_final_metrics(serial_report,last); serial_report << "}\n";
        serial_report.close();
        denoiser_ok &= serial_ok;
    }
    if(kernel_args.workload==3)
    {
        parallel_ok &= parallel_boundaries==kernel_args.frames+1 && den_group->generation==kernel_args.frames;
        parallel_ok &= simulator.denoiser_stores_in_flight==0;
        parallel_report << "\n],\"passed\":" << (parallel_ok ? "true" : "false")
            << ",\"total_cycles\":" << frame_cycles << ",\"tail_cycles\":" << frame_cycles-parallel_previous_cycle
            << ",\"maintenance_cycles\":" << parallel_maintenance
            << ",\"overlap_issue_cycles\":" << simulator.overlap_issue_cycles
            << ",\"pt_issue_cycles\":" << simulator.pt_issue_cycles << ",\"den_issue_cycles\":" << simulator.den_issue_cycles
            << ",\"dram_read_bytes\":" << dram_log.bytes_read << ",\"dram_write_bytes\":" << dram_log.bytes_written;
        DenoiserMetrics last;
        last.l1_hits=parallel_prev_l1.hits; last.l1_misses=parallel_prev_l1.misses; last.l1_half_misses=parallel_prev_l1.half_misses;
        last.l2_hits=parallel_prev_l2.hits; last.l2_misses=parallel_prev_l2.misses; last.l2_half_misses=parallel_prev_l2.half_misses;
        last.l1_uncached=parallel_prev_l1.uncached_requests; last.l2_uncached=parallel_prev_l2.uncached_requests;
        last.dram_read_bytes=parallel_prev_read; last.dram_write_bytes=parallel_prev_write;
        write_final_metrics(parallel_report,last); parallel_report << "}\n";
        parallel_report.close(); denoiser_ok &= parallel_ok;
    }
	float total_energy = total_power * frame_time;

	print_header("Performance Summary");
	printf("Cycles: %lld\n", simulator.current_cycle);
	printf("Clock rate: %.0f MHz\n", core_clock / 1'000'000.0);
	printf("Frame time: %.3g ms\n", frame_time * 1000.0);
	if(!rtcs.empty()) printf("MRays/s: %.0f\n", rtc_log.rays / frame_time / 1'000'000.0);
	else if(kernel_args.workload != 1 && kernel_args.workload != 4) printf("MRays/s: %.0f\n", kernel_args.framebuffer_size / frame_time / 1'000'000.0);

	print_header("Power Summary");
	printf("Energy: %.2f mJ\n", total_power * frame_time * 1000.0);
	printf("Power: %.2f W\n", total_power);
	if(!rtcs.empty()) printf("MRays/J: %.2f\n", rtc_log.rays / total_energy / 1'000'000.0);
	else if(kernel_args.workload != 1 && kernel_args.workload != 4) printf("MRays/J: %.2f\n", kernel_args.framebuffer_size / total_energy / 1'000'000.0);

	print_header("Simulation Summary");
	printf("Simulation rate: %.2f KHz\n", simulator.current_cycle / simulation_time / 1000.0);
	printf("Simulation time: %.0f s\n", simulation_time);
	printf("MSIPS: %.2f\n", simulator.current_cycle * tps.size() / simulation_time / 1'000'000.0);

    if(kernel_args.workload != 1 && kernel_args.workload != 4)
    {
        stbi_flip_vertically_on_write(true);
        stbi_write_png("arches-out.png", (int)kernel_args.framebuffer_width, (int)kernel_args.framebuffer_height, 4, vec_mem.data() + (size_t)(((kernel_args.workload==3 || (kernel_args.workload==2 && kernel_args.serial_buffers==2)) && ((kernel_args.frames-1)&1)) ? kernel_args.framebuffer_other : kernel_args.framebuffer), 0);
    }

	for(auto& tp : tps) delete tp;
	for(auto& sfu : sfus) delete sfu;
	for(auto& l1d : l1ds) delete l1d;
	for(auto& thread_scheduler : thread_schedulers) delete thread_scheduler;
	for(auto& rtc : rtcs) delete rtc;
	for(auto& l2 : l2s) delete l2;
	for(auto& dram : drams) delete dram;
	if(!denoiser_ok) throw std::runtime_error("workload validation failed");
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
        if(sim_config.get_string("workload") != "pt" && sim_config.get_string("kernel-path") == Arches::get_default_kernel_path())
        {
            auto path = std::filesystem::path(ARCHES_DEFAULT_KERNEL_PATH).parent_path() / (sim_config.get_string("workload") == "rr-e-core" ? "rr-e-core" : sim_config.get_string("workload") == "parallel" ? "parallel" : sim_config.get_string("workload") == "serial" ? "serial" : "denoiser");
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
