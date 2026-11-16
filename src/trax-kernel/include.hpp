#pragma once
#include "stdafx.hpp"
#include "synthetic-denoiser.hpp"
#include "parallel-layout.hpp"
#include "rr-e-model.hpp"

#define TRAX_USE_RT_CORE 1
#define TRAX_USE_HARDWARE_INTERSECTORS 0
#define TRAX_KERNEL_ARGS_ADDRESS 256ull

#define USE_HECWBVH_V1 0

namespace rtm {
#if USE_HECWBVH_V1
typedef rtm::HECWBVH CWBVH;
#else
typedef rtm::HE2CWBVH CWBVH;
#endif
}

struct TRaXKernelArgs
{
	uint32_t framebuffer_width;
	uint32_t framebuffer_height;
	uint32_t framebuffer_size;
	uint32_t* framebuffer;

	bool pregen_rays;

	rtm::Camera camera;
	rtm::vec3 light_dir;
	rtm::Ray* rays;
	rtm::CWBVH::Node* nodes;
	rtm::FTB* ft_blocks;

	//mesh data
	rtm::uvec3* vertex_indices;
	rtm::uvec3* normal_indices;
	rtm::uvec3* tex_coord_indices;

	rtm::vec3* vertices;
	rtm::vec3* normals;
	rtm::vec2* tex_coords;

	uint* material_indices;
	rtm::Material* materials;

	//Path tracing: 0 traces only the camera ray, N continues each path for up to N more segments.
	uint32_t max_bounces;

	uint32_t workload; //0: PT; 1: standalone denoiser; 2: serial; 3: parallel
	SyntheticDenoiserArgs denoiser;
    uint32_t frames; //continuous mixed workload
    SyntheticDenoiserArgs denoiser_other;
    uint32_t* framebuffer_other;
    ParallelLayout parallel;
    uint32_t serial_buffers; //Phase 7 matched ping-pong serial control; default 1 retains Phase 5
    RRE::Args rr; //workload 4: scalar preset-E core, separate from the M1 synthetic baseline
};
