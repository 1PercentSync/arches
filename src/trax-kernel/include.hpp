#pragma once
#include "stdafx.hpp"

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

	//Synthetic denoiser (docs/m1-phase4.md): one Swin block run den_passes times over a grid of tokens.
	//Appended after the path tracing fields so their offsets, and kernels built before this, stay valid.
	uint32_t den_width;    //token grid in tokens, multiples of the 8x8 window
	uint32_t den_height;
	uint32_t den_channels; //C: floats per token
	uint32_t den_heads;    //attention heads, 32 wide each; the MLP has C / 8 branches of C -> 32 -> C
	uint32_t den_passes;   //runs of the block, a barrier after each
	uint32_t den_regions;  //token regions: pass p reads region p % den_regions and writes region (p + 1) % den_regions
	float* den_tokens;     //den_regions regions of [den_height][den_width][den_channels], back to back
	float* den_weights;    //den_passes weight sets back to back, each in the order the block reads it; pass p reads set p
};
