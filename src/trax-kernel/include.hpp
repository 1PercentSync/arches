#pragma once
#include "stdafx.hpp"
#include "rr-e-model.hpp"
#include "parallel-layout.hpp"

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

	//Synthetic denoiser: one Swin block run den_passes times over a token grid
	uint32_t den_width;    //in tokens, multiple of 8
	uint32_t den_height;
	uint32_t den_channels; //floats per token
	uint32_t den_heads;
	uint32_t den_passes;
	uint32_t den_regions;  //pass p reads region p % den_regions and writes the next one
	float* den_tokens;     //den_regions x [height][width][channels]
	float* den_weights;    //one set per pass

	RRE::Args rr; //Separate scalar RR workload. Keep the Phase 4 argument layout above intact.
	uint32_t serial_frames; //Only used by the serial ELF; appended to preserve existing kernel field offsets.
	uint32_t serial_pt_only; //Skip denoising but keep both barriers per frame.
	ParallelLayout parallel_layout;
	uint32_t parallel_frames;
	uint32_t* parallel_framebuffer_alt;
	float* parallel_den_output_alt;
    uint32_t serial_buffers; //Appended: 1 legacy control, 2 matched mutable-output slots.
};

inline uint32_t m1_frame_slot(uint32_t frame, uint32_t buffers)
{
    return buffers == 2 ? (frame & 1u) : 0u;
}

inline uint32_t* m1_framebuffer(const TRaXKernelArgs& args, uint32_t frame, uint32_t buffers)
{
    return m1_frame_slot(frame, buffers) ? args.parallel_framebuffer_alt : args.framebuffer;
}

inline float* m1_denoiser_output(const TRaXKernelArgs& args, uint32_t frame, uint32_t buffers)
{
    const size_t values = size_t(args.den_width) * args.den_height * args.den_channels;
    return m1_frame_slot(frame, buffers) ? args.parallel_den_output_alt : args.den_tokens + values;
}

inline uint64_t denoiser_window_count(const TRaXKernelArgs& args)
{
	return uint64_t(args.den_width / 8) * (args.den_height / 8);
}

//Floats in one weight set: norms 4C, per head three C x 32 projections and a 64 x 96 bias, per MLP branch two C x 32 matrices and a bias
inline uint32_t den_weight_count(uint32_t channels, uint32_t heads)
{
	return 4 * channels + heads * (3 * channels * 32 + 64 * 96) + (channels / 8) * (2 * channels * 32 + 32);
}

#ifndef __riscv
//Initial tokens and weights, the same for the simulator and the native kernel
inline void generate_denoiser_buffers(const TRaXKernelArgs& args, std::vector<float>& tokens, std::vector<float>& weights)
{
	tokens.resize((size_t)args.den_regions * args.den_height * args.den_width * args.den_channels);
	weights.resize((size_t)args.den_passes * den_weight_count(args.den_channels, args.den_heads));

	rtm::RNG rng(0);
	for(float& f : tokens) f = rng.randf() * 2.0f - 1.0f;
	for(float& f : weights) f = rng.randf() * 2.0f - 1.0f;
}
#endif
