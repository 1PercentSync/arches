#pragma once
#include "stdafx.hpp"
#include "parallel-layout.hpp"
#include "fp16.hpp"
#include "nss-v1.hpp"
#include "scratchpad.hpp"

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

	//Where RRE::Args rr (1400 bytes) was until c26c181. Kept so that every later field keeps its offset: the M1 kernels
	//then compile to the same code as before, and the M1 regression and Phase 7 cycles stay comparable bit for bit.
	alignas(8) uint8_t removed_rr_args[1400];
	uint32_t serial_frames; //Only used by the serial ELF; appended to preserve existing kernel field offsets.
	uint32_t serial_pt_only; //Skip denoising but keep both barriers per frame.
	ParallelLayout parallel_layout;
	uint32_t parallel_frames;
	uint32_t* parallel_framebuffer_alt;
	float* parallel_den_output_alt;
    uint32_t serial_buffers; //Appended: 1 legacy control, 2 matched mutable-output slots.

	//M2.6c, appended: the -mma denoiser kernels (TRAX_DEN_MMA), set up by the host when --den-mma=1. They work in the
	//TM scratchpad (M2.7f, den_scratch_*), with parallel_layout giving the denoiser team of every TM.
	uint32_t den_mma;
	uint16_t* den_weights_h;       //FP16 copy of den_weights, same indexing: the projections are the Bt operands

	//Arm NSS v1 Low (appended so all M1/M2 field offsets stay intact)
	NssV1::Args nss;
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

//M2.7f: the -mma denoiser's part of the TM scratchpad, for the one window a TM's team works on at a time:
//A = the normalised keys [96][C] FP16, Bt = the pass's query/key and value projections [2][32][C] FP16, then qk and v
//[96][32] FP32 each. Each part starts on a 128-byte boundary (Scratchpad::ALIGN). C = 128 fills the 64 KB exactly.
inline uint32_t den_scratch_a_bytes(uint32_t channels) { return (96u * channels * 2u + 127u) & ~127u; }
inline uint32_t den_scratch_bt_bytes(uint32_t channels) { return (2u * 32u * channels * 2u + 127u) & ~127u; }
inline uint32_t den_scratch_bytes(uint32_t channels) { return den_scratch_a_bytes(channels) + den_scratch_bt_bytes(channels) + 2u * 96u * 32u * 4u; }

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

//M2.6c: the FP16 copy of every weight, for the -mma kernels
inline void generate_denoiser_mma_weights(const std::vector<float>& weights, std::vector<uint16_t>& half)
{
	half.resize(weights.size());
	for(size_t i = 0; i < weights.size(); ++i) half[i] = fp32_to_fp16(weights[i]);
}
#endif
