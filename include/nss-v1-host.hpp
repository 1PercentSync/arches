#pragma once
#ifndef __riscv

#include "nss-v1.hpp"
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace NssV1Host {

struct LayerWeightsHost
{
	NssV1::LayerFileHeader hdr{};
	std::vector<uint16_t> bt;
	std::vector<float> bias;
};

struct AssetData
{
	NssV1::FrameHeader frame{};
	LayerWeightsHost layers[NssV1::NUM_LAYERS];

	std::vector<uint16_t> in_colour;
	std::vector<float> in_depth;
	std::vector<uint16_t> in_motion;
	std::vector<uint16_t> in_history;
	std::vector<uint16_t> in_temporal_tm1;
	std::vector<uint16_t> in_derivative_tm1;
	std::vector<uint16_t> in_disocclusion_lq;
};

inline std::vector<uint8_t> read_binary_file(const std::filesystem::path& p)
{
	std::ifstream f(p, std::ios::binary | std::ios::ate);
	if(!f) throw std::runtime_error("NSS: cannot open " + p.string());
	const auto sz = f.tellg();
	if(sz < 0) throw std::runtime_error("NSS: failed to stat " + p.string());
	std::vector<uint8_t> buf(static_cast<size_t>(sz));
	f.seekg(0, std::ios::beg);
	if(sz > 0 && !f.read(reinterpret_cast<char*>(buf.data()), sz))
		throw std::runtime_error("NSS: short read " + p.string());
	return buf;
}

inline AssetData load_assets(const std::string& dir)
{
	namespace fs = std::filesystem;
	AssetData out;

	// 1. weights.bin
	const auto wbuf = read_binary_file(fs::path(dir) / "weights.bin");
	size_t off = 0;
	auto pull = [&](const std::vector<uint8_t>& buf, void* dst, size_t n) {
		if(off + n > buf.size()) throw std::runtime_error("NSS: unexpected EOF in binary asset");
		std::memcpy(dst, buf.data() + off, n);
		off += n;
	};

	NssV1::WeightsHeader wh{};
	pull(wbuf, &wh, sizeof(wh));
	if(wh.magic != NssV1::WEIGHTS_MAGIC || wh.num_layers != NssV1::NUM_LAYERS || wh.kpn_ch != 16u)
		throw std::runtime_error("NSS: invalid weights.bin header");

	for(uint32_t i = 0; i < NssV1::NUM_LAYERS; ++i)
	{
		LayerWeightsHost& L = out.layers[i];
		pull(wbuf, &L.hdr, sizeof(L.hdr));
		L.bt.resize(size_t(L.hdr.cout) * 9u * L.hdr.cin);
		L.bias.resize(L.hdr.cout);
		pull(wbuf, L.bt.data(), L.bt.size() * sizeof(uint16_t));
		pull(wbuf, L.bias.data(), L.bias.size() * sizeof(float));
	}

	// 2. frame.bin
	const auto fbuf = read_binary_file(fs::path(dir) / "frame.bin");
	off = 0;
	pull(fbuf, &out.frame, sizeof(out.frame));
	if(out.frame.magic != NssV1::FRAME_MAGIC || out.frame.version != 1u)
		throw std::runtime_error("NSS: invalid frame.bin header");

	const auto& fh = out.frame;
	out.in_colour.resize(size_t(fh.in_h) * fh.in_w * 3u);
	out.in_depth.resize(size_t(fh.in_h) * fh.in_w);
	out.in_motion.resize(size_t(fh.in_h) * fh.in_w * 2u);
	out.in_history.resize(size_t(fh.out_h) * fh.out_w * 3u);
	out.in_temporal_tm1.resize(size_t(fh.pad_h) * fh.pad_w * 4u);
	out.in_derivative_tm1.resize(size_t(fh.pad_h) * fh.pad_w * 4u);
	out.in_disocclusion_lq.resize(size_t(fh.disocc_h) * fh.disocc_w);

	pull(fbuf, out.in_colour.data(), out.in_colour.size() * sizeof(uint16_t));
	pull(fbuf, out.in_depth.data(), out.in_depth.size() * sizeof(float));
	pull(fbuf, out.in_motion.data(), out.in_motion.size() * sizeof(uint16_t));
	pull(fbuf, out.in_history.data(), out.in_history.size() * sizeof(uint16_t));
	pull(fbuf, out.in_temporal_tm1.data(), out.in_temporal_tm1.size() * sizeof(uint16_t));
	pull(fbuf, out.in_derivative_tm1.data(), out.in_derivative_tm1.size() * sizeof(uint16_t));
	pull(fbuf, out.in_disocclusion_lq.data(), out.in_disocclusion_lq.size() * sizeof(uint16_t));
	return out;
}

// Generic allocator callback:
//   upload_bytes(const void* src, size_t bytes, size_t align) -> void* (device/host pointer)
//   alloc_zero(size_t bytes, size_t align) -> void*
template <typename UploadFn, typename AllocZeroFn>
inline void build_args(
	NssV1::Args& a, const AssetData& data, uint32_t ws_slots, bool double_output,
	UploadFn upload_bytes, AllocZeroFn alloc_zero)
{
	std::memset(&a, 0, sizeof(a));
	const auto& fh = data.frame;
	a.enabled = 1u;
	a.in_w = fh.in_w; a.in_h = fh.in_h;
	a.out_w = fh.out_w; a.out_h = fh.out_h;
	a.proc_w = fh.proc_w; a.proc_h = fh.proc_h;
	a.pad_w = fh.pad_w; a.pad_h = fh.pad_h;
	a.disocc_w = fh.disocc_w; a.disocc_h = fh.disocc_h;
	a.jitter_x = fh.jitter_x; a.jitter_y = fh.jitter_y;
	a.exposure = fh.exposure; a.inv_exposure = fh.inv_exposure;
	a.reset = fh.reset;
	a.lut_off_x = fh.lut_off_x; a.lut_off_y = fh.lut_off_y;
	a.render_w = fh.render_w; a.render_h = fh.render_h;

	// Upload replay inputs
	a.in_colour          = reinterpret_cast<const uint16_t*>(upload_bytes(data.in_colour.data(), data.in_colour.size() * 2u, 256));
	a.in_depth           = reinterpret_cast<const float*>(upload_bytes(data.in_depth.data(), data.in_depth.size() * 4u, 256));
	a.in_motion          = reinterpret_cast<const uint16_t*>(upload_bytes(data.in_motion.data(), data.in_motion.size() * 2u, 256));
	a.in_history         = reinterpret_cast<const uint16_t*>(upload_bytes(data.in_history.data(), data.in_history.size() * 2u, 256));
	a.in_temporal_tm1    = reinterpret_cast<const uint16_t*>(upload_bytes(data.in_temporal_tm1.data(), data.in_temporal_tm1.size() * 2u, 256));
	a.in_derivative_tm1  = reinterpret_cast<const uint16_t*>(upload_bytes(data.in_derivative_tm1.data(), data.in_derivative_tm1.size() * 2u, 256));
	a.in_disocclusion_lq = reinterpret_cast<const uint16_t*>(upload_bytes(data.in_disocclusion_lq.data(), data.in_disocclusion_lq.size() * 2u, 256));

	// PreProcess outputs
	a.input_tensor       = reinterpret_cast<uint16_t*>(alloc_zero(size_t(a.pad_h) * a.pad_w * 12u * 2u, 256));
	a.out_derivative     = reinterpret_cast<uint16_t*>(alloc_zero(size_t(a.pad_h) * a.pad_w * 4u * 2u, 256));
	a.out_nearest_offset = reinterpret_cast<uint8_t*>(alloc_zero(size_t(a.pad_h) * a.pad_w * 2u, 256));

	// Allocate each layer's weights, bias, and dedicated output buffer (no intra-frame reuse -> no cross-TM stale L1)
	uint16_t* act[NssV1::NUM_LAYERS]{};
	for(uint32_t i = 0; i < NssV1::NUM_LAYERS; ++i)
	{
		const auto& lw = data.layers[i];
		auto& L = a.layers[i];
		L.bt = reinterpret_cast<const uint16_t*>(upload_bytes(lw.bt.data(), lw.bt.size() * 2u, 256));
		L.bias = reinterpret_cast<const float*>(upload_bytes(lw.bias.data(), lw.bias.size() * 4u, 256));
		L.out_w = NssV1::layer_out_w(i, a.pad_w);
		L.out_h = NssV1::layer_out_h(i, a.pad_h);
		L.cout = lw.hdr.cout;
		L.stride = lw.hdr.stride;
		L.activation = lw.hdr.activation;
		act[i] = reinterpret_cast<uint16_t*>(alloc_zero(size_t(L.out_h) * L.out_w * L.cout * 2u, 256));
		L.out = act[i];
	}

	// Wire U-Net topology exactly matching AutoEncoderV1 in model_blocks_v1.py
	auto wire = [&](uint32_t i, const uint16_t* in0, uint32_t in_w, uint32_t in_h, uint32_t cin0,
		uint32_t up2x, const uint16_t* in1 = nullptr, uint32_t cin1 = 0) {
		auto& L = a.layers[i];
		L.in0 = in0; L.in_w = in_w; L.in_h = in_h; L.cin0 = cin0;
		L.upsample2x = up2x; L.in1 = in1; L.cin1 = cin1;
	};
	const uint32_t pw = a.pad_w, ph = a.pad_h;
	wire(0,  a.input_tensor, pw,     ph,     12, 0);
	wire(1,  act[0],         pw / 2, ph / 2, 32, 0); // skip1 = act[1]
	wire(2,  act[1],         pw / 2, ph / 2, 32, 0);
	wire(3,  act[2],         pw / 4, ph / 4, 32, 0); // skip2 = act[3]
	wire(4,  act[3],         pw / 4, ph / 4, 32, 0);
	wire(5,  act[4],         pw / 8, ph / 8, 64, 0);
	wire(6,  act[5],         pw / 8, ph / 8, 64, 0);
	wire(7,  act[6],         pw / 8, ph / 8, 32, 1); // upsample2x(L6) -> pw/4 x ph/4
	wire(8,  act[7],         pw / 4, ph / 4, 16, 0, act[3], 32); // concat(L7, skip2)
	wire(9,  act[8],         pw / 4, ph / 4, 32, 0); // kpn_params (16ch)
	wire(10, act[8],         pw / 4, ph / 4, 32, 1); // upsample2x(L8) -> pw/2 x ph/2
	wire(11, act[10],        pw / 2, ph / 2, 16, 0, act[1], 32); // concat(L10, skip1)
	wire(12, act[11],        pw / 2, ph / 2, 16, 0);
	wire(13, act[12],        pw / 2, ph / 2, 16, 1); // upsample2x(L12) -> pw x ph (temporal 4ch)

	// Final HR linear RGB outputs (double buffered for ping-pong)
	const size_t out_bytes = size_t(a.out_h) * a.out_w * 3u * 2u;
	a.out_colour[0] = reinterpret_cast<uint16_t*>(alloc_zero(out_bytes, 4096));
	a.out_colour[1] = double_output ? reinterpret_cast<uint16_t*>(alloc_zero(out_bytes, 4096)) : a.out_colour[0];

	// Zero tile & per-thread private MMA workspace
	a.zero_tile = reinterpret_cast<float*>(alloc_zero(size_t(NssV1::M_TILE) * NssV1::N_TILE * sizeof(float), 256));
	a.mma_workspace_slots = ws_slots;
	a.mma_workspace = reinterpret_cast<uint8_t*>(alloc_zero(size_t(ws_slots) * NssV1::WS_STRIDE, 256));
}

// Convert linear FP16 RGB [H, W, 3] to sRGB RGBA8 [H, W, 4] (Karis tonemap + sRGB gamma)
inline std::vector<uint8_t> linear_fp16_to_srgb_rgba8(
	const uint16_t* rgb16, uint32_t w, uint32_t h, float exposure)
{
	std::vector<uint8_t> rgba(size_t(w) * h * 4u);
	auto to_srgb = [](float v) -> uint8_t {
		v = v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
		const float s = (v <= 0.0031308f) ? (v * 12.92f) : (1.055f * std::pow(v, 1.0f / 2.4f) - 0.055f);
		const int iv = int(std::max(0.0f, std::min(1.0f, s)) * 255.0f + 0.5f);
		return static_cast<uint8_t>(iv);
	};
	for(size_t i = 0; i < size_t(w) * h; ++i)
	{
		float r = std::max(0.0f, NssV1::fp16_to_fp32(rgb16[i * 3 + 0]) * exposure);
		float g = std::max(0.0f, NssV1::fp16_to_fp32(rgb16[i * 3 + 1]) * exposure);
		float b = std::max(0.0f, NssV1::fp16_to_fp32(rgb16[i * 3 + 2]) * exposure);
		const float m = std::max(r, std::max(g, b));
		const float inv = 1.0f / (1.0f + m);
		rgba[i * 4 + 0] = to_srgb(r * inv);
		rgba[i * 4 + 1] = to_srgb(g * inv);
		rgba[i * 4 + 2] = to_srgb(b * inv);
		rgba[i * 4 + 3] = 255u;
	}
	return rgba;
}

inline void dump_fp16_as_f32(const std::filesystem::path& p, const uint16_t* src, size_t count)
{
	std::vector<float> tmp(count);
	for(size_t i = 0; i < count; ++i) tmp[i] = NssV1::fp16_to_fp32(src[i]);
	std::ofstream f(p, std::ios::binary);
	if(!f) throw std::runtime_error("NSS: cannot write " + p.string());
	f.write(reinterpret_cast<const char*>(tmp.data()), tmp.size() * sizeof(float));
}

} // namespace NssV1Host
#endif
