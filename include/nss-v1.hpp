#pragma once
#include <cstdint>
#include "fp16.hpp"

// Arm NSS v1 Low (half-resolution AutoEncoderV1, 4x4 KPN, bilinear history)
// Shared structs, numeric helpers, and host loader for Arches simulator and native trax.

namespace NssV1 {

constexpr uint32_t WEIGHTS_MAGIC = 0x3153534Eu; // "NSS1"
constexpr uint32_t FRAME_MAGIC   = 0x4653534Eu; // "NSSF"
constexpr uint32_t NUM_LAYERS    = 14u;
constexpr uint32_t KPN_LAYER     = 9u;
constexpr uint32_t TEMPORAL_LAYER = 13u;

// MMA tile dimensions for Conv2d -> im2col + GEMM on UnitMMA (max 64x64x64):
// Each work item computes M_TILE spatial output pixels at a time, N_TILE <= 64 output channels,
// K_TILE <= 64 reduction elements. Per-thread private workspace:
//   A: M_TILE * K_TILE * 2 = 32 * 64 * 2 = 4096 bytes
//   D: M_TILE * N_TILE * 4 = 32 * 64 * 4 = 8192 bytes
// Total = 12288 bytes per hardware thread (128-byte aligned, no cross-thread sector sharing).
constexpr uint32_t M_TILE = 32u;
constexpr uint32_t N_TILE = 64u;
constexpr uint32_t K_TILE = 64u;
constexpr uint32_t WS_A_BYTES = M_TILE * K_TILE * sizeof(uint16_t);
constexpr uint32_t WS_D_BYTES = M_TILE * N_TILE * sizeof(float);
constexpr uint32_t WS_STRIDE  = WS_A_BYTES + WS_D_BYTES; // 12288 bytes

struct WeightsHeader
{
	uint32_t magic;
	uint32_t num_layers;
	uint32_t kpn_ch;
	uint32_t reserved;
};

struct LayerFileHeader
{
	uint32_t cin;
	uint32_t cout;
	uint32_t stride;
	uint32_t activation; // 0 = ReLU, 1 = Sigmoid
};

struct FrameHeader
{
	uint32_t magic;
	uint32_t version;
	uint32_t in_w, in_h;
	uint32_t out_w, out_h;
	uint32_t proc_w, proc_h;
	uint32_t pad_w, pad_h;
	uint32_t disocc_w, disocc_h;
	float jitter_x, jitter_y;
	float exposure, inv_exposure;
	float reset;
	int32_t lut_off_x, lut_off_y;
	float render_w, render_h;
	uint32_t reserved[4];
};
static_assert(sizeof(FrameHeader) == 100, "FrameHeader layout mismatch with export_nss_low.py");

struct LayerDesc
{
	const uint16_t* bt;   // [cout, 9 * cin] FP16, k = (ky*3 + kx)*cin + c
	const float* bias;    // [cout] FP32
	const uint16_t* in0;  // NHWC FP16
	const uint16_t* in1;  // optional skip NHWC FP16 (for concat layers 8 and 11)
	uint16_t* out;        // NHWC FP16
	uint32_t in_w, in_h;  // spatial dims of in0 (before optional 2x nearest upsample)
	uint32_t out_w, out_h;
	uint32_t cin0, cin1;  // cin = cin0 + cin1
	uint32_t cout;
	uint32_t stride;
	uint32_t upsample2x;  // 1 if in0 is nearest-2x upsampled on the fly
	uint32_t activation;  // 0 = ReLU, 1 = Sigmoid
};

struct Args
{
	uint32_t enabled;
	uint32_t in_w, in_h;
	uint32_t out_w, out_h;
	uint32_t proc_w, proc_h;
	uint32_t pad_w, pad_h;
	uint32_t disocc_w, disocc_h;
	float jitter_x, jitter_y;
	float exposure, inv_exposure;
	float reset;
	int32_t lut_off_x, lut_off_y;
	float render_w, render_h;

	// Replay inputs (read-only)
	const uint16_t* in_colour;            // [in_h, in_w, 3] FP16 linear
	const float* in_depth;                // [in_h, in_w] FP32
	const uint16_t* in_motion;            // [in_h, in_w, 2] FP16 (mx, my)
	const uint16_t* in_history;           // [out_h, out_w, 3] FP16 linear
	const uint16_t* in_temporal_tm1;      // [pad_h, pad_w, 4] FP16 in [0,1]
	const uint16_t* in_derivative_tm1;    // [pad_h, pad_w, 4] FP16 decoded YCoCg/instab
	const uint16_t* in_disocclusion_lq;   // [disocc_h, disocc_w] FP16

	// PreProcess outputs (written per frame)
	uint16_t* input_tensor;               // [pad_h, pad_w, 12] FP16 NHWC
	uint16_t* out_derivative;             // [pad_h, pad_w, 4] FP16
	uint8_t* out_nearest_offset;          // [pad_h, pad_w, 2] uint8 packed quad RG8

	// 14-layer AutoEncoderV1 descriptors (each layer writes its own dedicated buffer)
	LayerDesc layers[NUM_LAYERS];

	// Final HR upscaled linear RGB outputs (double buffered for ping-pong)
	uint16_t* out_colour[2];              // [out_h, out_w, 3] FP16 linear

	// Per-hardware-thread private MMA workspace (in mma_ordered_ranges)
	uint8_t* mma_workspace;
	uint32_t mma_workspace_slots;         // total hardware threads
	float* zero_tile;                     // M_TILE * N_TILE zeros (FP32)
};

// Exact IEEE-754 FP16 -> FP32 bit conversion (no libm, rv64imaf safe)
inline float fp16_to_fp32(uint16_t h)
{
	union Bits { float f; uint32_t u; };
	const uint32_t sign = uint32_t(h & 0x8000u) << 16;
	const uint32_t exp = (h >> 10) & 0x1Fu;
	const uint32_t mant = h & 0x03FFu;
	Bits b;
	if(exp == 0u)
	{
		if(mant == 0u)
		{
			b.u = sign;
		}
		else
		{
			// Subnormal: normalize
			uint32_t m = mant;
			uint32_t e = 127u - 14u;
			while((m & 0x0400u) == 0u) { m <<= 1; --e; }
			m &= 0x03FFu;
			b.u = sign | (e << 23) | (m << 13);
		}
	}
	else if(exp == 31u)
	{
		b.u = sign | 0x7F800000u | (mant << 13);
	}
	else
	{
		b.u = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
	}
	return b.f;
}

// Fast accurate expf(x) without libm (range reduction x = k*ln2 + r, degree-5 Taylor on |r| <= 0.347)
// Max relative error < 2e-6 across [-87, 88].
inline float fast_expf(float x)
{
	if(x < -87.0f) return 0.0f;
	if(x > 88.0f) return 1.65163625e38f;
	constexpr float INV_LN2 = 1.4426950408889634f;
	constexpr float LN2_HI  = 0.693145751953125f;
	constexpr float LN2_LO  = 1.4286068203094172e-6f;
	const float kf = x * INV_LN2;
	const int32_t k = int32_t(kf + (kf >= 0.0f ? 0.5f : -0.5f));
	const float r = (x - float(k) * LN2_HI) - float(k) * LN2_LO;
	// 1 + r + r^2/2 + r^3/6 + r^4/24 + r^5/120
	const float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * (0.041666668f + r * 0.008333334f))));
	union Bits { float f; uint32_t u; };
	Bits scale;
	scale.u = uint32_t(k + 127) << 23;
	return p * scale.f;
}

inline float fast_sigmoid(float x)
{
	if(x >= 0.0f)
	{
		const float e = fast_expf(-x);
		return 1.0f / (1.0f + e);
	}
	const float e = fast_expf(x);
	return e / (1.0f + e);
}

inline float fast_sqrtf(float x)
{
	if(x <= 0.0f) return 0.0f;
#ifdef __riscv
	float y;
	asm("fsqrt.s %0, %1" : "=f"(y) : "f"(x));
	return y;
#else
	return __builtin_sqrtf(x);
#endif
}

inline int32_t fast_floori(float x)
{
	const int32_t i = int32_t(x);
	return x < float(i) ? i - 1 : i;
}

inline float fast_abs(float x) { return x < 0.0f ? -x : x; }
inline float fast_min(float a, float b) { return a < b ? a : b; }
inline float fast_max(float a, float b) { return a > b ? a : b; }
inline float fast_clamp(float x, float lo, float hi) { return fast_min(fast_max(x, lo), hi); }
inline int32_t clampi(int32_t x, int32_t lo, int32_t hi) { return x < lo ? lo : (x > hi ? hi : x); }
inline float fast_mix(float a, float b, float t) { return a + (b - a) * t; }

inline uint32_t layer_out_w(uint32_t layer, uint32_t pad_w)
{
	switch(layer)
	{
	case 0: case 1: case 10: case 11: case 12: return pad_w / 2;
	case 2: case 3: case 7:  case 8:  case 9:  return pad_w / 4;
	case 4: case 5: case 6:                    return pad_w / 8;
	case 13:                                   return pad_w;
	default: return 0;
	}
}

inline uint32_t layer_out_h(uint32_t layer, uint32_t pad_h)
{
	switch(layer)
	{
	case 0: case 1: case 10: case 11: case 12: return pad_h / 2;
	case 2: case 3: case 7:  case 8:  case 9:  return pad_h / 4;
	case 4: case 5: case 6:                    return pad_h / 8;
	case 13:                                   return pad_h;
	default: return 0;
	}
}

} // namespace NssV1
