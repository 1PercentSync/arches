#pragma once
#include "stdafx.hpp"
#include "include.hpp"
#include "custom-instr.hpp"
#include "nss-v1.hpp"

// Arm NSS v1 Low device/native kernel:
//   1. PreProcess  (half-resolution 12-ch NHWC input tensor + YCoCg derivative + packed quad nearest-depth offset)
//   2. AutoEncoderV1 (14 x 3x3 Conv2d layers with real open-source FP16 weights on UnitMMA)
//   3. PostProcess (Low 4-tap sparse 2x2 KPN + bilinear history warp + AABB clamp + Karis temporal accumulation)

namespace NssV1 {

constexpr float EPS_F = 1e-7f;
constexpr float MAX_FP16_F = 65504.0f;

struct Vec2 { float x, y; };
struct Vec3 { float x, y, z; };
struct Vec4 { float x, y, z, w; };

inline Vec3 safe_colour(Vec3 c)
{
	return { fast_clamp(c.x, 0.0f, MAX_FP16_F), fast_clamp(c.y, 0.0f, MAX_FP16_F), fast_clamp(c.z, 0.0f, MAX_FP16_F) };
}

inline Vec3 karis_tonemap(Vec3 c)
{
	c = safe_colour(c);
	const float m = fast_max(fast_max(c.x, c.y), c.z);
	const float inv = 1.0f / (1.0f + m);
	return { fast_clamp(c.x * inv, 0.0f, 1.0f), fast_clamp(c.y * inv, 0.0f, 1.0f), fast_clamp(c.z * inv, 0.0f, 1.0f) };
}

inline Vec3 karis_inverse(Vec3 c)
{
	c.x = fast_clamp(c.x, 0.0f, 1.0f - EPS_F);
	c.y = fast_clamp(c.y, 0.0f, 1.0f - EPS_F);
	c.z = fast_clamp(c.z, 0.0f, 1.0f - EPS_F);
	const float m = fast_max(fast_max(c.x, c.y), c.z);
	const float inv = 1.0f / fast_max(1.0f - m, EPS_F);
	return { c.x * inv, c.y * inv, c.z * inv };
}

inline int32_t reflect_idx(int32_t c, int32_t sz)
{
	if(c < 0) return -c - 1;
	if(c >= sz) return 2 * sz - c - 1;
	return c;
}

inline Vec3 load_fp16_rgb(const uint16_t* tex, int32_t w, int32_t h, int32_t x, int32_t y)
{
	x = clampi(x, 0, w - 1);
	y = clampi(y, 0, h - 1);
	const uint16_t* p = tex + (size_t(y) * w + x) * 3u;
	return { fp16_to_fp32(p[0]), fp16_to_fp32(p[1]), fp16_to_fp32(p[2]) };
}

inline Vec4 load_fp16_rgba(const uint16_t* tex, int32_t w, int32_t h, int32_t x, int32_t y)
{
	x = clampi(x, 0, w - 1);
	y = clampi(y, 0, h - 1);
	const uint16_t* p = tex + (size_t(y) * w + x) * 4u;
	return { fp16_to_fp32(p[0]), fp16_to_fp32(p[1]), fp16_to_fp32(p[2]), fp16_to_fp32(p[3]) };
}

inline Vec2 load_fp16_rg(const uint16_t* tex, int32_t w, int32_t h, int32_t x, int32_t y)
{
	x = clampi(x, 0, w - 1);
	y = clampi(y, 0, h - 1);
	const uint16_t* p = tex + (size_t(y) * w + x) * 2u;
	return { fp16_to_fp32(p[0]), fp16_to_fp32(p[1]) };
}

inline float sample_bilinear_r16(const uint16_t* tex, int32_t w, int32_t h, float u, float v, bool clamp_edge)
{
	const float px = u * float(w) - 0.5f;
	const float py = v * float(h) - 0.5f;
	const int32_t x0 = fast_floori(px), y0 = fast_floori(py);
	const float fx = px - float(x0), fy = py - float(y0);
	const float wx[2] = { 1.0f - fx, fx };
	const float wy[2] = { 1.0f - fy, fy };
	float acc = 0.0f;
	for(int dy = 0; dy < 2; ++dy)
	{
		const int32_t yy = y0 + dy;
		const bool y_ok = (yy >= 0 && yy < h);
		if(!clamp_edge && !y_ok) continue;
		const int32_t cy = clampi(yy, 0, h - 1);
		for(int dx = 0; dx < 2; ++dx)
		{
			const int32_t xx = x0 + dx;
			const bool x_ok = (xx >= 0 && xx < w);
			if(!clamp_edge && !x_ok) continue;
			const int32_t cx = clampi(xx, 0, w - 1);
			acc += fp16_to_fp32(tex[size_t(cy) * w + cx]) * (wx[dx] * wy[dy]);
		}
	}
	return acc;
}

inline Vec3 sample_bilinear_rgb16(const uint16_t* tex, int32_t w, int32_t h, float u, float v, bool clamp_edge)
{
	const float px = u * float(w) - 0.5f;
	const float py = v * float(h) - 0.5f;
	const int32_t x0 = fast_floori(px), y0 = fast_floori(py);
	const float fx = px - float(x0), fy = py - float(y0);
	const float wx[2] = { 1.0f - fx, fx };
	const float wy[2] = { 1.0f - fy, fy };
	Vec3 acc{0.0f, 0.0f, 0.0f};
	for(int dy = 0; dy < 2; ++dy)
	{
		const int32_t yy = y0 + dy;
		if(!clamp_edge && (yy < 0 || yy >= h)) continue;
		const int32_t cy = clampi(yy, 0, h - 1);
		for(int dx = 0; dx < 2; ++dx)
		{
			const int32_t xx = x0 + dx;
			if(!clamp_edge && (xx < 0 || xx >= w)) continue;
			const int32_t cx = clampi(xx, 0, w - 1);
			const float wt = wx[dx] * wy[dy];
			const uint16_t* p = tex + (size_t(cy) * w + cx) * 3u;
			acc.x += fp16_to_fp32(p[0]) * wt;
			acc.y += fp16_to_fp32(p[1]) * wt;
			acc.z += fp16_to_fp32(p[2]) * wt;
		}
	}
	return acc;
}

inline Vec4 sample_bilinear_rgba16(const uint16_t* tex, int32_t w, int32_t h, float u, float v, bool clamp_edge)
{
	const float px = u * float(w) - 0.5f;
	const float py = v * float(h) - 0.5f;
	const int32_t x0 = fast_floori(px), y0 = fast_floori(py);
	const float fx = px - float(x0), fy = py - float(y0);
	const float wx[2] = { 1.0f - fx, fx };
	const float wy[2] = { 1.0f - fy, fy };
	Vec4 acc{0.0f, 0.0f, 0.0f, 0.0f};
	for(int dy = 0; dy < 2; ++dy)
	{
		const int32_t yy = y0 + dy;
		if(!clamp_edge && (yy < 0 || yy >= h)) continue;
		const int32_t cy = clampi(yy, 0, h - 1);
		for(int dx = 0; dx < 2; ++dx)
		{
			const int32_t xx = x0 + dx;
			if(!clamp_edge && (xx < 0 || xx >= w)) continue;
			const int32_t cx = clampi(xx, 0, w - 1);
			const float wt = wx[dx] * wy[dy];
			const uint16_t* p = tex + (size_t(cy) * w + cx) * 4u;
			acc.x += fp16_to_fp32(p[0]) * wt;
			acc.y += fp16_to_fp32(p[1]) * wt;
			acc.z += fp16_to_fp32(p[2]) * wt;
			acc.w += fp16_to_fp32(p[3]) * wt;
		}
	}
	return acc;
}

// 4x4 depth dilation matching FindNearestDepth_4x4_FromPixel in 1_pre_process_shared.h
inline void find_nearest_depth_4x4(
	const float* depth_tex, int32_t w, int32_t h, int32_t px, int32_t py,
	float& nearest_depth, int32_t& off_x, int32_t& off_y)
{
	const int32_t cx = clampi(px, 0, w - 1);
	const int32_t cy = clampi(py, 0, h - 1);
	float best_d = depth_tex[size_t(cy) * w + cx];
	int32_t bx = 0, by = 0;
	for(int32_t dy = -1; dy <= 2; ++dy)
	{
		const int32_t sy = py + dy;
		if(sy < 0 || sy >= h) continue;
		for(int32_t dx = -1; dx <= 2; ++dx)
		{
			const int32_t sx = px + dx;
			if(sx < 0 || sx >= w) continue;
			const float d = depth_tex[size_t(sy) * w + sx];
			if(d <= best_d)
			{
				best_d = d;
				bx = dx;
				by = dy;
			}
		}
	}
	nearest_depth = best_d;
	off_x = bx;
	off_y = by;
}

inline Vec2 load_motion_thresh(const uint16_t* motion_tex, int32_t w, int32_t h, int32_t x, int32_t y)
{
	Vec2 v = load_fp16_rg(motion_tex, w, h, x, y);
	if(v.x * v.x + v.y * v.y <= 0.01f) { v.x = 0.0f; v.y = 0.0f; }
	return v;
}

inline Vec3 rgb_to_ycocg(Vec3 rgb)
{
	const float co = rgb.x - rgb.z;
	const float t  = rgb.z + co * 0.5f;
	const float cg = rgb.y - t;
	const float y  = t + cg * 0.5f;
	return { y, co, cg };
}

inline Vec3 load_deriv_ycocg(const Args& a, int32_t x, int32_t y)
{
	const int32_t rx = reflect_idx(x, int32_t(a.in_w));
	const int32_t ry = reflect_idx(y, int32_t(a.in_h));
	Vec3 c = load_fp16_rgb(a.in_colour, int32_t(a.in_w), int32_t(a.in_h), rx, ry);
	c.x = fast_sqrtf(fast_max(c.x * a.exposure, 0.0f));
	c.y = fast_sqrtf(fast_max(c.y * a.exposure, 0.0f));
	c.z = fast_sqrtf(fast_max(c.z * a.exposure, 0.0f));
	return rgb_to_ycocg(c);
}

inline float deriv_delta(Vec3 a, Vec3 b)
{
	const float dy  = a.x - b.x;
	const float dco = a.y - b.y;
	const float dcg = a.z - b.z;
	return fast_sqrtf(dy * dy + 1.5625f * (dco * dco + dcg * dcg));
}

inline uint8_t encode_offset_nibble(int32_t ox, int32_t oy)
{
	ox = clampi(ox, -1, 2);
	oy = clampi(oy, -1, 2);
	return uint8_t(((oy + 1) << 2) | (ox + 1));
}

// Stage 1: NSS v1 Low PreProcess (runs over padded half-resolution grid pad_w x pad_h)
__attribute__((noinline))
inline void nss_preprocess_pixel(const Args& a, uint32_t idx)
{
	const int32_t pw = int32_t(a.pad_w), ph = int32_t(a.pad_h);
	const int32_t proc_w = int32_t(a.proc_w), proc_h = int32_t(a.proc_h);
	const int32_t in_w = int32_t(a.in_w), in_h = int32_t(a.in_h);
	const int32_t out_w = int32_t(a.out_w), out_h = int32_t(a.out_h);
	const int32_t px = int32_t(idx % uint32_t(pw));
	const int32_t py = int32_t(idx / uint32_t(pw));

	const int32_t proc_x = reflect_idx(px, proc_w);
	const int32_t proc_y = reflect_idx(py, proc_h);
	// ProcessCoordToInputCoord for half-res (scale = 0.5, inv_scale = 2.0): floor((proc + 0.5) * 2) = proc * 2 + 1
	const int32_t ref_x = clampi(proc_x * 2 + 1, 0, in_w - 1);
	const int32_t ref_y = clampi(proc_y * 2 + 1, 0, in_h - 1);

	const float inv_in_w = 1.0f / float(in_w);
	const float inv_in_h = 1.0f / float(in_h);
	const float inv_pad_w = 1.0f / float(pw);
	const float inv_pad_h = 1.0f / float(ph);

	const float uv_x = (float(ref_x) + 0.5f) * inv_in_w;
	const float uv_y = (float(ref_y) + 0.5f) * inv_in_h;
	const float uv_pad_x = (float(px) + 0.5f) * inv_pad_w;
	const float uv_pad_y = (float(py) + 0.5f) * inv_pad_h;

	float depth_dilated = 0.0f;
	int32_t nox = 0, noy = 0;
	find_nearest_depth_4x4(a.in_depth, in_w, in_h, ref_x, ref_y, depth_dilated, nox, noy);
	const Vec2 motion = load_motion_thresh(a.in_motion, in_w, in_h, ref_x + nox, ref_y + noy);

	const float unjit_u = uv_x - a.jitter_x * inv_in_w;
	const float unjit_v = uv_y - a.jitter_y * inv_in_h;
	const float reproj_pad_u = uv_pad_x - (motion.x * 0.5f) * inv_pad_w;
	const float reproj_pad_v = uv_pad_y - (motion.y * 0.5f) * inv_pad_h;

	// Disocclusion mask (sampled from offline-precomputed LQ disocclusion mask)
	const float disocc_u = (float(proc_x) + 0.5f) / float(proc_w);
	const float disocc_v = (float(proc_y) + 0.5f) / float(proc_h);
	const float disocc = sample_bilinear_r16(a.in_disocclusion_lq, int32_t(a.disocc_w), int32_t(a.disocc_h), disocc_u, disocc_v, true);

	// Unjittered Karis-tonemapped color
	Vec3 raw_col = sample_bilinear_rgb16(a.in_colour, in_w, in_h, unjit_u, unjit_v, true);
	raw_col.x *= a.exposure; raw_col.y *= a.exposure; raw_col.z *= a.exposure;
	const Vec3 unjit_col = karis_tonemap(raw_col);

	// AverageWarpedHistory2x2 + quad nearest depth offsets (computed in one pass over the 2x2 LR quad!)
	const int32_t base_x = clampi(proc_x * 2, 0, in_w - 1);
	const int32_t base_y = clampi(proc_y * 2, 0, in_h - 1);
	Vec3 hist_acc{0.0f, 0.0f, 0.0f};
	int32_t q_ox[4], q_oy[4];
	for(int ly = 0; ly < 2; ++ly)
	{
		const int32_t iy = clampi(base_y + ly, 0, in_h - 1);
		for(int lx = 0; lx < 2; ++lx)
		{
			const int32_t ix = clampi(base_x + lx, 0, in_w - 1);
			const int lane = ly * 2 + lx;
			float ld = 0.0f;
			find_nearest_depth_4x4(a.in_depth, in_w, in_h, ix, iy, ld, q_ox[lane], q_oy[lane]);
			const Vec2 lm = load_motion_thresh(a.in_motion, in_w, in_h, ix + q_ox[lane], iy + q_oy[lane]);
			const float ru = (float(ix) + 0.5f - lm.x) * inv_in_w;
			const float rv = (float(iy) + 0.5f - lm.y) * inv_in_h;
			Vec3 h = sample_bilinear_rgb16(a.in_history, out_w, out_h, ru, rv, false);
			h.x *= a.exposure; h.y *= a.exposure; h.z *= a.exposure;
			h = karis_tonemap(h);
			hist_acc.x += h.x; hist_acc.y += h.y; hist_acc.z += h.z;
		}
	}
	const Vec3 warped_hist{ hist_acc.x * 0.25f, hist_acc.y * 0.25f, hist_acc.z * 0.25f };

	// YCoCg luma derivative (half-res Low/Mid variant matching 1_pre_process_shared.h)
	const Vec4 dtm1 = sample_bilinear_rgba16(a.in_derivative_tm1, pw, ph, reproj_pad_u, reproj_pad_v, false);
	const bool uninit = (fast_abs(dtm1.x) + fast_abs(dtm1.y) + fast_abs(dtm1.z) + fast_abs(dtm1.w)) < 1e-4f;
	const Vec3 yc_c = load_deriv_ycocg(a, ref_x, ref_y);
	const Vec3 yc_n = load_deriv_ycocg(a, ref_x, ref_y - 1);
	const Vec3 yc_s = load_deriv_ycocg(a, ref_x, ref_y + 1);
	const Vec3 yc_e = load_deriv_ycocg(a, ref_x + 1, ref_y);
	const Vec3 yc_w = load_deriv_ycocg(a, ref_x - 1, ref_y);
	const float dc = deriv_delta(yc_c, {dtm1.x, dtm1.y, dtm1.z});
	const float dn = deriv_delta(yc_c, yc_n);
	const float ds = deriv_delta(yc_c, yc_s);
	const float de = deriv_delta(yc_c, yc_e);
	const float dw = deriv_delta(yc_c, yc_w);
	const float sd_sum = dn + ds + de + dw;
	const float sd_max = fast_max(fast_max(dn, ds), fast_max(de, dw));
	const float prev_instab = dtm1.w;

	// Half-res temporal moire & flat flicker checks (step = 2 in LR, 1 in padded)
	const Vec3 yc_tn = load_deriv_ycocg(a, ref_x, ref_y - 2);
	const Vec3 yc_ts = load_deriv_ycocg(a, ref_x, ref_y + 2);
	const Vec3 yc_te = load_deriv_ycocg(a, ref_x + 2, ref_y);
	const Vec3 yc_tw = load_deriv_ycocg(a, ref_x - 2, ref_y);
	const Vec4 dtm1_n = sample_bilinear_rgba16(a.in_derivative_tm1, pw, ph, reproj_pad_u, reproj_pad_v - inv_pad_h, false);
	const Vec4 dtm1_s = sample_bilinear_rgba16(a.in_derivative_tm1, pw, ph, reproj_pad_u, reproj_pad_v + inv_pad_h, false);
	const Vec4 dtm1_e = sample_bilinear_rgba16(a.in_derivative_tm1, pw, ph, reproj_pad_u + inv_pad_w, reproj_pad_v, false);
	const Vec4 dtm1_w = sample_bilinear_rgba16(a.in_derivative_tm1, pw, ph, reproj_pad_u - inv_pad_w, reproj_pad_v, false);
	const float d_tn = deriv_delta(yc_tn, {dtm1_n.x, dtm1_n.y, dtm1_n.z});
	const float d_ts = deriv_delta(yc_ts, {dtm1_s.x, dtm1_s.y, dtm1_s.z});
	const float d_te = deriv_delta(yc_te, {dtm1_e.x, dtm1_e.y, dtm1_e.z});
	const float d_tw = deriv_delta(yc_tw, {dtm1_w.x, dtm1_w.y, dtm1_w.z});
	const float r_tn = deriv_delta(yc_c, yc_tn);
	const float r_ts = deriv_delta(yc_c, yc_ts);
	const float r_te = deriv_delta(yc_c, yc_te);
	const float r_tw = deriv_delta(yc_c, yc_tw);

	const float temp_moire_max = fast_max(fast_max(dc, d_tn), fast_max(fast_max(d_ts, d_te), d_tw));
	const float cur_moire_range = fast_max(fast_max(r_tn, r_ts), fast_max(r_te, r_tw));
	const float flat_temp_min = fast_min(fast_min(dc, d_tn), fast_min(fast_min(d_ts, d_te), d_tw));

	const float spatial_support = fast_max(sd_sum - sd_max, 0.0f) * (1.0f / 3.0f);
	const float supp_instab = fast_mix(dc, spatial_support, 0.30f) * 0.75f;

	const float moire_t_gate = fast_clamp((temp_moire_max - 0.10f) / 0.20f, 0.0f, 1.0f);
	const float moire_entry  = fast_clamp((cur_moire_range - 0.99f) / 0.009f, 0.0f, 1.0f) * moire_t_gate * 0.50f;
	const float flat_t_gate  = fast_clamp((flat_temp_min - 0.015f) / 0.015f, 0.0f, 1.0f);
	const float flat_r_gate  = 1.0f - fast_clamp((cur_moire_range - 0.040f) / 0.080f, 0.0f, 1.0f);
	const float flat_b_bias  = (-0.75f * yc_c.y) - (0.5f * yc_c.z);
	const float flat_b_gate  = fast_clamp((flat_b_bias - 0.220f) / 0.080f, 0.0f, 1.0f);
	const float flat_l_gate  = fast_clamp((yc_c.x - 0.450f) / 0.10f, 0.0f, 1.0f) * (1.0f - fast_clamp((yc_c.x - 1.050f) / 0.20f, 0.0f, 1.0f));
	const float flat_rgb_b   = yc_c.x - 0.5f * (yc_c.y + yc_c.z);
	const float flat_rb_gate = fast_clamp((flat_rgb_b - 0.800f) / 0.10f, 0.0f, 1.0f) * (1.0f - fast_clamp((flat_rgb_b - 1.400f) / 0.20f, 0.0f, 1.0f));
	const float flat_entry   = flat_t_gate * flat_r_gate * flat_b_gate * flat_l_gate * flat_rb_gate * 0.75f;

	const float recall_exc = fast_max(supp_instab - prev_instab, 0.0f);
	const float recall_sc  = fast_clamp((supp_instab - 0.065f) / 0.355f, 0.0f, 1.0f);
	const float exc_sc     = fast_clamp((recall_exc - 0.025f) / 0.135f, 0.0f, 1.0f);
	const float mean_gate  = fast_clamp((supp_instab - 0.070f) / 0.160f, 0.0f, 1.0f);
	float raw_entry = fast_sqrtf(recall_sc) * fast_sqrtf(exc_sc) * mean_gate;
	raw_entry = fast_max(raw_entry, fast_max(moire_entry, flat_entry));

	const float sus_heat = fast_clamp((prev_instab - 0.110f) / 0.100f, 0.0f, 1.0f);
	const float sus_supp = fast_mix(prev_instab, supp_instab, 0.30f);
	const float sus_flr  = fast_mix(0.177f, 0.157f, sus_heat);
	const float sus_ceil = fast_mix(0.330f, 0.305f, sus_heat);
	float sus_gate = fast_clamp((sus_supp - sus_flr) / (sus_ceil - sus_flr), 0.0f, 1.0f);
	sus_gate *= sus_gate;
	float hot_hold = fast_clamp((prev_instab - 0.180f) / 0.100f, 0.0f, 1.0f);
	hot_hold *= hot_hold;
	const float carry_gate = fast_max(sus_gate, hot_hold * 0.12f);
	const float raw_sustain = prev_instab * carry_gate * 0.80f;
	const float raw_instab = fast_max(raw_entry, raw_sustain);

	const float decay_gate = fast_max(sus_gate, sus_heat * sus_heat * 0.50f);
	const float fall_alpha = fast_mix(0.24f, 0.05f, decay_gate);
	const float rise_alpha = fast_mix(0.08f, 0.22f, fast_sqrtf(recall_sc * mean_gate));
	const float instab_alpha = raw_instab > prev_instab ? rise_alpha : fall_alpha;
	const float filt_instab = fast_mix(prev_instab, raw_instab, instab_alpha);
	const float out_alpha = filt_instab > prev_instab ? 0.75f : 0.80f;
	float vis_instab = fast_mix(prev_instab, filt_instab, out_alpha);
	vis_instab = fast_max(vis_instab, fast_max(moire_entry, flat_entry));

	const float reset_hist = (disocc > 0.01f || uninit) ? 1.0f : 0.0f;
	const float instability = vis_instab * (1.0f - reset_hist);

	// Warped feedback (reset to 0 when disoccluded)
	Vec4 fb = sample_bilinear_rgba16(a.in_temporal_tm1, pw, ph, reproj_pad_u, reproj_pad_v, false);
	if(disocc > 0.01f) fb = {0.0f, 0.0f, 0.0f, 0.0f};

	// Motion detector
	const float inv_rw = 1.0f / a.render_w, inv_rh = 1.0f / a.render_h;
	const float k_min = fast_sqrtf(inv_rw * inv_rw + inv_rh * inv_rh);
	const float k_max = 200.0f * k_min;
	const float mnx = motion.x * inv_rw, mny = motion.y * inv_rh;
	const float mlen = fast_sqrtf(mnx * mnx + mny * mny);
	const float motion_det = fast_sqrtf((fast_clamp(mlen, k_min, k_max) - k_min) / fast_max(k_max - k_min, EPS_F));

	// Write 12-channel NHWC FP16 input tensor
	uint16_t* dst = a.input_tensor + size_t(idx) * 12u;
	dst[0]  = fp32_to_fp16(warped_hist.x);
	dst[1]  = fp32_to_fp16(warped_hist.y);
	dst[2]  = fp32_to_fp16(warped_hist.z);
	dst[3]  = fp32_to_fp16(unjit_col.x);
	dst[4]  = fp32_to_fp16(unjit_col.y);
	dst[5]  = fp32_to_fp16(unjit_col.z);
	dst[6]  = fp32_to_fp16(motion_det);
	dst[7]  = fp32_to_fp16(fb.x);
	dst[8]  = fp32_to_fp16(fb.y);
	dst[9]  = fp32_to_fp16(fb.z);
	dst[10] = fp32_to_fp16(fb.w);
	dst[11] = fp32_to_fp16(instability);

	// Write auxiliary outputs (out_derivative and RG8 packed quad nearest-depth offsets)
	uint16_t* d_out = a.out_derivative + size_t(idx) * 4u;
	uint8_t* o_out = a.out_nearest_offset + size_t(idx) * 2u;
	if(px < proc_w && py < proc_h)
	{
		d_out[0] = fp32_to_fp16(yc_c.x);
		d_out[1] = fp32_to_fp16(yc_c.y);
		d_out[2] = fp32_to_fp16(yc_c.z);
		d_out[3] = fp32_to_fp16(filt_instab * (1.0f - reset_hist));
		o_out[0] = uint8_t(encode_offset_nibble(q_ox[0], q_oy[0]) | (encode_offset_nibble(q_ox[1], q_oy[1]) << 4));
		o_out[1] = uint8_t(encode_offset_nibble(q_ox[2], q_oy[2]) | (encode_offset_nibble(q_ox[3], q_oy[3]) << 4));
	}
	else
	{
		d_out[0] = d_out[1] = d_out[2] = d_out[3] = 0u;
		o_out[0] = o_out[1] = 0u;
	}
}

// Stage 2: One spatial tile (up to M_TILE=8 pixels) of a 3x3 Conv2d layer using UnitMMA.
// Division-free tap-chunked im2col with 64-bit bulk copies (all layer cin0/cin1 are multiples of 4 and cin <= 64).
__attribute__((noinline))
inline void nss_conv_layer_tile(const Args& a, uint32_t layer_idx, uint32_t tile_idx, uint32_t ws_slot)
{
	static constexpr int8_t kTapDy[9] = {-1, -1, -1,  0, 0, 0,  1, 1, 1};
	static constexpr int8_t kTapDx[9] = {-1,  0,  1, -1, 0, 1, -1, 0, 1};

	const LayerDesc& L = a.layers[layer_idx];
	const uint32_t total_px = L.out_w * L.out_h;
	const uint32_t px0 = tile_idx * M_TILE;
	if(px0 >= total_px) return;
	const uint32_t m_rem = (total_px - px0 < M_TILE) ? (total_px - px0) : M_TILE;

	uint8_t* ws = a.mma_workspace + size_t(ws_slot) * WS_STRIDE;
	uint16_t* ws_a = reinterpret_cast<uint16_t*>(ws);
	float* ws_d = reinterpret_cast<float*>(ws + WS_A_BYTES);

	const uint32_t cin = L.cin0 + L.cin1;
	const uint32_t k_total = 9u * cin;
	const uint32_t taps_per_chunk = K_TILE / cin; // >= 1 since cin <= 64
	const uint32_t cin0_q = L.cin0 >> 2;
	const uint32_t cin1_q = L.cin1 >> 2;
	const uint32_t cin_q  = cin >> 2;
	const int32_t eff_w = int32_t(L.upsample2x ? L.in_w * 2u : L.in_w);
	const int32_t eff_h = int32_t(L.upsample2x ? L.in_h * 2u : L.in_h);
	const int32_t stride_i = int32_t(L.stride);

	// Precompute spatial coordinates of this tile's pixels once (avoid divisions in inner loops)
	int32_t px_ix[M_TILE], px_iy[M_TILE];
	uint32_t ox_cur = px0 % L.out_w;
	uint32_t oy_cur = px0 / L.out_w;
	for(uint32_t mi = 0; mi < m_rem; ++mi)
	{
		px_ix[mi] = int32_t(ox_cur) * stride_i;
		px_iy[mi] = int32_t(oy_cur) * stride_i;
		if(++ox_cur == L.out_w) { ox_cur = 0; ++oy_cur; }
	}

	const uint32_t n_rem = L.cout; // <= N_TILE (64) for every NSS v1 Low layer
	for(uint32_t tap0 = 0; tap0 < 9u; tap0 += taps_per_chunk)
	{
		const uint32_t tap_end = (tap0 + taps_per_chunk < 9u) ? (tap0 + taps_per_chunk) : 9u;
		const uint32_t k0 = tap0 * cin;
		const uint32_t k_rem = (tap_end - tap0) * cin;

		// Pack A[m_rem, k_rem] FP16 into private workspace using 64-bit stores
		for(uint32_t mi = 0; mi < m_rem; ++mi)
		{
			uint64_t* dst64 = reinterpret_cast<uint64_t*>(ws_a + size_t(mi) * k_rem);
			const int32_t bx = px_ix[mi];
			const int32_t by = px_iy[mi];
			for(uint32_t tap = tap0; tap < tap_end; ++tap)
			{
				const int32_t iy = by + kTapDy[tap];
				const int32_t ix = bx + kTapDx[tap];
				if(ix < 0 || ix >= eff_w || iy < 0 || iy >= eff_h)
				{
					volatile uint64_t* z = dst64;
					for(uint32_t q = 0; q < cin_q; ++q) z[q] = 0ull;
					dst64 += cin_q;
				}
				else
				{
					const int32_t sx = L.upsample2x ? (ix >> 1) : ix;
					const int32_t sy = L.upsample2x ? (iy >> 1) : iy;
					const uint64_t* s0 = reinterpret_cast<const uint64_t*>(
						L.in0 + (size_t(sy) * L.in_w + uint32_t(sx)) * L.cin0);
					// Issue up to 8 64-bit loads in flight to hide L1/L2 latency
					uint32_t q = 0;
					for(; q + 8u <= cin0_q; q += 8u)
					{
						const uint64_t v0 = s0[q], v1 = s0[q+1], v2 = s0[q+2], v3 = s0[q+3];
						const uint64_t v4 = s0[q+4], v5 = s0[q+5], v6 = s0[q+6], v7 = s0[q+7];
						dst64[0] = v0; dst64[1] = v1; dst64[2] = v2; dst64[3] = v3;
						dst64[4] = v4; dst64[5] = v5; dst64[6] = v6; dst64[7] = v7;
						dst64 += 8;
					}
					for(; q + 4u <= cin0_q; q += 4u)
					{
						const uint64_t v0 = s0[q], v1 = s0[q+1], v2 = s0[q+2], v3 = s0[q+3];
						dst64[0] = v0; dst64[1] = v1; dst64[2] = v2; dst64[3] = v3;
						dst64 += 4;
					}
					for(; q < cin0_q; ++q) *dst64++ = s0[q];
					if(cin1_q)
					{
						const uint64_t* s1 = reinterpret_cast<const uint64_t*>(
							L.in1 + (size_t(iy) * uint32_t(eff_w) + uint32_t(ix)) * L.cin1);
						for(uint32_t q1 = 0; q1 < cin1_q; q1 += 8u)
						{
							const uint64_t v0 = s1[q1], v1 = s1[q1+1], v2 = s1[q1+2], v3 = s1[q1+3];
							const uint64_t v4 = s1[q1+4], v5 = s1[q1+5], v6 = s1[q1+6], v7 = s1[q1+7];
							dst64[0] = v0; dst64[1] = v1; dst64[2] = v2; dst64[3] = v3;
							dst64[4] = v4; dst64[5] = v5; dst64[6] = v6; dst64[7] = v7;
							dst64 += 8;
						}
					}
				}
			}
		}

		const float* c_ptr = (tap0 == 0u) ? a.zero_tile : ws_d;
		const uint32_t status = mma(ws_a, L.bt + k0, c_ptr, ws_d,
			m_rem, n_rem, k_rem, k_rem, k_total, n_rem, n_rem);
		mma_wait(status);
	}

	// Epilogue: prefetch 8 floats (1 full 32B sector) + bias at a time to hide DRAM latency after write_ack
	for(uint32_t mi = 0; mi < m_rem; ++mi)
	{
		const float* d_row = ws_d + size_t(mi) * n_rem;
		uint64_t* out64 = reinterpret_cast<uint64_t*>(L.out + size_t(px0 + mi) * n_rem);
		uint32_t ni = 0;
		for(; ni + 8u <= n_rem; ni += 8u)
		{
			const float d0 = d_row[ni+0], d1 = d_row[ni+1], d2 = d_row[ni+2], d3 = d_row[ni+3];
			const float d4 = d_row[ni+4], d5 = d_row[ni+5], d6 = d_row[ni+6], d7 = d_row[ni+7];
			const float b0 = L.bias[ni+0], b1 = L.bias[ni+1], b2 = L.bias[ni+2], b3 = L.bias[ni+3];
			const float b4 = L.bias[ni+4], b5 = L.bias[ni+5], b6 = L.bias[ni+6], b7 = L.bias[ni+7];
			float v[8] = { d0+b0, d1+b1, d2+b2, d3+b3, d4+b4, d5+b5, d6+b6, d7+b7 };
			uint16_t h[8];
			if(L.activation == 0u)
			{
				for(int j = 0; j < 8; ++j) h[j] = fp32_to_fp16(v[j] > 0.0f ? v[j] : 0.0f);
			}
			else
			{
				for(int j = 0; j < 8; ++j) h[j] = fp32_to_fp16(fast_sigmoid(v[j]));
			}
			out64[ni >> 2] = uint64_t(h[0]) | (uint64_t(h[1]) << 16) |
				(uint64_t(h[2]) << 32) | (uint64_t(h[3]) << 48);
			out64[(ni >> 2) + 1u] = uint64_t(h[4]) | (uint64_t(h[5]) << 16) |
				(uint64_t(h[6]) << 32) | (uint64_t(h[7]) << 48);
		}
		for(; ni < n_rem; ni += 4u)
		{
			const float d0 = d_row[ni+0], d1 = d_row[ni+1], d2 = d_row[ni+2], d3 = d_row[ni+3];
			const float b0 = L.bias[ni+0], b1 = L.bias[ni+1], b2 = L.bias[ni+2], b3 = L.bias[ni+3];
			float v[4] = { d0+b0, d1+b1, d2+b2, d3+b3 };
			uint16_t h[4];
			if(L.activation == 0u)
				for(int j = 0; j < 4; ++j) h[j] = fp32_to_fp16(v[j] > 0.0f ? v[j] : 0.0f);
			else
				for(int j = 0; j < 4; ++j) h[j] = fp32_to_fp16(fast_sigmoid(v[j]));
			out64[ni >> 2] = uint64_t(h[0]) | (uint64_t(h[1]) << 16) |
				(uint64_t(h[2]) << 32) | (uint64_t(h[3]) << 48);
		}
	}
}

// Stage 2 (M2.7 scratchpad path): TM-cooperative 3x3 Conv2d using 64 KB TM scratchpad + tm_barrier().
// Layout inside scratch_base() (56 KB <= 64 KB, every region 128-byte aligned):
//   [0,     49152): 4 concurrent tiles x 12 KB (per tile g: A[g] 4 KB + D[g] 8 KB), feeding 4 MMA engines
//   [49152, 57344): shared Bt weight chunk (64 x 64 FP16 = 8 KB), reused by all 4 tiles in the TM
// All 4 operands (A, Bt, C/null, D) stay 100% in scratchpad during GEMM -> zero L1/DRAM workspace traffic.
constexpr uint32_t SCRATCH_TILES_PER_TM = 4u;
constexpr uint32_t SCRATCH_BT_OFFSET    = SCRATCH_TILES_PER_TM * WS_STRIDE; // 49152 B
constexpr uint32_t SCRATCH_BT_BYTES     = N_TILE * K_TILE * sizeof(uint16_t); // 8192 B
static_assert(SCRATCH_BT_OFFSET + SCRATCH_BT_BYTES <= Scratchpad::BYTES, "NSS scratchpad layout exceeds 64 KB");

__attribute__((noinline))
inline void nss_conv_layer_scratch(
	const Args& a, uint32_t layer_idx,
	uint32_t tm_rank, uint32_t num_nss_tms,
	uint32_t tm_lane, uint32_t tm_workers)
{
	static constexpr int8_t kTapDy[9] = {-1, -1, -1,  0, 0, 0,  1, 1, 1};
	static constexpr int8_t kTapDx[9] = {-1,  0,  1, -1, 0, 1, -1, 0, 1};

	const LayerDesc& L = a.layers[layer_idx];
	const uint32_t total_px = L.out_w * L.out_h;
	const uint32_t total_tiles = (total_px + M_TILE - 1u) / M_TILE;
	if(tm_rank >= total_tiles) return;

	uint8_t* sb = scratch_base();
	uint16_t* sb_bt = reinterpret_cast<uint16_t*>(sb + SCRATCH_BT_OFFSET);

	const uint32_t cin = L.cin0 + L.cin1;
	const uint32_t cout = L.cout;
	const uint32_t k_total = 9u * cin;
	const uint32_t taps_per_chunk = K_TILE / cin; // >= 1 since cin <= 64
	const uint32_t cin0_q = L.cin0 >> 2;
	const uint32_t cin1_q = L.cin1 >> 2;
	const uint32_t cin_q  = cin >> 2;
	const int32_t eff_w = int32_t(L.upsample2x ? L.in_w * 2u : L.in_w);
	const int32_t eff_h = int32_t(L.upsample2x ? L.in_h * 2u : L.in_h);
	const int32_t stride_i = int32_t(L.stride);

	// Spread tiles TM-first across all NSS TMs so small layers utilize every TM evenly.
	// Every thread in this TM sees the exact same tm_rank -> exact same batch and tm_barrier() count.
	const uint32_t tile_step = SCRATCH_TILES_PER_TM * num_nss_tms;
	const uint32_t issuer_stride = (tm_workers >= SCRATCH_TILES_PER_TM) ? (tm_workers / SCRATCH_TILES_PER_TM) : 0u;

	for(uint32_t base_tile = tm_rank; base_tile < total_tiles; base_tile += tile_step)
	{
		uint32_t t_px0[SCRATCH_TILES_PER_TM];
		uint32_t t_mrem[SCRATCH_TILES_PER_TM];
		for(uint32_t g = 0; g < SCRATCH_TILES_PER_TM; ++g)
		{
			const uint32_t tidx = base_tile + g * num_nss_tms;
			if(tidx < total_tiles)
			{
				const uint32_t px0 = tidx * M_TILE;
				t_px0[g] = px0;
				t_mrem[g] = (total_px - px0 < M_TILE) ? (total_px - px0) : M_TILE;
			}
			else
			{
				t_px0[g] = 0u;
				t_mrem[g] = 0u;
			}
		}

		for(uint32_t tap0 = 0; tap0 < 9u; tap0 += taps_per_chunk)
		{
			const uint32_t tap_end = (tap0 + taps_per_chunk < 9u) ? (tap0 + taps_per_chunk) : 9u;
			const uint32_t k0 = tap0 * cin;
			const uint32_t k_rem = (tap_end - tap0) * cin;
			const uint32_t k_rem_q = k_rem >> 2;

			// 1. Cooperative load of shared Bt chunk [cout, k_rem] into scratchpad (64-bit chunks)
			const uint32_t bt_q_total = cout * k_rem_q;
			for(uint32_t qi = tm_lane; qi < bt_q_total; qi += tm_workers)
			{
				const uint32_t n = qi / k_rem_q;
				const uint32_t qk = qi - n * k_rem_q;
				const uint64_t* src64 = reinterpret_cast<const uint64_t*>(L.bt + size_t(n) * k_total + k0);
				uint64_t* dst64 = reinterpret_cast<uint64_t*>(sb_bt + size_t(n) * k_rem);
				dst64[qk] = src64[qk];
			}

			// 2. Cooperative im2col for all 4 tiles into scratch_a[0..3] (up to 128 pixel rows)
			for(uint32_t row = tm_lane; row < SCRATCH_TILES_PER_TM * M_TILE; row += tm_workers)
			{
				const uint32_t g = row / M_TILE;
				const uint32_t mi = row - g * M_TILE;
				if(mi >= t_mrem[g]) continue;

				const uint32_t p = t_px0[g] + mi;
				const int32_t bx = int32_t(p % L.out_w) * stride_i;
				const int32_t by = int32_t(p / L.out_w) * stride_i;
				uint64_t* dst64 = reinterpret_cast<uint64_t*>(sb + size_t(g) * WS_STRIDE + size_t(mi) * k_rem * sizeof(uint16_t));

				for(uint32_t tap = tap0; tap < tap_end; ++tap)
				{
					const int32_t iy = by + kTapDy[tap];
					const int32_t ix = bx + kTapDx[tap];
					if(ix < 0 || ix >= eff_w || iy < 0 || iy >= eff_h)
					{
						volatile uint64_t* z = dst64;
						for(uint32_t q = 0; q < cin_q; ++q) z[q] = 0ull;
						dst64 += cin_q;
					}
					else
					{
						const int32_t sx = L.upsample2x ? (ix >> 1) : ix;
						const int32_t sy = L.upsample2x ? (iy >> 1) : iy;
						const uint64_t* s0 = reinterpret_cast<const uint64_t*>(
							L.in0 + (size_t(sy) * L.in_w + uint32_t(sx)) * L.cin0);
						uint32_t q = 0;
						for(; q + 8u <= cin0_q; q += 8u)
						{
							const uint64_t v0 = s0[q], v1 = s0[q+1], v2 = s0[q+2], v3 = s0[q+3];
							const uint64_t v4 = s0[q+4], v5 = s0[q+5], v6 = s0[q+6], v7 = s0[q+7];
							dst64[0] = v0; dst64[1] = v1; dst64[2] = v2; dst64[3] = v3;
							dst64[4] = v4; dst64[5] = v5; dst64[6] = v6; dst64[7] = v7;
							dst64 += 8;
						}
						for(; q + 4u <= cin0_q; q += 4u)
						{
							const uint64_t v0 = s0[q], v1 = s0[q+1], v2 = s0[q+2], v3 = s0[q+3];
							dst64[0] = v0; dst64[1] = v1; dst64[2] = v2; dst64[3] = v3;
							dst64 += 4;
						}
						for(; q < cin0_q; ++q) *dst64++ = s0[q];
						if(cin1_q)
						{
							const uint64_t* s1 = reinterpret_cast<const uint64_t*>(
								L.in1 + (size_t(iy) * uint32_t(eff_w) + uint32_t(ix)) * L.cin1);
							for(uint32_t q1 = 0; q1 < cin1_q; q1 += 8u)
							{
								const uint64_t v0 = s1[q1], v1 = s1[q1+1], v2 = s1[q1+2], v3 = s1[q1+3];
								const uint64_t v4 = s1[q1+4], v5 = s1[q1+5], v6 = s1[q1+6], v7 = s1[q1+7];
								dst64[0] = v0; dst64[1] = v1; dst64[2] = v2; dst64[3] = v3;
								dst64[4] = v4; dst64[5] = v5; dst64[6] = v6; dst64[7] = v7;
								dst64 += 8;
							}
						}
					}
				}
			}

			tm_barrier();

			// 3. Issue up to 4 concurrent mma() calls on separate TPs to feed all 4 MMA engines
			if(issuer_stride > 0u)
			{
				for(uint32_t g = 0; g < SCRATCH_TILES_PER_TM; ++g)
				{
					if(tm_lane == g * issuer_stride && t_mrem[g] > 0u)
					{
						const uint16_t* a_ptr = reinterpret_cast<const uint16_t*>(sb + size_t(g) * WS_STRIDE);
						float* d_ptr = reinterpret_cast<float*>(sb + size_t(g) * WS_STRIDE + WS_A_BYTES);
						const float* c_ptr = (tap0 == 0u) ? nullptr : d_ptr;
						const uint32_t st = mma(a_ptr, sb_bt, c_ptr, d_ptr,
							t_mrem[g], cout, k_rem, k_rem, k_rem, cout, cout);
						mma_wait(st);
					}
				}
			}
			else if(tm_lane == 0u)
			{
				for(uint32_t g = 0; g < SCRATCH_TILES_PER_TM; ++g)
				{
					if(t_mrem[g] == 0u) continue;
					const uint16_t* a_ptr = reinterpret_cast<const uint16_t*>(sb + size_t(g) * WS_STRIDE);
					float* d_ptr = reinterpret_cast<float*>(sb + size_t(g) * WS_STRIDE + WS_A_BYTES);
					const float* c_ptr = (tap0 == 0u) ? nullptr : d_ptr;
					const uint32_t st = mma(a_ptr, sb_bt, c_ptr, d_ptr,
						t_mrem[g], cout, k_rem, k_rem, k_rem, cout, cout);
					mma_wait(st);
				}
			}

			tm_barrier();
		}

		// 4. Cooperative epilogue: read D from scratchpad, add bias + ReLU/Sigmoid, write FP16 global output
		for(uint32_t row = tm_lane; row < SCRATCH_TILES_PER_TM * M_TILE; row += tm_workers)
		{
			const uint32_t g = row / M_TILE;
			const uint32_t mi = row - g * M_TILE;
			if(mi >= t_mrem[g]) continue;

			const float* d_row = reinterpret_cast<const float*>(sb + size_t(g) * WS_STRIDE + WS_A_BYTES) + size_t(mi) * cout;
			uint64_t* out64 = reinterpret_cast<uint64_t*>(L.out + size_t(t_px0[g] + mi) * cout);
			for(uint32_t ni = 0; ni < cout; ni += 4u)
			{
				uint16_t h[4];
				for(uint32_t j = 0; j < 4u; ++j)
				{
					float val = d_row[ni + j] + L.bias[ni + j];
					if(L.activation == 0u) val = val > 0.0f ? val : 0.0f;
					else val = fast_sigmoid(val);
					h[j] = fp32_to_fp16(val);
				}
				out64[ni >> 2] = uint64_t(h[0]) | (uint64_t(h[1]) << 16) |
					(uint64_t(h[2]) << 32) | (uint64_t(h[3]) << 48);
			}
		}

		tm_barrier();
	}
}

// Stage 3: NSS v1 Low PostProcess (4-tap sparse 2x2 KPN + bilinear history warp + temporal blend)
__attribute__((noinline))
inline void nss_postprocess_pixel(const Args& a, uint16_t* out_colour, uint32_t idx)
{
	static constexpr int32_t kTapDx[4][4] = {
		{-1, -1, +1, +1},
		{+0, +0, +2, +2},
		{-1, +1, -1, +1},
		{+0, +0, +2, +2}
	};
	static constexpr int32_t kTapDy[4][4] = {
		{-1, +1, -1, +1},
		{-1, +1, -1, +1},
		{+0, +0, +2, +2},
		{+0, +2, +0, +2}
	};
	static constexpr uint32_t kTapCh[4][4] = {
		{0, 2, 8, 10},
		{4, 6, 12, 14},
		{1, 9, 3, 11},
		{5, 7, 13, 15}
	};

	const int32_t out_w = int32_t(a.out_w), out_h = int32_t(a.out_h);
	const int32_t in_w = int32_t(a.in_w), in_h = int32_t(a.in_h);
	const int32_t proc_w = int32_t(a.proc_w), proc_h = int32_t(a.proc_h);
	const int32_t pad_w = int32_t(a.pad_w), pad_h = int32_t(a.pad_h);
	const LayerDesc& kpn_L = a.layers[KPN_LAYER];
	const LayerDesc& tmp_L = a.layers[TEMPORAL_LAYER];
	const int32_t kpn_w = int32_t(kpn_L.out_w), kpn_h = int32_t(kpn_L.out_h);

	const int32_t ox = int32_t(idx % uint32_t(out_w));
	const int32_t oy = int32_t(idx / uint32_t(out_w));
	const float uv_x = (float(ox) + 0.5f) / float(out_w);
	const float uv_y = (float(oy) + 0.5f) / float(out_h);

	// 1. Sparse 2x2 KPN spatial filter
	const int32_t tx = (ox + a.lut_off_x) & 1;
	const int32_t ty = (oy + a.lut_off_y) & 1;
	const int32_t lut_idx = (ty << 1) | tx;

	Vec3 m1_acc{0.0f, 0.0f, 0.0f};
	Vec3 m2_acc{0.0f, 0.0f, 0.0f};
	float w_sum = 0.0f;
	Vec3 center_col{0.0f, 0.0f, 0.0f};
	const float center_valid = (lut_idx == 3) ? 1.0f : 0.0f;

	for(int t = 0; t < 4; ++t)
	{
		const int32_t lrx = clampi((ox + kTapDx[lut_idx][t]) >> 1, 0, in_w - 1);
		const int32_t lry = clampi((oy + kTapDy[lut_idx][t]) >> 1, 0, in_h - 1);
		const int32_t kx = clampi((lrx * kpn_w) / in_w, 0, kpn_w - 1);
		const int32_t ky = clampi((lry * kpn_h) / in_h, 0, kpn_h - 1);
		const Vec3 c = load_fp16_rgb(a.in_colour, in_w, in_h, lrx, lry);
		const float kw = fast_max(fp16_to_fp32(kpn_L.out[(size_t(ky) * kpn_w + kx) * 16u + kTapCh[lut_idx][t]]), EPS_F);
		if(t == 0 && lut_idx == 3) center_col = c;
		m1_acc.x += c.x * kw; m1_acc.y += c.y * kw; m1_acc.z += c.z * kw;
		m2_acc.x += c.x * c.x * kw; m2_acc.y += c.y * c.y * kw; m2_acc.z += c.z * c.z * kw;
		w_sum += kw;
	}
	const float inv_w = 1.0f / fast_max(w_sum, EPS_F);
	const Vec3 m1{ m1_acc.x * inv_w, m1_acc.y * inv_w, m1_acc.z * inv_w };
	const Vec3 m2{ m2_acc.x * inv_w, m2_acc.y * inv_w, m2_acc.z * inv_w };

	// 2. Sample temporal params (bilinear over padded domain with logical scale)
	const float tmp_u = uv_x * (float(proc_w) / float(pad_w));
	const float tmp_v = uv_y * (float(proc_h) / float(pad_h));
	const Vec4 tp = sample_bilinear_rgba16(tmp_L.out, pad_w, pad_h, tmp_u, tmp_v, false);
	const float th_in = fast_clamp(tp.x, 0.0f, 1.0f);
	const float th_inv = 1.0f - th_in;
	const float th_a = th_in * th_in, th_b = th_inv * th_inv;
	const float theta = th_a / fast_max(th_a + th_b, 1e-6f);
	const float alpha = tp.y * 0.35f + 0.05f;
	const float gamma = tp.z * 2.0f;

	// 3. Decode nearest-depth offset quad and warp 1080p history (bilinear for Low)
	const int32_t in_px_x = ox >> 1;
	const int32_t in_px_y = oy >> 1;
	const int32_t off_tx = clampi(in_px_x >> 1, 0, proc_w - 1);
	const int32_t off_ty = clampi(in_px_y >> 1, 0, proc_h - 1);
	const uint8_t* off_pair = a.out_nearest_offset + (size_t(off_ty) * pad_w + off_tx) * 2u;
	const int32_t lane = ((in_px_y & 1) << 1) | (in_px_x & 1);
	const uint8_t packed_byte = (lane < 2) ? off_pair[0] : off_pair[1];
	const int32_t nibble = (lane & 1) ? ((packed_byte >> 4) & 0xF) : (packed_byte & 0xF);
	const int32_t dox = (nibble & 0x3) - 1;
	const int32_t doy = ((nibble >> 2) & 0x3) - 1;
	const int32_t dil_x = clampi(in_px_x + dox, 0, in_w - 1);
	const int32_t dil_y = clampi(in_px_y + doy, 0, in_h - 1);
	const Vec2 mv = load_fp16_rg(a.in_motion, in_w, in_h, dil_x, dil_y);
	const float reproj_u = uv_x - (mv.x * 2.0f) / float(out_w);
	const float reproj_v = uv_y - (mv.y * 2.0f) / float(out_h);
	const float onscreen = (reproj_u >= 0.0f && reproj_u <= 1.0f && reproj_v >= 0.0f && reproj_v <= 1.0f) ? 1.0f : 0.0f;
	const Vec3 warped_hist = sample_bilinear_rgb16(a.in_history, out_w, out_h, reproj_u, reproj_v, true);

	// 4. Statistical AABB clamp (rectify history)
	const float sx = fast_sqrtf(fast_max(fast_abs(m2.x - m1.x * m1.x), EPS_F)) * gamma;
	const float sy = fast_sqrtf(fast_max(fast_abs(m2.y - m1.y * m1.y), EPS_F)) * gamma;
	const float sz = fast_sqrtf(fast_max(fast_abs(m2.z - m1.z * m1.z), EPS_F)) * gamma;
	const float hc_x = fast_mix(m1.x, fast_clamp(warped_hist.x, m1.x - sx, m1.x + sx), a.reset);
	const float hc_y = fast_mix(m1.y, fast_clamp(warped_hist.y, m1.y - sy, m1.y + sy), a.reset);
	const float hc_z = fast_mix(m1.z, fast_clamp(warped_hist.z, m1.z - sz, m1.z + sz), a.reset);
	const float rect_t = theta * onscreen * a.reset;
	const Vec3 rectified{
		fast_mix(hc_x, warped_hist.x, rect_t),
		fast_mix(hc_y, warped_hist.y, rect_t),
		fast_mix(hc_z, warped_hist.z, rect_t)
	};

	// 5. Tonemapped accumulation and inverse tonemap to linear RGB
	const Vec3 rect_tm = karis_tonemap({rectified.x * a.exposure, rectified.y * a.exposure, rectified.z * a.exposure});
	const Vec3 cen_tm  = karis_tonemap({center_col.x * a.exposure, center_col.y * a.exposure, center_col.z * a.exposure});
	const float blend = alpha * center_valid * a.reset;
	const Vec3 accum{
		fast_mix(rect_tm.x, cen_tm.x, blend),
		fast_mix(rect_tm.y, cen_tm.y, blend),
		fast_mix(rect_tm.z, cen_tm.z, blend)
	};
	Vec3 out_lin = karis_inverse(accum);
	out_lin = safe_colour({out_lin.x * a.inv_exposure, out_lin.y * a.inv_exposure, out_lin.z * a.inv_exposure});

	uint16_t* dst = out_colour + size_t(idx) * 3u;
	dst[0] = fp32_to_fp16(out_lin.x);
	dst[1] = fp32_to_fp16(out_lin.y);
	dst[2] = fp32_to_fp16(out_lin.z);
}

// Compute a unique workspace slot [0, mma_workspace_slots) for this hardware/native thread
inline uint32_t nss_thread_ws_slot(const TRaXKernelArgs& args)
{
	const uint32_t id = thrdid();
#ifdef __riscv
	return (tm_index(id) * args.parallel_layout.tps_per_tm + tp_index(id)) *
		args.parallel_layout.threads_per_tp + thread_index(id);
#else
	const uint32_t slot = tm_index(id) * 64u + tp_index(id);
	return slot % args.nss.mma_workspace_slots;
#endif
}

// Execute one full NSS v1 Low frame across a group of threads (either all threads in serial/standalone,
// or the NSS TM group in parallel mode). `sync()` is barrier() in serial or barrier_group() in parallel.
template <typename SyncFn>
inline void nss_run_frame_strided(
	const TRaXKernelArgs& args, uint32_t out_slot,
	uint32_t first, uint32_t stride, SyncFn sync,
	uint32_t tm_rank = 0u, uint32_t num_nss_tms = 1u,
	uint32_t tm_lane = 0u, uint32_t tm_workers = 1u,
	bool use_scratch = false)
{
	const Args& a = args.nss;
#if TRAX_NSS_SCRATCH
	use_scratch = true;
#endif
	const uint32_t ws_slot = use_scratch ? 0u : nss_thread_ws_slot(args);

	// 1. PreProcess
	const uint32_t pre_count = a.pad_w * a.pad_h;
	for(uint32_t i = first; i < pre_count; i += stride)
		nss_preprocess_pixel(a, i);
	sync();

	// 2. 14-layer AutoEncoderV1 on UnitMMA
	for(uint32_t layer = 0; layer < NUM_LAYERS; ++layer)
	{
		if(use_scratch)
		{
			nss_conv_layer_scratch(a, layer, tm_rank, num_nss_tms, tm_lane, tm_workers);
		}
		else
		{
			const LayerDesc& L = a.layers[layer];
			const uint32_t tiles = (L.out_w * L.out_h + M_TILE - 1u) / M_TILE;
			for(uint32_t t = first; t < tiles; t += stride)
				nss_conv_layer_tile(a, layer, t, ws_slot);
		}
		sync();
	}

	// 3. PostProcess (2x upscaled HR output)
	uint16_t* out_colour = a.out_colour[out_slot & 1u];
	const uint32_t post_count = a.out_w * a.out_h;
	for(uint32_t i = first; i < post_count; i += stride)
		nss_postprocess_pixel(a, out_colour, i);
}

// Standalone / serial entry: on RISC-V uses TM-first strided distribution (eliminating fchthrd()
// atomic contention and spreading small layers evenly across all TMs); natively supports both paths.
inline void nss_run_frame_serial(const TRaXKernelArgs& args, uint32_t out_slot, bool use_scratch = false)
{
#ifdef __riscv
	const auto& layout = args.parallel_layout;
	const uint32_t id = thrdid();
	const uint32_t tm = tm_index(id);
	const uint32_t lane = tp_index(id) * layout.threads_per_tp + thread_index(id);
	const uint32_t tm_workers = layout.tps_per_tm * layout.threads_per_tp;
	const uint32_t first = lane * layout.num_tms + tm;
	const uint32_t stride = layout.worker_count();
	nss_run_frame_strided(args, out_slot, first, stride, []() { barrier(); },
		tm, layout.num_tms, lane, tm_workers, use_scratch);
#else
	if(use_scratch)
	{
		const uint32_t id = thrdid();
		const uint32_t tm = tm_index(id);
		const uint32_t lane = tp_index(id);
		const uint32_t total = _native_barrier_threads;
		const uint32_t num_tms = (total + 63u) / 64u;
		const uint32_t first_in_tm = 64u * tm;
		const uint32_t tm_workers = (total - first_in_tm < 64u) ? (total - first_in_tm) : 64u;
		const uint32_t global_rank = first_in_tm + lane;
		nss_run_frame_strided(args, out_slot, global_rank, total, []() { barrier(); },
			tm, num_tms, lane, tm_workers, true);
		return;
	}
	const Args& a = args.nss;
	const uint32_t ws_slot = nss_thread_ws_slot(args);

	const uint32_t pre_count = a.pad_w * a.pad_h;
	for(uint32_t i = fchthrd(); i < pre_count; i = fchthrd())
		nss_preprocess_pixel(a, i);
	barrier();

	for(uint32_t layer = 0; layer < NUM_LAYERS; ++layer)
	{
		const LayerDesc& L = a.layers[layer];
		const uint32_t tiles = (L.out_w * L.out_h + M_TILE - 1u) / M_TILE;
		for(uint32_t t = fchthrd(); t < tiles; t = fchthrd())
			nss_conv_layer_tile(a, layer, t, ws_slot);
		barrier();
	}

	uint16_t* out_colour = a.out_colour[out_slot & 1u];
	const uint32_t post_count = a.out_w * a.out_h;
	for(uint32_t i = fchthrd(); i < post_count; i = fchthrd())
		nss_postprocess_pixel(a, out_colour, i);
#endif
}

} // namespace NssV1
