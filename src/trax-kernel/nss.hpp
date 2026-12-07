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

// Helper: read one element of the (possibly nearest-2x upsampled & concatenated) input feature map
inline uint16_t read_layer_in_fp16(const LayerDesc& L, int32_t iy, int32_t ix, uint32_t c)
{
	const int32_t eff_w = int32_t(L.upsample2x ? L.in_w * 2u : L.in_w);
	const int32_t eff_h = int32_t(L.upsample2x ? L.in_h * 2u : L.in_h);
	if(ix < 0 || ix >= eff_w || iy < 0 || iy >= eff_h) return 0u;
	if(c < L.cin0)
	{
		const int32_t sx = L.upsample2x ? (ix >> 1) : ix;
		const int32_t sy = L.upsample2x ? (iy >> 1) : iy;
		return L.in0[(size_t(sy) * L.in_w + uint32_t(sx)) * L.cin0 + c];
	}
	// Concat skip branch (always at effective resolution, no upsample)
	return L.in1[(size_t(iy) * uint32_t(eff_w) + uint32_t(ix)) * L.cin1 + (c - L.cin0)];
}

// Stage 2: One spatial tile (up to M_TILE=8 pixels) of a 3x3 Conv2d layer using UnitMMA.
// Uses this hardware thread's private workspace (ws_slot), so only this TM reads/writes it;
// mma_ordered_ranges + UnitMMA write_ack guarantee single-TM L1+L2 coherence.
__attribute__((noinline))
inline void nss_conv_layer_tile(const Args& a, uint32_t layer_idx, uint32_t tile_idx, uint32_t ws_slot)
{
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
	const int32_t eff_w = int32_t(L.upsample2x ? L.in_w * 2u : L.in_w);
	const int32_t eff_h = int32_t(L.upsample2x ? L.in_h * 2u : L.in_h);

	for(uint32_t n0 = 0; n0 < L.cout; n0 += N_TILE)
	{
		const uint32_t n_rem = (L.cout - n0 < N_TILE) ? (L.cout - n0) : N_TILE;
		const uint16_t* bt_base = L.bt + size_t(n0) * k_total;

		for(uint32_t k0 = 0; k0 < k_total; k0 += K_TILE)
		{
			const uint32_t k_rem = (k_total - k0 < K_TILE) ? (k_total - k0) : K_TILE;

			// Pack A[m_rem, k_rem] FP16 into private workspace using 64-bit stores (k_rem is always a multiple of 4)
			for(uint32_t mi = 0; mi < m_rem; ++mi)
			{
				const uint32_t p = px0 + mi;
				const int32_t ox = int32_t(p % L.out_w);
				const int32_t oy = int32_t(p / L.out_w);
				const int32_t iy0 = oy * int32_t(L.stride) - 1;
				const int32_t ix0 = ox * int32_t(L.stride) - 1;
				uint16_t* a_row = ws_a + size_t(mi) * k_rem;

				for(uint32_t kk = 0; kk < k_rem; kk += 4u)
				{
					uint16_t v[4];
					// Fast path: if all 4 elements fall in the same (ky, kx) tap and same input tensor
					const uint32_t k_abs = k0 + kk;
					const uint32_t tap = k_abs / cin;
					const uint32_t c0 = k_abs - tap * cin;
					const int32_t ky = int32_t(tap / 3u);
					const int32_t kx = int32_t(tap - uint32_t(ky) * 3u);
					const int32_t iy = iy0 + ky;
					const int32_t ix = ix0 + kx;
					if(c0 + 4u <= cin)
					{
						if(ix < 0 || ix >= eff_w || iy < 0 || iy >= eff_h)
						{
							v[0] = v[1] = v[2] = v[3] = 0u;
						}
						else if(c0 + 4u <= L.cin0)
						{
							const int32_t sx = L.upsample2x ? (ix >> 1) : ix;
							const int32_t sy = L.upsample2x ? (iy >> 1) : iy;
							const uint16_t* src = L.in0 + (size_t(sy) * L.in_w + uint32_t(sx)) * L.cin0 + c0;
							v[0] = src[0]; v[1] = src[1]; v[2] = src[2]; v[3] = src[3];
						}
						else if(c0 >= L.cin0)
						{
							const uint16_t* src = L.in1 + (size_t(iy) * uint32_t(eff_w) + uint32_t(ix)) * L.cin1 + (c0 - L.cin0);
							v[0] = src[0]; v[1] = src[1]; v[2] = src[2]; v[3] = src[3];
						}
						else
						{
							for(uint32_t j = 0; j < 4u; ++j)
								v[j] = read_layer_in_fp16(L, iy, ix, c0 + j);
						}
					}
					else
					{
						for(uint32_t j = 0; j < 4u; ++j)
						{
							const uint32_t ka = k_abs + j;
							const uint32_t tj = ka / cin;
							const uint32_t cj = ka - tj * cin;
							const int32_t kyj = int32_t(tj / 3u);
							const int32_t kxj = int32_t(tj - uint32_t(kyj) * 3u);
							v[j] = read_layer_in_fp16(L, iy0 + kyj, ix0 + kxj, cj);
						}
					}
					const uint64_t packed = uint64_t(v[0]) | (uint64_t(v[1]) << 16) |
						(uint64_t(v[2]) << 32) | (uint64_t(v[3]) << 48);
#ifdef _MSC_VER
					memcpy(a_row + kk, &packed, 8);
#else
					__builtin_memcpy(a_row + kk, &packed, 8);
#endif
				}
			}

			const float* c_ptr = (k0 == 0u) ? a.zero_tile : ws_d;
			const uint32_t status = mma(ws_a, bt_base + k0, c_ptr, ws_d,
				m_rem, n_rem, k_rem, k_rem, k_total, n_rem, n_rem);
			mma_wait(status);
		}

		// Epilogue: add FP32 bias, apply ReLU or Sigmoid, pack to FP16 NHWC output buffer
		for(uint32_t mi = 0; mi < m_rem; ++mi)
		{
			const float* d_row = ws_d + size_t(mi) * n_rem;
			uint16_t* out_row = L.out + size_t(px0 + mi) * L.cout + n0;
			for(uint32_t ni = 0; ni < n_rem; ++ni)
			{
				float val = d_row[ni] + L.bias[n0 + ni];
				if(L.activation == 0u) val = val > 0.0f ? val : 0.0f;
				else val = fast_sigmoid(val);
				out_row[ni] = fp32_to_fp16(val);
			}
		}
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
	uint32_t first, uint32_t stride, SyncFn sync)
{
	const Args& a = args.nss;
	const uint32_t ws_slot = nss_thread_ws_slot(args);

	// 1. PreProcess
	const uint32_t pre_count = a.pad_w * a.pad_h;
	for(uint32_t i = first; i < pre_count; i += stride)
		nss_preprocess_pixel(a, i);
	sync();

	// 2. 14-layer AutoEncoderV1 on UnitMMA
	for(uint32_t layer = 0; layer < NUM_LAYERS; ++layer)
	{
		const LayerDesc& L = a.layers[layer];
		const uint32_t tiles = (L.out_w * L.out_h + M_TILE - 1u) / M_TILE;
		for(uint32_t t = first; t < tiles; t += stride)
			nss_conv_layer_tile(a, layer, t, ws_slot);
		sync();
	}

	// 3. PostProcess (2x upscaled HR output)
	uint16_t* out_colour = a.out_colour[out_slot & 1u];
	const uint32_t post_count = a.out_w * a.out_h;
	for(uint32_t i = first; i < post_count; i += stride)
		nss_postprocess_pixel(a, out_colour, i);
}

// Standalone / serial entry using fchthrd() + global barrier()
inline void nss_run_frame_serial(const TRaXKernelArgs& args, uint32_t out_slot)
{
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
}

} // namespace NssV1
