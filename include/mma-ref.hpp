#pragma once
#include <cfloat>
#include <cstddef>
#include <cstdint>
#include <cstring>

// Host-only reference for the M2 matrix unit, numeric contract v1 (M2.1):
//
//   D = A x B + C
//   A  : M x K, FP16 (binary16 bit patterns), row-major, lda elements per row
//   Bt : N x K, FP16, row-major; this is B (K x N) stored column-major, ldb elements per row of Bt
//   C,D: M x N, FP32, row-major, ldc / ldd elements per row
//
//   for each (i, j): acc = C[i][j]
//                    for k = 0 .. K-1 ascending: acc = RNE32(acc + fp32(A[i][k]) * fp32(Bt[j][k]))
//                    D[i][j] = acc
//
// FP16 -> FP32 conversion and the FP16 x FP16 product are exact in FP32, so the only rounding is
// the FP32 add (round to nearest even). IEEE special values, no flush to zero. D may be exactly C
// (same base and ldc == ldd); any other overlap is rejected. Only the M x N elements of D are written.
// C may be null (M2.7): then acc starts at +0 and ldc is not used.
//
// This file must not share computation code with the simulator's matrix unit: the point is to have
// a second, independent implementation to compare against.

#if defined(__FAST_MATH__) || defined(_M_FP_FAST)
#error "mma-ref.hpp needs IEEE float semantics: do not build it with -ffast-math, -Ofast or /fp:fast"
#endif
#if defined(FLT_EVAL_METHOD) && FLT_EVAL_METHOD != 0
#error "mma-ref.hpp needs float arithmetic evaluated in float precision (FLT_EVAL_METHOD == 0)"
#endif

namespace MMARef {

struct Shape
{
	uint32_t m, n, k;
	uint32_t lda, ldb, ldc, ldd;
};

enum class Status
{
	Ok,
	BadShape,   // m, n or k is zero
	BadStride,  // some ld is smaller than the row it holds
	BadAlias,   // D overlaps A, Bt or C, other than D == C with ldc == ldd
};

inline const char* status_name(Status s)
{
	switch(s)
	{
	case Status::Ok: return "Ok";
	case Status::BadShape: return "BadShape";
	case Status::BadStride: return "BadStride";
	case Status::BadAlias: return "BadAlias";
	}
	return "?";
}

inline uint32_t float_bits(float x)
{
	uint32_t u;
	std::memcpy(&u, &x, sizeof(u));
	return u;
}

inline float bits_float(uint32_t u)
{
	float x;
	std::memcpy(&x, &u, sizeof(x));
	return x;
}

// Exact binary16 -> binary32 by field manipulation. NaN payloads are kept (shifted into the top
// mantissa bits), so the quiet bit stays the quiet bit.
inline float fp16_to_fp32(uint16_t h)
{
	const uint32_t sign = uint32_t(h >> 15) << 31;
	const uint32_t exponent = (h >> 10) & 0x1fu;
	uint32_t mantissa = h & 0x3ffu;
	uint32_t bits;
	if(exponent == 0x1fu)
		bits = sign | 0x7f800000u | (mantissa << 13);              // Inf or NaN
	else if(exponent != 0)
		bits = sign | ((exponent + 112u) << 23) | (mantissa << 13); // normal: bias 15 -> 127
	else if(mantissa == 0)
		bits = sign;                                                // +0 or -0
	else
	{
		// Subnormal: value = mantissa * 2^-24. Shift until the leading 1 reaches bit 10, which
		// gives 1.f * 2^(-14 - shift), i.e. a biased FP32 exponent of 113 - shift.
		uint32_t shift = 0;
		while(!(mantissa & 0x400u))
		{
			mantissa <<= 1;
			++shift;
		}
		bits = sign | ((113u - shift) << 23) | ((mantissa & 0x3ffu) << 13);
	}
	return bits_float(bits);
}

namespace Detail {

// Byte range [begin, end) touched by a rows x cols matrix with the given row stride.
struct Range
{
	uintptr_t begin, end;
};

inline Range range(const void* base, uint32_t rows, uint32_t cols, uint32_t ld, size_t element_size)
{
	const uintptr_t b = reinterpret_cast<uintptr_t>(base);
	const uint64_t elements = uint64_t(rows - 1) * ld + cols;
	return {b, b + uintptr_t(elements * element_size)};
}

inline bool overlap(Range x, Range y)
{
	return x.begin < y.end && y.begin < x.end;
}

}

inline Status validate(const Shape& s, const uint16_t* a, const uint16_t* bt, const float* c, const float* d)
{
	if(!s.m || !s.n || !s.k) return Status::BadShape;
	if(s.lda < s.k || s.ldb < s.k || (c && s.ldc < s.n) || s.ldd < s.n) return Status::BadStride;

	const Detail::Range ra = Detail::range(a, s.m, s.k, s.lda, sizeof(uint16_t));
	const Detail::Range rb = Detail::range(bt, s.n, s.k, s.ldb, sizeof(uint16_t));
	const Detail::Range rd = Detail::range(d, s.m, s.n, s.ldd, sizeof(float));
	if(Detail::overlap(rd, ra) || Detail::overlap(rd, rb)) return Status::BadAlias;
	if(!c) return Status::Ok; //null C: no C operand, nothing to overlap
	const Detail::Range rc = Detail::range(c, s.m, s.n, s.ldc, sizeof(float));
	const bool in_place = c == d && s.ldc == s.ldd;
	if(!in_place && Detail::overlap(rd, rc)) return Status::BadAlias;
	return Status::Ok;
}

inline Status mma(const Shape& s, const uint16_t* a, const uint16_t* bt, const float* c, float* d)
{
	const Status status = validate(s, a, bt, c, d);
	if(status != Status::Ok) return status;

	for(uint32_t i = 0; i < s.m; ++i)
		for(uint32_t j = 0; j < s.n; ++j)
		{
			// Read C before writing D: when D == C this element is consumed before it is replaced.
			float acc = c ? c[size_t(i) * s.ldc + j] : 0.0f;
			for(uint32_t k = 0; k < s.k; ++k)
			{
				const float product = fp16_to_fp32(a[size_t(i) * s.lda + k]) * fp16_to_fp32(bt[size_t(j) * s.ldb + k]);
				acc = acc + product;
			}
			d[size_t(i) * s.ldd + j] = acc;
		}
	return Status::Ok;
}

// Contract comparison rule: bitwise, except that any NaN equals any NaN.
inline bool same_result(float expected, float actual)
{
	if(expected != expected && actual != actual) return true;
	return float_bits(expected) == float_bits(actual);
}

struct Mismatch
{
	bool found{false};
	uint32_t i{0}, j{0};
	uint32_t expected_bits{0}, actual_bits{0};
	uint64_t count{0};
};

// Compares the m x n elements of two row-major FP32 matrices; reports the first mismatch and the total.
inline Mismatch compare(uint32_t m, uint32_t n, const float* expected, uint32_t ld_expected, const float* actual, uint32_t ld_actual)
{
	Mismatch result;
	for(uint32_t i = 0; i < m; ++i)
		for(uint32_t j = 0; j < n; ++j)
		{
			const float e = expected[size_t(i) * ld_expected + j];
			const float x = actual[size_t(i) * ld_actual + j];
			if(same_result(e, x)) continue;
			if(!result.found)
			{
				result.found = true;
				result.i = i;
				result.j = j;
				result.expected_bits = float_bits(e);
				result.actual_bits = float_bits(x);
			}
			++result.count;
		}
	return result;
}

}
