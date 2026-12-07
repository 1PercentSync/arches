// M2 host checks: the matrix-multiply-accumulate reference (include/mma-ref.hpp), the mma descriptor
// format (include/mma-desc.hpp) and the FP32 to FP16 conversion of the -mma kernels (include/fp16.hpp).
//
//   m2-mma-ref-test [summary.json]
//
// Exit code 0 only when every check passes. The JSON summary goes to stdout and, if given, to the file.
// The checksums depend only on the fixed seeds and the contract, so builds with different compilers
// must print the same values.

#include "mma-desc.hpp"
#include "mma-ref.hpp"
#include "fp16.hpp"

#include <cfenv>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

using MMARef::Shape;
using MMARef::Status;

namespace {

int failures = 0;

void check(bool ok, const std::string& what)
{
	if(!ok)
	{
		++failures;
		std::fprintf(stderr, "FAIL: %s\n", what.c_str());
	}
}

std::string hex32(uint32_t x)
{
	char buffer[16];
	std::snprintf(buffer, sizeof(buffer), "0x%08x", x);
	return buffer;
}

// Second FP16 decoder, written from the value definition rather than from bit fields:
// (-1)^s * 2^(e-15) * (1 + m/1024) for normals, (-1)^s * 2^-14 * (m/1024) for subnormals.
float fp16_by_value(uint16_t h)
{
	const int s = h >> 15, e = (h >> 10) & 31, m = h & 1023;
	double v;
	if(e == 31) v = m ? std::numeric_limits<double>::quiet_NaN() : std::numeric_limits<double>::infinity();
	else if(e == 0) v = std::ldexp(double(m), -24);
	else v = std::ldexp(double(1024 + m), e - 25);
	return float(s ? -v : v);
}

// Third view of the contract: same order, but every step done in binary64 and then rounded to
// binary32. The product of two FP16 values is exact in binary64, and a binary64 sum of two binary32
// values rounded to binary32 equals the correctly rounded binary32 sum (53 >= 2*24 + 2).
void mma_by_double(const Shape& s, const uint16_t* a, const uint16_t* bt, const float* c, float* d)
{
	for(uint32_t i = 0; i < s.m; ++i)
		for(uint32_t j = 0; j < s.n; ++j)
		{
			float acc = c[size_t(i) * s.ldc + j];
			for(uint32_t k = 0; k < s.k; ++k)
			{
				const double p = double(fp16_by_value(a[size_t(i) * s.lda + k])) * double(fp16_by_value(bt[size_t(j) * s.ldb + k]));
				acc = float(double(acc) + p);
			}
			d[size_t(i) * s.ldd + j] = acc;
		}
}

// Same arithmetic as the contract with k descending. Used only to show the random data is order sensitive.
void mma_reversed(const Shape& s, const uint16_t* a, const uint16_t* bt, const float* c, float* d)
{
	for(uint32_t i = 0; i < s.m; ++i)
		for(uint32_t j = 0; j < s.n; ++j)
		{
			float acc = c[size_t(i) * s.ldc + j];
			for(uint32_t k = s.k; k-- > 0;)
				acc = acc + MMARef::fp16_to_fp32(a[size_t(i) * s.lda + k]) * MMARef::fp16_to_fp32(bt[size_t(j) * s.ldb + k]);
			d[size_t(i) * s.ldd + j] = acc;
		}
}

struct Rng
{
	uint64_t state;
	uint64_t next()
	{
		uint64_t z = (state += 0x9e3779b97f4a7c15ull);
		z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
		z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
		return z ^ (z >> 31);
	}
	uint32_t below(uint32_t n) { return uint32_t(next() % n); }
};

// FNV-1a over the bits of the M x N result, row by row. NaNs are hashed as one canonical value because
// the contract does not fix NaN payloads (x86 SSE and FMA, for example, propagate different NaN bits).
struct Checksum
{
	uint64_t h = 0xcbf29ce484222325ull;
	void add(float value)
	{
		const uint32_t x = value != value ? 0x7fc00000u : MMARef::float_bits(value);
		for(int b = 0; b < 4; ++b)
		{
			h ^= (x >> (8 * b)) & 0xffu;
			h *= 0x100000001b3ull;
		}
	}
};

constexpr uint16_t PAD16 = 0x7e01;                 // NaN with a recognisable payload
constexpr uint32_t PAD32_BITS = 0x7fc0dead;        // NaN with a recognisable payload

uint16_t h16(float x)
{
	// Only used for values that are exact in FP16; checked by the caller through the reference decoder.
	return fp32_to_fp16(x);
}

struct Case
{
	Shape s;
	std::vector<uint16_t> a, bt;
	std::vector<float> c, d;
};

Case make_case(uint32_t m, uint32_t n, uint32_t k, uint32_t pa, uint32_t pb, uint32_t pc, uint32_t pd)
{
	Case t;
	t.s = {m, n, k, k + pa, k + pb, n + pc, n + pd};
	t.a.assign(size_t(m) * t.s.lda, PAD16);
	t.bt.assign(size_t(n) * t.s.ldb, PAD16);
	t.c.assign(size_t(m) * t.s.ldc, MMARef::bits_float(PAD32_BITS));
	t.d.assign(size_t(m) * t.s.ldd, MMARef::bits_float(PAD32_BITS));
	return t;
}

// True when every element of D outside the M x N region still holds the sentinel bits.
bool padding_intact(const Case& t)
{
	for(uint32_t i = 0; i < t.s.m; ++i)
		for(uint32_t j = t.s.n; j < t.s.ldd; ++j)
			if(MMARef::float_bits(t.d[size_t(i) * t.s.ldd + j]) != PAD32_BITS) return false;
	return true;
}

// ---------------------------------------------------------------------------------------------

std::string check_environment()
{
	check(std::fegetround() == FE_TONEAREST, "rounding mode is round-to-nearest");
	volatile float tiny = MMARef::bits_float(0x00000001u);   // smallest FP32 subnormal
	check(MMARef::float_bits(tiny + tiny) == 0x00000002u, "FP32 subnormals are not flushed to zero");
	return "\"rounding\": \"FE_TONEAREST\", \"fp32_subnormals\": \"kept\"";
}

std::string check_decoders()
{
	uint32_t vs_value = 0, nan_codes = 0;
	for(uint32_t code = 0; code < 65536; ++code)
	{
		const uint16_t h = uint16_t(code);
		const float x = MMARef::fp16_to_fp32(h);
		const float v = fp16_by_value(h);
		if(x != x)
		{
			++nan_codes;
			if(v == v) ++vs_value;
		}
		else if(MMARef::float_bits(x) != MMARef::float_bits(v)) ++vs_value;
	}
	check(vs_value == 0, "fp16_to_fp32 matches the value-based decoder on all 65536 codes");
	check(nan_codes == 2046, "exactly 2046 FP16 NaN codes");
	return "\"codes\": 65536, \"nan_codes\": " + std::to_string(nan_codes) +
		", \"mismatch_value_decoder\": " + std::to_string(vs_value);
}

std::string check_hand_examples()
{
	int passed = 0;
	auto run1 = [&](const char* name, uint16_t a0, uint16_t a1, uint32_t k, float c, uint32_t expected_bits) {
		Case t = make_case(1, 1, k, 1, 1, 1, 1);
		const uint16_t av[2] = {a0, a1};
		for(uint32_t q = 0; q < k; ++q)
		{
			t.a[q] = av[q];
			t.bt[q] = h16(1.0f);
		}
		t.c[0] = c;
		check(MMARef::mma(t.s, t.a.data(), t.bt.data(), t.c.data(), t.d.data()) == Status::Ok, std::string(name) + " status");
		const bool ok = MMARef::float_bits(t.d[0]) == expected_bits && padding_intact(t);
		check(ok, std::string(name) + " expected " + hex32(expected_bits) + " got " + hex32(MMARef::float_bits(t.d[0])));
		passed += ok;
	};

	// Example 1: 2x3x2 integers, every matrix padded by one element per row.
	{
		Case t = make_case(2, 2, 3, 1, 1, 1, 1);
		const float a[2][3] = {{1, 2, 3}, {4, 5, 6}};
		const float b[2][3] = {{7, 9, 11}, {8, 10, 12}};   // Bt: row j is column j of B
		for(uint32_t i = 0; i < 2; ++i)
			for(uint32_t q = 0; q < 3; ++q)
			{
				t.a[i * t.s.lda + q] = h16(a[i][q]);
				t.bt[i * t.s.ldb + q] = h16(b[i][q]);
			}
		for(uint32_t i = 0; i < 2; ++i)
			for(uint32_t j = 0; j < 2; ++j) t.c[i * t.s.ldc + j] = 1.0f;
		check(MMARef::mma(t.s, t.a.data(), t.bt.data(), t.c.data(), t.d.data()) == Status::Ok, "example 1 status");
		const float expected[2][2] = {{59, 65}, {140, 155}};
		bool ok = padding_intact(t);
		for(uint32_t i = 0; i < 2; ++i)
			for(uint32_t j = 0; j < 2; ++j) ok = ok && t.d[i * t.s.ldd + j] == expected[i][j];
		check(ok, "example 1: D = [[59,65],[140,155]] and padding untouched");
		passed += ok;
	}
	run1("example 2 (order)", h16(1), h16(1), 2, 16777216.0f, 0x4b800000u);   // 2^24, not 2^24 + 2
	run1("example 3 (fp32 accumulator)", h16(1), h16(1), 2, 2048.0f, 0x45002000u);  // 2050
	{
		// Example 4: 0x2e66 (FP16 nearest to 0.1) times 10 (0x4900), C = 0.
		Case t = make_case(1, 1, 1, 0, 0, 0, 0);
		t.a[0] = 0x2e66;
		t.bt[0] = 0x4900;
		t.c[0] = 0.0f;
		MMARef::mma(t.s, t.a.data(), t.bt.data(), t.c.data(), t.d.data());
		const bool ok = MMARef::float_bits(t.d[0]) == 0x3f7ff000u && h16(0.1f) == 0x2e66 && h16(10.0f) == 0x4900;
		check(ok, "example 4: 0x2e66 * 0x4900 = 0x3f7ff000");
		passed += ok;
	}
	run1("example 5 (-0 + +0)", h16(0.0f), 0, 1, -0.0f, 0x00000000u);
	check(MMARef::float_bits(16777216.0f) == 0x4b800000u && MMARef::float_bits(2050.0f) == 0x45002000u, "expected-bit literals");
	return "\"passed\": " + std::to_string(passed) + ", \"total\": 5";
}

std::string check_null_c()
{
	// M2.7: a null C means C = +0, and ldc is not checked. Same data as example 1 without the +1.
	int passed = 0, total = 0;
	auto expect = [&](bool ok, const std::string& what) { check(ok, what); passed += ok; ++total; };
	Case t = make_case(2, 2, 3, 1, 1, 1, 1);
	const float a[2][3] = {{1, 2, 3}, {4, 5, 6}};
	const float b[2][3] = {{7, 9, 11}, {8, 10, 12}};
	for(uint32_t i = 0; i < 2; ++i)
		for(uint32_t q = 0; q < 3; ++q)
		{
			t.a[i * t.s.lda + q] = h16(a[i][q]);
			t.bt[i * t.s.ldb + q] = h16(b[i][q]);
		}
	Shape s = t.s;
	s.ldc = 0;
	expect(MMARef::mma(s, t.a.data(), t.bt.data(), nullptr, t.d.data()) == Status::Ok, "null C with ldc 0 is accepted");
	const float want[2][2] = {{58, 64}, {139, 154}};
	bool ok = padding_intact(t);
	for(uint32_t i = 0; i < 2; ++i)
		for(uint32_t j = 0; j < 2; ++j) ok = ok && t.d[i * t.s.ldd + j] == want[i][j];
	expect(ok, "null C: D = [[58,64],[139,154]] and padding untouched");
	// +0 start: (-0) x 1 summed onto a null C gives +0, as an explicit C of +0 does.
	Case z = make_case(1, 1, 1, 0, 0, 0, 0);
	z.a[0] = 0x8000;
	z.bt[0] = h16(1.0f);
	MMARef::mma(z.s, z.a.data(), z.bt.data(), nullptr, z.d.data());
	expect(MMARef::float_bits(z.d[0]) == 0x00000000u, "null C starts at +0: -0 x 1 gives +0");
	// D overlapping A is still rejected.
	expect(MMARef::validate(s, t.a.data(), t.bt.data(), nullptr, reinterpret_cast<float*>(t.a.data())) == Status::BadAlias,
		"null C: D over A is still BadAlias");
	return "\"passed\": " + std::to_string(passed) + ", \"total\": " + std::to_string(total);
}

std::string check_validation()
{
	int passed = 0, total = 0;
	std::vector<uint16_t> a(64), b(64);
	std::vector<float> c(64), d(64);
	auto expect = [&](const char* name, const Shape& s, const uint16_t* pa, const uint16_t* pb, const float* pc, const float* pd, Status want) {
		++total;
		const Status got = MMARef::validate(s, pa, pb, pc, pd);
		const bool ok = got == want;
		check(ok, std::string("validate ") + name + ": want " + MMARef::status_name(want) + " got " + MMARef::status_name(got));
		passed += ok;
	};
	expect("ok", {2, 2, 2, 2, 2, 2, 2}, a.data(), b.data(), c.data(), d.data(), Status::Ok);
	expect("m = 0", {0, 2, 2, 2, 2, 2, 2}, a.data(), b.data(), c.data(), d.data(), Status::BadShape);
	expect("k = 0", {2, 2, 0, 2, 2, 2, 2}, a.data(), b.data(), c.data(), d.data(), Status::BadShape);
	expect("lda < k", {2, 2, 3, 2, 3, 2, 2}, a.data(), b.data(), c.data(), d.data(), Status::BadStride);
	expect("ldd < n", {2, 3, 2, 2, 2, 3, 2}, a.data(), b.data(), c.data(), d.data(), Status::BadStride);
	expect("D == C, same ld", {2, 2, 2, 2, 2, 2, 2}, a.data(), b.data(), c.data(), c.data(), Status::Ok);
	expect("D == C, different ld", {2, 2, 2, 2, 2, 3, 2}, a.data(), b.data(), c.data(), c.data(), Status::BadAlias);
	expect("D overlaps C by one row", {2, 2, 2, 2, 2, 2, 2}, a.data(), b.data(), c.data(), c.data() + 2, Status::BadAlias);
	expect("D just after C", {2, 2, 2, 2, 2, 2, 2}, a.data(), b.data(), c.data(), c.data() + 4, Status::Ok);
	expect("D overlaps A", {2, 2, 2, 2, 2, 2, 2}, a.data(), b.data(), c.data(), reinterpret_cast<float*>(a.data() + 2), Status::BadAlias);
	expect("D overlaps Bt", {2, 2, 2, 2, 2, 2, 2}, a.data(), b.data(), c.data(), reinterpret_cast<float*>(b.data()), Status::BadAlias);
	return "\"passed\": " + std::to_string(passed) + ", \"total\": " + std::to_string(total);
}

enum class Kind { SmallInt, Narrow, Wide };

const uint16_t SPECIALS[] = {0x0000, 0x8000, 0x7c00, 0xfc00, 0x7e00, 0x0001, 0x8001, 0x03ff, 0x0400, 0x7bff, 0xfbff, 0x3c00, 0xbc00};

uint16_t random_fp16(Rng& rng, Kind kind)
{
	switch(kind)
	{
	case Kind::SmallInt:
		return h16(float(int(rng.below(17)) - 8));
	case Kind::Narrow: // exponent field 13..16: magnitudes in [0.25, 4)
		return uint16_t((rng.below(2) << 15) | ((13 + rng.below(4)) << 10) | rng.below(1024));
	case Kind::Wide:
		if(rng.below(256) == 0) return SPECIALS[rng.below(sizeof(SPECIALS) / sizeof(SPECIALS[0]))];
		for(;;)
		{
			const uint16_t code = uint16_t(rng.next());
			if(((code >> 10) & 31) != 31) return code;
		}
	}
	return 0;
}

float random_c(Rng& rng, Kind kind)
{
	switch(kind)
	{
	case Kind::SmallInt: return float(int(rng.below(201)) - 100);
	case Kind::Narrow: return MMARef::fp16_to_fp32(random_fp16(rng, Kind::Narrow)) * 4.0f;
	case Kind::Wide:
		for(;;)
		{
			const float x = MMARef::bits_float(uint32_t(rng.next()));
			if(std::isfinite(x)) return x;
		}
	}
	return 0;
}

const char* kind_name(Kind k)
{
	return k == Kind::SmallInt ? "small_int" : k == Kind::Narrow ? "narrow" : "wide";
}

std::string check_random(Kind kind, uint64_t seed, uint32_t cases)
{
	Rng rng{seed};
	Checksum sum;
	uint64_t elements = 0, nans = 0, mismatches = 0, order_sensitive = 0, int_mismatch = 0, in_place_mismatch = 0;
	uint32_t padding_bad = 0;
	for(uint32_t n_case = 0; n_case < cases; ++n_case)
	{
		const uint32_t m = 1 + rng.below(24), n = 1 + rng.below(24), k = 1 + rng.below(kind == Kind::SmallInt ? 64 : 96);
		Case t = make_case(m, n, k, rng.below(4), rng.below(4), rng.below(4), rng.below(4));
		for(uint32_t i = 0; i < m; ++i)
			for(uint32_t q = 0; q < k; ++q) t.a[size_t(i) * t.s.lda + q] = random_fp16(rng, kind);
		for(uint32_t j = 0; j < n; ++j)
			for(uint32_t q = 0; q < k; ++q) t.bt[size_t(j) * t.s.ldb + q] = random_fp16(rng, kind);
		for(uint32_t i = 0; i < m; ++i)
			for(uint32_t j = 0; j < n; ++j) t.c[size_t(i) * t.s.ldc + j] = random_c(rng, kind);

		check(MMARef::mma(t.s, t.a.data(), t.bt.data(), t.c.data(), t.d.data()) == Status::Ok, "random case status");
		padding_bad += !padding_intact(t);

		// Oracle: same contract evaluated through binary64.
		std::vector<float> d2(t.d.size());
		mma_by_double(t.s, t.a.data(), t.bt.data(), t.c.data(), d2.data());
		mismatches += MMARef::compare(m, n, d2.data(), t.s.ldd, t.d.data(), t.s.ldd).count;

		// Order sensitivity of the data set.
		std::vector<float> d3(t.d.size());
		mma_reversed(t.s, t.a.data(), t.bt.data(), t.c.data(), d3.data());
		order_sensitive += MMARef::compare(m, n, d3.data(), t.s.ldd, t.d.data(), t.s.ldd).count;

		// In-place D == C gives the same result as a separate D.
		Case u = t;
		const Shape s_in_place = {m, n, k, t.s.lda, t.s.ldb, t.s.ldc, t.s.ldc};
		check(MMARef::mma(s_in_place, u.a.data(), u.bt.data(), u.c.data(), u.c.data()) == Status::Ok, "in-place status");
		in_place_mismatch += MMARef::compare(m, n, t.d.data(), t.s.ldd, u.c.data(), t.s.ldc).count;

		for(uint32_t i = 0; i < m; ++i)
			for(uint32_t j = 0; j < n; ++j)
			{
				const float x = t.d[size_t(i) * t.s.ldd + j];
				sum.add(x);
				++elements;
				nans += x != x;
				if(kind == Kind::SmallInt)
				{
					// Exact integer oracle: |result| <= 100 + 64*64, far below 2^24, so FP32 holds it exactly.
					int64_t exact = int64_t(t.c[size_t(i) * t.s.ldc + j]);
					for(uint32_t q = 0; q < k; ++q)
						exact += int64_t(MMARef::fp16_to_fp32(t.a[size_t(i) * t.s.lda + q])) * int64_t(MMARef::fp16_to_fp32(t.bt[size_t(j) * t.s.ldb + q]));
					int_mismatch += MMARef::float_bits(x) != MMARef::float_bits(float(exact));
				}
			}
	}
	const std::string name = kind_name(kind);
	check(mismatches == 0, name + ": reference equals the binary64 oracle");
	check(padding_bad == 0, name + ": D padding untouched");
	check(in_place_mismatch == 0, name + ": in-place D == C equals separate D");
	if(kind == Kind::SmallInt)
	{
		check(int_mismatch == 0, name + ": reference equals the exact integer sum");
		check(order_sensitive == 0, name + ": integer data is order independent");
	}
	if(kind == Kind::Narrow) check(order_sensitive > 0, name + ": data actually exercises rounding order");

	char hash[32];
	std::snprintf(hash, sizeof(hash), "0x%016llx", static_cast<unsigned long long>(sum.h));
	std::string out = "\"seed\": " + std::to_string(seed) + ", \"cases\": " + std::to_string(cases) +
		", \"elements\": " + std::to_string(elements) + ", \"nan_results\": " + std::to_string(nans) + ", \"mismatch_vs_binary64_oracle\": " + std::to_string(mismatches) +
		", \"padding_violations\": " + std::to_string(padding_bad) + ", \"in_place_mismatch\": " + std::to_string(in_place_mismatch) +
		", \"elements_changed_by_reversing_k\": " + std::to_string(order_sensitive) + ", \"checksum\": \"" + hash + "\"";
	if(kind == Kind::SmallInt) out += ", \"mismatch_vs_exact_integer\": " + std::to_string(int_mismatch);
	return out;
}

}

// M2.3b: descriptor format of the mma instruction (include/mma-desc.hpp).
static_assert(uint32_t(MMADesc::Status::BadShape) == uint32_t(Status::BadShape), "status codes 1-3 mirror MMARef::Status");
static_assert(uint32_t(MMADesc::Status::BadStride) == uint32_t(Status::BadStride), "status codes 1-3 mirror MMARef::Status");
static_assert(uint32_t(MMADesc::Status::BadAlias) == uint32_t(Status::BadAlias), "status codes 1-3 mirror MMARef::Status");
static_assert(MMADesc::PAYLOAD_BYTES <= 32, "descriptor must fit one 32-byte request payload");

std::string check_descriptor()
{
	int passed = 0, total = 0;
	auto expect = [&](bool ok, const std::string& what) { ++total; passed += ok; check(ok, "descriptor: " + what); };

	// Fixed example: every field at its documented bit / byte position.
	const MMADesc::Fields f{0x11223344u, 0x55667788u, 0x99aabbccu, 0xddeeff00u, 0x0102, 0x0304, 0x0506, 0x0708, 0x090a, 0x0b0c, 0x0d0e};
	uint64_t r[MMADesc::REGISTERS];
	MMADesc::to_registers(f, r);
	expect(r[0] == 0x11223344u && r[1] == 0x55667788u && r[2] == 0x99aabbccu && r[3] == 0xddeeff00u, "address registers");
	expect(r[4] == 0x0708050603040102ull, "ld register: lda | ldb<<16 | ldc<<32 | ldd<<48");
	expect(r[5] == 0x00000d0e0b0c090aull, "shape register: m | n<<16 | k<<32");
	uint8_t payload[MMADesc::PAYLOAD_BYTES];
	const uint64_t vaddr = MMADesc::to_payload(MMADesc::from_registers(r), payload);
	const uint8_t want[MMADesc::PAYLOAD_BYTES] = {0x44, 0x33, 0x22, 0x11, 0x88, 0x77, 0x66, 0x55, 0xcc, 0xbb, 0xaa, 0x99, 0x00, 0xff, 0xee, 0xdd,
		0x02, 0x01, 0x04, 0x03, 0x06, 0x05, 0x08, 0x07, 0x0a, 0x09, 0x0c, 0x0b, 0x0e, 0x0d, 0x00};
	expect(std::memcmp(payload, want, sizeof(want)) == 0, "payload bytes, little-endian, flags 0");
	expect(vaddr == f.a, "vaddr is A");

	// Bits 48..63 of the shape register are ignored.
	r[5] |= 0xffff000000000000ull;
	const MMADesc::Fields g = MMADesc::from_registers(r);
	expect(g.m == f.m && g.n == f.n && g.k == f.k, "shape register high bits ignored");

	// Any address above 4 GB and outside the scratchpad window's 32-bit offset range: vaddr 0 and the range flag.
	for(int which = 0; which < 4; ++which)
	{
		MMADesc::Fields h = f;
		uint64_t* addresses[4] = {&h.a, &h.bt, &h.c, &h.d};
		*addresses[which] = Scratchpad::BASE + 0x100000000ull + 64;
		uint8_t flags = 0;
		const uint64_t v = MMADesc::to_payload(h, payload);
		MMADesc::from_payload(payload, flags);
		expect(v == 0 && flags == MMADesc::FLAG_ADDRESS_RANGE, "address " + std::to_string(which) + " above 4 GB, not scratch, sets the flag");
	}

	// M2.7d: an address in the scratchpad window travels as its offset with its own scratch bit and comes back whole;
	// vaddr is A only while A is global.
	for(int which = 0; which < 4; ++which)
	{
		MMADesc::Fields h = f;
		uint64_t* addresses[4] = {&h.a, &h.bt, &h.c, &h.d};
		*addresses[which] = Scratchpad::BASE + 0x1240;
		uint8_t flags = 0;
		const uint64_t v = MMADesc::to_payload(h, payload);
		const MMADesc::Fields back = MMADesc::from_payload(payload, flags);
		expect(flags == uint8_t(MMADesc::FLAG_SCRATCH_A << which) && back.a == h.a && back.bt == h.bt && back.c == h.c && back.d == h.d &&
			v == (which == 0 ? 0 : h.a), "scratch address " + std::to_string(which) + " round trip with its scratch bit");
	}

	// M2.7d: check rules for scratch operands and a null C (16x16x16 tile, scratchpad of 64 KB).
	{
		const uint64_t S = Scratchpad::BASE, G = 0x10000;
		auto st = [](uint64_t a, uint64_t bt, uint64_t c, uint64_t d, uint64_t scratch_bytes) {
			const MMADesc::Fields x{a, bt, c, d, 16, 16, 16, 16, 16, 16, 16};
			uint8_t flags = 0;
			uint8_t p[MMADesc::PAYLOAD_BYTES];
			MMADesc::to_payload(x, p);
			return MMADesc::check(MMADesc::from_payload(p, flags), flags, 64, 64, 64, scratch_bytes);
		};
		using St = MMADesc::Status;
		expect(st(S, S + 512, 0, S + 1024, 65536) == St::Ok, "all in scratch with a null C is Ok");
		expect(st(S, G, G + 0x1000, S + 1024, 65536) == St::Ok, "mixed scratch and global operands are Ok");
		expect(st(S, S + 512, 0, S + 1024, 0) == St::BadAddress, "scratch operands without a scratchpad are BadAddress");
		expect(st(S + 65536 - 512, G, 0, G + 0x1000, 65536) == St::Ok, "A ending exactly at the window end is Ok");
		expect(st(S + 65536 - 510, G, 0, G + 0x1000, 65536) == St::BadAddress, "A crossing the window end is BadAddress");
		expect(st(G, G + 512, 0, S + 65536 - 1020, 65536) == St::BadAddress, "D crossing the window end is BadAddress");
		expect(st(G, G + 512, 0, G + 0x1000, 65536) == St::Ok, "global with a null C is Ok");
		expect(st(G, G + 512, 2, G + 0x1000, 65536) == St::BadAddress, "a nonzero misaligned C is still BadAddress");
		expect(st(S, S + 512, 0, S + 256, 65536) == St::BadAlias, "D over A inside the scratchpad is BadAlias");
		expect(st(S, G, 0, G, 65536) == St::BadAlias, "D over Bt in global memory is BadAlias");
		expect(st(S + 0x0, G, G + 0x2000, S + 0x2000, 65536) == St::Ok, "same low bits in both spaces do not alias");
	}

	// 16-bit field limit on the kernel side.
	MMADesc::Fields big = f;
	big.ldd = 0x10000;
	expect(!MMADesc::fits_registers(big), "ld of 65536 does not fit");
	big = f;
	big.k = 0xffff;
	expect(MMADesc::fits_registers(big), "k of 65535 fits");

	// Random round trip registers -> fields -> payload -> fields.
	Rng rng{0x4d4d4144ull};
	uint32_t round_trip_bad = 0;
	for(int t = 0; t < 100000; ++t)
	{
		MMADesc::Fields x{uint32_t(rng.next()), uint32_t(rng.next()), uint32_t(rng.next()), uint32_t(rng.next()),
			rng.below(65536), rng.below(65536), rng.below(65536), rng.below(65536), rng.below(65536), rng.below(65536), rng.below(65536)};
		uint64_t rr[MMADesc::REGISTERS];
		MMADesc::to_registers(x, rr);
		uint8_t flags = 0xff;
		MMADesc::to_payload(MMADesc::from_registers(rr), payload);
		const MMADesc::Fields y = MMADesc::from_payload(payload, flags);
		round_trip_bad += !(flags == 0 && y.a == x.a && y.bt == x.bt && y.c == x.c && y.d == x.d && y.lda == x.lda && y.ldb == x.ldb &&
			y.ldc == x.ldc && y.ldd == x.ldd && y.m == x.m && y.n == x.n && y.k == x.k);
	}
	expect(round_trip_bad == 0, "100000 random round trips");

	// Instruction word: custom-0 opcode, funct3 1, rd and rs1 in place, imm 0.
	const uint32_t w = MMADesc::encode(5, 10);   // mma t0, a0
	expect(w == 0x0005128bu && (w & 0x7f) == 0x0b && ((w >> 12) & 7) == 1 && ((w >> 7) & 31) == 5 && ((w >> 15) & 31) == 10 && (w >> 20) == 0, "encode(t0, a0) = 0x0005128b");

	// M2.3c: the unit's check agrees with the reference's validate (two independent implementations) for
	// descriptors without the address flag, within the maximum tile and below 4 GB. Bases are drawn from a
	// small pool so that overlaps, touching ranges and in-place cases are frequent.
	uint32_t disagree = 0, statuses[4] = {};
	for(int t = 0; t < 200000; ++t)
	{
		auto base = [&]() { return uint64_t(0x10000 + 16 * rng.below(64)); };
		MMADesc::Fields x{base(), base(), base(), base(), 0, 0, 0, 0, rng.below(9), rng.below(9), rng.below(9)};
		x.lda = x.k + rng.below(3) - (rng.below(8) == 0);
		x.ldb = x.k + rng.below(3) - (rng.below(8) == 0);
		x.ldc = x.n + rng.below(3) - (rng.below(8) == 0);
		x.ldd = x.n + rng.below(3) - (rng.below(8) == 0);
		if(rng.below(4) == 0) { x.d = x.c; x.ldd = x.ldc; }
		if(rng.below(8) == 0) x.c = 0; // M2.7: a null C
		const MMADesc::Status unit = MMADesc::check(x, 0, 64, 64, 64);
		const Shape s{x.m, x.n, x.k, x.lda, x.ldb, x.ldc, x.ldd};
		const Status ref = MMARef::validate(s, reinterpret_cast<const uint16_t*>(uintptr_t(x.a)), reinterpret_cast<const uint16_t*>(uintptr_t(x.bt)),
			reinterpret_cast<const float*>(uintptr_t(x.c)), reinterpret_cast<const float*>(uintptr_t(x.d)));
		disagree += uint32_t(unit) != uint32_t(ref);
		++statuses[uint32_t(ref)];
	}
	expect(disagree == 0, "MMADesc::check agrees with MMARef::validate on 200000 random descriptors");
	expect(statuses[0] > 1000 && statuses[1] > 1000 && statuses[2] > 1000 && statuses[3] > 1000, "random descriptors cover all four statuses");

	char word[16];
	std::snprintf(word, sizeof(word), "0x%08x", w);
	return "\"passed\": " + std::to_string(passed) + ", \"total\": " + std::to_string(total) + ", \"word_mma_t0_a0\": \"" + word + "\"" +
		", \"check_vs_validate_disagree\": " + std::to_string(disagree) + ", \"status_mix\": [" + std::to_string(statuses[0]) + ", " +
		std::to_string(statuses[1]) + ", " + std::to_string(statuses[2]) + ", " + std::to_string(statuses[3]) + "]";
}

// M2.6c: fp32_to_fp16 (include/fp16.hpp) against a second conversion written from the value definition: scale by
// the FP16 spacing at that magnitude (exact, a power of two), round to an integer with nearbyint (round to nearest
// even), scale back and encode. Covers every exponent; for the exponents FP16 can reach, every combination of the
// 14 low mantissa bits (the rounding bits, the sticky bits and the parity bit) with ten upper patterns, both signs.
static uint16_t fp16_by_rounding(float f)
{
	const uint16_t sign = std::signbit(f) ? 0x8000 : 0;
	if(std::isnan(f)) return sign | 0x7e00;
	const double a = std::fabs(double(f));
	if(a >= 65520.0) return sign | 0x7c00; //halfway between 65504 and 65536 rounds to the even neighbour, 2^16
	int ex;
	std::frexp(a, &ex); //a = m 2^ex, m in [0.5, 1)
	const int e = a < std::ldexp(1.0, -14) ? -14 : ex - 1;
	const double spacing = std::ldexp(1.0, e - 10);
	const double v = std::nearbyint(a / spacing) * spacing;
	if(v == 0.0) return sign;
	if(v < std::ldexp(1.0, -14)) return sign | uint16_t(v / std::ldexp(1.0, -24));
	std::frexp(v, &ex);
	const int ev = ex - 1;
	return sign | uint16_t((ev + 15) << 10) | uint16_t(v / std::ldexp(1.0, ev) * 1024.0 - 1024.0);
}

static std::string check_fp32_to_fp16()
{
	if(std::fegetround() != FE_TONEAREST) check(false, "fp32_to_fp16 reference needs round to nearest");
	uint64_t tested = 0, wrong = 0, ties = 0;
	uint32_t first_bad = 0;
	auto test = [&](uint32_t bits)
	{
		float f;
		std::memcpy(&f, &bits, 4);
		const uint16_t got = fp32_to_fp16(f), want = fp16_by_rounding(f);
		++tested;
		ties += (bits & 0x1fff) == 0x1000 && ((bits >> 23) & 255) >= 113 && ((bits >> 23) & 255) < 143;
		if(got != want && !wrong++) first_bad = bits;
	};
	const uint32_t uppers[10] = {0, 1, 2, 85, 170, 255, 256, 341, 510, 511};
	for(uint32_t sign = 0; sign < 2; ++sign)
		for(uint32_t exponent = 0; exponent < 256; ++exponent)
		{
			const bool reachable = exponent >= 98 && exponent <= 145;
			for(uint32_t u = 0; u < 10; ++u)
				for(uint32_t low = 0; low < (reachable ? 0x4000u : 64u); ++low)
					test(sign << 31 | exponent << 23 | uppers[u] << 14 | (reachable ? low : low * 0x101u));
		}
	const uint32_t edges[] = {0x00000000, 0x80000000, 0x7f800000, 0xff800000, 0x7fc00000, 0x7f800001, 0xffffffff, 0x7f7fffff,
		0x477fe000, 0x477fefff, 0x477ff000, 0x477fffff, 0x47800000, 0x38800000, 0x387fffff, 0x33000000, 0x33000001, 0x32ffffff,
		0x33800000, 0x00000001, 0x007fffff};
	for(uint32_t bits : edges) test(bits);
	check(wrong == 0, "fp32_to_fp16 agrees with rounding by value (first bad " + hex32(first_bad) + ")");
	check(fp32_to_fp16(65504.0f) == 0x7bff && fp32_to_fp16(65519.996f) == 0x7bff && fp32_to_fp16(65520.0f) == 0x7c00, "fp32_to_fp16 top of range");
	check(fp32_to_fp16(1.0f + 0x1p-11f) == 0x3c00 && fp32_to_fp16(1.0f + 0x3p-11f) == 0x3c02, "fp32_to_fp16 ties go to even");
	return "\"tested\": " + std::to_string(tested) + ", \"wrong\": " + std::to_string(wrong) + ", \"ties\": " + std::to_string(ties);
}

int main(int argc, char** argv)
{
	std::ostringstream json;
	json << "{\n";
	json << "  \"environment\": {" << check_environment() << "},\n";
	json << "  \"fp16_decode\": {" << check_decoders() << "},\n";
	json << "  \"hand_examples\": {" << check_hand_examples() << "},\n";
	json << "  \"validation\": {" << check_validation() << "},\n";
	json << "  \"null_c\": {" << check_null_c() << "},\n";
	json << "  \"random_small_int\": {" << check_random(Kind::SmallInt, 0x4d322e32ull, 200) << "},\n";
	json << "  \"random_narrow\": {" << check_random(Kind::Narrow, 0x4e415252ull, 200) << "},\n";
	json << "  \"random_wide\": {" << check_random(Kind::Wide, 0x57494445ull, 200) << "},\n";
	json << "  \"mma_descriptor\": {" << check_descriptor() << "},\n";
	json << "  \"fp32_to_fp16\": {" << check_fp32_to_fp16() << "},\n";
	json << "  \"failures\": " << failures << "\n}\n";

	std::fputs(json.str().c_str(), stdout);
	if(argc > 1)
	{
		std::ofstream file(argv[1]);
		file << json.str();
	}
	if(failures) std::fprintf(stderr, "%d check(s) failed\n", failures);
	else std::fprintf(stderr, "all checks passed\n");
	return failures ? 1 : 0;
}
