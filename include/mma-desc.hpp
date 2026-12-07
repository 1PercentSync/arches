#pragma once
#include <cstdint>
#include <cstring>

#include "scratchpad.hpp"

// Descriptor format of the M2 matrix multiply-accumulate instruction (mma).
//
// Encoding: custom-0 (opcode 0x0b), funct3 = 1, I-type: mma rd, rs1, imm   (imm is reserved and must be 0)
//   assembler: .insn i 0x0b, 1, rd, rs1, 0
//
// The descriptor lives in six consecutive integer registers starting at rs1:
//   x[rs1+0] = address of A    (M x K FP16, row-major)
//   x[rs1+1] = address of Bt   (N x K FP16, row-major; B stored column-major)
//   x[rs1+2] = address of C    (M x N FP32, row-major)
//   x[rs1+3] = address of D    (M x N FP32, row-major)
//   x[rs1+4] = lda | ldb << 16 | ldc << 32 | ldd << 48   (elements, 16 bits each)
//   x[rs1+5] = m   | n   << 16 | k   << 32               (16 bits each, bits 48..63 ignored)
// The numeric contract is the one of include/mma-ref.hpp. rd receives a 32-bit completion status
// (Status below) when the matrix unit has finished; until then rd is pending like a load destination.
//
// The simulator packs the descriptor into one MemoryRequest payload (little-endian, PAYLOAD_BYTES):
//   [0..15] A, Bt, C, D as uint32   [16..23] lda, ldb, ldc, ldd as uint16
//   [24..29] m, n, k as uint16      [30] flags (bit 0: some address does not fit in 32 bits;
//   bits 1..4: A, Bt, C, D lies in the TM scratchpad window and its field holds the offset from Scratchpad::BASE, M2.7d)
// A null C (address 0) means C = +0 (M2.7): no C operand, ldc unused.
// This header only defines the format; it contains no arithmetic and no timing.

namespace MMADesc {

constexpr uint32_t FUNCT3 = 1;
constexpr uint32_t REGISTERS = 6;
constexpr uint32_t PAYLOAD_BYTES = 31;
constexpr uint8_t FLAG_ADDRESS_RANGE = 0x1;
constexpr uint8_t FLAG_SCRATCH_A = 0x2, FLAG_SCRATCH_BT = 0x4, FLAG_SCRATCH_C = 0x8, FLAG_SCRATCH_D = 0x10; //M2.7d

enum class Status : uint32_t
{
	Ok = 0,
	BadShape = 1,       // m, n or k is zero           (same meaning as MMARef::Status)
	BadStride = 2,      // some ld is below its row     (same meaning as MMARef::Status)
	BadAlias = 3,       // illegal overlap of D         (same meaning as MMARef::Status)
	TooLarge = 4,       // m, n or k above the unit's maximum tile
	BadAddress = 5,     // misaligned, or neither below 4 GB nor inside the TM scratchpad window (this includes the thread stack)
	FieldOverflow = 6,  // software side only: a value does not fit its 16-bit descriptor field
};

struct Fields
{
	uint64_t a, bt, c, d;
	uint32_t lda, ldb, ldc, ldd;
	uint32_t m, n, k;
};

// Kernel side: true when every ld, m, n, k fits in 16 bits, i.e. to_registers loses nothing.
inline bool fits_registers(const Fields& f)
{
	const uint32_t values[7] = {f.lda, f.ldb, f.ldc, f.ldd, f.m, f.n, f.k};
	for(uint32_t v : values)
		if(v > 0xffffu) return false;
	return true;
}

inline void to_registers(const Fields& f, uint64_t r[REGISTERS])
{
	r[0] = f.a;
	r[1] = f.bt;
	r[2] = f.c;
	r[3] = f.d;
	r[4] = uint64_t(f.lda & 0xffffu) | uint64_t(f.ldb & 0xffffu) << 16 | uint64_t(f.ldc & 0xffffu) << 32 | uint64_t(f.ldd & 0xffffu) << 48;
	r[5] = uint64_t(f.m & 0xffffu) | uint64_t(f.n & 0xffffu) << 16 | uint64_t(f.k & 0xffffu) << 32;
}

inline Fields from_registers(const uint64_t r[REGISTERS])
{
	Fields f;
	f.a = r[0];
	f.bt = r[1];
	f.c = r[2];
	f.d = r[3];
	f.lda = uint32_t(r[4]) & 0xffffu;
	f.ldb = uint32_t(r[4] >> 16) & 0xffffu;
	f.ldc = uint32_t(r[4] >> 32) & 0xffffu;
	f.ldd = uint32_t(r[4] >> 48) & 0xffffu;
	f.m = uint32_t(r[5]) & 0xffffu;
	f.n = uint32_t(r[5] >> 16) & 0xffffu;
	f.k = uint32_t(r[5] >> 32) & 0xffffu;
	return f;
}

namespace Detail {
inline void put32(uint8_t* p, uint32_t v) { for(int i = 0; i < 4; ++i) p[i] = uint8_t(v >> (8 * i)); }
inline void put16(uint8_t* p, uint32_t v) { p[0] = uint8_t(v); p[1] = uint8_t(v >> 8); }
inline uint32_t get32(const uint8_t* p) { return uint32_t(p[0]) | uint32_t(p[1]) << 8 | uint32_t(p[2]) << 16 | uint32_t(p[3]) << 24; }
inline uint32_t get16(const uint8_t* p) { return uint32_t(p[0]) | uint32_t(p[1]) << 8; }
}

// Simulator side: writes the payload and returns the address to use as the request's vaddr: A when it
// is a global address, otherwise 0. An address in the scratchpad window is written as its offset from
// Scratchpad::BASE with its FLAG_SCRATCH_* bit (M2.7d); any other address beyond 32 bits sets
// FLAG_ADDRESS_RANGE, so the request still reaches the matrix unit, which then answers BadAddress.
inline uint64_t to_payload(const Fields& f, uint8_t payload[PAYLOAD_BYTES])
{
	const uint64_t addresses[4] = {f.a, f.bt, f.c, f.d};
	uint8_t flags = 0;
	for(int i = 0; i < 4; ++i)
	{
		uint64_t field = addresses[i];
		if(field >= Scratchpad::BASE && field - Scratchpad::BASE <= 0xffffffffull)
		{
			field -= Scratchpad::BASE;
			flags |= uint8_t(FLAG_SCRATCH_A << i);
		}
		else if(field > 0xffffffffull) flags |= FLAG_ADDRESS_RANGE;
		Detail::put32(payload + 4 * i, uint32_t(field));
	}
	const uint32_t halves[7] = {f.lda, f.ldb, f.ldc, f.ldd, f.m, f.n, f.k};
	for(int i = 0; i < 7; ++i) Detail::put16(payload + 16 + 2 * i, halves[i]);
	payload[30] = flags;
	return (flags & (FLAG_ADDRESS_RANGE | FLAG_SCRATCH_A)) ? 0 : f.a;
}

// Matrix-unit side.
inline Fields from_payload(const uint8_t payload[PAYLOAD_BYTES], uint8_t& flags)
{
	Fields f;
	f.a = Detail::get32(payload + 0);
	f.bt = Detail::get32(payload + 4);
	f.c = Detail::get32(payload + 8);
	f.d = Detail::get32(payload + 12);
	f.lda = Detail::get16(payload + 16);
	f.ldb = Detail::get16(payload + 18);
	f.ldc = Detail::get16(payload + 20);
	f.ldd = Detail::get16(payload + 22);
	f.m = Detail::get16(payload + 24);
	f.n = Detail::get16(payload + 26);
	f.k = Detail::get16(payload + 28);
	flags = payload[30];
	if(flags & FLAG_SCRATCH_A) f.a += Scratchpad::BASE;
	if(flags & FLAG_SCRATCH_BT) f.bt += Scratchpad::BASE;
	if(flags & FLAG_SCRATCH_C) f.c += Scratchpad::BASE;
	if(flags & FLAG_SCRATCH_D) f.d += Scratchpad::BASE;
	return f;
}

// Matrix-unit side: the status a unit answers for a descriptor, in this order of precedence:
// address flag or misaligned element, zero dimension, stride, maximum tile, an operand neither wholly below
// 4 GB nor wholly inside the TM scratchpad window of `scratch_bytes` (0 = no scratchpad), illegal overlap of D.
// A null C (address 0) is C = +0: not checked, not loaded. The two address spaces cannot overlap each other.
// Elements must be aligned to their size (contract v1), so one element never straddles two 32-byte sectors.
// Without the flag and within the maximum tile it agrees with MMARef::validate (checked on the host).
inline Status check(const Fields& f, uint8_t flags, uint32_t max_m, uint32_t max_n, uint32_t max_k, uint64_t scratch_bytes = 0)
{
	const bool has_c = f.c != 0;
	if(flags & FLAG_ADDRESS_RANGE) return Status::BadAddress;
	if(f.a % 2 || f.bt % 2 || (has_c && f.c % 4) || f.d % 4) return Status::BadAddress;
	if(!f.m || !f.n || !f.k) return Status::BadShape;
	if(f.lda < f.k || f.ldb < f.k || (has_c && f.ldc < f.n) || f.ldd < f.n) return Status::BadStride;
	if(f.m > max_m || f.n > max_n || f.k > max_k) return Status::TooLarge;

	// Byte range [begin, end) each matrix touches; the last row stops at its last element (no padding).
	struct Range { uint64_t begin, end; };
	auto range = [](uint64_t base, uint32_t rows, uint32_t cols, uint32_t ld, uint32_t bytes) -> Range {
		return {base, base + (uint64_t(rows - 1) * ld + cols) * bytes};
	};
	const Range a = range(f.a, f.m, f.k, f.lda, 2), bt = range(f.bt, f.n, f.k, f.ldb, 2);
	const Range c = range(f.c, f.m, f.n, f.ldc, 4), d = range(f.d, f.m, f.n, f.ldd, 4);
	auto placed = [scratch_bytes](Range r) {
		if(r.begin >= Scratchpad::BASE) return scratch_bytes && r.end <= Scratchpad::BASE + scratch_bytes;
		return r.end <= 0x100000000ull;
	};
	if(!placed(a) || !placed(bt) || (has_c && !placed(c)) || !placed(d)) return Status::BadAddress;

	auto overlap = [](Range x, Range y) { return x.begin < y.end && y.begin < x.end; };
	if(overlap(d, a) || overlap(d, bt)) return Status::BadAlias;
	if(!has_c) return Status::Ok;
	const bool in_place = f.c == f.d && f.ldc == f.ldd;
	if(!in_place && overlap(d, c)) return Status::BadAlias;
	return Status::Ok;
}

// 32-bit instruction word, for tests and disassembly checks.
inline uint32_t encode(uint32_t rd, uint32_t rs1)
{
	return (rs1 & 31u) << 15 | FUNCT3 << 12 | (rd & 31u) << 7 | 0x0bu;
}

}
