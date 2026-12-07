// M2 cycle-level checks of the matrix unit (src/arches-v2/units/unit-mma.hpp), driven the way a TP drives it:
// requests written on clock fall, returns read on clock rise. A small fake memory stands in for the L1: it
// answers each sector load after a fixed latency, applies stores at once (decrementing stores_in_flight as
// DRAM does) and, for stores with write_ack, sends a zero-size STORE acknowledgement after the same latency.
//
//   m2-mma-unit-test
//
// Exit code 0 only when every check passes.

#include "units/unit-mma.hpp"
#include "units/unit-scratchpad.hpp"
#include "units/unit-tile-scheduler.hpp"
#include "mma-ref.hpp"

#include <algorithm>
#include <cstdio>
#include <deque>
#include <string>
#include <vector>

using namespace Arches;
using Units::UnitMMA;

namespace {

int failures = 0;

void check(bool ok, const std::string& what)
{
	std::printf("%s: %s\n", ok ? "ok  " : "FAIL", what.c_str());
	failures += !ok;
}

class FakeMemory : public Units::UnitMemoryBase
{
public:
	std::vector<uint8_t> bytes;
	uint latency;
	uint64_t loads{0}, stores{0}, store_bytes{0}, acks{0};
	uint64_t same_cycle_writes{0}; // more than one request in one cycle: the unit must never do that

private:
	std::deque<std::pair<uint64_t, MemoryReturn>> _pending;
	uint64_t _cycle{0};
	uint64_t _last_write{~0ull};

public:
	FakeMemory(size_t size, uint latency) : bytes(size, 0), latency(latency) {}
	void clock_rise() override {}
	void clock_fall() override { ++_cycle; }
	bool request_port_write_valid(uint) override { return true; }
	void write_request(const MemoryRequest& r) override
	{
		_assert(r.paddr + r.size <= bytes.size());
		same_cycle_writes += _last_write == _cycle;
		_last_write = _cycle;
		if(r.type == MemoryRequest::Type::LOAD)
		{
			_assert(r.size == 32 && r.paddr % 32 == 0);
			_pending.push_back({_cycle + latency, MemoryReturn(r, bytes.data() + r.paddr)});
			++loads;
		}
		else
		{
			_assert(r.type == MemoryRequest::Type::STORE && r.flags.omit_cache == 0b1111);
			_assert(r.paddr / 32 == (r.paddr + r.size - 1) / 32); // never crosses a sector
			std::memcpy(bytes.data() + r.paddr, r.data, r.size);
			simulator->stores_in_flight--;
			++stores;
			store_bytes += r.size;
			if(r.flags.write_ack)
			{
				MemoryReturn ack(r);
				ack.size = 0;
				_pending.push_back({_cycle + latency, ack});
				++acks;
			}
		}
	}
	bool return_port_read_valid(uint) override { return !_pending.empty() && _pending.front().first <= _cycle; }
	const MemoryReturn& peek_return(uint) override { return _pending.front().second; }
	const MemoryReturn read_return(uint) override { MemoryReturn r = _pending.front().second; _pending.pop_front(); return r; }
};

MemoryRequest make_request(const MMADesc::Fields& f, uint16_t port, uint32_t rd, uint32_t thread)
{
	// Same packing as the mma request generator in main.cpp and the TP's issue path.
	MemoryRequest req;
	req.type = MemoryRequest::Type::MMA;
	req.size = MMADesc::PAYLOAD_BYTES;
	req.dst.push(ISA::RISCV::DstReg(rd, ISA::RISCV::RegType::UINT32).u9, 9);
	req.dst.push(thread, 4);
	req.port = port;
	req.vaddr = MMADesc::to_payload(f, req.data);
	return req;
}

struct Returned
{
	uint64_t cycle;
	uint port;
	uint32_t thread, rd, status, size;
};

struct Rig
{
	Simulator sim;
	FakeMemory mem;
	UnitMMA unit;

	static UnitMMA::Configuration config(uint clients, uint latency, uint macs, FakeMemory* mem, bool write_ack, uint engines)
	{
		UnitMMA::Configuration c;
		c.num_clients = clients;
		c.latency = latency;
		c.macs_per_cycle = macs;
		c.max_m = c.max_n = c.max_k = 64;
		c.cache = mem;
		c.cache_port = 0;
		c.write_ack = write_ack;
		c.engines = engines;
		return c;
	}

	Rig(uint clients, uint latency, uint macs, uint mem_latency = 5, size_t mem_bytes = 1 << 20, bool write_ack = true, uint engines = 1)
		: mem(mem_bytes, mem_latency), unit(config(clients, latency, macs, &mem, write_ack, engines))
	{
		mem.simulator = &sim;
		unit.simulator = &sim;
	}

	// Runs until every queued request has been answered. pending[p] is the queue of requests for port p.
	std::vector<Returned> run(std::vector<std::deque<MemoryRequest>> pending, std::vector<uint64_t>* issued = nullptr, uint64_t max_cycles = 2000000)
	{
		std::vector<Returned> out;
		size_t expected = 0;
		for(auto& q : pending) expected += q.size();
		for(uint64_t cycle = 0; cycle < max_cycles && out.size() < expected; ++cycle)
		{
			mem.clock_rise();
			unit.clock_rise();
			for(uint p = 0; p < pending.size(); ++p)
				if(unit.return_port_read_valid(p))
				{
					MemoryReturn ret = unit.read_return(p);
					BitStack58 dst = ret.dst;
					const uint32_t thread = uint32_t(dst.pop(4));
					const ISA::RISCV::DstReg reg(uint16_t(dst.pop(9)));
					out.push_back({cycle, p, thread, uint32_t(reg.index), ret.data_u32, ret.size});
				}
			for(uint p = 0; p < pending.size(); ++p)
				if(!pending[p].empty() && unit.request_port_write_valid(p))
				{
					unit.write_request(pending[p].front());
					pending[p].pop_front();
					if(issued) issued->push_back(cycle);
				}
			unit.clock_fall();
			mem.clock_fall();
		}
		return out;
	}
};

const MMADesc::Fields VALID{0x1000, 0x1100, 0x1200, 0x1300, 3, 3, 2, 2, 2, 2, 3};
MMADesc::Fields with_k0() { MMADesc::Fields f = VALID; f.k = 0; return f; }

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

}

int main()
{
	// 1. Error answers: no memory traffic, issue-to-return = latency + a constant network overhead.
	std::vector<uint64_t> latencies;
	for(uint L : {1u, 5u, 40u})
	{
		Rig rig(4, L, 64);
		std::vector<std::deque<MemoryRequest>> q(4);
		q[2].push_back(make_request(with_k0(), 2, 17, 3));
		std::vector<uint64_t> issued;
		const auto r = rig.run(q, &issued);
		const bool one = r.size() == 1;
		check(one && r[0].status == 1 && r[0].size == 4 && r[0].port == 2 && r[0].thread == 3 && r[0].rd == 17,
			"latency " + std::to_string(L) + ": bad shape answered with status 1, size 4, to port 2 / thread 3 / x17");
		check(rig.mem.loads == 0 && rig.mem.stores == 0, "latency " + std::to_string(L) + ": an error touches no memory");
		latencies.push_back(one ? r[0].cycle - issued[0] : 0);
	}
	const uint64_t overhead = latencies[0] - 1;
	check(latencies[1] == 5 + overhead && latencies[2] == 40 + overhead,
		"error answer = latency + " + std::to_string(overhead) + " (measured " + std::to_string(latencies[0]) + ", " + std::to_string(latencies[1]) + ", " + std::to_string(latencies[2]) + ")");

	// 2. Every unit-side status (the valid ones read zeros from the fake memory).
	{
		struct Case { const char* name; MMADesc::Fields f; MMADesc::Status want; };
		std::vector<Case> cases;
		cases.push_back({"valid", VALID, MMADesc::Status::Ok});
		cases.push_back({"k = 0", with_k0(), MMADesc::Status::BadShape});
		MMADesc::Fields f = VALID; f.lda = 2; cases.push_back({"lda < k", f, MMADesc::Status::BadStride});
		f = VALID; f.d = f.a; cases.push_back({"D overlaps A", f, MMADesc::Status::BadAlias});
		f = VALID; f.m = 65; cases.push_back({"m = 65 > 64", f, MMADesc::Status::TooLarge});
		f = VALID; f.bt = 0x100001100ull; cases.push_back({"Bt above 4 GB", f, MMADesc::Status::BadAddress});
		f = VALID; f.a = ~0ull - 4095; cases.push_back({"A in the stack region", f, MMADesc::Status::BadAddress});
		f = VALID; f.d = 0xfffffff8u; cases.push_back({"D ends beyond 4 GB", f, MMADesc::Status::BadAddress});
		f = VALID; f.c = 0x1202; cases.push_back({"C not 4-byte aligned", f, MMADesc::Status::BadAddress});
		f = VALID; f.bt = 0x1101; cases.push_back({"Bt not 2-byte aligned", f, MMADesc::Status::BadAddress});
		f = VALID; f.d = f.c; cases.push_back({"D == C, same ld", f, MMADesc::Status::Ok});
		f = VALID; f.d = f.c; f.ldd = 3; cases.push_back({"D == C, different ld", f, MMADesc::Status::BadAlias});
		f = VALID; f.d = f.c + 16; cases.push_back({"D right after C", f, MMADesc::Status::Ok});

		Rig rig(1, 3, 64);
		std::vector<std::deque<MemoryRequest>> q(1);
		for(uint i = 0; i < cases.size(); ++i) q[0].push_back(make_request(cases[i].f, 0, 5, i));
		const auto r = rig.run(q);
		check(r.size() == cases.size(), "status cases: all answered");
		for(uint i = 0; i < r.size() && i < cases.size(); ++i)
			check(r[i].thread == i && r[i].status == uint32_t(cases[i].want),
				std::string("status case '") + cases[i].name + "': want " + std::to_string(uint32_t(cases[i].want)) + " got " + std::to_string(r[i].status));
	}

	// 3. Error answers still flow at one per cycle from four TPs.
	{
		Rig rig(4, 7, 64);
		std::vector<std::deque<MemoryRequest>> q(4);
		for(uint p = 0; p < 4; ++p)
			for(uint i = 0; i < 25; ++i) q[p].push_back(make_request(with_k0(), uint16_t(p), 1 + i % 31, p));
		const auto r = rig.run(q);
		uint per_port[4] = {};
		bool ok = r.size() == 100;
		for(const auto& x : r) { ok = ok && x.thread == x.port && x.status == 1; ++per_port[x.port]; }
		for(uint p = 0; p < 4; ++p) ok = ok && per_port[p] == 25;
		check(ok, "100 error requests from 4 ports: each port gets back exactly its 25");
		check(r.size() == 100 && r.back().cycle - r.front().cycle == 99, "error answers on 100 consecutive cycles");
	}

	// 4. Data: random descriptors computed by the unit through the fake memory, compared bit for bit with
	//    MMARef run on a copy of the same memory. Narrow-range FP16 makes the rounding order matter.
	{
		Rng rng{0x4d324234ull};
		uint32_t mismatched = 0, cases = 0, in_place = 0, traffic_bad = 0, log_bad = 0;
		for(int t = 0; t < 120; ++t)
		{
			Rig rig(1, 2 + rng.below(20), 1 + rng.below(128), 1 + rng.below(30), 1 << 18);
			MMADesc::Fields f{};
			f.m = 1 + rng.below(17); f.n = 1 + rng.below(17); f.k = 1 + rng.below(40);
			f.lda = f.k + rng.below(5); f.ldb = f.k + rng.below(5); f.ldc = f.n + rng.below(5); f.ldd = f.n + rng.below(5);
			f.a = 0x1000 + 2 * rng.below(64); f.bt = 0x8000 + 2 * rng.below(64);
			f.c = 0x10000 + 4 * rng.below(64); f.d = 0x20000 + 4 * rng.below(64);
			if(rng.below(4) == 0) { f.d = f.c; f.ldd = f.ldc; ++in_place; }
			for(auto& b : rig.mem.bytes) b = uint8_t(rng.next());           // garbage everywhere, padding included
			for(uint32_t i = 0; i < f.m; ++i)
				for(uint32_t q = 0; q < f.k; ++q)
				{
					const uint16_t h = uint16_t((rng.below(2) << 15) | ((13 + rng.below(4)) << 10) | rng.below(1024));
					std::memcpy(&rig.mem.bytes[f.a + (uint64_t(i) * f.lda + q) * 2], &h, 2);
				}
			for(uint32_t j = 0; j < f.n; ++j)
				for(uint32_t q = 0; q < f.k; ++q)
				{
					const uint16_t h = uint16_t((rng.below(2) << 15) | ((13 + rng.below(4)) << 10) | rng.below(1024));
					std::memcpy(&rig.mem.bytes[f.bt + (uint64_t(j) * f.ldb + q) * 2], &h, 2);
				}
			for(uint32_t i = 0; i < f.m; ++i)
				for(uint32_t j = 0; j < f.n; ++j)
				{
					const float c = MMARef::fp16_to_fp32(uint16_t((rng.below(2) << 15) | ((14 + rng.below(4)) << 10) | rng.below(1024)));
					std::memcpy(&rig.mem.bytes[f.c + (uint64_t(i) * f.ldc + j) * 4], &c, 4);
				}

			std::vector<uint8_t> expect = rig.mem.bytes;
			const MMARef::Shape s{f.m, f.n, f.k, f.lda, f.ldb, f.ldc, f.ldd};
			const MMARef::Status st = MMARef::mma(s, reinterpret_cast<const uint16_t*>(expect.data() + f.a), reinterpret_cast<const uint16_t*>(expect.data() + f.bt),
				reinterpret_cast<const float*>(expect.data() + f.c), reinterpret_cast<float*>(expect.data() + f.d));
			if(st != MMARef::Status::Ok) ++mismatched;

			std::vector<std::deque<MemoryRequest>> q(1);
			q[0].push_back(make_request(f, 0, 9, 1));
			const auto r = rig.run(q);
			++cases;
			if(r.size() != 1 || r[0].status != 0 || rig.mem.bytes != expect) ++mismatched;
			// Traffic: every distinct sector of A, Bt, C loaded once; D written in pieces that never cross a sector.
			uint64_t sectors = 0;
			{
				std::vector<uint64_t> list;
				auto rows = [&](uint64_t base, uint32_t n_rows, uint32_t ld, uint32_t row_bytes, uint32_t eb) {
					for(uint32_t x = 0; x < n_rows; ++x)
						for(uint64_t a = (base + uint64_t(x) * ld * eb) & ~31ull; a < base + uint64_t(x) * ld * eb + row_bytes; a += 32) list.push_back(a);
				};
				rows(f.a, f.m, f.lda, f.k * 2, 2); rows(f.bt, f.n, f.ldb, f.k * 2, 2); rows(f.c, f.m, f.ldc, f.n * 4, 4);
				std::sort(list.begin(), list.end());
				sectors = std::unique(list.begin(), list.end()) - list.begin();
			}
			if(rig.mem.loads != sectors || rig.mem.store_bytes != uint64_t(f.m) * f.n * 4 || rig.sim.stores_in_flight != 0) ++traffic_bad;
			log_bad += rig.unit.log.store_bytes != uint64_t(f.m) * f.n * 4 || rig.unit.log.macs != uint64_t(f.m) * f.n * f.k;
		}
		check(mismatched == 0, std::to_string(cases) + " random descriptors: status 0, D and every other byte (padding, garbage) equal MMARef run on the same memory (" + std::to_string(in_place) + " in place)");
		check(traffic_bad == 0, "each distinct A/Bt/C sector loaded exactly once, D written as m*n*4 bytes, stores_in_flight back to 0");
		check(log_bad == 0, "unit log counts the D bytes and m*n*k multiply-adds");
	}

	// 5. Timing of one valid instruction: compute = ceil(m*n*k / macs) + latency; fetch issues one sector
	//    per cycle, then waits the memory latency; store issues one piece per cycle.
	{
		MMADesc::Fields f{0x1000, 0x4000, 0x8000, 0xc000, 16, 16, 16, 16, 16, 16, 16}; // 16x16x16, rows of 32 / 64 bytes
		bool ok = true;
		std::string seen;
		for(uint macs : {1u, 7u, 64u, 4096u})
		{
			Rig rig(1, 10, macs, 20);
			std::vector<std::deque<MemoryRequest>> q(1);
			q[0].push_back(make_request(f, 0, 1, 0));
			rig.run(q);
			const uint64_t want = (4096 + macs - 1) / macs + 10;
			ok = ok && rig.unit.log.compute_cycles == want;
			seen += " " + std::to_string(rig.unit.log.compute_cycles);
			// 16 A rows x 1 sector + 16 Bt rows x 1 + 16 C rows x 2 = 64 sectors; D 16 rows x 2 pieces = 32 stores
			ok = ok && rig.mem.loads == 64 && rig.mem.stores == 32 && rig.unit.log.store_cycles == 32;
			// loads leave on 64 consecutive cycles; the last one is back memory-latency cycles after it left
			ok = ok && rig.unit.log.fetch_cycles == 63 + 20;
			// the acknowledgement of the last store is back memory-latency cycles after it left
			ok = ok && rig.mem.acks == 32 && rig.unit.log.ack_cycles == 20;
		}
		check(ok, "16x16x16: compute cycles = ceil(4096/macs) + 10 for macs 1/7/64/4096 (" + seen + " ), 64 loads, 32 stores in 32 cycles, fetch = 63 + memory latency, 32 acks, ack wait = memory latency");
	}

	// 6. One engine: two valid requests from two TPs run one after the other.
	{
		Rig rig(2, 4, 16);
		std::vector<std::deque<MemoryRequest>> q(2);
		MMADesc::Fields f1{0x1000, 0x4000, 0x8000, 0xc000, 8, 8, 8, 8, 8, 8, 8};
		MMADesc::Fields f2{0x11000, 0x14000, 0x18000, 0x1c000, 8, 8, 8, 8, 8, 8, 8};
		q[0].push_back(make_request(f1, 0, 1, 0));
		q[1].push_back(make_request(f2, 1, 1, 1));
		const auto r = rig.run(q);
		const uint64_t one = rig.unit.log.fetch_cycles / 2 + rig.unit.log.compute_cycles / 2 + rig.unit.log.store_cycles / 2;
		check(r.size() == 2 && r[1].cycle - r[0].cycle >= one, "single engine: the second instruction finishes at least one instruction time after the first");
	}

	// 7. Completion semantics: with write_ack the answer waits for the last acknowledgement; without it the
	//    stores carry no flag, nothing is acknowledged, and the answer comes exactly the ack wait earlier.
	{
		MMADesc::Fields f{0x1000, 0x4000, 0x8000, 0xc000, 8, 8, 8, 8, 8, 8, 8};
		uint64_t answer[2] = {};
		uint64_t acks[2] = {}, ack_cycles[2] = {};
		for(int with = 0; with < 2; ++with)
		{
			Rig rig(1, 4, 16, 30, 1 << 20, with == 1);
			std::vector<std::deque<MemoryRequest>> q(1);
			q[0].push_back(make_request(f, 0, 1, 0));
			const auto r = rig.run(q);
			answer[with] = r.empty() ? 0 : r[0].cycle;
			acks[with] = rig.mem.acks;
			ack_cycles[with] = rig.unit.log.ack_cycles;
		}
		check(acks[0] == 0 && ack_cycles[0] == 0 && acks[1] == 8, "write_ack off: no acknowledgements; on: one per D store (8)");
		check(answer[1] == answer[0] + 30 && ack_cycles[1] == 30,
			"the answer with write_ack comes the memory latency (30) later: " + std::to_string(answer[0]) + " -> " + std::to_string(answer[1]));
	}

	// 8. Engine pool: four independent compute-bound instructions (8x8x8 at 1 multiply-add per cycle) from four
	//    TPs. With P engines they overlap, so the total time scales close to 1/P; at most P are ever busy.
	{
		uint64_t total[5] = {};
		bool busy_ok = true, port_ok = true;
		for(uint P : {1u, 2u, 4u})
		{
			Rig rig(4, 4, 1, 5, 1 << 20, true, P);
			std::vector<std::deque<MemoryRequest>> q(4);
			for(uint p = 0; p < 4; ++p)
			{
				const uint64_t at = 0x10000 * (p + 1);
				q[p].push_back(make_request(MMADesc::Fields{at, at + 0x1000, at + 0x2000, at + 0x3000, 8, 8, 8, 8, 8, 8, 8}, uint16_t(p), 1, p));
			}
			const auto r = rig.run(q);
			total[P] = r.empty() ? 0 : r.back().cycle;
			busy_ok = busy_ok && r.size() == 4 && rig.unit.log.max_busy_engines == P;
			port_ok = port_ok && rig.mem.same_cycle_writes == 0;
		}
		const double s2 = double(total[1]) / total[2], s4 = double(total[1]) / total[4];
		char text[160];
		std::snprintf(text, sizeof(text), "4 compute-bound instructions: %llu / %llu / %llu cycles with 1 / 2 / 4 engines (speed-up %.2f, %.2f)",
			(unsigned long long)total[1], (unsigned long long)total[2], (unsigned long long)total[4], s2, s4);
		check(s2 > 1.8 && s2 <= 2.05 && s4 > 3.4 && s4 <= 4.1, text);
		check(busy_ok, "at most P engines busy, and all P reached");
		check(port_ok, "the shared L1 port never takes two requests in one cycle");
	}

	// 9. Engines in parallel stay correct: 3 engines, 4 TPs x 5 random instructions that share A and Bt (so two
	//    engines often load the same sectors at once) and write disjoint D. The memory afterwards must equal
	//    MMARef applied to every instruction.
	{
		Rng rng{0x504f4f4cull};
		Rig rig(4, 3, 1 + rng.below(64), 12, 1 << 20, true, 3);
		for(auto& b : rig.mem.bytes) b = uint8_t(rng.next());
		for(uint64_t a = 0x1000; a < 0x9000; a += 2)
		{
			const uint16_t h = uint16_t((rng.below(2) << 15) | ((13 + rng.below(4)) << 10) | rng.below(1024));
			std::memcpy(&rig.mem.bytes[a], &h, 2);
		}
		std::vector<MMADesc::Fields> all;
		std::vector<std::deque<MemoryRequest>> q(4);
		for(uint p = 0; p < 4; ++p)
			for(uint t = 0; t < 5; ++t)
			{
				MMADesc::Fields f{};
				f.m = 1 + rng.below(12); f.n = 1 + rng.below(12); f.k = 1 + rng.below(32);
				f.lda = f.ldb = 32; f.ldc = f.ldd = 16;
				f.a = 0x1000 + 2 * rng.below(8); f.bt = 0x5000 + 2 * rng.below(8);
				const uint64_t slot = 0x20000 + 0x1000 * (p * 5 + t);
				f.c = slot; f.d = rng.below(3) == 0 ? slot : slot + 0x800;
				for(uint32_t i = 0; i < f.m; ++i)
					for(uint32_t j = 0; j < f.n; ++j)
					{
						const float c = float(int(rng.below(2001)) - 1000) / 64.0f;
						std::memcpy(&rig.mem.bytes[f.c + (uint64_t(i) * 16 + j) * 4], &c, 4);
					}
				all.push_back(f);
				q[p].push_back(make_request(f, uint16_t(p), 1 + t, p));
			}
		std::vector<uint8_t> expect = rig.mem.bytes;
		for(const auto& f : all)
		{
			const MMARef::Shape s{f.m, f.n, f.k, f.lda, f.ldb, f.ldc, f.ldd};
			MMARef::mma(s, reinterpret_cast<const uint16_t*>(expect.data() + f.a), reinterpret_cast<const uint16_t*>(expect.data() + f.bt),
				reinterpret_cast<const float*>(expect.data() + f.c), reinterpret_cast<float*>(expect.data() + f.d));
		}
		const auto r = rig.run(q);
		bool statuses_ok = r.size() == 20;
		for(const auto& x : r) statuses_ok = statuses_ok && x.status == 0;
		check(statuses_ok && rig.mem.bytes == expect, "3 engines, 20 random instructions sharing A and Bt: memory equals MMARef applied to each");
		check(rig.mem.same_cycle_writes == 0 && rig.sim.stores_in_flight == 0 && rig.unit.log.max_busy_engines == 3,
			"one L1 request per cycle, stores_in_flight back to 0, all 3 engines used");
	}

	// 10. Full FP16 range through the unit (M2.5c): every finite code plus +-0, +-Inf, NaN and subnormals in A and Bt,
	//     random FP32 bit patterns (specials included) in C. D is compared by the contract rule (bitwise, any NaN
	//     equals any NaN); every other byte must be untouched.
	{
		Rng rng{0x57494445ull};
		const uint16_t specials[] = {0x0000, 0x8000, 0x7c00, 0xfc00, 0x7e00, 0xfe01, 0x0001, 0x8001, 0x03ff, 0x0400, 0x7bff, 0xfbff};
		auto any_half = [&]() -> uint16_t {
			if(rng.below(8) == 0) return specials[rng.below(sizeof(specials) / sizeof(specials[0]))];
			for(;;) { const uint16_t h = uint16_t(rng.next()); if(((h >> 10) & 31) != 31) return h; }
		};
		uint32_t cases = 0, d_bad = 0, other_bad = 0, nans = 0;
		for(int t = 0; t < 80; ++t)
		{
			Rig rig(1, 3, 1 + rng.below(64), 1 + rng.below(20), 1 << 18);
			MMADesc::Fields f{};
			f.m = 1 + rng.below(16); f.n = 1 + rng.below(16); f.k = 1 + rng.below(32);
			f.lda = f.k + rng.below(3); f.ldb = f.k + rng.below(3); f.ldc = f.n + rng.below(3); f.ldd = f.n + rng.below(3);
			f.a = 0x1000; f.bt = 0x4000; f.c = 0x8000; f.d = rng.below(4) == 0 ? f.c : 0xc000;
			if(f.d == f.c) f.ldd = f.ldc;
			for(auto& b : rig.mem.bytes) b = uint8_t(rng.next());
			for(uint32_t i = 0; i < f.m; ++i)
				for(uint32_t q = 0; q < f.k; ++q) { const uint16_t h = any_half(); std::memcpy(&rig.mem.bytes[f.a + (uint64_t(i) * f.lda + q) * 2], &h, 2); }
			for(uint32_t j = 0; j < f.n; ++j)
				for(uint32_t q = 0; q < f.k; ++q) { const uint16_t h = any_half(); std::memcpy(&rig.mem.bytes[f.bt + (uint64_t(j) * f.ldb + q) * 2], &h, 2); }
			for(uint32_t i = 0; i < f.m; ++i)
				for(uint32_t j = 0; j < f.n; ++j)
				{
					uint32_t bits = uint32_t(rng.next());
					if(rng.below(16) == 0) bits = (rng.below(2) << 31) | 0x7f800000u | (rng.below(4) == 0 ? 0x400000u : 0u); //Inf or NaN
					std::memcpy(&rig.mem.bytes[f.c + (uint64_t(i) * f.ldc + j) * 4], &bits, 4);
				}
			std::vector<uint8_t> expect = rig.mem.bytes;
			const MMARef::Shape s{f.m, f.n, f.k, f.lda, f.ldb, f.ldc, f.ldd};
			MMARef::mma(s, reinterpret_cast<const uint16_t*>(expect.data() + f.a), reinterpret_cast<const uint16_t*>(expect.data() + f.bt),
				reinterpret_cast<const float*>(expect.data() + f.c), reinterpret_cast<float*>(expect.data() + f.d));
			std::vector<std::deque<MemoryRequest>> q(1);
			q[0].push_back(make_request(f, 0, 9, 1));
			const auto r = rig.run(q);
			++cases;
			if(r.size() != 1 || r[0].status != 0) { ++d_bad; continue; }
			// D elements by the contract rule; then blank D in both copies and require every other byte equal.
			for(uint32_t i = 0; i < f.m; ++i)
				for(uint32_t j = 0; j < f.n; ++j)
				{
					const uint64_t at = f.d + (uint64_t(i) * f.ldd + j) * 4;
					float want, got;
					std::memcpy(&want, &expect[at], 4);
					std::memcpy(&got, &rig.mem.bytes[at], 4);
					d_bad += !MMARef::same_result(want, got);
					nans += want != want;
					std::memset(&expect[at], 0, 4);
					std::memset(&rig.mem.bytes[at], 0, 4);
				}
			other_bad += rig.mem.bytes != expect;
		}
		check(d_bad == 0 && other_bad == 0, std::to_string(cases) + " descriptors over the full FP16 range with specials: D equals MMARef by the contract rule (" +
			std::to_string(nans) + " NaN results), every other byte untouched");
	}

	// 11. The largest tile, 64x64x64, with row strides up to 4000 elements (M2.5c): memory equals MMARef, and the
	//     traffic is exactly the sectors the rows touch: with rows starting on a sector A and Bt take 4 sectors a row,
	//     C 8, and D is written in 8 pieces a row.
	{
		Rng rng{0x4d415854ull};
		bool ok = true;
		std::string seen;
		for(uint32_t ld : {64u, 1008u, 4000u}) // multiples of 16 and 8: every row starts on a sector
		{
			Rig rig(1, 5, 256, 8, size_t(8) << 20);
			MMADesc::Fields f{0x10000, 0x10000 + uint64_t(64) * ld * 2, 0x10000 + uint64_t(128) * ld * 2, 0, ld, ld, ld, ld, 64, 64, 64};
			f.d = f.c + uint64_t(64) * ld * 4;
			for(auto& b : rig.mem.bytes) b = uint8_t(rng.next());
			for(uint32_t i = 0; i < 64; ++i)
				for(uint32_t q = 0; q < 64; ++q)
				{
					const uint16_t a = uint16_t((rng.below(2) << 15) | ((13 + rng.below(4)) << 10) | rng.below(1024));
					const uint16_t b = uint16_t((rng.below(2) << 15) | ((13 + rng.below(4)) << 10) | rng.below(1024));
					const float c = float(int(rng.below(2001)) - 1000) / 64.0f;
					std::memcpy(&rig.mem.bytes[f.a + (uint64_t(i) * ld + q) * 2], &a, 2);
					std::memcpy(&rig.mem.bytes[f.bt + (uint64_t(i) * ld + q) * 2], &b, 2);
					std::memcpy(&rig.mem.bytes[f.c + (uint64_t(i) * ld + q) * 4], &c, 4);
				}
			std::vector<uint8_t> expect = rig.mem.bytes;
			const MMARef::Shape s{64, 64, 64, ld, ld, ld, ld};
			MMARef::mma(s, reinterpret_cast<const uint16_t*>(expect.data() + f.a), reinterpret_cast<const uint16_t*>(expect.data() + f.bt),
				reinterpret_cast<const float*>(expect.data() + f.c), reinterpret_cast<float*>(expect.data() + f.d));
			std::vector<std::deque<MemoryRequest>> q(1);
			q[0].push_back(make_request(f, 0, 3, 0));
			const auto r = rig.run(q);
			const bool this_ok = r.size() == 1 && r[0].status == 0 && rig.mem.bytes == expect && rig.mem.loads == 64 * 4 + 64 * 4 + 64 * 8 &&
				rig.mem.stores == 64 * 8 && rig.unit.log.macs == 64 * 64 * 64 && rig.unit.log.compute_cycles == 64 * 64 * 64 / 256 + 5;
			ok = ok && this_ok;
			seen += " ld " + std::to_string(ld) + (this_ok ? " ok" : " BAD");
		}
		check(ok, "64x64x64:" + seen + " (1024 loads, 512 stores, 262144 multiply-adds, compute 1029 cycles each)");
	}

	// 12. TM scratchpad (M2.7b): issue-to-return = latency + 1 (written on clock fall, served on the next rise);
	// a store returns a zero-size acknowledgement that keeps write_ack; a port is served in order, one request
	// per cycle; at most `banks` requests per cycle, one per 32-byte bank; the queue holds queue_depth requests.
	{
		using Units::UnitScratchpad;
		struct Got { uint port; uint64_t cycle; MemoryReturn ret; };
		auto req = [](MemoryRequest::Type type, uint port, uint64_t offset, uint size, uint64_t value) {
			MemoryRequest r;
			r.type = type;
			r.size = uint8_t(size);
			r.port = uint16_t(port);
			r.vaddr = Scratchpad::BASE + offset;
			r.flags.write_ack = type == MemoryRequest::Type::STORE;
			r.dst.push(port, 4);
			if(type == MemoryRequest::Type::STORE) std::memcpy(r.data, &value, size);
			return r;
		};
		auto drive = [](UnitScratchpad& sp, std::vector<std::deque<MemoryRequest>> q, uint64_t cycles) {
			std::vector<Got> got;
			for(uint64_t cycle = 0; cycle < cycles; ++cycle)
			{
				sp.clock_rise();
				for(uint p = 0; p < q.size(); ++p)
					while(sp.return_port_read_valid(p)) got.push_back({p, cycle, sp.read_return(p)});
				for(uint p = 0; p < q.size(); ++p)
					if(!q[p].empty() && sp.request_port_write_valid(p)) { sp.write_request(q[p].front()); q[p].pop_front(); }
				sp.clock_fall();
			}
			return got;
		};
		auto value_of = [](const MemoryReturn& r) { uint64_t v = 0; std::memcpy(&v, r.data, r.size); return v; };
		UnitScratchpad::Configuration cfg;
		cfg.num_ports = 4; cfg.latency = 4; cfg.banks = 2; cfg.queue_depth = 4;
		{
			UnitScratchpad sp(cfg);
			std::vector<std::deque<MemoryRequest>> q(4);
			q[0] = {req(MemoryRequest::Type::STORE, 0, 64, 8, 0x1122334455667788ull), req(MemoryRequest::Type::LOAD, 0, 64, 8, 0),
				req(MemoryRequest::Type::LOAD, 0, 4096, 4, 0)};
			const auto got = drive(sp, q, 20);
			const bool ok = got.size() == 3 && got[0].cycle == 5 && got[0].ret.type == MemoryRequest::Type::STORE && got[0].ret.size == 0 &&
				got[0].ret.flags.write_ack && got[1].cycle == 6 && value_of(got[1].ret) == 0x1122334455667788ull &&
				got[2].cycle == 7 && value_of(got[2].ret) == 0 && sp.log.stores == 1 && sp.log.loads == 2 &&
				std::memcmp(sp.data() + 64, "\x88\x77\x66\x55\x44\x33\x22\x11", 8) == 0;
			check(ok, "scratchpad: store acknowledged after latency + 1 (size 0, write_ack kept); the same port's load then sees it; untouched bytes read 0");
		}
		{
			UnitScratchpad sp(cfg);
			std::vector<std::deque<MemoryRequest>> q(4);
			for(uint p = 0; p < 4; ++p) q[p] = {req(MemoryRequest::Type::LOAD, p, 32 * p, 8, 0)}; // banks 0, 1, 0, 1
			const auto got = drive(sp, q, 20);
			uint at5 = 0, at6 = 0;
			for(const auto& g : got) { at5 += g.cycle == 5; at6 += g.cycle == 6; }
			check(got.size() == 4 && at5 == 2 && at6 == 2 && sp.log.bank_conflicts == 0,
				"scratchpad: four ports on two banks are served two per cycle");
		}
		{
			UnitScratchpad sp(cfg);
			std::vector<std::deque<MemoryRequest>> q(4);
			q[0] = {req(MemoryRequest::Type::LOAD, 0, 0, 4, 0)};
			q[1] = {req(MemoryRequest::Type::LOAD, 1, 64, 4, 0)}; // block 2: bank 0 again
			const auto got = drive(sp, q, 20);
			check(got.size() == 2 && got[0].cycle == 5 && got[1].cycle == 6 && sp.log.bank_conflicts == 1,
				"scratchpad: two ports on one bank take two cycles (1 bank conflict)");
		}
		{
			UnitScratchpad sp(cfg);
			std::vector<std::deque<MemoryRequest>> q(4);
			q[0] = {req(MemoryRequest::Type::LOAD, 0, 0, 4, 0), req(MemoryRequest::Type::LOAD, 0, 32, 4, 0), req(MemoryRequest::Type::LOAD, 0, 64, 4, 0)};
			const auto got = drive(sp, q, 20);
			check(got.size() == 3 && got[0].cycle == 5 && got[1].cycle == 6 && got[2].cycle == 7 && got[0].ret.vaddr == Scratchpad::BASE &&
				got[2].ret.vaddr == Scratchpad::BASE + 64, "scratchpad: one port is served in order, one request per cycle, even on free banks");
		}
		{
			UnitScratchpad sp(cfg);
			for(uint i = 0; i < 4; ++i) sp.write_request(req(MemoryRequest::Type::LOAD, 1, 0, 4, 0));
			const bool full = !sp.request_port_write_valid(1) && sp.request_port_write_valid(0);
			sp.clock_rise();
			check(full && sp.request_port_write_valid(1), "scratchpad: a port holds queue_depth requests, and takes one more once one is served");
		}
	}

	// 13. Matrix unit with scratchpad operands (M2.7d): random descriptors whose A, Bt, C (or a null C) and D each lie
	//     in global memory (the fake L1) or in a real UnitScratchpad, two TPs and one or two engines. After the
	//     answers, both spaces (every byte, padding and garbage included) equal MMARef applied to a copy of both;
	//     operands in the scratchpad cause no L1 traffic and global ones no scratchpad traffic.
	{
		using Units::UnitScratchpad;
		const uint64_t S = Scratchpad::BASE;
		struct SRig
		{
			Simulator sim;
			FakeMemory mem;
			UnitScratchpad sp;
			UnitMMA unit;
			static UnitScratchpad::Configuration sp_config()
			{
				UnitScratchpad::Configuration c;
				c.num_ports = 2; c.latency = 4; c.banks = 4; c.queue_depth = 4; // port 0: a TP, port 1: the matrix unit
				return c;
			}
			static UnitMMA::Configuration config(FakeMemory* mem, UnitScratchpad* sp, bool write_ack, uint engines, uint macs)
			{
				UnitMMA::Configuration c = Rig::config(2, 3, macs, mem, write_ack, engines);
				c.scratchpad = sp;
				c.scratch_port = 1;
				c.scratch_bytes = Scratchpad::BYTES;
				return c;
			}
			SRig(bool write_ack, uint engines, uint macs) : mem(1 << 18, 7), sp(sp_config()), unit(config(&mem, &sp, write_ack, engines, macs))
			{
				mem.simulator = &sim; sp.simulator = &sim; unit.simulator = &sim;
			}
			// Writes bytes into the scratchpad through the TP port, as stores that stay inside one 32-byte block.
			void preload(uint64_t offset, const std::vector<uint8_t>& data)
			{
				std::deque<MemoryRequest> q;
				for(uint64_t p = 0; p < data.size();)
				{
					const uint64_t stop = std::min<uint64_t>(data.size(), ((offset + p) & ~31ull) + 32 - offset);
					MemoryRequest r;
					r.type = MemoryRequest::Type::STORE;
					r.size = uint8_t(stop - p);
					r.port = 0;
					r.vaddr = S + offset + p;
					r.flags.write_ack = 1;
					std::memcpy(r.data, data.data() + p, r.size);
					q.push_back(r);
					p = stop;
				}
				size_t acks = 0, want = q.size();
				for(uint64_t cycle = 0; cycle < 100000 && acks < want; ++cycle)
				{
					sp.clock_rise();
					while(sp.return_port_read_valid(0)) { sp.read_return(0); ++acks; }
					if(!q.empty() && sp.request_port_write_valid(0)) { sp.write_request(q.front()); q.pop_front(); }
					sp.clock_fall();
				}
				_assert(acks == want);
			}
			std::vector<Returned> run(std::vector<std::deque<MemoryRequest>> pending)
			{
				std::vector<Returned> out;
				size_t expected = 0;
				for(auto& q : pending) expected += q.size();
				for(uint64_t cycle = 0; cycle < 2000000 && out.size() < expected; ++cycle)
				{
					mem.clock_rise(); sp.clock_rise(); unit.clock_rise(); // main.cpp registers the scratchpad before the matrix unit
					for(uint p = 0; p < pending.size(); ++p)
						if(unit.return_port_read_valid(p))
						{
							MemoryReturn ret = unit.read_return(p);
							BitStack58 dst = ret.dst;
							const uint32_t thread = uint32_t(dst.pop(4));
							const ISA::RISCV::DstReg reg(uint16_t(dst.pop(9)));
							out.push_back({cycle, p, thread, uint32_t(reg.index), ret.data_u32, ret.size});
						}
					for(uint p = 0; p < pending.size(); ++p)
						if(!pending[p].empty() && unit.request_port_write_valid(p)) { unit.write_request(pending[p].front()); pending[p].pop_front(); }
					unit.clock_fall(); sp.clock_fall(); mem.clock_fall();
				}
				return out;
			}
		};
		auto sectors_of = [](uint64_t base, uint32_t rows, uint32_t ld, uint32_t row_bytes, uint32_t eb, std::vector<uint64_t>& list) {
			for(uint32_t x = 0; x < rows; ++x)
				for(uint64_t a = (base + uint64_t(x) * ld * eb) & ~31ull; a < base + uint64_t(x) * ld * eb + row_bytes; a += 32) list.push_back(a);
		};
		auto count_unique = [](std::vector<uint64_t> list) { std::sort(list.begin(), list.end()); return uint64_t(std::unique(list.begin(), list.end()) - list.begin()); };

		Rng rng{0x53435241ull};
		uint32_t cases = 0, bad_bytes = 0, bad_traffic = 0, null_c = 0, all_scratch = 0, mixed = 0;
		for(int t = 0; t < 80; ++t)
		{
			const bool write_ack = rng.below(2);
			SRig rig(write_ack, 1 + rng.below(2), 1 + rng.below(64));
			MMADesc::Fields f{};
			f.m = 1 + rng.below(16); f.n = 1 + rng.below(16); f.k = 1 + rng.below(32);
			f.lda = f.k + rng.below(4); f.ldb = f.k + rng.below(4); f.ldc = f.n + rng.below(4); f.ldd = f.n + rng.below(4);
			bool in_s[5];
			for(bool& x : in_s) x = rng.below(2);
			f.a  = in_s[0] ? S + 0x0000 + 2 * rng.below(64) : 0x01000 + 2 * rng.below(64);
			f.bt = in_s[1] ? S + 0x2000 + 2 * rng.below(64) : 0x08000 + 2 * rng.below(64);
			f.c  = in_s[2] ? S + 0x4000 + 4 * rng.below(64) : 0x10000 + 4 * rng.below(64);
			f.d  = in_s[3] ? S + 0x6000 + 4 * rng.below(64) : 0x20000 + 4 * rng.below(64);
			const uint64_t d2 = in_s[4] ? S + 0x8000 + 4 * rng.below(64) : 0x30000 + 4 * rng.below(64); // second TP's D
			const bool has_c = rng.below(4) != 0;
			if(!has_c) { f.c = 0; ++null_c; }
			else if(rng.below(4) == 0) { f.d = f.c; f.ldd = f.ldc; } // in place, in either space
			const bool every_scratch = in_s[0] && in_s[1] && (!has_c || in_s[2]) && in_s[3];
			all_scratch += every_scratch;
			mixed += !every_scratch && (in_s[0] || in_s[1] || (has_c && in_s[2]) || in_s[3]);

			// Both spaces: garbage everywhere, then the operands. g and s are the host copies MMARef works on.
			std::vector<uint8_t> g(rig.mem.bytes.size()), sc(0xa000);
			for(auto& b : g) b = uint8_t(rng.next());
			for(auto& b : sc) b = uint8_t(rng.next());
			auto at = [&](uint64_t addr) { return addr >= S ? sc.data() + (addr - S) : g.data() + addr; };
			for(uint32_t i = 0; i < f.m; ++i)
				for(uint32_t q = 0; q < f.k; ++q)
				{
					const uint16_t h = uint16_t((rng.below(2) << 15) | ((13 + rng.below(4)) << 10) | rng.below(1024));
					std::memcpy(at(f.a + (uint64_t(i) * f.lda + q) * 2), &h, 2);
				}
			for(uint32_t j = 0; j < f.n; ++j)
				for(uint32_t q = 0; q < f.k; ++q)
				{
					const uint16_t h = uint16_t((rng.below(2) << 15) | ((13 + rng.below(4)) << 10) | rng.below(1024));
					std::memcpy(at(f.bt + (uint64_t(j) * f.ldb + q) * 2), &h, 2);
				}
			if(has_c)
				for(uint32_t i = 0; i < f.m; ++i)
					for(uint32_t j = 0; j < f.n; ++j)
					{
						const float c = MMARef::fp16_to_fp32(uint16_t((rng.below(2) << 15) | ((14 + rng.below(4)) << 10) | rng.below(1024)));
						std::memcpy(at(f.c + (uint64_t(i) * f.ldc + j) * 4), &c, 4);
					}
			rig.mem.bytes = g;
			rig.preload(0, sc);

			MMADesc::Fields f2 = f;
			f2.d = d2; f2.ldd = f.n + rng.below(4);
			const MMARef::Shape s1{f.m, f.n, f.k, f.lda, f.ldb, f.ldc, f.ldd}, s2{f.m, f.n, f.k, f.lda, f.ldb, f.ldc, f2.ldd};
			auto ref = [&](const MMARef::Shape& s, const MMADesc::Fields& x) {
				return MMARef::mma(s, reinterpret_cast<const uint16_t*>(at(x.a)), reinterpret_cast<const uint16_t*>(at(x.bt)),
					has_c ? reinterpret_cast<const float*>(at(x.c)) : nullptr, reinterpret_cast<float*>(at(x.d)));
			};
			// The second instruction reads A, Bt, C before the first may have written D over C, so it gets its own C copy
			// only when the first is in place; to keep the two independent, an in-place first instruction runs alone.
			const bool two = f.d != f.c;
			const bool ref_ok = ref(s1, f) == MMARef::Status::Ok && (!two || ref(s2, f2) == MMARef::Status::Ok);

			std::vector<std::deque<MemoryRequest>> q(2);
			q[0].push_back(make_request(f, 0, 9, 1));
			if(two) q[1].push_back(make_request(f2, 1, 10, 2));
			const auto r = rig.run(q);
			++cases;
			bool ok = ref_ok && r.size() == (two ? 2u : 1u);
			for(const auto& x : r) ok &= x.status == 0;
			ok &= rig.mem.bytes == g && std::memcmp(rig.sp.data(), sc.data(), sc.size()) == 0;
			bad_bytes += !ok;

			// Traffic per space.
			std::vector<uint64_t> gl, sl;
			auto add = [&](uint64_t base, uint32_t rows, uint32_t ld, uint32_t row_bytes, uint32_t eb) { sectors_of(base, rows, ld, row_bytes, eb, base >= S ? sl : gl); };
			add(f.a, f.m, f.lda, f.k * 2, 2); add(f.bt, f.n, f.ldb, f.k * 2, 2);
			if(has_c) add(f.c, f.m, f.ldc, f.n * 4, 4);
			const uint64_t per = two ? 2 : 1, gload = count_unique(gl) * per, sload = count_unique(sl) * per;
			const uint64_t gstore_bytes = (f.d < S ? uint64_t(f.m) * f.n * 4 : 0) + (two && d2 < S ? uint64_t(f.m) * f.n * 4 : 0);
			const bool traffic_ok = rig.mem.loads == gload && rig.unit.log.sector_loads == gload && rig.unit.log.scratch_loads == sload &&
				rig.mem.store_bytes == gstore_bytes && rig.unit.log.store_bytes == gstore_bytes &&
				rig.sp.log.bytes_written == sc.size() + uint64_t(f.m) * f.n * 4 * per - gstore_bytes &&
				rig.sim.stores_in_flight == 0 && rig.mem.same_cycle_writes == 0;
			bad_traffic += !traffic_ok;
		}
		check(bad_bytes == 0, std::to_string(cases) + " random scratch/global descriptors (" + std::to_string(all_scratch) + " all in scratch, " +
			std::to_string(mixed) + " mixed, " + std::to_string(null_c) + " null C): status 0, both spaces equal MMARef on a copy of both");
		check(bad_traffic == 0, "scratch operands load only through the scratchpad port, global ones only through the L1; D bytes go to their own space; stores_in_flight back to 0");

		// D in the scratchpad is answered only after the scratchpad acknowledged every piece, even with write_ack off.
		{
			SRig rig(false, 1, 64);
			const MMADesc::Fields f{0x1000, 0x2000, 0, S + 0x100, 8, 8, 8, 8, 8, 8, 8};
			std::vector<std::deque<MemoryRequest>> q(2);
			q[0].push_back(make_request(f, 0, 9, 1));
			const auto r = rig.run(q);
			check(r.size() == 1 && r[0].status == 0 && rig.unit.log.scratch_stores == 8 && rig.sp.log.stores == 8 && rig.unit.log.ack_cycles > 0 &&
				rig.mem.stores == 0, "D in the scratchpad (write_ack off): 8 row stores, all acknowledged before the answer, no DRAM store");
		}
		// An operand crossing the end of the window: BadAddress, no traffic in either space.
		{
			SRig rig(true, 1, 64);
			const MMADesc::Fields f{S + Scratchpad::BYTES - 64, 0x2000, 0, 0x3000, 8, 8, 8, 8, 8, 8, 8};
			std::vector<std::deque<MemoryRequest>> q(2);
			q[0].push_back(make_request(f, 0, 9, 1));
			const auto r = rig.run(q);
			check(r.size() == 1 && r[0].status == uint32_t(MMADesc::Status::BadAddress) && rig.mem.loads == 0 && rig.sp.log.loads == 0 &&
				rig.sp.log.stores == 0, "A crossing the end of the scratchpad window: BadAddress, no traffic");
		}
	}

	// 14. Named TM barriers in the thread scheduler (M2.7e): a round is released when `count` threads have arrived,
	//     not before, each waiter getting the id's completed-round count; ids are independent; and threads parked at
	//     the global barrier (which cannot complete here: not every thread arrives) are neither released nor in the way.
	{
		using Units::UnitThreadScheduler;
		Simulator sim;
		UnitThreadScheduler ts(2, 4, 1, 0, nullptr, 32); // 2 TPs x 4 threads; the named path never uses the register file
		ts.simulator = &sim;
		auto barrier_req = [](uint port, uint thread, paddr_t address, uint32_t data) {
			MemoryRequest r;
			r.type = MemoryRequest::Type::BARRIER;
			r.size = sizeof(uint32_t);
			r.port = uint16_t(port);
			r.paddr = address;
			r.data_u32 = data;
			r.dst.push(ISA::RISCV::DstReg(5, ISA::RISCV::RegType::UINT32).u9, 9);
			r.dst.push(thread, 4);
			return r;
		};
		struct Got { uint64_t cycle; uint port, thread; uint32_t value; };
		std::vector<Got> got;
		std::vector<std::deque<MemoryRequest>> q(2);
		auto run = [&](uint64_t cycles) {
			for(uint64_t c = 0; c < cycles; ++c, ++sim.current_cycle)
			{
				ts.clock_rise();
				for(uint p = 0; p < 2; ++p)
					while(ts.return_port_read_valid(p))
					{
						MemoryReturn r = ts.read_return(p);
						BitStack58 dst = r.dst;
						const uint thread = uint(dst.pop(4));
						got.push_back({sim.current_cycle, p, thread, r.data_u32});
					}
				for(uint p = 0; p < 2; ++p)
					if(!q[p].empty() && ts.request_port_write_valid(p)) { ts.write_request(q[p].front()); q[p].pop_front(); }
				ts.clock_fall();
			}
		};
		const paddr_t NAMED = UnitThreadScheduler::NAMED_BARRIER_ADDRESS, GLOBAL = UnitThreadScheduler::BARRIER_ADDRESS;
		// Threads 0..2 of TP 0 park at the global barrier; id 1 with count 3: TP 1 threads 0, 1, then later thread 2.
		for(uint t = 0; t < 3; ++t) q[0].push_back(barrier_req(0, t, GLOBAL, 0));
		q[1].push_back(barrier_req(1, 0, NAMED, Scratchpad::named_barrier_operand(1, 3)));
		q[1].push_back(barrier_req(1, 1, NAMED, Scratchpad::named_barrier_operand(1, 3)));
		run(20);
		const bool none_early = got.empty();
		q[1].push_back(barrier_req(1, 2, NAMED, Scratchpad::named_barrier_operand(1, 3)));
		run(20);
		bool round1 = got.size() == 3;
		for(const auto& g : got) round1 &= g.port == 1 && g.value == 1;
		// id 1 again (round 2) and id 2 (count 1) interleaved: id 2 releases on its own; id 1 round 2 after its 3 arrivals.
		got.clear();
		q[1].push_back(barrier_req(1, 0, NAMED, Scratchpad::named_barrier_operand(1, 3)));
		q[0].push_back(barrier_req(0, 3, NAMED, Scratchpad::named_barrier_operand(2, 1)));
		q[1].push_back(barrier_req(1, 1, NAMED, Scratchpad::named_barrier_operand(1, 3)));
		q[1].push_back(barrier_req(1, 3, NAMED, Scratchpad::named_barrier_operand(1, 3)));
		run(30);
		uint id2 = 0, id1 = 0;
		bool values = true;
		for(const auto& g : got)
		{
			if(g.port == 0) { ++id2; values &= g.thread == 3 && g.value == 1; }
			else { ++id1; values &= g.value == 2; }
		}
		check(none_early && round1 && id2 == 1 && id1 == 3 && values && ts.log.named_barriers == 3 && ts.log.barriers == 0,
			"named TM barriers: released at the count-th arrival, per-id round counts, ids independent, global-barrier waiters untouched");
	}

	std::printf("%s\n", failures ? "unit checks FAILED" : "all unit checks passed");
	return failures ? 1 : 0;
}
