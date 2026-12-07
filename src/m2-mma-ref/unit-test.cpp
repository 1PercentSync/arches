// M2.3c: cycle-level checks of the placeholder matrix unit (src/arches-v2/units/unit-mma.hpp), driven the
// way a TP drives it: requests written on clock fall, returns read on clock rise.
//
//   m2-mma-unit-test
//
// Exit code 0 only when every check passes.

#include "units/unit-mma.hpp"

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
	MemoryRequest::Type type;
};

// Runs the unit until every queued request has come back. pending[p] is the queue of requests for port p.
std::vector<Returned> run(UnitMMA& unit, std::vector<std::deque<MemoryRequest>> pending, uint64_t& first_issue, uint64_t max_cycles = 100000)
{
	std::vector<Returned> out;
	size_t expected = 0;
	for(auto& q : pending) expected += q.size();
	first_issue = ~0ull;
	for(uint64_t cycle = 0; cycle < max_cycles && out.size() < expected; ++cycle)
	{
		unit.clock_rise();
		for(uint p = 0; p < pending.size(); ++p)
			if(unit.return_port_read_valid(p))
			{
				MemoryReturn ret = unit.read_return(p);
				BitStack58 dst = ret.dst;
				const uint32_t thread = uint32_t(dst.pop(4));
				const ISA::RISCV::DstReg reg(uint16_t(dst.pop(9)));
				out.push_back({cycle, p, thread, uint32_t(reg.index), ret.data_u32, ret.size, ret.type});
			}
		for(uint p = 0; p < pending.size(); ++p)
			if(!pending[p].empty() && unit.request_port_write_valid(p))
			{
				unit.write_request(pending[p].front());
				pending[p].pop_front();
				if(first_issue == ~0ull) first_issue = cycle;
			}
		unit.clock_fall();
	}
	return out;
}

UnitMMA::Configuration config(uint clients, uint latency)
{
	UnitMMA::Configuration c;
	c.num_clients = clients;
	c.latency = latency;
	c.max_m = c.max_n = c.max_k = 64;
	return c;
}

const MMADesc::Fields VALID{0x1000, 0x1100, 0x1200, 0x1300, 3, 3, 2, 2, 2, 2, 3};

}

int main()
{
	// 1. One valid request: status, size, port and destination come back intact; latency is linear in the parameter.
	std::vector<uint64_t> latencies;
	for(uint L : {1u, 5u, 40u})
	{
		UnitMMA unit(config(4, L));
		std::vector<std::deque<MemoryRequest>> q(4);
		q[2].push_back(make_request(VALID, 2, 17, 3));
		uint64_t issued = 0;
		const auto r = run(unit, q, issued);
		const bool one = r.size() == 1;
		check(one && r[0].status == 0 && r[0].size == 4 && r[0].type == MemoryRequest::Type::MMA,
			"latency " + std::to_string(L) + ": one return, status 0, size 4, type MMA");
		check(one && r[0].port == 2 && r[0].thread == 3 && r[0].rd == 17, "latency " + std::to_string(L) + ": back to port 2, thread 3, x17");
		latencies.push_back(one ? r[0].cycle - issued : 0);
		check(unit.log.requests == 1 && unit.log.statuses[0] == 1, "latency " + std::to_string(L) + ": log counts the request");
	}
	const uint64_t overhead = latencies[0] - 1;
	check(latencies[1] == 5 + overhead && latencies[2] == 40 + overhead,
		"issue-to-return cycles = latency + " + std::to_string(overhead) + " (measured " + std::to_string(latencies[0]) + ", " + std::to_string(latencies[1]) + ", " + std::to_string(latencies[2]) + ")");

	// 2. Every unit-side status.
	{
		struct Case { const char* name; MMADesc::Fields f; MMADesc::Status want; };
		std::vector<Case> cases;
		cases.push_back({"valid", VALID, MMADesc::Status::Ok});
		MMADesc::Fields f = VALID; f.k = 0; cases.push_back({"k = 0", f, MMADesc::Status::BadShape});
		f = VALID; f.lda = 2; cases.push_back({"lda < k", f, MMADesc::Status::BadStride});
		f = VALID; f.d = f.a; cases.push_back({"D overlaps A", f, MMADesc::Status::BadAlias});
		f = VALID; f.m = 65; cases.push_back({"m = 65 > 64", f, MMADesc::Status::TooLarge});
		f = VALID; f.bt = 0x100001100ull; cases.push_back({"Bt above 4 GB", f, MMADesc::Status::BadAddress});
		f = VALID; f.a = ~0ull - 4095; cases.push_back({"A in the stack region", f, MMADesc::Status::BadAddress});
		f = VALID; f.d = 0xfffffff8u; cases.push_back({"D ends beyond 4 GB", f, MMADesc::Status::BadAddress});
		f = VALID; f.d = f.c; cases.push_back({"D == C, same ld", f, MMADesc::Status::Ok});
		f = VALID; f.d = f.c; f.ldd = 3; cases.push_back({"D == C, different ld", f, MMADesc::Status::BadAlias});
		f = VALID; f.d = f.c + 16; cases.push_back({"D right after C", f, MMADesc::Status::Ok});

		UnitMMA unit(config(1, 3));
		std::vector<std::deque<MemoryRequest>> q(1);
		for(uint i = 0; i < cases.size(); ++i) q[0].push_back(make_request(cases[i].f, 0, 5, i));
		uint64_t issued = 0;
		const auto r = run(unit, q, issued);
		check(r.size() == cases.size(), "status cases: all returned");
		for(uint i = 0; i < r.size() && i < cases.size(); ++i)
			check(r[i].thread == i && r[i].status == uint32_t(cases[i].want),
				std::string("status case '") + cases[i].name + "': want " + std::to_string(uint32_t(cases[i].want)) + " got " + std::to_string(r[i].status));
	}

	// 3. Throughput and fairness: four TPs, 25 back-to-back requests each.
	{
		UnitMMA unit(config(4, 7));
		std::vector<std::deque<MemoryRequest>> q(4);
		for(uint p = 0; p < 4; ++p)
			for(uint i = 0; i < 25; ++i) q[p].push_back(make_request(VALID, uint16_t(p), 1 + i % 31, p));
		uint64_t issued = 0;
		const auto r = run(unit, q, issued);
		bool ports_ok = r.size() == 100;
		uint per_port[4] = {};
		for(const auto& x : r)
		{
			ports_ok = ports_ok && x.thread == x.port && x.status == 0;
			++per_port[x.port];
		}
		for(uint p = 0; p < 4; ++p) ports_ok = ports_ok && per_port[p] == 25;
		check(ports_ok, "100 requests from 4 ports: each port gets back exactly its 25");
		bool one_per_cycle = true;
		for(size_t i = 1; i < r.size(); ++i) one_per_cycle = one_per_cycle && r[i].cycle > r[i - 1].cycle;
		check(one_per_cycle && r.size() == 100 && r.back().cycle - r.front().cycle >= 99, "at most one return per cycle (accepts one request per cycle)");
		check(r.size() == 100 && r.back().cycle - r.front().cycle == 99, "fully pipelined: 100 returns on 100 consecutive cycles (" + std::to_string(r.empty() ? 0 : r.back().cycle - r.front().cycle) + ")");
		check(unit.log.requests == 100, "log counts 100 requests");
	}

	std::printf("%s\n", failures ? "unit checks FAILED" : "all unit checks passed");
	return failures ? 1 : 0;
}
