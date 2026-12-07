#pragma once
#include "stdafx.hpp"

#include "unit-base.hpp"
#include "unit-memory-base.hpp"

#include "util/arbitration.hpp"
#include "mma-desc.hpp"
#include "scratchpad.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <unordered_map>
#include <vector>

namespace Arches { namespace Units {

// Matrix unit of one TM: a pool of `engines` engines (M2.4), whose operands may lie in global memory or in the
// TM scratchpad (M2.7d, docs/m2-scratchpad.md).
//
// An mma request from a TP is accepted when an engine is idle and checked (MMADesc::check). A bad
// descriptor is answered with its status after `latency` cycles, touches no memory and leaves the engine
// idle. A good one occupies the engine through four phases, one after another:
//   fetch    every 32-byte sector of A, Bt and C (none for a null C), deduplicated, loaded through the unit's
//            L1 port or, for an operand in the scratchpad window, through its scratchpad port; the values
//            used are the bytes those return
//   compute  D by contract v1 (include/mma-ref.hpp), written here independently of MMARef;
//            occupies ceil(m*n*k / macs_per_cycle) + latency cycles
//   store    D row by row in sector-sized pieces: to DRAM as uncached stores counted in stores_in_flight, or
//            into the scratchpad
//   answer   status 0 once every D store has been acknowledged: by DRAM for global D (write_ack, M2.4c; each
//            such store dropped the sector from every cache it passed, so after the answer any load from this
//            TM sees the new D), by the scratchpad for D in the scratchpad (always). With write_ack off a global
//            D is answered after its last store left (M2.4b semantics), and caches may keep old copies.
// All engines share the one L1 port and the one scratchpad port: per cycle at most one request leaves on
// each, engines taking turns. Every request carries its engine index in dst, so returns and acknowledgements
// find their engine even when two engines load the same sector.
class UnitMMA : public UnitMemoryBase
{
public:
	struct Configuration
	{
		uint num_clients{1};            // TPs of the TM, one request/return port each
		uint engines{1};                // engines in the TM's pool, each works on one instruction at a time
		uint latency{16};               // fixed pipeline cycles, added to every computation and every error answer; >= 1
		uint macs_per_cycle{64};        // FP16 multiply-adds one engine finishes per cycle (placeholder value)
		uint max_m{64}, max_n{64}, max_k{64}; // largest tile one instruction may describe
		UnitMemoryBase* cache{nullptr}; // the TM's L1
		uint cache_port{0};             // the L1 port reserved for this unit
		bool write_ack{true};           // answer a global D only after DRAM acknowledged every D store
		uint8_t store_group{0};         // 0 = default/PT, 1 = group 1 (NSS ByTM)
		UnitMemoryBase* scratchpad{nullptr}; // the TM scratchpad (M2.7d); null = operands must be global
		uint scratch_port{0};           // the scratchpad port reserved for this unit
		uint64_t scratch_bytes{0};      // size of the scratchpad window
	};

	struct Log
	{
		uint64_t requests{0};
		uint64_t statuses[7]{};         // indexed by MMADesc::Status
		uint64_t sector_loads{0}, sector_stores{0}, store_bytes{0}, macs{0}; // through the L1
		uint64_t scratch_loads{0}, scratch_stores{0};                        // through the scratchpad (M2.7d)
		uint64_t fetch_cycles{0}, compute_cycles{0}, store_cycles{0}, ack_cycles{0}; // summed over instructions
		uint64_t busy_engine_cycles{0}; // summed over cycles: engines working on an instruction
		uint64_t max_busy_engines{0};

		void reset() { *this = Log(); }
		void accumulate(const Log& o)
		{
			requests += o.requests;
			for(uint i = 0; i < 7; ++i) statuses[i] += o.statuses[i];
			sector_loads += o.sector_loads; sector_stores += o.sector_stores; store_bytes += o.store_bytes; macs += o.macs;
			scratch_loads += o.scratch_loads; scratch_stores += o.scratch_stores;
			fetch_cycles += o.fetch_cycles; compute_cycles += o.compute_cycles; store_cycles += o.store_cycles; ack_cycles += o.ack_cycles;
			busy_engine_cycles += o.busy_engine_cycles;
			max_busy_engines = std::max(max_busy_engines, o.max_busy_engines);
		}
	} log;

private:
	enum class Phase { Idle, Fetch, Compute, Store, Ack };
	enum Space { GLOBAL = 0, SCRATCH = 1 }; // which port an operand's sectors use

	struct StorePiece
	{
		paddr_t paddr;
		uint8_t size;
		uint8_t data[32];
	};

	struct Engine
	{
		Phase phase{Phase::Idle};
		MemoryRequest request;
		MMADesc::Fields f{};
		uint64_t phase_start{0}, compute_done{0};
		std::vector<paddr_t> sectors[2];
		size_t next_load[2]{}, loads_back{0};
		std::unordered_map<paddr_t, std::array<uint8_t, 32>> bytes;
		std::vector<StorePiece> pieces[2];
		size_t next_store[2]{}, acks_back{0}, acks_expected{0};
	};

	static constexpr paddr_t SECTOR = 32;
	static constexpr uint ENGINE_BITS = 8;

	Configuration _config;
	Cascade<MemoryRequest, RoundRobinArbiter<uint128_t>> _request_network;
	ReturnCascade _return_network;
	std::multimap<uint64_t, MemoryReturn> _answers; // statuses by the cycle they may leave
	std::vector<Engine> _engines;
	uint _next_port_engine[2]{};                  // round-robin start for each shared port
	uint64_t _cycle{0};

	static Space _space(uint64_t addr) { return addr >= Scratchpad::BASE ? SCRATCH : GLOBAL; }

	// FP16 bit pattern to FP32 from the value definition; exact. Any NaN stands for every NaN (contract v1).
	static float half_value(uint16_t h)
	{
		const int e = (h >> 10) & 31, m = h & 1023;
		float v;
		if(e == 31) v = m ? std::numeric_limits<float>::quiet_NaN() : std::numeric_limits<float>::infinity();
		else if(e == 0) v = std::ldexp(float(m), -24);
		else v = std::ldexp(float(m | 1024), e - 25);
		return (h & 0x8000) ? -v : v;
	}

	template<typename T> static T _element(const Engine& e, uint64_t addr)
	{
		const auto& sector = e.bytes.at(addr & ~(SECTOR - 1));
		T value;
		std::memcpy(&value, sector.data() + (addr & (SECTOR - 1)), sizeof(T));
		return value;
	}

	void _answer(const MemoryRequest& request, MMADesc::Status status, uint64_t cycle)
	{
		// Same destination register and port as the request, but only the 4-byte status:
		// the TP writes ret.size bytes into rd and the registers after it.
		MemoryReturn ret(request);
		ret.size = sizeof(uint32_t);
		ret.data_u32 = uint32_t(status);
		_answers.emplace(cycle, ret);
	}

	// An operand lies wholly in one space (MMADesc::check), so its sectors all go to that space's list.
	static void _add_rows(Engine& e, uint64_t base, uint32_t rows, uint32_t ld, uint32_t row_bytes, uint32_t element_bytes)
	{
		std::vector<paddr_t>& list = e.sectors[_space(base)];
		for(uint32_t r = 0; r < rows; ++r)
		{
			const uint64_t begin = base + uint64_t(r) * ld * element_bytes;
			for(uint64_t s = begin & ~(SECTOR - 1); s < begin + row_bytes; s += SECTOR) list.push_back(paddr_t(s));
		}
	}

	void _start_fetch(Engine& e)
	{
		for(auto& list : e.sectors) list.clear();
		_add_rows(e, e.f.a, e.f.m, e.f.lda, e.f.k * 2, 2);
		_add_rows(e, e.f.bt, e.f.n, e.f.ldb, e.f.k * 2, 2);
		if(e.f.c) _add_rows(e, e.f.c, e.f.m, e.f.ldc, e.f.n * 4, 4); // a null C is +0 and loads nothing
		e.bytes.clear();
		for(auto& list : e.sectors)
		{
			std::sort(list.begin(), list.end());
			list.erase(std::unique(list.begin(), list.end()), list.end());
			for(paddr_t s : list) e.bytes[s];
		}
		e.next_load[GLOBAL] = e.next_load[SCRATCH] = e.loads_back = 0;
		e.phase = Phase::Fetch;
		e.phase_start = _cycle;
	}

	// Contract v1: acc = C[i][j] (+0 for a null C); k ascending: acc = RNE32(acc + A[i][k] * Bt[j][k]); D[i][j] = acc.
	// Then cut D into sector-sized store pieces, row by row.
	void _compute(Engine& e) const
	{
		const MMADesc::Fields& f = e.f;
		const Space space = _space(f.d);
		for(auto& list : e.pieces) list.clear();
		std::vector<float> row(f.n);
		for(uint32_t i = 0; i < f.m; ++i)
		{
			for(uint32_t j = 0; j < f.n; ++j)
			{
				float acc = f.c ? _element<float>(e, f.c + (uint64_t(i) * f.ldc + j) * 4) : 0.0f;
				for(uint32_t q = 0; q < f.k; ++q)
				{
					const float a = half_value(_element<uint16_t>(e, f.a + (uint64_t(i) * f.lda + q) * 2));
					const float b = half_value(_element<uint16_t>(e, f.bt + (uint64_t(j) * f.ldb + q) * 2));
					acc = acc + a * b;
				}
				row[j] = acc;
			}
			const uint64_t begin = f.d + uint64_t(i) * f.ldd * 4, end = begin + uint64_t(f.n) * 4;
			for(uint64_t p = begin; p < end;)
			{
				const uint64_t stop = std::min(end, (p & ~(SECTOR - 1)) + SECTOR);
				StorePiece piece;
				piece.paddr = paddr_t(p);
				piece.size = uint8_t(stop - p);
				std::memcpy(piece.data, reinterpret_cast<const uint8_t*>(row.data()) + (p - begin), piece.size);
				e.pieces[space].push_back(piece);
				p = stop;
			}
		}
		e.next_store[GLOBAL] = e.next_store[SCRATCH] = e.acks_back = 0;
		// The scratchpad acknowledges every store; DRAM only when write_ack is on.
		e.acks_expected = e.pieces[SCRATCH].size() + (_config.write_ack ? e.pieces[GLOBAL].size() : 0);
	}

	// Phase changes that need no port: fetch done -> compute, compute done -> store.
	void _advance(Engine& e)
	{
		if(e.phase == Phase::Fetch && e.loads_back == e.sectors[GLOBAL].size() + e.sectors[SCRATCH].size())
		{
			_compute(e);
			const uint64_t macs = uint64_t(e.f.m) * e.f.n * e.f.k;
			e.compute_done = _cycle + (macs + _config.macs_per_cycle - 1) / _config.macs_per_cycle + _config.latency;
			log.macs += macs;
			log.fetch_cycles += _cycle - e.phase_start;
			e.phase_start = _cycle;
			e.phase = Phase::Compute;
		}
		else if(e.phase == Phase::Compute && _cycle >= e.compute_done)
		{
			log.compute_cycles += _cycle - e.phase_start;
			e.phase_start = _cycle;
			e.phase = Phase::Store;
		}
	}

	// All stores out -> wait for acknowledgements, if any are due; all acknowledged -> answer.
	void _finish_store(Engine& e)
	{
		if(e.phase == Phase::Store && e.next_store[GLOBAL] == e.pieces[GLOBAL].size() && e.next_store[SCRATCH] == e.pieces[SCRATCH].size())
		{
			log.store_cycles += _cycle + 1 - e.phase_start;
			e.phase_start = _cycle + 1;
			if(e.acks_expected) e.phase = Phase::Ack;
			else
			{
				_answer(e.request, MMADesc::Status::Ok, _cycle + 1);
				e.phase = Phase::Idle;
			}
		}
		else if(e.phase == Phase::Ack && e.acks_back == e.acks_expected)
		{
			log.ack_cycles += _cycle + 1 - e.phase_start;
			_answer(e.request, MMADesc::Status::Ok, _cycle + 1);
			e.phase = Phase::Idle;
		}
	}

	bool _wants_port(const Engine& e, Space space) const
	{
		return (e.phase == Phase::Fetch && e.next_load[space] < e.sectors[space].size()) ||
			(e.phase == Phase::Store && e.next_store[space] < e.pieces[space].size());
	}

	void _issue(Engine& e, uint index, Space space)
	{
		MemoryRequest r;
		r.port = uint16_t(space == SCRATCH ? _config.scratch_port : _config.cache_port);
		r.dst.push(index, ENGINE_BITS);
		if(e.phase == Phase::Fetch)
		{
			r.type = MemoryRequest::Type::LOAD;
			r.size = SECTOR;
			r.paddr = e.sectors[space][e.next_load[space]++];
			++(space == SCRATCH ? log.scratch_loads : log.sector_loads);
		}
		else
		{
			const StorePiece& piece = e.pieces[space][e.next_store[space]++];
			r.type = MemoryRequest::Type::STORE;
			r.size = piece.size;
			r.paddr = piece.paddr;
			std::memcpy(r.data, piece.data, piece.size);
			if(space == SCRATCH)
			{
				r.flags.write_ack = 1; // the scratchpad acknowledges every store anyway
				++log.scratch_stores;
			}
			else
			{
				r.flags.omit_cache = 0b1111; // like a TP store: past every cache straight to DRAM
				r.flags.write_ack = _config.write_ack;
				r.flags.store_group = _config.store_group;
				simulator->stores_in_flight++; // DRAM decrements it; barriers and the end of the run wait for 0
				simulator->group_stores_in_flight[_config.store_group]++;
				++log.sector_stores;
				log.store_bytes += piece.size;
			}
		}
		(space == SCRATCH ? _config.scratchpad : _config.cache)->write_request(r);
	}

	// One return from the L1 or the scratchpad: an operand sector or a store acknowledgement; dst names the engine.
	void _take_return(MemoryReturn ret)
	{
		const uint index = uint(ret.dst.pop(ENGINE_BITS));
		_assert(index < _engines.size());
		Engine& e = _engines[index];
		if(ret.type == MemoryRequest::Type::STORE)
		{
			_assert((e.phase == Phase::Store || e.phase == Phase::Ack) && e.acks_back < e.acks_expected);
			++e.acks_back;
		}
		else
		{
			_assert(e.phase == Phase::Fetch && ret.type == MemoryRequest::Type::LOAD);
			auto it = e.bytes.find(ret.paddr);
			_assert(it != e.bytes.end() && ret.size == SECTOR);
			std::memcpy(it->second.data(), ret.data, SECTOR);
			++e.loads_back;
		}
	}

public:
	UnitMMA(const Configuration& config) : UnitMemoryBase(), _config(config),
		_request_network(config.num_clients, 1), _return_network(1, config.num_clients), _engines(config.engines)
	{
		_assert(config.engines >= 1 && config.engines < (1u << ENGINE_BITS) && config.latency >= 1 && config.macs_per_cycle >= 1);
	}

	void clock_rise() override
	{
		_request_network.clock();

		if(_config.cache && _config.cache->return_port_read_valid(_config.cache_port))
			_take_return(_config.cache->read_return(_config.cache_port));
		if(_config.scratchpad && _config.scratchpad->return_port_read_valid(_config.scratch_port))
			_take_return(_config.scratchpad->read_return(_config.scratch_port));

		// Accept one request per cycle while some engine is idle; a bad descriptor leaves it idle.
		auto idle = std::find_if(_engines.begin(), _engines.end(), [](const Engine& e) { return e.phase == Phase::Idle; });
		if(idle != _engines.end() && _request_network.is_read_valid(0))
		{
			const MemoryRequest request = _request_network.read(0);
			_assert(request.type == MemoryRequest::Type::MMA && request.size == MMADesc::PAYLOAD_BYTES);
			uint8_t flags = 0;
			const MMADesc::Fields f = MMADesc::from_payload(request.data, flags);
			const MMADesc::Status status = MMADesc::check(f, flags, _config.max_m, _config.max_n, _config.max_k,
				_config.scratchpad ? _config.scratch_bytes : 0);
			++log.requests;
			++log.statuses[uint32_t(status)];
			if(status != MMADesc::Status::Ok) _answer(request, status, _cycle + _config.latency);
			else
			{
				_assert(_config.cache);
				idle->request = request;
				idle->f = f;
				_start_fetch(*idle);
			}
		}
	}

	void clock_fall() override
	{
		for(Engine& e : _engines) _advance(e);

		// One request per cycle on each port, engines in turn.
		for(Space space : {GLOBAL, SCRATCH})
		{
			UnitMemoryBase* port = space == SCRATCH ? _config.scratchpad : _config.cache;
			const uint port_index = space == SCRATCH ? _config.scratch_port : _config.cache_port;
			if(!port || !port->request_port_write_valid(port_index)) continue;
			for(uint t = 0; t < _engines.size(); ++t)
			{
				const uint index = (_next_port_engine[space] + t) % _engines.size();
				if(!_wants_port(_engines[index], space)) continue;
				_issue(_engines[index], index, space);
				_next_port_engine[space] = (index + 1) % _engines.size();
				break;
			}
		}

		uint64_t busy = 0;
		for(Engine& e : _engines)
		{
			_finish_store(e);
			busy += e.phase != Phase::Idle;
		}
		log.busy_engine_cycles += busy;
		log.max_busy_engines = std::max(log.max_busy_engines, busy);

		if(!_answers.empty() && _answers.begin()->first <= _cycle && _return_network.is_write_valid(0))
		{
			_return_network.write(_answers.begin()->second, 0);
			_answers.erase(_answers.begin());
		}

		++_cycle;
		_return_network.clock();
	}

	bool request_port_write_valid(uint port_index) override
	{
		return _request_network.is_write_valid(port_index);
	}

	void write_request(const MemoryRequest& request) override
	{
		_request_network.write(request, request.port);
	}

	bool return_port_read_valid(uint port_index) override
	{
		return _return_network.is_read_valid(port_index);
	}

	const MemoryReturn& peek_return(uint port_index) override
	{
		return _return_network.peek(port_index);
	}

	const MemoryReturn read_return(uint port_index) override
	{
		return _return_network.read(port_index);
	}
};

}}
