#pragma once
#include "stdafx.hpp"

#include "unit-base.hpp"
#include "unit-memory-base.hpp"

#include "util/arbitration.hpp"
#include "mma-desc.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <unordered_map>
#include <vector>

namespace Arches { namespace Units {

// Matrix unit of one TM (M2.4b: one engine, memory to memory).
//
// An mma request from a TP is checked (MMADesc::check). A bad descriptor is answered with its status
// after `latency` cycles and touches no memory. A good one goes through four phases, one after another:
//   fetch    every 32-byte sector of A, Bt and C, deduplicated, loaded through the unit's L1 port,
//            at most one request per cycle; the values used are the bytes the L1 returns
//   compute  D by contract v1 (include/mma-ref.hpp), written here independently of MMARef;
//            occupies ceil(m*n*k / macs_per_cycle) + latency cycles
//   store    D row by row in sector-sized pieces, as uncached stores counted in stores_in_flight,
//            at most one request per cycle
//   answer   status 0 once every D store has been acknowledged by DRAM (write_ack, M2.4c). Each such
//            store dropped the sector from every cache it passed, so after the answer any load from this
//            TM sees the new D. With write_ack off, the answer follows the last store into the L1 instead
//            (M2.4b semantics), and caches may keep old copies of D.
// The engine accepts the next request only when it is idle.
class UnitMMA : public UnitMemoryBase
{
public:
	struct Configuration
	{
		uint num_clients{1};            // TPs of the TM, one request/return port each
		uint latency{16};               // fixed pipeline cycles, added to every computation and every error answer; >= 1
		uint macs_per_cycle{64};        // FP16 multiply-adds the engine finishes per cycle (placeholder value)
		uint max_m{64}, max_n{64}, max_k{64}; // largest tile one instruction may describe
		UnitMemoryBase* cache{nullptr}; // the TM's L1
		uint cache_port{0};             // the L1 port reserved for this unit
		bool write_ack{true};           // answer only after DRAM acknowledged every D store
	};

	struct Log
	{
		uint64_t requests{0};
		uint64_t statuses[7]{};         // indexed by MMADesc::Status
		uint64_t sector_loads{0}, sector_stores{0}, store_bytes{0}, macs{0};
		uint64_t fetch_cycles{0}, compute_cycles{0}, store_cycles{0}, ack_cycles{0};

		void reset() { *this = Log(); }
		void accumulate(const Log& o)
		{
			requests += o.requests;
			for(uint i = 0; i < 7; ++i) statuses[i] += o.statuses[i];
			sector_loads += o.sector_loads; sector_stores += o.sector_stores; store_bytes += o.store_bytes; macs += o.macs;
			fetch_cycles += o.fetch_cycles; compute_cycles += o.compute_cycles; store_cycles += o.store_cycles; ack_cycles += o.ack_cycles;
		}
	} log;

private:
	enum class Phase { Idle, Fetch, Compute, Store, Ack };

	struct StorePiece
	{
		paddr_t paddr;
		uint8_t size;
		uint8_t data[32];
	};

	Configuration _config;
	Cascade<MemoryRequest, RoundRobinArbiter<uint128_t>> _request_network;
	ReturnCascade _return_network;
	std::multimap<uint64_t, MemoryReturn> _answers; // statuses by the cycle they may leave
	uint64_t _cycle{0};

	// The instruction in the engine.
	Phase _phase{Phase::Idle};
	MemoryRequest _request;
	MMADesc::Fields _f{};
	uint64_t _phase_start{0}, _compute_done{0};
	std::vector<paddr_t> _sectors;
	size_t _next_load{0}, _loads_back{0};
	std::unordered_map<paddr_t, std::array<uint8_t, 32>> _bytes;
	std::vector<StorePiece> _pieces;
	size_t _next_store{0}, _acks_back{0};

	static constexpr paddr_t SECTOR = 32;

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

	template<typename T> T _element(uint64_t addr) const
	{
		const auto& sector = _bytes.at(addr & ~(SECTOR - 1));
		T value;
		std::memcpy(&value, sector.data() + (addr & (SECTOR - 1)), sizeof(T));
		return value;
	}

	void _answer(MMADesc::Status status, uint64_t cycle)
	{
		// Same destination register and port as the request, but only the 4-byte status:
		// the TP writes ret.size bytes into rd and the registers after it.
		MemoryReturn ret(_request);
		ret.size = sizeof(uint32_t);
		ret.data_u32 = uint32_t(status);
		_answers.emplace(cycle, ret);
	}

	void _add_rows(uint64_t base, uint32_t rows, uint32_t ld, uint32_t row_bytes, uint32_t element_bytes)
	{
		for(uint32_t r = 0; r < rows; ++r)
		{
			const uint64_t begin = base + uint64_t(r) * ld * element_bytes;
			for(uint64_t s = begin & ~(SECTOR - 1); s < begin + row_bytes; s += SECTOR) _sectors.push_back(paddr_t(s));
		}
	}

	void _start_fetch()
	{
		_sectors.clear();
		_add_rows(_f.a, _f.m, _f.lda, _f.k * 2, 2);
		_add_rows(_f.bt, _f.n, _f.ldb, _f.k * 2, 2);
		_add_rows(_f.c, _f.m, _f.ldc, _f.n * 4, 4);
		std::sort(_sectors.begin(), _sectors.end());
		_sectors.erase(std::unique(_sectors.begin(), _sectors.end()), _sectors.end());
		_bytes.clear();
		for(paddr_t s : _sectors) _bytes[s];
		_next_load = _loads_back = 0;
		_phase = Phase::Fetch;
		_phase_start = _cycle;
	}

	// Contract v1: acc = C[i][j]; k ascending: acc = RNE32(acc + A[i][k] * Bt[j][k]); D[i][j] = acc.
	// Then cut D into sector-sized store pieces, row by row.
	void _compute()
	{
		_pieces.clear();
		std::vector<float> row(_f.n);
		for(uint32_t i = 0; i < _f.m; ++i)
		{
			for(uint32_t j = 0; j < _f.n; ++j)
			{
				float acc = _element<float>(_f.c + (uint64_t(i) * _f.ldc + j) * 4);
				for(uint32_t q = 0; q < _f.k; ++q)
				{
					const float a = half_value(_element<uint16_t>(_f.a + (uint64_t(i) * _f.lda + q) * 2));
					const float b = half_value(_element<uint16_t>(_f.bt + (uint64_t(j) * _f.ldb + q) * 2));
					acc = acc + a * b;
				}
				row[j] = acc;
			}
			const uint64_t begin = _f.d + uint64_t(i) * _f.ldd * 4, end = begin + uint64_t(_f.n) * 4;
			for(uint64_t p = begin; p < end;)
			{
				const uint64_t stop = std::min(end, (p & ~(SECTOR - 1)) + SECTOR);
				StorePiece piece;
				piece.paddr = paddr_t(p);
				piece.size = uint8_t(stop - p);
				std::memcpy(piece.data, reinterpret_cast<const uint8_t*>(row.data()) + (p - begin), piece.size);
				_pieces.push_back(piece);
				p = stop;
			}
		}
		_next_store = _acks_back = 0;
	}

public:
	UnitMMA(const Configuration& config) : UnitMemoryBase(), _config(config),
		_request_network(config.num_clients, 1), _return_network(1, config.num_clients)
	{
		_assert(config.latency >= 1 && config.macs_per_cycle >= 1);
	}

	void clock_rise() override
	{
		_request_network.clock();

		// The L1 return port carries operand sectors during fetch and store acknowledgements afterwards.
		if(_phase != Phase::Idle && _config.cache && _config.cache->return_port_read_valid(_config.cache_port))
		{
			const MemoryReturn ret = _config.cache->read_return(_config.cache_port);
			if(ret.type == MemoryRequest::Type::STORE)
			{
				_assert(_config.write_ack && (_phase == Phase::Store || _phase == Phase::Ack) && _acks_back < _next_store);
				++_acks_back;
			}
			else
			{
				_assert(_phase == Phase::Fetch && ret.type == MemoryRequest::Type::LOAD);
				auto it = _bytes.find(ret.paddr);
				_assert(it != _bytes.end() && ret.size == SECTOR);
				std::memcpy(it->second.data(), ret.data, SECTOR);
				++_loads_back;
			}
		}

		if(_phase == Phase::Idle && _request_network.is_read_valid(0))
		{
			_request = _request_network.read(0);
			_assert(_request.type == MemoryRequest::Type::MMA && _request.size == MMADesc::PAYLOAD_BYTES);
			uint8_t flags = 0;
			_f = MMADesc::from_payload(_request.data, flags);
			const MMADesc::Status status = MMADesc::check(_f, flags, _config.max_m, _config.max_n, _config.max_k);
			++log.requests;
			++log.statuses[uint32_t(status)];
			if(status != MMADesc::Status::Ok) _answer(status, _cycle + _config.latency);
			else
			{
				_assert(_config.cache);
				_start_fetch();
			}
		}
	}

	void clock_fall() override
	{
		if(_phase == Phase::Fetch)
		{
			if(_next_load < _sectors.size() && _config.cache->request_port_write_valid(_config.cache_port))
			{
				MemoryRequest load;
				load.type = MemoryRequest::Type::LOAD;
				load.size = SECTOR;
				load.paddr = _sectors[_next_load++];
				load.port = uint16_t(_config.cache_port);
				_config.cache->write_request(load);
				++log.sector_loads;
			}
			if(_loads_back == _sectors.size())
			{
				_compute();
				const uint64_t macs = uint64_t(_f.m) * _f.n * _f.k;
				_compute_done = _cycle + (macs + _config.macs_per_cycle - 1) / _config.macs_per_cycle + _config.latency;
				log.macs += macs;
				log.fetch_cycles += _cycle - _phase_start;
				_phase_start = _cycle;
				_phase = Phase::Compute;
			}
		}
		else if(_phase == Phase::Compute && _cycle >= _compute_done)
		{
			log.compute_cycles += _cycle - _phase_start;
			_phase_start = _cycle;
			_phase = Phase::Store;
		}

		if(_phase == Phase::Store)
		{
			if(_next_store < _pieces.size() && _config.cache->request_port_write_valid(_config.cache_port))
			{
				const StorePiece& piece = _pieces[_next_store++];
				MemoryRequest store;
				store.type = MemoryRequest::Type::STORE;
				store.size = piece.size;
				store.paddr = piece.paddr;
				store.port = uint16_t(_config.cache_port);
				store.flags.omit_cache = 0b1111; // like a TP store: past every cache straight to DRAM
				store.flags.write_ack = _config.write_ack;
				std::memcpy(store.data, piece.data, piece.size);
				simulator->stores_in_flight++;   // DRAM decrements it; barriers and the end of the run wait for 0
				_config.cache->write_request(store);
				++log.sector_stores;
				log.store_bytes += piece.size;
			}
			if(_next_store == _pieces.size())
			{
				log.store_cycles += _cycle + 1 - _phase_start;
				_phase_start = _cycle + 1;
				if(_config.write_ack) _phase = Phase::Ack;
				else
				{
					_answer(MMADesc::Status::Ok, _cycle + 1);
					_phase = Phase::Idle;
				}
			}
		}
		else if(_phase == Phase::Ack && _acks_back == _pieces.size())
		{
			log.ack_cycles += _cycle + 1 - _phase_start;
			_answer(MMADesc::Status::Ok, _cycle + 1);
			_phase = Phase::Idle;
		}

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
