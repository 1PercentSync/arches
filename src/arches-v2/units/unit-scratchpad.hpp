#pragma once
#include "stdafx.hpp"

#include "unit-base.hpp"
#include "unit-memory-base.hpp"
#include "scratchpad.hpp"

#include <deque>
#include <vector>

namespace Arches { namespace Units {

// TM scratchpad (M2.7b, docs/m2-scratchpad.md): `bytes` of SRAM private to one TM, reached through the window
// [Scratchpad::BASE, Scratchpad::BASE + bytes) that is the same in every TM. Never cached, never sent to DRAM.
//
// Ports: one per TP of the TM ([0, num_tps)) and one for the matrix unit (num_tps). Each port keeps its requests
// in order: a port's next request is served only after the one before it, so a thread always sees its own
// earlier stores. Every cycle up to `banks` requests are served, one per bank and one per port, ports taking
// turns; the bank is the 32-byte block of the address modulo `banks`, and a request must stay inside one block.
// A load reads the array when it is served and returns its bytes `latency` cycles later. A store writes the
// array when it is served and returns an acknowledgement `latency` cycles later: no data, the request's flags
// (the TP sets write_ack, so its per-thread store count drops; see UnitTP), so mma and the barriers can wait for
// a thread's stores. Requests of different ports are not ordered against each other: threads order them with
// tm_barrier().
class UnitScratchpad : public UnitMemoryBase
{
public:
	struct Configuration
	{
		uint num_ports{1};       // TPs of the TM + 1 for the matrix unit
		uint64_t bytes{Scratchpad::BYTES};
		uint latency{4};         // cycles from service to return (placeholder value)
		uint banks{4};           // requests served per cycle, one per 32-byte bank (placeholder value)
		uint queue_depth{4};     // requests a port may hold before its sender stalls
	};

	struct Log
	{
		uint64_t loads{0}, stores{0}, bytes_read{0}, bytes_written{0};
		uint64_t bank_conflicts{0}; // port heads left waiting because their bank was taken this cycle
		uint64_t busy_cycles{0};    // cycles in which at least one request was served

		void reset() { *this = Log(); }
		void accumulate(const Log& o)
		{
			loads += o.loads; stores += o.stores; bytes_read += o.bytes_read; bytes_written += o.bytes_written;
			bank_conflicts += o.bank_conflicts; busy_cycles += o.busy_cycles;
		}
	} log;

	static constexpr uint64_t BLOCK = 32;

private:
	struct Pending
	{
		uint64_t ready;
		MemoryReturn ret;
	};

	Configuration _config;
	std::vector<uint8_t> _data;
	std::vector<std::deque<MemoryRequest>> _requests;
	std::vector<std::deque<Pending>> _returns;
	std::vector<uint8_t> _bank_used;
	uint _next_port{0};
	uint64_t _cycle{0};

	uint64_t _offset(const MemoryRequest& r) const
	{
		const uint64_t addr = r.vaddr;
		if(!Scratchpad::contains(addr, r.size, _config.bytes) || (addr % BLOCK) + r.size > BLOCK)
		{
			printf("Scratchpad: bad access 0x%llx size %u (window 0x%llx + %llu bytes, %llu-byte blocks)\n",
				(unsigned long long)addr, (uint)r.size, (unsigned long long)Scratchpad::BASE,
				(unsigned long long)_config.bytes, (unsigned long long)BLOCK);
			std::abort();
		}
		return addr - Scratchpad::BASE;
	}

	void _serve(uint port)
	{
		const MemoryRequest r = _requests[port].front();
		_requests[port].pop_front();
		const uint64_t offset = _offset(r);
		MemoryReturn ret(r);
		if(r.type == MemoryRequest::Type::LOAD)
		{
			std::memcpy(ret.data, _data.data() + offset, r.size);
			++log.loads;
			log.bytes_read += r.size;
		}
		else
		{
			_assert(r.type == MemoryRequest::Type::STORE);
			std::memcpy(_data.data() + offset, r.data, r.size);
			ret.size = 0; // acknowledgement only
			++log.stores;
			log.bytes_written += r.size;
		}
		_returns[port].push_back({_cycle + _config.latency, ret});
	}

public:
	UnitScratchpad(const Configuration& config) : UnitMemoryBase(), _config(config), _data(config.bytes, 0),
		_requests(config.num_ports), _returns(config.num_ports), _bank_used(config.banks, 0)
	{
		_assert(config.num_ports >= 1 && config.banks >= 1 && config.latency >= 1 && config.queue_depth >= 1);
		_assert(config.bytes >= Scratchpad::BYTES && config.bytes % BLOCK == 0);
	}

	// Serve requests: ports in turn from a rotating start, at most one per port and one per bank.
	void clock_rise() override
	{
		std::fill(_bank_used.begin(), _bank_used.end(), 0);
		uint served = 0;
		for(uint t = 0; t < _config.num_ports && served < _config.banks; ++t)
		{
			const uint port = (_next_port + t) % _config.num_ports;
			if(_requests[port].empty()) continue;
			const uint bank = uint((_offset(_requests[port].front()) / BLOCK) % _config.banks);
			if(_bank_used[bank]) { ++log.bank_conflicts; continue; }
			_bank_used[bank] = 1;
			_serve(port);
			++served;
		}
		_next_port = (_next_port + 1) % _config.num_ports;
		log.busy_cycles += served != 0;
	}

	void clock_fall() override
	{
		++_cycle;
	}

	bool request_port_write_valid(uint port_index) override
	{
		return _requests[port_index].size() < _config.queue_depth;
	}

	void write_request(const MemoryRequest& request) override
	{
		_assert(request.port < _config.num_ports && _requests[request.port].size() < _config.queue_depth);
		_requests[request.port].push_back(request);
	}

	bool return_port_read_valid(uint port_index) override
	{
		return !_returns[port_index].empty() && _returns[port_index].front().ready <= _cycle;
	}

	const MemoryReturn& peek_return(uint port_index) override
	{
		return _returns[port_index].front().ret;
	}

	const MemoryReturn read_return(uint port_index) override
	{
		const MemoryReturn ret = _returns[port_index].front().ret;
		_returns[port_index].pop_front();
		return ret;
	}

	// Direct view of the array, for tests and end-of-run checks; not a simulated access.
	const uint8_t* data() const { return _data.data(); }
};

}}
