#pragma once
#include "stdafx.hpp"

#include "unit-base.hpp"
#include "unit-memory-base.hpp"

#include "util/arbitration.hpp"
#include "mma-desc.hpp"

#include <deque>

namespace Arches { namespace Units {

// Matrix unit of one TM, M2.3c placeholder.
// Accepts at most one mma request per cycle from the TPs of its TM, checks the descriptor
// (MMADesc::check) and returns the 4-byte status after a fixed latency, fully pipelined.
// It does NOT read A/Bt/C, compute or write D, or use any cache or DRAM bandwidth: the real
// memory-to-memory model, unit pool size and throughput come in M2.4.
class UnitMMA : public UnitMemoryBase
{
public:
	struct Configuration
	{
		uint num_clients{1};      // TPs of the TM, one request/return port each
		uint latency{16};         // cycles from accepting a request to offering its return; >= 1
		uint max_m{64}, max_n{64}, max_k{64}; // largest tile one instruction may describe
	};

	struct Log
	{
		uint64_t requests{0};
		uint64_t statuses[7]{};   // indexed by MMADesc::Status

		void reset() { *this = Log(); }
		void accumulate(const Log& other)
		{
			requests += other.requests;
			for(uint i = 0; i < 7; ++i) statuses[i] += other.statuses[i];
		}
	} log;

private:
	Configuration _config;
	Cascade<MemoryRequest, RoundRobinArbiter<uint128_t>> _request_network;
	ReturnCascade _return_network;

	// Requests in flight with the cycle their status may leave. LatencyFIFO is not used: it holds only
	// `latency` entries, but an entry occupies latency + 1 cycles here (written on rise, read on fall), so
	// it would accept just latency requests every latency + 1 cycles.
	std::deque<std::pair<uint64_t, MemoryReturn>> _pipeline;
	uint64_t _cycle{0};

public:
	UnitMMA(const Configuration& config) : UnitMemoryBase(), _config(config),
		_request_network(config.num_clients, 1), _return_network(1, config.num_clients)
	{
		_assert(config.latency >= 1);
	}

	void clock_rise() override
	{
		_request_network.clock();

		if(_request_network.is_read_valid(0) && _pipeline.size() < _config.latency + 1)
		{
			const MemoryRequest request = _request_network.read(0);
			_assert(request.type == MemoryRequest::Type::MMA && request.size == MMADesc::PAYLOAD_BYTES);

			uint8_t flags = 0;
			const MMADesc::Fields fields = MMADesc::from_payload(request.data, flags);
			const MMADesc::Status status = MMADesc::check(fields, flags, _config.max_m, _config.max_n, _config.max_k);

			// Same destination register and port as the request, but only the 4-byte status:
			// the TP writes ret.size bytes into rd and the registers after it.
			MemoryReturn ret(request);
			ret.size = sizeof(uint32_t);
			ret.data_u32 = uint32_t(status);
			_pipeline.push_back({_cycle + _config.latency, ret});

			++log.requests;
			++log.statuses[uint32_t(status)];
		}
	}

	void clock_fall() override
	{
		if(!_pipeline.empty() && _pipeline.front().first <= _cycle && _return_network.is_write_valid(0))
		{
			_return_network.write(_pipeline.front().second, 0);
			_pipeline.pop_front();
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
