#pragma once
#include "unit-memory-base.hpp"

namespace Arches { namespace Units {
//One arrival per participating TM; independent of the global fchthrd/barrier registers.
class UnitDenoiserBarrier : public UnitMemoryBase
{
    Cascade<MemoryRequest> requests;
    FIFOArray<MemoryReturn> returns;
    uint expected;
    std::vector<MemoryRequest> waiters;
    uint released=0;
    bool requested=false, releasing=false;
public:
    uint32_t generation=0;
    UnitDenoiserBarrier(uint ports, uint participating_tms)
        : requests(ports,1), returns(ports), expected(participating_tms) {}
    void clock_rise() override
    {
        requests.clock();
        if(!releasing && waiters.size()<expected && requests.is_read_valid(0))
            waiters.push_back(requests.read(0));
    }
    void clock_fall() override
    {
        if(waiters.size()==expected && !releasing && simulator->denoiser_stores_in_flight==0)
        {
            if(!requested)
            {
                simulator->group_request.store(generation+1);
                requested=true;
            }
            else if(simulator->group_done.load()==generation+1) releasing=true;
        }
        if(releasing && returns.is_write_valid(waiters[released].port))
        {
            const uint32_t result=generation+1;
            MemoryReturn ret(waiters[released],&result);
            returns.write(ret,ret.port);
            if(++released==expected)
            {
                ++generation; released=0; waiters.clear(); requested=false; releasing=false;
            }
        }
        returns.clock();
    }
    bool request_port_write_valid(uint p) override { return requests.is_write_valid(p); }
    void write_request(const MemoryRequest& r) override { requests.write(r,r.port); }
    bool return_port_read_valid(uint p) override { return returns.is_read_valid(p); }
    const MemoryReturn& peek_return(uint p) override { return returns.peek(p); }
    const MemoryReturn read_return(uint p) override { return returns.read(p); }
};
}}
