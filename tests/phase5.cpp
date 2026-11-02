#include "units/unit-cache-base.hpp"
#include "synthetic-denoiser-host.hpp"
#include <stdexcept>
using namespace Arches;
static void check(bool ok, const char* why) { if(!ok) throw std::runtime_error(why); }
class Cache : public Units::UnitCacheBase
{
public:
    Cache() : UnitCacheBase(1024,128,2,32) {}
    using UnitCacheBase::_read_sector;
    void clock_rise() override {} void clock_fall() override {}
    bool request_port_write_valid(uint) override { return false; }
    void write_request(const MemoryRequest&) override {}
    bool return_port_read_valid(uint) override { return false; }
    const MemoryReturn& peek_return(uint) override { return unused; }
    const MemoryReturn read_return(uint) override { return unused; }
    MemoryReturn unused;
};
int main()
{
    try
    {
        Cache cache;
        uint8_t data[128]{};
        cache.direct_write(0,data); cache.direct_write(128,data);
        check(cache.invalidate_range(33,1)==1,"unaligned range did not invalidate its sector");
        check(!cache._read_sector(32),"stale sector remains readable");
        check(cache._read_sector(0) && cache._read_sector(64) && cache._read_sector(128),"unrelated sectors were flushed");
        check(cache.invalidate_range(120,16)==2,"cross-block partial invalidation failed");
        check(cache.invalidate_range(120,16)==0,"invalid sector counted twice");
        check(cache.invalidate_range(0,0)==0,"empty range changed cache");
        SimulationConfig c;
        c.set_param("denoiser-height",6); c.set_param("denoiser-width",9);
        c.set_param("denoiser-window",3); c.set_param("denoiser-channels",3);
        DenoiserHost h(c,7,7,1);
        for(uint32_t frame=0;frame<4;++frame)
        {
            float scale=1.0f+frame*0.125f;
            for(uint32_t rank=0;rank<7;++rank)
            {
                uint32_t n=0;
                for(uint32_t i=rank;i<h.args.elements;i+=7) { denoiser_mix_element(h.args,i,scale); ++n; }
                h.args.completed[2*rank]=n;
            }
            //A previous frame's output must fail the new frame's reference before projection.
            if(frame) check(!h.validate(h.args,{},"test",false,scale),"stale frame was accepted");
            for(uint32_t rank=0;rank<7;++rank)
            {
                uint32_t n=0;
                for(uint32_t i=rank;i<h.args.elements;i+=7) { denoiser_project_element(h.args,i); ++n; }
                h.args.completed[2*rank+1]=n;
            }
            check(h.validate(h.args,{},"test",false,scale),"multi-frame reference failed");
        }
        std::cout << "PASS: selective sector invalidation preserves neighbors; four reused frames reject stale results\n";
        return 0;
    }
    catch(const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
