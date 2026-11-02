#include "units/unit-tile-scheduler.hpp"
#include "synthetic-denoiser-host.hpp"
#include <stdexcept>
using namespace Arches;
static void check(bool v,const char* why) { if(!v) throw std::runtime_error(why); }
static void roles()
{
    for(const char* mode:{"tm","thread"}) for(int share:{1,25,50,75,99})
    {
        SimulationConfig c; c.set_param("parallel-split",mode); c.set_param("pt-share",share);
        const auto l=make_parallel_layout(c,7,3,8);
        std::vector<uint32_t> seen(l.den_workers);
        uint32_t pt=0,den=0;
        for(uint32_t tm=0;tm<7;++tm)
        {
            uint32_t local=0;
            for(uint32_t tp=0;tp<3;++tp) for(uint32_t s=0;s<8;++s)
                if(l.is_pt(tm,s)) ++pt;
                else
                {
                    const auto rank=l.den_rank(tm,tp,s);
                    check(rank<seen.size(),"den rank out of bounds"); ++seen[rank]; ++den; ++local;
                }
            check(local==l.den_local_workers(tm),"group local participation wrong");
        }
        check(pt==l.pt_workers && den==l.den_workers && pt+den==7*3*8,"role counts wrong");
        for(auto n:seen) check(n==1,"dense role rank has gaps or duplicates");
    }
}
static MemoryRequest request(uint port,bool group)
{
    MemoryRequest r; r.type=group ? MemoryRequest::Type::BARRIER : MemoryRequest::Type::LOAD;
    r.paddr=group ? Units::UnitThreadScheduler::GROUP_ADDRESS : 0;
    r.size=4; r.port=port; return r;
}
static void group()
{
    Simulator sim;
    Units::UnitAtomicRegfile atomic(2);
    Units::UnitDenoiserBarrier controller(2,2);
    Units::UnitThreadScheduler a(2,2,2,0,&atomic,32), b(2,2,2,1,&atomic,32);
    for(auto* u:std::vector<Units::UnitBase*>{&atomic,&controller,&a,&b}) u->simulator=&sim;
    a.configure_group(&controller,2); b.configure_group(&controller,1);
    auto tick=[&]() {
        atomic.clock_rise(); controller.clock_rise(); a.clock_rise(); b.clock_rise();
        atomic.clock_fall(); controller.clock_fall(); a.clock_fall(); b.clock_fall();
        ++sim.current_cycle; sim.service_group_observer();
    };
    atomic.iregs[0]=77;
    a.write_request(request(0,false));
    bool got=false;
    for(int i=0;i<100;++i)
    {
        tick();
        if(a.return_port_read_valid(0)) { check(a.read_return(0).data_u32==77,"initial PT allocation wrong"); got=true; break; }
    }
    check(got,"PT task allocation did not complete");
    sim.stores_in_flight=100; //PT remains active throughout every denoiser group generation.
    uint32_t observed=0;
    sim.group_observer=[&](uint32_t generation) -> cycles_t {
        check(generation==++observed,"group observer skipped/repeated generation");
        check(sim.denoiser_stores_in_flight==0,"group arrived before its stores drained");
        check(sim.stores_in_flight==100,"group incorrectly depended on PT stores");
        return 13;
    };
    for(uint32_t round=0;round<12;++round)
    {
        sim.denoiser_stores_in_flight=1;
        bool sent[3]{}; uint done=0;
        for(uint32_t i=0;i<1000 && done<3;++i)
        {
            if(i==100) sim.denoiser_stores_in_flight=0;
            tick();
            for(uint p=0;p<2;++p) if(a.return_port_read_valid(p))
            {
                check(a.read_return(p).data_u32==round+1,"TM0 wrong group generation"); ++done;
                check(sim.group_done.load()==round+1 && sim.current_cycle>=sim.group_ready_cycle,"group released before charged maintenance");
            }
            if(b.return_port_read_valid(0)) { check(b.read_return(0).data_u32==round+1,"TM1 wrong generation"); ++done; }
            for(uint j=0;j<3;++j)
            {
                auto& s=j==2 ? b : a; uint port=j==1 ? 1 : 0;
                if(!sent[j] && (j!=2 || i>=60) && s.request_port_write_valid(port))
                { s.write_request(request(port,true)); sent[j]=true; }
            }
        }
        check(done==3,"denoiser group deadlocked");
        check(atomic.iregs[0]==109,"denoiser group reset global PT work counter");
    }
    check(observed==12 && controller.generation==12,"group generations lost");
    a.write_request(request(0,false)); got=false;
    for(int i=0;i<100;++i)
    {
        tick();
        if(a.return_port_read_valid(0)) { check(a.read_return(0).data_u32==78,"group discarded local PT work block"); got=true; break; }
    }
    check(got,"PT work did not resume");
}
int main()
{
    try { roles(); group(); std::cout << "PASS: both role layouts, exact dense coverage, 12 group generations, late arrivals, group store drain, PT progress, maintenance latency and preserved global/local PT work\n"; return 0; }
    catch(const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
