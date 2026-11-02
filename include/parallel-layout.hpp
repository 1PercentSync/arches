#pragma once
#include <cstdint>

//Device/host shared role assignment. split=0: whole TMs; split=1: slots in every TP.
struct ParallelLayout
{
    uint32_t tms=0, tps=0, threads=0, split=0, pt_units=0;
    uint32_t pt_workers=0, den_workers=0;
    bool is_pt(uint32_t tm, uint32_t slot) const
    {
        return split == 0 ? tm < pt_units
             : ((slot + 1) * pt_units / threads != slot * pt_units / threads);
    }
    uint32_t den_rank(uint32_t tm, uint32_t tp, uint32_t slot) const
    {
        return split == 0 ? ((tm - pt_units) * tps + tp) * threads + slot
             : (tm * tps + tp) * (threads - pt_units) + slot - slot * pt_units / threads;
    }
    uint32_t den_local_workers(uint32_t tm) const
    {
        return split == 0 ? (tm < pt_units ? 0 : tps * threads)
                          : tps * (threads - pt_units);
    }
    uint32_t den_tms() const { return split == 0 ? tms - pt_units : tms; }
};
