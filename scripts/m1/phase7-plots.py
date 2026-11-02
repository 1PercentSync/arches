#!/usr/bin/env python3
"""Render Phase 7 CSV using matplotlib; no simulation required."""
import argparse
import csv
from pathlib import Path

def render(output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows=list(csv.DictReader((output/'summary.csv').open()))
    for profile in sorted({r['profile'] for r in rows}):
        selected=[r for r in rows if r['profile']==profile]
        baseline=next(r for r in selected if r['case']=='serial-2')
        control=next(r for r in selected if r['case']=='serial-1')
        fig,axes=plt.subplots(2,3,figsize=(14,8),layout='constrained')
        metrics=[('speedup','Speedup vs serial with 2 buffers',1),
                 ('l1_hit_rate','L1 hit rate (%)',100),('l2_hit_rate','L2 hit rate (%)',100),
                 ('dram_total_GBs','Average DRAM data bandwidth (GB/s)',1),
                 ('dram_read_bytes','DRAM read traffic (MiB)',1/1048576),
                 ('completion_store_bytes','Completion-counter writes (KiB)',1/1024)]
        for ax,(metric,title,scale) in zip(axes.flat,metrics):
            for split,color in [('tm','#1763a6'),('thread','#c5531d')]:
                points=sorted([r for r in selected if r['mode']==split],key=lambda r:float(r['actual_pt_share']))
                ax.plot([100*float(r['actual_pt_share']) for r in points],
                        [scale*float(r[metric]) for r in points],marker='o',label=split,color=color)
            ax.axhline(float(baseline[metric])*scale,color='#555555',ls='--',lw=1,label='serial, 2 buffers')
            ax.axhline(float(control[metric])*scale,color='#999999',ls=':',lw=1,label='serial, 1 buffer')
            ax.set_title(title,fontsize=11); ax.set_xlabel('Actual PT worker share (%)'); ax.grid(alpha=.22)
        axes[0,0].legend(fontsize=8)
        fig.suptitle(f'{profile}: fixed work, cold start + pipeline drain included',fontsize=14)
        fig.savefig(output/f'{profile}.png',dpi=180)
        fig.savefig(output/f'{profile}.svg')
        plt.close(fig)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('output',type=Path)
    render(p.parse_args().output.resolve())
