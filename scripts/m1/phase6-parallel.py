#!/usr/bin/env python3
"""Reproduce Phase 6 functional/overlap checks for TM partition and TP slot interleaving."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile

ROOT=Path(__file__).resolve().parents[2]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset-dir',required=True)
    p.add_argument('--binary',type=Path,default=ROOT/'build/release/arches')
    p.add_argument('--native',type=Path,default=ROOT/'build/release/trax')
    p.add_argument('--output',type=Path,default=ROOT/'results/m1-phase6')
    p.add_argument('--suite',choices=['smoke','full'],default='full')
    p.add_argument('--timeout',type=int,default=300)
    a=p.parse_args(); a.output=a.output.resolve(); a.output.mkdir(parents=True,exist_ok=True)
    a.binary=a.binary.resolve(); a.native=a.native.resolve()
    subprocess.run(['make','-C',str(ROOT/'src/trax-kernel'),'riscv/parallel'],check=True,env=os.environ.copy())
    manifest=[]; summary=[]
    base=[f'--dataset-dir={Path(a.dataset_dir).resolve()}','--scene-name=cornell-box',
          '--framebuffer-width=32','--framebuffer-height=32','--bounces=2','--logging-interval=10000']
    def run(exe,options,cwd,expect=True):
        cmd=[str(exe),*base,*options]
        result=subprocess.run(cmd,cwd=cwd,capture_output=True,text=True,timeout=a.timeout)
        manifest.append({'command':cmd,'exit_code':result.returncode})
        if (result.returncode==0)!=expect:
            raise RuntimeError(f'Unexpected exit {result.returncode}: {cmd}\n{result.stdout[-10000:]}\n{result.stderr[-2000:]}')
    cases=[('tm',50,4,16,16,4,4,'random'),('thread',50,4,16,16,4,4,'random')]
    if a.suite=='full':
        cases += [('tm',25,3,6,9,3,3,'random'),('thread',25,3,6,9,3,3,'random'),
                  ('tm',75,4,32,32,8,4,'random'),('thread',75,4,32,32,8,4,'random'),
                  ('thread',50,2,16,16,4,4,'identity')]
    with tempfile.TemporaryDirectory(prefix='arches-phase6-') as temp:
        work=Path(temp)
        run(a.binary,['--workload=pt',f'--kernel-path={ROOT}/src/trax-kernel/riscv/parallel'],work)
        oracle=(work/'arches-out.png').read_bytes()
        run(a.binary,['--workload=serial','--frames=4',f'--kernel-path={ROOT}/src/trax-kernel/riscv/parallel'],work)
        serial=json.loads((work/'serial-result.json').read_text())
        assert serial['passed'] and len(serial['stages'])==12
        assert (work/'arches-out.png').read_bytes()==oracle
        (a.output/'serial-baseline-f4-16x16-c4.json').write_text(json.dumps(serial,indent=2)+'\n')
        summary.append({'case':'serial-baseline-f4-16x16-c4','actual_pt_share':1.0,'total_cycles':serial['total_cycles'],
                        'maintenance_cycles':serial['maintenance_cycles'],'overlap_issue_cycles':0,
                        'dram_read_bytes':serial['dram_read_bytes'],'dram_write_bytes':serial['dram_write_bytes']})
        print(f"PASS serial baseline: {serial['total_cycles']} cycles",flush=True)
        for mode,share,frames,h,w,c,win,pattern in cases:
            name=f'{mode}-{share}-f{frames}-{h}x{w}-c{c}-{pattern}'
            options=['--workload=parallel',f'--parallel-split={mode}',f'--pt-share={share}',f'--frames={frames}',
                     f'--denoiser-height={h}',f'--denoiser-width={w}',f'--denoiser-channels={c}',
                     f'--denoiser-window={win}',f'--denoiser-pattern={pattern}']
            run(a.native,options,work)
            native=json.loads((work/'denoiser-result.json').read_text()); assert native['passed']
            run(a.binary,options,work)
            data=json.loads((work/'parallel-result.json').read_text())
            assert data['passed'] and len(data['rounds'])==frames+1
            assert data['pt_workers']+data['den_workers']==23552
            assert data['overlap_issue_cycles']>0, 'No same-cycle PT ray and denoiser tensor requests observed'
            assert sum(r['cycles'] for r in data['rounds'])+data['tail_cycles']==data['total_cycles']
            active=min(data['den_workers'],h*w*c)
            expected_stores=frames*(1024+2*h*w*c+2*active)
            assert data['dram_write_bytes']==4*expected_stores
            for i,round in enumerate(data['rounds']):
                assert round['passed'] and round['round']==i
                assert round['pt_frame']==(i if i<frames else -1)
                assert round['den_frame']==(i-1 if i else -1)
                assert round['pt_pixels']==(1024 if i<frames else 0)
                assert round['mix_elements']==round['project_elements']==(h*w*c if i else 0)
                assert (round['rays']>=1024) if i<frames else round['rays']==0
            first=data['rounds'][1]['checksum']
            for frame,round in enumerate(data['rounds'][1:]):
                assert math.isclose(round['checksum'],first*(1+frame*.125),abs_tol=1e-4,rel_tol=1e-5)
            assert math.isclose(native['checksum'],data['rounds'][-1]['checksum'],abs_tol=1e-4,rel_tol=1e-5)
            assert (work/'arches-out.png').read_bytes()==oracle, 'parallel PT differs from standalone hardware PT'
            data['standalone_hardware_pt_matches']=True
            (a.output/f'{name}.json').write_text(json.dumps(data,indent=2)+'\n')
            summary.append({'case':name,'actual_pt_share':data['actual_pt_share'],'total_cycles':data['total_cycles'],
                            'maintenance_cycles':data['maintenance_cycles'],'overlap_issue_cycles':data['overlap_issue_cycles'],
                            'dram_read_bytes':data['dram_read_bytes'],'dram_write_bytes':data['dram_write_bytes']})
            print(f"PASS {name}: {data['total_cycles']} cycles; actual PT share {data['actual_pt_share']:.6f}; simultaneous request cycles {data['overlap_issue_cycles']}",flush=True)
            if mode=='tm' and share==50:
                run(a.binary,[*options,'--serial-cache-maintenance=0'],work,expect=False)
                negative=json.loads((work/'parallel-result.json').read_text())
                assert not negative['passed']
                assert negative['rounds'][1]['passed'] and negative['rounds'][2]['passed']
                assert not negative['rounds'][3]['passed'], 'slot 0 reuse did not expose stale cache in frame 2'
                (a.output/'stale-slot-negative-control.json').write_text(json.dumps(negative,indent=2)+'\n')
                print('PASS negative control: reused ping-pong slot fails at frame 2 without cache maintenance',flush=True)
    with (a.output/'summary.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(summary[0])); writer.writeheader(); writer.writerows(summary)
    (a.output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')

if __name__=='__main__': main()
