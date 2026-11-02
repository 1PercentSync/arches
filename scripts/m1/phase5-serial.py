#!/usr/bin/env python3
"""Reproduce the M1 Phase 5 baseline and a stale-cache negative control (WSL/Linux)."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset-dir', required=True)
    p.add_argument('--binary', type=Path, default=ROOT/'build/release/arches')
    p.add_argument('--native', type=Path, default=ROOT/'build/release/trax')
    p.add_argument('--output', type=Path, default=ROOT/'results/m1-phase5')
    p.add_argument('--timeout', type=int, default=300)
    p.add_argument('--suite', choices=['smoke','full'], default='full')
    a = p.parse_args()
    a.output = a.output.resolve(); a.output.mkdir(parents=True, exist_ok=True)
    a.binary = a.binary.resolve(); a.native = a.native.resolve()
    env = os.environ.copy()
    subprocess.run(['make','-C',str(ROOT/'src/trax-kernel'),'riscv/serial'],check=True,env=env)
    cases = [('random-two',2,'random',16,16,4,4)]
    if a.suite == 'full':
        cases += [('random-four',4,'random',32,32,8,4),
                  ('odd-shape-four',4,'random',6,9,3,3),
                  ('identity-two',2,'identity',16,16,4,4)]
    manifest = []; summary = []
    for name, frames, pattern, h, w, c, win in cases:
        options = ['--workload=serial',f'--frames={frames}','--scene-name=cornell-box',
                   f'--dataset-dir={Path(a.dataset_dir).resolve()}',
                   '--framebuffer-width=32','--framebuffer-height=32','--bounces=2',
                   '--logging-interval=10000',f'--denoiser-height={h}',f'--denoiser-width={w}',
                   f'--denoiser-channels={c}',f'--denoiser-window={win}',f'--denoiser-pattern={pattern}']
        with tempfile.TemporaryDirectory(prefix='arches-phase5-') as temp:
            work = Path(temp)
            def run(exe, extra=(), expect_ok=True):
                cmd = [str(exe), *options, *extra]
                result = subprocess.run(cmd,cwd=work,capture_output=True,text=True,timeout=a.timeout)
                manifest.append({'case':name,'command':cmd,'exit_code':result.returncode})
                if (result.returncode == 0) != expect_ok:
                    raise RuntimeError(f'{name}: unexpected exit {result.returncode}\n{result.stdout[-6000:]}\n{result.stderr[-2000:]}')
            run(a.native)
            native = json.loads((work/'denoiser-result.json').read_text())
            assert native['passed']
            native_png = (work/'trax_out.png').read_bytes()
            run(a.binary)
            data = json.loads((work/'serial-result.json').read_text())
            assert data['passed'] and len(data['stages']) == 3*frames
            for frame in range(frames):
                stages = data['stages'][3*frame:3*frame+3]
                assert [s['phase'] for s in stages] == ['pt','mix','project']
                assert all(s['frame']==frame and s['passed'] for s in stages)
                assert stages[0]['rays'] >= 1024 and stages[1]['rays'] == stages[2]['rays'] == 0
                assert stages[1]['maintenance_cycles_after_boundary'] > 0
                assert stages[0]['completed'] == 1024
                assert stages[1]['completed'] == stages[2]['completed'] == h*w*c
                assert math.isclose(stages[2]['checksum'],data['stages'][2]['checksum']*(1+frame*.125),abs_tol=1e-4,rel_tol=1e-5)
            assert math.isclose(native['checksum'],data['stages'][-1]['checksum'],abs_tol=1e-4,rel_tol=1e-5)
            #PT hardware and native software traversal already differ for multi-bounce paths.
            #Use the same hardware PT implementation as the regression oracle, and disclose
            #the native comparison instead of accepting an arbitrary pixel-error threshold.
            mixed_png = (work/'arches-out.png').read_bytes()
            native_pt_png_matches = native_png == mixed_png
            run(a.binary,['--workload=pt',f'--kernel-path={ROOT}/src/trax-kernel/riscv/serial'])
            assert mixed_png == (work/'arches-out.png').read_bytes(), 'mixed PT differs from standalone hardware PT'
            data['standalone_hardware_pt_matches'] = True
            data['native_pt_png_matches'] = native_pt_png_matches
            assert sum(s['cycles'] for s in data['stages'])+data['tail_cycles']==data['total_cycles']
            assert data['dram_write_bytes'] == frames*4*(1024+2*h*w*c+2*min(23552,h*w*c))
            (a.output/f'{name}.json').write_text(json.dumps(data,indent=2)+'\n')
            summary.append({'case':name,'frames':frames,'total_cycles':data['total_cycles'],
                            'maintenance_cycles':data['maintenance_cycles'],
                            'dram_read_bytes':data['dram_read_bytes'],'dram_write_bytes':data['dram_write_bytes']})
            print(f"PASS {name}: {data['total_cycles']} cycles",flush=True)
            if name == 'random-two':
                run(a.binary,['--serial-cache-maintenance=0'],expect_ok=False)
                negative=json.loads((work/'serial-result.json').read_text())
                assert not negative['passed'] and negative['stages'][2]['passed']
                assert not negative['stages'][5]['passed'], 'negative control did not expose second-frame stale U'
                (a.output/'stale-cache-negative-control.json').write_text(json.dumps(negative,indent=2)+'\n')
                print('PASS negative control: second-frame stale cache rejected',flush=True)
    with (a.output/'summary.csv').open('w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=list(summary[0])); out.writeheader(); out.writerows(summary)
    (a.output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')

if __name__ == '__main__': main()
