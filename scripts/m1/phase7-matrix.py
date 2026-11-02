#!/usr/bin/env python3
"""Fixed-work M1 experiment matrix; all results must pass validation before aggregation."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import shlex
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from m1_metrics import require, same_work, summarize, validate_result

ROOT=Path(__file__).resolve().parents[2]
PROFILES={
    'small':dict(scene='cornell-box',pt_width=32,pt_height=32,bounces=2,frames=6,
                 den_height=16,den_width=16,channels=4,window=4,seed=1),
    'pressure':dict(scene='sponza',pt_width=64,pt_height=64,bounces=2,frames=6,
                    den_height=64,den_width=64,channels=16,window=4,seed=1),
}

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()

def source_digest():
    files=[ROOT/'CMakeLists.txt']
    for directory in ('include','src','scripts','tests','external'):
        files += [p for p in (ROOT/directory).rglob('*') if p.is_file()
                  and (p.suffix.lower() in ('.cpp','.hpp','.h','.c','.py','.cmake','.yaml','.yml')
                       or p.name.lower() in ('cmakelists.txt','makefile'))
                  and not any(part in ('__pycache__','build','builds','.git') for part in p.relative_to(ROOT).parts)]
    h=hashlib.sha256()
    for p in sorted(set(files)):
        h.update(p.relative_to(ROOT).as_posix().encode()+b'\0'+bytes.fromhex(sha(p)))
    return h.hexdigest()

def assets(dataset,scene):
    obj=dataset/f'{scene}.obj'; require(obj.exists(),f'missing scene: {obj}')
    paths={obj}
    with obj.open(errors='replace') as f:
        for line in f:
            if line.startswith('mtllib '):
                #Mesh::swap_path strips the path supplied by OBJ before loading its MTL.
                paths.update(obj.parent/Path(name).name for name in shlex.split(line.strip())[1:])
    fallback=dataset/f'{scene}.mtl'
    if fallback.exists(): paths.add(fallback)
    for mtl in list(paths):
        if mtl.suffix.lower()=='.mtl' and mtl.exists():
            for line in mtl.read_text(errors='replace').splitlines():
                words=shlex.split(line,comments=True)
                if words and words[0]=='map_Kd' and len(words)>1:
                    #Mesh(file) passes dataset/textures/ to load_mtl, which also strips directories.
                    paths.add((obj.parent/'textures'/Path(words[-1]).name).resolve())
    cache=dataset/'cache'
    if cache.exists(): paths.update(p for p in cache.glob(scene+'*') if p.is_file())
    for p in paths:
        require(p.exists(),f'asset actually referenced by Mesh is missing: {p}')
    return {str(p.resolve()):sha(p) for p in sorted(paths)}

def write_json(path,value): path.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n')

def report(output,rows):
    lines=['# Phase 7 实验结果','',
           '所有比例在同一 profile 内保持场景、分辨率、弹射、帧数、张量和种子不变。主加速比相对同 profile 的双缓冲全机串行；单缓冲串行作为控制组。',
           '', '总周期包含冷启动、维护、同步、pipeline 收尾和退出。命中率使用全程 hit/(hit+half-miss+miss)，不把 uncached 请求加入分母。带宽为请求数据字节/模拟时间。','']
    overview=[]
    for name in sorted({r['profile'] for r in rows}):
        items=[r for r in rows if r['profile']==name]
        baseline=next(r for r in items if r['case']=='serial-2')
        best=max((r for r in items if r['mode'] in ('tm','thread')),key=lambda r:r['speedup'])
        overview.append((name,baseline,best))
        lines += [f'## {name}', '',f'配置：`{json.dumps(PROFILES[name],ensure_ascii=False)}`','',
                  '| 配置 | 实际 PT% | 周期 | 加速比 | L1 hit% | L2 hit% | DRAM GB/s | DRAM 读 MiB | 完成计数写 KiB |',
                  '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
        for r in items:
            share='—' if r['actual_pt_share']=='' else f"{100*r['actual_pt_share']:.2f}"
            lines.append(f"| {r['case']} | {share} | {r['cycles']} | {r['speedup']:.3f} | {100*r['l1_hit_rate']:.2f} | {100*r['l2_hit_rate']:.2f} | {r['dram_total_GBs']:.2f} | {r['dram_read_bytes']/1048576:.3f} | {r['completion_store_bytes']/1024:.1f} |")
        lines += ['',f"已测并行点中最快为 {best['case']}，{best['cycles']} 周期，相对双缓冲串行为 {best['speedup']:.3f}×。这是已测三个比例中的最优点，不代表连续比例的全局最优。",'',f'![{name}]({name}.png)','']
    lines += ['## 解释边界','',
              '- 分区比例会改变执行/RT core 分布、缓存共享和完成计数写入量，结果不能仅凭命中率归因为缓存干扰。',
              '- 六帧用于当前 M1 多帧基线，冷启动和收尾明确计入；不能把它宣称为无限长流水线的稳态吞吐。',
              '- 合成固定权重负载仍未连接 PT guide，不代表真实 DLSS RR 质量或性能。',
              '- 缓存维护是每周期广播一个 32-byte 地址的独立辅助通路模型，未对真实 GPU 校准。',
              '- 原生软件 PT 与硬件 PT 的既有图像差异尚未定位；本实验逐点对照同 ELF 的独立硬件 PT 图像。',
              '- DRAM 指标是模拟器的请求数据流量，不是包含所有物理协议开销的总线带宽。',
              '', '完整命令、二进制/ELF/source/config/dataset 指纹及重复运行验证见 manifest.json；逐点原始数据保留在 raw/。']
    (output/'report.md').write_text('\n'.join(lines)+'\n')
    short=['# M1：PT 与合成 denoiser 混合负载','',
           '实现：多次弹射 PT、线程身份、全机同步、window mixing/channel projection、连续多帧串行，以及 TM 分区/TP 内线程交错的 ping-pong 并行。权重固定随机，全部 f32 标量计算。','',
           f'实验：{len(overview)} 套固定负载，每套两个串行控制组和两种分流×三个比例，共 {len(rows)} 个主数据点。主对照统一使用双缓冲串行；25/50/75% 比例记录实际硬件分配。', '',
           '| 负载 | 双缓冲串行周期 | 最快已测并行点 | 周期 | 加速比 |','|---|---:|---|---:|---:|']
    for name,base,best in overview:
        short.append(f"| {name} | {base['cycles']} | {best['case']} | {best['cycles']} | {best['speedup']:.3f}× |")
    short += ['', '正确性：逐帧 U/Y double 参考、guard、完成量、每像素唯一写入、实际 store/字节与硬件 PT 图像检查；所有汇总计数验证“阶段+退出尾部=全程”。每套负载重复一个独立进程数据点，检查原始指标确定性。','',
              '指标：总周期/每帧周期、L1/L2 hit/half-miss/miss/uncached、DRAM 读写字节及平均 GB/s、工作量、维护周期、同周期 PT/张量请求证据。全程包含启动与收尾。','',
              '结论范围：表中只说明已测场景、张量、比例与六帧条件。分流同时改变资源位置与完成计数开销，尚不能把加速全部归因于缓存。合成网络未接 guide；维护吞吐未校准；原生/硬件 PT 图像差异仍未定位。','',
              '重跑（WSL，项目根目录，先构建 arches/trax）：','',
              '```bash','export RISCV_CXX=/opt/riscv/bin/riscv64-unknown-elf-g++',
              'python3 scripts/m1/phase7-matrix.py --dataset-dir=/mnt/e/Arches/datasets/datasets/datasets --suite=full','```','',
              '详细数据、图表和全部命令：`results/m1-phase7/report.md`、`summary.csv`、`manifest.json`。']
    (output/'m1-summary.md').write_text('\n'.join(short)+'\n')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset-dir',type=Path,required=True)
    p.add_argument('--binary',type=Path,default=ROOT/'build/release/arches')
    p.add_argument('--native',type=Path,default=ROOT/'build/release/trax')
    p.add_argument('--output',type=Path,default=ROOT/'results/m1-phase7')
    p.add_argument('--suite',choices=['smoke','full'],default='full')
    p.add_argument('--profile',choices=list(PROFILES))
    p.add_argument('--timeout',type=int,default=900)
    p.add_argument('--no-plots',action='store_true')
    a=p.parse_args(); a.output=a.output.resolve(); a.dataset_dir=a.dataset_dir.resolve()
    a.binary=a.binary.resolve(); a.native=a.native.resolve(); a.output.mkdir(parents=True,exist_ok=True)
    raw=a.output/'raw';raw.mkdir(exist_ok=True)
    subprocess.run(['make','-C',str(ROOT/'src/trax-kernel'),'riscv/parallel'],check=True)
    elf=ROOT/'src/trax-kernel/riscv/parallel'
    def git(*args):
        r=subprocess.run(['git','-c',f'safe.directory={ROOT}',*args],cwd=ROOT,capture_output=True,text=True)
        return r.stdout.strip() if r.returncode==0 else r.stderr.strip()
    configs={str(p):sha(p) for p in sorted((a.binary.parent/'config-files').glob('*.yaml'))}
    provenance={'binary':str(a.binary),'binary_sha256':sha(a.binary),'native_sha256':sha(a.native),
                'elf':str(elf),'elf_sha256':sha(elf),'source_sha256':source_digest(),
                'git_head':git('rev-parse','HEAD'),'git_status':git('status','--porcelain'),
                'git_diff_sha256':hashlib.sha256(git('diff','--binary').encode()).hexdigest(),
                'ramulator_configs':configs,'python':sys.version,'platform':platform.platform()}
    manifest={'started_utc':datetime.now(timezone.utc).isoformat(),'provenance':provenance,
              'profiles':{},'runs':[],'logical_comparisons':[],'determinism_checks':[]}
    write_json(a.output/'manifest.json',manifest)
    rows=[]
    names=[a.profile] if a.profile else (list(PROFILES) if a.suite=='full' else ['small'])
    with tempfile.TemporaryDirectory(prefix='arches-phase7-') as temp:
        work=Path(temp)
        for name in names:
            profile=PROFILES[name]
            options=[f'--dataset-dir={a.dataset_dir}',f"--scene-name={profile['scene']}",
                     f"--framebuffer-width={profile['pt_width']}",f"--framebuffer-height={profile['pt_height']}",
                     f"--bounces={profile['bounces']}",f"--frames={profile['frames']}",
                     f"--denoiser-height={profile['den_height']}",f"--denoiser-width={profile['den_width']}",
                     f"--denoiser-channels={profile['channels']}",f"--denoiser-window={profile['window']}",
                     f"--denoiser-seed={profile['seed']}",'--denoiser-pattern=random',
                     '--serial-cache-maintenance=1','--pregen-rays=0','--bvh-preset=0','--bvh-merging=0','--logging-interval=100000']
            def execute(case,exe,extra,result_name=None):
                cmd=[str(exe),*options,*extra]; began=time.monotonic()
                result=subprocess.run(cmd,cwd=work,capture_output=True,text=True,timeout=a.timeout)
                entry={'profile':name,'case':case,'command':cmd,'shell_command':shlex.join(cmd),
                       'exit_code':result.returncode,'wall_seconds':time.monotonic()-began,
                       'stdout_sha256':hashlib.sha256(result.stdout.encode()).hexdigest()}
                manifest['runs'].append(entry); write_json(a.output/'manifest.json',manifest)
                if result.returncode:
                    raise RuntimeError(f"{name}/{case}: exit {result.returncode}\n{result.stdout[-8000:]}\n{result.stderr[-2000:]}")
                if result_name:
                    data=json.loads((work/result_name).read_text())
                    write_json(raw/f'{name}-{case}.json',data)
                    entry['result_file']=f'raw/{name}-{case}.json'
                    entry['result_sha256']=sha(raw/f'{name}-{case}.json')
                    entry['pt_png_sha256']=sha(work/'arches-out.png') if exe==a.binary else None
                    return data,entry
                return None,entry
            execute('hardware-pt-oracle',a.binary,['--workload=pt',f'--kernel-path={elf}'])
            oracle=sha(work/'arches-out.png')
            manifest['profiles'][name]={'parameters':profile,'assets':assets(a.dataset_dir,profile['scene']),
                                        'hardware_pt_png_sha256':oracle}
            native,_=execute('native-reference',a.native,['--workload=serial','--serial-buffers=2'],'denoiser-result.json')
            require(native['passed'],'native reference failed')
            def point(case,mode,extra):
                result_file='parallel-result.json' if mode=='parallel' else 'serial-result.json'
                data,entry=execute(case,a.binary,[f'--kernel-path={elf}',*extra],result_file)
                checksum=validate_result(data,mode,profile)
                require(entry['pt_png_sha256']==oracle,'PT differs from same-ELF standalone hardware reference')
                require(math.isclose(checksum,native['checksum'],abs_tol=1e-4,rel_tol=1e-5),'native tensor checksum mismatch')
                entry['validation']={'passed':True,'hardware_pt_matches':True,'native_tensor_checksum_matches':True}
                return data
            serial1=point('serial-1','serial',['--workload=serial','--serial-buffers=1'])
            serial2=point('serial-2','serial',['--workload=serial','--serial-buffers=2'])
            same_work(serial2,serial1)
            rows += [summarize(serial1,serial2,name,'serial-1','serial'),summarize(serial2,serial2,name,'serial-2','serial')]
            print(f"PASS {name}/serial: one buffer {serial1['total_cycles']}, two buffers {serial2['total_cycles']} cycles",flush=True)
            for split in ('tm','thread'):
                for share in (25,50,75):
                    case=f'{split}-{share}'
                    extra=['--workload=parallel',f'--parallel-split={split}',f'--pt-share={share}']
                    data=point(case,'parallel',extra); same_work(serial2,data)
                    row=summarize(data,serial2,name,case,split); rows.append(row)
                    manifest['logical_comparisons'].append({'profile':name,'split':split,'requested_pt_share':share,
                        'serial':f'raw/{name}-serial-2.json','parallel':f'raw/{name}-{case}.json'})
                    print(f"PASS {name}/{case}: {row['cycles']} cycles, {row['speedup']:.3f}x, L1 {100*row['l1_hit_rate']:.2f}%, L2 {100*row['l2_hit_rate']:.2f}%",flush=True)
                    if split=='tm' and share==50:
                        repeat=point(case+'-repeat','parallel',extra)
                        require(repeat==data,'independent process repeat changed raw simulator results')
                        manifest['determinism_checks'].append({'profile':name,'case':case,'all_raw_fields_equal':True})
            write_json(a.output/'manifest.json',manifest)
    require(sha(a.binary)==provenance['binary_sha256'] and sha(elf)==provenance['elf_sha256']
            and sha(a.native)==provenance['native_sha256'] and source_digest()==provenance['source_sha256'],
            'code or binaries changed during the matrix')
    for name in names:
        require(assets(a.dataset_dir,PROFILES[name]['scene'])==manifest['profiles'][name]['assets'],'scene assets changed during the matrix')
    require({str(p):sha(p) for p in sorted((a.binary.parent/'config-files').glob('*.yaml'))}==configs,
            'DRAM configuration changed during the matrix')
    with (a.output/'summary.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    with (a.output/'comparisons.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(manifest['logical_comparisons'][0]));writer.writeheader();writer.writerows(manifest['logical_comparisons'])
    report(a.output,rows)
    if not a.no_plots:
        subprocess.run([sys.executable,str(ROOT/'scripts/m1/phase7-plots.py'),str(a.output)],check=True)
    manifest['complete']=True;manifest['finished_utc']=datetime.now(timezone.utc).isoformat()
    manifest['main_data_points']=len(rows);manifest['plots_generated']=not a.no_plots
    write_json(a.output/'manifest.json',manifest)
    print(f'COMPLETE: {len(rows)} fixed-work data points; output {a.output}',flush=True)

if __name__=='__main__': main()
