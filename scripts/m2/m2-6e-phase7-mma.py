#!/usr/bin/env python3
"""M2.6e: rerun the M1 Phase 7 experiment matrix (docs/m1-phases.md, docs/milestones.md "用它重跑 M1 的实验") with
the matrix unit, next to the M1 kernels built from the same tree.

The cases and the profile come from the Phase 7 planner (src/m1-phase7-plan: serial-1 control, serial-2 baseline,
TM and thread splits at 25/50/75 percent; Cornell Box 16x16, 2 bounces, 3 frames, denoiser 16x16 C=8, one pass).
Each case runs twice:
    scalar  the M1 kernels serial / parallel                      (both projections on the TPs, FP32)
    mma     serial-mma / parallel-mma with --den-mma=1 (M2.6c)    (both projections on the matrix unit, FP16 inputs)
Checks, adapted from the M1 Phase 7 runner (E:/Arches/output/phase7-step7.6-20261130/run_sweep.py and
metric_validation.py): phase / round structure, per-interval PT and denoiser work and stores (the same in both
variants since M2.7f: the mma variant keeps keys and D in the TM scratchpad), exact output coverage, the serialized metrics against
the printed master logs, the same layout within a variant, PT output bytes identical in all 16 runs, denoiser output
identical within a variant and inside the error bound of scripts/m2/check-den-mma.py (E32 scalar, B16 mma), and
every mma status ok with the expected request count, no fenced stores and two named TM barrier rounds per window.

    m2-6e-phase7-mma.py --runtime RUN_ALL_OUT/runtime [--dataset-dir DIR] [--out DIR] [--m1-summary JSON]

--runtime is the runtime folder of scripts/m2/run-all.sh: release/{arches,m1-phase7-plan,config-files} and
kernels/trax/{serial,parallel,serial-mma,parallel-mma}. --m1-summary (the archived M1 Phase 7 comparison-summary.json)
only adds a column with those cycles; it is not checked. The mma parameters are placeholders, not calibrated.
"""
import argparse, csv, datetime, hashlib, importlib.util, json, math, re, struct, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
_spec = importlib.util.spec_from_file_location("check_den_mma", HERE / "check-den-mma.py")
den_ref = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(den_ref)

FIELDS = ('cycles', 'rays', 'dram_loads', 'dram_stores', 'dram_read_bytes', 'dram_write_bytes',
          'l1_hits', 'l1_half_misses', 'l1_misses', 'l1_uncached', 'l2_hits', 'l2_half_misses', 'l2_misses', 'l2_uncached',
          'pt_issue_cycles', 'denoiser_issue_cycles', 'overlap_issue_cycles')
SAME_LAYOUT = ['frames', 'buffer_count', 'pt_width', 'pt_height', 'bounces', 'den_width', 'den_height', 'den_channels', 'den_heads',
               'den_passes', 'num_tms', 'tps_per_tm', 'threads_per_tp', 'core_clock_hz', 'dram_clock_hz', 'l1_bytes_per_tm', 'l2_bytes',
               'stack_bytes_per_thread', 'requested_heap_base', 'heap_end', 'framebuffer0_address', 'framebuffer1_address',
               'denoiser0_address', 'denoiser1_address', 'input_address', 'weights_address', 'input_hash', 'weights_hash']
# variant -> (serial ELF, parallel ELF, extra simulator flags)
VARIANTS = {'scalar': ('serial', 'parallel', []), 'mma': ('serial-mma', 'parallel-mma', ['--den-mma=1'])}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def parse_rows(text, prefix):
    return [dict(f.split('=', 1) for f in line[len(prefix):].split()) for line in text.splitlines() if line.startswith(prefix)]


def last_int(pattern, text):
    found = re.findall(pattern, text, re.M)
    return int(found[-1]) if found else None


def validate_metrics(folder, text, rows, is_serial, clock_hz):
    """Port of the M1 Phase 7 metric_validation.py: metrics.json equals the printed line, intervals plus tail equal
    the totals, every interval equals its phase/round row, and the totals equal the final master logs."""
    report = json.loads((folder / 'snapshots/metrics.json').read_text())
    printed = [line[len('M1 metrics: '):] for line in text.splitlines() if line.startswith('M1 metrics: ')]
    assert len(printed) == 1 and json.loads(printed[0]) == report
    assert report['scope'] == report['rate_time_scope'] == 'whole-simulation' and report['core_clock_hz'] == clock_hz
    assert report['issue_tracking'] == (not is_serial)
    total, tail, intervals = report['totals'], report['tail'], report['intervals']
    assert set(total) == set(tail) == set(report['interval_totals']) == set(FIELDS) and len(intervals) == len(rows)
    for field in FIELDS:
        assert sum(item['counts'][field] for item in intervals) == report['interval_totals'][field]
        assert report['interval_totals'][field] + tail[field] == total[field], field
    for interval, row in zip(intervals, rows):
        assert interval['index'] == int(row['frame'] if is_serial else row['round'])
        assert interval['label'] == (row['phase'] if is_serial else 'parallel')
        for field in FIELDS:
            if field == 'rays':
                key = 'rt_rays'
            elif field == 'dram_stores':
                key = 'dram_stores' if is_serial else 'stores'
            else:
                key = field
            want = 0 if is_serial and field.endswith('issue_cycles') else int(row[key])
            assert interval['counts'][field] == want, (field, interval['counts'][field], want)
    assert total['cycles'] == last_int(r'^Cycles:\s*(\d+)', text)
    assert report['interval_totals']['cycles'] == int(rows[-1]['end_cycle'])
    assert tail['rays'] == 0 and tail['dram_stores'] == 0

    def section(name):
        parts = re.split(r'-+' + re.escape(name) + r'-+', text)
        assert len(parts) >= 2, name
        return parts[-1]

    def field_of(part, label):
        m = re.search(r'^' + re.escape(label) + r':\s*(\d+)', part, re.M)
        assert m, label
        return int(m.group(1))

    dram = section('DRAM')
    assert field_of(dram, 'Loads') == total['dram_loads'] and field_of(dram, 'Stores') == total['dram_stores']
    for prefix, label in (('l1', 'L1d$'), ('l2', 'L2$')):
        part = section(label)
        for suffix, printed_label in (('hits', 'Hits'), ('half_misses', 'Half Misses'), ('misses', 'Misses'), ('uncached', 'Uncached Requests')):
            assert field_of(part, printed_label) == total[prefix + '_' + suffix], (prefix, suffix)
    for prefix in ('l1', 'l2'):
        requests = sum(total[prefix + '_' + s] for s in ('hits', 'half_misses', 'misses'))
        if requests:
            assert math.isclose(report['derived'][prefix + '_hit_rate'], total[prefix + '_hits'] / requests, rel_tol=1e-13)
    return report


class Sweep:
    def __init__(self, a):
        rt = a.runtime.resolve()
        self.arches, self.planner = rt / 'release/arches', rt / 'release/m1-phase7-plan'
        self.configs, self.kernels = rt / 'release/config-files', rt / 'kernels/trax'
        stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        self.out = (a.out or Path('/mnt/e/Arches/output') / f'm2-6e-{stamp}').resolve()
        self.out.mkdir(parents=True, exist_ok=False)
        elfs = [self.kernels / k for k in ('serial', 'parallel', 'serial-mma', 'parallel-mma')]
        head = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
        self.manifest = {'step': 'M2.6e', 'status': 'incomplete', 'out': str(self.out), 'argv': sys.argv, 'git_head': head,
                         'started_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'processes': [],
                         'binaries': {p.name: sha(p) for p in [self.arches, self.planner] + elfs},
                         'dram_configs': {p.name: sha(p) for p in self.configs.glob('*.yaml')},
                         'dataset': {p.name: sha(p) for p in (a.dataset_dir / 'cornell-box.obj', a.dataset_dir / 'cornell-box.mtl') if p.is_file()}}
        self.save()

    def save(self):
        (self.out / 'manifest.json').write_text(json.dumps(self.manifest, indent=2))

    def run(self, folder, argv, expected=0):
        folder.mkdir(parents=True, exist_ok=True)
        argv = [str(x) for x in argv]
        start = time.perf_counter()
        print('START', folder.relative_to(self.out), flush=True)
        with open(folder / 'stdout.log', 'w') as out, open(folder / 'stderr.log', 'w') as err:
            code = subprocess.run(argv, cwd=folder, stdout=out, stderr=err).returncode
        self.manifest['processes'].append({'dir': str(folder), 'argv': argv, 'exit_code': code, 'wall_seconds': time.perf_counter() - start})
        self.save()
        print('END', folder.relative_to(self.out), code, flush=True)
        if code != expected:
            raise RuntimeError(f'{folder}: exit {code}\n' + (folder / 'stderr.log').read_text()[-2000:])
        return (folder / 'stdout.log').read_text()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--runtime', type=Path, required=True)
    p.add_argument('--dataset-dir', type=Path, default=Path('/mnt/e/Arches/datasets/datasets/datasets'))
    p.add_argument('--out', type=Path)
    p.add_argument('--m1-summary', type=Path)
    a = p.parse_args()
    s = Sweep(a)
    try:
        return sweep(a, s)
    except BaseException as error:
        s.manifest['status'] = 'failed'
        s.manifest['failure'] = repr(error)
        s.save()
        raise


def sweep(a, s):
    plan = json.loads(s.run(s.out / 'plan', [s.planner]))
    (s.out / 'plan.json').write_text(json.dumps(plan, indent=2))
    prof, hw = plan['profile'], plan['hardware']
    cases = {c['id']: c for c in plan['cases']}
    assert len(cases) == 8 and plan['comparison_contract']['primary_baseline'] == 'serial-2'
    F, PIX = prof['frames'], prof['pt_width'] * prof['pt_height']
    W, H, C = prof['den_width'], prof['den_height'], prof['den_channels']
    WINS, VALUES, CHUNKS = (W // 8) * (H // 8), W * H * C, (C + 63) // 64
    # M2.7f: the mma variant keeps the FP16 keys and D in the TM scratchpad, so it stores to DRAM exactly what the
    # scalar variant stores (M2.6c added the fenced key stores and the matrix unit's D stores here).
    EXTRA = {'scalar': (0, 0), 'mma': (0, 0)}
    common = [s.arches, f'--config-dir={s.configs}', f'--dataset-dir={a.dataset_dir}', f"--scene-name={prof['scene']}",
              f"--framebuffer-width={prof['pt_width']}", f"--framebuffer-height={prof['pt_height']}", f"--bounces={prof['bounces']}",
              f'--den-width={W}', f'--den-height={H}', f'--den-channels={C}', '--den-passes=1', '--stack-size=65536',
              f"--max-threads={hw['max_threads']}", f"--heap-base={prof['heap_base']}", '--m1-metrics=1', '--pregen-rays=0',
              '--bvh-preset=0', '--bvh-merging=0', '--logging-interval=1000000']

    results = {}
    for variant, (serial_elf, parallel_elf, extra_flags) in VARIANTS.items():
        extra_stores, extra_bytes = EXTRA[variant]
        for name, case in cases.items():
            folder = s.out / variant / name
            serial = case['mode'] == 'serial'
            if serial:
                flags = ['--workload=pt', '--serial-stats=1', f"--serial-buffers={case['buffer_count']}", f'--serial-frames={F}',
                         f'--kernel-path={s.kernels / serial_elf}']
            else:
                flags = ['--workload=parallel', f'--parallel-frames={F}', f"--pt-share={case['requested_pt_share_percent']}",
                         f"--parallel-split={case['mode']}", f'--kernel-path={s.kernels / parallel_elf}']
            text = s.run(folder, common + flags + extra_flags + [f'--m1-snapshot-dir={folder / "snapshots"}'])
            layout = json.loads((folder / 'snapshots/layout.json').read_text())
            buffers = case['buffer_count']
            assert layout['mode'] == case['mode'] and layout['frames'] == F and layout['buffer_count'] == buffers
            assert (layout['num_tms'], layout['tps_per_tm'], layout['threads_per_tp']) == \
                (hw['num_tms'], hw['tps_per_tm'], hw['effective_threads_per_tp'])
            if serial:
                rows = parse_rows(text, 'Serial phase: ')
                assert len(rows) == 2 * F
                for i, r in enumerate(rows):
                    pt, frame = i % 2 == 0, i // 2
                    assert r['phase'] == ('pt' if pt else 'denoiser') and int(r['frame']) == frame
                    assert int(r['pixels']) == (PIX if pt else 0) and int(r['windows']) == (0 if pt else WINS)
                    assert int(r['buffer_slot']) == frame % buffers and int(r['coverage_verified']) == 1
                    want = (PIX, 4 * PIX) if pt else (VALUES + extra_stores, 4 * VALUES + extra_bytes)
                    got = (int(r['dram_stores']), int(r['dram_write_bytes']))
                    assert got == want, (variant, name, i, got, want)
                    assert int(r['output_address']) == layout[('framebuffer' if pt else 'denoiser') + str(frame % buffers) + '_address']
            else:
                rows = parse_rows(text, 'Parallel round: ')
                assert len(rows) == F + 1
                for i, r in enumerate(rows):
                    pf, df = (i if i < F else -1), (i - 1 if i > 0 else -1)
                    assert int(r['round']) == i and int(r['pt_frame']) == pf and int(r['den_frame']) == df
                    assert int(r['pixels']) == (PIX if pf >= 0 else 0) and int(r['windows']) == (WINS if df >= 0 else 0)
                    want = ((PIX if pf >= 0 else 0) + ((VALUES + extra_stores) if df >= 0 else 0),
                            (4 * PIX if pf >= 0 else 0) + ((4 * VALUES + extra_bytes) if df >= 0 else 0))
                    got = (int(r['stores']), int(r['dram_write_bytes']))
                    assert got == want, (variant, name, i, got, want)
                    assert int(r['coverage_verified']) == 1
                    pti, deni, ov = (int(r[k]) for k in ('pt_issue_cycles', 'denoiser_issue_cycles', 'overlap_issue_cycles'))
                    assert 0 <= ov <= min(pti, deni) and pti + deni - ov <= int(r['cycles'])
                    assert bool(pti) == (pf >= 0) and bool(deni) == (df >= 0)
                assert layout['pt_workers'] == case['pt_workers'] and layout['denoiser_workers'] == case['denoiser_workers']
            end = 0
            for r in rows:
                assert int(r['start_cycle']) == end and int(r['cycles']) > 0
                end = int(r['end_cycle'])
            assert last_int(r'^Barriers:\s*(\d+)', text) == len(rows)
            expected_files = {'layout.json', 'input.bin', 'weights.bin', 'metrics.json'} | \
                {f'{k}-frame-{f}.bin' for k in ('pt', 'den') for f in range(F)}
            assert {q.name for q in (folder / 'snapshots').iterdir()} == expected_files
            metrics = validate_metrics(folder, text, rows, serial, layout['core_clock_hz'])
            mma = None
            if variant == 'mma':
                mma = {'requests': last_int(r'^MMA requests: (\d+)', text), 'ok': last_int(r'^MMA statuses: ok (\d+)', text),
                       'fenced_stores': last_int(r'^MMA ordered stores: (\d+)', text),
                       'fence_stall_cycles': last_int(r'store-fence stall cycles: (\d+)', text),
                       'status_wait_stall_cycles': last_int(r'^MMA status wait stall cycles: (\d+)', text),
                       'named_barriers': last_int(r'^Named TM barriers: (\d+)', text)}
                assert mma['requests'] == F * WINS * 4 * CHUNKS and mma['ok'] == mma['requests'], (name, mma)
                assert mma['fenced_stores'] == 0 and mma['named_barriers'] == F * WINS * 2, (name, mma)
            else:
                assert last_int(r'^MMA requests: (\d+)', text) is None
            phase_cycles = None
            if serial:
                phase_cycles = {ph: sum(int(r['cycles']) for r in rows if r['phase'] == ph) for ph in ('pt', 'denoiser')}
            results[(variant, name)] = {
                'variant': variant, 'case': name, 'mode': case['mode'], 'layout': layout, 'metrics': metrics, 'mma': mma,
                'cycles': metrics['totals']['cycles'], 'phase_cycles': phase_cycles,
                'overlap_issue_cycles': sum(int(r.get('overlap_issue_cycles', '0')) for r in rows),
                'png_sha256': sha(folder / 'arches-out.png'),
                'snapshots': {q.name: sha(q) for q in (folder / 'snapshots').glob('*.bin')}}
            (s.out / 'partial-results.json').write_text(json.dumps({f'{k[0]}/{k[1]}': v for k, v in results.items()}, indent=2))

    # Same work, same results: layouts within a variant, PT bytes everywhere, denoiser bytes within a variant.
    for variant in VARIANTS:
        base = results[(variant, 'serial-2')]
        for name in cases:
            r = results[(variant, name)]
            skip = {'buffer_count', 'heap_end', 'framebuffer1_address', 'denoiser1_address'} if name == 'serial-1' else set()
            for f in SAME_LAYOUT:
                if f not in skip:
                    assert r['layout'][f] == base['layout'][f], (variant, name, f)
            for f in range(F):
                assert r['snapshots'][f'den-frame-{f}.bin'] == base['snapshots']['den-frame-0.bin'], (variant, name, f)
    pt_ref = results[('scalar', 'serial-2')]
    for key, r in results.items():
        assert r['png_sha256'] == pt_ref['png_sha256'], key
        for f in range(F):
            assert r['snapshots'][f'pt-frame-{f}.bin'] == pt_ref['snapshots'][f'pt-frame-{f}.bin'], (key, f)
        for f in ('input.bin', 'weights.bin'):
            assert r['snapshots'][f] == pt_ref['snapshots'][f], (key, f)
    for f in SAME_LAYOUT:
        if f != 'heap_end':  # the mma variant allocates its buffers after everything else
            assert results[('mma', 'serial-2')]['layout'][f] == pt_ref['layout'][f], f

    # Denoiser numerics against the float64 reference; every frame and case of a variant holds the same bytes.
    ref, e32, b16, mag = den_ref.reference(W, H, C, VALUES)
    numerics = {}
    for variant in VARIANTS:
        got = struct.unpack(f'<{VALUES}f', (s.out / variant / 'serial-2/snapshots/den-frame-0.bin').read_bytes())
        err = [abs(got[i] - ref[i]) for i in range(VALUES)]
        bound = e32 if variant == 'scalar' else b16
        over = sum(1 for i in range(VALUES) if not err[i] <= bound[i])
        fp16_like = sum(1 for i in range(VALUES) if err[i] > 2.0 ** -18 * mag[i])
        numerics[variant] = {'max_abs_err': max(err), 'mean_abs_err': sum(err) / VALUES,
                             'worst_err_over_bound': max(err[i] / bound[i] for i in range(VALUES)),
                             'over_bound': over, 'fp16_sized_fraction': fp16_like / VALUES}
        assert over == 0, (variant, numerics[variant])
        assert (fp16_like * 2 >= VALUES) if variant == 'mma' else fp16_like == 0, (variant, numerics[variant])

    m1_cycles = {}
    if a.m1_summary:
        m1_cycles = {c['name']: c['total_cycles'] for c in json.loads(a.m1_summary.read_text())['cases']}
    rows = []
    for name, case in cases.items():
        sc, mm = results[('scalar', name)], results[('mma', name)]
        share = None if case['mode'] == 'serial' else round(100.0 * case['pt_units'] / case['allocation_units'], 2)
        row = {'case': name, 'mode': case['mode'], 'actual_pt_share_percent': share}
        for v, r in (('scalar', sc), ('mma', mm)):
            d = r['metrics']['derived']
            row.update({f'{v}_cycles': r['cycles'], f'{v}_speedup_vs_serial2': results[(v, 'serial-2')]['cycles'] / r['cycles'],
                        f'{v}_l1_hit_rate': d['l1_hit_rate'], f'{v}_l2_hit_rate': d['l2_hit_rate'],
                        f'{v}_dram_GBps': d['dram_total_GBps'], f'{v}_overlap_issue_cycles': r['overlap_issue_cycles']})
            if r['phase_cycles']:
                row.update({f'{v}_pt_phase_cycles': r['phase_cycles']['pt'], f'{v}_denoiser_phase_cycles': r['phase_cycles']['denoiser']})
        row['mma_over_scalar_speedup'] = sc['cycles'] / mm['cycles']
        row['mma_fence_stall_cycles'] = mm['mma']['fence_stall_cycles']
        row['mma_status_wait_stall_cycles'] = mm['mma']['status_wait_stall_cycles']
        if m1_cycles:
            row['m1_phase7_archived_cycles'] = m1_cycles.get(name)
        rows.append(row)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(s.out / 'comparison.csv', 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    summary = {'step': 'M2.6e', 'profile': prof, 'hardware': hw, 'numerics': numerics, 'comparison': rows,
               'checks': 'structure, per-interval work and stores, coverage, metrics vs master logs, layouts, PT bytes in all runs, '
                         'denoiser bytes within each variant, denoiser numerics vs float64 reference, mma statuses and counts',
               'mma_parameters_calibrated': False}
    (s.out / 'comparison-summary.json').write_text(json.dumps(summary, indent=2))
    s.manifest['status'] = 'complete'
    s.manifest['ended_utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    s.save()

    print(f"\n{'case':10} {'scalar':>9} {'mma':>9} {'mma/sc':>7} {'sc vs s2':>8} {'mma vs s2':>9} {'L2 sc':>6} {'L2 mma':>6}")
    for r in rows:
        print(f"{r['case']:10} {r['scalar_cycles']:9d} {r['mma_cycles']:9d} {r['mma_over_scalar_speedup']:7.3f} "
              f"{r['scalar_speedup_vs_serial2']:8.3f} {r['mma_speedup_vs_serial2']:9.3f} "
              f"{r['scalar_l2_hit_rate']:6.3f} {r['mma_l2_hit_rate']:6.3f}")
    print('numerics:', json.dumps(numerics))
    print(f'M2.6e PHASE 7 MMA SWEEP COMPLETE: {s.out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
