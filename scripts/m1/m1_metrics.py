"""Validated aggregation of the simulator's schema-2 M1 results (standard library only)."""
import math

CACHE_FIELDS = tuple(f'{level}_{field}' for level in ('l1','l2')
                     for field in ('hits','half_misses','misses','uncached'))
TAIL_FIELDS = CACHE_FIELDS + ('dram_read_bytes','dram_write_bytes')

def require(ok, message):
    if not ok:
        raise ValueError(message)

def rate(hits, half, misses):
    denominator = hits + half + misses
    return hits / denominator if denominator else None

def validate_result(data, mode, profile):
    require(data.get('schema_version') == 2, 'schema-2 full/tail counters required')
    require(data.get('passed') is True, 'simulator correctness validation failed')
    frames=profile['frames']; pixels=profile['pt_width']*profile['pt_height']
    elements=profile['den_height']*profile['den_width']*profile['channels']
    records=data['rounds'] if mode=='parallel' else data['stages']
    require(data['frames']==frames, 'frame count changed')
    require(len(records)==(frames+1 if mode=='parallel' else 3*frames), 'incomplete phase sequence')
    require(all(r['passed'] is True for r in records), 'a frame failed validation')
    require(sum(r['cycles'] for r in records)+data['tail_cycles']==data['total_cycles'], 'cycle accounting does not close')
    for field in TAIL_FIELDS:
        require(data['tail_metrics'][field]>=0, f'negative tail counter: {field}')
        require(sum(r[field] for r in records)+data['tail_metrics'][field]==data['totals'][field],
                f'rounds plus tail do not equal full counter: {field}')
    work=data['work']; totals=data['totals']
    require(work['pt_pixels']==frames*pixels, 'PT pixel work changed')
    require(work['mix_elements']==work['project_elements']==frames*elements, 'tensor work changed')
    require(work['macs']==frames*elements*(profile['window']**2+profile['channels']), 'MAC work changed')
    require(work['tensor_store_bytes']==frames*8*elements, 'tensor store work changed')
    expected_write=4*work['pt_pixels']+work['tensor_store_bytes']+work['completion_store_bytes']
    require(totals['dram_write_bytes']==expected_write==data['dram_write_bytes'], 'DRAM write accounting failed')
    require(totals['dram_stores']*4==expected_write, 'store request accounting failed')
    require(totals['dram_read_bytes']==data['dram_read_bytes'], 'DRAM read accounting failed')
    require(data['maintenance_cycles']==frames*((4*elements+31)//32), 'maintenance policy changed')
    require(data['hardware']['core_clock_hz']>0 and data['total_cycles']>0, 'invalid timing')
    if mode=='parallel':
        require(data['buffer_count']==2, 'parallel buffers changed')
        hw=data['hardware']; workers=hw['tms']*hw['tps_per_tm']*hw['threads_per_tp']
        require(data['pt_workers']+data['den_workers']==workers, 'role coverage changed')
        require(data['overlap_issue_cycles']>0, 'no same-cycle PT/tensor requests observed')
        require(work['completion_store_bytes']==frames*8*min(elements,data['den_workers']), 'completion overhead changed')
        for i,r in enumerate(records):
            require(r['round']==i and r['pt_frame']==(i if i<frames else -1)
                    and r['den_frame']==(i-1 if i else -1), 'wrong ping-pong frame pairing')
        outputs=[r['checksum'] for r in records[1:]]
    else:
        require(data['buffer_count'] in (1,2), 'invalid serial buffers')
        for i,r in enumerate(records):
            require(r['frame']==i//3 and r['phase']==('pt','mix','project')[i%3], 'wrong serial phase order')
        outputs=[r['checksum'] for r in records if r['phase']=='project']
    for frame,value in enumerate(outputs):
        require(math.isfinite(value) and math.isclose(value,outputs[0]*(1+frame*.125),abs_tol=1e-4,rel_tol=1e-5),
                'frame-varying output/reference relation failed')
    return outputs[-1]

def same_work(reference, candidate):
    for field in ('pt_pixels','rays','mix_elements','project_elements','macs','tensor_store_bytes'):
        require(reference['work'][field]==candidate['work'][field], f'work differs: {field}')
    require(reference['hardware']==candidate['hardware'], 'hardware differs')
    require(reference['maintenance_cycles']==candidate['maintenance_cycles'], 'maintenance differs')

def summarize(data, baseline, profile_name, case, mode):
    totals=data['totals']; cycles=data['total_cycles']; hz=data['hardware']['core_clock_hz']
    row={'profile':profile_name,'case':case,'mode':mode,'buffer_count':data['buffer_count'],
         'requested_pt_share':data.get('requested_pt_share',''),
         'actual_pt_share':data.get('actual_pt_share',''),
         'frames':data['frames'],'cycles':cycles,'cycles_per_frame':cycles/data['frames'],
         'speedup':baseline['total_cycles']/cycles,
         'maintenance_cycles':data['maintenance_cycles'],'tail_cycles':data['tail_cycles'],
         'overlap_issue_cycles':data.get('overlap_issue_cycles',0)}
    for level in ('l1','l2'):
        row[f'{level}_hit_rate']=rate(totals[f'{level}_hits'],totals[f'{level}_half_misses'],totals[f'{level}_misses'])
        row[f'{level}_half_miss_rate']=rate(totals[f'{level}_half_misses'],totals[f'{level}_hits'],totals[f'{level}_misses'])
    row.update(totals)
    row['dram_read_GBs']=totals['dram_read_bytes']*hz/cycles/1e9
    row['dram_write_GBs']=totals['dram_write_bytes']*hz/cycles/1e9
    row['dram_total_GBs']=row['dram_read_GBs']+row['dram_write_GBs']
    row.update(data['work'])
    return row
