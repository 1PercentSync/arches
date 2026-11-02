import copy
import pathlib
import sys
import unittest
import tempfile
import runpy
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'scripts/m1'))
from m1_metrics import CACHE_FIELDS, rate, same_work, summarize, validate_result

PROFILE=dict(frames=2,pt_width=4,pt_height=8,den_height=2,den_width=2,channels=1,window=2)

def fixture():
    stages=[]
    for i,hits in enumerate([9,1,5,3,6,8]):
        phase=i%3; stores=32 if phase==0 else 8
        r=dict(frame=i//3,phase=('pt','mix','project')[phase],cycles=10,passed=True,
               dram_stores=stores,dram_read_bytes=32,dram_write_bytes=4*stores,checksum=1+.125*(i//3))
        r.update(l1_hits=hits,l1_half_misses=1,l1_misses=1,l1_uncached=stores,
                 l2_hits=2,l2_half_misses=1,l2_misses=1,l2_uncached=stores)
        stages.append(r)
    tail={f:0 for f in CACHE_FIELDS};tail.update(l1_hits=7,l1_misses=2,dram_read_bytes=0,dram_write_bytes=0)
    totals={f:sum(r[f] for r in stages)+tail[f] for f in tail}
    totals.update(dram_stores=96,dram_loads=6)
    return dict(schema_version=2,passed=True,frames=2,buffer_count=2,stages=stages,total_cycles=65,tail_cycles=5,
                maintenance_cycles=2,totals=totals,tail_metrics=tail,dram_read_bytes=192,dram_write_bytes=384,
                hardware=dict(core_clock_hz=1e9,tms=2,tps_per_tm=1,threads_per_tp=2),
                work=dict(pt_pixels=64,rays=128,mix_elements=8,project_elements=8,macs=40,
                          tensor_store_bytes=64,completion_store_bytes=64))

class Metrics(unittest.TestCase):
    def test_asset_paths_follow_mesh_loader(self):
        assets=runpy.run_path(str(pathlib.Path(__file__).resolve().parents[1]/'scripts/m1/phase7-matrix.py'))['assets']
        with tempfile.TemporaryDirectory() as temp:
            root=pathlib.Path(temp); (root/'textures').mkdir()
            (root/'fixture.obj').write_text('mtllib old/path/fixture.mtl\n')
            (root/'fixture.mtl').write_text('newmtl material\nmap_Kd discarded/path/pixel.png\n')
            texture=root/'textures/pixel.png';texture.write_bytes(b'first')
            first=assets(root,'fixture')
            self.assertIn(str(texture.resolve()),first)
            texture.write_bytes(b'changed')
            self.assertNotEqual(first,assets(root,'fixture'))
            texture.unlink()
            with self.assertRaises(ValueError):assets(root,'fixture')
    def test_weighted_rate_includes_tail_excludes_uncached(self):
        d=fixture();validate_result(d,'serial',PROFILE)
        row=summarize(d,d,'fixture','serial-2','serial')
        self.assertAlmostEqual(row['l1_hit_rate'],39/(39+6+8))
        self.assertNotAlmostEqual(row['l1_hit_rate'],sum(rate(r['l1_hits'],1,1) for r in d['stages'])/6)
        self.assertEqual(row['speedup'],1)
        self.assertAlmostEqual(row['dram_total_GBs'],576/65)
        self.assertIsNone(rate(0,0,0))
    def test_missing_tail_and_corrupted_work_rejected(self):
        for mutate in [lambda d:d['tail_metrics'].__setitem__('l1_hits',0),
                       lambda d:d['work'].__setitem__('macs',1),
                       lambda d:d.__setitem__('tail_cycles',0),
                       lambda d:d['totals'].__setitem__('dram_stores',95),
                       lambda d:d['stages'][2].__setitem__('checksum',99),
                       lambda d:d['stages'][1].__setitem__('passed',False)]:
            d=fixture();mutate(d)
            with self.assertRaises(ValueError):validate_result(d,'serial',PROFILE)
    def test_instrumentation_overhead_separated_from_work(self):
        a=fixture();b=copy.deepcopy(a);b['work']['completion_store_bytes']=32
        same_work(a,b)
        b['work']['rays']-=1
        with self.assertRaises(ValueError):same_work(a,b)
    def test_hardware_change_rejected(self):
        a=fixture();b=copy.deepcopy(a);b['hardware']['core_clock_hz']*=2
        with self.assertRaises(ValueError):same_work(a,b)

if __name__=='__main__':unittest.main()
