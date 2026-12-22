import json
import tempfile
import unittest
from pathlib import Path
from visit import analyze
from calibration_review import read
from test_visit import sequence


class ReviewTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path=Path(tmp.name)/'mac-sessions'/'synthetic'
        self.path.mkdir(parents=True)
        self.save('../../so101-calibration-v1.json',dict(joints=[
            dict(id=i,soft_min=50,soft_max=250 if i==3 else 400) for i in range(1,7)]))
        rows=sequence([100]*5+[200]*5+[300]*5)
        for i,r in enumerate(rows):
            self.save(f'burst/{i}/observation.json',r)
            self.save(f'burst/{i}/readiness.json',dict(axes=[dict(id=j,margin=1) for j in range(1,7)]))
        self.save('session.json',dict(pairs=15,range_ticks=[[100,300]]*6,
            torque_all_zero=True,motion_allowed=False,wrist_ok=15,
            fixed_ok={k:15 for k in ('red','green','blue','tray')}))
        analyze(self.path)

    def save(self,name,data):
        p=self.path/name
        p.parent.mkdir(parents=True,exist_ok=True)
        p.write_text(json.dumps(data))

    def test_absent_is_not_zero(self):
        r=read(self.path/'calibration-review.json')
        self.assertEqual(r['poses'],3)
        self.assertEqual(r['soft_margin_ticks'][2],-50)
        self.assertEqual(len(r['entries']),9)
        self.assertTrue(all(x['max_error'] is None for x in r['entries']))
        self.assertFalse(r['motion_allowed'])

    def test_known_offsets_and_no_motion_even_when_complete(self):
        rows=read(self.path/'references.json')
        for row in rows:
            t=row['index']//5
            row.update(role='check' if t==1 else 'fit',source='synthetic')
            if row['axis']==6:
                row['width_mm']=[20,41,60][t]
            else:
                row['angle_deg']=[-10,2,10][t]
        self.save('references.json',rows)
        g=read(self.path/'geometry.json')
        for k,item in g['groups'].items():
            if k=='grasp_center':
                item.update(source='test',fit=[[20,10,0,0],[60,30,0,0]],check=[[40,20,0,3]])
            else:
                item.update(source='test',fit=[[0,0,0,0],[100,0,50,0],[100,100,50,50],[0,100,0,50]],
                            check=[[50,50,28,29]])
        self.save('geometry.json',g)
        limits=read(self.path/'../../so101-calibration-v1.json')
        limits['joints'][2]['soft_max']=400
        self.save('../../so101-calibration-v1.json',limits)
        analyze(self.path)
        r=read(self.path/'calibration-review.json')
        for item,expected in zip(r['entries'],[2]*5+[1,5,5,3],strict=True):
            self.assertAlmostEqual(item['max_error'],expected)
        self.assertFalse(r['motion_allowed'])
        self.assertFalse(r['calibration_verified'])

    def test_invalid_session_removes_stale_result(self):
        self.save('geometry.json',dict(session='other'))
        with self.assertRaises(ValueError): analyze(self.path)
        for name in ('visit.json','calibration-review.md','calibration-review.json'):
            self.assertFalse((self.path/name).exists())
        self.assertTrue((self.path/'references.json').exists())

    def test_bad_summary(self):
        summary=read(self.path/'session.json')
        summary['range_ticks'][2]=[100,200]
        self.save('session.json',summary)
        with self.assertRaises(ValueError): analyze(self.path)
