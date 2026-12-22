import unittest
from visit import candidates
from visit_fit import fit_axis


def sequence(ticks):
    return [dict(start_ms=i*300,windows_ms=dict(fixed=i*300,wrist=i*300+10),
                 model=777,motion_command_sent=False,torque_enable=[0]*6,
                 raw_ticks=[q]*6,windows_sample_gap_ms=10) for i,q in enumerate(ticks)]


class VisitTests(unittest.TestCase):
    def test_repeated(self):
        self.assertEqual(len(candidates(sequence([100]*6+[120]*5+[102]*6))),2)
        self.assertFalse(candidates(sequence(range(100,160,4))))

    def test_stale(self):
        rows=sequence([100]*5)
        for r in rows: r['windows_ms']['fixed']=20
        self.assertFalse(candidates(rows))
        rows[-1]['torque_enable'][2]=1
        with self.assertRaises(ValueError): candidates(rows)

    def test_fit(self):
        refs=[dict(ticks=x,angle_deg=100-x/10,width_mm=x/50,source='fixture',role=k)
              for x,k in [(800,'fit'),(1200,'fit'),(1000,'check')]]
        self.assertAlmostEqual(fit_axis(refs,'angle_deg')['zero_tick_estimate'],1000)
        self.assertAlmostEqual(fit_axis(refs,'width_mm')['max_check_error'],0)
        refs[-1]['ticks']=800
        self.assertEqual(fit_axis(refs,'angle_deg')['status'],'need_distinct_interior_check')
        refs[-1]['source']='target'
        with self.assertRaises(ValueError): fit_axis(refs,'angle_deg')
