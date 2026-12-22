import unittest
from startup_state import classify, assess_trace


class TestStartup(unittest.TestCase):
    def setUp(self):
        self.a=[dict(id=i,raw_min=752,raw_max=3144,soft_min=812,soft_max=3084)
                for i in range(1,7)]
        self.c=[dict(id=i,minimum=749,maximum=3140) for i in range(1,7)]
        self.q=[2000,761,2000,2000,2000,2000]

    def run_trace(self,values):
        return assess_trace(self.q,[[2000,x,2000,2000,2000,2000] for x in values],self.a,self.c)

    def test_parked(self):
        result=self.run_trace([761,770,812,900])
        self.assertEqual(result['band'],'parked_band')
        self.assertEqual(result['trace_result'],'entered_work_band')
        self.assertFalse(result['motion_allowed'])

    def test_direction(self):
        for values in ([761,760,820],[761,815,810,820],[761,800,799,850]):
            self.assertEqual(self.run_trace(values)['trace_result'],'outward_drift')

    def test_bounds(self):
        self.assertEqual(self.run_trace([761,3142])['trace_result'],'range_exit')
        self.assertEqual(self.run_trace([761,770])['trace_result'],'no_entry')
        self.assertEqual(self.run_trace([800,820])['trace_result'],'start_mismatch')
        self.assertEqual(classify([3142]*6,self.a,self.c)['band'],'outside_config')

    def test_bad_data(self):
        with self.assertRaises(ValueError):
            self.run_trace([761,float('nan')])

class GoalCheck(unittest.TestCase):
    def test_old_targets(self):
        from startup_state import goal_check
        q=[2094,761,3122,2434,2125,2240]
        record=dict(raw_ticks=q,stored_goals=[2055,860,3130,2650,2125,2242],model=777,
                    after=dict(raw_ticks=q,model=777),enable_before=[0]*6,enable_after=[0]*6)
        self.assertEqual(goal_check(record)['delta'],[-39,99,8,216,0,2])
        self.assertIn('stored_goal_mismatch',goal_check(record)['blockers'])
        record['stored_goals']=q
        self.assertFalse(goal_check(record)['motion_allowed'])
        record['enable_after']=[1]*6
        self.assertIn('not_passive',goal_check(record)['blockers'])
