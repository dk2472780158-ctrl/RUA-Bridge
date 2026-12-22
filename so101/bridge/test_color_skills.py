import unittest
from unittest.mock import Mock
from color_skills import pick_color, switch_plan, delivery, step
from record_pose import make_block_entry
from real_red_pick import WAYPOINTS


class TestColor(unittest.TestCase):
    def setUp(self):
        self.store = {k:make_block_entry(v) for k,v in (
            ('red',WAYPOINTS['at_red_open'][:5]),('blue',[2445,2184,2142,2841,2516]),
            ('green',[1800,2000,2300,2800,2200]))}
        self.store['ready_lift']=WAYPOINTS['ready_lift'][:5]
        self.tel=dict(frame_age_s=.05,jaw_rad=.35,arm_qvel_norm=0.,exec_delay_s=.1)
        self.observe=Mock(return_value=('current',self.tel))
        self.held=dict(state_est='held',action='place_back',reobserve=False,format_valid=True)

    def plan(self, query):
        return switch_plan(self.store,'blue','before',self.observe,query)

    def test_held(self):
        r=self.plan(Mock(return_value=self.held))
        self.assertFalse(r['motion_allowed'])
        self.assertEqual(r['return_steps'][1][0],'return_red')
        self.assertEqual(r['after_empty_confirmation'][-1][0],'lift_blue')

    def test_retry(self):
        q=Mock(side_effect=[dict(self.held,reobserve=True),dict(self.held,state_est='empty',action='redirect')])
        self.assertFalse(self.plan(q)['return_steps'])
        self.assertEqual(self.observe.call_count,2)
        self.assertEqual(q.call_args.kwargs['stage'],2)

    def test_stop(self):
        for key,val in [('state_est','slip'),('reobserve',True),('format_valid',False),('action','redirect')]:
            with self.assertRaises(ValueError):
                self.plan(Mock(return_value=dict(self.held,**{key:val})))
        self.tel['frame_age_s']=5
        with self.assertRaises(ValueError):
            self.plan(Mock(return_value=self.held))

    def test_points(self):
        self.assertEqual(pick_color(self.store,'green')[1][1][:5],self.store['green']['at_block'])
        with self.assertRaises(KeyError):
            delivery(self.store,'blue')
        with self.assertRaises(ValueError):
            step('bad',[0]*5,2300,1.0)
