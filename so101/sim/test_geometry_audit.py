import unittest
from geometry_audit import np, slice_x, audit, ROOT
from center_bench import current,nominal_and_candidate,pick


class GeometryTests(unittest.TestCase):
    def test_section(self):
        p=np.array([[4,0,0],[4,1,0],[4,0,1],[3,0,0]])
        f=np.array([[0,1,2],[0,3,1]])
        np.testing.assert_allclose(slice_x(p,f,.2,.2),[4])
        with self.assertRaises(ValueError): slice_x(p,f,3,0)

    def test_field(self):
        path=ROOT/'field/servo-config-1797960932167.json'
        if not path.exists(): self.skipTest('Missing private snapshot')
        a=audit(path)
        self.assertFalse(a['motion_allowed'])
        self.assertLess(a['clearance_cases'][1]['if_base_lowest_vertex_on_desk_mm'],0)
        self.assertEqual(min(a['sensitivity'],key=lambda x:-abs(x['mm_per_degree']))['joint'],'elbow_flex')

    def test_candidate_forward(self):
        b=current()
        section,base,candidate=nominal_and_candidate(b)
        self.assertAlmostEqual(section['gap_mm'],40,places=5)
        for color,v in b.pos.items():
            d=b.reset()
            target=np.r_[v[:2],.022]
            d.qpos[:6]=candidate(b.m,*target,.53,.25)
            pick.mj.mj_forward(b.m,d)
            f=d.body('gripper_link')
            tip=f.xpos+f.xmat.reshape(3,3)@np.array([section['center_x_mm']/1000,.00085,-.094])
            np.testing.assert_allclose(tip,target,atol=1e-6)
        self.assertIs(pick.pose,base)


if __name__=='__main__':
    unittest.main()
