import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from spatial_fit import plane_fit, center_fit, evaluate_geometry, project


class SpatialFitTest(unittest.TestCase):
    def setUp(self):
        self.train=[[0,0,20,70],[200,0,120,70],[200,100,120,20],[0,100,20,20]]
        self.check=[[80,40,60,50]]

    def test_reflected_base_axes_and_independent_error(self):
        a=plane_fit(self.train,self.check)
        b=plane_fit(self.train,[[80,40,63,54]])
        self.assertAlmostEqual(a['max_check_mm'],0)
        self.assertAlmostEqual(b['max_check_mm'],5)
        np.testing.assert_allclose(a['H'],b['H'])
        self.assertEqual(b['status'],'review_only')

    def test_bad_points(self):
        for train,check in [(self.train,self.train[:1]),
                            ([[i,i,i,i] for i in range(5)],self.check),
                            (self.train,[[0,1,2,float('nan')]])]:
            with self.assertRaises(ValueError):
                plane_fit(train,check)

    def test_projection_singularity(self):
        with self.assertRaises(ValueError):
            project([[1,0,0],[0,1,0],[1,0,0]],[[-1,0],[1,0]])

    def test_gripper(self):
        train=[[20,10,0,-94],[60,30,0,-94]]
        r=center_fit(train,[[40,21,0,-94]])
        self.assertAlmostEqual(r['max_check_mm'],1)
        for w in [60,80]:
            with self.assertRaises(ValueError):
                center_fit(train,[[w,21,0,-94]])

    def test_session_binding(self):
        with tempfile.TemporaryDirectory() as t:
            folder=Path(t)
            self.assertTrue(all(g['status']=='missing' for g in evaluate_geometry(folder).values()))
            path=folder/'geometry.json'
            data=json.loads(path.read_text())
            data['groups']['desk']=dict(source='test fixture',fit=self.train,check=self.check)
            path.write_text(json.dumps(data))
            self.assertEqual(evaluate_geometry(folder)['desk']['status'],'review_only')
            data['session']='wrong'
            path.write_text(json.dumps(data))
            with self.assertRaises(ValueError): evaluate_geometry(folder)
