import unittest
import test_calibration_review as fixtures
from calibration_wizard import Editor,point,read


class WizardTests(unittest.TestCase):
    def setUp(self):
        self.fixture=fixtures.ReviewTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.folder=self.fixture.path
        self.e=Editor(self.folder)

    def test_staging_save_and_backup(self):
        e=self.e
        original=e.snapshot()
        for p,role,v in zip(e.poses,['fit','check','fit'],[-10,2,10]):
            e.change(0,p['index'],role,'独立角度计',[v])
        self.assertAlmostEqual(e.review['entries'][0]['max_error'],2)
        self.assertEqual(original,e.snapshot())
        backup=e.save()
        self.assertEqual((backup/'references.json').read_bytes(),original['references.json'])
        again=Editor(self.folder)
        self.assertAlmostEqual(again.review['entries'][0]['max_error'],2)
        again.change(0,e.poses[0]['index'],'fit','',[],remove=0)
        self.assertEqual(again.review['entries'][0]['status'],'missing')

    def test_plane_and_center(self):
        e=self.e
        for p in ([0,0,0,0],[200,0,100,0],[200,200,100,100],[0,200,0,100]):
            e.change(6,None,'fit','定位夹具',p)
        e.change(6,None,'check','定位夹具',[100,100,53,54])
        self.assertAlmostEqual(e.review['entries'][6]['max_error'],5)
        with self.assertRaises(ValueError):
            e.change(6,None,'check','定位夹具',[100,100,55,56])
        self.assertEqual(len(e.geo['groups']['desk']['check']),1)
        e.change(6,None,'check','',[],remove=0)
        for width in (10,50):
            e.change(8,None,'fit','夹具',[width,width/2,0,0])
        e.change(8,None,'check','夹具',[30,15,0,1])
        self.assertAlmostEqual(e.review['entries'][8]['max_error'],1)
        self.assertFalse(e.review['motion_allowed'])

    def test_concurrent_change(self):
        self.e.change(0,self.e.poses[0]['index'],'fit','fixture',[3])
        p=self.folder/'references.json'
        p.write_text('[]')
        with self.assertRaises(ValueError): self.e.save()
        self.assertEqual(read(p),[])

    def test_legacy_does_not_write_on_open(self):
        for name in ('geometry.json','references.json'):
            (self.folder/name).unlink()
        e=Editor(self.folder)
        self.assertEqual(len(e.refs),18)
        self.assertEqual(e.snapshot(),e.before)

    def test_input(self):
        self.assertEqual(point(288,162,576,324),(960,540))
        for value in ('nan','inf',''):
            with self.assertRaises(ValueError):
                self.e.change(0,self.e.poses[0]['index'],'fit','fixture',[value])
        with self.assertRaises(ValueError):
            self.e.change(6,None,'fit','fixture',[1920,33,1,1])
        with self.assertRaises(ValueError):
            self.e.change(5,self.e.poses[0]['index'],'fit','fixture',[-2])
