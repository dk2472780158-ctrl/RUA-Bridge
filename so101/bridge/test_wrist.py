import unittest
from wrist_check import measure,summarize,Image


class WristTest(unittest.TestCase):
    def scene(self):
        im=Image.new('RGB',(1280,720),'white')
        im.paste('black',(440,480,540,720))
        im.paste('black',(640,480,740,720))
        im.paste('red',(800,220,1000,420))
        return im

    def test_offset(self):
        r=measure(self.scene())
        self.assertEqual(r['status'],'ok')
        self.assertAlmostEqual(r['dx_px'],310,delta=4)
        self.assertFalse(summarize([r]*6)['motion_allowed'])

    def test_occlusion(self):
        im=self.scene()
        im.paste('white',(400,450,600,720))
        bad=measure(im)
        self.assertEqual(bad['status'],'jaw_pair_missing')
        self.assertEqual(summarize([measure(self.scene())]*6+[bad])['status'],
                         'insufficient_observations')

    def test_multiple(self):
        im=self.scene()
        im.paste('red',(100,180,300,380))
        self.assertEqual(measure(im)['status'],'red_missing_or_ambiguous')

    def test_crop(self):
        im=self.scene()
        im.paste('red',(980,220,1280,420))
        self.assertEqual(measure(im)['status'],'red_clipped')


if __name__=='__main__':
    unittest.main()
