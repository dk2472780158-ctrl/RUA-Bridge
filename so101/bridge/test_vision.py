import unittest
from vision import FIELD,detect,Image,np

class TestVision(unittest.TestCase):
    def test_blank(self):
        for color in ['white','black']:
            r=detect(Image.new('RGB',(1920,1080),color))
            self.assertFalse(r['all_visible'])
            self.assertTrue(all(o['pixel'] is None for o in r['objects'].values()))

    def test_frame(self):
        with self.assertRaises(ValueError): detect(Image.new('RGB',(640,480)))

    def test_ambiguous(self):
        a=Image.new('RGB',(1920,1080),'black')
        for x in (100,800): a.paste('red',(x,300,x+130,450))
        self.assertEqual(detect(a)['objects']['red']['status'],'ambiguous')

    def test_local_reference(self):
        path=FIELD/'table/1797955094154064000/fixed.jpg'
        if not path.exists(): self.skipTest('private reference not on this computer')
        with Image.open(path) as im: r=detect(im)
        self.assertTrue(r['all_visible'])
        for k,expected in dict(red=[948,526],green=[1121,878],blue=[760,211],tray=[546,566]).items():
            self.assertLess(np.linalg.norm(np.array(r['objects'][k]['pixel'])-expected),18)

    def test_shifted_view(self):
        files=list((FIELD/'vision/1797958890563019000').glob('*.jpg'))
        if not files: self.skipTest('private reference not on this computer')
        for path in files:
            with Image.open(path) as im: r=detect(im)
            obj=r['objects']
            self.assertLess(np.linalg.norm(np.array(obj['tray']['pixel'])-[855,680]),12)
            self.assertEqual(obj['green']['status'],'clipped')
            self.assertFalse(r['all_visible'])

    def test_clipped(self):
        a=Image.new('RGB',(1920,1080),'black')
        a.paste('green',(900,933,1100,1080))
        r=detect(a)['objects']['green']
        self.assertEqual(r['status'],'clipped')
        self.assertIsNone(r['pixel'])

if __name__=='__main__': unittest.main()
