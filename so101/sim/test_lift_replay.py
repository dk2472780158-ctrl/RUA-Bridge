from lift_replay import tail_pose, json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest


class TailTest(unittest.TestCase):
    def setUp(self):
        directory=TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.folder=Path(directory.name)
        self.rows=[dict(start_ms=i*100,raw_ticks=[2094,761,3122,2434,2125,2240],
                        model=777,torque_enable=[0]*6) for i in range(28)]

    def read(self):
        (self.folder/'passive-123.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in self.rows))
        return tail_pose(self.folder)

    def test_stable(self):
        self.assertEqual(self.read(),self.rows[-1])

    def test_drift_after_hold(self):
        self.rows[-1]['raw_ticks'][1]+=8
        with self.assertRaises(ValueError):
            self.read()

    def test_enabled(self):
        self.rows[-6]['torque_enable'][2]=1
        with self.assertRaises(ValueError):
            self.read()

    def test_gap(self):
        del self.rows[12:16]
        with self.assertRaises(ValueError):
            self.read()
