from skydive_lab import Lab,tk,time,json
from pathlib import Path
from tempfile import TemporaryDirectory

def test():
    with TemporaryDirectory() as folder:
        root=tk.Tk()
        root.attributes('-alpha',0)
        log=Path(folder)/'test.jsonl'
        lab=Lab(root,log)
        for kind in ['correct','wrong','timeout','abort']:
            lab.buttons[0].invoke()
            lab.cancel()
            lab.origin=time.monotonic()-6
            lab.tick()
            assert lab.state=='cue'
            if kind=='abort':
                lab.reset()
                continue
            if kind!='timeout':
                lab.buttons[1 if (lab.target=='blue')==(kind=='correct') else 2].invoke()
            else:
                lab.cancel()
                lab.origin=time.monotonic()-15
                lab.tick()
            lab.cancel()
            lab.origin=time.monotonic()-20
            lab.tick()
            assert lab.state=='done'
            lab.reset()
        lab.close()
        rows=[json.loads(s) for s in log.read_text().splitlines()]
        print([(x['status'],x['passed']) for x in rows])
        assert [x['passed'] for x in rows]==[True,False,False,False]
        assert rows[-1]['status']=='aborted'

if __name__=='__main__': test()
