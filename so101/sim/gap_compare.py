"""Change the physical tray independently of the planned release location."""
from front import Front,TRAY
from pick import run,COLORS
import json
import numpy as np

def compare():
    rows=[]
    for actual in (False,True):
        b=Front(use_gap=actual)
        d=b.reset()
        gap=d.geom('x-1').xpos[0]-b.m.geom('x-1').size[0]-d.geom('red').xpos[0]-b.m.geom('red').size[0]
        assert np.isclose(gap*1000,b.gap_mm)
        for planned in (False,True):
            plan=Front(use_gap=planned)
            b.drop=plan.drop.copy()
            for tilt in (0,.25):
                b.tilt=tilt
                for color,t in [(c,None) for c in COLORS]+[(c,.6) for c in COLORS[1:]]:
                    r,_=run(b,color,t)
                    rows.append(dict(actual_gap_mm=b.gap_mm,planned_gap_mm=plan.gap_mm,tilt=tilt,**r))
            print(b.gap_mm,plan.gap_mm,sum(r['success'] for r in rows[-10:]),'of 10')
    (b.folder.parent/'M2-05-gap-compare.json').write_text(json.dumps(dict(calibrated=False,dimensions=TRAY,rows=rows),indent=2)+'\n')

if __name__=='__main__':
    compare()
