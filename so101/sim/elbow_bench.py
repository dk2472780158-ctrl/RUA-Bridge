"""Task-space trials from the simulation reset pose only. No real startup path."""
import json
import numpy as np
from field_bench import current
from pick import run
from encoder_replay import ROOT


def main():
    b = current()
    assert b.m.joint(2).name == 'elbow_flex'
    lo, hi = b.m.jnt_range[2]
    results = []
    cases = [(c,None,xy) for c in ('red','blue','green')
             for xy in [(0,0),(-5,0),(5,0),(0,-5),(0,5)]]
    cases += [(c,t,(0,0)) for c in ('blue','green') for t in (.3,.6,1.2)]
    for c,t,xy in cases:
        result, frames = run(b,c,t,offset_mm=xy)
        q = np.array([f[2][2] for f in frames])
        gap = np.minimum(q-lo,hi-q)
        i = int(gap.argmin())
        results.append(dict(goal=c,switch_s=t,offset_mm=xy,success=bool(result['success']),
                            closest_stage=frames[i][1],time_s=float(frames[i][0]),
                            extent_deg=np.degrees([q.min(),q.max()]).tolist(),
                            margin_deg=float(np.degrees(gap[i]))))
    report = dict(simulation_only=True, real_startup_included=False, motion_allowed=False,
                  bounds_deg=np.degrees([lo,hi]).tolist(), trials=results)
    (ROOT/'field/elbow-bench.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(sum(r['success'] for r in results),len(results),min(results,key=lambda r:r['margin_deg']))


if __name__ == '__main__':
    main()
