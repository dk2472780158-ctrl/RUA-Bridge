"""Paired offline comparison. Keep original simulation defaults and interfaces."""
import json
import numpy as np
from unittest.mock import patch
import pick
from field_bench import current
from geometry_audit import ROOT, finger


def center_for_gap(b,width_mm):
    d=b.reset()
    lo,hi=.345,.53
    if not finger(b.m,d,lo)['gap_mm']<width_mm<finger(b.m,d,hi)['gap_mm']:
        raise ValueError('Width outside bracket')
    for _ in range(25):
        mid=(lo+hi)/2
        if finger(b.m,d,mid)['gap_mm']<width_mm:
            lo=mid
        else:
            hi=mid
    return finger(b.m,d,(lo+hi)/2)


def nominal_and_candidate(b,opening=None):
    base=pick.pose
    width=b.m.geom('red').size[0]*2000
    center=center_for_gap(b,width) if opening is None else finger(b.m,b.reset(),opening)
    shift=(width/2-4-center['center_x_mm'])/1000

    def candidate(m,x,y,z,grip=.6,tilt=0,roll=0):
        # The same wrist orientation is enforced by pose at all XYZ points
        # except for azimuth. Iterate after shifting to account for its change.
        target=np.array([x,y,z])
        q=base(m,*target,grip,tilt,roll)
        d=pick.mj.MjData(m)
        for _ in range(3):
            d.qpos[:6]=q
            pick.mj.mj_forward(m,d)
            R=d.body('gripper_link').xmat.reshape(3,3)
            q=base(m,*(target+shift*R[:,0]),grip,tilt,roll)
        return q
    return center,base,candidate


def bench():
    b=current()
    center,base,candidate=nominal_and_candidate(b)
    print(center,flush=True)
    rows=[]
    for color in ('red','blue','green'):
        for offset in [(0,0),(-5,0),(5,0),(0,-5),(0,5),(-8,0),(8,0)]:
            for tag,fn in [('original',base),('mesh',candidate)]:
                with patch.object(pick,'pose',fn):
                    r,_=pick.run(b,color,offset_mm=offset)
                r['center_method']=tag
                rows.append(r)
            print(color,offset,[r['success'] for r in rows[-2:]],flush=True)
    assert pick.pose is base
    return dict(simulation_only=True,scene=b.digest,nominal_mm=16,section=center,trials=rows)


if __name__=='__main__':
    data=bench()
    (ROOT/'M4-16-center.json').write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
