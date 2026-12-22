"""Offline clearance audit for a roughly measured 30 mm red-to-rim gap."""
import json
from pathlib import Path
from front import Front, mj
from pick import run

ROOT = Path(__file__).resolve().parents[1]


def closest(b, frames):
    m, d = b.m, b.reset()
    fingers = {i:m.mesh(g).name for i,g in enumerate(m.geom_dataid)
               if g>=0 and m.mesh(g).name in ('fixed_finger','moving_finger')}
    assert len(fingers)==2
    walls = {m.geom(k).id:k for k in ('x1','x-1','y1','y-1')}
    best = (1.,)
    for t, phase, q, *_ in frames:
        d.qpos[:] = q
        mj.mj_fwdPosition(m,d)
        for f in fingers:
            for w in walls:
                dist = mj.mj_geomDistance(m,d,f,w,1.,None)
                if dist < best[0]:
                    best = (dist,t,phase,fingers[f],walls[w])
    dist,t,phase,finger,wall = best
    return dict(min_mm=round(dist*1000,3), time_s=round(t,3),
                phase=phase, finger=finger, wall=wall)


def audit():
    source = 'M4-02-layout.json'
    layout = json.loads((ROOT/source).read_text())['assumed_scene_mm']
    rows = []
    for width in (90,110):
        for gap in (30,25,35,15):
            # Keep the release target fixed at the nominal 90 mm tray centre minus 3 mm.
            x,y = layout['red_block'][0],layout['white_tray'][1]
            scene = dict(layout,white_tray=[x+20+gap+width/2,y])
            b = Front(layout_mm=scene,tray_width_mm=width)
            assert abs(b.gap_mm-gap)<1e-6
            b.drop[:]=[(x+20+30+45-3)/1000,y/1000]
            r,frames = run(b,'red')
            near = closest(b,frames)
            print(width,gap,r['success'],near,r['finger_wall_phases'],flush=True)
            rows.append(dict(width_mm=width,gap_mm=gap,closest=near,**r))
    return dict(source=source,dt_s=b.dt,base_calibrated=False,motion_allowed=False,
                measured_gap_approx_mm=30,control_gap_mm=15,
                fixed_drop_xy_m=b.drop.tolist(),trials=rows)


if __name__=='__main__':
    (ROOT/'M4-03-gap.json').write_text(json.dumps(audit(),indent=2,ensure_ascii=False)+'\n')
