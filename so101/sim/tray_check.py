"""Offline scoring fixtures only. No camera, serial, policy, or motor commands."""
from pathlib import Path
import json
import numpy as np
from PIL import Image
import mujoco as mj
from reach import scene, HOME, camera

EXTRA=(('blue',[.19,-.105,.015],[.06,.25,.93,1]),
       ('green',[.33,-.065,.015],[.05,.67,.22,1]))
COLORS=('red','blue','green')
OUT=Path(__file__).parent/'frames'/'tray'
HOLD=.30

def opening(m):
    """Half extents between opposing inner walls of the symmetric tray."""
    return np.array([abs(m.geom(axis+'1').pos[i])-m.geom(axis+'1').size[i]
                     for i,axis in enumerate('xy')])

def inspect(m,d,name):
    """Box projection into the fixed axis-aligned tray; floor support is required."""
    box=d.geom(name)
    half=np.abs(box.xmat.reshape(3,3)) @ m.geom(name).size
    offset=box.xpos-d.geom('floor').xpos
    inside=bool(np.all(np.abs(offset[:2])+half[:2] <= opening(m)))
    floor=False
    touching_arm=False
    for c in d.contact:
        if c.efc_address<0 or box.id not in c.geom: continue
        other=int(c.geom[0] if c.geom[1]==box.id else c.geom[1])
        floor |= other==m.geom('floor').id
        body=m.body(m.geom(other).bodyid[0]).name
        touching_arm |= body not in ('world','white_tray',*(k+'_block' for k in COLORS))
    v=d.body(name+'_block').cvel
    slow=bool(np.linalg.norm(v[3:])<.01 and np.linalg.norm(v[:3])<.1)
    return inside and floor and not touching_arm and slow

def fixture(m,case):
    d=mj.MjData(m)
    d.qpos[:6]=HOME
    d.ctrl[:]=HOME
    def locate(col,xyz):
        adr=m.body(col+'_block').jntadr[0]
        i=m.jnt_qposadr[adr]
        d.qpos[i:i+3]=xyz
    if case=='above': locate('red',[.25,.206,.13])
    if case=='edge': locate('red',[.312,.206,.053])
    if case=='wrong': locate('blue',[.25,.206,.025])
    if case in ('both','settled','early'): locate('red',[.22,.206,.045])
    if case=='both': locate('blue',[.28,.206,.025])
    mj.mj_forward(m,d)
    return d

def run():
    m=scene(EXTRA)
    OUT.mkdir(exist_ok=True,parents=True)
    dt=m.opt.timestep
    cases={'start':False,'above':False,'edge':False,'wrong':False,'both':False,'early':False,'settled':True}
    rows=[]
    with mj.Renderer(m,420,630) as renderer:
        cam=mj.MjvCamera()
        camera(cam)
        cam.lookat[:]=[.214,.033,.09]
        cam.azimuth=155
        cam.distance=.73
        cam.elevation=-57
        for case,expected in cases.items():
            d=fixture(m,case)
            ticks=0
            for _ in range(round({'above':.025,'early':.22,'edge':.025}.get(case,.9)/dt)):
                mj.mj_step(m,d)
                mj.mj_forward(m,d)
                ok=[inspect(m,d,col) for col in COLORS]
                # Reject any overlap of non-target cubes with the opening.
                clear=all(np.any(np.abs(d.geom(k).xpos[:2]-d.geom('floor').xpos[:2]) >
                       opening(m)+(np.abs(d.geom(k).xmat.reshape(3,3))@m.geom(k).size)[:2])
                       for k in COLORS[1:])
                ticks=ticks+1 if ok[0] and clear else 0
            result=ticks*dt>=HOLD
            naive=bool(np.all(np.abs(d.geom('red').xpos[:2]-d.geom('floor').xpos[:2])<opening(m)))
            row=dict(case=case,xy=naive,valid=result,hold_s=round(ticks*dt,4),expected=expected)
            print(row)
            assert result==expected
            if case=='early': assert ticks>0
            rows.append(row)
            renderer.update_scene(d,camera=cam)
            Image.fromarray(renderer.render()).save(OUT/(case+'.jpg'),quality=90)
    (OUT/'results.json').write_text(json.dumps(rows,indent=2))
    return rows

if __name__=='__main__': run()
