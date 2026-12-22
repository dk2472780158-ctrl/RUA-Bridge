"""Three consecutive picks in one MuJoCo world. No device interface."""
import json
import numpy as np
import mujoco as mj
from field_bench import current
from pick import waypoints
from tray_check import inspect, COLORS, HOLD, opening
from encoder_replay import ROOT


def run(b,order=('red','blue','green'),spacing=56,offsets=None):
    if sorted(order)!=sorted(COLORS):
        raise ValueError('Each color required once')
    m,d=b.m,b.reset()
    for k,delta in (offsets or {}).items():
        addr=m.jnt_qposadr[m.body(k+'_block').jntadr[0]]
        d.qpos[addr:addr+2]+=np.asarray(delta)*.001
    mj.mj_forward(m,d)
    tray=d.geom('floor').xpos[:2].copy()
    arm={i for i in range(m.ngeom) if m.body(m.geom_bodyid[i]).name not in
         {'world','base_link','white_tray',*(c+'_block' for c in COLORS)}}
    walls={m.geom(k).id for k in ('x1','x-1','y1','y-1')}
    fingers={i for i,g in enumerate(m.geom_dataid) if g>=0 and m.mesh(g).name in ('fixed_finger','moving_finger')}
    start=d.ctrl.copy()
    results=[]
    original_drop=b.drop.copy()
    frames=[]
    slots={'blue':-spacing,'red':0,'green':spacing}
    for index,color in enumerate(order):
        b.drop=tray+[-.003,slots[color]*.001]
        plan=waypoints(b,color,.345)
        stable=grasp=best=0
        violations=set()
        cid=m.geom(color).id
        others={m.geom(c).id for c in COLORS if c!=color}
        for name,duration,dest in plan:
            for u in np.linspace(0,1,round(duration/b.dt)+1)[1:]:
                ref=start+(dest-start)*u*u*(3-2*u)
                cmd=ref+d.qfrc_bias[:6]/m.actuator_gainprm[:,0]
                if not np.all((cmd>=m.actuator_ctrlrange[:,0])&(cmd<=m.actuator_ctrlrange[:,1])):
                    raise ValueError('Actuator range')
                d.ctrl[:]=cmd
                b.step(m,d)
                mj.mj_forward(m,d)
                q=d.qpos[:6]
                if np.any((q<m.jnt_range[:6,0])|(q>m.jnt_range[:6,1])):
                    violations.add('limit')
                touch=set()
                for c in d.contact:
                    if c.efc_address<0: continue
                    pair=set(c.geom.tolist())
                    if cid in pair: touch.update(pair&fingers)
                    if pair&arm:
                        if pair&others: violations.add('other_cube')
                        if pair&walls: violations.add('wall')
                        if m.geom('desk').id in pair: violations.add('desk')
                        if pair<=arm: violations.add('self')
                    if cid in pair and pair&walls and name in ('转运','盒上'):
                        violations.add('rim')
                grasp=grasp+1 if len(touch)==2 and d.geom(color).xpos[2]>.055 else 0
                best=max(best,grasp)
                settled=name in ('松开','验收') and all(inspect(m,d,k) for k in order[:index+1])
                stable=stable+1 if settled else 0
            start=dest.copy()
            if name in ('确认','验收'):
                frames.append(d.qpos.copy())
        result=dict(color=color,dual_lift_s=round(best*b.dt,3),stable_s=round(stable*b.dt,3),
                    violations=sorted(violations),success=bool(best*b.dt>=.2 and stable*b.dt>=HOLD and not violations),
                    centers_mm={k:((d.geom(k).xpos[:2]-tray)*1000).round(2).tolist() for k in order[:index+1]})
        results.append(result)
    b.drop=original_drop
    return dict(simulation_only=True,motion_allowed=False,order=order,spacing_mm=spacing,
                tray_inner_mm=(opening(m)*2000).round(1).tolist(),steps=results,
                success=all(x['success'] for x in results)),frames


if __name__=='__main__':
    b=current()
    result,frames=run(b)
    print(result,flush=True)
    offsets=[{c:(x,y) for c in COLORS} for x,y in ((3,0),(-3,0),(0,3),(0,-3),(5,0),(-5,0),(0,5),(0,-5))]
    tests=[dict(offsets=case,result=run(b,offsets=case)[0]) for case in offsets]
    print([r['result']['success'] for r in tests],flush=True)
    (ROOT/'field/three-offsets.json').write_text(json.dumps(tests,indent=2))

    (ROOT/'field/three-blocks.json').write_text(json.dumps(result,indent=2))
