"""Offline FK diagnostics only. No motor bus, inverse command mapping or actuation."""
import argparse
import json
from pathlib import Path
import mujoco as mj
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
SOURCES=('configured','windows_sweep','windows_soft')


def angles(ticks,limits):
    """LeRobot v0.4.3 DEGREES, STS3215. No clipping or second homing offset."""
    q=np.asarray(ticks,dtype=float)
    ranges=np.asarray(limits,dtype=float)
    if q.shape!=(5,) or ranges.shape!=(5,2) or not np.isfinite(q).all():
        raise ValueError('Expected five arm joints')
    lo,hi=ranges.T
    if not (np.all((0<=lo)&(lo<hi)&(hi<=4095)) and np.all((0<=q)&(q<=4095))):
        raise ValueError('Invalid range or position')
    return (q-(lo+hi)/2)*360/4095


def fixed_clearance(m,d):
    desk=m.geom('desk').id
    top=d.geom(desk).xpos[2]+m.geom(desk).size[2]
    points=[]
    for i,g in enumerate(m.geom_dataid):
        if g<0 or m.mesh(g).name!='fixed_finger':
            continue
        start=m.mesh_vertadr[g]
        verts=m.mesh_vert[start:start+m.mesh_vertnum[g]]
        world=verts@d.geom(i).xmat.reshape(3,3).T+d.geom(i).xpos
        on_table=np.all(np.abs(world[:,:2]-d.geom(desk).xpos[:2])<=m.geom(desk).size[:2],axis=1)
        points.extend(world[on_table,2])
    if not points:
        raise ValueError('No fixed finger vertices over table')
    return float((min(points)-top)*1000)


def evaluate(snapshot):
    config=json.loads(snapshot.read_text())
    registers=config['registers']
    ticks=config['after']['raw_ticks']
    if (config['after']['model']!=777 or config['consistent_reads']!=2 or
            [r['id'] for r in registers]!=list(range(1,7)) or
            ticks!=[r['position'] for r in registers] or config['motion_allowed'] is not False):
        raise ValueError('Unexpected configuration snapshot')
    scene=ROOT/'我的实验'/'场景-05.xml'
    m=mj.MjModel.from_xml_path(str(scene))
    d=mj.MjData(m)
    if [m.joint(i).name for i in range(6)]!=[r['name'] for r in registers]:
        raise ValueError('Model order mismatch')
    bounds=np.degrees(m.jnt_range[:5])
    hist=json.loads((ROOT/'field/m1-observations/m1-3-standup-test.json').read_text(encoding='utf-8-sig'))
    poses={'snapshot':ticks}
    for stage in hist['stages']:
        if [j['id'] for j in stage['joints']]!=list(range(1,7)):
            raise ValueError('History order mismatch')
        poses[stage['stage']]=[j['actual'] for j in stage['joints']]
    out=[]
    for name,raw in poses.items():
        for source in SOURCES:
            limits=[[r['minimum'],r['maximum']] if source=='configured' else r[source] for r in registers[:5]]
            deg=angles(raw[:5],limits)
            d.qpos[:5]=np.radians(deg)
            # Only the fixed finger is scored. Verify independence from the jaw angle.
            z=[]
            for value in m.jnt_range[5]:
                d.qpos[5]=value
                mj.mj_forward(m,d)
                z.append(fixed_clearance(m,d))
            if abs(z[0]-z[1])>1e-6:
                raise ValueError('Unexpected jaw coupling')
            outside=np.flatnonzero((deg<bounds[:,0])|(deg>bounds[:,1]))+1
            out.append(dict(pose=name,range_source=source,arm_deg=deg.round(5).tolist(),
                            outside_model_ids=outside.tolist(),finger_clearance_mm=round(z[0],4),
                            inconsistent=bool(len(outside) or z[0]<0)))
    return dict(snapshot=snapshot.name,model_bounds_deg=bounds.tolist(),rows=out,
                model=mj.__version__,motion_allowed=False,calibration_verified=False,
                assumptions='Positive encoder signs, no extra homing correction, scene table plane, fixed finger mesh only. Historical config continuity not established.')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('snapshot',type=Path)
    args=parser.parse_args()
    result=evaluate(args.snapshot)
    dest=args.snapshot.with_suffix('.replay.json')
    dest.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    for r in result['rows']:
        print(r['pose'],r['range_source'],r['arm_deg'][2],r['outside_model_ids'],r['finger_clearance_mm'])
