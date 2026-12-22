"""Compare measured side-view heights to saved hypotheses, never generate commands."""
import argparse
import json
from encoder_replay import ROOT, SOURCES, angles, fixed_clearance, mj, np


def load_model():
    m=mj.MjModel.from_xml_path(str(ROOT/'我的实验'/'场景-05.xml'))
    assert [m.joint(i).name for i in (1,2,3)]==['shoulder_lift','elbow_flex','wrist_flex']
    return m


def heights(m,d):
    mj.mj_forward(m,d)
    z=d.geom('desk').xpos[2]+m.geom('desk').size[2]
    return (d.xanchor[1:4,2]-z)*1000


def compare(pred,measured,gap):
    if len(measured)!=3 or any(v is not None and (not np.isfinite(v) or v<=0) for v in measured):
        raise ValueError('Expected three positive heights in mm or None')
    residual=[None if v is None else float(v-p) for v,p in zip(measured,pred)]
    contrasts=[]
    for i in (0,1):
        a,b=residual[i:i+2]
        contrasts.append(None if a is None or b is None else b-a)
    return dict(assumed_mount_delta_mm=residual[0],height_residual_mm=residual,
                arm_vertical_span_residual_mm=contrasts,
                fixed_clearance_if_pure_vertical_shift_mm=None if residual[0] is None else gap+residual[0])


def review(measured):
    m=load_model()
    d=mj.MjData(m)
    saved=ROOT/'field/servo-config-1797960932167.json'
    rows=json.loads(saved.read_text())['registers'][:5]
    if [r['name'] for r in rows]!=[m.joint(i).name for i in range(5)]:
        raise ValueError('Unexpected joint order')
    result=[]
    for key in SOURCES:
        ranges=[[r['minimum'],r['maximum']] if key=='configured' else r[key] for r in rows]
        d.qpos[:5]=np.radians(angles([r['position'] for r in rows],ranges))
        xyz=heights(m,d)
        gap=fixed_clearance(m,d)
        result.append(dict(source=key,predicted_mm=xyz.tolist(),fixed_clearance_mm=gap,
                           **compare(xyz,measured,gap)))
    return dict(order=['shoulder_lift','elbow_flex','wrist_flex'],measured_mm=measured,
                snapshot=saved.name,rows=result,calibration_verified=False,motion_allowed=False,
                assumptions='Unchanged arm pose, level base and desk, modeled link geometry. No joint zero or sign inferred.')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--cm',nargs=3,default=['-']*3)
    args=p.parse_args()
    print(json.dumps(review([None if v=='-' else 10*float(v) for v in args.cm]),indent=2,allow_nan=False))
