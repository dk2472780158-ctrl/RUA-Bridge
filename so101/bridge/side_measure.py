"""Side-photo measurements only. Orthographic approximation, never a motion permit."""
import json
import numpy as np
from pathlib import Path


def wrap(a):
    return (a+180)%360-180


def estimate(points,forward):
    # Three pitch centers and two points on a horizontal datum in the arm plane.
    p=np.asarray(points,float)
    if p.shape!=(5,2) or not np.isfinite(p).all() or forward not in (-1,1):
        raise ValueError('Invalid side landmarks')
    line=p[4]-p[3]
    if np.linalg.norm(line)<50 or line[0]<=0:
        raise ValueError('Need left-to-right horizontal datum')
    line/=np.linalg.norm(line)
    up=np.array([line[1],-line[0]])
    xy=(p[:3]-p[0])@np.stack([line*forward,up]).T
    v=np.diff(xy,axis=0)
    lengths=np.linalg.norm(v,axis=1)
    if min(lengths)<30:
        raise ValueError('Pitch centers too close')
    # SO-101 URDF pitch origin offsets projected into the sagittal plane, mm.
    ref=np.array([[28.,112.57],[134.9,5.2]])
    scale=lengths/np.linalg.norm(ref,axis=1)
    def slope(v):
        return np.degrees(np.arctan2(v[:,1],v[:,0]))
    a,b=wrap(slope(ref)-slope(v))
    return dict(shoulder_deg=float(a),elbow_deg=float(wrap(b-a)),
                px_per_mm=scale.tolist(),scale_disagreement=float(np.ptp(scale)/np.mean(scale)),
                wrist_above_shoulder_mm=float(xy[2,1]/np.mean(scale)),
                motion_allowed=False)


def compare(before,after,forward):
    a,b=[estimate(frame,forward) for frame in (before,after)]
    return dict(before=a,after=b,apparent_rise_mm=b['wrist_above_shoulder_mm']-a['wrist_above_shoulder_mm'],
                motion_allowed=False,assumptions='Side view, level datum, fixed base, coplanar axes, negligible perspective.')


if __name__=='__main__':
    import sys
    data=json.loads(Path(sys.argv[1]).read_text())
    print(json.dumps((compare if 'after' in data else estimate)(**data),indent=2))
