"""Diagnostic layout from fixed frame, measured radii and explicit axis convention.
The fixture origin is the base yaw axis, not the MJCF world origin.
"""
import json
from pathlib import Path
import numpy as np
from table_fit import fit
from plane import project

ROOT=Path(__file__).resolve().parents[1]
SESSION='84ac953e-baf0-4e13-b6f5-c9ff2f6adee6'
TOPS=[[[1133,524],[1263,508],[1306,599],[1170,619]],
      [[1041,281],[1155,281],[1168,349],[1038,350]],
      [[1224,850],[1373,826],[1427,952],[1274,979]]]
RIM=[[628,481],[980,440],[1105,837],[650,903]]


def anchor(xy,radii):
    """Fit two circles at blue and green. Withhold red for a consistency check."""
    red,blue,green=np.asarray(xy,float)
    rr,rb,rg=radii
    if not np.isfinite(radii).all() or min(radii)<=0:
        raise ValueError('需要三个有效的水平距离')
    delta=green-blue
    dist=np.linalg.norm(delta)
    if not abs(rb-rg)<dist<rb+rg:
        raise ValueError('距离和方块位置不满足三角关系')
    e=delta/dist
    along=(rb*rb-rg*rg+dist*dist)/(2*dist)
    middle=blue+along*e
    normal=np.array([e[1],-e[0]])
    height=np.sqrt(rb*rb-along*along)
    # In this camera the arm is on the right. Never use red to select a branch.
    pivot=max((middle+height*normal,middle-height*normal),key=lambda a:a[0])
    predicted=float(np.linalg.norm(red-pivot))
    return dict(pivot_xy_mm=pivot.tolist(),red_predicted_mm=predicted,
                red_residual_mm=predicted-rr)


def measure(edge,radii=None):
    out=fit(TOPS)
    xy=np.array(out['red_blue_green'])*edge
    h=np.linalg.inv(out['top_to_pixel'])
    rim=project(h,RIM)*edge
    return dict(session=SESSION,manual_tops=TOPS,manual_outer_rim=RIM,edge_mm=edge,
                top_rms_px=out['rms_px'],relative_red_blue_green_mm=xy.tolist(),
                rim_if_coplanar_mm=rim.tolist(),rim_edges_if_coplanar_mm=np.linalg.norm(
                    rim-np.roll(rim,-1,axis=0),axis=1).tolist(),
                distances_mm=radii,anchor=anchor(xy,radii) if radii else None,
                heading_verified=False,motion_allowed=False)


if __name__=='__main__':
    print(json.dumps(measure(40),indent=2))
