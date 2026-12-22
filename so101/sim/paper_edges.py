"""No-marker A4 estimate. Pixel annotations are specific to this captured frame."""
import json
from pathlib import Path
from plane import fit4,project,np

# Top-left, top-right, bottom-right. Extend two visible sides for lower-left.
def estimate():
    left=np.cross([484,327,1],[621,1060,1])
    lower=np.cross([1430,947,1],[824,1071,1])
    q=np.cross(left,lower)
    corners=np.array([[484,327],[1070,277],[1430,947],q[:2]/q[2]])
    H=fit4(corners,[[0,0],[210,0],[210,297],[0,297]])
    checks={}
    for name,pair in dict(red=[[883,652],[1012,632]],blue=[[764,376],[878,376]],
                          green=[[1007,1034],[1154,1004]],green_side=[[1007,1034],[963,912]]).items():
        a,b=project(H,pair)
        checks[name]=dict(manual_px=pair,length_mm=round(float(np.linalg.norm(a-b)),2))
    return dict(frame='field/plane/1797956750038728000/1797956754829.jpg',
                reference='A4 top-left, x right y down, paper surface only',
                corners_px=corners.tolist(),inferred_corner='lower left',
                pixel_to_paper_mm=H.tolist(),base_calibrated=False,robot_control=False,
                approximate_bottom_edge_checks=checks)
if __name__=='__main__':
    print(json.dumps(estimate(),indent=2))
